#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a 402-only closure dataset focused on overload and boundary hard cases."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build overload-focused critic closure dataset from real 402 critic rows")
    parser.add_argument("--input", required=True, help="Input critic_v2_dataset.csv")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--hard-seeds", nargs="*", type=int, default=[11, 83])
    parser.add_argument("--max-rows", type=int, default=0, help="0 keeps all selected rows")
    return parser.parse_args()


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def f(row: Dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default) or default)
    except (TypeError, ValueError):
        return default


def classify_row(row: Dict[str, str], hard_seeds: set[int]) -> Dict[str, Any]:
    seed = int(f(row, "seed", -1))
    reward_delta = f(row, "reward_delta")
    overload_delta = abs(f(row, "overload_delta"))
    line_overload_gap = abs(f(row, "preferred_line_overloads") - f(row, "rejected_line_overloads"))
    loading_gap = abs(f(row, "preferred_max_line_loading") - f(row, "rejected_max_line_loading"))
    teacher_disagreement = f(row, "teacher_score_delta") * reward_delta < 0.0
    high_conf_wrong_proxy = teacher_disagreement and abs(f(row, "teacher_score_delta")) >= 0.05
    boundary = abs(reward_delta) <= 0.25 or str(row.get("pair_strength", "")).lower() == "boundary"
    overload_case = line_overload_gap > 0 or overload_delta > 0 or loading_gap >= 8.0

    reasons: List[str] = []
    priority = 0.0
    if overload_case:
        reasons.append("overload_contrast")
        priority += 4.0 + min(loading_gap / 10.0, 3.0) + min(line_overload_gap, 3.0)
    if seed in hard_seeds:
        reasons.append("hard_seed")
        priority += 3.0
    if high_conf_wrong_proxy:
        reasons.append("teacher_disagreement")
        priority += 2.0
    if boundary:
        reasons.append("boundary")
        priority += 1.0
    if row.get("hard_negative_type"):
        reasons.append(str(row["hard_negative_type"]))
        priority += 1.0
    if not reasons:
        reasons.append("background")

    if overload_case and "overload" not in str(row.get("hard_negative_type", "")).lower():
        hard_type = "overload_residual"
    elif seed in hard_seeds and not row.get("hard_negative_type"):
        hard_type = "failure_seed"
    else:
        hard_type = row.get("hard_negative_type", "")

    return {
        "closure_reasons": reasons,
        "closure_priority": priority,
        "closure_bucket": "+".join(reasons[:3]),
        "closure_sample_weight": 1.0 + min(priority / 4.0, 3.0),
        "hard_negative_type": hard_type,
        "overload_case": overload_case,
        "loading_gap": loading_gap,
        "line_overload_gap": line_overload_gap,
        "teacher_disagreement": teacher_disagreement,
        "boundary": boundary,
        "seed": seed,
    }


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    dataset_dir = output_dir / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    hard_seeds = {int(seed) for seed in args.hard_seeds}

    rows = read_rows(input_path)
    annotated: List[Dict[str, Any]] = []
    hard_cases: List[Dict[str, Any]] = []
    for row in rows:
        meta = classify_row(row, hard_seeds)
        if meta["closure_priority"] <= 0.0:
            continue
        enriched = dict(row)
        enriched["hard_negative_type"] = meta["hard_negative_type"]
        enriched["closure_bucket"] = meta["closure_bucket"]
        enriched["closure_sample_weight"] = f"{meta['closure_sample_weight']:.6f}"
        enriched["closure_priority"] = f"{meta['closure_priority']:.6f}"
        annotated.append(enriched)
        if meta["overload_case"] or meta["seed"] in hard_seeds:
            hard_cases.append(
                {
                    "case_id": row.get("case_id"),
                    "seed": meta["seed"],
                    "task_id": row.get("task_id"),
                    "preferred_candidate_id": row.get("preferred_candidate_id"),
                    "rejected_candidate_id": row.get("rejected_candidate_id"),
                    "closure_reasons": meta["closure_reasons"],
                    "closure_priority": meta["closure_priority"],
                    "loading_gap": meta["loading_gap"],
                    "line_overload_gap": meta["line_overload_gap"],
                    "reward_delta": f(row, "reward_delta"),
                    "teacher_score_delta": f(row, "teacher_score_delta"),
                }
            )

    annotated.sort(key=lambda row: float(row["closure_priority"]), reverse=True)
    if args.max_rows and args.max_rows > 0:
        annotated = annotated[: int(args.max_rows)]

    output_csv = dataset_dir / "critic_closure_dataset.csv"
    write_rows(output_csv, annotated)
    bucket_counts = Counter(row["closure_bucket"] for row in annotated)
    hard_type_counts = Counter(row.get("hard_negative_type", "") for row in annotated)
    summary = {
        "source_dataset": str(input_path),
        "output_dataset": str(output_csv),
        "row_count": len(annotated),
        "source_row_count": len(rows),
        "hard_seeds": sorted(hard_seeds),
        "bucket_counts": dict(bucket_counts),
        "hard_negative_type_counts": dict(hard_type_counts),
        "overload_row_count": sum(1 for row in annotated if "overload" in str(row.get("closure_bucket", "")).lower() or "overload" in str(row.get("hard_negative_type", "")).lower()),
        "teacher_disagreement_row_count": sum(1 for row in annotated if "teacher_disagreement" in str(row.get("closure_bucket", ""))),
        "boundary_row_count": sum(1 for row in annotated if "boundary" in str(row.get("closure_bucket", ""))),
        "notes": [
            "样本只来自真实 402 critic-v2 candidate evaluation。",
            "选择策略以 residual hard case 为中心：hard seeds、overload contrast、teacher disagreement、boundary risk。",
            "没有引入 synthetic 指标；保留原有由真实 power-flow 支撑的字段。",
        ],
    }
    (output_dir / "closure_dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "overload_hard_cases.json").write_text(json.dumps(hard_cases, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
