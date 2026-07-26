#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build feeder-wise GLM-9B critic_v2 datasets from formal shortlist traces.

This is a high-coverage feeder-wise sample builder.  It uses two supervision
sources that already exist in formal planner runs:

1. scorer_rows / sidecar_trace: safe-shortlist ranking supervision.  These rows
   distill the current progress-critic ordering inside the safe shortlist.
2. soft_intervention_rows / sidecar_interventions_after_gate.csv: local
   full-physics-gated intervention outcomes.  These rows anchor the distillation
   samples with success/reject labels from actual planner consequences.

The resulting datasets are suitable for feeder-specific GLM LoRA training as a
process verifier / sidecar.  They are not new full-physics experiments and do
not turn the LLM into a global planner.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

CURRENT_DIR = Path(__file__).resolve().parent
DN_ROOT = CURRENT_DIR.parent
PROJECT_ROOT = DN_ROOT.parent
for path in (PROJECT_ROOT, DN_ROOT, CURRENT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from DN_Maintenance.benchmark.build_glm9b_dataset_from_interventions import (
    CRITIC_V2_COLUMNS,
    _candidate_payload,
    _clip,
    _f,
    _i,
    _prompt,
    _risk_targets,
    _sha,
    intervention_to_critic_row,
    split_rows,
    write_csv,
)


REPORTS_ROOT = PROJECT_ROOT / "reports"
DATA_ROOT = PROJECT_ROOT / "data" / "converted_feeder_groups"


def feeder_sort_key(value: str) -> tuple[int, str]:
    match = re.search(r"(\d+)", str(value))
    return (int(match.group(1)) if match else 10**9, str(value))


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_rows(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        if not fields:
            f.write("")
            return
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def latest_formal_run() -> Path:
    candidates = sorted(
        [p for p in REPORTS_ROOT.glob("feeder44_402_fullflow_formal_*") if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError("No reports/feeder44_402_fullflow_formal_* directory found.")
    return candidates[0]


def parse_feeders(value: str | None) -> List[str] | None:
    if not value:
        return None
    return [item.strip() for item in value.replace(",", " ").split() if item.strip()]


def load_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def normalize_run_scorer_rows(run_path: Path, payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    feeder = str(payload.get("feeder_group") or payload.get("system_name") or "")
    feeder_type = str(payload.get("feeder_group_category") or "")
    case_id = str(payload.get("case_id") or run_path.stem.split("__", 1)[0])
    rows: List[Dict[str, Any]] = []
    for row in payload.get("scorer_rows", []) or []:
        if not isinstance(row, dict):
            continue
        out = dict(row)
        out["case_id"] = str(out.get("case_id") or case_id)
        out["feeder_group"] = feeder
        out["feeder_type"] = feeder_type or "unknown"
        out["source_run"] = str(run_path)
        out["seed"] = _i(out.get("seed") or payload.get("seed"))
        out["method_name"] = str(payload.get("method_name") or out.get("method_name") or "")
        rows.append(out)
    return rows


def infer_buckets(row: Dict[str, Any], feeder_type: str, score_gap: float) -> Dict[str, str]:
    proxy_loading = _f(row.get("proxy_loading"), 0.0)
    proxy_voltage = _f(row.get("proxy_voltage"), 1.0)
    overload_risk = _f(row.get("absolute_overload_risk"), 0.0)
    voltage_risk = _f(row.get("absolute_voltage_risk"), 0.0)
    if proxy_loading >= 90.0 or overload_risk >= 0.58:
        risk_bucket = "high_loading"
    elif proxy_voltage <= 0.965 or voltage_risk >= 0.58:
        risk_bucket = "voltage_risk"
    else:
        risk_bucket = "normal"
    if "transfer_rich" in feeder_type:
        transfer_bucket = "transfer_rich"
    elif "transfer_tight" in feeder_type:
        transfer_bucket = "transfer_tight"
    else:
        transfer_bucket = "normal_transfer"
    if abs(score_gap) < 0.03:
        margin_bucket = "low_margin"
    elif abs(score_gap) < 0.12:
        margin_bucket = "medium_margin"
    else:
        margin_bucket = "high_margin"
    return {
        "risk_bucket": risk_bucket,
        "transfer_bucket": transfer_bucket,
        "margin_bucket": margin_bucket,
    }


def scorer_pair_to_intervention_like_row(
    preferred: Dict[str, Any],
    rejected: Dict[str, Any],
    shortlist_size: int,
    pair_index: int,
) -> Dict[str, str]:
    feeder = str(preferred.get("feeder_group", ""))
    feeder_type = str(preferred.get("feeder_type", "unknown"))
    score_gap = _f(preferred.get("sidecar_margin_score")) - _f(rejected.get("sidecar_margin_score"))
    raw_gap = _f(preferred.get("raw_score_norm")) - _f(rejected.get("raw_score_norm"))
    confidence = max(_f(preferred.get("sidecar_confidence")), _f(rejected.get("sidecar_confidence")))
    buckets = infer_buckets(preferred, feeder_type, score_gap)
    proxy_loading_delta = _f(rejected.get("proxy_loading"), 0.0) - _f(preferred.get("proxy_loading"), 0.0)
    proxy_voltage_delta = (_f(preferred.get("proxy_voltage"), 1.0) - _f(rejected.get("proxy_voltage"), 1.0)) * 1000.0
    overload_delta = (
        _f(rejected.get("absolute_overload_risk"), 0.0)
        - _f(preferred.get("absolute_overload_risk"), 0.0)
    ) * 100.0
    reward_proxy = max(0.02, abs(score_gap) + 0.25 * abs(raw_gap))
    return {
        "case_id": str(preferred.get("case_id", "")),
        "feeder_group": feeder,
        "feeder_type": feeder_type,
        "seed": str(_i(preferred.get("seed"))),
        "task_id": str(_i(preferred.get("task_id"))),
        "shortlist_size": str(shortlist_size),
        "confidence": f"{confidence:.6f}",
        "top_vs_second_margin": f"{abs(score_gap):.6f}",
        "top_vs_backbone_margin": f"{_f(preferred.get('top_vs_backbone_margin')):.6f}",
        "original_candidate_id": str(rejected.get("candidate_id", f"rejected_{pair_index}")),
        "reranked_candidate_id": str(preferred.get("candidate_id", f"preferred_{pair_index}")),
        "accepted_by_mode": "1",
        "local_success": "1",
        "local_full_physics_safe": "1",
        "label_intervention_success": "1",
        "label_should_reject": "0",
        "label_uncertain_or_low_gain": "0",
        "overload_improvement": f"{max(overload_delta, 0.0):.6f}",
        "max_loading_improvement": f"{max(proxy_loading_delta, 0.0):.6f}",
        "voltage_improvement": f"{max(proxy_voltage_delta, 0.0):.6f}",
        "reward_improvement": f"{reward_proxy:.6f}",
        "risk_bucket": buckets["risk_bucket"],
        "transfer_bucket": buckets["transfer_bucket"],
        "margin_bucket": buckets["margin_bucket"],
        "shortlist_bucket": "shortlist_ge4" if shortlist_size >= 4 else f"shortlist_{shortlist_size}",
        "outcome_category": "scorer_rank_distillation",
    }


def make_scorer_critic_row(
    preferred: Dict[str, Any],
    rejected: Dict[str, Any],
    shortlist_size: int,
    pair_index: int,
) -> Dict[str, str] | None:
    src = scorer_pair_to_intervention_like_row(preferred, rejected, shortlist_size, pair_index)
    row = intervention_to_critic_row(
        src,
        DATA_ROOT,
        infer_labels_from_outcome=False,
        include_low_gain_as_reject=False,
    )
    if not row:
        return None
    row["hard_negative_type"] = "safe_shortlist_rank_distillation"
    row["case_id"] = f"{src['case_id']}_tracepair{pair_index}"
    context = f"{row['case_id']}|{row['preferred_candidate_id']}|{row['rejected_candidate_id']}"
    row["task_snapshot_sha"] = _sha("trace_task|" + context)
    row["candidate_bundle_sha"] = _sha("trace_candidate|" + context)
    row["base_plan_sha"] = _sha("trace_base|" + context)
    return row


def build_rows_from_scorer(rows: Sequence[Dict[str, Any]], max_pairs_per_task: int) -> Tuple[List[Dict[str, str]], Counter]:
    grouped: Dict[Tuple[str, int, int], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row.get("case_id")), _i(row.get("seed")), _i(row.get("task_id")))].append(row)
    out: List[Dict[str, str]] = []
    counts: Counter = Counter()
    pair_index = 0
    for (_case_id, _seed, _task_id), group in grouped.items():
        ranked = sorted(group, key=lambda r: (_i(r.get("rank"), 9999), -_f(r.get("sidecar_margin_score"))))
        shortlist_size = len(ranked)
        if shortlist_size < 2:
            continue
        pair_budget = max(int(max_pairs_per_task), 1)
        used = 0
        for left_idx in range(shortlist_size):
            for right_idx in range(left_idx + 1, shortlist_size):
                preferred = ranked[left_idx]
                rejected = ranked[right_idx]
                if str(preferred.get("candidate_id")) == str(rejected.get("candidate_id")):
                    continue
                pair_index += 1
                converted = make_scorer_critic_row(preferred, rejected, shortlist_size, pair_index)
                if converted:
                    out.append(converted)
                    counts["safe_shortlist_rank_distillation"] += 1
                    used += 1
                if used >= pair_budget:
                    break
            if used >= pair_budget:
                break
    return out, counts


def build_intervention_rows(intervention_csv: Path, feeders: Iterable[str]) -> Tuple[Dict[str, List[Dict[str, str]]], Counter]:
    by_feeder: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    counts: Counter = Counter()
    if not intervention_csv.exists():
        return by_feeder, counts
    allowed = set(feeders)
    for row in read_csv_rows(intervention_csv):
        feeder = row.get("feeder_group", "")
        if feeder not in allowed:
            continue
        converted = intervention_to_critic_row(
            row,
            DATA_ROOT,
            infer_labels_from_outcome=True,
            include_low_gain_as_reject=True,
        )
        if converted:
            by_feeder[feeder].append(converted)
            counts[str(converted.get("hard_negative_type", "intervention"))] += 1
    return by_feeder, counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal-run-dir", default=None)
    parser.add_argument("--sample-root", required=True)
    parser.add_argument("--feeders", default=None)
    parser.add_argument("--max-pairs-per-task", type=int, default=10)
    parser.add_argument("--min-rows", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    formal_dir = Path(args.formal_run_dir) if args.formal_run_dir else latest_formal_run()
    all_feed_dirs = sorted([p.name for p in DATA_ROOT.glob("馈线组*") if p.is_dir()], key=feeder_sort_key)
    selected = parse_feeders(args.feeders) or all_feed_dirs
    selected = [f for f in selected if f in set(all_feed_dirs)]
    sample_root = Path(args.sample_root)
    intervention_csv = formal_dir / "conditional" / "sidecar_interventions_after_gate.csv"
    intervention_by_feeder, intervention_counts = build_intervention_rows(intervention_csv, selected)

    scorer_by_feeder: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for run_path in sorted((formal_dir / "runs").glob("*softshield_v2*.json")):
        payload = load_json(run_path)
        rows = normalize_run_scorer_rows(run_path, payload)
        for row in rows:
            feeder = str(row.get("feeder_group", ""))
            if feeder in selected:
                scorer_by_feeder[feeder].append(row)

    status_rows: List[Dict[str, Any]] = []
    total_rows = 0
    total_counts: Counter = Counter(intervention_counts)
    for feeder in selected:
        scorer_rows, scorer_counts = build_rows_from_scorer(
            scorer_by_feeder.get(feeder, []),
            max_pairs_per_task=args.max_pairs_per_task,
        )
        merged = list(scorer_rows) + list(intervention_by_feeder.get(feeder, []))
        out_dir = sample_root / "sample_banks" / feeder / "raw_critic_dataset" / "dataset"
        out_csv = out_dir / "critic_v2_dataset.csv"
        status = "completed"
        reason = ""
        if out_csv.exists() and not args.overwrite:
            status = "skipped_existing_dataset"
            reason = "exists_without_overwrite"
        elif len(merged) < int(args.min_rows):
            status = "insufficient_rows"
            reason = f"rows={len(merged)}<min_rows={args.min_rows}"
        else:
            splits = split_rows(merged, args.seed)
            write_csv(out_csv, merged)
            write_csv(out_dir / "critic_v2_dataset_train.csv", splits["train"])
            write_csv(out_dir / "critic_v2_dataset_val.csv", splits["val"])
            write_csv(out_dir / "critic_v2_dataset_test.csv", splits["test"])
            hard_counts = Counter(row.get("hard_negative_type", "") for row in merged)
            summary = {
                "feeder_group": feeder,
                "dataset_path": str(out_csv),
                "row_count": len(merged),
                "split_counts": {name: len(rows) for name, rows in splits.items()},
                "source_formal_run": str(formal_dir),
                "dataset_type": "critic_v2_multitask",
                "label_sources": [
                    "safe-shortlist scorer rank distillation from formal run scorer_rows",
                    "full-physics-gated sidecar intervention consequences where available",
                ],
                "hard_negative_types": dict(hard_counts),
                "claim_boundary": "feeder-wise GLM sidecar training data; not a new full-physics benchmark",
            }
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "critic_v2_dataset_summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        total_rows += len(merged)
        total_counts.update(scorer_counts)
        status_rows.append(
            {
                "feeder_group": feeder,
                "scorer_source_rows": len(scorer_by_feeder.get(feeder, [])),
                "scorer_pair_rows": len(scorer_rows),
                "intervention_pair_rows": len(intervention_by_feeder.get(feeder, [])),
                "total_rows": len(merged),
                "dataset_path": str(out_csv),
                "status": status,
                "reason": reason,
            }
        )

    report_dir = sample_root / "trace_distilled_dataset_report"
    write_csv_rows(report_dir / "trace_distilled_dataset_status.csv", status_rows)
    summary = {
        "formal_run_dir": str(formal_dir),
        "sample_root": str(sample_root),
        "selected_feeder_count": len(selected),
        "completed_feeder_count": sum(1 for r in status_rows if r["status"] == "completed"),
        "insufficient_feeder_count": sum(1 for r in status_rows if r["status"] == "insufficient_rows"),
        "total_rows": total_rows,
        "hard_negative_type_counts": dict(total_counts),
        "status_csv": str(report_dir / "trace_distilled_dataset_status.csv"),
        "important_boundary": "This builds enough GLM sidecar supervision from existing formal traces; it is not a new full-physics candidate sweep.",
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "trace_distilled_dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
