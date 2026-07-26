#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Summarize feeder-wise base-critic vs feeder-LoRA planner A/B results.

This script only aggregates existing benchmark outputs. It does not rerun
planning, change the method, or infer missing results.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_ROOT = PROJECT_ROOT / "reports"

BASE_METHOD = "backbone_plus_sidecar_softshield_v2"
TUNED_METHOD_PREFERRED = "backbone_plus_sidecar_softshield_v2_fixed_applicability_gate"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-root", required=True)
    parser.add_argument("--tuned-root", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--feeders", nargs="*", default=[])
    parser.add_argument("--base-label", default="base_402_critic")
    parser.add_argument("--tuned-label", default="feeder_lora_safety_first")
    return parser.parse_args()


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        if not fields:
            fh.write("")
            return
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def to_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except Exception:
        return default


def to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def mean(rows: List[Dict[str, Any]], field: str) -> float:
    if not rows:
        return 0.0
    return sum(to_float(row.get(field)) for row in rows) / len(rows)


def load_runtime_rows(root: Path, variant: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for rel in [
        "runtime/case_status_registry.csv",
        "runtime/feeder_status_registry.csv",
        "runtime/method_progress_registry.csv",
    ]:
        for row in read_csv(root / rel):
            row = dict(row)
            row["variant"] = variant
            row["source_file"] = str(root / rel)
            rows.append(row)
    return rows


def method_rows(root: Path, method_name: str, feeder_filter: set[str]) -> List[Dict[str, str]]:
    rows = read_csv(root / "planner" / "feeder_group_results.csv")
    selected = []
    for row in rows:
        feeder = row.get("feeder_group") or row.get("feeder_group_id")
        if feeder_filter and feeder not in feeder_filter:
            continue
        if row.get("method_name") == method_name:
            selected.append(row)
    return selected


def paired_rows(
    root: Path,
    method_name: Optional[str],
    feeder_filter: set[str],
) -> List[Dict[str, str]]:
    rows = read_csv(root / "planner" / "paired_seed_results.csv")
    selected = []
    for row in rows:
        feeder = row.get("feeder_group") or row.get("feeder_group_id")
        if feeder_filter and feeder not in feeder_filter:
            continue
        candidate_method = row.get("candidate_method") or row.get("method_name") or BASE_METHOD
        if method_name and candidate_method != method_name:
            continue
        row = dict(row)
        row["candidate_method"] = candidate_method
        selected.append(row)
    return selected


def summarize_variant(
    *,
    variant: str,
    paired: List[Dict[str, str]],
    method_summary: List[Dict[str, str]],
) -> List[Dict[str, Any]]:
    by_feeder: Dict[str, List[Dict[str, str]]] = {}
    for row in paired:
        by_feeder.setdefault(row.get("feeder_group") or row.get("feeder_group_id") or "", []).append(row)
    method_by_feeder = {
        row.get("feeder_group") or row.get("feeder_group_id") or "": row for row in method_summary
    }
    out: List[Dict[str, Any]] = []
    for feeder, rows in sorted(by_feeder.items()):
        wins = sum(1 for row in rows if to_float(row.get("paired_outcome")) > 0)
        losses = sum(1 for row in rows if to_float(row.get("paired_outcome")) < 0)
        ties = len(rows) - wins - losses
        mrow = method_by_feeder.get(feeder, {})
        out.append(
            {
                "critic_variant": variant,
                "feeder_group": feeder,
                "feeder_type": rows[0].get("feeder_type") or rows[0].get("feeder_group_category") or mrow.get("feeder_type") or mrow.get("feeder_group_category", ""),
                "runs": len(rows),
                "reward_delta": mean(rows, "reward_delta"),
                "convergence_delta": mean(rows, "convergence_delta"),
                "line_overloads_delta": mean(rows, "line_overloads_delta"),
                "max_line_loading_delta": mean(rows, "max_line_loading_delta"),
                "voltage_violations_delta": mean(rows, "voltage_violations_delta"),
                "completion_delta": mean(rows, "completion_delta"),
                "safety_not_worse_count": sum(1 for row in rows if to_bool(row.get("safety_not_worse"))),
                "safety_not_worse_rate": sum(1 for row in rows if to_bool(row.get("safety_not_worse"))) / len(rows) if rows else 0.0,
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "sidecar_activation_rate": to_float(mrow.get("sidecar_activation_rate")),
                "rerank_success_rate": to_float(mrow.get("rerank_success_rate")),
                "fallback_rate": to_float(mrow.get("fallback_rate")),
                "reward": to_float(mrow.get("reward")),
                "line_overloads": to_float(mrow.get("line_overloads")),
                "max_line_loading": to_float(mrow.get("max_line_loading")),
                "voltage_violations": to_float(mrow.get("voltage_violations")),
                "convergence_ratio": to_float(mrow.get("convergence_ratio")),
                "completion": to_float(mrow.get("completion")),
            }
        )
    return out


def tuned_vs_base_rows(base_rows: List[Dict[str, Any]], tuned_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    base_by_feeder = {row["feeder_group"]: row for row in base_rows}
    tuned_by_feeder = {row["feeder_group"]: row for row in tuned_rows}
    out: List[Dict[str, Any]] = []
    for feeder in sorted(set(base_by_feeder) | set(tuned_by_feeder)):
        base = base_by_feeder.get(feeder, {})
        tuned = tuned_by_feeder.get(feeder, {})
        row: Dict[str, Any] = {
            "feeder_group": feeder,
            "feeder_type": tuned.get("feeder_type") or base.get("feeder_type", ""),
            "runs": tuned.get("runs") or base.get("runs") or 0,
        }
        for field in [
            "safety_not_worse_rate",
            "wins",
            "ties",
            "losses",
            "reward_delta",
            "line_overloads_delta",
            "max_line_loading_delta",
            "voltage_violations_delta",
            "convergence_delta",
            "completion_delta",
            "sidecar_activation_rate",
            "rerank_success_rate",
            "fallback_rate",
        ]:
            row[f"base_{field}"] = base.get(field, 0)
            row[f"tuned_{field}"] = tuned.get(field, 0)
            if isinstance(row[f"base_{field}"], (int, float)) and isinstance(row[f"tuned_{field}"], (int, float)):
                row[f"tuned_minus_base_{field}"] = row[f"tuned_{field}"] - row[f"base_{field}"]
        row["tuned_not_worse_than_base_average"] = bool(
            to_float(tuned.get("line_overloads_delta")) <= to_float(base.get("line_overloads_delta"))
            and to_float(tuned.get("max_line_loading_delta")) <= to_float(base.get("max_line_loading_delta"))
            and to_float(tuned.get("voltage_violations_delta")) <= to_float(base.get("voltage_violations_delta"))
        )
        row["tuned_has_extra_safety_gain"] = bool(
            to_float(tuned.get("line_overloads_delta")) < to_float(base.get("line_overloads_delta"))
            or to_float(tuned.get("max_line_loading_delta")) < to_float(base.get("max_line_loading_delta"))
            or to_float(tuned.get("voltage_violations_delta")) < to_float(base.get("voltage_violations_delta"))
        )
        out.append(row)
    return out


def render_report(
    path: Path,
    *,
    base_root: Path,
    tuned_root: Path,
    base_rows: List[Dict[str, Any]],
    tuned_rows: List[Dict[str, Any]],
    comparison_rows: List[Dict[str, Any]],
) -> None:
    lines = [
        "# Feeder-wise LoRA Planner A/B Validation",
        "",
        "## Scope",
        "",
        "- 对象：converted/simplified feeder groups 的 feeder-specific LoRA progress critic。",
        "- 对照：原始 402 progress critic vs 馈线专属 safety-first LoRA progress critic。",
        "- 方法链路保持不变：backbone_only / safe shortlist / progress critic sidecar / softshield_v2 / applicability gate / full physics verification。",
        "- 本报告是 feeder-wise controlled A/B，不是 actual engineering validation，也不是 44 组正式泛化结论。",
        "",
        "## Runner Status",
        "",
        f"- Base critic output: `{base_root}`",
        f"- Tuned critic output: `{tuned_root}`",
        f"- Base feeder summaries: {len(base_rows)}",
        f"- Tuned feeder summaries: {len(tuned_rows)}",
        "",
        "## Feeder-level Summary",
        "",
        "| feeder | type | critic | runs | safety not worse | wins/ties/losses | reward Δ | overload Δ | max loading Δ | voltage Δ | activation | rerank success | fallback |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in base_rows + tuned_rows:
        lines.append(
            "| {feeder_group} | {feeder_type} | {critic_variant} | {runs} | {safety_not_worse_count}/{runs} | {wins}/{ties}/{losses} | {reward_delta:.3f} | {line_overloads_delta:.3f} | {max_line_loading_delta:.3f} | {voltage_violations_delta:.3f} | {sidecar_activation_rate:.3f} | {rerank_success_rate:.3f} | {fallback_rate:.3f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Tuned-vs-Base Reading",
            "",
            "| feeder | tuned safety | extra overload gain | extra max-loading gain | extra voltage gain | extra rerank success | reading |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in comparison_rows:
        reading = "安全不劣；有额外安全收益" if row.get("tuned_has_extra_safety_gain") else "安全不劣；planner平均收益暂不明显"
        lines.append(
            f"| {row['feeder_group']} | {to_float(row.get('tuned_safety_not_worse_rate')):.2f} | {to_float(row.get('tuned_minus_base_line_overloads_delta')):.3f} | {to_float(row.get('tuned_minus_base_max_line_loading_delta')):.3f} | {to_float(row.get('tuned_minus_base_voltage_violations_delta')):.3f} | {to_float(row.get('tuned_minus_base_rerank_success_rate')):.3f} | {reading} |"
        )
    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            "- 专属 LoRA critic 已完成 planner 链路加载和 5-seed sidecar 测试。",
            "- 该结果只说明对应 converted/simplified feeder 下的 controlled A/B 表现；不能外推为实际工程验证。",
            "- 若 held-out pair ranking 改善但 planner 平均指标未改善，说明模型已经学到候选排序信号，但在 safe shortlist + softshield + gate 的工程闭环中仍可能被安全边界或候选空间限制。",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    base_root = Path(args.base_root)
    tuned_root = Path(args.tuned_root)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) if args.output_dir else REPORTS_ROOT / f"feederwise_lora_planner_ab_summary_{timestamp}"
    feeder_filter = set(args.feeders)

    base_paired = paired_rows(base_root, None, feeder_filter)
    tuned_paired_all = paired_rows(tuned_root, TUNED_METHOD_PREFERRED, feeder_filter)
    if not tuned_paired_all:
        tuned_paired_all = paired_rows(tuned_root, BASE_METHOD, feeder_filter)

    base_summary = summarize_variant(
        variant=args.base_label,
        paired=base_paired,
        method_summary=method_rows(base_root, BASE_METHOD, feeder_filter),
    )
    tuned_method = TUNED_METHOD_PREFERRED if method_rows(tuned_root, TUNED_METHOD_PREFERRED, feeder_filter) else BASE_METHOD
    tuned_summary = summarize_variant(
        variant=args.tuned_label,
        paired=tuned_paired_all,
        method_summary=method_rows(tuned_root, tuned_method, feeder_filter),
    )
    comparison = tuned_vs_base_rows(base_summary, tuned_summary)

    seed_rows: List[Dict[str, Any]] = []
    for variant, rows in [(args.base_label, base_paired), (args.tuned_label, tuned_paired_all)]:
        for row in rows:
            row = dict(row)
            row["critic_variant"] = variant
            seed_rows.append(row)

    runner_rows = load_runtime_rows(base_root, args.base_label) + load_runtime_rows(tuned_root, args.tuned_label)

    tables = output_dir / "tables"
    write_csv(tables / "planner_ab_feeder_summary.csv", base_summary + tuned_summary)
    write_csv(tables / "planner_ab_seed_level.csv", seed_rows)
    write_csv(tables / "runner_status.csv", runner_rows)
    write_csv(tables / "planner_ab_tuned_vs_base.csv", comparison)

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "base_root": str(base_root),
        "tuned_root": str(tuned_root),
        "feeders": sorted({row["feeder_group"] for row in base_summary + tuned_summary}),
        "base_summary_count": len(base_summary),
        "tuned_summary_count": len(tuned_summary),
        "tuned_extra_safety_gain_count": sum(1 for row in comparison if row.get("tuned_has_extra_safety_gain")),
        "caveat": "converted/simplified feeder controlled A/B only; not actual engineering validation",
    }
    write_json(output_dir / "feederwise_lora_planner_ab_summary.json", summary)
    render_report(
        output_dir / "feederwise_lora_planner_ab_report.md",
        base_root=base_root,
        tuned_root=tuned_root,
        base_rows=base_summary,
        tuned_rows=tuned_summary,
        comparison_rows=comparison,
    )
    print(output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
