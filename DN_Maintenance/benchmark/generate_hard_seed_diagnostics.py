#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate focused diagnostics for hard seeds after candidate expansion."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List


DEFAULT_BASELINE = Path(
    "/home/wzseu/JJC_project/fangshibianpai/reports/critic_v2_schedule_context_20260420_163500/planner_level_results.csv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate hard-seed diagnostics for candidate expansion")
    parser.add_argument("--audit-rows", required=True)
    parser.add_argument("--current-planner", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--baseline-planner", default=str(DEFAULT_BASELINE))
    parser.add_argument("--seeds", nargs="*", type=int, default=[59, 83])
    parser.add_argument("--high-loading-threshold", type=float, default=100.0)
    return parser.parse_args()


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _load_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _planner_rows_by_seed(path: Path) -> Dict[int, Dict[str, Any]]:
    rows = _load_csv(path)
    result: Dict[int, Dict[str, Any]] = {}
    for row in rows:
        if row.get("method_name") != "critic_v2":
            continue
        result[int(row["seed"])] = row
    return result


def _intervention_examples(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    return json.loads(row.get("critic_intervention_examples", "[]") or "[]")


def _mean(values: List[float]) -> float:
    return float(statistics.mean(values)) if values else 0.0


def _median(values: List[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


def _share(condition_hits: int, total: int) -> float:
    return float(condition_hits / total) if total else 0.0


def main() -> int:
    args = parse_args()
    audit_rows = _load_csv(Path(args.audit_rows))
    current_planner = _planner_rows_by_seed(Path(args.current_planner))
    baseline_planner = _planner_rows_by_seed(Path(args.baseline_planner))

    diagnostics: Dict[str, Any] = {
        "scope": {
            "seeds": args.seeds,
            "high_loading_threshold": args.high_loading_threshold,
        },
        "by_seed": {},
    }

    for seed in args.seeds:
        legacy_rows = [
            row for row in audit_rows
            if int(row["seed"]) == int(seed) and row["policy"] == "legacy"
        ]
        expanded_rows = [
            row for row in audit_rows
            if int(row["seed"]) == int(seed) and row["policy"] == "expanded"
        ]
        legacy_task_map = {int(row["task_id"]): row for row in legacy_rows}
        expanded_task_map = {int(row["task_id"]): row for row in expanded_rows}

        current_row = current_planner.get(int(seed), {})
        baseline_row = baseline_planner.get(int(seed), {})
        current_examples = _intervention_examples(current_row)
        baseline_examples = _intervention_examples(baseline_row)
        current_task_ids = sorted({int(item.get("task_id", -1)) for item in current_examples if int(item.get("task_id", -1)) >= 0})

        current_intervention_rows = [
            expanded_task_map[task_id]
            for task_id in current_task_ids
            if task_id in expanded_task_map
        ]

        current_high_loading = [
            item for item in current_examples
            if _safe_float((item.get("structured_summary") or {}).get("local_max_loading_proxy"), 0.0) >= args.high_loading_threshold
        ]
        baseline_high_loading = [
            item for item in baseline_examples
            if _safe_float((item.get("structured_summary") or {}).get("local_max_loading_proxy"), 0.0) >= args.high_loading_threshold
        ]

        current_zero_context = [
            item for item in current_examples
            if int((item.get("structured_summary") or {}).get("affected_task_count", 0)) == 0
        ]
        baseline_zero_context = [
            item for item in baseline_examples
            if int((item.get("structured_summary") or {}).get("affected_task_count", 0)) == 0
        ]

        diagnostics["by_seed"][str(seed)] = {
            "candidate_diversity": {
                "legacy": {
                    "median_unique_start_slots": _median([_safe_float(row["unique_start_slots"]) for row in legacy_rows]),
                    "median_unique_transfer_indices": _median([_safe_float(row["unique_transfer_indices"]) for row in legacy_rows]),
                    "mean_topk_risk_span": _mean([_safe_float(row["topk_risk_span"]) for row in legacy_rows]),
                    "mean_topk_loading_range": _mean([_safe_float(row["topk_loading_range"]) for row in legacy_rows]),
                    "mean_topk_voltage_range": _mean([_safe_float(row["topk_voltage_range"]) for row in legacy_rows]),
                },
                "expanded": {
                    "median_unique_start_slots": _median([_safe_float(row["unique_start_slots"]) for row in expanded_rows]),
                    "median_unique_transfer_indices": _median([_safe_float(row["unique_transfer_indices"]) for row in expanded_rows]),
                    "mean_topk_risk_span": _mean([_safe_float(row["topk_risk_span"]) for row in expanded_rows]),
                    "mean_topk_loading_range": _mean([_safe_float(row["topk_loading_range"]) for row in expanded_rows]),
                    "mean_topk_voltage_range": _mean([_safe_float(row["topk_voltage_range"]) for row in expanded_rows]),
                },
            },
            "intervention_focus": {
                "intervention_task_ids": current_task_ids,
                "expanded_intervention_task_mean_topk_risk_span": _mean([_safe_float(row["topk_risk_span"]) for row in current_intervention_rows]),
                "expanded_intervention_task_mean_topk_loading_range": _mean([_safe_float(row["topk_loading_range"]) for row in current_intervention_rows]),
                "expanded_intervention_task_mean_unique_transfer_indices": _mean([_safe_float(row["unique_transfer_indices"]) for row in current_intervention_rows]),
                "baseline_intervention_mean_risk_span": _mean([_safe_float(item.get("risk_span"), 0.0) for item in baseline_examples]),
                "current_high_loading_intervention_share": _share(len(current_high_loading), len(current_examples)),
                "baseline_high_loading_intervention_share": _share(len(baseline_high_loading), len(baseline_examples)),
                "current_distinct_intervention_transfer_idx": len({int(item.get("candidate_transfer_idx", 0)) for item in current_examples}),
                "baseline_distinct_intervention_transfer_idx": len({int(item.get("candidate_transfer_idx", 0)) for item in baseline_examples}),
            },
            "planner_metrics": {
                "current": {
                    "total_reward": _safe_float(current_row.get("total_reward"), 0.0),
                    "voltage_violations": _safe_float(current_row.get("voltage_violations"), 0.0),
                    "line_overloads": _safe_float(current_row.get("line_overloads"), 0.0),
                    "critic_intervention_rate": _safe_float(current_row.get("critic_intervention_rate"), 0.0),
                },
                "baseline_schedule_context": {
                    "total_reward": _safe_float(baseline_row.get("total_reward"), 0.0),
                    "voltage_violations": _safe_float(baseline_row.get("voltage_violations"), 0.0),
                    "line_overloads": _safe_float(baseline_row.get("line_overloads"), 0.0),
                    "critic_intervention_rate": _safe_float(baseline_row.get("critic_intervention_rate"), 0.0),
                },
            },
            "judgement": {
                "risk_span_increased_vs_legacy": _mean([_safe_float(row["topk_risk_span"]) for row in expanded_rows]) > _mean([_safe_float(row["topk_risk_span"]) for row in legacy_rows]),
                "loading_range_increased_vs_legacy": _mean([_safe_float(row["topk_loading_range"]) for row in expanded_rows]) > _mean([_safe_float(row["topk_loading_range"]) for row in legacy_rows]),
                "transfer_diversity_increased_vs_legacy": _median([_safe_float(row["unique_transfer_indices"]) for row in expanded_rows]) > _median([_safe_float(row["unique_transfer_indices"]) for row in legacy_rows]),
                "high_loading_intervention_share_increased": _share(len(current_high_loading), len(current_examples)) >= _share(len(baseline_high_loading), len(baseline_examples)),
                "seed83_zero_context_intervention_share_decreased": (
                    _share(len(current_zero_context), len(current_examples)) < _share(len(baseline_zero_context), len(baseline_examples))
                    if int(seed) == 83
                    else None
                ),
            },
        }

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
