#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit 402 hard-seed candidate diversity before and after candidate expansion."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

CURRENT_DIR = Path(__file__).resolve().parent
DN_DIR = CURRENT_DIR.parent
PROJECT_ROOT = DN_DIR.parent
LLM_DIR = PROJECT_ROOT / "LLM_GP_Project"

for path in (DN_DIR, PROJECT_ROOT, LLM_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from run_method_effectiveness_benchmark import (  # noqa: E402
    CRITIC_TOP_K,
    DEFAULT_EVAL_WINDOW_DAYS,
    TARGET_HORIZON_DAYS,
    build_candidate_bundle,
    build_proxy_task_snapshot,
    local_candidate_score,
    prefilter_candidates,
)
from utils.llm_context import build_risk_context  # noqa: E402


BASELINE_SCHEDULE_CONTEXT_PLANNER = (
    PROJECT_ROOT
    / "reports"
    / "critic_v2_schedule_context_20260420_163500"
    / "planner_level_results.csv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit hard-seed candidate diversity on 402")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-dir", default=str(DN_DIR))
    parser.add_argument(
        "--critic-ckpt",
        default=str(PROJECT_ROOT / "reports" / "critic_v2_20260420_040500" / "training" / "best_model"),
    )
    parser.add_argument(
        "--baseline-planner-csv",
        default=str(BASELINE_SCHEDULE_CONTEXT_PLANNER),
    )
    parser.add_argument("--seeds", nargs="*", type=int, default=[11, 23, 37, 59, 83])
    parser.add_argument("--top-k", type=int, default=CRITIC_TOP_K)
    return parser.parse_args()


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def load_csv_rows(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _candidate_risk(structured: Dict[str, Any]) -> float:
    converge_prob = _safe_float(structured.get("precheck_convergence_proxy"), 0.5)
    min_voltage = _safe_float(structured.get("local_min_voltage_proxy"), 1.0)
    max_loading = _safe_float(structured.get("local_max_loading_proxy"), 0.0)
    conflict_count = int(structured.get("partial_schedule_conflict_count", 0))
    voltage_risk = max(0.0, min((abs(min_voltage - 1.0) - 0.01) / 0.06, 1.0))
    overload_risk = max(0.0, min((max_loading - 90.0) / 70.0, 1.0))
    conflict_risk = max(0.0, min(conflict_count / 4.0, 1.0))
    return (
        0.44 * max(0.0, 1.0 - converge_prob)
        + 0.24 * voltage_risk
        + 0.24 * overload_risk
        + 0.08 * conflict_risk
    )


def _loadings_from_structured(structured: Dict[str, Any]) -> Tuple[float, float]:
    return (
        _safe_float(structured.get("local_max_loading_proxy"), 0.0),
        _safe_float(structured.get("local_min_voltage_proxy"), 1.0),
    )


def _baseline_intervention_task_risk_spans(path: Path) -> Dict[Tuple[int, int], float]:
    if not path.exists():
        return {}
    rows = load_csv_rows(path)
    spans: Dict[Tuple[int, int], List[float]] = {}
    for row in rows:
        if row.get("method_name") != "critic_v2":
            continue
        seed = int(row["seed"])
        examples = json.loads(row.get("critic_intervention_examples", "[]") or "[]")
        for item in examples:
            task_id = int(item.get("task_id", -1))
            if task_id < 0:
                continue
            spans.setdefault((seed, task_id), []).append(_safe_float(item.get("risk_span"), 0.0))
    return {
        key: float(statistics.mean(values))
        for key, values in spans.items()
        if values
    }


def _topk_stats(
    task: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    eval_total_slots: int,
    planning_start_date: Optional[str],
    load_data: Optional[Dict[str, Any]],
    top_k: int,
) -> Dict[str, Any]:
    regular = [candidate for candidate in candidates if not candidate.get("is_skip", False)]
    if not regular:
        return {
            "topk_candidate_count": 0,
            "topk_risk_span": 0.0,
            "topk_loading_range": 0.0,
            "topk_voltage_range": 0.0,
            "topk_unique_transfer_indices": 0,
            "topk_nearly_identical_proxy": True,
        }
    base_scored = [
        (
            local_candidate_score(
                task=task,
                candidate=candidate,
                eval_total_slots=eval_total_slots,
                selected_intervals=[],
                scheduled_tasks=[],
                q_values={},
                predictor=None,
                planning_start_date=planning_start_date,
            ),
            candidate,
        )
        for candidate in regular
    ]
    base_scored.sort(key=lambda item: (item[0], item[1]["candidate_id"]), reverse=True)
    top_regular = [candidate for _, candidate in base_scored[:top_k]]

    risk_scores: List[float] = []
    loading_values: List[float] = []
    voltage_values: List[float] = []
    transfer_indices: List[int] = []
    for candidate in top_regular:
        context = build_risk_context(
            task,
            time_slot=int(candidate.get("start_slot", 0)),
            transfer_option=int(candidate.get("transfer_idx", 0)),
            load_data=load_data,
            scheduled_tasks=[],
            overlap_intervals=[],
            planning_start_date=planning_start_date,
        )
        structured = dict(context.get("structured") or {})
        risk_scores.append(_candidate_risk(structured))
        loading_proxy, voltage_proxy = _loadings_from_structured(structured)
        loading_values.append(loading_proxy)
        voltage_values.append(voltage_proxy)
        transfer_indices.append(int(candidate.get("transfer_idx", 0)))

    loading_range = max(loading_values) - min(loading_values) if loading_values else 0.0
    voltage_range = max(voltage_values) - min(voltage_values) if voltage_values else 0.0
    return {
        "topk_candidate_count": len(top_regular),
        "topk_risk_span": max(risk_scores) - min(risk_scores) if risk_scores else 0.0,
        "topk_loading_range": loading_range,
        "topk_voltage_range": voltage_range,
        "topk_unique_transfer_indices": len(set(transfer_indices)),
        "topk_nearly_identical_proxy": bool(loading_range < 5.0 and voltage_range < 0.01),
    }


def _aggregate_policy(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}
    return {
        "task_count": len(rows),
        "median_unique_start_slots": float(statistics.median(row["unique_start_slots"] for row in rows)),
        "median_unique_transfer_indices": float(statistics.median(row["unique_transfer_indices"] for row in rows)),
        "median_candidate_count": float(statistics.median(row["candidate_count"] for row in rows)),
        "mean_topk_risk_span": float(statistics.mean(row["topk_risk_span"] for row in rows)),
        "mean_topk_loading_range": float(statistics.mean(row["topk_loading_range"] for row in rows)),
        "mean_topk_voltage_range": float(statistics.mean(row["topk_voltage_range"] for row in rows)),
        "nearly_identical_topk_ratio": float(
            sum(1 for row in rows if row["topk_nearly_identical_proxy"]) / max(len(rows), 1)
        ),
    }


def build_rows(args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], Dict[Tuple[int, int], float]]:
    baseline_risk_spans = _baseline_intervention_task_risk_spans(Path(args.baseline_planner_csv))
    rows: List[Dict[str, Any]] = []
    for seed in args.seeds:
        task_snapshot, metadata = build_proxy_task_snapshot(
            data_dir=args.data_dir,
            system_name="yantian_402",
            seed=int(seed),
            eval_window_days=DEFAULT_EVAL_WINDOW_DAYS,
            planning_horizon_days=TARGET_HORIZON_DAYS,
        )
        load_data = metadata.get("load_data")
        for candidate_policy in ("legacy", "expanded"):
            bundle = build_candidate_bundle(
                task_snapshot=task_snapshot,
                data_dir=args.data_dir,
                eval_window_days=DEFAULT_EVAL_WINDOW_DAYS,
                planning_horizon_days=TARGET_HORIZON_DAYS,
                planning_start_date=metadata["planning_start_date"],
                candidate_policy=candidate_policy,
            )
            eval_total_slots = int(bundle["eval_total_slots"])
            planning_start_date = bundle.get("planning_start_date")
            task_by_id = {int(task["task_id"]): task for task in task_snapshot}
            for task_id, task in task_by_id.items():
                raw_candidates = list(bundle["candidates_by_task"][str(task_id)])
                filtered_candidates = prefilter_candidates(
                    task=task,
                    candidates=list(raw_candidates),
                    predictor=None,
                    total_slots=eval_total_slots,
                    overlap_intervals=[],
                    planning_start_date=planning_start_date,
                )
                regular_raw = [candidate for candidate in raw_candidates if not candidate.get("is_skip", False)]
                topk_stats = _topk_stats(
                    task=task,
                    candidates=filtered_candidates,
                    eval_total_slots=eval_total_slots,
                    planning_start_date=planning_start_date,
                    load_data=load_data,
                    top_k=args.top_k,
                )
                rows.append(
                    {
                        "seed": int(seed),
                        "case_id": f"yantian_402_seed{seed}",
                        "policy": candidate_policy,
                        "task_id": int(task_id),
                        "priority": int(task.get("priority", 0)),
                        "duration_h": int(task.get("duration_h", task.get("duration", 0))),
                        "candidate_count": len(raw_candidates),
                        "filtered_candidate_count": len(filtered_candidates),
                        "regular_candidate_count": len(regular_raw),
                        "unique_start_slots": len({int(candidate.get("start_slot", -1)) for candidate in regular_raw}),
                        "unique_transfer_indices": len({int(candidate.get("transfer_idx", 0)) for candidate in regular_raw}),
                        **topk_stats,
                        "baseline_schedule_context_risk_span": _safe_float(
                            baseline_risk_spans.get((int(seed), int(task_id))),
                            0.0,
                        ),
                    }
                )
    return rows, baseline_risk_spans


def build_summary(
    rows: Sequence[Dict[str, Any]],
    baseline_risk_spans: Dict[Tuple[int, int], float],
) -> Dict[str, Any]:
    grouped: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
    by_policy: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((int(row["seed"]), str(row["policy"])), []).append(row)
        by_policy.setdefault(str(row["policy"]), []).append(row)

    seed_summary: Dict[str, Dict[str, Any]] = {}
    for (seed, policy), items in grouped.items():
        seed_summary.setdefault(str(seed), {})[policy] = _aggregate_policy(items)

    overall_by_policy = {
        policy: _aggregate_policy(items)
        for policy, items in by_policy.items()
    }

    expanded_rows = by_policy.get("expanded", [])
    legacy_rows = by_policy.get("legacy", [])
    expanded_lookup = {
        (int(row["seed"]), int(row["task_id"])): row
        for row in expanded_rows
    }
    intervention_current_values = []
    intervention_baseline_values = []
    for key, baseline_value in baseline_risk_spans.items():
        expanded = expanded_lookup.get(key)
        if expanded is None:
            continue
        intervention_current_values.append(_safe_float(expanded["topk_risk_span"], 0.0))
        intervention_baseline_values.append(_safe_float(baseline_value, 0.0))

    risk_span_ratio = 0.0
    if intervention_baseline_values and statistics.mean(intervention_baseline_values) > 0:
        risk_span_ratio = float(
            statistics.mean(intervention_current_values) / statistics.mean(intervention_baseline_values)
        )

    acceptance = {
        "median_unique_start_slots_ge_6": bool(
            overall_by_policy.get("expanded", {}).get("median_unique_start_slots", 0.0) >= 6.0
        ),
        "median_unique_transfer_indices_ge_4": bool(
            overall_by_policy.get("expanded", {}).get("median_unique_transfer_indices", 0.0) >= 4.0
        ),
        "intervention_task_mean_topk_risk_span_ratio_ge_2x": bool(risk_span_ratio >= 2.0),
    }

    return {
        "audit_scope": {
            "system": "yantian_402",
            "seeds": sorted({int(row["seed"]) for row in rows}),
            "policies": ["legacy", "expanded"],
        },
        "overall_by_policy": overall_by_policy,
        "per_seed": seed_summary,
        "comparison": {
            "legacy_to_expanded_mean_topk_risk_span_ratio": float(
                overall_by_policy.get("expanded", {}).get("mean_topk_risk_span", 0.0)
                / max(overall_by_policy.get("legacy", {}).get("mean_topk_risk_span", 1e-9), 1e-9)
            ),
            "legacy_to_expanded_mean_topk_loading_range_ratio": float(
                overall_by_policy.get("expanded", {}).get("mean_topk_loading_range", 0.0)
                / max(overall_by_policy.get("legacy", {}).get("mean_topk_loading_range", 1e-9), 1e-9)
            ),
            "legacy_to_expanded_nearly_identical_ratio_delta": float(
                overall_by_policy.get("expanded", {}).get("nearly_identical_topk_ratio", 0.0)
                - overall_by_policy.get("legacy", {}).get("nearly_identical_topk_ratio", 0.0)
            ),
            "intervention_task_mean_topk_risk_span_current": float(
                statistics.mean(intervention_current_values) if intervention_current_values else 0.0
            ),
            "intervention_task_mean_topk_risk_span_schedule_context_baseline": float(
                statistics.mean(intervention_baseline_values) if intervention_baseline_values else 0.0
            ),
            "intervention_task_mean_topk_risk_span_ratio_vs_schedule_context": risk_span_ratio,
        },
        "acceptance": acceptance,
    }


def build_report(summary: Dict[str, Any]) -> str:
    overall = summary["overall_by_policy"]
    comparison = summary["comparison"]
    lines = [
        "# Candidate Diversity Audit",
        "",
        "## Scope",
        f"- system: `{summary['audit_scope']['system']}`",
        f"- seeds: `{summary['audit_scope']['seeds']}`",
        f"- policies: `{summary['audit_scope']['policies']}`",
        "",
        "## Overall",
    ]
    for policy in ("legacy", "expanded"):
        metrics = overall.get(policy, {})
        lines.extend(
            [
                f"### {policy}",
                f"- median_unique_start_slots: `{metrics.get('median_unique_start_slots', 0.0):.2f}`",
                f"- median_unique_transfer_indices: `{metrics.get('median_unique_transfer_indices', 0.0):.2f}`",
                f"- median_candidate_count: `{metrics.get('median_candidate_count', 0.0):.2f}`",
                f"- mean_topk_risk_span: `{metrics.get('mean_topk_risk_span', 0.0):.6f}`",
                f"- mean_topk_loading_range: `{metrics.get('mean_topk_loading_range', 0.0):.6f}`",
                f"- mean_topk_voltage_range: `{metrics.get('mean_topk_voltage_range', 0.0):.6f}`",
                f"- nearly_identical_topk_ratio: `{metrics.get('nearly_identical_topk_ratio', 0.0):.4f}`",
            ]
        )
    lines.extend(
        [
            "",
            "## Comparison",
            f"- expanded_vs_legacy_topk_risk_span_ratio: `{comparison['legacy_to_expanded_mean_topk_risk_span_ratio']:.4f}`",
            f"- expanded_vs_legacy_topk_loading_range_ratio: `{comparison['legacy_to_expanded_mean_topk_loading_range_ratio']:.4f}`",
            f"- expanded_vs_legacy_nearly_identical_ratio_delta: `{comparison['legacy_to_expanded_nearly_identical_ratio_delta']:.4f}`",
            f"- intervention_task_mean_topk_risk_span_current: `{comparison['intervention_task_mean_topk_risk_span_current']:.6f}`",
            f"- intervention_task_mean_topk_risk_span_schedule_context_baseline: `{comparison['intervention_task_mean_topk_risk_span_schedule_context_baseline']:.6f}`",
            f"- intervention_task_mean_topk_risk_span_ratio_vs_schedule_context: `{comparison['intervention_task_mean_topk_risk_span_ratio_vs_schedule_context']:.4f}`",
            "",
            "## Acceptance",
        ]
    )
    for key, value in summary["acceptance"].items():
        lines.append(f"- {key}: `{value}`")
    lines.append("")
    lines.append("## Per Seed")
    for seed, policies in summary["per_seed"].items():
        lines.append(f"### seed{seed}")
        for policy in ("legacy", "expanded"):
            metrics = policies.get(policy, {})
            lines.append(
                f"- {policy}: start_slots={metrics.get('median_unique_start_slots', 0.0):.2f}, "
                f"transfer_indices={metrics.get('median_unique_transfer_indices', 0.0):.2f}, "
                f"risk_span={metrics.get('mean_topk_risk_span', 0.0):.6f}, "
                f"loading_range={metrics.get('mean_topk_loading_range', 0.0):.6f}"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows, baseline_risk_spans = build_rows(args)
    summary = build_summary(rows, baseline_risk_spans)
    write_csv(output_dir / "candidate_diversity_rows.csv", rows)
    write_json(output_dir / "candidate_diversity_summary.json", summary)
    (output_dir / "candidate_diversity_report.md").write_text(build_report(summary), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
