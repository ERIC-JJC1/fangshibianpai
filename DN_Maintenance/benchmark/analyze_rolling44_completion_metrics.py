#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Post-run audit and intuitive metrics for rolling feeder44 validation.

This script does not rerun planning or physics.  It reads an existing formal
rolling-feeder44 report directory and produces:

- completion / skipped-feeder diagnostics;
- method-vs-static safety and stability metrics;
- feeder-type summaries for plotting;
- sidecar decision-difference diagnostics;
- a targeted rerun plan for physics_slow feeders.

The output is intended for paper/report figures while preserving the strict
boundary that these are converted/simplified feeder-group results under
synthetic forecast uncertainty, not actual engineering validation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = PROJECT_ROOT / "reports" / "rolling_feeder44_20260508_003806"
METHOD_STATIC = "static_15d_backbone"
METHOD_ROLLING = "rolling_15_7_3_backbone"
METHOD_SAFETY_SIDECAR = "rolling_15_7_3_uncertainty_aware_sidecar"
METHOD_BALANCED = "rolling_15_7_3_uncertainty_aware_sidecar_cost_balanced"
PRIMARY_METHODS = [METHOD_ROLLING, METHOD_SAFETY_SIDECAR, METHOD_BALANCED]


def parse_args() -> argparse.Namespace:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(description="Analyze rolling feeder44 completion and method metrics")
    parser.add_argument("--source-dir", default=str(DEFAULT_SOURCE))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "reports" / f"rolling44_completion_metrics_{timestamp}"))
    return parser.parse_args()


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def f(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        val = float(value)
        if math.isnan(val) or math.isinf(val):
            return default
        return val
    except Exception:
        return default


def as_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def mean(values: Iterable[float]) -> float:
    vals = [v for v in values if not math.isnan(v)]
    return sum(vals) / len(vals) if vals else 0.0


def pct(value: float) -> float:
    return 100.0 * value


def safe_reduction(static_value: float, method_value: float) -> Optional[float]:
    if abs(static_value) < 1e-12:
        return None
    return (static_value - method_value) / abs(static_value)


def risk_score(row: Dict[str, Any]) -> float:
    """Composite display score from real full-physics safety metrics.

    It is a visualization convenience only.  The report still lists overload,
    max loading, and voltage violations separately.
    """

    return f(row.get("line_overloads")) + f(row.get("max_line_loading")) + 0.01 * f(row.get("voltage_violations"))


def group_by(rows: Iterable[Dict[str, Any]], *keys: str) -> Dict[Tuple[str, ...], List[Dict[str, Any]]]:
    grouped: Dict[Tuple[str, ...], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(str(row.get(key, "")) for key in keys)].append(row)
    return grouped


def result_index(rows: Iterable[Dict[str, Any]]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    return {(str(row.get("case_id")), str(row.get("method_name"))): row for row in rows}


def method_metrics(rows: List[Dict[str, Any]], paired: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    idx = result_index(rows)
    by_feeder_rows: List[Dict[str, Any]] = []
    for (case_id,), items in group_by(rows, "case_id").items():
        static = idx.get((case_id, METHOD_STATIC))
        if not static:
            continue
        for method in PRIMARY_METHODS:
            method_row = idx.get((case_id, method))
            if not method_row:
                continue
            overload_red = safe_reduction(f(static.get("line_overloads")), f(method_row.get("line_overloads")))
            loading_red = safe_reduction(f(static.get("max_line_loading")), f(method_row.get("max_line_loading")))
            voltage_red = safe_reduction(f(static.get("voltage_violations")), f(method_row.get("voltage_violations")))
            strict_not_worse = (
                f(method_row.get("convergence_ratio")) + 1e-9 >= f(static.get("convergence_ratio"))
                and f(method_row.get("line_overloads")) <= f(static.get("line_overloads")) + 1e-9
                and f(method_row.get("max_line_loading")) <= f(static.get("max_line_loading")) + 1e-9
                and f(method_row.get("voltage_violations")) <= f(static.get("voltage_violations")) + 1e-9
            )
            improved_any_safety = (
                f(method_row.get("line_overloads")) < f(static.get("line_overloads")) - 1e-9
                or f(method_row.get("max_line_loading")) < f(static.get("max_line_loading")) - 1e-9
                or f(method_row.get("voltage_violations")) < f(static.get("voltage_violations")) - 1e-9
            )
            high_risk = (
                f(static.get("line_overloads")) > 0
                or f(static.get("max_line_loading")) > 100
                or f(static.get("voltage_violations")) > 0
            )
            by_feeder_rows.append(
                {
                    "case_id": case_id,
                    "feeder_group": method_row.get("feeder_group"),
                    "feeder_type": method_row.get("feeder_type"),
                    "seed": method_row.get("seed"),
                    "method_name": method,
                    "strict_safety_not_worse": strict_not_worse,
                    "improved_any_safety": improved_any_safety,
                    "high_risk_static_case": high_risk,
                    "static_overload": f(static.get("line_overloads")),
                    "method_overload": f(method_row.get("line_overloads")),
                    "overload_delta": f(method_row.get("line_overloads")) - f(static.get("line_overloads")),
                    "overload_reduction_rate": "" if overload_red is None else overload_red,
                    "static_max_loading": f(static.get("max_line_loading")),
                    "method_max_loading": f(method_row.get("max_line_loading")),
                    "max_loading_delta": f(method_row.get("max_line_loading")) - f(static.get("max_line_loading")),
                    "max_loading_reduction_rate": "" if loading_red is None else loading_red,
                    "static_voltage_violations": f(static.get("voltage_violations")),
                    "method_voltage_violations": f(method_row.get("voltage_violations")),
                    "voltage_delta": f(method_row.get("voltage_violations")) - f(static.get("voltage_violations")),
                    "voltage_reduction_rate": "" if voltage_red is None else voltage_red,
                    "static_risk_score": risk_score(static),
                    "method_risk_score": risk_score(method_row),
                    "risk_score_delta": risk_score(method_row) - risk_score(static),
                    "reward_delta": f(method_row.get("reward")) - f(static.get("reward")),
                    "plan_churn_rate": f(method_row.get("plan_churn_rate")),
                    "rescheduling_cost": f(method_row.get("rescheduling_cost")),
                    "start_slot_change_count": f(method_row.get("start_slot_change_count")),
                    "transfer_idx_change_count": f(method_row.get("transfer_idx_change_count")),
                    "full_physics_actual_load_replay": as_bool(method_row.get("full_physics_actual_load_replay")),
                    "synthetic_forecast_uncertainty": as_bool(method_row.get("synthetic_forecast_uncertainty")),
                }
            )

    paper_flags = {
        (row.get("case_id"), row.get("method_name")): as_bool(row.get("not_worse_than_static"))
        for row in paired
    }
    for row in by_feeder_rows:
        row["paper_not_worse_than_static"] = paper_flags.get((row["case_id"], row["method_name"]), "")

    method_rows: List[Dict[str, Any]] = []
    for (method,), items in group_by(by_feeder_rows, "method_name").items():
        completed = len(items)
        strict_ok = sum(1 for row in items if row["strict_safety_not_worse"])
        paper_ok = sum(1 for row in items if row["paper_not_worse_than_static"] is True)
        high_risk = [row for row in items if row["high_risk_static_case"]]
        high_risk_ok = sum(1 for row in high_risk if row["strict_safety_not_worse"] or row["improved_any_safety"])
        risk_static = sum(f(row["static_risk_score"]) for row in items)
        risk_method = sum(f(row["method_risk_score"]) for row in items)
        total_cost = sum(f(row["rescheduling_cost"]) for row in items)
        method_rows.append(
            {
                "method_name": method,
                "completed_case_count": completed,
                "paper_not_worse_count": paper_ok,
                "paper_not_worse_rate": paper_ok / completed if completed else 0.0,
                "strict_safety_not_worse_count": strict_ok,
                "strict_safety_not_worse_rate": strict_ok / completed if completed else 0.0,
                "high_risk_case_count": len(high_risk),
                "high_risk_success_count": high_risk_ok,
                "high_risk_success_rate": high_risk_ok / len(high_risk) if high_risk else 0.0,
                "mean_overload_delta": mean(f(row["overload_delta"]) for row in items),
                "mean_max_loading_delta": mean(f(row["max_loading_delta"]) for row in items),
                "mean_voltage_delta": mean(f(row["voltage_delta"]) for row in items),
                "mean_reward_delta": mean(f(row["reward_delta"]) for row in items),
                "mean_plan_churn_rate": mean(f(row["plan_churn_rate"]) for row in items),
                "mean_rescheduling_cost": mean(f(row["rescheduling_cost"]) for row in items),
                "total_composite_risk_static": risk_static,
                "total_composite_risk_method": risk_method,
                "total_composite_risk_reduction": risk_static - risk_method,
                "safety_gain_per_cost": (risk_static - risk_method) / total_cost if total_cost else 0.0,
            }
        )
    return by_feeder_rows, method_rows


def by_type_metrics(by_feeder_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for (feeder_type, method), items in sorted(group_by(by_feeder_rows, "feeder_type", "method_name").items()):
        completed = len(items)
        strict_ok = sum(1 for row in items if row["strict_safety_not_worse"])
        improved = sum(1 for row in items if row["improved_any_safety"])
        rows.append(
            {
                "feeder_type": feeder_type,
                "method_name": method,
                "case_count": completed,
                "strict_safety_not_worse_rate": strict_ok / completed if completed else 0.0,
                "improved_any_safety_rate": improved / completed if completed else 0.0,
                "mean_overload_delta": mean(f(row["overload_delta"]) for row in items),
                "mean_max_loading_delta": mean(f(row["max_loading_delta"]) for row in items),
                "mean_voltage_delta": mean(f(row["voltage_delta"]) for row in items),
                "mean_reward_delta": mean(f(row["reward_delta"]) for row in items),
                "mean_plan_churn_rate": mean(f(row["plan_churn_rate"]) for row in items),
                "mean_rescheduling_cost": mean(f(row["rescheduling_cost"]) for row in items),
            }
        )
    return rows


def plan_signature(run_json: Dict[str, Any]) -> Dict[str, Tuple[Any, Any, Any, Any]]:
    plan = run_json.get("selected_plan") or []
    sig: Dict[str, Tuple[Any, Any, Any, Any]] = {}
    if not isinstance(plan, list):
        return sig
    for idx, item in enumerate(plan):
        if not isinstance(item, dict):
            continue
        task_id = str(item.get("task_id") or item.get("maintenance_task_id") or idx)
        sig[task_id] = (
            item.get("candidate_id"),
            item.get("start_slot"),
            item.get("transfer_idx"),
            item.get("is_skip"),
        )
    return sig


def diff_signatures(a: Dict[str, Tuple[Any, Any, Any, Any]], b: Dict[str, Tuple[Any, Any, Any, Any]]) -> Tuple[int, int]:
    keys = set(a) | set(b)
    changed = sum(1 for key in keys if a.get(key) != b.get(key))
    return changed, len(keys)


def sidecar_decision_difference(source_dir: Path, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    runs_dir = source_dir / "runs"
    idx = result_index(rows)
    case_ids = sorted({row.get("case_id") for row in rows if row.get("case_id")})
    for case_id in case_ids:
        base_file = runs_dir / f"{case_id}__{METHOD_ROLLING}.json"
        base_json = read_json(base_file)
        base_sig = plan_signature(base_json)
        base_row = idx.get((case_id, METHOD_ROLLING), {})
        for method in [METHOD_SAFETY_SIDECAR, METHOD_BALANCED]:
            method_file = runs_dir / f"{case_id}__{method}.json"
            method_json = read_json(method_file)
            method_sig = plan_signature(method_json)
            changed, total = diff_signatures(base_sig, method_sig)
            method_row = idx.get((case_id, method), {})
            out.append(
                {
                    "case_id": case_id,
                    "feeder_group": method_row.get("feeder_group") or base_row.get("feeder_group"),
                    "feeder_type": method_row.get("feeder_type") or base_row.get("feeder_type"),
                    "method_name": method,
                    "task_count_compared": total,
                    "changed_task_count_vs_rolling_backbone": changed,
                    "changed_task_rate_vs_rolling_backbone": changed / total if total else 0.0,
                    "overload_delta_vs_rolling_backbone": f(method_row.get("line_overloads")) - f(base_row.get("line_overloads")),
                    "max_loading_delta_vs_rolling_backbone": f(method_row.get("max_line_loading")) - f(base_row.get("max_line_loading")),
                    "voltage_delta_vs_rolling_backbone": f(method_row.get("voltage_violations")) - f(base_row.get("voltage_violations")),
                    "reward_delta_vs_rolling_backbone": f(method_row.get("reward")) - f(base_row.get("reward")),
                }
            )
    return out


def skipped_diagnosis(status_rows: List[Dict[str, str]], readiness_rows: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    ready_by_name = {row.get("feeder_group"): row for row in readiness_rows}
    out: List[Dict[str, Any]] = []
    for row in status_rows:
        if row.get("status") not in {"skipped", "failed", "interrupted"}:
            continue
        feeder = row.get("feeder_group")
        ready = ready_by_name.get(feeder, {})
        category = row.get("failure_category") or "unknown"
        if category == "physics_slow":
            diagnosis = "complexity_guard_skipped_before_full_physics"
            action = "targeted_rerun_with_slow_complexity_threshold_0_and_longer_timeout"
        else:
            diagnosis = category
            action = "inspect_missing_inputs_or_error_trace"
        out.append(
            {
                "feeder_group": feeder,
                "status": row.get("status"),
                "failure_category": category,
                "error_message": row.get("error_message"),
                "readiness_status": ready.get("status"),
                "topology_ready": ready.get("topology_ready"),
                "load_ready": ready.get("load_ready"),
                "task_ready": ready.get("task_ready"),
                "candidate_ready": ready.get("candidate_ready"),
                "transfer_ready": ready.get("transfer_ready"),
                "physics_ready": ready.get("physics_ready"),
                "forecast_ready": ready.get("forecast_ready"),
                "diagnosis": diagnosis,
                "recommended_action": action,
            }
        )
    return out


def intuitive_summary(
    summary: Dict[str, Any],
    method_rows: List[Dict[str, Any]],
    sidecar_diff: List[Dict[str, Any]],
    skipped_rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    by_method = {row["method_name"]: row for row in method_rows}
    primary = by_method.get(METHOD_BALANCED, {})
    rolling = by_method.get(METHOD_ROLLING, {})
    sidecar = by_method.get(METHOD_SAFETY_SIDECAR, {})
    sidecar_changed = [row for row in sidecar_diff if row["method_name"] == METHOD_SAFETY_SIDECAR]
    changed_rate = mean(f(row["changed_task_rate_vs_rolling_backbone"]) for row in sidecar_changed)
    return [
        {
            "metric": "formal_completion_rate",
            "value": f(summary.get("completed_feeder_count")) / f(summary.get("selected_feeder_count"), 1.0),
            "display": f"{int(f(summary.get('completed_feeder_count')))} / {int(f(summary.get('selected_feeder_count')))} feeders",
            "meaning": "正式 44 组中实际完成 full-physics rolling benchmark 的比例。",
        },
        {
            "metric": "skipped_physics_slow_count",
            "value": len([row for row in skipped_rows if row.get("failure_category") == "physics_slow"]),
            "display": str(len([row for row in skipped_rows if row.get("failure_category") == "physics_slow"])),
            "meaning": "因复杂度保护未进入完整潮流校核的 feeder 数量。",
        },
        {
            "metric": "balanced_paper_not_worse_rate",
            "value": primary.get("paper_not_worse_rate", 0.0),
            "display": f"{pct(f(primary.get('paper_not_worse_rate'))):.1f}%",
            "meaning": "按原 rolling44 报告口径，平衡型 rolling sidecar 不劣于 static_15d 的比例。",
        },
        {
            "metric": "balanced_strict_safety_not_worse_rate",
            "value": primary.get("strict_safety_not_worse_rate", 0.0),
            "display": f"{pct(f(primary.get('strict_safety_not_worse_rate'))):.1f}%",
            "meaning": "同时要求 overload、max_loading、voltage 均不恶化的严格安全不劣比例。",
        },
        {
            "metric": "balanced_high_risk_success_rate",
            "value": primary.get("high_risk_success_rate", 0.0),
            "display": f"{pct(f(primary.get('high_risk_success_rate'))):.1f}%",
            "meaning": "在 static_15d 本身存在风险的 feeder 上，rolling 方法保持不劣或至少改善一个安全指标的比例。",
        },
        {
            "metric": "rolling_mean_safety_gain_per_cost",
            "value": rolling.get("safety_gain_per_cost", 0.0),
            "display": f"{f(rolling.get('safety_gain_per_cost')):.3f}",
            "meaning": "滚动 backbone 每单位重排成本带来的综合风险降低，用于安全-稳定性展示。",
        },
        {
            "metric": "sidecar_decision_change_rate_in_44_run",
            "value": changed_rate,
            "display": f"{pct(changed_rate):.1f}%",
            "meaning": "44 组轻量 formal run 中 sidecar 相对 rolling backbone 改变计划的比例；若为 0，不能把该轮写成 sidecar 独立增益证明。",
        },
        {
            "metric": "safety_sidecar_total_risk_reduction",
            "value": sidecar.get("total_composite_risk_reduction", 0.0),
            "display": f"{f(sidecar.get('total_composite_risk_reduction')):.3f}",
            "meaning": "安全优先 sidecar 相对 static_15d 的综合风险降低，仅作为可视化派生指标。",
        },
    ]


def write_report(
    output_dir: Path,
    source_dir: Path,
    summary: Dict[str, Any],
    method_rows: List[Dict[str, Any]],
    skipped_rows: List[Dict[str, Any]],
    sidecar_diff: List[Dict[str, Any]],
) -> None:
    by_method = {row["method_name"]: row for row in method_rows}
    sidecar_changed_rate = mean(
        f(row["changed_task_rate_vs_rolling_backbone"])
        for row in sidecar_diff
        if row.get("method_name") == METHOD_SAFETY_SIDECAR
    )
    lines = [
        "# Rolling44 Completion and Effect-Metric Audit",
        "",
        f"- source_dir: `{source_dir}`",
        "- Scope: converted/simplified feeder-group rolling controlled validation.",
        "- Forecast data: synthetic forecast uncertainty, not real load forecast data.",
        "- Safety judge: actual_load_replay + full physics verification.",
        "",
        "## Completion",
        "",
        f"- selected_feeder_count: {summary.get('selected_feeder_count')}",
        f"- completed_feeder_count: {summary.get('completed_feeder_count')}",
        f"- skipped_feeder_count: {summary.get('skipped_feeder_count')}",
        f"- failed_feeder_count: {summary.get('failed_feeder_count')}",
        f"- formal_validation: {summary.get('formal_validation')}",
        f"- smoke_cap: {summary.get('smoke_cap')}",
        "",
        "The skipped feeders are not method failures in the current evidence. They were stopped by the runner complexity guard and should be handled by targeted slow-feeder reruns.",
        "",
        "## Method Metrics",
        "",
    ]
    for method in PRIMARY_METHODS:
        row = by_method.get(method, {})
        if not row:
            continue
        lines.extend(
            [
                f"### {method}",
                "",
                f"- paper_not_worse_rate: {pct(f(row.get('paper_not_worse_rate'))):.1f}%",
                f"- strict_safety_not_worse_rate: {pct(f(row.get('strict_safety_not_worse_rate'))):.1f}%",
                f"- high_risk_success_rate: {pct(f(row.get('high_risk_success_rate'))):.1f}%",
                f"- mean_overload_delta: {f(row.get('mean_overload_delta')):.3f}",
                f"- mean_max_loading_delta: {f(row.get('mean_max_loading_delta')):.3f}",
                f"- mean_voltage_delta: {f(row.get('mean_voltage_delta')):.3f}",
                f"- mean_plan_churn_rate: {f(row.get('mean_plan_churn_rate')):.3f}",
                f"- mean_rescheduling_cost: {f(row.get('mean_rescheduling_cost')):.3f}",
                "",
            ]
        )
    lines.extend(
        [
            "## Sidecar Increment Boundary",
            "",
            f"- sidecar_decision_change_rate_vs_rolling_backbone: {pct(sidecar_changed_rate):.1f}%",
            "- If this value is near zero, this formal 44-run supports rolling no-regression and broad executability, but it should not be cited as independent LLM/sidecar gain.",
            "- Independent sidecar gains should be cited from the 402 and 5-feeder ablation/Pareto reports where decision differences were actually observed.",
            "",
            "## Skipped Feeders",
            "",
        ]
    )
    for row in skipped_rows:
        lines.append(
            f"- {row.get('feeder_group')}: {row.get('failure_category')} | {row.get('error_message')} | action={row.get('recommended_action')}"
        )
    lines.extend(
        [
            "",
            "## Next Action",
            "",
            "Run targeted slow-feeder diagnostics for the skipped feeders with `--include-feeders` and `--slow-complexity-threshold 0`. Keep the result marked smoke/targeted unless all 44 feeders are selected without a cap.",
        ]
    )
    (output_dir / "rolling44_completion_metrics_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_slow_rerun_plan(output_dir: Path, skipped_rows: List[Dict[str, Any]]) -> None:
    feeders = [row["feeder_group"] for row in skipped_rows if row.get("failure_category") == "physics_slow"]
    feeder_args = " ".join(feeders)
    lines = [
        "# Slow Feeder Targeted Rerun Plan",
        "",
        "This is a targeted diagnostic/resume plan, not a formal 44-feeder conclusion by itself.",
        "",
        "## Skipped Feeders",
        "",
    ]
    for row in skipped_rows:
        lines.append(f"- {row.get('feeder_group')}: {row.get('error_message')}")
    lines.extend(
        [
            "",
            "## Command",
            "",
            "```bash",
            "DN_Maintenance/venv/bin/python DN_Maintenance/benchmark/run_rolling_feeder44_validation.py \\",
            "  --include-feeders " + feeder_args + " \\",
            "  --slow-complexity-threshold 0 \\",
            "  --feeder-timeout-seconds 2400 \\",
            "  --max-candidate-pool 12",
            "```",
            "",
            "Expected semantics: because this selects a subset, the runner marks `smoke_cap=true` and `formal_validation=false`. The output can be merged into a later formal rerun only after all 44 feeders are included without a cap.",
        ]
    )
    (output_dir / "runtime" / "slow_feeder_rerun_plan.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    source_dir = Path(args.source_dir)
    output_dir = Path(args.output_dir)
    for sub in ["metrics", "runtime"]:
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    summary = read_json(source_dir / "rolling_feeder44_summary.json")
    results = read_csv(source_dir / "benchmark" / "rolling_feeder44_results.csv")
    paired = read_csv(source_dir / "benchmark" / "paired_results_by_feeder.csv")
    status_rows = read_csv(source_dir / "runtime" / "feeder_status_registry.csv")
    readiness_rows = read_csv(source_dir / "readiness" / "feeder44_readiness.csv")

    by_feeder_rows, method_rows = method_metrics(results, paired)
    type_rows = by_type_metrics(by_feeder_rows)
    sidecar_diff = sidecar_decision_difference(source_dir, results)
    skipped_rows = skipped_diagnosis(status_rows, readiness_rows)
    summary_rows = intuitive_summary(summary, method_rows, sidecar_diff, skipped_rows)

    write_csv(output_dir / "metrics" / "by_feeder_metrics.csv", by_feeder_rows)
    write_csv(output_dir / "metrics" / "method_comparison_metrics.csv", method_rows)
    write_csv(output_dir / "metrics" / "by_feeder_type_metrics.csv", type_rows)
    write_csv(output_dir / "metrics" / "sidecar_decision_difference.csv", sidecar_diff)
    write_csv(output_dir / "metrics" / "intuitive_metric_summary.csv", summary_rows)
    write_csv(output_dir / "runtime" / "skipped_feeder_diagnosis.csv", skipped_rows)
    write_slow_rerun_plan(output_dir, skipped_rows)
    write_report(output_dir, source_dir, summary, method_rows, skipped_rows, sidecar_diff)

    output_summary = {
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "selected_feeder_count": summary.get("selected_feeder_count"),
        "completed_feeder_count": summary.get("completed_feeder_count"),
        "skipped_feeder_count": summary.get("skipped_feeder_count"),
        "failed_feeder_count": summary.get("failed_feeder_count"),
        "formal_validation": summary.get("formal_validation"),
        "smoke_cap": summary.get("smoke_cap"),
        "synthetic_forecast_uncertainty": summary.get("synthetic_forecast_uncertainty"),
        "full_physics_actual_load_replay": summary.get("full_physics_actual_load_replay"),
        "skipped_feeders": [row.get("feeder_group") for row in skipped_rows],
        "method_metrics": method_rows,
        "sidecar_increment_boundary": {
            "decision_change_rate_vs_rolling_backbone": mean(
                f(row["changed_task_rate_vs_rolling_backbone"])
                for row in sidecar_diff
                if row.get("method_name") == METHOD_SAFETY_SIDECAR
            ),
            "claim": "44 formal run should be used as rolling no-regression/e executability evidence, not independent sidecar-gain proof.",
        },
        "outputs": {
            "report": str(output_dir / "rolling44_completion_metrics_report.md"),
            "intuitive_metric_summary": str(output_dir / "metrics" / "intuitive_metric_summary.csv"),
            "method_comparison_metrics": str(output_dir / "metrics" / "method_comparison_metrics.csv"),
            "by_feeder_type_metrics": str(output_dir / "metrics" / "by_feeder_type_metrics.csv"),
            "slow_feeder_rerun_plan": str(output_dir / "runtime" / "slow_feeder_rerun_plan.md"),
        },
    }
    write_json(output_dir / "rolling44_completion_metrics_summary.json", output_summary)
    print(output_dir)


if __name__ == "__main__":
    main()
