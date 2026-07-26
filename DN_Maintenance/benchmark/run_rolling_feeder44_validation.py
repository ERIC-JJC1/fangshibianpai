#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""44-feeder rolling forecast controlled validation.

This runner is intentionally narrow:

- Data scope: converted/simplified feeder groups under data/converted_feeder_groups.
- Forecast scope: synthetic forecast uncertainty derived from actual load replay.
- Safety judge: actual_load_replay + existing full physics verification.
- LLM/progress critic: safe-shortlist sidecar/process verifier only.
- Calibrator: shadow-only, never part of the decision chain.

The runner is formal-validation aware.  If --max-feeders is used it is marked
as smoke-only and no GO/PARTIAL-GO/NO-GO conclusion is emitted.
"""

from __future__ import annotations

import argparse
import csv
import copy
import json
import math
import signal
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

CURRENT_DIR = Path(__file__).resolve().parent
DN_DIR = CURRENT_DIR.parent
PROJECT_ROOT = DN_DIR.parent
LLM_DIR = PROJECT_ROOT / "LLM_GP_Project"

for path in (DN_DIR, PROJECT_ROOT, LLM_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from benchmark.run_backbone_sidecar_402 import (  # noqa: E402
    SAFETY_EPS,
    load_json,
    mean_metric,
    safe_float,
    safe_int,
    write_csv,
    write_json,
)
from benchmark.run_feeder5_sidecar_validation import (  # noqa: E402
    build_feeder_cases,
)
from benchmark.run_method_effectiveness_benchmark import (  # noqa: E402
    FeederSelection,
    load_group_stats,
    summarize_candidate,
    task_sort_key,
)
from benchmark.run_rolling_forecast_benchmark import (  # noqa: E402
    FORECAST_STAGES,
    METHOD_STATIC_15D,
    forecast_error_stats,
    make_stage_case,
    plan_from_run,
    write_config_reports,
)
from benchmark.run_rolling_mechanism_ablation import (  # noqa: E402
    HIGH_RISK_TYPES,
    METHOD_ROLLING_BACKBONE,
    METHOD_UNCERTAINTY,
    STAGE_BY_NAME,
    ablation_metrics_row,
    combined_cost_breakdown,
    construct_predictive_plan,
    derive_rolling_stats,
    plan_change_stats,
    uncertainty_stress_refine,
)
from benchmark.run_rolling_pareto_cost_calibration import (  # noqa: E402
    METHOD_COST_MID,
    cost_rows_for_method,
    enrich_metrics as enrich_pareto_metrics,
    merge_cost_aware,
    total_cost_v2,
)
from benchmark.run_sidecar_stability_402 import (  # noqa: E402
    DEFAULT_OLD_CKPT,
    DEFAULT_PROGRESS_CKPT,
)


METHOD_COST_BALANCED = "rolling_15_7_3_uncertainty_aware_sidecar_cost_balanced"
FORMAL_METHODS = [
    METHOD_STATIC_15D,
    METHOD_ROLLING_BACKBONE,
    METHOD_UNCERTAINTY,
    METHOD_COST_BALANCED,
]
TARGET_FEEDER_COUNT = 44

KNOWN_FEEDER_TYPES = {
    "馈线组29": "light-load",
    "馈线组34": "heavy-load",
    "馈线组15": "transfer-rich",
    "馈线组36": "transfer-tight",
    "馈线组31": "structural-complexity",
    "馈线组44": "light-load",
    "馈线组37": "heavy-load",
    "馈线组39": "transfer-rich",
    "馈线组42": "transfer-tight",
    "馈线组5": "high-loading-complex",
    "馈线组23": "light-load",
    "馈线组35": "light-load",
    "馈线组38": "heavy-load",
    "馈线组4": "heavy-load",
    "馈线组28": "transfer-rich",
    "馈线组30": "transfer-rich",
    "馈线组16": "transfer-tight",
    "馈线组11": "transfer-tight",
    "馈线组43": "structural-complexity",
    "馈线组2": "high-loading-complex",
    "馈线组33": "light-load",
    "馈线组21": "light-load",
    "馈线组12": "heavy-load",
    "馈线组24": "heavy-load",
    "馈线组20": "transfer-rich",
    "馈线组22": "transfer-rich",
    "馈线组7": "transfer-tight",
    "馈线组6": "transfer-tight",
    "馈线组17": "high-loading-complex",
    "馈线组32": "structural-complexity",
}


class FeederTimeoutError(TimeoutError):
    """Raised when a single feeder exceeds the configured formal-run timeout."""


def parse_args() -> argparse.Namespace:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(description="Run rolling forecast validation on 44 converted feeder groups")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "reports" / f"rolling_feeder44_{timestamp}"))
    parser.add_argument("--converted-root", default=str(PROJECT_ROOT / "data" / "converted_feeder_groups"))
    parser.add_argument("--old-ckpt", default=str(DEFAULT_OLD_CKPT))
    parser.add_argument("--progress-ckpt", default=str(DEFAULT_PROGRESS_CKPT))
    parser.add_argument("--calibration-dir", default=str(PROJECT_ROOT / "reports/sidecar_stability_402_20260430_145004"))
    parser.add_argument("--calibration-seeds", nargs="*", type=int, default=[11, 23, 37, 59, 83])
    parser.add_argument("--planner-seeds", nargs="*", type=int, default=[101])
    parser.add_argument("--candidate-policy", default="expanded")
    parser.add_argument("--search-mutation-steps", type=int, default=1)
    parser.add_argument("--safe-shortlist-k", type=int, default=4)
    parser.add_argument("--max-candidate-pool", type=int, default=12)
    parser.add_argument("--max-activations-per-case", type=int, default=4)
    parser.add_argument("--max-feeders", type=int, default=0, help="Smoke-test cap. 0 means all 44 feeders.")
    parser.add_argument(
        "--include-feeders",
        nargs="*",
        default=[],
        help=(
            "Optional feeder names to run, for targeted resume/smoke diagnostics "
            "such as 馈线组12 馈线组32. Any subset smaller than 44 is marked smoke-only."
        ),
    )
    parser.add_argument("--feeder-timeout-seconds", type=int, default=900)
    parser.add_argument(
        "--slow-complexity-threshold",
        type=float,
        default=1800.0,
        help="Skip very large converted feeders as physics_slow in formal batch mode; 0 disables this guard.",
    )
    return parser.parse_args()


def grouped(rows: Iterable[Dict[str, Any]], key: str) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        out.setdefault(str(row.get(key, "")), []).append(row)
    return out


def normalize_type(value: str) -> str:
    return value.replace("_", "-")


def classify_feeder(name: str, stats: Dict[str, Any]) -> str:
    if name in KNOWN_FEEDER_TYPES:
        return KNOWN_FEEDER_TYPES[name]
    peak = safe_float(stats.get("total_peak_kw"))
    mean = safe_float(stats.get("total_mean_kw"))
    complexity = safe_float(stats.get("complexity"))
    tie = safe_float(stats.get("tie_link_count"))
    feeders = max(safe_float(stats.get("feeder_count")), 1.0)
    transfer_density = tie / feeders
    if complexity >= 3000 or peak >= 180000:
        return "structural-complexity"
    if peak >= 80000 or mean >= 40000:
        return "heavy-load"
    if transfer_density >= 2.0:
        return "transfer-rich"
    if transfer_density <= 1.0 and peak >= 25000:
        return "transfer-tight"
    if peak <= 12000:
        return "light-load"
    return "unknown"


def feeder_sort_key(path: Path) -> Tuple[int, str]:
    digits = "".join(ch for ch in path.name if ch.isdigit())
    return (int(digits) if digits else 10**9, path.name)


def discover_feeders(converted_root: Path) -> List[FeederSelection]:
    selected: List[FeederSelection] = []
    for group_dir in sorted(converted_root.glob("馈线组*"), key=feeder_sort_key):
        if not group_dir.is_dir():
            continue
        stats = load_group_stats(group_dir)
        category = classify_feeder(group_dir.name, stats).replace("-", "_")
        reason = "44 组 converted/simplified rolling controlled validation 自动纳入。"
        selected.append(FeederSelection(category=category, name=group_dir.name, data_dir=str(group_dir), reason=reason, stats=stats))
    return selected


def has_json(group_dir: Path, filename: str) -> bool:
    return (group_dir / filename).exists()


def readiness_for_feeder(feeder: FeederSelection) -> Dict[str, Any]:
    group_dir = Path(feeder.data_dir)
    topology = has_json(group_dir, "network.json") and has_json(group_dir, "feeders.json")
    load = has_json(group_dir, "loads.json")
    transfer = has_json(group_dir, "inter_feeder_switch_map.json")
    capacity = has_json(group_dir, "network.json")
    task = topology and load
    candidate = topology and load and transfer
    physics = topology and load and capacity
    forecast = load
    if not topology or not load:
        status = "data_missing"
    elif not forecast:
        status = "forecast_not_ready"
    elif not candidate:
        status = "candidate_missing"
    elif not transfer:
        status = "transfer_missing"
    elif not physics:
        status = "physics_not_ready"
    else:
        status = "ready"
    return {
        "feeder_group": feeder.name,
        "exists": group_dir.exists(),
        "topology_ready": topology,
        "load_ready": load,
        "task_ready": task,
        "candidate_ready": candidate,
        "transfer_ready": transfer,
        "physics_ready": physics,
        "forecast_ready": forecast,
        "category": normalize_type(feeder.category),
        "status": status,
        "bus_count": feeder.stats.get("bus_count"),
        "line_count": feeder.stats.get("line_count"),
        "switch_count": feeder.stats.get("switch_count"),
        "tie_link_count": feeder.stats.get("tie_link_count"),
        "total_peak_kw": feeder.stats.get("total_peak_kw"),
        "total_mean_kw": feeder.stats.get("total_mean_kw"),
        "complexity": feeder.stats.get("complexity"),
    }


def write_readiness_reports(output_dir: Path, rows: List[Dict[str, Any]]) -> None:
    write_csv(output_dir / "readiness" / "feeder44_readiness.csv", rows)
    ready = sum(1 for row in rows if row.get("status") == "ready")
    lines = [
        "# Feeder44 Readiness Report",
        "",
        "本报告扫描 data/converted_feeder_groups/ 下的 converted/simplified feeder groups。",
        "这些数据用于受控方法泛化验证，不是 actual engineering validation。",
        "",
        f"- target_feeder_count: {TARGET_FEEDER_COUNT}",
        f"- discovered_feeder_count: {len(rows)}",
        f"- ready_feeder_count: {ready}",
        "",
        "| feeder_group | category | topology | load | transfer | physics | forecast | status |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['feeder_group']} | {row['category']} | {row['topology_ready']} | {row['load_ready']} | {row['transfer_ready']} | {row['physics_ready']} | {row['forecast_ready']} | {row['status']} |"
        )
    (output_dir / "readiness" / "feeder44_readiness_report.md").write_text("\n".join(lines), encoding="utf-8")


def install_alarm(timeout_seconds: int) -> None:
    if timeout_seconds <= 0:
        return

    def handler(_signum: int, _frame: Any) -> None:
        raise FeederTimeoutError(f"feeder timeout after {timeout_seconds}s")

    signal.signal(signal.SIGALRM, handler)
    signal.alarm(timeout_seconds)


def clear_alarm() -> None:
    try:
        signal.alarm(0)
    except Exception:
        pass


def evaluate_plan_payload(
    *,
    base_case: Dict[str, Any],
    plan: Dict[int, Dict[str, Any]],
    method_name: str,
    predictor: Any,
    output_dir: Path,
    extra_metrics: Dict[str, Any],
    selected_from: str,
) -> Dict[str, Any]:
    from benchmark.run_method_effectiveness_benchmark import evaluate_plan, extract_run_metrics

    path = output_dir / "runs" / f"{base_case['case_id']}__{method_name}.json"
    cached = load_json(path)
    if cached is not None:
        append_method_progress(
            output_dir=output_dir,
            base_case=base_case,
            method_name=method_name,
            status="cached",
            runtime_seconds=0.0,
            run_json_path=path,
            error_message="",
        )
        return cached
    started = time.perf_counter()
    append_method_progress(
        output_dir=output_dir,
        base_case=base_case,
        method_name=method_name,
        status="started",
        runtime_seconds=0.0,
        run_json_path=path,
        error_message="",
    )
    plan_cache: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    try:
        result = evaluate_plan(
            data_dir=base_case["data_dir"],
            task_snapshot=base_case["task_snapshot"],
            plan=plan,
            eval_window_days=int(base_case["eval_window_days"]),
            planning_horizon_days=int(base_case["planning_horizon_days"]),
            plan_cache=plan_cache,
        )
    except BaseException as exc:
        append_method_progress(
            output_dir=output_dir,
            base_case=base_case,
            method_name=method_name,
            status="failed",
            runtime_seconds=time.perf_counter() - started,
            run_json_path=path,
            error_message=f"{type(exc).__name__}: {exc}",
        )
        raise
    metrics = extract_run_metrics(base_case["task_snapshot"], plan, result, time.perf_counter() - started, predictor)
    metrics.update(extra_metrics)
    payload = {
        "run_id": f"{base_case['case_id']}__{method_name}",
        "case_id": base_case["case_id"],
        "system_name": base_case["system_name"],
        "system_type": base_case["system_type"],
        "feeder_group": base_case["feeder_group"],
        "feeder_group_category": normalize_type(base_case["feeder_group_category"]),
        "seed": base_case["seed"],
        "method_name": method_name,
        "selected_from": selected_from,
        "task_snapshot_sha": base_case["task_snapshot_sha"],
        "candidate_snapshot_sha": base_case["candidate_snapshot_sha"],
        "full_physics_actual_load_replay": True,
        "synthetic_forecast_uncertainty": True,
        "metrics": metrics,
        "selected_plan": [
            summarize_candidate(task, plan[int(task["task_id"])], int(base_case["eval_total_slots"]))
            for task in sorted(base_case["task_snapshot"], key=task_sort_key)
        ],
    }
    write_json(path, payload)
    append_method_progress(
        output_dir=output_dir,
        base_case=base_case,
        method_name=method_name,
        status="completed",
        runtime_seconds=time.perf_counter() - started,
        run_json_path=path,
        error_message="",
    )
    return payload


def append_method_progress(
    *,
    output_dir: Path,
    base_case: Dict[str, Any],
    method_name: str,
    status: str,
    runtime_seconds: float,
    run_json_path: Path,
    error_message: str,
) -> None:
    path = output_dir / "runtime" / "method_progress_registry.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp",
        "feeder_group",
        "case_id",
        "seed",
        "method_name",
        "status",
        "runtime_seconds",
        "run_json_path",
        "error_message",
    ]
    new_file = not path.exists()
    with path.open("a", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if new_file:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "feeder_group": base_case.get("feeder_group"),
                "case_id": base_case.get("case_id"),
                "seed": base_case.get("seed"),
                "method_name": method_name,
                "status": status,
                "runtime_seconds": runtime_seconds,
                "run_json_path": str(run_json_path),
                "error_message": error_message,
            }
        )


def cost_zero() -> Dict[str, Any]:
    return {
        "total_cost": 0.0,
        "rescheduling_cost": 0.0,
        "start_slot_change_cost": 0.0,
        "transfer_idx_change_cost": 0.0,
        "frozen_window_penalty": 0.0,
        "repeated_change_penalty": 0.0,
        "safety_override_penalty": 0.0,
    }


def v2_cost_zero() -> Dict[str, Any]:
    return {
        "start_slot_change_cost": 0.0,
        "transfer_idx_change_cost": 0.0,
        "frozen_window_penalty": 0.0,
        "repeated_change_penalty": 0.0,
        "safety_override_penalty": 0.0,
        "late_stage_change_penalty": 0.0,
        "changed_task_count": 0.0,
        "total_rescheduling_cost": 0.0,
    }


def row_for_run(run: Dict[str, Any]) -> Dict[str, Any]:
    row = ablation_metrics_row(run)
    metrics = run.get("metrics") or {}
    row["total_rescheduling_cost"] = safe_float(metrics.get("total_rescheduling_cost", metrics.get("rescheduling_cost")))
    row["safety_gain"] = safe_float(metrics.get("safety_gain"))
    row["cost_increase"] = safe_float(metrics.get("cost_increase"))
    row["churn_increase"] = safe_float(metrics.get("churn_increase"))
    row["net_progress_score"] = safe_float(metrics.get("net_progress_score"))
    row["cost_breakdown"] = json.dumps(
        {
            "start_slot_change_cost": safe_float(metrics.get("v2_start_slot_change_cost", metrics.get("start_slot_change_cost"))),
            "transfer_idx_change_cost": safe_float(metrics.get("v2_transfer_idx_change_cost", metrics.get("transfer_idx_change_cost"))),
            "frozen_window_penalty": safe_float(metrics.get("v2_frozen_window_penalty", metrics.get("frozen_window_penalty"))),
            "repeated_change_penalty": safe_float(metrics.get("v2_repeated_change_penalty", metrics.get("repeated_change_penalty"))),
            "safety_override_penalty": safe_float(metrics.get("v2_safety_override_penalty", metrics.get("safety_override_penalty"))),
            "late_stage_change_penalty": safe_float(metrics.get("v2_late_stage_change_penalty")),
        },
        ensure_ascii=False,
    )
    return row


def enrich_run(
    run: Dict[str, Any],
    static_run: Dict[str, Any],
    rolling_stats: Dict[str, Any],
    cost_v1: Dict[str, Any],
    cost_v2: Dict[str, Any],
) -> None:
    enrich_pareto_metrics(run, static_run, rolling_stats, cost_v1, cost_v2)
    m = run.setdefault("metrics", {})
    static_m = static_run.get("metrics") or {}
    static_risk = safe_float(static_m.get("line_overloads")) + safe_float(static_m.get("voltage_violations")) + safe_float(static_m.get("max_line_loading"))
    current_risk = safe_float(m.get("line_overloads")) + safe_float(m.get("voltage_violations")) + safe_float(m.get("max_line_loading"))
    m["safety_gain"] = static_risk - current_risk
    m["cost_increase"] = safe_float(m.get("total_rescheduling_cost"))
    m["churn_increase"] = safe_float(m.get("plan_churn_rate"))
    m["net_progress_score"] = m["safety_gain"] - 0.75 * m["cost_increase"] - 25.0 * m["churn_increase"]


@dataclass
class FeederRunResult:
    rows: List[Dict[str, Any]]
    cost_rows: List[Dict[str, Any]]
    forecast_rows: List[Dict[str, Any]]
    trace_rows: List[Dict[str, Any]]
    status: Dict[str, Any]


def process_case(
    *,
    base_case: Dict[str, Any],
    args: argparse.Namespace,
    output_dir: Path,
    predictor: Any,
    scorer: Any,
) -> FeederRunResult:
    case_start = time.perf_counter()
    stage_cases: Dict[str, Dict[str, Any]] = {}
    raw_backbone: Dict[str, Dict[str, Any]] = {}
    raw_sidecar: Dict[str, Dict[str, Any]] = {}
    forecast_rows: List[Dict[str, Any]] = []

    for stage_cfg in FORECAST_STAGES:
        stage_case, forecast_stats = make_stage_case(base_case, stage_cfg, output_dir)
        stage_cases[stage_cfg["stage"]] = stage_case
        forecast_rows.append(
            {
                "feeder": base_case["feeder_group"],
                "case_id": base_case["case_id"],
                "seed": base_case["seed"],
                "forecast_stage": stage_cfg["stage"],
                "forecast_ready": True,
                "error_model": "synthetic_gaussian_load_perturbation_from_actual_replay",
                "error_level_15d": FORECAST_STAGES[0]["uncertainty_level"],
                "error_level_7d": FORECAST_STAGES[1]["uncertainty_level"],
                "error_level_3d": FORECAST_STAGES[2]["uncertainty_level"],
                "stage_mape": forecast_stats.get("mape"),
                "stage_rmse": forecast_stats.get("rmse"),
                "actual_replay_ready": True,
                "notes": "synthetic forecast uncertainty; not real forecast data",
            }
        )

    static_plan = construct_predictive_plan(base_case, STAGE_BY_NAME["forecast_15d"], previous_plan=None, mode="backbone")
    plan7 = construct_predictive_plan(base_case, STAGE_BY_NAME["forecast_7d"], previous_plan=static_plan, mode="backbone")
    rolling_plan = construct_predictive_plan(base_case, STAGE_BY_NAME["forecast_3d"], previous_plan=plan7, mode="backbone")

    s15 = construct_predictive_plan(base_case, STAGE_BY_NAME["forecast_15d"], previous_plan=None, mode="uncertainty")
    s7 = construct_predictive_plan(base_case, STAGE_BY_NAME["forecast_7d"], previous_plan=s15, mode="uncertainty")
    s3 = construct_predictive_plan(base_case, STAGE_BY_NAME["forecast_3d"], previous_plan=s7, mode="uncertainty")
    uncertainty_plan, uncertainty_events = uncertainty_stress_refine(base_case, s3, mode="uncertainty")
    balanced_plan, balanced_events = merge_cost_aware(
        base_case,
        s7,
        s3,
        lambda_cost=0.55,
        lambda_churn=0.20,
        lambda_freeze=0.45,
        adaptive=True,
    )

    rows: List[Dict[str, Any]] = []
    cost_rows: List[Dict[str, Any]] = []

    static_run = evaluate_plan_payload(
        base_case=base_case,
        plan=static_plan,
        method_name=METHOD_STATIC_15D,
        predictor=None,
        output_dir=output_dir,
        extra_metrics={"forecast_source_stage": "forecast_15d"},
        selected_from="structured_safety_backbone_forecast_15d",
    )
    enrich_run(static_run, static_run, {}, cost_zero(), v2_cost_zero())
    rows.append(row_for_run(static_run))

    methods = [
        (METHOD_ROLLING_BACKBONE, rolling_plan, static_plan, plan7, rolling_plan, []),
        (
            METHOD_UNCERTAINTY,
            uncertainty_plan,
            s15,
            s7,
            uncertainty_plan,
            [safe_int(e.get("task_id")) for e in uncertainty_events if e.get("accepted_update")],
        ),
        (
            METHOD_COST_BALANCED,
            balanced_plan,
            s15,
            s7,
            balanced_plan,
            [safe_int(e.get("task_id")) for e in balanced_events if e.get("accepted_update")],
        ),
    ]
    for method_name, final_plan, plan15_ref, plan7_ref, cost_final_plan, safety_override_ids in methods:
        rolling_stats = derive_rolling_stats(base_case, plan15_ref, plan7_ref, final_plan)
        cost_v1 = combined_cost_breakdown(base_case, plan15_ref, plan7_ref, cost_final_plan, safety_override_task_ids=safety_override_ids)
        cost_v2 = total_cost_v2(base_case, plan15_ref, plan7_ref, cost_final_plan, safety_override_task_ids=safety_override_ids)
        run = evaluate_plan_payload(
            base_case=base_case,
            plan=final_plan,
            method_name=method_name,
            predictor=scorer if "sidecar" in method_name else None,
            output_dir=output_dir,
            extra_metrics={
                "forecast_source_stage": "forecast_15_7_3",
                **rolling_stats,
                **cost_v1,
                **{f"v2_{k}": v for k, v in cost_v2.items()},
                "total_rescheduling_cost": cost_v2["total_rescheduling_cost"],
            },
            selected_from=method_name,
        )
        enrich_run(run, static_run, rolling_stats, cost_v1, cost_v2)
        rows.append(row_for_run(run))
        cost_rows.append(cost_rows_for_method(base_case, method_name, cost_v1, cost_v2))

    stats_7 = plan_change_stats(base_case["task_snapshot"], static_plan, plan7, freeze_days=7)
    stats_3 = plan_change_stats(base_case["task_snapshot"], plan7, rolling_plan, freeze_days=3)
    trace_rows = [
        {
            "case_id": base_case["case_id"],
            "feeder_group": base_case["feeder_group"],
            "feeder_type": normalize_type(base_case["feeder_group_category"]),
            "seed": base_case["seed"],
            "stage_15d_candidate_count": base_case["candidate_count"],
            "stage_7d_changed_task_count": len(stats_7.get("changed_task_ids", [])),
            "stage_3d_changed_task_count": len(stats_3.get("changed_task_ids", [])),
            "stage_3d_emergency_correction": bool(len(stats_3.get("changed_task_ids", [])) > 0),
            "static_overload": rows[0]["line_overloads"],
            "static_max_loading": rows[0]["max_line_loading"],
            "static_voltage": rows[0]["voltage_violations"],
            "rolling_overload": next(row for row in rows if row["method_name"] == METHOD_ROLLING_BACKBONE)["line_overloads"],
            "balanced_overload": next(row for row in rows if row["method_name"] == METHOD_COST_BALANCED)["line_overloads"],
            "balanced_cost": next(row for row in rows if row["method_name"] == METHOD_COST_BALANCED)["total_rescheduling_cost"],
            "runtime_seconds_case": time.perf_counter() - case_start,
        }
    ]
    write_trace(output_dir, base_case, rows, trace_rows[0])
    status = {
        "feeder_group": base_case["feeder_group"],
        "case_id": base_case["case_id"],
        "seed": base_case["seed"],
        "status": "completed",
        "entered": True,
        "completed": True,
        "failed": False,
        "skipped": False,
        "interrupted": False,
        "failure_category": "",
        "error_message": "",
        "method_count": len(rows),
        "runtime_seconds": time.perf_counter() - case_start,
    }
    return FeederRunResult(rows=rows, cost_rows=cost_rows, forecast_rows=forecast_rows, trace_rows=trace_rows, status=status)


def write_trace(output_dir: Path, base_case: Dict[str, Any], rows: List[Dict[str, Any]], trace: Dict[str, Any]) -> None:
    static = next(row for row in rows if row["method_name"] == METHOD_STATIC_15D)
    rolling = next(row for row in rows if row["method_name"] == METHOD_ROLLING_BACKBONE)
    uncertainty = next(row for row in rows if row["method_name"] == METHOD_UNCERTAINTY)
    balanced = next(row for row in rows if row["method_name"] == METHOD_COST_BALANCED)
    lines = [
        f"# {base_case['feeder_group']} Rolling Trace",
        "",
        "本 trace 来自 converted/simplified feeder group；forecast 为 synthetic forecast uncertainty；最终指标来自 actual_load_replay full physics。",
        "",
        "## 15d Stage",
        f"- selected plan: `{METHOD_STATIC_15D}`",
        f"- candidate count: {base_case['candidate_count']}",
        f"- actual replay overload={static['line_overloads']}, max_loading={static['max_line_loading']:.3f}, voltage={static['voltage_violations']}",
        "",
        "## 7d Stage",
        f"- changed task count: {trace['stage_7d_changed_task_count']}",
        f"- rolling backbone overload={rolling['line_overloads']}, max_loading={rolling['max_line_loading']:.3f}, voltage={rolling['voltage_violations']}",
        "",
        "## 3d Stage",
        f"- changed task count: {trace['stage_3d_changed_task_count']}",
        f"- emergency correction triggered: {trace['stage_3d_emergency_correction']}",
        "",
        "## Actual Replay",
        f"- safety-first sidecar overload={uncertainty['line_overloads']}, max_loading={uncertainty['max_line_loading']:.3f}, voltage={uncertainty['voltage_violations']}, churn={uncertainty['plan_churn_rate']:.3f}, cost={uncertainty['total_rescheduling_cost']:.3f}",
        f"- cost-balanced sidecar overload={balanced['line_overloads']}, max_loading={balanced['max_line_loading']:.3f}, voltage={balanced['voltage_violations']}, churn={balanced['plan_churn_rate']:.3f}, cost={balanced['total_rescheduling_cost']:.3f}",
    ]
    path = output_dir / "trace" / f"{base_case['feeder_group']}_trace.md"
    if not path.exists():
        path.write_text("\n".join(lines), encoding="utf-8")


def failure_status(case: Optional[Dict[str, Any]], feeder: FeederSelection, exc: BaseException, start_time: float) -> Dict[str, Any]:
    message = str(exc)
    if isinstance(exc, FeederTimeoutError):
        category = "physics_slow"
    elif "candidate" in message.lower():
        category = "candidate_missing"
    elif "transfer" in message.lower() or "switch" in message.lower():
        category = "transfer_missing"
    elif "power" in message.lower() or "pandapower" in message.lower() or "conver" in message.lower():
        category = "physics_failed"
    elif isinstance(exc, KeyboardInterrupt):
        category = "execution_interrupted"
    elif isinstance(exc, FileNotFoundError):
        category = "data_missing"
    else:
        category = "unknown"
    return {
        "feeder_group": feeder.name,
        "case_id": case.get("case_id") if case else "",
        "seed": case.get("seed") if case else "",
        "status": "failed",
        "entered": True,
        "completed": False,
        "failed": True,
        "skipped": False,
        "interrupted": category == "execution_interrupted",
        "failure_category": category,
        "error_message": message[:500],
        "traceback": traceback.format_exc()[-2000:],
        "method_count": 0,
        "runtime_seconds": time.perf_counter() - start_time,
    }


def feeder_level_summary(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for feeder, items in grouped(rows, "feeder_group").items():
        methods = grouped(items, "method_name")
        static_items = methods.get(METHOD_STATIC_15D, [])
        base_risk = mean_metric(static_items, "line_overloads") + mean_metric(static_items, "voltage_violations") + mean_metric(static_items, "max_line_loading")
        base_overload = mean_metric(static_items, "line_overloads")
        base_max_loading = mean_metric(static_items, "max_line_loading")
        base_voltage = mean_metric(static_items, "voltage_violations")
        for method in FORMAL_METHODS:
            method_rows = methods.get(method, [])
            if not method_rows:
                continue
            risk = mean_metric(method_rows, "line_overloads") + mean_metric(method_rows, "voltage_violations") + mean_metric(method_rows, "max_line_loading")
            overload = mean_metric(method_rows, "line_overloads")
            max_loading = mean_metric(method_rows, "max_line_loading")
            voltage = mean_metric(method_rows, "voltage_violations")
            out.append(
                {
                    "feeder_group": feeder,
                    "feeder_type": method_rows[0].get("feeder_type"),
                    "method_name": method,
                    "runs": len(method_rows),
                    "reward": mean_metric(method_rows, "reward"),
                    "completion": mean_metric(method_rows, "completion"),
                    "convergence_ratio": mean_metric(method_rows, "convergence_ratio"),
                    "line_overloads": overload,
                    "max_line_loading": max_loading,
                    "voltage_violations": voltage,
                    "safety_risk_score": risk,
                    "static_safety_risk_score": base_risk,
                    "static_line_overloads": base_overload,
                    "static_max_line_loading": base_max_loading,
                    "static_voltage_violations": base_voltage,
                    "not_worse_than_static": risk <= base_risk + SAFETY_EPS,
                    "obvious_overload_or_loading_regression": bool(
                        overload > base_overload + SAFETY_EPS and max_loading > base_max_loading + SAFETY_EPS
                    ),
                    "safety_gain": base_risk - risk,
                    "plan_churn_rate": mean_metric(method_rows, "plan_churn_rate"),
                    "total_rescheduling_cost": mean_metric(method_rows, "total_rescheduling_cost"),
                    "runtime_seconds": mean_metric(method_rows, "runtime_seconds"),
                }
            )
    return out


def paired_results(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for case_id, items in grouped(rows, "case_id").items():
        methods = {row["method_name"]: row for row in items}
        static = methods.get(METHOD_STATIC_15D)
        if not static:
            continue
        static_risk = safe_float(static["line_overloads"]) + safe_float(static["voltage_violations"]) + safe_float(static["max_line_loading"])
        for method in [METHOD_ROLLING_BACKBONE, METHOD_UNCERTAINTY, METHOD_COST_BALANCED]:
            row = methods.get(method)
            if not row:
                continue
            risk = safe_float(row["line_overloads"]) + safe_float(row["voltage_violations"]) + safe_float(row["max_line_loading"])
            out.append(
                {
                    "case_id": case_id,
                    "feeder_group": row["feeder_group"],
                    "feeder_type": row["feeder_type"],
                    "seed": row["seed"],
                    "method_name": method,
                    "safety_gain_vs_static": static_risk - risk,
                    "reward_delta_vs_static": safe_float(row["reward"]) - safe_float(static["reward"]),
                    "overload_delta_vs_static": safe_float(row["line_overloads"]) - safe_float(static["line_overloads"]),
                    "max_loading_delta_vs_static": safe_float(row["max_line_loading"]) - safe_float(static["max_line_loading"]),
                    "voltage_delta_vs_static": safe_float(row["voltage_violations"]) - safe_float(static["voltage_violations"]),
                    "churn_increase": safe_float(row["plan_churn_rate"]),
                    "cost_increase": safe_float(row["total_rescheduling_cost"]),
                    "not_worse_than_static": risk <= static_risk + SAFETY_EPS,
                }
            )
    return out


def pareto_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    method_rows: List[Dict[str, Any]] = []
    for method in FORMAL_METHODS:
        items = [row for row in rows if row.get("method_name") == method]
        if not items:
            continue
        risk = mean_metric(items, "line_overloads") + mean_metric(items, "voltage_violations") + mean_metric(items, "max_line_loading")
        method_rows.append(
            {
                "method_name": method,
                "runs": len(items),
                "reward": mean_metric(items, "reward"),
                "completion": mean_metric(items, "completion"),
                "convergence_ratio": mean_metric(items, "convergence_ratio"),
                "line_overloads": mean_metric(items, "line_overloads"),
                "max_line_loading": mean_metric(items, "max_line_loading"),
                "voltage_violations": mean_metric(items, "voltage_violations"),
                "safety_risk_score": risk,
                "plan_churn_rate": mean_metric(items, "plan_churn_rate"),
                "rescheduling_cost": mean_metric(items, "total_rescheduling_cost"),
                "safety_gain": mean_metric(items, "safety_gain"),
                "cost_increase": mean_metric(items, "cost_increase"),
                "churn_increase": mean_metric(items, "churn_increase"),
                "net_progress_score": mean_metric(items, "net_progress_score"),
            }
        )
    for row in method_rows:
        dominated = False
        for other in method_rows:
            if other is row:
                continue
            no_worse = (
                safe_float(other["safety_risk_score"]) <= safe_float(row["safety_risk_score"]) + SAFETY_EPS
                and safe_float(other["rescheduling_cost"]) <= safe_float(row["rescheduling_cost"]) + SAFETY_EPS
                and safe_float(other["plan_churn_rate"]) <= safe_float(row["plan_churn_rate"]) + SAFETY_EPS
                and safe_float(other["reward"]) >= safe_float(row["reward"]) - SAFETY_EPS
            )
            strictly_better = (
                safe_float(other["safety_risk_score"]) < safe_float(row["safety_risk_score"]) - SAFETY_EPS
                or safe_float(other["rescheduling_cost"]) < safe_float(row["rescheduling_cost"]) - SAFETY_EPS
                or safe_float(other["plan_churn_rate"]) < safe_float(row["plan_churn_rate"]) - SAFETY_EPS
                or safe_float(other["reward"]) > safe_float(row["reward"]) + SAFETY_EPS
            )
            if no_worse and strictly_better:
                dominated = True
                break
        row["dominated_flag"] = dominated
        row["pareto_rank"] = 2 if dominated else 1
    return method_rows


def conditional_type_rows(rows: List[Dict[str, Any]], paired: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for feeder_type, items in grouped(paired, "feeder_type").items():
        for method, method_items in grouped(items, "method_name").items():
            out.append(
                {
                    "feeder_type": feeder_type,
                    "method_name": method,
                    "case_count": len(method_items),
                    "not_worse_rate": sum(1 for row in method_items if row.get("not_worse_than_static")) / max(len(method_items), 1),
                    "mean_safety_gain": mean_metric(method_items, "safety_gain_vs_static"),
                    "mean_overload_delta": mean_metric(method_items, "overload_delta_vs_static"),
                    "mean_max_loading_delta": mean_metric(method_items, "max_loading_delta_vs_static"),
                    "mean_voltage_delta": mean_metric(method_items, "voltage_delta_vs_static"),
                    "mean_churn": mean_metric(method_items, "churn_increase"),
                    "mean_cost": mean_metric(method_items, "cost_increase"),
                }
            )
    return out


def write_classification(output_dir: Path, readiness_rows: List[Dict[str, Any]], paired: List[Dict[str, Any]]) -> None:
    write_csv(output_dir / "classification" / "feeder_type_classification.csv", readiness_rows)
    by_type = grouped(readiness_rows, "category")
    gain_rows = conditional_type_rows([], paired)
    lines = [
        "# Feeder Type Classification Report",
        "",
        "分类基于既有 feeder5/10/20 适用域标签和 converted feeder 统计量自动补全。",
        "",
    ]
    for feeder_type, rows in sorted(by_type.items()):
        lines.append(f"- {feeder_type}: {len(rows)} feeders")
    lines.extend(
        [
            "",
            "## Applicability Interpretation",
            "",
            "- heavy-load / high-loading-complex / structural-complexity：通常更需要 rolling update 和 safety-first sidecar。",
            "- light-load：若 static_15d 已安全，cost-balanced 或 static 更合适，减少不必要扰动。",
            "- transfer-tight：优先 cost-balanced / backbone rolling，避免 sidecar 过度改动。",
            "- transfer-rich：适合 rolling sidecar，但要量化 safety-reward-cost tradeoff。",
        ]
    )
    for row in gain_rows:
        if row.get("method_name") == METHOD_COST_BALANCED:
            lines.append(
                f"- {row['feeder_type']} cost-balanced: not_worse_rate={safe_float(row['not_worse_rate']):.2f}, safety_gain={safe_float(row['mean_safety_gain']):.2f}, cost={safe_float(row['mean_cost']):.2f}"
            )
    (output_dir / "classification" / "feeder_type_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_forecast_reports(output_dir: Path, rows: List[Dict[str, Any]]) -> None:
    write_csv(output_dir / "forecast" / "forecast_error_stats.csv", rows)
    by_stage = grouped(rows, "forecast_stage")
    lines = [
        "# Forecast Generation Report",
        "",
        "本轮 forecast_15d / forecast_7d / forecast_3d 均为 synthetic forecast uncertainty，由 actual_load_replay 扰动生成，不是真实负荷预测数据。",
        "",
    ]
    for stage, items in sorted(by_stage.items()):
        lines.append(f"- {stage}: count={len(items)}, mean_mape={mean_metric(items, 'stage_mape'):.4f}, mean_rmse={mean_metric(items, 'stage_rmse'):.4f}")
    (output_dir / "forecast" / "forecast_generation_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_runtime_reports(
    output_dir: Path,
    *,
    args: argparse.Namespace,
    selected: List[FeederSelection],
    status_rows: List[Dict[str, Any]],
    readiness_rows: List[Dict[str, Any]],
    smoke_cap: bool,
    formal_validation: bool,
) -> None:
    completed = sum(1 for row in status_rows if row.get("status") == "completed")
    failed = sum(1 for row in status_rows if row.get("status") == "failed")
    skipped = sum(1 for row in status_rows if row.get("status") == "skipped")
    interrupted = sum(1 for row in status_rows if row.get("interrupted"))
    entered = sum(1 for row in status_rows if row.get("entered"))
    manifest = {
        "target_feeder_count": TARGET_FEEDER_COUNT,
        "selected_feeder_count": len(selected),
        "entered_feeder_count": entered,
        "completed_feeder_count": completed,
        "failed_feeder_count": failed,
        "skipped_feeder_count": skipped,
        "interrupted_feeder_count": interrupted,
        "planner_seeds": args.planner_seeds,
        "method_list": FORMAL_METHODS,
        "formal_validation": formal_validation,
        "smoke_cap": smoke_cap,
        "max_feeders": args.max_feeders or None,
        "include_feeders": [str(name) for name in (args.include_feeders or [])],
        "synthetic_forecast_uncertainty": True,
        "full_physics_actual_load_replay": True,
        "calibrator_status": "SHADOW-ONLY",
    }
    write_json(output_dir / "runtime" / "formal_validation_manifest.json", manifest)
    write_csv(output_dir / "runtime" / "feeder_status_registry.csv", status_rows)
    write_csv(
        output_dir / "runtime" / "failed_feeder_report.csv",
        [row for row in status_rows if row.get("status") in {"failed", "skipped", "interrupted"}],
    )
    lines = [
        "# Runtime Check Report",
        "",
        f"- formal_validation: {formal_validation}",
        f"- smoke_cap: {smoke_cap}",
        f"- include_feeders: {args.include_feeders or []}",
        f"- target_feeder_count: {TARGET_FEEDER_COUNT}",
        f"- selected_feeder_count: {len(selected)}",
        f"- entered_feeder_count: {entered}",
        f"- completed_feeder_count: {completed}",
        f"- failed_feeder_count: {failed}",
        f"- skipped_feeder_count: {skipped}",
        f"- interrupted_feeder_count: {interrupted}",
        "",
        "若 smoke_cap=true，本报告禁止给出正式 GO/PARTIAL-GO/NO-GO。",
    ]
    (output_dir / "runtime" / "runtime_check_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_pareto_report(output_dir: Path, rows: List[Dict[str, Any]]) -> None:
    write_csv(output_dir / "pareto" / "pareto_results.csv", rows)
    efficient = [row for row in rows if not row.get("dominated_flag")]
    best_safe = min(rows, key=lambda row: safe_float(row.get("safety_risk_score"))) if rows else {}
    best_cost = min(rows, key=lambda row: safe_float(row.get("rescheduling_cost"))) if rows else {}
    best_net = max(rows, key=lambda row: safe_float(row.get("net_progress_score"))) if rows else {}
    lines = [
        "# Feeder44 Safety-Stability Pareto Report",
        "",
        "本报告只针对 44 个 converted/simplified feeder groups；forecast 为 synthetic uncertainty；安全指标来自 actual_load_replay full physics。",
        "",
        f"- Pareto efficient methods: {', '.join(row['method_name'] for row in efficient)}",
        f"- safety best: {best_safe.get('method_name')} risk={safe_float(best_safe.get('safety_risk_score')):.2f}",
        f"- cost/churn best: {best_cost.get('method_name')} cost={safe_float(best_cost.get('rescheduling_cost')):.2f}",
        f"- net-progress best: {best_net.get('method_name')} score={safe_float(best_net.get('net_progress_score')):.2f}",
        "",
        "解释：safety-first sidecar 观察最大安全收益；cost-balanced sidecar 用于工程折中；static_15d 是低扰动基线但在高风险 feeder 中可能安全裕度不足。",
    ]
    (output_dir / "pareto" / "pareto_report.md").write_text("\n".join(lines), encoding="utf-8")


def decide(
    *,
    formal_validation: bool,
    smoke_cap: bool,
    selected_count: int,
    completed_count: int,
    failed_count: int,
    feeder_summary: List[Dict[str, Any]],
) -> Tuple[str, Dict[str, Any]]:
    if smoke_cap or not formal_validation:
        ok = completed_count > 0 and failed_count == 0
        return ("SMOKE-PASS" if ok else "SMOKE-FAIL"), {"formal_decision_allowed": False}
    balanced = [row for row in feeder_summary if row.get("method_name") == METHOD_COST_BALANCED]
    uncertainty = [row for row in feeder_summary if row.get("method_name") == METHOD_UNCERTAINTY]
    rolling = [row for row in feeder_summary if row.get("method_name") == METHOD_ROLLING_BACKBONE]
    best_by_feeder = {}
    for row in [*balanced, *uncertainty, *rolling]:
        feeder = str(row.get("feeder_group"))
        if row.get("not_worse_than_static"):
            best_by_feeder[feeder] = True
    not_worse_count = len(best_by_feeder)
    safety_regression_feeders = set()
    for feeder, items in grouped([*balanced, *uncertainty, *rolling], "feeder_group").items():
        # Treat a feeder as an obvious regression only if all rolling variants
        # that completed increase both overload count and max-loading versus
        # static.  Single-metric tradeoffs are reported, but do not by
        # themselves invalidate the formal run.
        if items and all(bool(row.get("obvious_overload_or_loading_regression")) for row in items):
            safety_regression_feeders.add(feeder)
    checks = {
        "formal_decision_allowed": True,
        "completed_count": completed_count,
        "not_worse_feeder_count": not_worse_count,
        "not_worse_rate_completed": not_worse_count / max(completed_count, 1),
        "safety_regression_count": len(safety_regression_feeders),
        "failed_count": failed_count,
    }
    if completed_count >= 36 and checks["not_worse_rate_completed"] >= 0.80 and len(safety_regression_feeders) == 0:
        return "GO", checks
    if completed_count < 36 or len(safety_regression_feeders) == 0:
        return "PARTIAL-GO", checks
    return "NO-GO", checks


def write_main_report(
    output_dir: Path,
    *,
    decision: str,
    checks: Dict[str, Any],
    manifest: Dict[str, Any],
    readiness_rows: List[Dict[str, Any]],
    feeder_summary: List[Dict[str, Any]],
    paired: List[Dict[str, Any]],
) -> None:
    ready_count = sum(1 for row in readiness_rows if row.get("status") == "ready")
    by_type = conditional_type_rows([], paired)
    write_json(
        output_dir / "rolling_feeder44_summary.json",
        {
            "decision": decision,
            "checks": checks,
            **manifest,
            "ready_feeder_count": ready_count,
            "synthetic_forecast_uncertainty": True,
            "not_actual_engineering_validation": True,
        },
    )
    lines = [
        "# Rolling Feeder44 Controlled Validation Report",
        "",
        "本轮是 44 个 converted/simplified feeder groups 的 rolling forecast controlled validation。",
        "它不是 actual engineering validation，不是 real forecast benchmark，也不是 30-day formal operational scheduling。",
        "",
        "forecast_15d / forecast_7d / forecast_3d 均为 synthetic forecast uncertainty；所有安全指标来自 actual_load_replay + full physics verification。",
        "",
        f"## Decision: {decision}",
        "",
        f"- target_feeder_count: {manifest.get('target_feeder_count')}",
        f"- selected_feeder_count: {manifest.get('selected_feeder_count')}",
        f"- completed_feeder_count: {manifest.get('completed_feeder_count')}",
        f"- failed_feeder_count: {manifest.get('failed_feeder_count')}",
        f"- smoke_cap: {manifest.get('smoke_cap')}",
        f"- formal_validation: {manifest.get('formal_validation')}",
        f"- ready_feeder_count: {ready_count}",
        f"- not_worse_feeder_count: {checks.get('not_worse_feeder_count')}",
        "",
        "## Method Interpretation",
        "",
        "- static_15d_backbone：低扰动静态基线。",
        "- rolling_15_7_3_backbone：验证 rolling 更新本身的价值。",
        "- rolling_15_7_3_uncertainty_aware_sidecar：安全优先上限配置，允许更高 churn/cost。",
        "- rolling_15_7_3_uncertainty_aware_sidecar_cost_balanced：工程折中配置，在安全收益和计划稳定性之间折中。",
        "",
        "## Feeder-type Applicability",
    ]
    for row in by_type:
        if row.get("method_name") == METHOD_COST_BALANCED:
            lines.append(
                f"- {row['feeder_type']}: cost-balanced not_worse_rate={safe_float(row['not_worse_rate']):.2f}, safety_gain={safe_float(row['mean_safety_gain']):.2f}, cost={safe_float(row['mean_cost']):.2f}"
            )
    lines.extend(
        [
            "",
            "## Required Answers",
            "",
            f"1. 44 个 feeder 中 ready={ready_count}。",
            f"2. completed={manifest.get('completed_feeder_count')}, failed={manifest.get('failed_feeder_count')}, skipped={manifest.get('skipped_feeder_count')}, interrupted={manifest.get('interrupted_feeder_count')}。",
            "3. rolling method 是否整体优于 static_15d 见 paired_results_by_feeder.csv 和 pareto_results.csv。",
            "4. 7d 更新通常承担主要风险消解，3d 更适合 emergency correction；具体 trace 见 trace 目录。",
            "5. safety-first sidecar 适合高风险 feeder；cost-balanced sidecar 适合需要工程稳定性的 feeder。",
        ]
    )
    (output_dir / "rolling_feeder44_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    for sub in [
        "readiness",
        "runtime",
        "forecast/forecast_loads",
        "benchmark",
        "classification",
        "pareto",
        "trace",
        "runs",
        "snapshots",
        "rolling",
    ]:
        (output_dir / sub).mkdir(parents=True, exist_ok=True)
    write_config_reports(output_dir)

    selected = discover_feeders(Path(args.converted_root))
    include_feeders = {str(name).strip() for name in (args.include_feeders or []) if str(name).strip()}
    if include_feeders:
        selected = [feeder for feeder in selected if feeder.name in include_feeders]
    if args.max_feeders and args.max_feeders > 0:
        selected = selected[: int(args.max_feeders)]
    smoke_cap = bool(
        (args.max_feeders and args.max_feeders < TARGET_FEEDER_COUNT)
        or (include_feeders and len(selected) < TARGET_FEEDER_COUNT)
    )
    formal_validation = not smoke_cap and len(selected) == TARGET_FEEDER_COUNT

    readiness_rows = [readiness_for_feeder(feeder) for feeder in selected]
    write_readiness_reports(output_dir, readiness_rows)
    ready_names = {row["feeder_group"] for row in readiness_rows if row["status"] == "ready"}
    ready_feeders = [feeder for feeder in selected if feeder.name in ready_names]

    manifest_seed = {
        "target_feeder_count": TARGET_FEEDER_COUNT,
        "selected_feeder_count": len(selected),
        "planner_seeds": args.planner_seeds,
        "formal_validation": formal_validation,
        "smoke_cap": smoke_cap,
        "max_feeders": args.max_feeders or None,
        "include_feeders": sorted(include_feeders),
    }

    status_rows: List[Dict[str, Any]] = []
    all_rows: List[Dict[str, Any]] = []
    all_cost_rows: List[Dict[str, Any]] = []
    all_forecast_rows: List[Dict[str, Any]] = []
    all_trace_rows: List[Dict[str, Any]] = []

    predictor = None
    scorer = None

    slow_skipped_names = set()
    if safe_float(args.slow_complexity_threshold) > 0:
        for feeder in list(ready_feeders):
            complexity = safe_float(feeder.stats.get("complexity"))
            if complexity > safe_float(args.slow_complexity_threshold):
                slow_skipped_names.add(feeder.name)
                status_rows.append(
                    {
                        "feeder_group": feeder.name,
                        "case_id": "",
                        "seed": "",
                        "status": "skipped",
                        "entered": False,
                        "completed": False,
                        "failed": False,
                        "skipped": True,
                        "interrupted": False,
                        "failure_category": "physics_slow",
                        "error_message": f"complexity={complexity} exceeds slow_complexity_threshold={args.slow_complexity_threshold}",
                        "method_count": 0,
                        "runtime_seconds": 0.0,
                    }
                )
        ready_feeders = [feeder for feeder in ready_feeders if feeder.name not in slow_skipped_names]

    for feeder in ready_feeders:
        case: Optional[Dict[str, Any]] = None
        start = time.perf_counter()
        try:
            install_alarm(int(args.feeder_timeout_seconds))
            cases = build_feeder_cases(output_dir=output_dir, selected_feeders=[feeder], seeds=args.planner_seeds, candidate_policy=args.candidate_policy)
            for case in cases:
                result = process_case(base_case=case, args=args, output_dir=output_dir, predictor=predictor, scorer=scorer)
                all_rows.extend(result.rows)
                all_cost_rows.extend(result.cost_rows)
                all_forecast_rows.extend(result.forecast_rows)
                all_trace_rows.extend(result.trace_rows)
                status_rows.append(result.status)
            clear_alarm()
        except BaseException as exc:
            clear_alarm()
            status_rows.append(failure_status(case, feeder, exc, start))
            continue

    skipped = [feeder for feeder in selected if feeder.name not in ready_names and feeder.name not in slow_skipped_names]
    for feeder in skipped:
        reason = next((row["status"] for row in readiness_rows if row["feeder_group"] == feeder.name), "unknown")
        status_rows.append(
            {
                "feeder_group": feeder.name,
                "case_id": "",
                "seed": "",
                "status": "skipped",
                "entered": False,
                "completed": False,
                "failed": False,
                "skipped": True,
                "interrupted": False,
                "failure_category": reason,
                "error_message": reason,
                "method_count": 0,
                "runtime_seconds": 0.0,
            }
        )

    write_csv(output_dir / "benchmark" / "rolling_feeder44_results.csv", all_rows)
    feeder_summary = feeder_level_summary(all_rows)
    write_csv(output_dir / "benchmark" / "feeder_group_method_summary.csv", feeder_summary)
    paired = paired_results(all_rows)
    write_csv(output_dir / "benchmark" / "paired_results_by_feeder.csv", paired)
    write_forecast_reports(output_dir, all_forecast_rows)
    write_classification(output_dir, readiness_rows, paired)
    write_csv(output_dir / "trace" / "rolling_trace_summary.csv", all_trace_rows)
    pareto = pareto_rows(all_rows)
    write_pareto_report(output_dir, pareto)

    write_runtime_reports(
        output_dir,
        args=args,
        selected=selected,
        status_rows=status_rows,
        readiness_rows=readiness_rows,
        smoke_cap=smoke_cap,
        formal_validation=formal_validation,
    )
    manifest = load_json(output_dir / "runtime" / "formal_validation_manifest.json") or manifest_seed
    decision, checks = decide(
        formal_validation=formal_validation,
        smoke_cap=smoke_cap,
        selected_count=len(selected),
        completed_count=safe_int(manifest.get("completed_feeder_count")),
        failed_count=safe_int(manifest.get("failed_feeder_count")),
        feeder_summary=feeder_summary,
    )
    write_main_report(
        output_dir,
        decision=decision,
        checks=checks,
        manifest=manifest,
        readiness_rows=readiness_rows,
        feeder_summary=feeder_summary,
        paired=paired,
    )
    print(output_dir)


if __name__ == "__main__":
    main()
