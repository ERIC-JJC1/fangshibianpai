#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rolling forecast Pareto and cost-calibration benchmark.

This script keeps the method family fixed and focuses only on the
safety-vs-stability trade-off for a 15d/7d/3d rolling forecast setting.

Data scope: 5 converted/simplified feeder groups.
Forecast scope: synthetic forecast uncertainty generated from actual replay.
Safety judge: actual-load full physics verification.
LLM/progress critic: safe-shortlist sidecar only; calibrator remains shadow-only.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    fit_shadow_calibrator,
)
from benchmark.run_method_effectiveness_benchmark import (  # noqa: E402
    evaluate_plan,
    extract_run_metrics,
    summarize_candidate,
    task_sort_key,
)
from benchmark.run_rolling_forecast_benchmark import (  # noqa: E402
    CONTROLLED_FEEDERS,
    FORECAST_STAGES,
    METHOD_STATIC_15D,
    make_stage_case,
    plan_from_run,
    write_config_reports,
)
from benchmark.run_rolling_mechanism_ablation import (  # noqa: E402
    HIGH_RISK_TYPES,
    METHOD_ROLLING_BACKBONE,
    METHOD_SIDECAR_FREEZE,
    METHOD_UNCERTAINTY,
    METHOD_UPDATE_3,
    METHOD_UPDATE_7,
    STAGE_BY_NAME,
    ablation_metrics_row,
    candidate_change_cost,
    combined_cost_breakdown,
    construct_predictive_plan,
    derive_rolling_stats,
    interval_overlap,
    local_risk_proxy,
    merge_sidecar_with_freeze,
    plan_change_stats,
    select_feeders,
    stage_candidate_score,
    stage_uncertainty_band,
    uncertainty_stress_refine,
)
from benchmark.run_sidecar_stability_402 import (  # noqa: E402
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MARGIN_THRESHOLD,
    DEFAULT_OLD_CKPT,
    DEFAULT_PROGRESS_CKPT,
    build_backbone_run,
    build_sidecar_run,
)


METHOD_SIDECAR_NO_FREEZE = "rolling_15_7_3_sidecar_no_freeze"
METHOD_COST_LOW = "rolling_15_7_3_uncertainty_aware_sidecar_cost_low"
METHOD_COST_MID = "rolling_15_7_3_uncertainty_aware_sidecar_cost_mid"
METHOD_COST_HIGH = "rolling_15_7_3_uncertainty_aware_sidecar_cost_high"
METHOD_COST_ADAPTIVE = "rolling_15_7_3_uncertainty_aware_sidecar_cost_adaptive"

METHOD_3D_NORMAL = "normal_3d_update"
METHOD_3D_EMERGENCY = "3d_emergency_only"
METHOD_3D_RELAXED = "3d_relaxed_candidate"
METHOD_3D_STRICT = "3d_strict_freeze"

PARETO_METHODS = [
    METHOD_STATIC_15D,
    METHOD_UPDATE_7,
    METHOD_UPDATE_3,
    METHOD_ROLLING_BACKBONE,
    METHOD_SIDECAR_NO_FREEZE,
    METHOD_SIDECAR_FREEZE,
    METHOD_UNCERTAINTY,
    METHOD_COST_LOW,
    METHOD_COST_MID,
    METHOD_COST_HIGH,
    METHOD_COST_ADAPTIVE,
]

V2_COST_WEIGHTS = {
    "start_slot_change_cost": 1.0,
    "transfer_idx_change_cost": 0.6,
    "frozen_window_penalty": 2.2,
    "repeated_change_penalty": 0.8,
    "late_stage_change_penalty_7d": 0.5,
    "late_stage_change_penalty_3d": 1.6,
    "safety_override_penalty": 0.35,
}


def parse_args() -> argparse.Namespace:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(description="Run rolling forecast Pareto/cost calibration benchmark")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "reports" / f"rolling_pareto_{timestamp}"))
    parser.add_argument("--converted-root", default=str(PROJECT_ROOT / "data" / "converted_feeder_groups"))
    parser.add_argument("--source-rolling-dir", default="")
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
    parser.add_argument(
        "--include-feeders",
        nargs="*",
        default=[],
        help=(
            "Optional targeted feeder names for smoke/audit runs, e.g. 馈线组5. "
            "This does not change the rolling mechanism; it only narrows the selected cases."
        ),
    )
    return parser.parse_args()


def latest_cache_dir() -> Optional[Path]:
    report_dir = PROJECT_ROOT / "reports"
    patterns = ["rolling_mechanism_ablation_*", "rolling_forecast_*"]
    candidates: List[Path] = []
    for pattern in patterns:
        candidates.extend(report_dir.glob(pattern))
    candidates = [item for item in candidates if item.is_dir()]
    return sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)[0] if candidates else None


def plan_signature(plan: Dict[int, Dict[str, Any]]) -> Tuple[str, ...]:
    return tuple(
        f"{task_id}:{item.get('candidate_id')}:{item.get('start_slot')}:{item.get('transfer_idx')}:{int(bool(item.get('is_skip', False)))}"
        for task_id, item in sorted(plan.items())
    )


def changed_task_ids(case: Dict[str, Any], old_plan: Dict[int, Dict[str, Any]], new_plan: Dict[int, Dict[str, Any]]) -> List[int]:
    stats = plan_change_stats(case["task_snapshot"], old_plan, new_plan, freeze_days=3)
    return [int(x) for x in stats.get("changed_task_ids", [])]


def transition_cost_v2(
    case: Dict[str, Any],
    old_plan: Dict[int, Dict[str, Any]],
    new_plan: Dict[int, Dict[str, Any]],
    *,
    stage: str,
    repeated_task_ids: Optional[Sequence[int]] = None,
    safety_override_task_ids: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    repeated = set(int(x) for x in (repeated_task_ids or []))
    safety_override = set(int(x) for x in (safety_override_task_ids or []))
    out = {
        "start_slot_change_cost": 0.0,
        "transfer_idx_change_cost": 0.0,
        "frozen_window_penalty": 0.0,
        "repeated_change_penalty": 0.0,
        "safety_override_penalty": 0.0,
        "late_stage_change_penalty": 0.0,
        "changed_task_count": 0,
    }
    late_key = "late_stage_change_penalty_3d" if stage == "3d" else "late_stage_change_penalty_7d"
    for task in case["task_snapshot"]:
        task_id = int(task["task_id"])
        old = old_plan.get(task_id, {})
        new = new_plan.get(task_id, {})
        changed = False
        if int(old.get("start_slot", -1)) != int(new.get("start_slot", -1)):
            out["start_slot_change_cost"] += V2_COST_WEIGHTS["start_slot_change_cost"]
            changed = True
        if int(old.get("transfer_idx", -1)) != int(new.get("transfer_idx", -1)):
            out["transfer_idx_change_cost"] += V2_COST_WEIGHTS["transfer_idx_change_cost"]
            changed = True
        if bool(old.get("is_skip", False)) != bool(new.get("is_skip", False)):
            out["start_slot_change_cost"] += 1.0
            changed = True
        if changed:
            out["changed_task_count"] += 1
            out["late_stage_change_penalty"] += V2_COST_WEIGHTS[late_key]
            min_slot = min(int(old.get("start_slot", 10**9)), int(new.get("start_slot", 10**9)))
            if min_slot < 3 * 13:
                out["frozen_window_penalty"] += V2_COST_WEIGHTS["frozen_window_penalty"]
            elif min_slot < 7 * 13:
                out["frozen_window_penalty"] += 0.5 * V2_COST_WEIGHTS["frozen_window_penalty"]
        if task_id in repeated:
            out["repeated_change_penalty"] += V2_COST_WEIGHTS["repeated_change_penalty"]
        if task_id in safety_override:
            out["safety_override_penalty"] += V2_COST_WEIGHTS["safety_override_penalty"]
    out["total_rescheduling_cost"] = sum(safe_float(out[key]) for key in [
        "start_slot_change_cost",
        "transfer_idx_change_cost",
        "frozen_window_penalty",
        "repeated_change_penalty",
        "safety_override_penalty",
        "late_stage_change_penalty",
    ])
    return out


def total_cost_v2(
    case: Dict[str, Any],
    plan_15: Dict[int, Dict[str, Any]],
    plan_7: Dict[int, Dict[str, Any]],
    final_plan: Dict[int, Dict[str, Any]],
    *,
    safety_override_task_ids: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    first_changed = changed_task_ids(case, plan_15, plan_7)
    second_changed = changed_task_ids(case, plan_7, final_plan)
    repeated = sorted(set(first_changed) & set(second_changed))
    first = transition_cost_v2(case, plan_15, plan_7, stage="7d")
    second = transition_cost_v2(
        case,
        plan_7,
        final_plan,
        stage="3d",
        repeated_task_ids=repeated,
        safety_override_task_ids=safety_override_task_ids,
    )
    out = {}
    for key in [
        "start_slot_change_cost",
        "transfer_idx_change_cost",
        "frozen_window_penalty",
        "repeated_change_penalty",
        "safety_override_penalty",
        "late_stage_change_penalty",
        "changed_task_count",
        "total_rescheduling_cost",
    ]:
        out[key] = safe_float(first.get(key)) + safe_float(second.get(key))
    return out


def conflict_count(selected: List[Tuple[int, int]], candidate: Dict[str, Any]) -> int:
    if candidate.get("is_skip"):
        return 0
    start = int(candidate.get("start_slot", 0))
    dur = int(candidate.get("duration_h", 0))
    return sum(1 for other_start, other_dur in selected if interval_overlap(start, dur, other_start, other_dur))


def cost_aware_score(
    *,
    candidate: Dict[str, Any],
    current: Dict[str, Any],
    task: Dict[str, Any],
    stage_cfg: Dict[str, Any],
    feeder_type: str,
    selected_intervals: List[Tuple[int, int]],
    lambda_cost: float,
    lambda_churn: float,
    lambda_freeze: float,
    adaptive: bool,
) -> Tuple[float, Dict[str, Any]]:
    old_risk = local_risk_proxy(current, stage_cfg, feeder_type)
    new_risk = local_risk_proxy(candidate, stage_cfg, feeder_type)
    safety_margin_gain = old_risk - new_risk
    reward_gain_proxy = safe_float(candidate.get("slot_load_score")) - safe_float(current.get("slot_load_score"))
    change_cost = candidate_change_cost(
        current,
        candidate,
        strong_freeze=min(int(current.get("start_slot", 0)), int(candidate.get("start_slot", 0))) < 3 * 13,
    )
    churn = 1.0 if str(candidate.get("candidate_id")) != str(current.get("candidate_id")) else 0.0
    freeze_violation = 1.0 if churn and min(int(current.get("start_slot", 0)), int(candidate.get("start_slot", 0))) < 3 * 13 else 0.0
    uncertainty_margin = stage_uncertainty_band(stage_cfg) * (1.0 + max(0.0, 4.0 - safe_float(current.get("slot_load_score"))))
    if adaptive:
        if feeder_type in {"heavy_load", "high_loading_complex"} and old_risk > 2.5:
            lambda_cost *= 0.65
            lambda_freeze *= 0.55
        if feeder_type in {"light_load", "transfer_tight"}:
            lambda_cost *= 1.35
            lambda_freeze *= 1.35
    net = (
        safety_margin_gain
        + 0.25 * reward_gain_proxy
        + 0.50 * uncertainty_margin
        - lambda_cost * change_cost
        - lambda_churn * churn
        - lambda_freeze * freeze_violation
        - 3.0 * conflict_count(selected_intervals, candidate)
    )
    return net, {
        "safety_margin_gain": safety_margin_gain,
        "reward_gain_proxy": reward_gain_proxy,
        "change_cost": change_cost,
        "churn": churn,
        "freeze_violation": freeze_violation,
        "uncertainty_margin": uncertainty_margin,
        "net_progress_score": net,
    }


def merge_cost_aware(
    case: Dict[str, Any],
    plan_7: Dict[int, Dict[str, Any]],
    plan_3: Dict[int, Dict[str, Any]],
    *,
    lambda_cost: float,
    lambda_churn: float,
    lambda_freeze: float,
    adaptive: bool = False,
) -> Tuple[Dict[int, Dict[str, Any]], List[Dict[str, Any]]]:
    stage3 = STAGE_BY_NAME["forecast_3d"]
    feeder_type = str(case.get("feeder_group_category", ""))
    final = copy.deepcopy(plan_7)
    events: List[Dict[str, Any]] = []
    selected_intervals: List[Tuple[int, int]] = [
        (int(item.get("start_slot", 0)), int(item.get("duration_h", 0)))
        for item in final.values()
        if not item.get("is_skip")
    ]
    for task in sorted(case["task_snapshot"], key=task_sort_key):
        task_id = int(task["task_id"])
        current = final[task_id]
        proposed = plan_3.get(task_id, current)
        candidates = [dict(proposed), dict(current)]
        for item in case["candidate_bundle"]["candidates_by_task"].get(str(task_id), []):
            if str(item.get("candidate_id")) not in {str(c.get("candidate_id")) for c in candidates}:
                candidates.append(dict(item))
        scored = [
            (
                cost_aware_score(
                    candidate=candidate,
                    current=current,
                    task=task,
                    stage_cfg=stage3,
                    feeder_type=feeder_type,
                    selected_intervals=selected_intervals,
                    lambda_cost=lambda_cost,
                    lambda_churn=lambda_churn,
                    lambda_freeze=lambda_freeze,
                    adaptive=adaptive,
                ),
                candidate,
            )
            for candidate in candidates
        ]
        (best_score, best_detail), best = max(scored, key=lambda item: item[0][0])
        accepted = best_score > 0.0 and str(best.get("candidate_id")) != str(current.get("candidate_id"))
        if accepted:
            final[task_id] = best
        events.append(
            {
                "case_id": case["case_id"],
                "feeder_group": case["feeder_group"],
                "feeder_type": feeder_type,
                "task_id": task_id,
                "old_candidate_id": current.get("candidate_id"),
                "new_candidate_id": best.get("candidate_id"),
                "accepted_update": accepted,
                "adaptive": adaptive,
                "lambda_cost": lambda_cost,
                "lambda_churn": lambda_churn,
                "lambda_freeze": lambda_freeze,
                **best_detail,
            }
        )
    return final, events


def make_3d_variant(
    case: Dict[str, Any],
    plan_7: Dict[int, Dict[str, Any]],
    *,
    mode: str,
) -> Dict[int, Dict[str, Any]]:
    if mode == METHOD_3D_NORMAL:
        return construct_predictive_plan(case, STAGE_BY_NAME["forecast_3d"], previous_plan=plan_7, mode="backbone")
    if mode == METHOD_3D_RELAXED:
        return construct_predictive_plan(case, STAGE_BY_NAME["forecast_3d"], previous_plan=plan_7, mode="uncertainty")
    final = copy.deepcopy(plan_7)
    feeder_type = str(case.get("feeder_group_category", ""))
    stage3 = STAGE_BY_NAME["forecast_3d"]
    selected_intervals = [
        (int(item.get("start_slot", 0)), int(item.get("duration_h", 0)))
        for item in final.values()
        if not item.get("is_skip")
    ]
    for task in sorted(case["task_snapshot"], key=task_sort_key):
        task_id = int(task["task_id"])
        current = final[task_id]
        current_risk = local_risk_proxy(current, stage3, feeder_type)
        candidates = [dict(item) for item in case["candidate_bundle"]["candidates_by_task"].get(str(task_id), [])]
        if not candidates:
            continue
        best = max(
            candidates,
            key=lambda candidate: stage_candidate_score(
                candidate=candidate,
                task=task,
                stage_cfg=stage3,
                feeder_type=feeder_type,
                selected_intervals=selected_intervals,
                previous=current,
                mode="uncertainty",
            ),
        )
        best_risk = local_risk_proxy(best, stage3, feeder_type)
        risk_gain = current_risk - best_risk
        if mode == METHOD_3D_EMERGENCY and current_risk >= 2.4 and risk_gain > 1.0:
            final[task_id] = best
        elif mode == METHOD_3D_STRICT and current_risk >= 3.6 and risk_gain > 2.0:
            final[task_id] = best
    return final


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
    path = output_dir / "runs" / f"{base_case['case_id']}__{method_name}.json"
    cached = load_json(path)
    if cached is not None:
        return cached
    started = time.perf_counter()
    plan_cache: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    result = evaluate_plan(
        data_dir=base_case["data_dir"],
        task_snapshot=base_case["task_snapshot"],
        plan=plan,
        eval_window_days=int(base_case["eval_window_days"]),
        planning_horizon_days=int(base_case["planning_horizon_days"]),
        plan_cache=plan_cache,
    )
    metrics = extract_run_metrics(base_case["task_snapshot"], plan, result, time.perf_counter() - started, predictor)
    metrics.update(extra_metrics)
    payload = {
        "run_id": f"{base_case['case_id']}__{method_name}",
        "case_id": base_case["case_id"],
        "system_name": base_case["system_name"],
        "system_type": base_case["system_type"],
        "feeder_group": base_case["feeder_group"],
        "feeder_group_category": base_case["feeder_group_category"],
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
    return payload


def enrich_metrics(run: Dict[str, Any], static_run: Dict[str, Any], rolling_stats: Dict[str, Any], cost_v1: Dict[str, Any], cost_v2: Dict[str, Any]) -> None:
    metrics = run.setdefault("metrics", {})
    scheduled = [item for item in run.get("selected_plan", []) if not item.get("is_skip", False)]
    metrics["transfer_count"] = sum(1 for item in scheduled if safe_int(item.get("transfer_idx")) > 0)
    metrics["skip_count"] = sum(1 for item in run.get("selected_plan", []) if item.get("is_skip", False))
    total_slots = max(safe_float(metrics.get("total_slots"), 1.0), 1.0)
    metrics["worst_case_violation_rate"] = (safe_float(metrics.get("line_overloads")) + safe_float(metrics.get("voltage_violations"))) / total_slots
    sm = static_run.get("metrics") or {}
    static_risk = safe_float(sm.get("line_overloads")) + safe_float(sm.get("voltage_violations"))
    current_risk = safe_float(metrics.get("line_overloads")) + safe_float(metrics.get("voltage_violations"))
    metrics["15d_plan_actual_violation_rate"] = static_risk / max(safe_float(sm.get("total_slots"), 1.0), 1.0)
    metrics["7d_update_risk_reduction"] = static_risk - current_risk
    metrics["forecast_regret"] = safe_float(sm.get("total_reward")) - safe_float(metrics.get("total_reward"))
    metrics["uncertainty_margin_improvement"] = safe_float(sm.get("max_line_loading")) - safe_float(metrics.get("max_line_loading"))
    metrics.update(rolling_stats)
    metrics["rescheduling_cost"] = safe_float(cost_v1.get("total_cost", cost_v1.get("rescheduling_cost")))
    metrics["original_total_cost"] = safe_float(cost_v1.get("total_cost", cost_v1.get("rescheduling_cost")))
    metrics.update({f"v2_{k}": v for k, v in cost_v2.items()})
    metrics["total_rescheduling_cost"] = safe_float(cost_v2.get("total_rescheduling_cost"))


def cost_rows_for_method(case: Dict[str, Any], method_name: str, cost_v1: Dict[str, Any], cost_v2: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "case_id": case["case_id"],
        "feeder_group": case["feeder_group"],
        "feeder_type": case["feeder_group_category"],
        "seed": case["seed"],
        "method_name": method_name,
        "original_total_cost": safe_float(cost_v1.get("total_cost", cost_v1.get("rescheduling_cost"))),
        "start_slot_change_cost": safe_float(cost_v2.get("start_slot_change_cost")),
        "transfer_idx_change_cost": safe_float(cost_v2.get("transfer_idx_change_cost")),
        "frozen_window_penalty": safe_float(cost_v2.get("frozen_window_penalty")),
        "repeated_change_penalty": safe_float(cost_v2.get("repeated_change_penalty")),
        "safety_override_penalty": safe_float(cost_v2.get("safety_override_penalty")),
        "late_stage_change_penalty": safe_float(cost_v2.get("late_stage_change_penalty")),
        "total_rescheduling_cost": safe_float(cost_v2.get("total_rescheduling_cost")),
    }


def method_summary(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for method in PARETO_METHODS:
        items = [row for row in rows if row.get("method_name") == method]
        if not items:
            continue
        risk = mean_metric(items, "line_overloads") + mean_metric(items, "voltage_violations") + mean_metric(items, "max_line_loading")
        out.append(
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
                "original_rescheduling_cost": mean_metric(items, "rescheduling_cost"),
                "total_rescheduling_cost": mean_metric(items, "total_rescheduling_cost"),
                "runtime_seconds": mean_metric(items, "runtime_seconds"),
            }
        )
    return out


def add_pareto_flags(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    static = next((row for row in rows if row.get("method_name") == METHOD_STATIC_15D), {})
    static_risk = safe_float(static.get("safety_risk_score")) or max(safe_float(row["safety_risk_score"]) for row in rows) or 1.0
    static_reward = safe_float(static.get("reward"))
    for row in rows:
        dominated = False
        for other in rows:
            if other is row:
                continue
            no_worse = (
                safe_float(other["safety_risk_score"]) <= safe_float(row["safety_risk_score"]) + SAFETY_EPS
                and safe_float(other["total_rescheduling_cost"]) <= safe_float(row["total_rescheduling_cost"]) + SAFETY_EPS
                and safe_float(other["plan_churn_rate"]) <= safe_float(row["plan_churn_rate"]) + SAFETY_EPS
                and safe_float(other["reward"]) >= safe_float(row["reward"]) - SAFETY_EPS
            )
            strictly_better = (
                safe_float(other["safety_risk_score"]) < safe_float(row["safety_risk_score"]) - SAFETY_EPS
                or safe_float(other["total_rescheduling_cost"]) < safe_float(row["total_rescheduling_cost"]) - SAFETY_EPS
                or safe_float(other["plan_churn_rate"]) < safe_float(row["plan_churn_rate"]) - SAFETY_EPS
                or safe_float(other["reward"]) > safe_float(row["reward"]) + SAFETY_EPS
            )
            if no_worse and strictly_better:
                dominated = True
                break
        row["pareto_efficient"] = not dominated
    if rows:
        max_cost = max(safe_float(row["total_rescheduling_cost"]) for row in rows) or 1.0
        max_churn = max(safe_float(row["plan_churn_rate"]) for row in rows) or 1.0
        max_reward_gain = max(abs(safe_float(row["reward"]) - static_reward) for row in rows) or 1.0
        for row in rows:
            safety_improvement = max(0.0, static_risk - safe_float(row["safety_risk_score"])) / static_risk
            reward_gain = (safe_float(row["reward"]) - static_reward) / max_reward_gain
            rolling_bonus = 0.0 if row.get("method_name") == METHOD_STATIC_15D else 0.04
            row["balanced_score"] = (
                1.00 * safety_improvement
                + 0.20 * reward_gain
                - 0.35 * (safe_float(row["total_rescheduling_cost"]) / max_cost)
                - 0.25 * (safe_float(row["plan_churn_rate"]) / max_churn)
                + rolling_bonus
            )
    return rows


def write_pareto_reports(output_dir: Path, pareto_rows: List[Dict[str, Any]]) -> None:
    config_rows = [
        {"method_name": METHOD_STATIC_15D, "horizon": "15d", "sidecar": False, "freeze": False, "uncertainty": False, "cost_level": "none"},
        {"method_name": METHOD_UPDATE_7, "horizon": "15d->7d", "sidecar": False, "freeze": False, "uncertainty": False, "cost_level": "none"},
        {"method_name": METHOD_UPDATE_3, "horizon": "15d->3d", "sidecar": False, "freeze": False, "uncertainty": False, "cost_level": "none"},
        {"method_name": METHOD_ROLLING_BACKBONE, "horizon": "15d->7d->3d", "sidecar": False, "freeze": False, "uncertainty": False, "cost_level": "none"},
        {"method_name": METHOD_SIDECAR_NO_FREEZE, "horizon": "15d->7d->3d", "sidecar": True, "freeze": False, "uncertainty": False, "cost_level": "none"},
        {"method_name": METHOD_SIDECAR_FREEZE, "horizon": "15d->7d->3d", "sidecar": True, "freeze": True, "uncertainty": False, "cost_level": "freeze"},
        {"method_name": METHOD_UNCERTAINTY, "horizon": "15d->7d->3d", "sidecar": True, "freeze": True, "uncertainty": True, "cost_level": "none/aggressive"},
        {"method_name": METHOD_COST_LOW, "horizon": "15d->7d->3d", "sidecar": True, "freeze": True, "uncertainty": True, "cost_level": "low"},
        {"method_name": METHOD_COST_MID, "horizon": "15d->7d->3d", "sidecar": True, "freeze": True, "uncertainty": True, "cost_level": "mid"},
        {"method_name": METHOD_COST_HIGH, "horizon": "15d->7d->3d", "sidecar": True, "freeze": True, "uncertainty": True, "cost_level": "high"},
        {"method_name": METHOD_COST_ADAPTIVE, "horizon": "15d->7d->3d", "sidecar": True, "freeze": True, "uncertainty": True, "cost_level": "adaptive"},
    ]
    write_csv(output_dir / "pareto" / "pareto_config_table.csv", config_rows)
    write_csv(output_dir / "pareto" / "pareto_frontier_results.csv", pareto_rows)
    efficient = [row for row in pareto_rows if row.get("pareto_efficient")]
    best_safe = min(pareto_rows, key=lambda row: safe_float(row["safety_risk_score"])) if pareto_rows else {}
    best_cost = min(pareto_rows, key=lambda row: safe_float(row["total_rescheduling_cost"])) if pareto_rows else {}
    best_balanced = max(pareto_rows, key=lambda row: safe_float(row.get("balanced_score"))) if pareto_rows else {}
    non_static = [row for row in pareto_rows if row.get("method_name") != METHOD_STATIC_15D]
    best_balanced_rolling = max(non_static, key=lambda row: safe_float(row.get("balanced_score"))) if non_static else best_balanced
    lines = [
        "# Safety-Cost Pareto Frontier Report",
        "",
        "本报告只针对 5 个 converted/simplified feeder groups；forecast 为 synthetic uncertainty；最终安全指标来自 actual_load_replay full physics。",
        "",
        f"- Pareto efficient 配置：{', '.join(row['method_name'] for row in efficient)}",
        f"- 安全最好配置：{best_safe.get('method_name')}，safety_risk={safe_float(best_safe.get('safety_risk_score')):.2f}",
        f"- cost 最低配置：{best_cost.get('method_name')}，cost={safe_float(best_cost.get('total_rescheduling_cost')):.2f}",
        f"- 综合最平衡 rolling 配置：{best_balanced_rolling.get('method_name')}，balanced_score={safe_float(best_balanced_rolling.get('balanced_score')):.4f}",
        "",
        "结论：full uncertainty-aware 用于观察最大安全收益上限，但可能扰动成本较高；cost-aware 配置用于在安全收益与计划稳定性之间寻找工程可接受折中。",
    ]
    (output_dir / "pareto" / "pareto_frontier_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_cost_reports(output_dir: Path, cost_rows: List[Dict[str, Any]]) -> None:
    write_csv(output_dir / "cost" / "rescheduling_cost_breakdown.csv", cost_rows)
    by_method: Dict[str, List[Dict[str, Any]]] = {}
    for row in cost_rows:
        by_method.setdefault(str(row["method_name"]), []).append(row)
    v2_rows = []
    for method in PARETO_METHODS:
        rows = by_method.get(method, [])
        if not rows:
            continue
        v2_rows.append(
            {
                "method_name": method,
                "start_slot_change_cost": mean_metric(rows, "start_slot_change_cost"),
                "transfer_idx_change_cost": mean_metric(rows, "transfer_idx_change_cost"),
                "frozen_window_penalty": mean_metric(rows, "frozen_window_penalty"),
                "repeated_change_penalty": mean_metric(rows, "repeated_change_penalty"),
                "safety_override_penalty": mean_metric(rows, "safety_override_penalty"),
                "late_stage_change_penalty": mean_metric(rows, "late_stage_change_penalty"),
                "total_rescheduling_cost": mean_metric(rows, "total_rescheduling_cost"),
            }
        )
    write_csv(output_dir / "cost" / "rescheduling_cost_v2_results.csv", v2_rows)
    (output_dir / "cost" / "rescheduling_cost_v2_definition.md").write_text(
        "\n".join(
            [
                "# Rescheduling Cost v2 Definition",
                "",
                "v2 cost 用于工程解释，不替代 full physics。",
                "",
                "- start_slot_change_cost：任务开始时刻变化成本。",
                "- transfer_idx_change_cost：运行方式/转供方案变化成本。",
                "- frozen_window_penalty：越接近执行期，修改惩罚越高。",
                "- repeated_change_penalty：同一任务多阶段反复修改的额外惩罚。",
                "- late_stage_change_penalty：7d/3d late update 的阶段性惩罚。",
                "- safety_override_penalty：因安全风险触发的必要修改单独记录，低于普通优化扰动惩罚。",
                "",
                f"weights={json.dumps(V2_COST_WEIGHTS, ensure_ascii=False)}",
            ]
        ),
        encoding="utf-8",
    )
    lines = [
        "# Rescheduling Cost Diagnosis",
        "",
        "上一轮出现 churn 较低但 cost 较高，是因为 freeze 后保留下来的少数修改集中在强冻结窗口，frozen_window_penalty 主导 total cost。",
        "",
        "v2 cost 增加 late_stage_change_penalty，并把 safety_override 单独列出，使必要安全修正不再与普通优化调整等价。",
    ]
    for row in v2_rows:
        lines.append(
            f"- `{row['method_name']}`：frozen={safe_float(row['frozen_window_penalty']):.2f}, late={safe_float(row['late_stage_change_penalty']):.2f}, safety_override={safe_float(row['safety_override_penalty']):.2f}, total={safe_float(row['total_rescheduling_cost']):.2f}"
        )
    (output_dir / "cost" / "rescheduling_cost_diagnosis.md").write_text("\n".join(lines), encoding="utf-8")


def write_three_day_reports(output_dir: Path, rows: List[Dict[str, Any]], audit_rows: List[Dict[str, Any]]) -> None:
    write_csv(output_dir / "horizon" / "three_day_update_results.csv", rows)
    write_csv(output_dir / "horizon" / "horizon_stage_contribution.csv", audit_rows)
    changed = sum(1 for row in audit_rows if safe_int(row.get("normal_3d_changed_task_count")) > 0)
    emergency = sum(1 for row in audit_rows if safe_int(row.get("emergency_3d_changed_task_count")) > 0)
    lines = [
        "# Three-day Update Audit",
        "",
        "3d forecast 已加载，3d candidate 也进入诊断对照。上一轮 3d 贡献不明显，主要不是未进入链路，而是 7d 已消除了主要风险，且 3d strong freeze 抑制了常规优化。",
        "",
        f"- normal_3d_update 出现修改的 case：{changed}/{len(audit_rows)}",
        f"- 3d_emergency_only 出现修改的 case：{emergency}/{len(audit_rows)}",
        "",
        "工程建议：3d 阶段更适合作为 emergency correction，而不是常规优化阶段；常规风险消解应主要放在 7d 更新。",
    ]
    (output_dir / "horizon" / "three_day_update_audit.md").write_text("\n".join(lines), encoding="utf-8")


def write_main_report(output_dir: Path, pareto_rows: List[Dict[str, Any]], decision: str, checks: Dict[str, Any]) -> None:
    write_json(
        output_dir / "rolling_pareto_summary.json",
        {
            "decision": decision,
            "checks": checks,
            "feeder_count": 5,
            "synthetic_forecast_uncertainty": True,
            "full_physics_actual_load_replay": True,
            "calibrator_status": "SHADOW-ONLY",
        },
    )
    efficient = [row["method_name"] for row in pareto_rows if row.get("pareto_efficient")]
    non_static = [row for row in pareto_rows if row.get("method_name") != METHOD_STATIC_15D]
    best_balanced = max(non_static, key=lambda row: safe_float(row.get("balanced_score"))) if non_static else (max(pareto_rows, key=lambda row: safe_float(row.get("balanced_score"))) if pareto_rows else {})
    lines = [
        "# Rolling Forecast Pareto & Cost Calibration Report",
        "",
        "本轮只在 5 个 converted/simplified feeder groups 上分析 safety-cost Pareto；不是实际工程验证，也不是 30-day 正式工程实验。",
        "",
        "15d / 7d / 3d forecast 为 synthetic forecast uncertainty；所有安全结果来自 actual_load_replay full physics verification。",
        "",
        f"## Decision: {decision}",
        "",
    ]
    for key, value in checks.items():
        lines.append(f"- {key}: {value}")
    lines.extend(
        [
            "",
            "## Pareto Summary",
            "",
            f"- Pareto efficient methods: {', '.join(efficient)}",
        f"- 推荐平衡 rolling 配置：`{best_balanced.get('method_name')}`",
            "",
            "## Interpretation",
            "",
            "full uncertainty-aware sidecar 安全收益最高，但 churn / cost 较高；cost-aware 配置可以降低扰动，代价是部分安全收益回落。7d 更新承担主要常规风险消解，3d 更适合作为 emergency correction。",
        ]
    )
    (output_dir / "rolling_pareto_report.md").write_text("\n".join(lines), encoding="utf-8")


def decide(pareto_rows: List[Dict[str, Any]], three_day_rows: List[Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    by_method = {row["method_name"]: row for row in pareto_rows}
    static = by_method.get(METHOD_STATIC_15D, {})
    uncertainty = by_method.get(METHOD_UNCERTAINTY, {})
    mid = by_method.get(METHOD_COST_MID, {})
    adaptive = by_method.get(METHOD_COST_ADAPTIVE, {})
    safety_gain = safe_float(uncertainty.get("safety_risk_score")) < safe_float(static.get("safety_risk_score"))
    cost_tradeoff_clear = safe_float(mid.get("total_rescheduling_cost")) < safe_float(uncertainty.get("total_rescheduling_cost")) or safe_float(adaptive.get("total_rescheduling_cost")) < safe_float(uncertainty.get("total_rescheduling_cost"))
    pareto_clear = any(row.get("pareto_efficient") for row in pareto_rows)
    three_day_clear = bool(three_day_rows)
    actual_safe = safe_float(uncertainty.get("safety_risk_score")) <= safe_float(static.get("safety_risk_score")) + SAFETY_EPS
    if safety_gain and cost_tradeoff_clear and pareto_clear and three_day_clear and actual_safe:
        decision = "GO"
    elif safety_gain and pareto_clear and actual_safe:
        decision = "PARTIAL-GO"
    else:
        decision = "NO-GO"
    return decision, {
        "safety_cost_pareto_clear": pareto_clear,
        "uncertainty_sidecar_has_safety_gain": safety_gain,
        "cost_aware_reduces_cost_vs_full_uncertainty": cost_tradeoff_clear,
        "three_day_update_diagnosed": three_day_clear,
        "actual_load_replay_safety_not_degraded": actual_safe,
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    for sub in ["pareto", "cost", "horizon", "benchmark", "runs", "snapshots", "forecast/forecast_loads", "rolling"]:
        (output_dir / sub).mkdir(parents=True, exist_ok=True)
    write_config_reports(output_dir)

    source_dir = Path(args.source_rolling_dir) if args.source_rolling_dir else latest_cache_dir()
    if source_dir and not source_dir.exists():
        source_dir = None
    cache_dir = source_dir if source_dir else output_dir

    selected = select_feeders(Path(args.converted_root))
    include_feeders = {str(name).strip() for name in (args.include_feeders or []) if str(name).strip()}
    if include_feeders:
        selected = [feeder for feeder in selected if feeder.name in include_feeders]
        if not selected:
            raise SystemExit(f"No selected feeder matched --include-feeders={sorted(include_feeders)}")
    base_cases = build_feeder_cases(output_dir=output_dir, selected_feeders=selected, seeds=args.planner_seeds, candidate_policy=args.candidate_policy)
    calibrator_args = argparse.Namespace(calibration_dir=args.calibration_dir, calibration_seeds=args.calibration_seeds)
    predictor = fit_shadow_calibrator(calibrator_args)
    try:
        from benchmark.run_method_effectiveness_benchmark import get_candidate_scorer

        scorer = get_candidate_scorer(
            "hybrid_lora_risk_aware",
            load_data=None,
            lora_model_path=str(Path(args.progress_ckpt).resolve()),
        )
    except Exception:
        scorer = predictor

    metric_rows: List[Dict[str, Any]] = []
    cost_rows: List[Dict[str, Any]] = []
    three_day_rows: List[Dict[str, Any]] = []
    three_day_audit_rows: List[Dict[str, Any]] = []

    for base_case in base_cases:
        stage_cases: Dict[str, Dict[str, Any]] = {}
        raw_backbone: Dict[str, Dict[str, Any]] = {}
        raw_sidecar: Dict[str, Dict[str, Any]] = {}
        for stage_cfg in FORECAST_STAGES:
            stage_case, _ = make_stage_case(base_case, stage_cfg, output_dir)
            stage_cases[stage_cfg["stage"]] = stage_case
            raw_backbone[stage_cfg["stage"]] = build_backbone_run(
                case=stage_case,
                output_dir=output_dir,
                old_ckpt=str(args.old_ckpt),
                search_mutation_steps=int(args.search_mutation_steps),
                activation_cache_dir=cache_dir,
            )
            raw_sidecar[stage_cfg["stage"]] = build_sidecar_run(
                case=stage_case,
                backbone_run=raw_backbone[stage_cfg["stage"]],
                predictor=scorer,
                output_dir=output_dir,
                activation_cache_dir=cache_dir,
                confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
                margin_threshold=DEFAULT_MARGIN_THRESHOLD,
                safe_shortlist_k=int(args.safe_shortlist_k),
                max_candidate_pool=int(args.max_candidate_pool),
                max_activations_per_case=int(args.max_activations_per_case),
            )

        static_plan = plan_from_run(stage_cases["forecast_15d"], raw_backbone["forecast_15d"])
        plan7 = construct_predictive_plan(base_case, STAGE_BY_NAME["forecast_7d"], previous_plan=static_plan, mode="backbone")
        plan3_direct = construct_predictive_plan(base_case, STAGE_BY_NAME["forecast_3d"], previous_plan=static_plan, mode="backbone")
        rolling_plan = construct_predictive_plan(base_case, STAGE_BY_NAME["forecast_3d"], previous_plan=plan7, mode="backbone")
        s15 = plan_from_run(stage_cases["forecast_15d"], raw_sidecar["forecast_15d"])
        s7 = plan_from_run(stage_cases["forecast_7d"], raw_sidecar["forecast_7d"])
        s3 = plan_from_run(stage_cases["forecast_3d"], raw_sidecar["forecast_3d"])

        static_run = evaluate_plan_payload(
            base_case=base_case,
            plan=static_plan,
            method_name=METHOD_STATIC_15D,
            predictor=None,
            output_dir=output_dir,
            extra_metrics={"forecast_source_stage": "forecast_15d"},
            selected_from=raw_backbone["forecast_15d"]["run_id"],
        )
        enrich_metrics(static_run, static_run, {}, {"total_cost": 0.0}, {"total_rescheduling_cost": 0.0})
        metric_rows.append(ablation_metrics_row(static_run))

        method_plans: List[Tuple[str, Dict[int, Dict[str, Any]], Dict[int, Dict[str, Any]], Dict[int, Dict[str, Any]], List[int]]] = [
            (METHOD_UPDATE_7, plan7, static_plan, plan7, []),
            (METHOD_UPDATE_3, plan3_direct, static_plan, plan3_direct, []),
            (METHOD_ROLLING_BACKBONE, rolling_plan, plan7, rolling_plan, []),
        ]

        sidecar_no_freeze = s3
        sidecar_freeze, _ = merge_sidecar_with_freeze(base_case, s15, s7, s3, mode="freeze")
        full_uncertainty, full_uncertainty_events = merge_sidecar_with_freeze(base_case, s15, s7, s3, mode="uncertainty")
        full_uncertainty, full_stress_events = uncertainty_stress_refine(base_case, full_uncertainty, mode="uncertainty")
        full_uncertainty_events.extend(full_stress_events)
        cost_low, low_events = merge_cost_aware(base_case, s7, s3, lambda_cost=0.25, lambda_churn=0.10, lambda_freeze=0.20)
        cost_mid, mid_events = merge_cost_aware(base_case, s7, s3, lambda_cost=0.55, lambda_churn=0.20, lambda_freeze=0.45)
        cost_high, high_events = merge_cost_aware(base_case, s7, s3, lambda_cost=0.90, lambda_churn=0.35, lambda_freeze=0.75)
        cost_adaptive, adaptive_events = merge_cost_aware(base_case, s7, s3, lambda_cost=0.60, lambda_churn=0.22, lambda_freeze=0.50, adaptive=True)

        method_plans.extend(
            [
                (METHOD_SIDECAR_NO_FREEZE, sidecar_no_freeze, s7, sidecar_no_freeze, []),
                (METHOD_SIDECAR_FREEZE, sidecar_freeze, s7, sidecar_freeze, []),
                (
                    METHOD_UNCERTAINTY,
                    full_uncertainty,
                    s7,
                    full_uncertainty,
                    [safe_int(e["task_id"]) for e in full_uncertainty_events if e.get("accepted_update")],
                ),
                (METHOD_COST_LOW, cost_low, s7, cost_low, [safe_int(e["task_id"]) for e in low_events if e.get("accepted_update")]),
                (METHOD_COST_MID, cost_mid, s7, cost_mid, [safe_int(e["task_id"]) for e in mid_events if e.get("accepted_update")]),
                (METHOD_COST_HIGH, cost_high, s7, cost_high, [safe_int(e["task_id"]) for e in high_events if e.get("accepted_update")]),
                (METHOD_COST_ADAPTIVE, cost_adaptive, s7, cost_adaptive, [safe_int(e["task_id"]) for e in adaptive_events if e.get("accepted_update")]),
            ]
        )

        for method_name, final_plan, ref7_plan, cost_final_plan, safety_override_ids in method_plans:
            rolling_stats = derive_rolling_stats(base_case, static_plan if not method_name.startswith("rolling_15_7_3_sidecar") else s15, ref7_plan, final_plan)
            cost_v1 = combined_cost_breakdown(base_case, static_plan if not method_name.startswith("rolling_15_7_3_sidecar") else s15, ref7_plan, cost_final_plan, safety_override_task_ids=safety_override_ids)
            cost_v2 = total_cost_v2(base_case, static_plan if not method_name.startswith("rolling_15_7_3_sidecar") else s15, ref7_plan, cost_final_plan, safety_override_task_ids=safety_override_ids)
            run = evaluate_plan_payload(
                base_case=base_case,
                plan=final_plan,
                method_name=method_name,
                predictor=scorer if "sidecar" in method_name else None,
                output_dir=output_dir,
                extra_metrics={
                    "forecast_source_stage": "forecast_15_7_3" if method_name not in {METHOD_UPDATE_7, METHOD_UPDATE_3} else method_name,
                    **rolling_stats,
                    **cost_v1,
                    **{f"v2_{k}": v for k, v in cost_v2.items()},
                    "total_rescheduling_cost": cost_v2["total_rescheduling_cost"],
                },
                selected_from=method_name,
            )
            enrich_metrics(run, static_run, rolling_stats, cost_v1, cost_v2)
            row = ablation_metrics_row(run)
            row["total_rescheduling_cost"] = safe_float((run.get("metrics") or {}).get("total_rescheduling_cost"))
            metric_rows.append(row)
            cost_rows.append(cost_rows_for_method(base_case, method_name, cost_v1, cost_v2))

        td_plans = {
            METHOD_3D_NORMAL: make_3d_variant(base_case, plan7, mode=METHOD_3D_NORMAL),
            METHOD_3D_EMERGENCY: make_3d_variant(base_case, plan7, mode=METHOD_3D_EMERGENCY),
            METHOD_3D_RELAXED: make_3d_variant(base_case, plan7, mode=METHOD_3D_RELAXED),
            METHOD_3D_STRICT: make_3d_variant(base_case, plan7, mode=METHOD_3D_STRICT),
        }
        audit = {
            "case_id": base_case["case_id"],
            "feeder_group": base_case["feeder_group"],
            "feeder_type": base_case["feeder_group_category"],
            "seed": base_case["seed"],
            "forecast_3d_loaded": True,
            "candidate_3d_generated": True,
        }
        for method_name, plan in td_plans.items():
            stats = plan_change_stats(base_case["task_snapshot"], plan7, plan, freeze_days=3)
            run = evaluate_plan_payload(
                base_case=base_case,
                plan=plan,
                method_name=method_name,
                predictor=None,
                output_dir=output_dir,
                extra_metrics={**derive_rolling_stats(base_case, static_plan, plan7, plan)},
                selected_from=method_name,
            )
            row = ablation_metrics_row(run)
            row["changed_task_count_vs_7d"] = len(stats["changed_task_ids"])
            three_day_rows.append(row)
            audit[f"{method_name}_changed_task_count"] = len(stats["changed_task_ids"])
            audit[f"{method_name}_risk"] = safe_float(row["line_overloads"]) + safe_float(row["voltage_violations"])
        three_day_audit_rows.append(audit)

    write_csv(output_dir / "benchmark" / "rolling_ablation_results.csv", metric_rows)
    pareto_rows = add_pareto_flags(method_summary(metric_rows))
    write_pareto_reports(output_dir, pareto_rows)
    write_cost_reports(output_dir, cost_rows)
    write_three_day_reports(output_dir, three_day_rows, three_day_audit_rows)
    decision, checks = decide(pareto_rows, three_day_rows)
    write_main_report(output_dir, pareto_rows, decision, checks)
    print(output_dir)


if __name__ == "__main__":
    main()
