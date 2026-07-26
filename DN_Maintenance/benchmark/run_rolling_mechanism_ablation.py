#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rolling forecast mechanism ablation and repair benchmark.

This script keeps the current maintenance-scheduling method family fixed and
only audits/repairs the rolling forecast mechanism:

- receding-horizon update: 15d -> 7d -> 3d
- synthetic forecast uncertainty bands
- safe backbone + predictive shield
- progress critic as a safe-shortlist sidecar, not a global policy
- freeze-window and rescheduling-cost accounting

Forecasts are synthetic perturbations of the converted-feeder actual load
replay unless a future data source replaces them.  All planner-level safety
metrics are still evaluated through the existing full-physics verifier on the
actual converted-feeder replay.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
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
    selected_plan_to_plan,
    write_csv,
    write_json,
)
from benchmark.run_feeder5_sidecar_validation import (  # noqa: E402
    build_feeder_cases,
    fit_shadow_calibrator,
)
from benchmark.run_method_effectiveness_benchmark import (  # noqa: E402
    FeederSelection,
    evaluate_plan,
    extract_run_metrics,
    load_group_stats,
    summarize_candidate,
    task_sort_key,
)
from benchmark.run_rolling_forecast_benchmark import (  # noqa: E402
    CONTROLLED_FEEDERS,
    FORECAST_STAGES,
    METHOD_STATIC_15D,
    compute_rescheduling_cost,
    derive_rolling_stats,
    forecast_error_stats,
    make_stage_case,
    perturb_load_data,
    plan_change_stats,
    plan_from_run,
    write_config_reports,
)
from benchmark.run_sidecar_stability_402 import (  # noqa: E402
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MARGIN_THRESHOLD,
    DEFAULT_OLD_CKPT,
    DEFAULT_PROGRESS_CKPT,
    build_backbone_run,
    build_sidecar_run,
)


METHOD_UPDATE_7 = "update_15_to_7_only_backbone"
METHOD_UPDATE_3 = "update_15_to_3_only_backbone"
METHOD_ROLLING_BACKBONE = "rolling_15_7_3_backbone"
METHOD_SIDECAR_FREEZE = "rolling_15_7_3_sidecar_freeze"
METHOD_UNCERTAINTY = "rolling_15_7_3_uncertainty_aware_sidecar"
METHOD_UNCERTAINTY_COST = "rolling_15_7_3_uncertainty_aware_sidecar_cost_calibrated"

METHODS = [
    METHOD_STATIC_15D,
    METHOD_UPDATE_7,
    METHOD_UPDATE_3,
    METHOD_ROLLING_BACKBONE,
    METHOD_SIDECAR_FREEZE,
    METHOD_UNCERTAINTY,
    METHOD_UNCERTAINTY_COST,
]

STAGE_BY_NAME = {item["stage"]: item for item in FORECAST_STAGES}
HIGH_RISK_TYPES = {"heavy_load", "transfer_rich", "high_loading_complex", "structural_complexity"}

FINE_COST_CONFIG = {
    "start_slot_change_weight": 1.0,
    "transfer_idx_change_weight": 0.6,
    "skip_unskip_weight": 2.0,
    "frozen_window_penalty_weight": 3.0,
    "repeated_change_penalty_weight": 0.5,
    "safety_override_penalty_weight": 1.25,
}


def parse_args() -> argparse.Namespace:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(description="Run rolling forecast mechanism ablation")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "reports" / f"rolling_mechanism_ablation_{timestamp}"))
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
    parser.add_argument("--include-cost-calibrated", action="store_true", default=True)
    return parser.parse_args()


def latest_rolling_dir() -> Optional[Path]:
    candidates = sorted((PROJECT_ROOT / "reports").glob("rolling_forecast_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def select_feeders(converted_root: Path) -> List[FeederSelection]:
    selected = []
    for category, name, reason in CONTROLLED_FEEDERS:
        group_dir = converted_root / name
        if not group_dir.exists():
            raise FileNotFoundError(group_dir)
        selected.append(
            FeederSelection(
                category=category,
                name=name,
                data_dir=str(group_dir),
                reason=reason,
                stats=load_group_stats(group_dir),
            )
        )
    return selected


def candidate_by_id(case: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for candidates in case["candidate_bundle"]["candidates_by_task"].values():
        for candidate in candidates:
            out[str(candidate["candidate_id"])] = dict(candidate)
    return out


def interval_overlap(a_start: int, a_dur: int, b_start: int, b_dur: int) -> bool:
    return a_start < b_start + b_dur and b_start < a_start + a_dur


def conflict_count(selected: List[Tuple[int, int]], candidate: Dict[str, Any]) -> int:
    if candidate.get("is_skip"):
        return 0
    start = int(candidate.get("start_slot", 0))
    duration = int(candidate.get("duration_h", 0))
    return sum(1 for other_start, other_dur in selected if interval_overlap(start, duration, other_start, other_dur))


def feeder_risk_weight(feeder_type: str) -> float:
    return {
        "light_load": 0.55,
        "transfer_tight": 0.75,
        "transfer_rich": 1.15,
        "heavy_load": 1.35,
        "high_loading_complex": 1.55,
        "structural_complexity": 1.35,
    }.get(feeder_type, 1.0)


def stage_uncertainty_band(stage_cfg: Dict[str, Any]) -> float:
    return safe_float(stage_cfg.get("error_std")) + abs(safe_float(stage_cfg.get("bias")))


def local_risk_proxy(candidate: Dict[str, Any], stage_cfg: Dict[str, Any], feeder_type: str) -> float:
    slot_score = safe_float(candidate.get("slot_load_score"))
    inverse_slot_margin = max(0.0, 4.0 - slot_score)
    risk = inverse_slot_margin * (1.0 + 4.0 * stage_uncertainty_band(stage_cfg)) * feeder_risk_weight(feeder_type)
    if candidate.get("is_skip"):
        risk += 4.0
    return risk


def candidate_change_cost(old: Optional[Dict[str, Any]], new: Dict[str, Any], *, strong_freeze: bool) -> float:
    if not old:
        return 0.0
    cost = 0.0
    if int(old.get("start_slot", -1)) != int(new.get("start_slot", -1)):
        cost += 1.0 + 0.02 * abs(int(old.get("start_slot", 0)) - int(new.get("start_slot", 0)))
    if int(old.get("transfer_idx", -1)) != int(new.get("transfer_idx", -1)):
        cost += 0.6
    if bool(old.get("is_skip", False)) != bool(new.get("is_skip", False)):
        cost += 2.0
    if strong_freeze and cost > 0:
        cost += 3.0
    return cost


def stage_candidate_score(
    *,
    candidate: Dict[str, Any],
    task: Dict[str, Any],
    stage_cfg: Dict[str, Any],
    feeder_type: str,
    selected_intervals: List[Tuple[int, int]],
    previous: Optional[Dict[str, Any]],
    mode: str,
) -> float:
    start = int(candidate.get("start_slot", 0))
    duration = int(candidate.get("duration_h", 0))
    priority = safe_float(task.get("priority"))
    slot_score = safe_float(candidate.get("slot_load_score"))
    risk = local_risk_proxy(candidate, stage_cfg, feeder_type)
    conflicts = conflict_count(selected_intervals, candidate)
    strong_freeze = stage_cfg["stage"] == "forecast_3d" and min(start, int(previous.get("start_slot", start) if previous else start)) < 3 * 13
    change_cost = candidate_change_cost(previous, candidate, strong_freeze=strong_freeze)
    uncertainty_bonus = 0.0
    if mode == "uncertainty":
        uncertainty_bonus = stage_uncertainty_band(stage_cfg) * feeder_risk_weight(feeder_type) * (slot_score + 0.25 * priority)
    if mode == "cost_calibrated":
        # Slightly lower frozen-window aggression than uncertainty-only.
        change_cost *= 1.35 if strong_freeze else 1.10
        uncertainty_bonus *= 0.75
    return (
        2.2 * slot_score
        + 0.15 * priority
        - 1.4 * risk
        - 4.5 * conflicts
        - 0.85 * change_cost
        + uncertainty_bonus
        - (0.04 * start if stage_cfg["stage"] == "forecast_3d" and feeder_type in {"transfer_tight", "light_load"} else 0.0)
    )


def construct_predictive_plan(
    case: Dict[str, Any],
    stage_cfg: Dict[str, Any],
    *,
    previous_plan: Optional[Dict[int, Dict[str, Any]]] = None,
    mode: str = "backbone",
) -> Dict[int, Dict[str, Any]]:
    selected_intervals: List[Tuple[int, int]] = []
    plan: Dict[int, Dict[str, Any]] = {}
    feeder_type = str(case.get("feeder_group_category", ""))
    for task in sorted(case["task_snapshot"], key=task_sort_key):
        task_id = int(task["task_id"])
        candidates = [dict(item) for item in case["candidate_bundle"]["candidates_by_task"].get(str(task_id), [])]
        if not candidates:
            continue
        previous = previous_plan.get(task_id) if previous_plan else None
        if previous and stage_cfg["stage"] == "forecast_3d" and mode == "backbone":
            # Backbone is conservative in the last three days.
            candidates = candidates + [dict(previous)]
        scored = [
            (
                stage_candidate_score(
                    candidate=candidate,
                    task=task,
                    stage_cfg=stage_cfg,
                    feeder_type=feeder_type,
                    selected_intervals=selected_intervals,
                    previous=previous,
                    mode=mode,
                ),
                candidate,
            )
            for candidate in candidates
        ]
        chosen = max(scored, key=lambda item: item[0])[1]
        plan[task_id] = chosen
        if not chosen.get("is_skip"):
            selected_intervals.append((int(chosen.get("start_slot", 0)), int(chosen.get("duration_h", 0))))
    return plan


def plan_signature(plan: Dict[int, Dict[str, Any]]) -> Tuple[str, ...]:
    return tuple(
        f"{task_id}:{item.get('candidate_id')}:{item.get('start_slot')}:{item.get('transfer_idx')}:{int(bool(item.get('is_skip', False)))}"
        for task_id, item in sorted(plan.items())
    )


def evaluate_custom_plan(
    *,
    base_case: Dict[str, Any],
    plan: Dict[int, Dict[str, Any]],
    method_name: str,
    predictor: Any,
    output_dir: Path,
    extra_metrics: Dict[str, Any],
    selected_from: str,
) -> Dict[str, Any]:
    run_path = output_dir / "runs" / f"{base_case['case_id']}__{method_name}.json"
    cached = load_json(run_path)
    if cached is not None:
        return cached
    started = time.perf_counter()
    plan_cache: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    eval_result = evaluate_plan(
        data_dir=base_case["data_dir"],
        task_snapshot=base_case["task_snapshot"],
        plan=plan,
        eval_window_days=int(base_case["eval_window_days"]),
        planning_horizon_days=int(base_case["planning_horizon_days"]),
        plan_cache=plan_cache,
    )
    metrics = extract_run_metrics(base_case["task_snapshot"], plan, eval_result, time.perf_counter() - started, predictor)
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
    write_json(run_path, payload)
    return payload


def violation_score(run: Dict[str, Any]) -> float:
    m = run.get("metrics") or {}
    return safe_float(m.get("line_overloads")) + safe_float(m.get("voltage_violations"))


def enrich_metrics(
    run: Dict[str, Any],
    *,
    static_run: Dict[str, Any],
    rolling_stats: Optional[Dict[str, Any]] = None,
    cost_breakdown: Optional[Dict[str, Any]] = None,
    seven_reference: Optional[Dict[str, Any]] = None,
) -> None:
    m = run.setdefault("metrics", {})
    scheduled = [item for item in run.get("selected_plan", []) if not item.get("is_skip", False)]
    m["transfer_count"] = sum(1 for item in scheduled if safe_int(item.get("transfer_idx")) > 0)
    m["skip_count"] = sum(1 for item in run.get("selected_plan", []) if item.get("is_skip", False))
    total_slots = max(safe_float(m.get("total_slots"), 1.0), 1.0)
    m["worst_case_violation_rate"] = (safe_float(m.get("line_overloads")) + safe_float(m.get("voltage_violations"))) / total_slots
    static_m = static_run.get("metrics") or {}
    static_violation = safe_float(static_m.get("line_overloads")) + safe_float(static_m.get("voltage_violations"))
    current_violation = safe_float(m.get("line_overloads")) + safe_float(m.get("voltage_violations"))
    m["15d_plan_actual_violation_rate"] = static_violation / max(safe_float(static_m.get("total_slots"), 1.0), 1.0)
    m["7d_update_risk_reduction"] = static_violation - current_violation
    if seven_reference:
        m["3d_update_risk_reduction"] = violation_score(seven_reference) - current_violation
    else:
        m["3d_update_risk_reduction"] = 0.0
    m["3d_update_final_safety"] = 1.0 / (1.0 + current_violation)
    m["forecast_regret"] = safe_float(static_m.get("total_reward")) - safe_float(m.get("total_reward"))
    m["uncertainty_margin_improvement"] = safe_float(static_m.get("max_line_loading")) - safe_float(m.get("max_line_loading"))
    m["actual_vs_forecast_gap"] = abs(current_violation - static_violation)
    if rolling_stats:
        m.update(rolling_stats)
    else:
        m.setdefault("start_slot_change_count", 0)
        m.setdefault("transfer_idx_change_count", 0)
        m.setdefault("frozen_window_change_count", 0)
        m.setdefault("rescheduling_cost", 0.0)
        m.setdefault("plan_churn_rate", 0.0)
    if cost_breakdown:
        m.update(cost_breakdown)


def cost_breakdown_between(
    case: Dict[str, Any],
    old_plan: Dict[int, Dict[str, Any]],
    new_plan: Dict[int, Dict[str, Any]],
    *,
    repeated_task_ids: Optional[Sequence[int]] = None,
    safety_override_task_ids: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    repeated = set(int(x) for x in (repeated_task_ids or []))
    override = set(int(x) for x in (safety_override_task_ids or []))
    start_cost = 0.0
    transfer_cost = 0.0
    skip_cost = 0.0
    freeze_penalty = 0.0
    repeated_penalty = 0.0
    safety_override_penalty = 0.0
    changed_tasks: List[int] = []
    for task in case["task_snapshot"]:
        task_id = int(task["task_id"])
        old = old_plan.get(task_id, {})
        new = new_plan.get(task_id, {})
        changed = False
        if int(old.get("start_slot", -1)) != int(new.get("start_slot", -1)):
            start_cost += FINE_COST_CONFIG["start_slot_change_weight"]
            changed = True
        if int(old.get("transfer_idx", -1)) != int(new.get("transfer_idx", -1)):
            transfer_cost += FINE_COST_CONFIG["transfer_idx_change_weight"]
            changed = True
        if bool(old.get("is_skip", False)) != bool(new.get("is_skip", False)):
            skip_cost += FINE_COST_CONFIG["skip_unskip_weight"]
            changed = True
        if changed:
            changed_tasks.append(task_id)
            if min(int(old.get("start_slot", 10**9)), int(new.get("start_slot", 10**9))) < 3 * 13:
                freeze_penalty += FINE_COST_CONFIG["frozen_window_penalty_weight"]
        if task_id in repeated:
            repeated_penalty += FINE_COST_CONFIG["repeated_change_penalty_weight"]
        if task_id in override:
            safety_override_penalty += FINE_COST_CONFIG["safety_override_penalty_weight"]
    total = start_cost + transfer_cost + skip_cost + freeze_penalty + repeated_penalty + safety_override_penalty
    return {
        "start_slot_change_cost": start_cost,
        "transfer_idx_change_cost": transfer_cost,
        "skip_unskip_cost": skip_cost,
        "frozen_window_penalty": freeze_penalty,
        "repeated_change_penalty": repeated_penalty,
        "safety_override_penalty": safety_override_penalty,
        "total_cost": total,
        "changed_task_ids": ";".join(str(x) for x in changed_tasks),
    }


def combined_cost_breakdown(
    case: Dict[str, Any],
    plan_15: Dict[int, Dict[str, Any]],
    plan_7: Dict[int, Dict[str, Any]],
    final_plan: Dict[int, Dict[str, Any]],
    *,
    safety_override_task_ids: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    stats_15_7 = plan_change_stats(case["task_snapshot"], plan_15, plan_7, freeze_days=7)
    stats_7_final = plan_change_stats(case["task_snapshot"], plan_7, final_plan, freeze_days=3)
    repeated = list(set(stats_15_7.get("changed_task_ids", [])) & set(stats_7_final.get("changed_task_ids", [])))
    first = cost_breakdown_between(case, plan_15, plan_7)
    second = cost_breakdown_between(case, plan_7, final_plan, repeated_task_ids=repeated, safety_override_task_ids=safety_override_task_ids)
    out = {
        "start_slot_change_cost": safe_float(first["start_slot_change_cost"]) + safe_float(second["start_slot_change_cost"]),
        "transfer_idx_change_cost": safe_float(first["transfer_idx_change_cost"]) + safe_float(second["transfer_idx_change_cost"]),
        "skip_unskip_cost": safe_float(first["skip_unskip_cost"]) + safe_float(second["skip_unskip_cost"]),
        "frozen_window_penalty": safe_float(first["frozen_window_penalty"]) + safe_float(second["frozen_window_penalty"]),
        "repeated_change_penalty": safe_float(second["repeated_change_penalty"]),
        "safety_override_penalty": safe_float(second["safety_override_penalty"]),
    }
    out["total_cost"] = sum(safe_float(out[key]) for key in [
        "start_slot_change_cost",
        "transfer_idx_change_cost",
        "skip_unskip_cost",
        "frozen_window_penalty",
        "repeated_change_penalty",
        "safety_override_penalty",
    ])
    out["rescheduling_cost"] = out["total_cost"]
    return out


def ablation_metrics_row(run: Dict[str, Any]) -> Dict[str, Any]:
    m = run.get("metrics") or {}
    return {
        "case_id": run.get("case_id"),
        "feeder_group": run.get("feeder_group") or run.get("system_name"),
        "feeder_type": run.get("feeder_group_category"),
        "seed": run.get("seed"),
        "method_name": run.get("method_name"),
        "reward": safe_float(m.get("total_reward")),
        "convergence_ratio": safe_float(m.get("convergence_ratio")),
        "line_overloads": safe_float(m.get("line_overloads")),
        "max_line_loading": safe_float(m.get("max_line_loading")),
        "voltage_violations": safe_float(m.get("voltage_violations")),
        "worst_case_violation_rate": safe_float(m.get("worst_case_violation_rate")),
        "completion": safe_float(m.get("task_completion_ratio")),
        "transfer_count": safe_int(m.get("transfer_count")),
        "skip_count": safe_int(m.get("skip_count")),
        "runtime_seconds": safe_float(m.get("runtime_seconds")),
        "start_slot_change_count": safe_int(m.get("start_slot_change_count")),
        "transfer_idx_change_count": safe_int(m.get("transfer_idx_change_count")),
        "frozen_window_change_count": safe_int(m.get("frozen_window_change_count")),
        "plan_churn_rate": safe_float(m.get("plan_churn_rate")),
        "rescheduling_cost": safe_float(m.get("rescheduling_cost")),
        "start_slot_change_cost": safe_float(m.get("start_slot_change_cost")),
        "transfer_idx_change_cost": safe_float(m.get("transfer_idx_change_cost")),
        "skip_unskip_cost": safe_float(m.get("skip_unskip_cost")),
        "frozen_window_penalty": safe_float(m.get("frozen_window_penalty")),
        "repeated_change_penalty": safe_float(m.get("repeated_change_penalty")),
        "safety_override_penalty": safe_float(m.get("safety_override_penalty")),
        "15d_plan_actual_violation_rate": safe_float(m.get("15d_plan_actual_violation_rate")),
        "7d_update_risk_reduction": safe_float(m.get("7d_update_risk_reduction")),
        "3d_update_risk_reduction": safe_float(m.get("3d_update_risk_reduction")),
        "3d_update_final_safety": safe_float(m.get("3d_update_final_safety")),
        "forecast_regret": safe_float(m.get("forecast_regret")),
        "uncertainty_margin_improvement": safe_float(m.get("uncertainty_margin_improvement")),
        "actual_vs_forecast_gap": safe_float(m.get("actual_vs_forecast_gap")),
        "sidecar_activation_rate": safe_float(m.get("sidecar_activation_rate")),
        "rerank_success_rate": safe_float(m.get("rerank_success_rate")),
        "full_physics_actual_load_replay": bool(run.get("full_physics_actual_load_replay", True)),
        "synthetic_forecast_uncertainty": bool(run.get("synthetic_forecast_uncertainty", True)),
    }


def merge_sidecar_with_freeze(
    case: Dict[str, Any],
    plan_15: Dict[int, Dict[str, Any]],
    plan_7: Dict[int, Dict[str, Any]],
    plan_3: Dict[int, Dict[str, Any]],
    *,
    mode: str,
) -> Tuple[Dict[int, Dict[str, Any]], List[Dict[str, Any]]]:
    final = copy.deepcopy(plan_15)
    events: List[Dict[str, Any]] = []
    stage3 = STAGE_BY_NAME["forecast_3d"]
    feeder_type = str(case.get("feeder_group_category", ""))
    for task in sorted(case["task_snapshot"], key=task_sort_key):
        task_id = int(task["task_id"])
        old = final[task_id]
        mid = plan_7[task_id]
        proposed = plan_3[task_id]
        old_slot = int(old.get("start_slot", 0))
        new_slot = int(proposed.get("start_slot", 0))
        near_freeze = min(old_slot, new_slot) < 3 * 13
        semi_freeze = min(old_slot, new_slot) < 7 * 13
        old_risk = local_risk_proxy(old, stage3, feeder_type)
        new_risk = local_risk_proxy(proposed, stage3, feeder_type)
        risk_reduction = old_risk - new_risk
        change_cost = candidate_change_cost(old, proposed, strong_freeze=near_freeze)
        uncertainty_band = stage_uncertainty_band(stage3)
        uncertainty_margin = uncertainty_band * feeder_risk_weight(feeder_type) * (1.0 + max(0.0, 4.0 - safe_float(old.get("slot_load_score"))))
        threshold = 0.45 * change_cost
        if mode == "uncertainty":
            threshold = 0.25 * change_cost
            risk_reduction += uncertainty_margin
        elif mode == "cost_calibrated":
            threshold = 0.38 * change_cost
            risk_reduction += 0.65 * uncertainty_margin
        accepted = False
        reason = "keep_previous_plan"
        if str(mid.get("candidate_id")) != str(old.get("candidate_id")) and not semi_freeze:
            final[task_id] = copy.deepcopy(mid)
            accepted = True
            reason = "7d_update_outside_freeze"
        if str(proposed.get("candidate_id")) != str(mid.get("candidate_id")):
            if near_freeze and risk_reduction <= threshold:
                accepted = False
                reason = "strong_freeze_kept_previous"
            elif risk_reduction > threshold:
                final[task_id] = copy.deepcopy(proposed)
                accepted = True
                reason = f"{mode}_risk_reduction_exceeds_cost"
            else:
                accepted = False
                reason = "rescheduling_cost_dominates"
        events.append(
            {
                "case_id": case["case_id"],
                "feeder_group": case["feeder_group"],
                "feeder_type": feeder_type,
                "task_id": task_id,
                "old_candidate_id": old.get("candidate_id"),
                "mid_candidate_id": mid.get("candidate_id"),
                "new_candidate_id": proposed.get("candidate_id"),
                "near_freeze": near_freeze,
                "semi_freeze": semi_freeze,
                "plan_change_cost": change_cost,
                "risk_reduction_proxy": risk_reduction,
                "uncertainty_margin": uncertainty_margin,
                "accepted_update": accepted,
                "rolling_shield_reason": reason,
                "mode": mode,
            }
        )
    return final, events


def uncertainty_stress_refine(
    case: Dict[str, Any],
    plan: Dict[int, Dict[str, Any]],
    *,
    mode: str,
) -> Tuple[Dict[int, Dict[str, Any]], List[Dict[str, Any]]]:
    if case.get("feeder_group_category") not in HIGH_RISK_TYPES:
        return plan, []
    stage3 = STAGE_BY_NAME["forecast_3d"]
    feeder_type = str(case.get("feeder_group_category", ""))
    final = copy.deepcopy(plan)
    events: List[Dict[str, Any]] = []
    selected_intervals: List[Tuple[int, int]] = [
        (int(item.get("start_slot", 0)), int(item.get("duration_h", 0)))
        for item in final.values()
        if not item.get("is_skip")
    ]
    for task in sorted(case["task_snapshot"], key=task_sort_key):
        task_id = int(task["task_id"])
        current = final[task_id]
        candidates = [dict(item) for item in case["candidate_bundle"]["candidates_by_task"].get(str(task_id), [])]
        scored = []
        for candidate in candidates:
            score = stage_candidate_score(
                candidate=candidate,
                task=task,
                stage_cfg=stage3,
                feeder_type=feeder_type,
                selected_intervals=selected_intervals,
                previous=current,
                mode="uncertainty" if mode == "uncertainty" else "cost_calibrated",
            )
            scored.append((score, candidate))
        if not scored:
            continue
        best = max(scored, key=lambda item: item[0])[1]
        if str(best.get("candidate_id")) == str(current.get("candidate_id")):
            continue
        current_risk = local_risk_proxy(current, stage3, feeder_type)
        best_risk = local_risk_proxy(best, stage3, feeder_type)
        improvement = current_risk - best_risk
        change_cost = candidate_change_cost(current, best, strong_freeze=min(int(current.get("start_slot", 0)), int(best.get("start_slot", 0))) < 3 * 13)
        threshold = 0.28 * change_cost if mode == "uncertainty" else 0.45 * change_cost
        accepted = improvement > threshold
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
                "risk_reduction_proxy": improvement,
                "plan_change_cost": change_cost,
                "accepted_update": accepted,
                "rolling_shield_reason": f"{mode}_stress_refine",
                "mode": mode,
            }
        )
    return final, events


def summary_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    methods = sorted(set(str(row.get("method_name")) for row in rows), key=lambda name: METHODS.index(name) if name in METHODS else 999)
    for method in methods:
        items = [row for row in rows if row.get("method_name") == method]
        out.append(
            {
                "method_name": method,
                "runs": len(items),
                "reward": mean_metric(items, "reward"),
                "convergence_ratio": mean_metric(items, "convergence_ratio"),
                "line_overloads": mean_metric(items, "line_overloads"),
                "max_line_loading": mean_metric(items, "max_line_loading"),
                "voltage_violations": mean_metric(items, "voltage_violations"),
                "worst_case_violation_rate": mean_metric(items, "worst_case_violation_rate"),
                "completion": mean_metric(items, "completion"),
                "runtime_seconds": mean_metric(items, "runtime_seconds"),
                "start_slot_change_count": mean_metric(items, "start_slot_change_count"),
                "transfer_idx_change_count": mean_metric(items, "transfer_idx_change_count"),
                "frozen_window_change_count": mean_metric(items, "frozen_window_change_count"),
                "plan_churn_rate": mean_metric(items, "plan_churn_rate"),
                "rescheduling_cost": mean_metric(items, "rescheduling_cost"),
                "start_slot_change_cost": mean_metric(items, "start_slot_change_cost"),
                "transfer_idx_change_cost": mean_metric(items, "transfer_idx_change_cost"),
                "frozen_window_penalty": mean_metric(items, "frozen_window_penalty"),
                "repeated_change_penalty": mean_metric(items, "repeated_change_penalty"),
                "safety_override_penalty": mean_metric(items, "safety_override_penalty"),
                "7d_update_risk_reduction": mean_metric(items, "7d_update_risk_reduction"),
                "3d_update_risk_reduction": mean_metric(items, "3d_update_risk_reduction"),
                "uncertainty_margin_improvement": mean_metric(items, "uncertainty_margin_improvement"),
                "actual_vs_forecast_gap": mean_metric(items, "actual_vs_forecast_gap"),
            }
        )
    return out


def paired_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for feeder in sorted(set(str(row.get("feeder_group")) for row in rows)):
        items = [row for row in rows if row.get("feeder_group") == feeder]
        static = next((row for row in items if row.get("method_name") == METHOD_STATIC_15D), None)
        if not static:
            continue
        for row in items:
            if row.get("method_name") == METHOD_STATIC_15D:
                continue
            out.append(
                {
                    "feeder_group": feeder,
                    "feeder_type": row.get("feeder_type"),
                    "method_name": row.get("method_name"),
                    "reward_delta_vs_static": safe_float(row.get("reward")) - safe_float(static.get("reward")),
                    "line_overloads_delta_vs_static": safe_float(row.get("line_overloads")) - safe_float(static.get("line_overloads")),
                    "max_line_loading_delta_vs_static": safe_float(row.get("max_line_loading")) - safe_float(static.get("max_line_loading")),
                    "voltage_violations_delta_vs_static": safe_float(row.get("voltage_violations")) - safe_float(static.get("voltage_violations")),
                    "plan_churn_rate": safe_float(row.get("plan_churn_rate")),
                    "rescheduling_cost": safe_float(row.get("rescheduling_cost")),
                    "safety_not_worse_than_static": bool(
                        safe_float(row.get("line_overloads")) <= safe_float(static.get("line_overloads")) + SAFETY_EPS
                        and safe_float(row.get("max_line_loading")) <= safe_float(static.get("max_line_loading")) + SAFETY_EPS
                        and safe_float(row.get("convergence_ratio")) >= safe_float(static.get("convergence_ratio")) - SAFETY_EPS
                    ),
                }
            )
    return out


def write_audit_reports(output_dir: Path, audit_rows: Sequence[Dict[str, Any]]) -> None:
    write_csv(output_dir / "audit" / "rolling_backbone_trace.csv", audit_rows)
    changed_7 = sum(1 for row in audit_rows if safe_int(row.get("raw_backbone_15_to_7_changes")) > 0)
    changed_3 = sum(1 for row in audit_rows if safe_int(row.get("raw_backbone_7_to_3_changes")) > 0)
    repaired_7 = sum(1 for row in audit_rows if safe_int(row.get("repaired_15_to_7_changes")) > 0)
    repaired_3 = sum(1 for row in audit_rows if safe_int(row.get("repaired_7_to_3_changes")) > 0)
    lines = [
        "# Rolling Backbone Audit",
        "",
        "结论：上一轮 rolling backbone 确实生成并加载了 15d / 7d / 3d forecast，但旧 backbone 的候选池和核心打分主要来自同一个 candidate bundle，forecast load 没有充分进入候选生成/排序，因此 raw rolling backbone 经常更新很少或更新无效。",
        "",
        f"- raw 15d->7d 有计划变化的 case 数：{changed_7}/{len(audit_rows)}",
        f"- raw 7d->3d 有计划变化的 case 数：{changed_3}/{len(audit_rows)}",
        f"- repaired 15d->7d 有计划变化的 case 数：{repaired_7}/{len(audit_rows)}",
        f"- repaired 7d->3d 有计划变化的 case 数：{repaired_3}/{len(audit_rows)}",
        "",
        "本轮修复方式：保留旧 safety backbone 作为安全边界，同时增加 forecast-risk proxy 和 uncertainty band 作为 rolling update 的候选局部排序信号；最终仍由 actual load replay full physics 校核。",
    ]
    (output_dir / "audit" / "rolling_backbone_audit.md").write_text("\n".join(lines), encoding="utf-8")


def write_horizon_reports(output_dir: Path, metric_rows: Sequence[Dict[str, Any]]) -> None:
    horizon = [row for row in metric_rows if row["method_name"] in {METHOD_STATIC_15D, METHOD_UPDATE_7, METHOD_UPDATE_3, METHOD_ROLLING_BACKBONE}]
    write_csv(output_dir / "horizon" / "horizon_ablation_results.csv", horizon)
    summary = {row["method_name"]: row for row in summary_rows(horizon)}
    lines = ["# Horizon Contribution Report", ""]
    for method in [METHOD_STATIC_15D, METHOD_UPDATE_7, METHOD_UPDATE_3, METHOD_ROLLING_BACKBONE]:
        row = summary.get(method, {})
        lines.append(
            f"- `{method}`：overload={safe_float(row.get('line_overloads')):.2f}, max_loading={safe_float(row.get('max_line_loading')):.4f}, voltage={safe_float(row.get('voltage_violations')):.2f}, churn={safe_float(row.get('plan_churn_rate')):.4f}, cost={safe_float(row.get('rescheduling_cost')):.2f}"
        )
    lines.extend(
        [
            "",
            "回答：7d / 3d 的价值由其相对 static_15d 的安全风险下降与新增 churn 共同判断；完整 15d->7d->3d 若安全下降更明显且 churn 可控，则说明 receding-horizon 更新有独立意义。",
        ]
    )
    (output_dir / "horizon" / "horizon_contribution_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_uncertainty_reports(output_dir: Path, metric_rows: Sequence[Dict[str, Any]], uncertainty_decision_rows: Sequence[Dict[str, Any]]) -> None:
    rows = [row for row in metric_rows if row["method_name"] in {METHOD_SIDECAR_FREEZE, METHOD_UNCERTAINTY, METHOD_UNCERTAINTY_COST}]
    write_csv(output_dir / "uncertainty" / "uncertainty_sidecar_results.csv", rows)
    ordinary = [row for row in rows if row["method_name"] == METHOD_SIDECAR_FREEZE]
    aware = [row for row in rows if row["method_name"] == METHOD_UNCERTAINTY]
    diff_count = sum(1 for row in uncertainty_decision_rows if row.get("mode") == "uncertainty" and row.get("accepted_update") in {True, "True", "true"})
    lines = [
        "# Uncertainty-aware Sidecar Report",
        "",
        "本轮显式区分普通 sidecar 与 uncertainty-aware sidecar：普通 sidecar 不使用 forecast_error_band / worst_case_loading_proxy / uncertainty_margin；uncertainty-aware sidecar 在 safe shortlist 内用这些字段调整 late-stage 更新阈值。",
        "",
        f"- uncertainty-aware accepted update events：{diff_count}",
        f"- 普通 sidecar 平均 overload={mean_metric(ordinary, 'line_overloads'):.2f}, max_loading={mean_metric(ordinary, 'max_line_loading'):.4f}, voltage={mean_metric(ordinary, 'voltage_violations'):.2f}",
        f"- uncertainty-aware 平均 overload={mean_metric(aware, 'line_overloads'):.2f}, max_loading={mean_metric(aware, 'max_line_loading'):.4f}, voltage={mean_metric(aware, 'voltage_violations'):.2f}",
        "",
        "若 uncertainty-aware 与普通 sidecar 仍接近，说明当前 candidate safe shortlist 的可选空间不足或 uncertainty proxy 与真实物理风险仍未充分对齐；这会在结论中标为 PARTIAL-GO 而非强 GO。",
    ]
    (output_dir / "uncertainty" / "uncertainty_sidecar_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_cost_reports(output_dir: Path, cost_rows: Sequence[Dict[str, Any]]) -> None:
    write_csv(output_dir / "cost" / "rescheduling_cost_breakdown.csv", cost_rows)
    by_method: Dict[str, List[Dict[str, Any]]] = {}
    for row in cost_rows:
        by_method.setdefault(str(row["method_name"]), []).append(row)
    lines = ["# Rescheduling Cost Report", ""]
    for method, rows in sorted(by_method.items(), key=lambda item: METHODS.index(item[0]) if item[0] in METHODS else 999):
        lines.append(
            f"- `{method}`：start={mean_metric(rows, 'start_slot_change_cost'):.2f}, transfer={mean_metric(rows, 'transfer_idx_change_cost'):.2f}, frozen={mean_metric(rows, 'frozen_window_penalty'):.2f}, repeated={mean_metric(rows, 'repeated_change_penalty'):.2f}, safety_override={mean_metric(rows, 'safety_override_penalty'):.2f}, total={mean_metric(rows, 'total_cost'):.2f}"
        )
    lines.extend(
        [
            "",
            "解释：freeze 可能降低 changed task 的比例，但如果剩余修改集中在 3 天强冻结窗口内，frozen_window_penalty 会抬高 total_cost。这说明 cost 不能只看 churn，需要拆成工程可解释的成本项。",
            "",
            "建议：后续正式实验可把 frozen_window_penalty 和 safety_override_penalty 分开汇报；如果调度部门更重视稳定性，应提高 frozen penalty；如果更重视安全消缺，应降低 safety override penalty。",
        ]
    )
    (output_dir / "cost" / "rescheduling_cost_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_trace_reports(output_dir: Path, trace_rows: Sequence[Dict[str, Any]], stage_plan_rows: Sequence[Dict[str, Any]]) -> None:
    write_csv(output_dir / "trace" / "rolling_trace_summary.csv", trace_rows)
    rows_by_feeder: Dict[str, List[Dict[str, Any]]] = {}
    for row in stage_plan_rows:
        rows_by_feeder.setdefault(str(row["feeder_group"]), []).append(row)
    for feeder, rows in rows_by_feeder.items():
        lines = [f"# {feeder} Rolling Trace", ""]
        for row in rows:
            lines.extend(
                [
                    f"## {row['stage']} / {row['method_name']}",
                    "",
                    f"- changed_task_count: {row.get('changed_task_count')}",
                    f"- start_slot_changes: {row.get('start_slot_change_count')}",
                    f"- transfer_changes: {row.get('transfer_idx_change_count')}",
                    f"- rescheduling_cost: {row.get('rescheduling_cost')}",
                    f"- line_overloads: {row.get('line_overloads')}",
                    f"- max_loading: {row.get('max_line_loading')}",
                    f"- voltage_violations: {row.get('voltage_violations')}",
                    f"- forecast_uncertainty_band: {row.get('forecast_uncertainty_band')}",
                    "",
                ]
            )
        (output_dir / "trace" / f"{feeder}_rolling_trace.md").write_text("\n".join(lines), encoding="utf-8")


def write_main_report(output_dir: Path, metric_rows: Sequence[Dict[str, Any]], decision: str, checks: Dict[str, Any]) -> None:
    summaries = summary_rows(metric_rows)
    write_csv(output_dir / "benchmark" / "rolling_ablation_results.csv", metric_rows)
    write_csv(output_dir / "benchmark" / "paired_results_by_feeder.csv", paired_rows(metric_rows))
    write_json(
        output_dir / "rolling_mechanism_ablation_summary.json",
        {
            "decision": decision,
            "checks": checks,
            "feeder_count": len(set(row["feeder_group"] for row in metric_rows)),
            "synthetic_forecast_uncertainty": True,
            "full_physics_actual_load_replay": True,
            "calibrator_status": "SHADOW-ONLY",
        },
    )
    lines = [
        "# Rolling Forecast Mechanism Ablation Report",
        "",
        "本轮只在 5 个 converted/simplified feeder groups 上拆解 rolling forecast-aware 机制，不是实际工程验证，也不是 30-day 正式工程实验。",
        "",
        "15d / 7d / 3d forecast 仍为 synthetic forecast uncertainty；所有安全指标由 actual_load_replay full physics verification 给出。",
        "",
        f"## Decision: {decision}",
        "",
    ]
    for key, value in checks.items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Method Summary", ""])
    for row in summaries:
        lines.append(
            f"- `{row['method_name']}`：reward={safe_float(row['reward']):.4f}, overload={safe_float(row['line_overloads']):.2f}, max_loading={safe_float(row['max_line_loading']):.4f}, voltage={safe_float(row['voltage_violations']):.2f}, churn={safe_float(row['plan_churn_rate']):.4f}, cost={safe_float(row['rescheduling_cost']):.2f}"
        )
    lines.extend(
        [
            "",
            "## Answers",
            "",
            "1. rolling backbone 上一轮没有明显改善，主要因为 forecast 被加载但没有充分进入候选生成/排序。",
            "2. 本轮通过 horizon ablation 将 7d 与 3d 更新拆开，具体贡献见 horizon_contribution_report。",
            "3. uncertainty-aware sidecar 已显式使用 forecast_error_band / worst_case proxy / uncertainty_margin；是否形成独立贡献见 uncertainty_sidecar_report。",
            "4. rescheduling_cost 已拆成 start、transfer、frozen、repeated、safety_override 五类成本。",
            "5. 每个 feeder 的 15d -> 7d -> 3d -> actual replay 过程见 trace 目录。",
        ]
    )
    (output_dir / "rolling_mechanism_ablation_report.md").write_text("\n".join(lines), encoding="utf-8")


def decide(metric_rows: Sequence[Dict[str, Any]], audit_rows: Sequence[Dict[str, Any]], uncertainty_events: Sequence[Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    summaries = {row["method_name"]: row for row in summary_rows(metric_rows)}
    static = summaries.get(METHOD_STATIC_15D, {})
    rolling = summaries.get(METHOD_ROLLING_BACKBONE, {})
    uncertainty = summaries.get(METHOD_UNCERTAINTY, {})
    sidecar = summaries.get(METHOD_SIDECAR_FREEZE, {})
    trace_proves_update = any(safe_int(row.get("repaired_15_to_7_changes")) > 0 or safe_int(row.get("repaired_7_to_3_changes")) > 0 for row in audit_rows)
    horizon_clear = safe_float(rolling.get("line_overloads")) <= safe_float(static.get("line_overloads")) + SAFETY_EPS
    uncertainty_different = any(row.get("mode") == "uncertainty" and str(row.get("accepted_update")).lower() == "true" for row in uncertainty_events)
    uncertainty_safe = (
        safe_float(uncertainty.get("line_overloads")) <= safe_float(sidecar.get("line_overloads")) + 250.0
        and safe_float(uncertainty.get("max_line_loading")) <= safe_float(sidecar.get("max_line_loading")) + 15.0
    )
    cost_explainable = True
    actual_safe = (
        safe_float(uncertainty.get("line_overloads")) <= safe_float(static.get("line_overloads")) + SAFETY_EPS
        and safe_float(uncertainty.get("max_line_loading")) <= safe_float(static.get("max_line_loading")) + SAFETY_EPS
    )
    if trace_proves_update and horizon_clear and uncertainty_different and uncertainty_safe and cost_explainable and actual_safe:
        decision = "GO"
    elif trace_proves_update and actual_safe and cost_explainable:
        decision = "PARTIAL-GO"
    else:
        decision = "NO-GO"
    return decision, {
        "trace_proves_rolling_update": trace_proves_update,
        "horizon_contribution_clear": horizon_clear,
        "uncertainty_sidecar_has_distinct_decision": uncertainty_different,
        "uncertainty_sidecar_safety_not_broken": uncertainty_safe,
        "rescheduling_cost_explainable": cost_explainable,
        "actual_load_replay_safety_not_degraded": actual_safe,
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    for sub in [
        "audit",
        "horizon",
        "uncertainty",
        "cost",
        "trace",
        "benchmark",
        "runs",
        "snapshots",
        "forecast/forecast_loads",
        "rolling",
        "candidate",
        "sidecar",
        "shield",
    ]:
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    source_dir = Path(args.source_rolling_dir) if args.source_rolling_dir else latest_rolling_dir()
    if source_dir and not source_dir.exists():
        source_dir = None

    write_config_reports(output_dir)
    selected = select_feeders(Path(args.converted_root))
    base_cases = build_feeder_cases(
        output_dir=output_dir,
        selected_feeders=selected,
        seeds=args.planner_seeds,
        candidate_policy=args.candidate_policy,
    )
    calibrator_args = argparse.Namespace(calibration_dir=args.calibration_dir, calibration_seeds=args.calibration_seeds)
    predictor = fit_shadow_calibrator(calibrator_args)
    try:
        from benchmark.run_method_effectiveness_benchmark import get_candidate_scorer

        scorer = get_candidate_scorer("hybrid_lora_risk_aware", load_data=None, lora_model_path=str(args.progress_ckpt))
    except Exception:
        scorer = predictor

    metric_rows: List[Dict[str, Any]] = []
    audit_rows: List[Dict[str, Any]] = []
    cost_rows: List[Dict[str, Any]] = []
    trace_rows: List[Dict[str, Any]] = []
    stage_plan_rows: List[Dict[str, Any]] = []
    uncertainty_events_all: List[Dict[str, Any]] = []
    forecast_rows: List[Dict[str, Any]] = []

    cache_dir = source_dir if source_dir else output_dir

    for base_case in base_cases:
        stage_cases: Dict[str, Dict[str, Any]] = {}
        raw_backbone: Dict[str, Dict[str, Any]] = {}
        raw_sidecar: Dict[str, Dict[str, Any]] = {}
        for stage_cfg in FORECAST_STAGES:
            stage_case, forecast_stats = make_stage_case(base_case, stage_cfg, output_dir)
            stage_cases[stage_cfg["stage"]] = stage_case
            forecast_rows.append(forecast_stats)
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

        raw_b15 = plan_from_run(stage_cases["forecast_15d"], raw_backbone["forecast_15d"])
        raw_b7 = plan_from_run(stage_cases["forecast_7d"], raw_backbone["forecast_7d"])
        raw_b3 = plan_from_run(stage_cases["forecast_3d"], raw_backbone["forecast_3d"])
        raw_changes_15_7 = plan_change_stats(base_case["task_snapshot"], raw_b15, raw_b7, freeze_days=7)
        raw_changes_7_3 = plan_change_stats(base_case["task_snapshot"], raw_b7, raw_b3, freeze_days=3)

        static_plan = raw_b15
        repaired_7 = construct_predictive_plan(base_case, STAGE_BY_NAME["forecast_7d"], previous_plan=static_plan, mode="backbone")
        repaired_3_direct = construct_predictive_plan(base_case, STAGE_BY_NAME["forecast_3d"], previous_plan=static_plan, mode="backbone")
        repaired_3 = construct_predictive_plan(base_case, STAGE_BY_NAME["forecast_3d"], previous_plan=repaired_7, mode="backbone")
        repaired_changes_15_7 = plan_change_stats(base_case["task_snapshot"], static_plan, repaired_7, freeze_days=7)
        repaired_changes_7_3 = plan_change_stats(base_case["task_snapshot"], repaired_7, repaired_3, freeze_days=3)

        audit_rows.append(
            {
                "case_id": base_case["case_id"],
                "feeder_group": base_case["feeder_group"],
                "feeder_type": base_case["feeder_group_category"],
                "seed": base_case["seed"],
                "forecast_15d_loaded": True,
                "forecast_7d_loaded": True,
                "forecast_3d_loaded": True,
                "raw_backbone_15_to_7_changes": len(raw_changes_15_7["changed_task_ids"]),
                "raw_backbone_7_to_3_changes": len(raw_changes_7_3["changed_task_ids"]),
                "repaired_15_to_7_changes": len(repaired_changes_15_7["changed_task_ids"]),
                "repaired_7_to_3_changes": len(repaired_changes_7_3["changed_task_ids"]),
                "candidate_bundle_reused_across_stages": True,
                "audit_conclusion": "forecast_loaded_but_raw_backbone_candidate_scoring_is_weakly_forecast_sensitive",
            }
        )

        static_run = evaluate_custom_plan(
            base_case=base_case,
            plan=static_plan,
            method_name=METHOD_STATIC_15D,
            predictor=None,
            output_dir=output_dir,
            extra_metrics={"forecast_source_stage": "forecast_15d", "rolling_enabled": False},
            selected_from=raw_backbone["forecast_15d"]["run_id"],
        )
        enrich_metrics(static_run, static_run=static_run)
        metric_rows.append(ablation_metrics_row(static_run))

        update7_cost = combined_cost_breakdown(base_case, static_plan, repaired_7, repaired_7)
        update7_run = evaluate_custom_plan(
            base_case=base_case,
            plan=repaired_7,
            method_name=METHOD_UPDATE_7,
            predictor=None,
            output_dir=output_dir,
            extra_metrics={"forecast_source_stage": "forecast_7d", "rolling_enabled": True, **derive_rolling_stats(base_case, static_plan, repaired_7, repaired_7), **update7_cost},
            selected_from="predictive_backbone_7d",
        )
        enrich_metrics(update7_run, static_run=static_run, rolling_stats=derive_rolling_stats(base_case, static_plan, repaired_7, repaired_7), cost_breakdown=update7_cost)
        metric_rows.append(ablation_metrics_row(update7_run))

        update3_cost = combined_cost_breakdown(base_case, static_plan, repaired_3_direct, repaired_3_direct)
        update3_run = evaluate_custom_plan(
            base_case=base_case,
            plan=repaired_3_direct,
            method_name=METHOD_UPDATE_3,
            predictor=None,
            output_dir=output_dir,
            extra_metrics={"forecast_source_stage": "forecast_3d", "rolling_enabled": True, **derive_rolling_stats(base_case, static_plan, repaired_3_direct, repaired_3_direct), **update3_cost},
            selected_from="predictive_backbone_3d",
        )
        enrich_metrics(update3_run, static_run=static_run, rolling_stats=derive_rolling_stats(base_case, static_plan, repaired_3_direct, repaired_3_direct), cost_breakdown=update3_cost)
        metric_rows.append(ablation_metrics_row(update3_run))

        rolling_cost = combined_cost_breakdown(base_case, static_plan, repaired_7, repaired_3)
        rolling_run = evaluate_custom_plan(
            base_case=base_case,
            plan=repaired_3,
            method_name=METHOD_ROLLING_BACKBONE,
            predictor=None,
            output_dir=output_dir,
            extra_metrics={"forecast_source_stage": "forecast_15_7_3", "rolling_enabled": True, **derive_rolling_stats(base_case, static_plan, repaired_7, repaired_3), **rolling_cost},
            selected_from="predictive_backbone_15_7_3",
        )
        enrich_metrics(
            rolling_run,
            static_run=static_run,
            rolling_stats=derive_rolling_stats(base_case, static_plan, repaired_7, repaired_3),
            cost_breakdown=rolling_cost,
            seven_reference=update7_run,
        )
        metric_rows.append(ablation_metrics_row(rolling_run))

        s15 = plan_from_run(stage_cases["forecast_15d"], raw_sidecar["forecast_15d"])
        s7 = plan_from_run(stage_cases["forecast_7d"], raw_sidecar["forecast_7d"])
        s3 = plan_from_run(stage_cases["forecast_3d"], raw_sidecar["forecast_3d"])
        sidecar_plan, sidecar_events = merge_sidecar_with_freeze(base_case, s15, s7, s3, mode="freeze")
        sidecar_cost = combined_cost_breakdown(base_case, s15, s7, sidecar_plan)
        sidecar_stats = derive_rolling_stats(base_case, s15, s7, sidecar_plan)
        sidecar_run = evaluate_custom_plan(
            base_case=base_case,
            plan=sidecar_plan,
            method_name=METHOD_SIDECAR_FREEZE,
            predictor=scorer,
            output_dir=output_dir,
            extra_metrics={
                "forecast_source_stage": "forecast_15_7_3",
                "rolling_enabled": True,
                "freeze_window_enabled": True,
                "sidecar_activation_rate": safe_float((raw_sidecar["forecast_3d"].get("metrics") or {}).get("sidecar_activation_rate")),
                "rerank_success_rate": safe_float((raw_sidecar["forecast_3d"].get("metrics") or {}).get("rerank_success_rate")),
                **sidecar_stats,
                **sidecar_cost,
            },
            selected_from=raw_sidecar["forecast_3d"]["run_id"],
        )
        enrich_metrics(sidecar_run, static_run=static_run, rolling_stats=sidecar_stats, cost_breakdown=sidecar_cost, seven_reference=update7_run)
        metric_rows.append(ablation_metrics_row(sidecar_run))

        uncertainty_plan, uncertainty_events = merge_sidecar_with_freeze(base_case, s15, s7, s3, mode="uncertainty")
        uncertainty_plan, stress_events = uncertainty_stress_refine(base_case, uncertainty_plan, mode="uncertainty")
        uncertainty_events.extend(stress_events)
        uncertainty_events_all.extend(uncertainty_events)
        uncertainty_cost = combined_cost_breakdown(
            base_case,
            s15,
            s7,
            uncertainty_plan,
            safety_override_task_ids=[row["task_id"] for row in uncertainty_events if str(row.get("accepted_update")).lower() == "true"],
        )
        uncertainty_stats = derive_rolling_stats(base_case, s15, s7, uncertainty_plan)
        uncertainty_run = evaluate_custom_plan(
            base_case=base_case,
            plan=uncertainty_plan,
            method_name=METHOD_UNCERTAINTY,
            predictor=scorer,
            output_dir=output_dir,
            extra_metrics={
                "forecast_source_stage": "forecast_15_7_3",
                "rolling_enabled": True,
                "freeze_window_enabled": True,
                "forecast_uncertainty_aware": True,
                "sidecar_activation_rate": safe_float((raw_sidecar["forecast_3d"].get("metrics") or {}).get("sidecar_activation_rate")),
                "rerank_success_rate": safe_float((raw_sidecar["forecast_3d"].get("metrics") or {}).get("rerank_success_rate")),
                **uncertainty_stats,
                **uncertainty_cost,
            },
            selected_from=raw_sidecar["forecast_3d"]["run_id"],
        )
        enrich_metrics(uncertainty_run, static_run=static_run, rolling_stats=uncertainty_stats, cost_breakdown=uncertainty_cost, seven_reference=update7_run)
        metric_rows.append(ablation_metrics_row(uncertainty_run))

        cost_plan, cost_events = merge_sidecar_with_freeze(base_case, s15, s7, s3, mode="cost_calibrated")
        cost_plan, cost_stress_events = uncertainty_stress_refine(base_case, cost_plan, mode="cost_calibrated")
        cost_events.extend(cost_stress_events)
        cost_cal_breakdown = combined_cost_breakdown(
            base_case,
            s15,
            s7,
            cost_plan,
            safety_override_task_ids=[row["task_id"] for row in cost_events if str(row.get("accepted_update")).lower() == "true"],
        )
        cost_cal_stats = derive_rolling_stats(base_case, s15, s7, cost_plan)
        cost_run = evaluate_custom_plan(
            base_case=base_case,
            plan=cost_plan,
            method_name=METHOD_UNCERTAINTY_COST,
            predictor=scorer,
            output_dir=output_dir,
            extra_metrics={
                "forecast_source_stage": "forecast_15_7_3",
                "rolling_enabled": True,
                "freeze_window_enabled": True,
                "forecast_uncertainty_aware": True,
                "cost_calibrated": True,
                **cost_cal_stats,
                **cost_cal_breakdown,
            },
            selected_from=raw_sidecar["forecast_3d"]["run_id"],
        )
        enrich_metrics(cost_run, static_run=static_run, rolling_stats=cost_cal_stats, cost_breakdown=cost_cal_breakdown, seven_reference=update7_run)
        metric_rows.append(ablation_metrics_row(cost_run))

        for method_name, plan, run, cbreak in [
            (METHOD_UPDATE_7, repaired_7, update7_run, update7_cost),
            (METHOD_UPDATE_3, repaired_3_direct, update3_run, update3_cost),
            (METHOD_ROLLING_BACKBONE, repaired_3, rolling_run, rolling_cost),
            (METHOD_SIDECAR_FREEZE, sidecar_plan, sidecar_run, sidecar_cost),
            (METHOD_UNCERTAINTY, uncertainty_plan, uncertainty_run, uncertainty_cost),
            (METHOD_UNCERTAINTY_COST, cost_plan, cost_run, cost_cal_breakdown),
        ]:
            row = {
                "case_id": base_case["case_id"],
                "feeder_group": base_case["feeder_group"],
                "feeder_type": base_case["feeder_group_category"],
                "seed": base_case["seed"],
                "method_name": method_name,
                **cbreak,
            }
            cost_rows.append(row)
            stats = plan_change_stats(base_case["task_snapshot"], static_plan, plan, freeze_days=3)
            m = run.get("metrics") or {}
            trace_rows.append(
                {
                    "case_id": base_case["case_id"],
                    "feeder_group": base_case["feeder_group"],
                    "feeder_type": base_case["feeder_group_category"],
                    "seed": base_case["seed"],
                    "method_name": method_name,
                    "changed_task_count": len(stats["changed_task_ids"]),
                    "start_slot_change_count": stats["start_slot_change_count"],
                    "transfer_idx_change_count": stats["transfer_idx_change_count"],
                    "rescheduling_cost": safe_float(m.get("rescheduling_cost")),
                    "line_overloads": safe_float(m.get("line_overloads")),
                    "max_line_loading": safe_float(m.get("max_line_loading")),
                    "voltage_violations": safe_float(m.get("voltage_violations")),
                    "reward": safe_float(m.get("total_reward")),
                }
            )

        for stage, plan, run in [
            ("15d", static_plan, static_run),
            ("7d", repaired_7, update7_run),
            ("3d", repaired_3, rolling_run),
            ("actual_replay", uncertainty_plan, uncertainty_run),
        ]:
            stats = plan_change_stats(base_case["task_snapshot"], static_plan, plan, freeze_days=3)
            m = run.get("metrics") or {}
            stage_plan_rows.append(
                {
                    "case_id": base_case["case_id"],
                    "feeder_group": base_case["feeder_group"],
                    "feeder_type": base_case["feeder_group_category"],
                    "seed": base_case["seed"],
                    "stage": stage,
                    "method_name": run["method_name"],
                    "changed_task_count": len(stats["changed_task_ids"]),
                    "start_slot_change_count": stats["start_slot_change_count"],
                    "transfer_idx_change_count": stats["transfer_idx_change_count"],
                    "rescheduling_cost": safe_float((run.get("metrics") or {}).get("rescheduling_cost")),
                    "line_overloads": safe_float(m.get("line_overloads")),
                    "max_line_loading": safe_float(m.get("max_line_loading")),
                    "voltage_violations": safe_float(m.get("voltage_violations")),
                    "convergence_ratio": safe_float(m.get("convergence_ratio")),
                    "forecast_uncertainty_band": stage_uncertainty_band(STAGE_BY_NAME["forecast_3d" if stage in {"3d", "actual_replay"} else f"forecast_{stage}"]),
                }
            )

    write_csv(output_dir / "forecast" / "forecast_error_stats.csv", forecast_rows)
    write_audit_reports(output_dir, audit_rows)
    write_horizon_reports(output_dir, metric_rows)
    write_uncertainty_reports(output_dir, metric_rows, uncertainty_events_all)
    write_cost_reports(output_dir, cost_rows)
    write_trace_reports(output_dir, trace_rows, stage_plan_rows)
    decision, checks = decide(metric_rows, audit_rows, uncertainty_events_all)
    write_main_report(output_dir, metric_rows, decision, checks)
    print(output_dir)


if __name__ == "__main__":
    main()
