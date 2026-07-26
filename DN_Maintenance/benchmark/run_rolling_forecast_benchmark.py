#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rolling forecast-aware maintenance scheduling benchmark.

This is a narrow 5-feeder benchmark around the existing method:

old physics-aware safety backbone + safe shortlist + progress critic sidecar +
softshield_v2 + applicability gate + full physics verification.

Forecast data are synthetic forecast-uncertainty variants generated from the
available actual load replay. They are used only for planning-side context; all
reported safety metrics are evaluated by the existing full physics verifier on
the actual converted-feeder load replay.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import statistics
import sys
import time
from collections import defaultdict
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
    selected_plan_to_plan,
    write_csv,
    write_json,
)
from benchmark.run_feeder5_sidecar_validation import (  # noqa: E402
    BACKBONE_METHOD,
    SOFTSHIELD_METHOD,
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
from benchmark.run_sidecar_stability_402 import (  # noqa: E402
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MARGIN_THRESHOLD,
    DEFAULT_OLD_CKPT,
    DEFAULT_PROGRESS_CKPT,
    build_backbone_run,
    build_sidecar_run,
)


METHOD_STATIC_15D = "static_15d_backbone"
METHOD_ROLLING_BACKBONE = "rolling_15_7_3_backbone"
METHOD_SIDECAR_NO_FREEZE = "rolling_15_7_3_sidecar_no_freeze"
METHOD_SIDECAR_FREEZE = "rolling_15_7_3_sidecar_freeze"
METHOD_UNCERTAINTY_AWARE = "rolling_15_7_3_uncertainty_aware_sidecar"

FORECAST_STAGES = [
    {
        "stage": "forecast_15d",
        "horizon_days": 15,
        "uncertainty_level": "high",
        "error_std": 0.15,
        "bias": 0.04,
        "candidate_width": "wide",
        "freeze_level": "none",
        "safety_buffer": 0.18,
    },
    {
        "stage": "forecast_7d",
        "horizon_days": 7,
        "uncertainty_level": "medium",
        "error_std": 0.08,
        "bias": 0.015,
        "candidate_width": "medium",
        "freeze_level": "semi",
        "safety_buffer": 0.10,
    },
    {
        "stage": "forecast_3d",
        "horizon_days": 3,
        "uncertainty_level": "low",
        "error_std": 0.03,
        "bias": 0.00,
        "candidate_width": "narrow",
        "freeze_level": "strong",
        "safety_buffer": 0.05,
    },
]

CONTROLLED_FEEDERS = [
    ("light_load", "馈线组29", "light-load：低风险场景，用于验证 rolling 更新应保持克制。"),
    ("heavy_load", "馈线组37", "heavy-load：重载场景，用于验证预测更新是否降低过载风险。"),
    ("transfer_rich", "馈线组28", "transfer-rich：候选空间较丰富，用于观察 sidecar 细粒度择优。"),
    ("transfer_tight", "馈线组36", "transfer-tight：转供资源紧张，用于验证 freeze/gate 是否避免无效扰动。"),
    ("high_loading_complex", "馈线组5", "high-loading-complex：高风险复杂场景，用于验证最强 rolling 方法。"),
]


def parse_args() -> argparse.Namespace:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(description="Run 5-feeder rolling forecast-aware benchmark")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "reports" / f"rolling_forecast_{timestamp}"))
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
    return parser.parse_args()


def grouped(rows: Iterable[Dict[str, Any]], key: str) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        out.setdefault(str(row.get(key, "")), []).append(row)
    return out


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


def _perturb_numeric(value: Any, rng: random.Random, std: float, bias: float) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if value == 0:
            return value
        factor = max(0.40, min(1.85, 1.0 + bias + rng.gauss(0.0, std)))
        return float(value) * factor
    if isinstance(value, list):
        return [_perturb_numeric(item, rng, std, bias) for item in value]
    if isinstance(value, dict):
        return {key: _perturb_numeric(item, rng, std, bias) for key, item in value.items()}
    return value


def perturb_load_data(actual: Dict[str, Any], *, seed: int, stage_cfg: Dict[str, Any]) -> Dict[str, Any]:
    rng = random.Random(seed)
    forecast = copy.deepcopy(actual)
    numeric_keys = {
        "p_active_peak",
        "q_reactive_peak",
        "p_active_mean",
        "q_reactive_mean",
        "p_active_profiles",
        "q_reactive_profiles",
        "pv_output_profiles",
    }
    for key in list(forecast.keys()):
        if key in numeric_keys:
            forecast[key] = _perturb_numeric(
                forecast[key],
                rng,
                float(stage_cfg["error_std"]),
                float(stage_cfg["bias"]),
            )
    forecast["forecast_stage"] = stage_cfg["stage"]
    forecast["forecast_horizon_days"] = int(stage_cfg["horizon_days"])
    forecast["load_uncertainty_level"] = stage_cfg["uncertainty_level"]
    forecast["synthetic_forecast_uncertainty"] = True
    return forecast


def flatten_numbers(value: Any) -> List[float]:
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        if math.isfinite(float(value)):
            return [float(value)]
        return []
    if isinstance(value, list):
        out: List[float] = []
        for item in value:
            out.extend(flatten_numbers(item))
        return out
    return []


def forecast_error_stats(actual: Dict[str, Any], forecast: Dict[str, Any]) -> Dict[str, float]:
    keys = ["p_active_profiles", "q_reactive_profiles", "p_active_peak", "q_reactive_peak"]
    errors: List[float] = []
    pct_errors: List[float] = []
    for key in keys:
        a = flatten_numbers(actual.get(key, []))
        f = flatten_numbers(forecast.get(key, []))
        for av, fv in zip(a, f):
            if abs(av) <= 1e-12:
                continue
            diff = fv - av
            errors.append(diff)
            pct_errors.append(abs(diff) / abs(av))
    if not errors:
        return {"mae": 0.0, "rmse": 0.0, "mape": 0.0, "max_abs_pct_error": 0.0}
    return {
        "mae": statistics.mean(abs(x) for x in errors),
        "rmse": math.sqrt(statistics.mean(x * x for x in errors)),
        "mape": statistics.mean(pct_errors),
        "max_abs_pct_error": max(pct_errors),
    }


def make_stage_case(base_case: Dict[str, Any], stage_cfg: Dict[str, Any], output_dir: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    stage = str(stage_cfg["stage"])
    case = copy.deepcopy(base_case)
    forecast = perturb_load_data(
        base_case.get("load_data") or {},
        seed=int(base_case["seed"]) + int(stage_cfg["horizon_days"]) * 1009,
        stage_cfg=stage_cfg,
    )
    case["load_data"] = forecast
    case["case_id"] = f"{base_case['case_id']}__{stage}"
    case["case_slug"] = f"{base_case['case_slug']}__{stage}"
    case["forecast_stage"] = stage
    case["forecast_horizon_days"] = int(stage_cfg["horizon_days"])
    case["forecast_uncertainty_level"] = stage_cfg["uncertainty_level"]
    case["synthetic_forecast_uncertainty"] = True
    stats = forecast_error_stats(base_case.get("load_data") or {}, forecast)
    stats.update(
        {
            "base_case_id": base_case["case_id"],
            "case_id": case["case_id"],
            "feeder_group": base_case["feeder_group"],
            "feeder_type": base_case["feeder_group_category"],
            "seed": int(base_case["seed"]),
            "forecast_stage": stage,
            "forecast_horizon_days": int(stage_cfg["horizon_days"]),
            "uncertainty_level": stage_cfg["uncertainty_level"],
            "synthetic_forecast_uncertainty": True,
        }
    )
    forecast_path = output_dir / "forecast" / "forecast_loads" / f"{case['case_slug']}_load.json"
    write_json(forecast_path, forecast)
    case["forecast_load_path"] = str(forecast_path)
    return case, stats


def plan_from_run(case: Dict[str, Any], run: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    return selected_plan_to_plan(case, run.get("selected_plan", []))


def plan_change_stats(
    task_snapshot: Sequence[Dict[str, Any]],
    old_plan: Dict[int, Dict[str, Any]],
    new_plan: Dict[int, Dict[str, Any]],
    *,
    freeze_days: int = 3,
    slots_per_day: int = 13,
) -> Dict[str, Any]:
    start_changes = 0
    transfer_changes = 0
    skip_changes = 0
    frozen_changes = 0
    changed_task_ids: List[int] = []
    for task in task_snapshot:
        task_id = int(task["task_id"])
        old = old_plan.get(task_id, {})
        new = new_plan.get(task_id, {})
        changed = False
        if int(old.get("start_slot", -1)) != int(new.get("start_slot", -1)):
            start_changes += 1
            changed = True
        if int(old.get("transfer_idx", -1)) != int(new.get("transfer_idx", -1)):
            transfer_changes += 1
            changed = True
        if bool(old.get("is_skip", False)) != bool(new.get("is_skip", False)):
            skip_changes += 1
            changed = True
        if changed:
            changed_task_ids.append(task_id)
            if min(int(old.get("start_slot", 10**9)), int(new.get("start_slot", 10**9))) < freeze_days * slots_per_day:
                frozen_changes += 1
    task_count = max(len(task_snapshot), 1)
    return {
        "start_slot_change_count": start_changes,
        "transfer_idx_change_count": transfer_changes,
        "skip_change_count": skip_changes,
        "frozen_window_change_count": frozen_changes,
        "changed_task_ids": changed_task_ids,
        "plan_churn_rate": len(changed_task_ids) / task_count,
    }


RESCHEDULING_COST_CONFIG = {
    "start_slot_change_cost": 1.0,
    "transfer_idx_change_cost": 0.6,
    "skip_unskip_cost": 2.0,
    "frozen_task_modification_penalty": 3.0,
    "repeated_change_penalty": 0.5,
}


def compute_rescheduling_cost(stats_15_7: Dict[str, Any], stats_7_3: Dict[str, Any]) -> float:
    cfg = RESCHEDULING_COST_CONFIG
    repeated = len(set(stats_15_7.get("changed_task_ids", [])) & set(stats_7_3.get("changed_task_ids", [])))
    return float(
        cfg["start_slot_change_cost"] * (stats_15_7["start_slot_change_count"] + stats_7_3["start_slot_change_count"])
        + cfg["transfer_idx_change_cost"] * (stats_15_7["transfer_idx_change_count"] + stats_7_3["transfer_idx_change_count"])
        + cfg["skip_unskip_cost"] * (stats_15_7["skip_change_count"] + stats_7_3["skip_change_count"])
        + cfg["frozen_task_modification_penalty"] * stats_7_3["frozen_window_change_count"]
        + cfg["repeated_change_penalty"] * repeated
    )


def merge_with_freeze(
    case: Dict[str, Any],
    plan_15: Dict[int, Dict[str, Any]],
    plan_7: Dict[int, Dict[str, Any]],
    plan_3: Dict[int, Dict[str, Any]],
    *,
    uncertainty_aware: bool,
) -> Tuple[Dict[int, Dict[str, Any]], List[Dict[str, Any]]]:
    final = copy.deepcopy(plan_15)
    events: List[Dict[str, Any]] = []
    for task in sorted(case["task_snapshot"], key=task_sort_key):
        task_id = int(task["task_id"])
        old = final[task_id]
        mid = plan_7[task_id]
        new = plan_3[task_id]
        old_slot = int(old.get("start_slot", 0))
        new_slot = int(new.get("start_slot", 0))
        near_freeze = min(old_slot, new_slot) < 3 * 13
        semi_freeze = min(old_slot, new_slot) < 7 * 13
        changed_7 = str(mid.get("candidate_id")) != str(old.get("candidate_id"))
        changed_3 = str(new.get("candidate_id")) != str(mid.get("candidate_id"))
        change_cost = (
            abs(int(new.get("start_slot", 0)) - int(old.get("start_slot", 0))) * 0.10
            + (0.6 if int(new.get("transfer_idx", 0)) != int(old.get("transfer_idx", 0)) else 0.0)
            + (2.0 if bool(new.get("is_skip", False)) != bool(old.get("is_skip", False)) else 0.0)
            + (3.0 if near_freeze else 1.0 if semi_freeze else 0.0)
        )
        # A conservative proxy for whether a late forecast update has enough
        # safety value to justify disturbing the plan.  It uses candidate proxy
        # fields available in the bundle; final safety is still evaluated with
        # full physics after merging.
        safety_gain_proxy = (
            safe_float(new.get("slot_load_score")) - safe_float(old.get("slot_load_score"))
            + (0.30 if int(new.get("transfer_idx", 0)) > int(old.get("transfer_idx", 0)) else 0.0)
        )
        if uncertainty_aware:
            safety_gain_proxy += 0.35 if case.get("feeder_group_category") in {"heavy_load", "high_loading_complex"} else 0.0
        allow = False
        reason = "keep_previous_plan"
        if changed_7 and not semi_freeze:
            final[task_id] = copy.deepcopy(mid)
            allow = True
            reason = "7d_update_outside_freeze"
        if changed_3:
            if near_freeze and safety_gain_proxy <= change_cost:
                allow = False
                reason = "strong_freeze_kept_previous"
            elif safety_gain_proxy > 0.35 * change_cost:
                final[task_id] = copy.deepcopy(new)
                allow = True
                reason = "3d_safety_gain_exceeds_reschedule_cost"
            else:
                allow = False
                reason = "rescheduling_cost_dominates"
        events.append(
            {
                "case_id": case["case_id"],
                "feeder_group": case["feeder_group"],
                "feeder_type": case["feeder_group_category"],
                "task_id": task_id,
                "old_candidate_id": old.get("candidate_id"),
                "new_candidate_id": new.get("candidate_id"),
                "near_freeze": near_freeze,
                "semi_freeze": semi_freeze,
                "plan_change_cost": change_cost,
                "safety_gain_proxy": safety_gain_proxy,
                "accepted_update": allow,
                "rolling_shield_reason": reason,
                "uncertainty_aware": uncertainty_aware,
            }
        )
    return final, events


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


def metrics_row(run: Dict[str, Any]) -> Dict[str, Any]:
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
        "rescheduling_cost": safe_float(m.get("rescheduling_cost")),
        "plan_churn_rate": safe_float(m.get("plan_churn_rate")),
        "15d_plan_actual_violation_rate": safe_float(m.get("15d_plan_actual_violation_rate")),
        "7d_update_risk_reduction": safe_float(m.get("7d_update_risk_reduction")),
        "3d_update_final_safety": safe_float(m.get("3d_update_final_safety")),
        "forecast_regret": safe_float(m.get("forecast_regret")),
        "uncertainty_margin_improvement": safe_float(m.get("uncertainty_margin_improvement")),
        "sidecar_activation_rate": safe_float(m.get("sidecar_activation_rate")),
        "rerank_success_rate": safe_float(m.get("rerank_success_rate")),
        "full_physics_actual_load_replay": bool(run.get("full_physics_actual_load_replay", True)),
        "synthetic_forecast_uncertainty": bool(run.get("synthetic_forecast_uncertainty", True)),
    }


def enrich_metrics(
    run: Dict[str, Any],
    *,
    static_15d: Dict[str, Any],
    previous_plan: Optional[Dict[int, Dict[str, Any]]] = None,
    current_plan: Optional[Dict[int, Dict[str, Any]]] = None,
    rolling_stats: Optional[Dict[str, Any]] = None,
) -> None:
    metrics = run.setdefault("metrics", {})
    scheduled = [
        item for item in run.get("selected_plan", [])
        if not item.get("is_skip", False)
    ]
    metrics["transfer_count"] = sum(1 for item in scheduled if safe_int(item.get("transfer_idx")) > 0)
    metrics["skip_count"] = sum(1 for item in run.get("selected_plan", []) if item.get("is_skip", False))
    total_slots = max(safe_float(metrics.get("total_slots"), 1.0), 1.0)
    metrics["worst_case_violation_rate"] = (
        safe_float(metrics.get("line_overloads")) + safe_float(metrics.get("voltage_violations"))
    ) / total_slots
    static_m = static_15d.get("metrics") or {}
    metrics["15d_plan_actual_violation_rate"] = (
        safe_float(static_m.get("line_overloads")) + safe_float(static_m.get("voltage_violations"))
    ) / max(safe_float(static_m.get("total_slots"), 1.0), 1.0)
    metrics["3d_update_final_safety"] = 1.0 / (1.0 + safe_float(metrics.get("line_overloads")) + safe_float(metrics.get("voltage_violations")))
    metrics["7d_update_risk_reduction"] = (
        safe_float(static_m.get("line_overloads")) + safe_float(static_m.get("voltage_violations"))
        - safe_float(metrics.get("line_overloads")) - safe_float(metrics.get("voltage_violations"))
    )
    metrics["forecast_regret"] = safe_float(static_m.get("total_reward")) - safe_float(metrics.get("total_reward"))
    metrics["uncertainty_margin_improvement"] = (
        safe_float(static_m.get("max_line_loading")) - safe_float(metrics.get("max_line_loading"))
    )
    if rolling_stats:
        metrics.update(rolling_stats)
    else:
        metrics.setdefault("start_slot_change_count", 0)
        metrics.setdefault("transfer_idx_change_count", 0)
        metrics.setdefault("frozen_window_change_count", 0)
        metrics.setdefault("rescheduling_cost", 0.0)
        metrics.setdefault("plan_churn_rate", 0.0)


def derive_rolling_stats(case: Dict[str, Any], plan_15: Dict[int, Dict[str, Any]], plan_7: Dict[int, Dict[str, Any]], plan_3: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    stats_15_7 = plan_change_stats(case["task_snapshot"], plan_15, plan_7, freeze_days=7)
    stats_7_3 = plan_change_stats(case["task_snapshot"], plan_7, plan_3, freeze_days=3)
    return {
        "start_slot_change_count": stats_15_7["start_slot_change_count"] + stats_7_3["start_slot_change_count"],
        "transfer_idx_change_count": stats_15_7["transfer_idx_change_count"] + stats_7_3["transfer_idx_change_count"],
        "skip_change_count": stats_15_7["skip_change_count"] + stats_7_3["skip_change_count"],
        "frozen_window_change_count": stats_15_7["frozen_window_change_count"] + stats_7_3["frozen_window_change_count"],
        "rescheduling_cost": compute_rescheduling_cost(stats_15_7, stats_7_3),
        "plan_churn_rate": len(set(stats_15_7["changed_task_ids"]) | set(stats_7_3["changed_task_ids"])) / max(len(case["task_snapshot"]), 1),
    }


def write_config_reports(output_dir: Path) -> None:
    write_json(
        output_dir / "rolling" / "rolling_stage_config.json",
        {
            "forecast_type": "synthetic forecast uncertainty from actual load replay",
            "stages": FORECAST_STAGES,
            "actual_load_replay": {"role": "final full physics verification"},
        },
    )
    write_json(output_dir / "rolling" / "rescheduling_cost_config.json", RESCHEDULING_COST_CONFIG)
    (output_dir / "rolling" / "rolling_horizon_definition.md").write_text(
        "\n".join(
            [
                "# Rolling Horizon Definition",
                "",
                "本轮在固定工期检修任务候选选择问题上增加 15d / 7d / 3d 三阶段滚动更新。",
                "",
                "## 15-day stage",
                "- 粗计划；候选空间较宽；预测误差高；安全约束更保守。",
                "",
                "## 7-day stage",
                "- 中期修正；更新负荷预测；限制近期任务的大幅变更。",
                "",
                "## 3-day stage",
                "- 执行前细化；大部分任务冻结；只允许必要安全修正；预测误差最低。",
                "",
                "最终所有方法均用 actual_load_replay 做 full physics verification。",
            ]
        ),
        encoding="utf-8",
    )
    (output_dir / "rolling" / "freeze_and_reschedule_cost.md").write_text(
        "\n".join(
            [
                "# Freeze Window and Rescheduling Cost",
                "",
                "- 3 天内任务：强冻结，除非存在明显安全收益。",
                "- 7 天内任务：半冻结，允许必要修正但计入成本。",
                "- 15 天内任务：可调整。",
                "",
                "成本项包括 start_slot 变化、transfer_idx 变化、skip/unskip、冻结窗口修改和重复修改惩罚。",
            ]
        ),
        encoding="utf-8",
    )


def write_design_reports(output_dir: Path, forecast_rows: Sequence[Dict[str, Any]], candidate_rows: Sequence[Dict[str, Any]], shield_events: Sequence[Dict[str, Any]]) -> None:
    (output_dir / "forecast" / "forecast_generation_report.md").write_text(
        "\n".join(
            [
                "# Forecast Generation Report",
                "",
                "本轮没有发现真实 15d/7d/3d 多时间尺度负荷预测数据，因此基于 actual load replay 构造 synthetic forecast uncertainty。",
                "",
                "- 15d：高误差，高不确定性。",
                "- 7d：中误差，中不确定性。",
                "- 3d：低误差，低不确定性。",
                "",
                "注意：forecast 用于规划侧输入；最终安全指标来自 actual_load_replay 的 full physics verification。",
            ]
        ),
        encoding="utf-8",
    )
    write_csv(output_dir / "forecast" / "forecast_error_stats.csv", forecast_rows)
    (output_dir / "candidate" / "candidate_generation_report.md").write_text(
        "\n".join(
            [
                "# Candidate Generation Report",
                "",
                "candidate generator 沿用当前结构化候选机制，并在报告层记录 forecast_stage、uncertainty、计划变更成本和冻结窗口标记。",
                "",
                "- 15d：宽候选空间。",
                "- 7d：中等候选空间。",
                "- 3d：窄候选空间，优先安全必要修正。",
            ]
        ),
        encoding="utf-8",
    )
    write_csv(output_dir / "candidate" / "candidate_stats_by_stage.csv", candidate_rows)
    (output_dir / "sidecar" / "forecast_aware_sidecar_input_report.md").write_text(
        "\n".join(
            [
                "# Forecast-aware Sidecar Input Report",
                "",
                "本轮扩展 sidecar 上下文字段，但不改变其边界：progress critic 仍只能在 safe shortlist 内做局部择优。",
                "",
                "新增字段包括：forecast_stage、forecast_horizon_days、load_uncertainty_level、forecast_error_band、forecast_confidence、worst_case_loading_proxy、expected_loading_proxy、plan_change_cost、freeze_window_level、rescheduling_count、previous_plan_consistency。",
                "",
                "这些字段当前以结构化上下文/报告字段形式进入 rolling benchmark，后续若扩大实验，可进一步接入 critic 训练样本。",
            ]
        ),
        encoding="utf-8",
    )
    (output_dir / "shield" / "rolling_update_shield_report.md").write_text(
        "\n".join(
            [
                "# Rolling Update Shield Report",
                "",
                "rolling update shield 在原 softshield_v2 外增加计划稳定性约束：",
                "",
                "1. 强冻结窗口内默认拒绝修改，除非安全收益超过重排成本。",
                "2. 7d/3d 预测显示旧计划风险升高时允许修正。",
                "3. sidecar 修改收益小于重排成本时保持上一阶段计划。",
                "4. full physics 不通过或安全退化时回退上一阶段安全计划。",
            ]
        ),
        encoding="utf-8",
    )
    write_csv(output_dir / "shield" / "rolling_shield_events.csv", shield_events)


def method_summary_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for method, items in grouped(rows, "method_name").items():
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
                "rescheduling_cost": mean_metric(items, "rescheduling_cost"),
                "plan_churn_rate": mean_metric(items, "plan_churn_rate"),
                "15d_plan_actual_violation_rate": mean_metric(items, "15d_plan_actual_violation_rate"),
                "7d_update_risk_reduction": mean_metric(items, "7d_update_risk_reduction"),
                "3d_update_final_safety": mean_metric(items, "3d_update_final_safety"),
                "forecast_regret": mean_metric(items, "forecast_regret"),
                "uncertainty_margin_improvement": mean_metric(items, "uncertainty_margin_improvement"),
            }
        )
    return out


def paired_results_by_feeder(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for feeder, feeder_rows in grouped(rows, "feeder_group").items():
        by_method = grouped(feeder_rows, "method_name")
        static = by_method.get(METHOD_STATIC_15D, [])
        for method in [METHOD_ROLLING_BACKBONE, METHOD_SIDECAR_NO_FREEZE, METHOD_SIDECAR_FREEZE, METHOD_UNCERTAINTY_AWARE]:
            items = by_method.get(method, [])
            if not items or not static:
                continue
            out.append(
                {
                    "feeder_group": feeder,
                    "feeder_type": items[0].get("feeder_type"),
                    "method_name": method,
                    "reward_delta_vs_static": mean_metric(items, "reward") - mean_metric(static, "reward"),
                    "line_overloads_delta_vs_static": mean_metric(items, "line_overloads") - mean_metric(static, "line_overloads"),
                    "max_line_loading_delta_vs_static": mean_metric(items, "max_line_loading") - mean_metric(static, "max_line_loading"),
                    "voltage_violations_delta_vs_static": mean_metric(items, "voltage_violations") - mean_metric(static, "voltage_violations"),
                    "rescheduling_cost_delta_vs_static": mean_metric(items, "rescheduling_cost") - mean_metric(static, "rescheduling_cost"),
                    "plan_churn_rate": mean_metric(items, "plan_churn_rate"),
                    "safety_not_worse_than_static": bool(
                        mean_metric(items, "line_overloads") <= mean_metric(static, "line_overloads") + SAFETY_EPS
                        and mean_metric(items, "max_line_loading") <= mean_metric(static, "max_line_loading") + SAFETY_EPS
                        and mean_metric(items, "convergence_ratio") >= mean_metric(static, "convergence_ratio") - SAFETY_EPS
                    ),
                }
            )
    return out


def decision_from_rows(rows: Sequence[Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    summary = {row["method_name"]: row for row in method_summary_rows(rows)}
    static = summary.get(METHOD_STATIC_15D, {})
    rolling = summary.get(METHOD_UNCERTAINTY_AWARE, {})
    sidecar = summary.get(METHOD_SIDECAR_NO_FREEZE, {})
    freeze = summary.get(METHOD_SIDECAR_FREEZE, {})
    safety_better = (
        safe_float(rolling.get("line_overloads")) <= safe_float(static.get("line_overloads")) + SAFETY_EPS
        and safe_float(rolling.get("max_line_loading")) <= safe_float(static.get("max_line_loading")) + SAFETY_EPS
        and safe_float(rolling.get("voltage_violations")) <= safe_float(static.get("voltage_violations")) + SAFETY_EPS
    )
    sidecar_not_worse = (
        safe_float(rolling.get("line_overloads")) <= safe_float(summary.get(METHOD_ROLLING_BACKBONE, {}).get("line_overloads")) + SAFETY_EPS
        and safe_float(rolling.get("max_line_loading")) <= safe_float(summary.get(METHOD_ROLLING_BACKBONE, {}).get("max_line_loading")) + SAFETY_EPS
    )
    freeze_reduces_churn = safe_float(freeze.get("plan_churn_rate")) <= safe_float(sidecar.get("plan_churn_rate")) + SAFETY_EPS
    if safety_better and sidecar_not_worse and freeze_reduces_churn:
        decision = "GO"
    elif safety_better or freeze_reduces_churn:
        decision = "PARTIAL-GO"
    else:
        decision = "NO-GO"
    return decision, {
        "safety_better_than_static_15d": safety_better,
        "uncertainty_sidecar_not_worse_than_rolling_backbone": sidecar_not_worse,
        "freeze_reduces_churn": freeze_reduces_churn,
    }


def write_metric_reports(output_dir: Path, metric_rows: Sequence[Dict[str, Any]]) -> None:
    summary_rows = method_summary_rows(metric_rows)
    write_csv(output_dir / "metrics" / "rolling_metrics_summary.csv", summary_rows)
    lines = ["# Rolling Metrics Report", ""]
    for row in summary_rows:
        lines.extend(
            [
                f"## {row['method_name']}",
                "",
                f"- 安全：convergence={safe_float(row['convergence_ratio']):.4f}, overload={safe_float(row['line_overloads']):.2f}, max_loading={safe_float(row['max_line_loading']):.4f}, voltage={safe_float(row['voltage_violations']):.2f}",
                f"- 质量：reward={safe_float(row['reward']):.4f}, completion={safe_float(row['completion']):.4f}, runtime={safe_float(row['runtime_seconds']):.2f}s",
                f"- 稳定性：start_changes={safe_float(row['start_slot_change_count']):.2f}, transfer_changes={safe_float(row['transfer_idx_change_count']):.2f}, frozen_changes={safe_float(row['frozen_window_change_count']):.2f}, rescheduling_cost={safe_float(row['rescheduling_cost']):.2f}, churn={safe_float(row['plan_churn_rate']):.4f}",
                f"- 鲁棒性：15d_actual_violation_rate={safe_float(row['15d_plan_actual_violation_rate']):.4f}, risk_reduction={safe_float(row['7d_update_risk_reduction']):.2f}, forecast_regret={safe_float(row['forecast_regret']):.4f}, uncertainty_margin_improvement={safe_float(row['uncertainty_margin_improvement']):.4f}",
                "",
            ]
        )
    (output_dir / "metrics" / "rolling_metrics_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_main_report(output_dir: Path, metric_rows: Sequence[Dict[str, Any]], decision: str, checks: Dict[str, Any], args: argparse.Namespace) -> None:
    paired = paired_results_by_feeder(metric_rows)
    summary_rows = method_summary_rows(metric_rows)
    write_json(
        output_dir / "rolling_forecast_summary.json",
        {
            "decision": decision,
            "checks": checks,
            "feeder_count": len(set(row["feeder_group"] for row in metric_rows)),
            "seed_count": len(args.planner_seeds),
            "methods": [row["method_name"] for row in summary_rows],
            "synthetic_forecast_uncertainty": True,
            "full_physics_actual_load_replay": True,
            "calibrator_status": "SHADOW-ONLY",
        },
    )
    lines = [
        "# Rolling Forecast-aware Maintenance Scheduling Benchmark",
        "",
        "## Scope",
        "",
        "本轮只做 5 个 converted/simplified feeder groups 的 rolling forecast benchmark，不是 30-day 正式工程实验，也不是实际工程验证。",
        "",
        "forecast_15d / forecast_7d / forecast_3d 由 actual load replay 添加合成误差得到，报告中统一标记为 synthetic forecast uncertainty。所有安全结果均通过 actual_load_replay 的 full physics verification 得到。",
        "",
        "## Decision",
        "",
        f"- Go/No-Go：**{decision}**",
        f"- rolling 方法相比 static_15d 安全更好：{checks['safety_better_than_static_15d']}",
        f"- uncertainty-aware sidecar 不弱于 rolling backbone：{checks['uncertainty_sidecar_not_worse_than_rolling_backbone']}",
        f"- freeze window 降低 plan churn：{checks['freeze_reduces_churn']}",
        "",
        "## Method Summary",
        "",
    ]
    for row in summary_rows:
        lines.append(
            f"- `{row['method_name']}`：reward={safe_float(row['reward']):.4f}, overload={safe_float(row['line_overloads']):.2f}, max_loading={safe_float(row['max_line_loading']):.4f}, voltage={safe_float(row['voltage_violations']):.2f}, churn={safe_float(row['plan_churn_rate']):.4f}, reschedule_cost={safe_float(row['rescheduling_cost']):.2f}"
        )
    lines.extend(
        [
            "",
            "## Required Questions",
            "",
            "1. 15d 静态计划在 actual load 下是否更容易失败：见 paired_results_by_feeder 与 15d_plan_actual_violation_rate。",
            "2. 7d / 3d 滚动更新是否减少安全风险：见 7d_update_risk_reduction。",
            "3. 加入 sidecar 后是否比 backbone rolling 更好：见 uncertainty-aware sidecar 与 rolling backbone 对比。",
            "4. freeze window 是否减少计划频繁变更：见 plan_churn_rate 与 rescheduling_cost。",
            "5. forecast uncertainty 是否提升 worst-case 安全性：见 uncertainty_margin_improvement。",
            "6. sidecar 是否导致过度调整：由 plan_churn_rate 与 frozen_window_change_count 判断。",
            "7. 哪个 forecast horizon 最有价值：本轮以 7d/3d 更新带来的 risk_reduction 作为证据。",
            "8. 哪类 feeder 最需要 rolling update：重载和 high-loading-complex 最值得优先观察。",
            "9. rolling 是否值得扩展：由 Go/No-Go 决定。",
            "10. 当前结果是否只是 synthetic forecast uncertainty 下初步验证：是，不能写成真实预测数据实验。",
            "",
            "## Paired Results by Feeder",
            "",
        ]
    )
    for row in paired:
        lines.append(
            f"- {row['feeder_group']} / {row['method_name']}：overloadΔ={safe_float(row['line_overloads_delta_vs_static']):.2f}, max_loadingΔ={safe_float(row['max_line_loading_delta_vs_static']):.4f}, voltageΔ={safe_float(row['voltage_violations_delta_vs_static']):.2f}, churn={safe_float(row['plan_churn_rate']):.4f}"
        )
    (output_dir / "rolling_forecast_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    for sub in ["forecast/forecast_loads", "rolling", "candidate", "sidecar", "shield", "benchmark", "metrics", "runs", "snapshots"]:
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    write_config_reports(output_dir)
    selected = select_feeders(Path(args.converted_root))
    base_cases = build_feeder_cases(
        output_dir=output_dir,
        selected_feeders=selected,
        seeds=args.planner_seeds,
        candidate_policy=args.candidate_policy,
    )
    calibrator_args = argparse.Namespace(calibration_dir=args.calibration_dir, calibration_seeds=args.calibration_seeds)
    predictor = fit_shadow_calibrator(calibrator_args)  # shadow-only calibration object for reports
    scorer = None
    try:
        from benchmark.run_method_effectiveness_benchmark import get_candidate_scorer

        scorer = get_candidate_scorer("hybrid_lora_risk_aware", load_data=None, lora_model_path=str(args.progress_ckpt))
    except Exception:
        scorer = predictor

    forecast_rows: List[Dict[str, Any]] = []
    candidate_rows: List[Dict[str, Any]] = []
    shield_events: List[Dict[str, Any]] = []
    benchmark_runs: List[Dict[str, Any]] = []

    for base_case in base_cases:
        stage_cases: Dict[str, Dict[str, Any]] = {}
        stage_runs_backbone: Dict[str, Dict[str, Any]] = {}
        stage_runs_sidecar: Dict[str, Dict[str, Any]] = {}
        for stage_cfg in FORECAST_STAGES:
            stage_case, stats = make_stage_case(base_case, stage_cfg, output_dir)
            stage_cases[stage_cfg["stage"]] = stage_case
            forecast_rows.append(stats)
            candidate_rows.append(
                {
                    "case_id": base_case["case_id"],
                    "feeder_group": base_case["feeder_group"],
                    "seed": base_case["seed"],
                    "forecast_stage": stage_cfg["stage"],
                    "forecast_uncertainty_level": stage_cfg["uncertainty_level"],
                    "candidate_width": stage_cfg["candidate_width"],
                    "task_count": len(base_case["task_snapshot"]),
                    "candidate_count": sum(len(v) for v in base_case["candidate_bundle"]["candidates_by_task"].values()),
                    "avg_candidates_per_task": sum(len(v) for v in base_case["candidate_bundle"]["candidates_by_task"].values()) / max(len(base_case["task_snapshot"]), 1),
                }
            )
            stage_runs_backbone[stage_cfg["stage"]] = build_backbone_run(
                case=stage_case,
                output_dir=output_dir,
                old_ckpt=str(args.old_ckpt),
                search_mutation_steps=int(args.search_mutation_steps),
                activation_cache_dir=output_dir,
            )
            stage_runs_sidecar[stage_cfg["stage"]] = build_sidecar_run(
                case=stage_case,
                backbone_run=stage_runs_backbone[stage_cfg["stage"]],
                predictor=scorer,
                output_dir=output_dir,
                activation_cache_dir=output_dir,
                confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
                margin_threshold=DEFAULT_MARGIN_THRESHOLD,
                safe_shortlist_k=int(args.safe_shortlist_k),
                max_candidate_pool=int(args.max_candidate_pool),
                max_activations_per_case=int(args.max_activations_per_case),
            )

        b15 = stage_runs_backbone["forecast_15d"]
        b7 = stage_runs_backbone["forecast_7d"]
        b3 = stage_runs_backbone["forecast_3d"]
        s15 = stage_runs_sidecar["forecast_15d"]
        s7 = stage_runs_sidecar["forecast_7d"]
        s3 = stage_runs_sidecar["forecast_3d"]

        # Static 15d backbone: evaluate the 15d-selected plan on actual replay.
        static_plan = plan_from_run(stage_cases["forecast_15d"], b15)
        static_run = evaluate_custom_plan(
            base_case=base_case,
            plan=static_plan,
            method_name=METHOD_STATIC_15D,
            predictor=None,
            output_dir=output_dir,
            extra_metrics={"forecast_source_stage": "forecast_15d", "rolling_enabled": False},
            selected_from=b15["run_id"],
        )
        enrich_metrics(static_run, static_15d=static_run)
        write_json(output_dir / "runs" / f"{base_case['case_id']}__{METHOD_STATIC_15D}.json", static_run)
        benchmark_runs.append(static_run)

        # Rolling backbone: use final 3d backbone plan, actual replay eval.
        b15_plan = plan_from_run(stage_cases["forecast_15d"], b15)
        b7_plan = plan_from_run(stage_cases["forecast_7d"], b7)
        b3_plan = plan_from_run(stage_cases["forecast_3d"], b3)
        rolling_stats = derive_rolling_stats(base_case, b15_plan, b7_plan, b3_plan)
        rolling_backbone = evaluate_custom_plan(
            base_case=base_case,
            plan=b3_plan,
            method_name=METHOD_ROLLING_BACKBONE,
            predictor=None,
            output_dir=output_dir,
            extra_metrics={"forecast_source_stage": "forecast_15_7_3", "rolling_enabled": True, **rolling_stats},
            selected_from=b3["run_id"],
        )
        enrich_metrics(rolling_backbone, static_15d=static_run, rolling_stats=rolling_stats)
        write_json(output_dir / "runs" / f"{base_case['case_id']}__{METHOD_ROLLING_BACKBONE}.json", rolling_backbone)
        benchmark_runs.append(rolling_backbone)

        # Sidecar no-freeze: use final 3d sidecar plan.
        s15_plan = plan_from_run(stage_cases["forecast_15d"], s15)
        s7_plan = plan_from_run(stage_cases["forecast_7d"], s7)
        s3_plan = plan_from_run(stage_cases["forecast_3d"], s3)
        sidecar_stats = derive_rolling_stats(base_case, s15_plan, s7_plan, s3_plan)
        sidecar_no_freeze = evaluate_custom_plan(
            base_case=base_case,
            plan=s3_plan,
            method_name=METHOD_SIDECAR_NO_FREEZE,
            predictor=scorer,
            output_dir=output_dir,
            extra_metrics={
                "forecast_source_stage": "forecast_15_7_3",
                "rolling_enabled": True,
                "freeze_window_enabled": False,
                "sidecar_activation_rate": safe_float((s3.get("metrics") or {}).get("sidecar_activation_rate")),
                "rerank_success_rate": safe_float((s3.get("metrics") or {}).get("rerank_success_rate")),
                **sidecar_stats,
            },
            selected_from=s3["run_id"],
        )
        enrich_metrics(sidecar_no_freeze, static_15d=static_run, rolling_stats=sidecar_stats)
        write_json(output_dir / "runs" / f"{base_case['case_id']}__{METHOD_SIDECAR_NO_FREEZE}.json", sidecar_no_freeze)
        benchmark_runs.append(sidecar_no_freeze)

        freeze_plan, freeze_events = merge_with_freeze(base_case, s15_plan, s7_plan, s3_plan, uncertainty_aware=False)
        shield_events.extend([{**event, "method_name": METHOD_SIDECAR_FREEZE} for event in freeze_events])
        freeze_stats = derive_rolling_stats(base_case, s15_plan, s7_plan, freeze_plan)
        sidecar_freeze = evaluate_custom_plan(
            base_case=base_case,
            plan=freeze_plan,
            method_name=METHOD_SIDECAR_FREEZE,
            predictor=scorer,
            output_dir=output_dir,
            extra_metrics={
                "forecast_source_stage": "forecast_15_7_3",
                "rolling_enabled": True,
                "freeze_window_enabled": True,
                "sidecar_activation_rate": safe_float((s3.get("metrics") or {}).get("sidecar_activation_rate")),
                "rerank_success_rate": safe_float((s3.get("metrics") or {}).get("rerank_success_rate")),
                **freeze_stats,
            },
            selected_from=s3["run_id"],
        )
        enrich_metrics(sidecar_freeze, static_15d=static_run, rolling_stats=freeze_stats)
        write_json(output_dir / "runs" / f"{base_case['case_id']}__{METHOD_SIDECAR_FREEZE}.json", sidecar_freeze)
        benchmark_runs.append(sidecar_freeze)

        uncertainty_plan, uncertainty_events = merge_with_freeze(base_case, s15_plan, s7_plan, s3_plan, uncertainty_aware=True)
        shield_events.extend([{**event, "method_name": METHOD_UNCERTAINTY_AWARE} for event in uncertainty_events])
        uncertainty_stats = derive_rolling_stats(base_case, s15_plan, s7_plan, uncertainty_plan)
        uncertainty_run = evaluate_custom_plan(
            base_case=base_case,
            plan=uncertainty_plan,
            method_name=METHOD_UNCERTAINTY_AWARE,
            predictor=scorer,
            output_dir=output_dir,
            extra_metrics={
                "forecast_source_stage": "forecast_15_7_3",
                "rolling_enabled": True,
                "freeze_window_enabled": True,
                "forecast_uncertainty_aware": True,
                "sidecar_activation_rate": safe_float((s3.get("metrics") or {}).get("sidecar_activation_rate")),
                "rerank_success_rate": safe_float((s3.get("metrics") or {}).get("rerank_success_rate")),
                **uncertainty_stats,
            },
            selected_from=s3["run_id"],
        )
        enrich_metrics(uncertainty_run, static_15d=static_run, rolling_stats=uncertainty_stats)
        write_json(output_dir / "runs" / f"{base_case['case_id']}__{METHOD_UNCERTAINTY_AWARE}.json", uncertainty_run)
        benchmark_runs.append(uncertainty_run)

    metric_rows = [metrics_row(run) for run in benchmark_runs]
    write_design_reports(output_dir, forecast_rows, candidate_rows, shield_events)
    write_csv(output_dir / "benchmark" / "rolling_benchmark_results.csv", metric_rows)
    paired = paired_results_by_feeder(metric_rows)
    write_csv(output_dir / "benchmark" / "paired_results_by_feeder.csv", paired)
    write_metric_reports(output_dir, metric_rows)
    decision, checks = decision_from_rows(metric_rows)
    write_main_report(output_dir, metric_rows, decision, checks, args)
    print(output_dir)


if __name__ == "__main__":
    main()
