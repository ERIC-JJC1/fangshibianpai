#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared prompt/context utilities for the maintenance risk critic."""

from __future__ import annotations

import math
import statistics
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from task_definition import calendar_slot_to_datetime_label


MAX_STRUCTURED_SWITCH_IDS = 4
MAX_STRUCTURED_TIE_IDS = 4
VALIDATOR_REASON_VOCAB = [
    "non_positive_duration",
    "negative_start_slot",
    "out_of_eval_window",
    "invalid_transfer_idx",
    "missing_switch_id",
    "invalid_switch_id",
    "switch_not_in_network",
    "contradictory_switch_state",
    "schedule_overlap",
]
CRITIC_V2_RISK_WEIGHTS = {
    "convergence_risk": 0.44,
    "voltage_risk": 0.24,
    "overload_risk": 0.24,
    "schedule_conflict_risk": 0.08,
}


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _profile_total(profiles: Sequence[Sequence[Any]], slot: int) -> float:
    total = 0.0
    for profile in profiles:
        if slot < len(profile):
            total += _safe_float(profile[slot])
    return total


def _profile_stats(profiles: Sequence[Sequence[Any]]) -> Tuple[float, float]:
    if not profiles or not profiles[0]:
        return 0.0, 0.0
    totals = []
    for slot in range(len(profiles[0])):
        totals.append(_profile_total(profiles, slot))
    if not totals:
        return 0.0, 0.0
    mean_total = sum(totals) / len(totals)
    return float(mean_total), float(max(totals))


def summarize_slot_load_pv(
    load_data: Optional[Dict[str, Any]],
    slot: int,
) -> Dict[str, Any]:
    slot = max(int(slot), 0)
    load_data = load_data or {}
    p_profiles = load_data.get("p_active_profiles") or []
    pv_profiles = load_data.get("pv_output_profiles") or load_data.get("pv_output") or []

    load_source = "approx_hour_shape"
    pv_source = "approx_hour_shape"
    total_load_kw = 0.0
    total_pv_kw = 0.0
    mean_load_kw = 0.0
    peak_load_kw = 0.0
    max_pv_kw = 0.0

    if p_profiles and isinstance(p_profiles, list) and p_profiles[0]:
        slot_idx = slot % len(p_profiles[0])
        total_load_kw = _profile_total(p_profiles, slot_idx)
        mean_load_kw, peak_load_kw = _profile_stats(p_profiles)
        load_source = "real_profile"
    else:
        # 13-slot daytime proxy shape aligned with current environment.
        shape = [0.75, 0.82, 0.9, 0.98, 1.0, 1.0, 0.97, 0.93, 0.95, 1.0, 1.05, 1.1, 1.0]
        peak_values = load_data.get("p_active_peak") or load_data.get("p_active_mean") or []
        base_total = sum(_safe_float(value) for value in peak_values)
        shape_idx = min(slot % len(shape), len(shape) - 1)
        peak_load_kw = base_total
        mean_load_kw = base_total * 0.92 if base_total > 0 else 0.0
        total_load_kw = base_total * shape[shape_idx]

    if pv_profiles and isinstance(pv_profiles, list) and pv_profiles[0]:
        slot_idx = slot % len(pv_profiles[0])
        total_pv_kw = _profile_total(pv_profiles, slot_idx)
        _, max_pv_kw = _profile_stats(pv_profiles)
        pv_source = "real_profile"
    else:
        pv_shape = [0.0, 0.05, 0.12, 0.3, 0.55, 0.8, 0.95, 1.0, 0.9, 0.65, 0.35, 0.1, 0.0]
        base_pv = sum(_safe_float(value) for value in (load_data.get("pv_output_peak") or []))
        max_pv_kw = base_pv
        total_pv_kw = base_pv * pv_shape[min(slot % len(pv_shape), len(pv_shape) - 1)]

    load_ratio = total_load_kw / mean_load_kw if mean_load_kw > 0 else 1.0
    pv_ratio = total_pv_kw / max_pv_kw if max_pv_kw > 0 else 0.0
    return {
        "slot": slot,
        "total_load_kw": float(total_load_kw),
        "mean_load_kw": float(mean_load_kw),
        "peak_load_kw": float(peak_load_kw),
        "load_ratio": float(max(0.0, min(load_ratio, 3.0))),
        "total_pv_kw": float(total_pv_kw),
        "max_pv_kw": float(max_pv_kw),
        "pv_ratio": float(max(0.0, min(pv_ratio, 2.0))),
        "load_source": load_source,
        "pv_source": pv_source,
    }


def summarize_transfer_option(task: Dict[str, Any], transfer_idx: int) -> Dict[str, Any]:
    transfer_options = task.get("transfer_options") or []
    if 0 <= int(transfer_idx) < len(transfer_options):
        selected = transfer_options[int(transfer_idx)] or {}
    else:
        selected = {}
    switch_ops = selected.get("switch_ops") or []
    transfer_feeders = selected.get("transfer_feeders") or []
    transfer_lines = selected.get("transfer_lines") or []
    return {
        "transfer_idx": int(max(transfer_idx, 0)),
        "is_default_transfer": bool(int(transfer_idx) == 0),
        "switch_op_count": int(len(switch_ops)),
        "transfer_feeder_count": int(len(transfer_feeders)),
        "transfer_line_count": int(len(transfer_lines)),
        "transfer_feeders": [str(item) for item in transfer_feeders[:4]],
        "transfer_lines": [str(item) for item in transfer_lines[:4]],
        "switch_ids": [int(op.get("switch_id", -1)) for op in switch_ops[:6] if "switch_id" in op],
        "transfer_desc": str(selected.get("desc", "default_transfer")),
    }


def summarize_schedule_conflicts(
    task: Dict[str, Any],
    start_slot: int,
    duration_h: int,
    scheduled_tasks: Optional[Sequence[Dict[str, Any]]] = None,
    overlap_intervals: Optional[Sequence[Tuple[int, int]]] = None,
) -> Dict[str, Any]:
    scheduled_tasks = scheduled_tasks or []
    overlap_intervals = overlap_intervals or []
    feeder_id = task.get("feeder_id")
    region_id = task.get("region_id")

    overlap_count = 0
    same_feeder_overlap_count = 0
    same_region_overlap_count = 0
    active_count = 0

    def _overlap(other_start: int, other_duration: int) -> bool:
        return start_slot < other_start + other_duration and start_slot + duration_h > other_start

    for other_start, other_duration in overlap_intervals:
        if _overlap(int(other_start), int(other_duration)):
            overlap_count += 1

    for item in scheduled_tasks:
        other_start = int(item.get("start_slot", item.get("assigned_time_idx", -1)))
        other_duration = int(item.get("duration_h", item.get("duration", 0)))
        if other_start < 0 or other_duration <= 0:
            continue
        active_count += 1
        if _overlap(other_start, other_duration):
            overlap_count += 1
            if feeder_id is not None and item.get("feeder_id") == feeder_id:
                same_feeder_overlap_count += 1
            if region_id is not None and item.get("region_id") == region_id:
                same_region_overlap_count += 1

    return {
        "scheduled_task_count": int(active_count),
        "overlap_count": int(overlap_count),
        "same_feeder_overlap_count": int(same_feeder_overlap_count),
        "same_region_overlap_count": int(same_region_overlap_count),
    }


def summarize_last_risk(last_risk_summary: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    summary = last_risk_summary or {}
    total_slots = max(int(summary.get("total_slots", 0)), 1)
    successful_slots = int(summary.get("successful_slots", 0))
    return {
        "available": bool(summary),
        "convergence_ratio": float(successful_slots / total_slots) if summary else 0.0,
        "avg_voltage_deviation": float(summary.get("avg_voltage_deviation", 0.0)),
        "voltage_violations": int(summary.get("total_voltage_violations", 0)),
        "line_overloads": int(summary.get("total_line_overloads", 0)),
        "max_line_loading": float(summary.get("max_line_loading", 0.0)),
        "used_non_default_transfer": bool(summary.get("used_non_default_transfer", False)),
    }


def _count_affected_items(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, (list, tuple, set)):
        return int(len(value))
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return 0
        if stripped.startswith("[") and stripped.endswith("]"):
            stripped = stripped[1:-1]
        return int(len([item for item in stripped.split(",") if item.strip()]))
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _extract_numeric_ids(values: Sequence[Any], limit: int) -> List[int]:
    results: List[int] = []
    for value in values or []:
        try:
            numeric = int(value)
        except (TypeError, ValueError):
            continue
        results.append(numeric)
        if len(results) >= limit:
            break
    return results


def _normalize_id_list(values: Sequence[int], limit: int, scale: float) -> List[float]:
    padded = list(values[:limit])
    while len(padded) < limit:
        padded.append(0)
    return [max(0.0, min(float(value) / scale, 1.0)) for value in padded]


def summarize_structured_local_features(
    task: Dict[str, Any],
    context: Dict[str, Any],
    validator_ok: bool = True,
    validator_reasons: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    load = context["load"]
    transfer = context["transfer"]
    schedule = context["schedule"]
    last_risk = context["last_risk"]
    task_meta = context["task"]

    candidate_switch_ids = _extract_numeric_ids(transfer.get("switch_ids") or [], MAX_STRUCTURED_SWITCH_IDS)
    candidate_tie_ids = _extract_numeric_ids(transfer.get("transfer_lines") or [], MAX_STRUCTURED_TIE_IDS)
    affected_bus_count = _count_affected_items(task.get("affected_buses"))
    affected_task_count = int(schedule.get("scheduled_task_count", 0))
    priority = int(task_meta.get("priority", 0))
    affected_important_load_count = max(
        int(task.get("important_load_count", 0)),
        affected_bus_count if priority == 1 else 0,
    )
    overlap_count = int(schedule.get("overlap_count", 0))
    switch_op_count = int(transfer.get("switch_op_count", 0))
    transfer_feeder_count = int(transfer.get("transfer_feeder_count", 0))
    load_ratio = _safe_float(load.get("load_ratio"), 1.0)
    last_convergence = _safe_float(last_risk.get("convergence_ratio"), 1.0)
    last_voltage_dev = _safe_float(last_risk.get("avg_voltage_deviation"), 0.0)
    last_max_loading = _safe_float(last_risk.get("max_line_loading"), 0.0)

    local_min_voltage_proxy = 1.0
    local_min_voltage_proxy -= 0.055 * max(load_ratio - 1.0, 0.0)
    local_min_voltage_proxy -= 0.010 * min(overlap_count, 4)
    local_min_voltage_proxy -= 0.004 * min(switch_op_count, 4)
    local_min_voltage_proxy += 0.008 * min(transfer_feeder_count, 2)
    local_min_voltage_proxy = max(0.85, min(local_min_voltage_proxy, 1.05))

    local_max_loading_proxy = last_max_loading
    if local_max_loading_proxy <= 0:
        local_max_loading_proxy = 70.0 + 35.0 * max(load_ratio - 1.0, 0.0)
    local_max_loading_proxy += 18.0 * max(load_ratio - 1.0, 0.0)
    local_max_loading_proxy += 6.0 * min(switch_op_count, 4)
    local_max_loading_proxy += 5.0 * min(overlap_count, 4)
    local_max_loading_proxy -= 4.0 * min(transfer_feeder_count, 2)
    local_max_loading_proxy = max(0.0, min(local_max_loading_proxy, 200.0))

    precheck_convergence_proxy = last_convergence
    precheck_convergence_proxy -= 0.18 * max(load_ratio - 1.0, 0.0)
    precheck_convergence_proxy -= 0.06 * min(overlap_count, 4)
    precheck_convergence_proxy -= 0.04 * min(switch_op_count, 4)
    precheck_convergence_proxy += 0.05 * min(transfer_feeder_count, 2)
    precheck_convergence_proxy = max(0.0, min(precheck_convergence_proxy, 1.0))

    validator_reasons = [str(reason) for reason in (validator_reasons or [])]
    validator_flags = {reason: False for reason in VALIDATOR_REASON_VOCAB}
    for reason in validator_reasons:
        if reason in validator_flags:
            validator_flags[reason] = True

    delta_features_before_after = {
        "delta_load_ratio_vs_nominal": float(load_ratio - 1.0),
        "delta_max_loading_proxy_vs_last": float(local_max_loading_proxy - last_max_loading),
        "delta_voltage_proxy_vs_last": float(local_min_voltage_proxy - (1.0 - last_voltage_dev)),
        "delta_convergence_proxy_vs_last": float(precheck_convergence_proxy - last_convergence),
    }

    numeric_vector = [
        max(0.0, min(float(context["calendar_slot"]) / 390.0, 1.0)),
        *(_normalize_id_list(candidate_switch_ids, MAX_STRUCTURED_SWITCH_IDS, 1000.0)),
        *(_normalize_id_list(candidate_tie_ids, MAX_STRUCTURED_TIE_IDS, 1000.0)),
        max(0.0, min(float(affected_task_count) / 20.0, 1.0)),
        max(0.0, min(float(affected_important_load_count) / 20.0, 1.0)),
        max(0.0, min((local_min_voltage_proxy - 0.85) / 0.20, 1.0)),
        max(0.0, min(local_max_loading_proxy / 200.0, 1.0)),
        max(0.0, min(float(overlap_count) / 10.0, 1.0)),
        1.0 if validator_ok else 0.0,
        *(1.0 if validator_flags[reason] else 0.0 for reason in VALIDATOR_REASON_VOCAB),
        precheck_convergence_proxy,
        max(-1.0, min(delta_features_before_after["delta_load_ratio_vs_nominal"], 1.0)),
        max(-1.0, min(delta_features_before_after["delta_max_loading_proxy_vs_last"] / 100.0, 1.0)),
        max(-1.0, min(delta_features_before_after["delta_voltage_proxy_vs_last"] / 0.15, 1.0)),
        max(-1.0, min(delta_features_before_after["delta_convergence_proxy_vs_last"], 1.0)),
    ]

    return {
        "calendar_slot": int(context["calendar_slot"]),
        "candidate_switch_ids": candidate_switch_ids,
        "candidate_tie_ids": candidate_tie_ids,
        "affected_task_count": affected_task_count,
        "affected_important_load_count": int(affected_important_load_count),
        "local_min_voltage_proxy": float(local_min_voltage_proxy),
        "local_max_loading_proxy": float(local_max_loading_proxy),
        "partial_schedule_conflict_count": overlap_count,
        "static_validator_flags": validator_flags,
        "validator_reject_reason": validator_reasons,
        "precheck_convergence_proxy": float(precheck_convergence_proxy),
        "local_delta_features_before_after": delta_features_before_after,
        "numeric_vector": [float(value) for value in numeric_vector],
        "feature_version": "structured_local_physics_v1",
    }


def structured_numeric_dim() -> int:
    return 1 + MAX_STRUCTURED_SWITCH_IDS + MAX_STRUCTURED_TIE_IDS + 1 + 1 + 1 + 1 + 1 + 1 + len(VALIDATOR_REASON_VOCAB) + 1 + 4


def build_risk_context(
    task: Dict[str, Any],
    time_slot: int,
    transfer_option: int,
    load_data: Optional[Dict[str, Any]] = None,
    planning_start_date: Optional[str] = None,
    scheduled_tasks: Optional[Sequence[Dict[str, Any]]] = None,
    overlap_intervals: Optional[Sequence[Tuple[int, int]]] = None,
    last_risk_summary: Optional[Dict[str, Any]] = None,
    validator_ok: bool = True,
    validator_reasons: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    start_slot = int(max(time_slot, 0))
    duration_h = int(task.get("duration_h", task.get("duration", 4)))
    load_summary = summarize_slot_load_pv(load_data, start_slot)
    transfer_summary = summarize_transfer_option(task, int(transfer_option))
    schedule_summary = summarize_schedule_conflicts(
        task=task,
        start_slot=start_slot,
        duration_h=duration_h,
        scheduled_tasks=scheduled_tasks,
        overlap_intervals=overlap_intervals,
    )
    last_summary = summarize_last_risk(last_risk_summary)
    element_id = task.get("node_id") or task.get("line_id") or task.get("switch_id") or task.get("element_id")
    context = {
        "calendar_slot": start_slot,
        "calendar_label": calendar_slot_to_datetime_label(start_slot, planning_start_date=planning_start_date),
        "task": {
            "task_id": int(task.get("task_id", -1)),
            "task_type": str(task.get("task_type", "unknown")),
            "element_id": str(element_id),
            "feeder_id": str(task.get("feeder_id", "unknown")),
            "region_id": int(task.get("region_id", -1)),
            "priority": int(task.get("priority", 0)),
            "needs_transfer": bool(task.get("needs_transfer", False)),
            "duration_h": duration_h,
            "affected_bus_count": int(_count_affected_items(task.get("affected_buses"))),
        },
        "load": load_summary,
        "transfer": transfer_summary,
        "schedule": schedule_summary,
        "last_risk": last_summary,
    }
    context["structured"] = summarize_structured_local_features(
        task=task,
        context=context,
        validator_ok=validator_ok,
        validator_reasons=validator_reasons,
    )
    return context


def render_risk_prompt(context: Dict[str, Any]) -> str:
    task = context["task"]
    load = context["load"]
    transfer = context["transfer"]
    schedule = context["schedule"]
    last_risk = context["last_risk"]
    return (
        f"PlanCtx:Slot={context['calendar_slot']},Label={context['calendar_label']} || "
        f"Load:kw={load['total_load_kw']:.1f},ratio={load['load_ratio']:.3f},src={load['load_source']} || "
        f"PV:kw={load['total_pv_kw']:.1f},ratio={load['pv_ratio']:.3f},src={load['pv_source']} || "
        f"Task:T{task['task_id']},Type={task['task_type']},Elem={task['element_id']},"
        f"Fdr={task['feeder_id']},Reg={task['region_id']},Pri={task['priority']},Dur={task['duration_h']} || "
        f"Transfer:idx={transfer['transfer_idx']},default={int(transfer['is_default_transfer'])},"
        f"sw={transfer['switch_op_count']},fdr={transfer['transfer_feeder_count']},line={transfer['transfer_line_count']} || "
        f"Sched:assigned={schedule['scheduled_task_count']},overlap={schedule['overlap_count']},"
        f"sameFdr={schedule['same_feeder_overlap_count']},sameReg={schedule['same_region_overlap_count']} || "
        f"LastRisk:avail={int(last_risk['available'])},conv={last_risk['convergence_ratio']:.3f},"
        f"vdev={last_risk['avg_voltage_deviation']:.4f},vv={last_risk['voltage_violations']},"
        f"over={last_risk['line_overloads']},maxload={last_risk['max_line_loading']:.1f}"
    )


def sigmoid_clip(value: float) -> float:
    value = max(min(float(value), 12.0), -12.0)
    return 1.0 / (1.0 + math.exp(-value))


def compute_risk_assessment(
    context: Dict[str, Any],
    raw_score: float,
    converge_prob: float,
    predicted_voltage: float,
    supports_physics_heads: bool,
) -> Dict[str, Any]:
    load_ratio = _safe_float(context["load"].get("load_ratio"), 1.0)
    overlap_count = int(context["schedule"].get("overlap_count", 0))
    switch_op_count = int(context["transfer"].get("switch_op_count", 0))
    transfer_feeder_count = int(context["transfer"].get("transfer_feeder_count", 0))
    raw_score_signal = math.tanh(_safe_float(raw_score, 0.0))

    converge_prob = max(0.0, min(_safe_float(converge_prob, 0.5), 1.0))
    predicted_voltage = max(0.8, min(_safe_float(predicted_voltage, 1.0), 1.2))
    voltage_deviation = abs(predicted_voltage - 1.0)
    predicted_voltage_risk = max(0.0, min((voltage_deviation - 0.01) / 0.06, 1.0))

    overload_risk = (
        0.44 * max(load_ratio - 1.0, 0.0) / 0.6
        + 0.18 * min(switch_op_count / 4.0, 1.0)
        + 0.12 * min(transfer_feeder_count / 2.0, 1.0)
        + 0.14 * min(overlap_count / 3.0, 1.0)
        + 0.10 * predicted_voltage_risk
        + 0.10 * (1.0 - converge_prob)
        - 0.08 * raw_score_signal
    )
    overload_risk = max(0.0, min(overload_risk, 1.0))

    safety_score = (
        0.55 * converge_prob
        + 0.25 * (1.0 - predicted_voltage_risk)
        + 0.20 * (1.0 - overload_risk)
    )
    if supports_physics_heads:
        safety_score += 0.05 * raw_score_signal
    else:
        safety_score += 0.08 * raw_score_signal
    safety_score = max(0.0, min(safety_score, 1.0))

    severe_risk = bool(
        converge_prob < 0.45
        or predicted_voltage < 0.93
        or predicted_voltage > 1.07
        or overload_risk > 0.85
    )
    confidence = abs(float(safety_score) - 0.5) * 2.0
    progress_heads = {
        "convergence_progress": float(converge_prob),
        "voltage_progress": float(1.0 - predicted_voltage_risk),
        "overload_progress": float(1.0 - overload_risk),
        "schedule_conflict_progress": float(1.0 - min(overlap_count / 3.0, 1.0)),
    }
    return {
        "raw_score": float(raw_score),
        "converge_prob": float(converge_prob),
        "predicted_voltage": float(predicted_voltage),
        "predicted_voltage_risk": float(predicted_voltage_risk),
        "overload_risk": float(overload_risk),
        "safety_score": float(safety_score),
        "severe_risk": severe_risk,
        "supports_physics_heads": bool(supports_physics_heads),
        "critic_role": "calibrated_multihead_progress_critic",
        "progress_head_scores": progress_heads,
        "calibrated_confidence": float(confidence),
        "critic_uncertainty": float(1.0 - confidence),
        "progress_score_semantics": "progress_critic_legacy_heads_v1",
    }


def compute_multihead_risk_assessment(
    context: Dict[str, Any],
    total_head_score: float,
    convergence_risk: float,
    voltage_risk: float,
    overload_risk: float,
    schedule_conflict_risk: float,
) -> Dict[str, Any]:
    total_head_prob = sigmoid_clip(total_head_score)
    convergence_risk = max(0.0, min(_safe_float(convergence_risk, 0.5), 1.0))
    voltage_risk = max(0.0, min(_safe_float(voltage_risk, 0.5), 1.0))
    overload_risk = max(0.0, min(_safe_float(overload_risk, 0.5), 1.0))
    schedule_conflict_risk = max(0.0, min(_safe_float(schedule_conflict_risk, 0.5), 1.0))

    aggregated_safety = (
        CRITIC_V2_RISK_WEIGHTS["convergence_risk"] * (1.0 - convergence_risk)
        + CRITIC_V2_RISK_WEIGHTS["voltage_risk"] * (1.0 - voltage_risk)
        + CRITIC_V2_RISK_WEIGHTS["overload_risk"] * (1.0 - overload_risk)
        + CRITIC_V2_RISK_WEIGHTS["schedule_conflict_risk"] * (1.0 - schedule_conflict_risk)
    )
    safety_score = 0.68 * total_head_prob + 0.32 * aggregated_safety

    weighted_risk_contrib = {
        "convergence_risk": CRITIC_V2_RISK_WEIGHTS["convergence_risk"] * convergence_risk,
        "voltage_risk": CRITIC_V2_RISK_WEIGHTS["voltage_risk"] * voltage_risk,
        "overload_risk": CRITIC_V2_RISK_WEIGHTS["overload_risk"] * overload_risk,
        "schedule_conflict_risk": CRITIC_V2_RISK_WEIGHTS["schedule_conflict_risk"] * schedule_conflict_risk,
    }
    sorted_contrib = sorted(weighted_risk_contrib.values(), reverse=True)
    top_contrib = float(sorted_contrib[0]) if sorted_contrib else 0.0
    second_contrib = float(sorted_contrib[1]) if len(sorted_contrib) > 1 else 0.0
    agreement_score = 1.0 - min(1.0, abs(total_head_prob - aggregated_safety) / 0.30)
    decisiveness_score = max(abs(total_head_prob - 0.5) * 2.0, abs(aggregated_safety - 0.5) * 2.0)
    physical_risk_max = max(convergence_risk, voltage_risk, overload_risk)
    severity_score = max(0.0, min((physical_risk_max - 0.45) / 0.35, 1.0))
    dominance_score = max(0.0, min((top_contrib - second_contrib + 0.01) / 0.10, 1.0))
    confidence = agreement_score * max(decisiveness_score, severity_score) * (0.75 + 0.25 * dominance_score)
    confidence = max(0.0, min(confidence, 1.0))

    risk_heads = {
        "convergence_risk": float(convergence_risk),
        "voltage_risk": float(voltage_risk),
        "overload_risk": float(overload_risk),
        "schedule_conflict_risk": float(schedule_conflict_risk),
        "total_head_prob": float(total_head_prob),
    }
    progress_heads = {
        "convergence_progress": float(1.0 - convergence_risk),
        "voltage_progress": float(1.0 - voltage_risk),
        "overload_progress": float(1.0 - overload_risk),
        "schedule_conflict_progress": float(1.0 - schedule_conflict_risk),
        "total_progress_prob": float(total_head_prob),
    }
    top_reason = max(weighted_risk_contrib.items(), key=lambda item: item[1])[0]
    severe_risk = bool(
        convergence_risk > 0.55
        or voltage_risk > 0.70
        or overload_risk > 0.75
        or schedule_conflict_risk > 0.70
    )
    return {
        "raw_score": float(total_head_score),
        "safety_score": float(max(0.0, min(safety_score, 1.0))),
        "converge_prob": float(1.0 - convergence_risk),
        "predicted_voltage_risk": float(voltage_risk),
        "overload_risk": float(overload_risk),
        "schedule_conflict_risk": float(schedule_conflict_risk),
        "critic_confidence": float(confidence),
        "critic_reason_top1": top_reason,
        "critic_head_scores": risk_heads,
        "progress_head_scores": progress_heads,
        "physical_risk_max": float(physical_risk_max),
        "weighted_risk_contrib": weighted_risk_contrib,
        "severe_risk": severe_risk,
        "supports_physics_heads": True,
        "critic_role": "calibrated_multihead_progress_critic",
        "calibrated_confidence": float(confidence),
        "critic_uncertainty": float(1.0 - confidence),
        "progress_score_semantics": "calibrated_multihead_progress_critic_v1",
        "score_semantics": "critic_v2_multitask",
    }
