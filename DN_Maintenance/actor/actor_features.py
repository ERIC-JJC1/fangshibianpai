from __future__ import annotations

from typing import Any, Dict, List, Optional

try:
    from DN_Maintenance.utils.llm_context import build_risk_context
except ImportError:  # pragma: no cover - fallback for direct script execution
    from utils.llm_context import build_risk_context


TASK_TYPE_CODES = {
    "node": 0.25,
    "line": 0.50,
    "switch": 0.75,
    "unknown": 0.0,
}


def _bounded(value: Any, denominator: float, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        result = default
    if denominator <= 0:
        return 0.0
    return max(0.0, min(result / denominator, 1.0))


def _task_type_code(task_type: Any) -> float:
    return float(TASK_TYPE_CODES.get(str(task_type or "unknown").lower(), TASK_TYPE_CODES["unknown"]))


def actor_input_field_table() -> List[Dict[str, str]]:
    return [
        {"field": "task_id_norm", "role": "task identity", "source": "task.task_id"},
        {"field": "task_type_code", "role": "task type", "source": "task.task_type"},
        {"field": "priority_norm", "role": "task priority", "source": "task.priority"},
        {"field": "region_norm", "role": "local area", "source": "task.region_id"},
        {"field": "start_slot_norm", "role": "candidate start", "source": "candidate.start_slot"},
        {"field": "start_offset_norm", "role": "candidate timing delta", "source": "candidate.start_slot - anchor_slot"},
        {"field": "duration_norm_fixed", "role": "fixed task parameter", "source": "task.duration_h"},
        {"field": "transfer_idx_norm", "role": "predefined operating mode", "source": "candidate.transfer_idx"},
        {"field": "is_skip", "role": "skip action marker", "source": "candidate.is_skip"},
        {"field": "scheduled_task_count_norm", "role": "partial schedule context", "source": "schedule.scheduled_task_count"},
        {"field": "overlap_count_norm", "role": "resource/conflict summary", "source": "schedule.overlap_count"},
        {"field": "same_feeder_overlap_norm", "role": "resource/conflict summary", "source": "schedule.same_feeder_overlap_count"},
        {"field": "switch_op_count_norm", "role": "local topology summary", "source": "transfer.switch_op_count"},
        {"field": "transfer_feeder_count_norm", "role": "local topology summary", "source": "transfer.transfer_feeder_count"},
        {"field": "local_min_voltage_proxy", "role": "local physical proxy", "source": "structured.local_min_voltage_proxy"},
        {"field": "local_max_loading_proxy", "role": "local physical proxy", "source": "structured.local_max_loading_proxy"},
        {"field": "precheck_convergence_proxy", "role": "local physical proxy", "source": "structured.precheck_convergence_proxy"},
        {"field": "slot_load_score_norm", "role": "load/PV context", "source": "candidate.slot_load_score"},
    ]


def build_actor_feature_payload(
    task: Dict[str, Any],
    candidate: Dict[str, Any],
    eval_total_slots: int,
    planning_start_date: Optional[str],
    load_data: Optional[Dict[str, Any]],
    scheduled_tasks: Optional[List[Dict[str, Any]]],
    overlap_intervals: Optional[List[tuple[int, int]]],
    last_risk_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    context = build_risk_context(
        task=task,
        time_slot=int(candidate.get("start_slot", 0)),
        transfer_option=int(candidate.get("transfer_idx", 0)),
        load_data=load_data,
        planning_start_date=planning_start_date,
        scheduled_tasks=scheduled_tasks or [],
        overlap_intervals=overlap_intervals or [],
        last_risk_summary=last_risk_summary or {},
        validator_ok=True,
        validator_reasons=[],
    )
    structured = dict(context.get("structured") or {})
    task_ctx = dict(context.get("task") or {})
    transfer_ctx = dict(context.get("transfer") or {})
    schedule_ctx = dict(context.get("schedule") or {})
    numeric = list(structured.get("numeric_vector") or [])
    start_slot = int(candidate.get("start_slot", 0))
    anchor_slot = int(candidate.get("anchor_slot", start_slot))
    duration_h = int(candidate.get("duration_h", task.get("duration_h", task.get("duration", 0))))
    transfer_idx = int(candidate.get("transfer_idx", 0))
    priority = int(task.get("priority", 0))
    candidate_bundle_features = {
        "candidate_id": str(candidate.get("candidate_id", "")),
        "task_id": int(task.get("task_id", -1)),
        "task_id_norm": _bounded(task.get("task_id", 0), 1000.0),
        "task_type": str(task_ctx.get("task_type", task.get("task_type", "unknown"))),
        "task_type_code": _task_type_code(task_ctx.get("task_type", task.get("task_type", "unknown"))),
        "priority_norm": _bounded(priority, 5.0),
        "region_norm": _bounded(task_ctx.get("region_id", task.get("region_id", 0)), 20.0),
        "duration_h_fixed": duration_h,
        "duration_norm_fixed": _bounded(duration_h, 24.0),
        "start_slot": start_slot,
        "start_slot_norm": _bounded(start_slot, max(eval_total_slots, 1)),
        "anchor_slot": anchor_slot,
        "start_offset_norm": _bounded(abs(start_slot - anchor_slot), max(eval_total_slots, 1)),
        "transfer_idx": transfer_idx,
        "transfer_idx_norm": _bounded(transfer_idx, 5.0),
        "is_skip": 1.0 if candidate.get("is_skip", False) else 0.0,
        "slot_load_score_norm": _bounded(candidate.get("slot_load_score", 0.0), 4.0),
        "scheduled_task_count_norm": _bounded(schedule_ctx.get("scheduled_task_count", 0), 20.0),
        "overlap_count_norm": _bounded(schedule_ctx.get("overlap_count", 0), 10.0),
        "same_feeder_overlap_norm": _bounded(schedule_ctx.get("same_feeder_overlap_count", 0), 10.0),
        "same_region_overlap_norm": _bounded(schedule_ctx.get("same_region_overlap_count", 0), 10.0),
        "partial_schedule_conflict_count_norm": _bounded(structured.get("partial_schedule_conflict_count", 0), 10.0),
        "switch_op_count_norm": _bounded(transfer_ctx.get("switch_op_count", 0), 6.0),
        "transfer_feeder_count_norm": _bounded(transfer_ctx.get("transfer_feeder_count", 0), 4.0),
        "transfer_line_count_norm": _bounded(transfer_ctx.get("transfer_line_count", 0), 6.0),
        "affected_bus_count_norm": _bounded(task_ctx.get("affected_bus_count", 0), 30.0),
        "candidate_switch_count_norm": _bounded(len(structured.get("candidate_switch_ids") or []), 6.0),
        "candidate_tie_count_norm": _bounded(len(structured.get("candidate_tie_ids") or []), 6.0),
        "local_min_voltage_proxy": float(structured.get("local_min_voltage_proxy", 1.0) or 1.0),
        "local_max_loading_proxy": _bounded(structured.get("local_max_loading_proxy", 0.0), 200.0),
        "precheck_convergence_proxy": float(structured.get("precheck_convergence_proxy", 0.0) or 0.0),
    }
    numeric.extend(
        [
            float(candidate_bundle_features["start_slot_norm"]),
            float(candidate_bundle_features["start_offset_norm"]),
            float(candidate_bundle_features["duration_norm_fixed"]),
            float(candidate_bundle_features["transfer_idx_norm"]),
            float(candidate_bundle_features["priority_norm"]),
            float(candidate_bundle_features["is_skip"]),
            float(candidate_bundle_features["slot_load_score_norm"]),
            float(candidate_bundle_features["task_type_code"]),
            float(candidate_bundle_features["scheduled_task_count_norm"]),
            float(candidate_bundle_features["overlap_count_norm"]),
            float(candidate_bundle_features["same_feeder_overlap_norm"]),
            float(candidate_bundle_features["switch_op_count_norm"]),
            float(candidate_bundle_features["transfer_feeder_count_norm"]),
            float(candidate_bundle_features["local_min_voltage_proxy"]),
            float(candidate_bundle_features["local_max_loading_proxy"]),
            float(candidate_bundle_features["precheck_convergence_proxy"]),
        ]
    )
    return {
        "feature_version": "structured_candidate_actor_features_v2",
        "structured_actor_definition": "structured candidate bundle = task identity + start_slot + transfer_idx/mode + skip + partial schedule + topology/conflict/physics proxies",
        "actor_input_fields": actor_input_field_table(),
        "candidate_bundle_features": candidate_bundle_features,
        "structured_context": structured,
        "context": context,
        "numeric_vector": [float(value) for value in numeric],
    }


def actor_feature_dim() -> int:
    return len(
        build_actor_feature_payload(
            task={"task_id": 0, "duration_h": 4, "priority": 1},
            candidate={"start_slot": 0, "transfer_idx": 0, "duration_h": 4, "anchor_slot": 0, "is_skip": False},
            eval_total_slots=91,
            planning_start_date="2025-05-01",
            load_data={},
            scheduled_tasks=[],
            overlap_intervals=[],
        )["numeric_vector"]
    )
