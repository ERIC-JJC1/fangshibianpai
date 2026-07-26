#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Frozen task-definition constants for long-horizon maintenance scheduling."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, Optional

TASK_DEFINITION = "30-day maintenance scheduling"
TASK_DEFINITION_CN = "面向配电网的30天检修计划编排"
BENCHMARK_MODE = "7-day proxy benchmark for 30-day planning"
SEARCH_STEP_SEMANTICS = "optimization iteration"
CALENDAR_TIME_SEMANTICS = "real scheduling slots"

TARGET_HORIZON_DAYS = 30
DEFAULT_EVAL_WINDOW_DAYS = 7
PLANNING_HOURS = tuple(range(6, 19))
SLOTS_PER_DAY = len(PLANNING_HOURS)
TARGET_TOTAL_SLOTS = TARGET_HORIZON_DAYS * SLOTS_PER_DAY
DEFAULT_EVAL_TOTAL_SLOTS = DEFAULT_EVAL_WINDOW_DAYS * SLOTS_PER_DAY
DEFAULT_PLANNING_START_DATE = "2025-05-01"


def resolve_eval_window_days(
    eval_window_days: Optional[int] = None,
    horizon_days: Optional[int] = None,
) -> int:
    """Resolve evaluation window days while accepting the deprecated alias."""
    if eval_window_days is not None:
        return int(eval_window_days)
    if horizon_days is not None:
        return int(horizon_days)
    return DEFAULT_EVAL_WINDOW_DAYS


def resolve_planning_horizon_days(
    planning_horizon_days: Optional[int] = None,
    days_span: Optional[int] = None,
) -> int:
    """Resolve the planning horizon days while accepting the deprecated alias."""
    if planning_horizon_days is not None:
        return int(planning_horizon_days)
    if days_span is not None:
        return int(days_span)
    return TARGET_HORIZON_DAYS


def total_slots_for_days(days: int) -> int:
    """Return the number of calendar slots for the given day count."""
    return int(days) * SLOTS_PER_DAY


def build_task_definition_metadata(
    eval_window_days: Optional[int] = None,
    planning_horizon_days: Optional[int] = None,
) -> Dict[str, Any]:
    """Build a canonical metadata payload for reports, logs, and result JSON."""
    resolved_eval_window_days = resolve_eval_window_days(eval_window_days=eval_window_days)
    resolved_planning_horizon_days = resolve_planning_horizon_days(
        planning_horizon_days=planning_horizon_days
    )
    return {
        "task_definition": TASK_DEFINITION,
        "task_definition_cn": TASK_DEFINITION_CN,
        "target_horizon_days": TARGET_HORIZON_DAYS,
        "planning_horizon_days": resolved_planning_horizon_days,
        "eval_window_days": resolved_eval_window_days,
        "slots_per_day": SLOTS_PER_DAY,
        "target_total_slots": TARGET_TOTAL_SLOTS,
        "planning_total_slots": total_slots_for_days(resolved_planning_horizon_days),
        "eval_total_slots": total_slots_for_days(resolved_eval_window_days),
        "search_step_semantics": SEARCH_STEP_SEMANTICS,
        "calendar_time_semantics": CALENDAR_TIME_SEMANTICS,
        "benchmark_mode": BENCHMARK_MODE,
    }


def parse_planning_start_date(start_date: Optional[str]) -> datetime:
    """Parse the planning start date used to anchor calendar-slot conversion."""
    return datetime.strptime(start_date or DEFAULT_PLANNING_START_DATE, "%Y-%m-%d")


def _normalize_datetime(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
            try:
                parsed = datetime.strptime(value, fmt)
                if fmt == "%Y-%m-%d":
                    return parsed.replace(hour=PLANNING_HOURS[0], minute=0)
                return parsed
            except ValueError:
                continue
    return None


def datetime_to_calendar_slot(
    value: Any,
    planning_start_date: Optional[str] = None,
    eval_window_days: Optional[int] = None,
    clamp_to_window: bool = True,
) -> int:
    """Map a wall-clock datetime to the benchmark calendar slot index.

    The mapping is explicit about real scheduling slots and no longer conflates them
    with search iterations.
    """
    resolved_dt = _normalize_datetime(value)
    if resolved_dt is None:
        return 0

    start_dt = parse_planning_start_date(planning_start_date)
    eval_total_slots = total_slots_for_days(resolve_eval_window_days(eval_window_days=eval_window_days))

    day_offset = max((resolved_dt.date() - start_dt.date()).days, 0)
    hour_candidates = list(PLANNING_HOURS)

    if resolved_dt.hour <= hour_candidates[0]:
        slot_in_day = 0
    elif resolved_dt.hour >= hour_candidates[-1]:
        slot_in_day = len(hour_candidates) - 1
    else:
        slot_in_day = min(
            range(len(hour_candidates)),
            key=lambda idx: abs(hour_candidates[idx] - resolved_dt.hour),
        )

    slot = day_offset * SLOTS_PER_DAY + slot_in_day
    if clamp_to_window:
        return max(0, min(slot, max(eval_total_slots - 1, 0)))
    return max(0, slot)


def calendar_slot_to_datetime_label(
    slot_index: Optional[int],
    planning_start_date: Optional[str] = None,
) -> str:
    """Convert a calendar slot back to a human-readable label."""
    if slot_index is None:
        return ""
    slot = max(int(slot_index), 0)
    start_dt = parse_planning_start_date(planning_start_date)
    day_offset, hour_idx = divmod(slot, SLOTS_PER_DAY)
    hour = PLANNING_HOURS[min(hour_idx, len(PLANNING_HOURS) - 1)]
    actual_dt = start_dt.replace(hour=hour, minute=0) + timedelta(days=day_offset)
    return actual_dt.strftime("%Y-%m-%d %H:%M")


def describe_search_iterations(search_steps: int) -> Dict[str, Any]:
    """Small helper for consistent summary payloads."""
    return {
        "search_steps": int(search_steps),
        "search_step_semantics": SEARCH_STEP_SEMANTICS,
    }
