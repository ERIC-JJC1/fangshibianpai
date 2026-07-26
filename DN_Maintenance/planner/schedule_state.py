from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class WindowSpec:
    window_index: int
    start_day: int
    end_day: int
    start_slot: int
    end_slot: int


@dataclass
class ScheduleState:
    planning_start_date: str
    target_horizon_days: int
    eval_window_days: int
    slots_per_day: int
    current_window: WindowSpec
    selected_plan: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    task_registry: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    planning_events: List[Dict[str, Any]] = field(default_factory=list)

    def register_tasks(self, tasks: List[Dict[str, Any]]) -> None:
        self.task_registry = {int(task["task_id"]): task for task in tasks}

    def update_selection(self, task_id: int, candidate: Dict[str, Any], reason: str = "") -> None:
        self.selected_plan[int(task_id)] = dict(candidate)
        self.planning_events.append(
            {
                "task_id": int(task_id),
                "candidate_id": str(candidate.get("candidate_id", "")),
                "start_slot": int(candidate.get("start_slot", -1)),
                "transfer_idx": int(candidate.get("transfer_idx", 0)),
                "reason": reason,
                "window_index": int(self.current_window.window_index),
            }
        )

    def get_selected(self, task_id: int) -> Optional[Dict[str, Any]]:
        return self.selected_plan.get(int(task_id))

    def build_scheduled_task_context(self, exclude_task_id: Optional[int] = None) -> List[Dict[str, Any]]:
        scheduled: List[Dict[str, Any]] = []
        for task_id, selected in self.selected_plan.items():
            if exclude_task_id is not None and int(task_id) == int(exclude_task_id):
                continue
            if selected.get("is_skip", False):
                continue
            start_slot = int(selected.get("start_slot", -1))
            if start_slot < self.current_window.start_slot or start_slot >= self.current_window.end_slot:
                continue
            task = self.task_registry.get(int(task_id), {})
            scheduled.append(
                {
                    "task_id": int(task_id),
                    "task_type": task.get("task_type"),
                    "element_id": task.get("node_id") or task.get("line_id") or task.get("switch_id"),
                    "feeder_id": task.get("feeder_id"),
                    "region_id": task.get("region_id"),
                    "priority": task.get("priority"),
                    "start_slot": start_slot,
                    "duration_h": int(selected.get("duration_h", task.get("duration_h", task.get("duration", 0)))),
                    "transfer_idx": int(selected.get("transfer_idx", 0)),
                }
            )
        return scheduled

    def build_region_intervals(self, region_id: int, exclude_task_id: Optional[int] = None) -> List[Tuple[int, int]]:
        intervals: List[Tuple[int, int]] = []
        for task_id, selected in self.selected_plan.items():
            if exclude_task_id is not None and int(task_id) == int(exclude_task_id):
                continue
            task = self.task_registry.get(int(task_id), {})
            if int(task.get("region_id", -1)) != int(region_id):
                continue
            if selected.get("is_skip", False):
                continue
            start_slot = int(selected.get("start_slot", -1))
            duration_h = int(selected.get("duration_h", task.get("duration_h", task.get("duration", 0))))
            intervals.append((start_slot, duration_h))
        return intervals

    def summarize_window(self) -> Dict[str, Any]:
        scheduled = self.build_scheduled_task_context()
        return {
            "window_index": int(self.current_window.window_index),
            "start_slot": int(self.current_window.start_slot),
            "end_slot": int(self.current_window.end_slot),
            "scheduled_task_count": int(len(scheduled)),
            "selected_task_count": int(len(self.selected_plan)),
        }

