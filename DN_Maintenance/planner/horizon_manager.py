from __future__ import annotations

from dataclasses import dataclass
from typing import List

try:
    from DN_Maintenance.planner.schedule_state import ScheduleState, WindowSpec
except ImportError:  # pragma: no cover - fallback for direct script execution
    from planner.schedule_state import ScheduleState, WindowSpec


@dataclass
class SchedulingHorizonManager:
    planning_start_date: str
    target_horizon_days: int
    eval_window_days: int
    slots_per_day: int = 13

    @property
    def target_total_slots(self) -> int:
        return int(self.target_horizon_days * self.slots_per_day)

    @property
    def eval_total_slots(self) -> int:
        return int(self.eval_window_days * self.slots_per_day)

    def build_windows(self) -> List[WindowSpec]:
        windows: List[WindowSpec] = []
        window_count = max(1, (self.target_horizon_days + self.eval_window_days - 1) // self.eval_window_days)
        for idx in range(window_count):
            start_day = idx * self.eval_window_days
            end_day = min((idx + 1) * self.eval_window_days, self.target_horizon_days)
            windows.append(
                WindowSpec(
                    window_index=idx,
                    start_day=int(start_day),
                    end_day=int(end_day),
                    start_slot=int(start_day * self.slots_per_day),
                    end_slot=int(end_day * self.slots_per_day),
                )
            )
        return windows

    def create_schedule_state(self, window_index: int = 0) -> ScheduleState:
        windows = self.build_windows()
        current_window = windows[int(window_index)]
        return ScheduleState(
            planning_start_date=self.planning_start_date,
            target_horizon_days=int(self.target_horizon_days),
            eval_window_days=int(self.eval_window_days),
            slots_per_day=int(self.slots_per_day),
            current_window=current_window,
        )
