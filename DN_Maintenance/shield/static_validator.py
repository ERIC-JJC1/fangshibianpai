from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Sequence, Tuple

try:
    from DN_Maintenance.utils.data_utils import validate_candidate_action
except ImportError:  # pragma: no cover - fallback for direct script execution
    from utils.data_utils import validate_candidate_action


class StaticRuleValidator:
    VERSION = "static_validator_v1"

    def validate_candidates(
        self,
        task: Dict[str, Any],
        candidates: Sequence[Dict[str, Any]],
        total_slots: int,
        overlap_intervals: Sequence[Tuple[int, int]],
        net: Any = None,
    ) -> Dict[str, Any]:
        kept: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []
        reject_reasons: Counter[str] = Counter()
        for candidate in candidates:
            if candidate.get("is_skip", False):
                kept.append(dict(candidate))
                continue
            is_valid, reasons = validate_candidate_action(
                task=task,
                start_slot=int(candidate.get("start_slot", 0)),
                duration_h=int(candidate.get("duration_h", 0)),
                transfer_idx=int(candidate.get("transfer_idx", 0)),
                total_slots=total_slots,
                overlap_intervals=list(overlap_intervals or []),
                net=net,
            )
            if is_valid:
                kept.append(dict(candidate))
            else:
                rejected_candidate = dict(candidate)
                rejected_candidate["validator_reasons"] = list(reasons)
                rejected.append(rejected_candidate)
                for reason in reasons:
                    reject_reasons[str(reason)] += 1
        return {
            "kept": kept,
            "rejected": rejected,
            "filtered_count": int(len(rejected)),
            "reject_reason_breakdown": dict(reject_reasons),
        }
