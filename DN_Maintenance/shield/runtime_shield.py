from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional


class RuntimeSafetyShield:
    VERSION = "adaptive_runtime_safety_shield_v3_headwise_progress"

    DEFAULT_HEAD_POLICY: Dict[str, Dict[str, float]] = {
        "convergence_risk": {
            "soft_threshold": 0.58,
            "veto_threshold": 0.78,
            "soft_confidence": 0.12,
            "veto_confidence": 0.18,
            "penalty_weight": 0.18,
        },
        "voltage_risk": {
            "soft_threshold": 0.58,
            "veto_threshold": 0.82,
            "soft_confidence": 0.12,
            "veto_confidence": 0.22,
            "penalty_weight": 0.12,
        },
        "overload_risk": {
            "soft_threshold": 0.46,
            "veto_threshold": 0.50,
            "soft_confidence": 0.08,
            "veto_confidence": 0.10,
            "penalty_weight": 0.28,
        },
        "schedule_conflict_risk": {
            "soft_threshold": 0.62,
            "veto_threshold": 0.86,
            "soft_confidence": 0.16,
            "veto_confidence": 0.25,
            "penalty_weight": 0.06,
        },
    }

    ADAPTIVE_PROGRESS_POLICY: Dict[str, Dict[str, float]] = {
        "convergence_risk": {
            "soft_threshold": 0.52,
            "veto_threshold": 0.72,
            "soft_confidence": 0.10,
            "veto_confidence": 0.16,
            "penalty_weight": 0.20,
        },
        "voltage_risk": {
            "soft_threshold": 0.56,
            "veto_threshold": 0.82,
            "soft_confidence": 0.10,
            "veto_confidence": 0.22,
            "penalty_weight": 0.12,
        },
        "overload_risk": {
            "soft_threshold": 0.42,
            "veto_threshold": 0.50,
            "soft_confidence": 0.06,
            "veto_confidence": 0.08,
            "penalty_weight": 0.34,
        },
        "schedule_conflict_risk": {
            "soft_threshold": 0.58,
            "veto_threshold": 0.86,
            "soft_confidence": 0.14,
            "veto_confidence": 0.24,
            "penalty_weight": 0.08,
        },
    }

    CALIBRATED_PROGRESS_POLICY: Dict[str, Dict[str, float]] = {
        "convergence_risk": {
            "soft_threshold": 0.54,
            "veto_threshold": 0.76,
            "soft_confidence": 0.12,
            "veto_confidence": 0.20,
            "penalty_weight": 0.18,
        },
        "voltage_risk": {
            "soft_threshold": 0.58,
            "veto_threshold": 0.84,
            "soft_confidence": 0.12,
            "veto_confidence": 0.24,
            "penalty_weight": 0.11,
        },
        "overload_risk": {
            "soft_threshold": 0.44,
            "veto_threshold": 0.52,
            "soft_confidence": 0.08,
            "veto_confidence": 0.10,
            "penalty_weight": 0.32,
        },
        "schedule_conflict_risk": {
            "soft_threshold": 0.60,
            "veto_threshold": 0.88,
            "soft_confidence": 0.16,
            "veto_confidence": 0.26,
            "penalty_weight": 0.07,
        },
    }

    def __init__(
        self,
        profile: str = "physical_max_v1",
        head_policy: Optional[Dict[str, Dict[str, float]]] = None,
        max_soft_penalty: float = 0.18,
    ):
        self.profile = profile
        if head_policy is not None:
            self.head_policy = head_policy
        elif profile in {"adaptive_headwise_v3", "adaptive_progress_v1"}:
            self.head_policy = self.ADAPTIVE_PROGRESS_POLICY
        elif profile in {"adaptive_headwise_v3_calibrated", "adaptive_progress_calibrated_v1"}:
            self.head_policy = self.CALIBRATED_PROGRESS_POLICY
        else:
            self.head_policy = self.DEFAULT_HEAD_POLICY
        self.max_soft_penalty = float(max_soft_penalty)
        self.reset()

    def reset(self) -> None:
        self.shield_filtered_count = 0
        self.shield_veto_count = 0
        self.fallback_triggered = 0
        self.veto_reason_breakdown: Counter[str] = Counter()
        self.action_breakdown: Counter[str] = Counter()

    def _head_risks(self, assessment: Dict[str, Any]) -> Dict[str, float]:
        heads = dict(assessment.get("critic_head_scores") or {})
        return {
            "convergence_risk": float(heads.get("convergence_risk", max(0.0, 1.0 - float(assessment.get("converge_prob", 0.5))))),
            "voltage_risk": float(heads.get("voltage_risk", assessment.get("predicted_voltage_risk", 0.0))),
            "overload_risk": float(heads.get("overload_risk", assessment.get("overload_risk", 0.0))),
            "schedule_conflict_risk": float(heads.get("schedule_conflict_risk", assessment.get("schedule_conflict_risk", 0.0))),
        }

    def _confidence(self, assessment: Dict[str, Any]) -> float:
        if "calibrated" in self.profile:
            return float(assessment.get("calibrated_confidence", assessment.get("critic_confidence", 0.0)) or 0.0)
        return float(assessment.get("critic_confidence", assessment.get("calibrated_confidence", 0.0)) or 0.0)

    def _decide_head_policy(self, item: Dict[str, Any]) -> Dict[str, Any]:
        assessment = item.get("critic_assessment") or {}
        confidence = self._confidence(assessment)
        has_multihead = bool(assessment.get("critic_head_scores"))
        head_risks = self._head_risks(assessment)
        if not has_multihead:
            physical_risk = float(assessment.get("physical_risk_max", 0.0))
            penalty = 0.0
            soft_reasons: List[str] = []
            veto_reasons: List[str] = []
            if confidence >= 0.20 and physical_risk >= 0.70:
                penalty = min(0.08 * confidence * max(physical_risk - 0.70, 0.0), self.max_soft_penalty)
                soft_reasons.append("legacy_physical_risk")
            if confidence >= 0.78 and physical_risk >= 0.92 and bool(assessment.get("severe_risk", False)):
                veto_reasons.append("legacy_severe_physical_risk")
            action = "veto" if veto_reasons else ("soft_penalty" if penalty > 0.0 else "none")
            return {
                "profile": self.profile,
                "action": action,
                "confidence": confidence,
                "head_risks": head_risks,
                "veto_reasons": veto_reasons,
                "soft_reasons": soft_reasons,
                "soft_penalty": penalty,
            }
        veto_reasons: List[str] = []
        soft_reasons: List[str] = []
        penalty = 0.0
        for head, risk in head_risks.items():
            policy = self.head_policy.get(head, {})
            soft_threshold = float(policy.get("soft_threshold", 1.0))
            veto_threshold = float(policy.get("veto_threshold", 1.0))
            soft_confidence = float(policy.get("soft_confidence", 1.0))
            veto_confidence = float(policy.get("veto_confidence", 1.0))
            penalty_weight = float(policy.get("penalty_weight", 0.0))
            if confidence >= veto_confidence and risk >= veto_threshold:
                veto_reasons.append(head)
            elif confidence >= soft_confidence and risk >= soft_threshold:
                soft_reasons.append(head)
                penalty += penalty_weight * (risk - soft_threshold) * max(confidence, 0.0)
        penalty = min(float(penalty), self.max_soft_penalty)
        action = "none"
        if veto_reasons:
            action = "veto"
        elif soft_reasons and penalty > 0.0:
            action = "soft_penalty"
        return {
            "profile": self.profile,
            "action": action,
            "confidence": confidence,
            "head_risks": head_risks,
            "veto_reasons": veto_reasons,
            "soft_reasons": soft_reasons,
            "soft_penalty": penalty,
        }

    def apply_runtime_policy(
        self,
        scored_candidates: List[Dict[str, Any]],
        confidence_threshold: float = 0.20,
        veto_risk_threshold: float = 0.72,
    ) -> Dict[str, Any]:
        kept: List[Dict[str, Any]] = []
        vetoed: List[Dict[str, Any]] = []
        for item in scored_candidates:
            assessment = item.get("critic_assessment") or {}
            confidence = float(assessment.get("critic_confidence", 0.0))
            confidence = self._confidence(assessment)
            physical_risk = float(assessment.get("physical_risk_max", 0.0))
            reason = str(assessment.get("critic_reason_top1", "none"))
            if self.profile == "physical_max_v1":
                decision = {
                    "profile": self.profile,
                    "action": "veto" if (
                        not item["candidate"].get("is_skip", False)
                        and confidence >= confidence_threshold
                        and physical_risk >= veto_risk_threshold
                    ) else "none",
                    "confidence": confidence,
                    "head_risks": self._head_risks(assessment),
                    "veto_reasons": [reason] if confidence >= confidence_threshold and physical_risk >= veto_risk_threshold else [],
                    "soft_reasons": [],
                    "soft_penalty": 0.0,
                }
            else:
                decision = self._decide_head_policy(item)
            item["shield_decision"] = decision
            item["shield_penalty"] = float(decision.get("soft_penalty", 0.0))
            if decision["action"] == "soft_penalty":
                item["final_score"] = float(item["final_score"]) - float(decision["soft_penalty"])
            should_veto = decision["action"] == "veto" and not item["candidate"].get("is_skip", False)
            self.action_breakdown[str(decision["action"])] += 1
            if should_veto:
                vetoed.append(item)
                self.shield_veto_count += 1
                for veto_reason in decision.get("veto_reasons", []) or [reason]:
                    self.veto_reason_breakdown[str(veto_reason)] += 1
            else:
                kept.append(item)
        self.shield_filtered_count += int(len(vetoed))
        fallback_used = False
        fallback_strategy = "none"
        if not kept and scored_candidates:
            self.fallback_triggered += 1
            fallback_used = True
            fallback_strategy = "best_final_score_after_all_vetoed"
            kept = [max(scored_candidates, key=lambda item: item["final_score"])]
        return {
            "kept": kept,
            "vetoed": vetoed,
            "shield_veto_count": int(len(vetoed)),
            "fallback_triggered": bool(fallback_used),
            "fallback_strategy": fallback_strategy,
            "profile": self.profile,
        }

    def summarize(self) -> Dict[str, Any]:
        return {
            "shield_filtered_count": int(self.shield_filtered_count),
            "shield_veto_count": int(self.shield_veto_count),
            "veto_reason_breakdown": dict(self.veto_reason_breakdown),
            "action_breakdown": dict(self.action_breakdown),
            "fallback_triggered": int(self.fallback_triggered),
            "shield_profile": self.profile,
            "shield_version": self.VERSION,
            "method_family": "Hierarchical Safe Structured Candidate-Selection RL",
            "head_policy": self.head_policy,
        }
