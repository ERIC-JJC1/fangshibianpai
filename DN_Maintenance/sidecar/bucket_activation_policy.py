"""Bucket-aware activation policy for progress-critic sidecar reranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from .activation_calibrator import safe_float, safe_int


@dataclass
class BucketActivationPolicy:
    """Safety-first bucket policy.

    The policy is intentionally conservative.  It can only approve a soft
    rerank inside a hard-filtered backbone-safe shortlist, and it never
    overrides downstream full-physics checks or fallback-to-backbone logic.
    """

    normal_probability_threshold: float = 0.52
    voltage_probability_threshold: float = 0.54
    hard_seed_probability_threshold: float = 0.58
    high_loading_probability_threshold: float = 0.72

    def decide(self, features: Dict[str, Any], prediction: Dict[str, Any]) -> Dict[str, Any]:
        size_bucket = str(prediction.get("shortlist_size_bucket", ""))
        confidence_bucket = str(prediction.get("confidence_bucket", ""))
        margin_bucket = str(prediction.get("margin_bucket", ""))
        risk_bucket = str(prediction.get("risk_type_bucket", "normal_case"))
        probability = safe_float(prediction.get("activation_probability"))
        margin = safe_float(features.get("score_margin"))
        candidate_loading = safe_float(features.get("proxy_loading"))
        backbone_loading = safe_float(features.get("backbone_proxy_loading"))
        candidate_risk = safe_float(features.get("hard_proxy_risk"))
        backbone_risk = safe_float(features.get("backbone_hard_proxy_risk"))
        top_is_backbone = bool(features.get("top_is_backbone"))

        reasons = []
        should_activate = True
        intervention_type = "soft_rerank"

        if top_is_backbone:
            should_activate = False
            reasons.append("sidecar_top_is_backbone")
        if size_bucket == "shortlist_size_le1":
            should_activate = False
            reasons.append("shortlist_size_le1_no_space")
        if confidence_bucket == "confidence_low":
            should_activate = False
            reasons.append("low_confidence_no_intervention")
        if margin_bucket == "margin_low":
            should_activate = False
            reasons.append("low_margin_record_only")

        threshold = self.normal_probability_threshold
        if risk_bucket == "voltage_risk_case":
            threshold = self.voltage_probability_threshold
        elif risk_bucket == "hard_seed_case":
            threshold = self.hard_seed_probability_threshold
        elif risk_bucket == "high_loading_case":
            threshold = self.high_loading_probability_threshold
            if margin_bucket != "margin_high":
                should_activate = False
                reasons.append("high_loading_requires_high_margin")
            if candidate_loading > backbone_loading + 2.0:
                should_activate = False
                reasons.append("high_loading_candidate_proxy_worse")
            if candidate_risk > backbone_risk + 0.10:
                should_activate = False
                reasons.append("high_loading_proxy_risk_worse")

        if size_bucket == "shortlist_size_2":
            threshold = max(threshold, 0.68)
            if margin_bucket != "margin_high":
                should_activate = False
                reasons.append("size2_requires_high_margin")
        elif size_bucket == "shortlist_size_3":
            threshold = max(threshold, 0.56)

        if probability < threshold:
            should_activate = False
            reasons.append(f"activation_probability_below_{threshold:.2f}")
        if margin <= 0.0:
            should_activate = False
            reasons.append("non_positive_sidecar_margin")

        if margin_bucket == "margin_medium" and confidence_bucket == "confidence_medium":
            intervention_type = "mild_soft_rerank"
        if margin_bucket == "margin_high" and confidence_bucket == "confidence_high":
            intervention_type = "strong_soft_rerank"

        if not reasons:
            reasons.append("bucket_policy_pass")

        return {
            "should_activate": bool(should_activate),
            "intervention_type": intervention_type if should_activate else "record_only",
            "bucket_rule": "|".join([size_bucket, risk_bucket, confidence_bucket, margin_bucket]),
            "policy_reason": ";".join(reasons),
            "required_probability": threshold,
            "safety_first_override": not should_activate and any(
                token in reasons
                for token in [
                    "shortlist_size_le1_no_space",
                    "low_confidence_no_intervention",
                    "low_margin_record_only",
                    "high_loading_candidate_proxy_worse",
                    "high_loading_proxy_risk_worse",
                ]
            ),
        }

    def to_config(self) -> Dict[str, Any]:
        return {
            "policy_name": "bucket_aware_soft_sidecar_activation",
            "rules": {
                "shortlist_size_le1": "no activation",
                "shortlist_size_2": "only high confidence + high margin + probability >= 0.68",
                "shortlist_size_3": "medium conditions, probability >= max(bucket threshold, 0.56)",
                "shortlist_size_ge4": "allow normal bucket thresholds",
                "confidence_low": "no activation",
                "confidence_medium": "mild soft rerank if margin/probability pass",
                "confidence_high": "strong soft rerank allowed, still no global veto",
                "margin_low": "record only",
                "margin_medium": "soft intervention if probability passes",
                "margin_high": "rerank intervention if probability passes",
                "high_loading_case": "requires high margin, probability >= high-loading threshold, and no worse proxy loading/risk",
                "voltage_risk_case": "probability >= voltage threshold",
                "hard_seed_case": "probability >= hard-seed threshold",
                "normal_case": "probability >= normal threshold",
            },
            "thresholds": {
                "normal_probability_threshold": self.normal_probability_threshold,
                "voltage_probability_threshold": self.voltage_probability_threshold,
                "hard_seed_probability_threshold": self.hard_seed_probability_threshold,
                "high_loading_probability_threshold": self.high_loading_probability_threshold,
            },
            "hard_boundary": "hard safety shortlist and full physics fallback cannot be overridden",
        }

