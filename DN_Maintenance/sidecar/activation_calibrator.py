"""Lightweight activation calibration for the progress-critic sidecar.

The calibrator never replaces full-physics verification.  It only estimates
whether a progress-critic rerank is worth evaluating inside the
backbone-safe shortlist and suggests a soft sidecar weight.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Sequence


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value if value is not None and value != "" else default)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def safe_int(value: Any, default: int = 0) -> int:
    return int(round(safe_float(value, default)))


def sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def quantile(values: Sequence[float], q: float, default: float = 0.0) -> float:
    clean = sorted(value for value in values if math.isfinite(value))
    if not clean:
        return default
    if len(clean) == 1:
        return clean[0]
    pos = (len(clean) - 1) * q
    low = int(math.floor(pos))
    high = int(math.ceil(pos))
    if low == high:
        return clean[low]
    return clean[low] * (high - pos) + clean[high] * (pos - low)


def mean(values: Sequence[float], default: float = 0.0) -> float:
    return float(statistics.mean(values)) if values else default


def stdev(values: Sequence[float], default: float = 1.0) -> float:
    if len(values) < 2:
        return default
    result = float(statistics.pstdev(values))
    return result if result > 1e-9 else default


@dataclass
class SidecarActivationCalibrator:
    """A small explainable logistic calibrator for sidecar activation.

    It is intentionally simple and auditable: features are standardized with
    calibration-seed statistics, a L2-regularized logistic model is fitted, and
    bucket priors are blended into the probability.  Full physics remains the
    final judge after this gate.
    """

    feature_names: List[str] = field(
        default_factory=lambda: [
            "score_margin",
            "top_vs_second_margin",
            "sidecar_confidence",
            "shortlist_size",
            "backbone_sidecar_score_gap",
            "absolute_overload_risk",
            "absolute_voltage_risk",
            "absolute_convergence_risk",
            "proxy_loading",
            "proxy_voltage",
            "hard_proxy_risk",
            "candidate_rank_in_backbone_shortlist",
        ]
    )
    means: Dict[str, float] = field(default_factory=dict)
    stds: Dict[str, float] = field(default_factory=dict)
    weights: Dict[str, float] = field(default_factory=dict)
    intercept: float = 0.0
    confidence_low_cut: float = 0.0
    confidence_high_cut: float = 1.0
    margin_low_cut: float = 0.0
    margin_high_cut: float = 1.0
    prior_success_rate: float = 0.0
    bucket_success_rates: Dict[str, float] = field(default_factory=dict)
    feature_importance_rows: List[Dict[str, Any]] = field(default_factory=list)
    fitted: bool = False

    def fit(self, examples: Sequence[Dict[str, Any]], *, steps: int = 500, lr: float = 0.08, l2: float = 0.08) -> None:
        if not examples:
            raise ValueError("SidecarActivationCalibrator requires at least one calibration example.")

        labels = [1.0 if bool(row.get("label_success")) else 0.0 for row in examples]
        self.prior_success_rate = mean(labels)
        margins = [safe_float(row.get("score_margin")) for row in examples]
        confidences = [safe_float(row.get("sidecar_confidence")) for row in examples]
        self.margin_low_cut = quantile(margins, 0.33, 0.05)
        self.margin_high_cut = quantile(margins, 0.67, 0.30)
        self.confidence_low_cut = quantile(confidences, 0.33, 0.20)
        self.confidence_high_cut = quantile(confidences, 0.67, 0.205)

        for name in self.feature_names:
            values = [safe_float(row.get(name)) for row in examples]
            self.means[name] = mean(values)
            self.stds[name] = stdev(values)
            pos = [safe_float(row.get(name)) for row in examples if bool(row.get("label_success"))]
            neg = [safe_float(row.get(name)) for row in examples if not bool(row.get("label_success"))]
            self.feature_importance_rows.append(
                {
                    "feature": name,
                    "success_mean": mean(pos),
                    "failure_mean": mean(neg),
                    "mean_difference": mean(pos) - mean(neg),
                    "abs_mean_difference": abs(mean(pos) - mean(neg)),
                }
            )

        self.feature_importance_rows.sort(key=lambda row: safe_float(row["abs_mean_difference"]), reverse=True)
        self.weights = {name: 0.0 for name in self.feature_names}
        self.intercept = math.log((self.prior_success_rate + 1e-3) / (1.0 - self.prior_success_rate + 1e-3))

        for _ in range(steps):
            grad_b = 0.0
            grad_w = {name: 0.0 for name in self.feature_names}
            for row, label in zip(examples, labels):
                z = self.intercept
                for name in self.feature_names:
                    z += self.weights[name] * self._standardize(name, safe_float(row.get(name)))
                pred = sigmoid(z)
                err = pred - label
                grad_b += err
                for name in self.feature_names:
                    grad_w[name] += err * self._standardize(name, safe_float(row.get(name))) + l2 * self.weights[name]
            scale = 1.0 / max(len(examples), 1)
            self.intercept -= lr * grad_b * scale
            for name in self.feature_names:
                self.weights[name] -= lr * grad_w[name] * scale

        self.bucket_success_rates = self._fit_bucket_priors(examples)
        self.fitted = True

    def _standardize(self, name: str, value: float) -> float:
        return (safe_float(value) - self.means.get(name, 0.0)) / max(self.stds.get(name, 1.0), 1e-9)

    def _fit_bucket_priors(self, examples: Sequence[Dict[str, Any]]) -> Dict[str, float]:
        buckets: Dict[str, List[float]] = {}
        for row in examples:
            label = 1.0 if bool(row.get("label_success")) else 0.0
            for key in [
                self.shortlist_size_bucket(safe_int(row.get("shortlist_size"))),
                self.confidence_bucket(safe_float(row.get("sidecar_confidence"))),
                self.margin_bucket(safe_float(row.get("score_margin"))),
                self.risk_type_bucket(row),
            ]:
                buckets.setdefault(key, []).append(label)
        prior = self.prior_success_rate
        return {
            key: (sum(values) + 2.0 * prior) / (len(values) + 2.0)
            for key, values in buckets.items()
        }

    def shortlist_size_bucket(self, size: int) -> str:
        if size <= 1:
            return "shortlist_size_le1"
        if size == 2:
            return "shortlist_size_2"
        if size == 3:
            return "shortlist_size_3"
        return "shortlist_size_ge4"

    def confidence_bucket(self, confidence: float) -> str:
        if confidence < self.confidence_low_cut:
            return "confidence_low"
        if confidence < self.confidence_high_cut:
            return "confidence_medium"
        return "confidence_high"

    def margin_bucket(self, margin: float) -> str:
        if margin < self.margin_low_cut:
            return "margin_low"
        if margin < self.margin_high_cut:
            return "margin_medium"
        return "margin_high"

    def risk_type_bucket(self, row: Dict[str, Any]) -> str:
        if bool(row.get("is_hard_seed")):
            return "hard_seed_case"
        proxy_loading = safe_float(row.get("proxy_loading"))
        overload = safe_float(row.get("absolute_overload_risk"))
        voltage = safe_float(row.get("proxy_voltage"), 1.0)
        voltage_risk = safe_float(row.get("absolute_voltage_risk"))
        if proxy_loading >= 95.0 or overload >= 0.525:
            return "high_loading_case"
        if voltage <= 0.992 or voltage_risk >= 0.535:
            return "voltage_risk_case"
        return "normal_case"

    def predict(self, row: Dict[str, Any]) -> Dict[str, Any]:
        if not self.fitted:
            raise RuntimeError("SidecarActivationCalibrator must be fitted before predict().")
        z = self.intercept
        contributions: List[Dict[str, Any]] = []
        for name in self.feature_names:
            value = safe_float(row.get(name))
            contribution = self.weights.get(name, 0.0) * self._standardize(name, value)
            contributions.append({"feature": name, "value": value, "contribution": contribution})
            z += contribution
        logistic_probability = sigmoid(z)
        bucket_keys = [
            self.shortlist_size_bucket(safe_int(row.get("shortlist_size"))),
            self.confidence_bucket(safe_float(row.get("sidecar_confidence"))),
            self.margin_bucket(safe_float(row.get("score_margin"))),
            self.risk_type_bucket(row),
        ]
        priors = [self.bucket_success_rates.get(key, self.prior_success_rate) for key in bucket_keys]
        bucket_probability = mean(priors, self.prior_success_rate)
        activation_probability = max(0.0, min(1.0, 0.62 * logistic_probability + 0.38 * bucket_probability))
        calibrated_margin = safe_float(row.get("score_margin")) * (0.55 + activation_probability)
        sidecar_weight = max(0.20, min(0.72, 0.30 + 0.42 * activation_probability))
        contributions.sort(key=lambda item: abs(safe_float(item["contribution"])), reverse=True)
        return {
            "activation_probability": activation_probability,
            "logistic_probability": logistic_probability,
            "bucket_probability": bucket_probability,
            "calibrated_margin": calibrated_margin,
            "sidecar_weight": sidecar_weight,
            "confidence_bucket": bucket_keys[1],
            "margin_bucket": bucket_keys[2],
            "shortlist_size_bucket": bucket_keys[0],
            "risk_type_bucket": bucket_keys[3],
            "bucket_priors": {key: self.bucket_success_rates.get(key, self.prior_success_rate) for key in bucket_keys},
            "top_factors": contributions[:5],
        }

    def to_summary(self) -> Dict[str, Any]:
        return {
            "calibrator_type": "l2_logistic_with_bucket_priors",
            "feature_names": self.feature_names,
            "prior_success_rate": self.prior_success_rate,
            "intercept": self.intercept,
            "weights": self.weights,
            "confidence_low_cut": self.confidence_low_cut,
            "confidence_high_cut": self.confidence_high_cut,
            "margin_low_cut": self.margin_low_cut,
            "margin_high_cut": self.margin_high_cut,
            "bucket_success_rates": self.bucket_success_rates,
            "fitted": self.fitted,
        }


def build_calibration_examples(
    *,
    runs: Iterable[Dict[str, Any]],
    hard_seeds: Iterable[int] = (11, 83),
) -> List[Dict[str, Any]]:
    hard_seed_set = {safe_int(seed) for seed in hard_seeds}
    examples: List[Dict[str, Any]] = []
    for run in runs:
        scorer = {
            (str(row.get("task_id")), str(row.get("candidate_id"))): row
            for row in run.get("scorer_rows", [])
        }
        backbone_by_task = {
            str(row.get("task_id")): row
            for row in run.get("scorer_rows", [])
            if bool(row.get("is_backbone_candidate"))
        }
        for row in run.get("soft_intervention_rows", []):
            task_id = str(row.get("task_id"))
            candidate_id = str(row.get("reranked_candidate_id"))
            top = scorer.get((task_id, candidate_id), {})
            backbone = backbone_by_task.get(task_id, {})
            seed = safe_int(row.get("seed", run.get("seed")))
            score_margin = safe_float(row.get("top_vs_backbone_margin"))
            examples.append(
                {
                    "case_id": row.get("case_id", run.get("case_id")),
                    "seed": seed,
                    "task_id": safe_int(task_id),
                    "candidate_id": candidate_id,
                    "label_success": str(row.get("local_success")).lower() == "true",
                    "label_safe": str(row.get("local_full_physics_safe")).lower() == "true",
                    "score_margin": score_margin,
                    "top_vs_second_margin": safe_float(row.get("top_vs_second_margin")),
                    "sidecar_confidence": safe_float(row.get("confidence", top.get("sidecar_confidence"))),
                    "shortlist_size": safe_int(row.get("shortlist_size")),
                    "backbone_sidecar_score_gap": score_margin,
                    "absolute_overload_risk": safe_float(top.get("absolute_overload_risk")),
                    "absolute_voltage_risk": safe_float(top.get("absolute_voltage_risk")),
                    "absolute_convergence_risk": safe_float(top.get("absolute_convergence_risk")),
                    "proxy_loading": safe_float(top.get("proxy_loading")),
                    "proxy_voltage": safe_float(top.get("proxy_voltage"), 1.0),
                    "hard_proxy_risk": safe_float(top.get("hard_proxy_risk")),
                    "candidate_rank_in_backbone_shortlist": safe_int(top.get("rank"), 1),
                    "backbone_proxy_loading": safe_float(backbone.get("proxy_loading")),
                    "backbone_proxy_voltage": safe_float(backbone.get("proxy_voltage"), 1.0),
                    "backbone_hard_proxy_risk": safe_float(backbone.get("hard_proxy_risk")),
                    "is_hard_seed": seed in hard_seed_set,
                    "overload_improvement": safe_float(row.get("overload_improvement")),
                    "max_loading_improvement": safe_float(row.get("max_loading_improvement")),
                    "voltage_improvement": safe_float(row.get("voltage_improvement")),
                    "reward_improvement": safe_float(row.get("reward_improvement")),
                }
            )
    return examples

