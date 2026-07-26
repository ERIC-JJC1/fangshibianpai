from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import torch
from torch import nn

try:
    from DN_Maintenance.actor.actor_features import actor_feature_dim
except ImportError:  # pragma: no cover - fallback for direct script execution
    from actor.actor_features import actor_feature_dim


class CandidateActorNetwork(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x).squeeze(-1)


class CandidateActorService:
    STRUCTURED_ACTOR_VERSION = "structured_candidate_actor_v2_bundle_reranker"

    def __init__(self, checkpoint_path: Optional[str] = None, enable_structured_rerank: bool = False):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.input_dim = actor_feature_dim()
        self.model = CandidateActorNetwork(self.input_dim).to(self.device)
        self.enable_structured_rerank = bool(enable_structured_rerank)
        self.metadata: Dict[str, Any] = {
            "actor_version": "candidate_actor_v1_untrained",
            "feature_version": "structured_candidate_actor_features_v2",
            "method_family": "Hierarchical Safe Structured Candidate-Selection RL",
            "trained": False,
        }
        if checkpoint_path:
            self.load(checkpoint_path)

    def load(self, checkpoint_path: str) -> None:
        checkpoint_dir = Path(checkpoint_path)
        state_path = checkpoint_dir / "actor_model.pt"
        metadata_path = checkpoint_dir / "actor_metadata.json"
        if not state_path.exists():
            return
        state = torch.load(state_path, map_location=self.device)
        self.input_dim = int(state.get("input_dim", self.input_dim))
        self.model = CandidateActorNetwork(self.input_dim).to(self.device)
        self.model.load_state_dict(state["model"])
        self.model.eval()
        if metadata_path.exists():
            self.metadata.update(json.loads(metadata_path.read_text(encoding="utf-8")))
        self.metadata["trained"] = True

    @property
    def actor_version(self) -> str:
        base_version = str(self.metadata.get("actor_version", "candidate_actor_v1_untrained"))
        if not self.enable_structured_rerank:
            return base_version
        if base_version == self.STRUCTURED_ACTOR_VERSION:
            return base_version
        return f"{self.STRUCTURED_ACTOR_VERSION}+{base_version}"

    def score_feature_rows(self, feature_rows: Iterable[List[float]]) -> List[Dict[str, float]]:
        rows = []
        for row in feature_rows:
            values = list(row)
            if len(values) < self.input_dim:
                values = values + [0.0] * (self.input_dim - len(values))
            elif len(values) > self.input_dim:
                values = values[: self.input_dim]
            rows.append(values)
        if not rows:
            return []
        with torch.no_grad():
            tensor = torch.tensor(rows, dtype=torch.float32, device=self.device)
            raw_scores = self.model(tensor).detach().cpu().numpy()
        results: List[Dict[str, float]] = []
        for score in raw_scores:
            probability = float(torch.sigmoid(torch.tensor(float(score))).item())
            confidence = abs(probability - 0.5) * 2.0
            results.append(
                {
                    "actor_score": float(score),
                    "actor_probability": probability,
                    "actor_confidence": float(confidence),
                }
            )
        return results

    def _structured_bonus(self, payload: Dict[str, Any]) -> float:
        features = dict((payload.get("actor_features") or {}).get("candidate_bundle_features") or {})
        overlap = float(features.get("overlap_count_norm", 0.0) or 0.0)
        same_feeder = float(features.get("same_feeder_overlap_norm", 0.0) or 0.0)
        loading = float(features.get("local_max_loading_proxy", 0.0) or 0.0)
        voltage = float(features.get("local_min_voltage_proxy", 1.0) or 1.0)
        convergence = float(features.get("precheck_convergence_proxy", 0.0) or 0.0)
        transfer_complexity = float(features.get("switch_op_count_norm", 0.0) or 0.0)
        slot_load = float(features.get("slot_load_score_norm", 0.0) or 0.0)
        skip = float(features.get("is_skip", 0.0) or 0.0)

        overload_excess = max(0.0, loading - 0.50)
        low_voltage_gap = max(0.0, 0.93 - voltage) / 0.10
        bonus = (
            0.050 * convergence
            + 0.020 * slot_load
            - 0.070 * overload_excess
            - 0.050 * min(low_voltage_gap, 1.0)
            - 0.035 * overlap
            - 0.025 * same_feeder
            - 0.020 * transfer_complexity
            - 0.090 * skip
        )
        return max(-0.18, min(float(bonus), 0.10))

    def score_candidate_payloads(self, candidate_payloads: Iterable[Dict[str, Any]]) -> List[Dict[str, float]]:
        payloads = list(candidate_payloads)
        base_outputs = self.score_feature_rows(
            [(payload.get("actor_features") or {}).get("numeric_vector") or [] for payload in payloads]
        )
        results: List[Dict[str, float]] = []
        for payload, base_output in zip(payloads, base_outputs):
            model_score = float(base_output.get("actor_score", 0.0))
            structured_bonus = self._structured_bonus(payload) if self.enable_structured_rerank else 0.0
            actor_score = float(model_score + structured_bonus)
            probability = 1.0 / (1.0 + math.exp(-max(min(actor_score, 12.0), -12.0)))
            confidence = abs(probability - 0.5) * 2.0
            results.append(
                {
                    "actor_score": actor_score,
                    "model_actor_score": model_score,
                    "structured_actor_bonus": float(structured_bonus),
                    "actor_probability": float(probability),
                    "actor_confidence": float(confidence),
                    "actor_method": self.STRUCTURED_ACTOR_VERSION if self.enable_structured_rerank else "candidate_actor_v1_mlp_plain_bundle_features",
                }
            )
        return results
