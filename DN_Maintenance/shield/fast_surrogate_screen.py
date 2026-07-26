from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import torch
from torch import nn


class SurrogateRiskNetwork(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.converge_head = nn.Linear(32, 1)
        self.voltage_head = nn.Linear(32, 1)
        self.overload_head = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        hidden = self.backbone(x)
        return {
            "converge_logit": self.converge_head(hidden).squeeze(-1),
            "voltage_risk": torch.sigmoid(self.voltage_head(hidden).squeeze(-1)),
            "overload_risk": torch.sigmoid(self.overload_head(hidden).squeeze(-1)),
        }


class FastSurrogateScreen:
    VERSION = "fast_surrogate_screen_v1"

    def __init__(self, checkpoint_path: Optional[str] = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.input_dim = 0
        self.model: Optional[SurrogateRiskNetwork] = None
        self.metadata: Dict[str, Any] = {
            "surrogate_version": "proxy_physics_v1",
            "trained": False,
        }
        if checkpoint_path:
            self.load(checkpoint_path)

    def load(self, checkpoint_path: str) -> None:
        checkpoint_dir = Path(checkpoint_path)
        model_path = checkpoint_dir / "surrogate_model.pt"
        metadata_path = checkpoint_dir / "surrogate_metadata.json"
        if not model_path.exists():
            return
        state = torch.load(model_path, map_location=self.device)
        self.input_dim = int(state["input_dim"])
        self.model = SurrogateRiskNetwork(self.input_dim).to(self.device)
        self.model.load_state_dict(state["model"])
        self.model.eval()
        if metadata_path.exists():
            self.metadata.update(json.loads(metadata_path.read_text(encoding="utf-8")))
        self.metadata["trained"] = True

    @property
    def surrogate_version(self) -> str:
        return str(self.metadata.get("surrogate_version", "proxy_physics_v1"))

    def _heuristic_predict(self, structured: Dict[str, Any]) -> Dict[str, float]:
        converge_prob = float(structured.get("precheck_convergence_proxy", 0.5))
        local_min_voltage = float(structured.get("local_min_voltage_proxy", 1.0))
        local_max_loading = float(structured.get("local_max_loading_proxy", 0.0))
        conflict_count = float(structured.get("partial_schedule_conflict_count", 0.0))
        voltage_risk = max(0.0, min((abs(local_min_voltage - 1.0) - 0.01) / 0.06, 1.0))
        overload_risk = max(0.0, min((local_max_loading - 95.0) / 55.0, 1.0))
        confidence = max(0.0, min(max(abs(converge_prob - 0.5) * 2.0, voltage_risk, overload_risk, conflict_count / 4.0), 1.0))
        return {
            "converge_prob": float(converge_prob),
            "voltage_risk": float(voltage_risk),
            "overload_risk": float(overload_risk),
            "surrogate_confidence": float(confidence),
        }

    def predict_rows(self, feature_rows: Iterable[List[float]], structured_rows: Iterable[Dict[str, Any]]) -> List[Dict[str, float]]:
        rows = []
        for row in feature_rows:
            values = list(row)
            if self.model is not None:
                if len(values) < self.input_dim:
                    values = values + [0.0] * (self.input_dim - len(values))
                elif len(values) > self.input_dim:
                    values = values[: self.input_dim]
            rows.append(values)
        structured_list = [dict(item) for item in structured_rows]
        if not rows:
            return []
        if self.model is None:
            return [self._heuristic_predict(structured) for structured in structured_list]
        with torch.no_grad():
            tensor = torch.tensor(rows, dtype=torch.float32, device=self.device)
            outputs = self.model(tensor)
            converge_prob = torch.sigmoid(outputs["converge_logit"]).detach().cpu().numpy()
            voltage_risk = outputs["voltage_risk"].detach().cpu().numpy()
            overload_risk = outputs["overload_risk"].detach().cpu().numpy()
        results: List[Dict[str, float]] = []
        for idx in range(len(rows)):
            confidence = max(abs(float(converge_prob[idx]) - 0.5) * 2.0, float(voltage_risk[idx]), float(overload_risk[idx]))
            results.append(
                {
                    "converge_prob": float(converge_prob[idx]),
                    "voltage_risk": float(voltage_risk[idx]),
                    "overload_risk": float(overload_risk[idx]),
                    "surrogate_confidence": float(min(max(confidence, 0.0), 1.0)),
                }
            )
        return results

    def filter_candidates(
        self,
        candidate_payloads: List[Dict[str, Any]],
        reserve_top_k: int = 2,
        convergence_threshold: float = 0.35,
        risk_threshold: float = 0.85,
    ) -> Dict[str, Any]:
        feature_rows = [payload["actor_features"]["numeric_vector"] for payload in candidate_payloads]
        structured_rows = [payload["actor_features"]["structured_context"] for payload in candidate_payloads]
        predictions = self.predict_rows(feature_rows, structured_rows)
        ranked_items = []
        kept = []
        rejected = []
        for payload, pred in zip(candidate_payloads, predictions):
            combined = float(pred["converge_prob"] - 0.45 * pred["voltage_risk"] - 0.55 * pred["overload_risk"])
            item = {
                **payload,
                "surrogate": pred,
                "surrogate_score": combined,
            }
            ranked_items.append(item)
            if payload["candidate"].get("is_skip", False):
                kept.append(item)
                continue
            if pred["converge_prob"] >= convergence_threshold and max(pred["voltage_risk"], pred["overload_risk"]) <= risk_threshold:
                kept.append(item)
            else:
                rejected.append(item)
        if len(kept) < reserve_top_k:
            ranked_items.sort(key=lambda item: item["surrogate_score"], reverse=True)
            for item in ranked_items:
                if item in kept:
                    continue
                kept.append(item)
                if len(kept) >= reserve_top_k:
                    break
        return {
            "kept": kept,
            "rejected": rejected,
            "shield_filtered_count": int(len(rejected)),
            "surrogate_version": self.surrogate_version,
        }
