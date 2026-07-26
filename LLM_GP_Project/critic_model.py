#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared critic model definitions for legacy and v2 physics critics."""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class LegacyContrastiveDiscriminator(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
        self.hidden_size = base_model.config.hidden_size
        self.projection_head = nn.Sequential(
            nn.Linear(self.hidden_size, 512),
            nn.ReLU(),
            nn.Linear(512, 128),
        )
        self.score_head = nn.Sequential(
            nn.Linear(self.hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
        )
        self.converge_head = nn.Sequential(
            nn.Linear(self.hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )
        self.voltage_head = nn.Sequential(
            nn.Linear(self.hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
        )

    def _pooled_output(self, input_ids, attention_mask):
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        last_hidden = outputs.hidden_states[-1]
        mask = attention_mask.unsqueeze(-1)
        pooled_output = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1)
        return pooled_output.to(torch.float32)

    def forward(self, input_ids, attention_mask):
        pooled_output = self._pooled_output(input_ids, attention_mask)
        projection = F.normalize(self.projection_head(pooled_output), dim=-1)
        score = self.score_head(pooled_output).squeeze(-1)
        converged = self.converge_head(pooled_output).squeeze(-1)
        voltage = self.voltage_head(pooled_output).squeeze(-1)
        return projection, score, converged, voltage


class CriticV2MultiHead(nn.Module):
    def __init__(self, base_model, structured_dim: int):
        super().__init__()
        self.base_model = base_model
        self.hidden_size = base_model.config.hidden_size
        self.structured_dim = int(structured_dim)

        self.text_adapter = nn.Sequential(
            nn.Linear(self.hidden_size, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
        )
        self.structured_branch = nn.Sequential(
            nn.Linear(self.structured_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(128, 96),
            nn.ReLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(256 + 96, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.projection_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
        )
        self.total_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(128, 1),
        )
        self.convergence_risk_head = nn.Sequential(
            nn.Linear(256, 96),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(96, 1),
            nn.Sigmoid(),
        )
        self.voltage_risk_head = nn.Sequential(
            nn.Linear(256, 96),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(96, 1),
            nn.Sigmoid(),
        )
        self.overload_risk_head = nn.Sequential(
            nn.Linear(256, 96),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(96, 1),
            nn.Sigmoid(),
        )
        self.schedule_conflict_head = nn.Sequential(
            nn.Linear(256, 96),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(96, 1),
            nn.Sigmoid(),
        )

    def _pooled_output(self, input_ids, attention_mask):
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        last_hidden = outputs.hidden_states[-1]
        mask = attention_mask.unsqueeze(-1)
        pooled_output = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1)
        return pooled_output.to(torch.float32)

    def forward(self, input_ids, attention_mask, structured_features):
        pooled_output = self._pooled_output(input_ids, attention_mask)
        text_hidden = self.text_adapter(pooled_output)
        structured_hidden = self.structured_branch(structured_features.to(torch.float32))
        fused = self.fusion(torch.cat([text_hidden, structured_hidden], dim=-1))
        projection = F.normalize(self.projection_head(fused), dim=-1)
        total_score = self.total_head(fused).squeeze(-1)
        convergence_risk = self.convergence_risk_head(fused).squeeze(-1)
        voltage_risk = self.voltage_risk_head(fused).squeeze(-1)
        overload_risk = self.overload_risk_head(fused).squeeze(-1)
        schedule_conflict_risk = self.schedule_conflict_head(fused).squeeze(-1)
        return {
            "projection": projection,
            "total_score": total_score,
            "convergence_risk": convergence_risk,
            "voltage_risk": voltage_risk,
            "overload_risk": overload_risk,
            "schedule_conflict_risk": schedule_conflict_risk,
        }


def export_legacy_heads_state(model: LegacyContrastiveDiscriminator) -> Dict[str, Any]:
    return {
        "projection_head": model.projection_head.state_dict(),
        "score_head": model.score_head.state_dict(),
        "converge_head": model.converge_head.state_dict(),
        "voltage_head": model.voltage_head.state_dict(),
    }


def export_v2_heads_state(model: CriticV2MultiHead) -> Dict[str, Any]:
    return {
        "projection_head": model.projection_head.state_dict(),
        "text_adapter": model.text_adapter.state_dict(),
        "structured_branch": model.structured_branch.state_dict(),
        "fusion": model.fusion.state_dict(),
        "total_head": model.total_head.state_dict(),
        "convergence_risk_head": model.convergence_risk_head.state_dict(),
        "voltage_risk_head": model.voltage_risk_head.state_dict(),
        "overload_risk_head": model.overload_risk_head.state_dict(),
        "schedule_conflict_head": model.schedule_conflict_head.state_dict(),
        "structured_dim": model.structured_dim,
    }


def load_legacy_heads_state(model: LegacyContrastiveDiscriminator, heads_state: Dict[str, Any]) -> None:
    if "projection_head" in heads_state:
        model.projection_head.load_state_dict(heads_state["projection_head"])
    if "score_head" in heads_state:
        model.score_head.load_state_dict(heads_state["score_head"])
    if "converge_head" in heads_state:
        model.converge_head.load_state_dict(heads_state["converge_head"])
    if "voltage_head" in heads_state:
        model.voltage_head.load_state_dict(heads_state["voltage_head"])


def load_v2_heads_state(model: CriticV2MultiHead, heads_state: Dict[str, Any]) -> None:
    for key in (
        "projection_head",
        "text_adapter",
        "structured_branch",
        "fusion",
        "total_head",
        "convergence_risk_head",
        "voltage_risk_head",
        "overload_risk_head",
        "schedule_conflict_head",
    ):
        if key in heads_state:
            getattr(model, key).load_state_dict(heads_state[key])
