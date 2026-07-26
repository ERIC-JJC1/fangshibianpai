#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLM-4-9B-Chat adapter for the existing progress-critic sidecar flow."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional


CURRENT_DIR = Path(__file__).resolve().parent
DN_DIR = CURRENT_DIR.parent
PROJECT_ROOT = DN_DIR.parent
LLM_DIR = PROJECT_ROOT / "LLM_GP_Project"

for path in (DN_DIR, PROJECT_ROOT, LLM_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from contrastive_discriminator_service import ContrastiveDiscriminatorService  # noqa: E402


DEFAULT_GLM4_MODEL_ID = "zai-org/glm-4-9b-chat-hf"
DEFAULT_GLM4_REVISION = "8599336fc6c125203efb2360bfaf4c80eef1d1bf"


class GLM4ProgressCriticBackend(ContrastiveDiscriminatorService):
    """Drop-in backend with the same methods used by CandidateScorer."""

    backend_type = "glm4_9b_chat_hf_progress_critic"

    def __init__(
        self,
        model_path: str,
        base_model_path: Optional[str] = None,
    ) -> None:
        resolved_base = (
            base_model_path
            or os.getenv("DN_GLM4_BASE_MODEL_PATH")
            or os.getenv("DN_GLM4_BASE_MODEL_ID")
        )
        super().__init__(model_path=model_path, base_model_path=resolved_base)
        self.backend_type = str(self.model_metadata.get("backend_type") or self.backend_type)
        self.model_metadata["backend_type"] = self.backend_type
        self.model_metadata.setdefault("base_model_id", DEFAULT_GLM4_MODEL_ID)
        self.model_metadata.setdefault("base_model_revision", DEFAULT_GLM4_REVISION)
