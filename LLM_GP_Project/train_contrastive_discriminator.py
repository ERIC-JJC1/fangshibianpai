#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train the contrastive discriminator on either legacy convergence labels or plan-context preference data."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import types
import importlib.machinery
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from sklearn.metrics import roc_curve as _sklearn_roc_curve  # noqa: F401
except Exception:
    sklearn = types.ModuleType("sklearn")
    sklearn.__spec__ = importlib.machinery.ModuleSpec("sklearn", loader=None)
    metrics = types.ModuleType("sklearn.metrics")
    metrics.__spec__ = importlib.machinery.ModuleSpec("sklearn.metrics", loader=None)

    def roc_curve(*args, **kwargs):
        raise RuntimeError("roc_curve mock should not be called during LoRA training")

    metrics.roc_curve = roc_curve
    sklearn.metrics = metrics
    sys.modules["sklearn"] = sklearn
    sys.modules["sklearn.metrics"] = metrics

from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

from critic_model import CriticV2MultiHead, export_v2_heads_state
from DN_Maintenance.utils.llm_context import (
    compute_risk_assessment,
    structured_numeric_dim,
)


DEFAULT_DATA_PATH = "../dataset_multitask_v4.csv"
DEFAULT_MODEL_PATH = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"
DEFAULT_OUTPUT_DIR = "checkpoints/contrastive_discriminator"

BATCH_SIZE = 8
EPOCHS = 3
LEARNING_RATE = 2e-4
MAX_SEQ_LEN = 128
GRADIENT_ACCUMULATION_STEPS = 4
TEMPERATURE = 0.1
LORA_R = 8
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train contrastive discriminator with legacy or plan-preference data")
    parser.add_argument("--data-path", default=DEFAULT_DATA_PATH)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--mode",
        choices=["legacy_contrastive", "plan_preference", "mixed_physics_preference", "physics_preserving_preference", "critic_v2_multitask"],
        default=None,
        help="Alias of --dataset-format for newer training modes.",
    )
    parser.add_argument(
        "--dataset-format",
        choices=["auto", "legacy_contrastive", "plan_preference", "mixed_physics_preference", "physics_preserving_preference", "critic_v2_multitask"],
        default="auto",
    )
    parser.add_argument("--legacy-data-path", default=None)
    parser.add_argument("--preference-data-path", default=None)
    parser.add_argument("--legacy-max-rows", type=int, default=None)
    parser.add_argument("--preference-max-rows", type=int, default=None)
    parser.add_argument("--legacy-loss-weight", type=float, default=1.0)
    parser.add_argument("--preference-loss-weight", type=float, default=1.0)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--teacher-ckpt", default=None)
    parser.add_argument("--teacher-base-model-path", default=None)
    parser.add_argument("--teacher-device", default=None, help="Optional device for the teacher model, e.g. cuda:1 or cpu.")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--freeze-physics-heads", action="store_true")
    parser.add_argument("--distill-weight", type=float, default=0.6)
    parser.add_argument("--pref-weight", type=float, default=1.0)
    parser.add_argument("--anchor-weight", type=float, default=0.4)
    parser.add_argument("--risk-loss-weight", type=float, default=1.0)
    parser.add_argument("--rank-loss-weight", type=float, default=1.0)
    parser.add_argument("--consistency-weight", type=float, default=0.2)
    parser.add_argument("--convergence-head-weight", type=float, default=1.0)
    parser.add_argument("--voltage-head-weight", type=float, default=1.0)
    parser.add_argument("--overload-head-weight", type=float, default=2.5)
    parser.add_argument("--schedule-conflict-head-weight", type=float, default=1.0)
    parser.add_argument("--total-head-weight", type=float, default=0.8)
    parser.add_argument("--overload-aux-weight", type=float, default=0.8)
    parser.add_argument("--hard-negative-weight", type=float, default=1.5)
    parser.add_argument("--overload-hard-negative-weight", type=float, default=2.0)
    parser.add_argument("--use-multihead-risk", action="store_true")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--max-seq-len", type=int, default=MAX_SEQ_LEN)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=GRADIENT_ACCUMULATION_STEPS)
    parser.add_argument("--lora-target-modules", default="q_proj,k_proj,v_proj,o_proj")
    parser.add_argument("--use-dora", action="store_true", help="Use DoRA weight-decomposed LoRA adapters when supported by PEFT.")
    parser.add_argument("--use-rslora", action="store_true", help="Use rank-stabilized LoRA scaling when supported by PEFT.")
    parser.add_argument("--lora-init", default="true", help="PEFT init_lora_weights value, e.g. true, gaussian, pissa.")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--base-model-id", default=None)
    parser.add_argument("--base-model-revision", default=None)
    parser.add_argument("--backend-type", default=None)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.mode:
        args.dataset_format = args.mode
    return args


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_csv_rows(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class LegacyContrastiveDataset(Dataset):
    def __init__(self, rows: List[Dict[str, str]], tokenizer, max_len: int):
        self.rows = list(rows)
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.success_rows = [row for row in self.rows if float(row["converged"]) == 1.0]
        self.fail_rows = [row for row in self.rows if float(row["converged"]) == 0.0]
        if not self.success_rows or not self.fail_rows:
            raise ValueError("Legacy contrastive dataset requires both converged and failed samples.")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str]:
        anchor = self.rows[idx]
        anchor_prompt = anchor["prompt"]
        anchor_converged = float(anchor["converged"])
        anchor_voltage = float(anchor["min_voltage"])

        if anchor_converged == 1.0:
            normalized_voltage = np.clip((anchor_voltage - 0.9) / 0.15, 0.0, 1.0)
            anchor_score = 0.8 + normalized_voltage * 0.2
            ranked = sorted(
                self.success_rows,
                key=lambda row: abs(float(row["min_voltage"]) - anchor_voltage),
            )
            candidates = ranked[: min(100, len(ranked))]
            positive_prompt = random.choice(candidates)["prompt"]
            negative_prompt = random.choice(self.fail_rows)["prompt"]
        else:
            anchor_score = 0.0
            positive_prompt = random.choice(self.fail_rows)["prompt"]
            negative_prompt = random.choice(self.success_rows)["prompt"]

        return {
            "anchor_prompt": anchor_prompt,
            "positive_prompt": positive_prompt,
            "negative_prompt": negative_prompt,
            "anchor_score": torch.tensor(anchor_score, dtype=torch.float32),
            "anchor_converged": torch.tensor(anchor_converged, dtype=torch.float32),
            "anchor_voltage": torch.tensor(anchor_voltage, dtype=torch.float32),
        }


def collate_legacy(batch, tokenizer, max_len: int):
    anchor_prompts = [item["anchor_prompt"] for item in batch]
    positive_prompts = [item["positive_prompt"] for item in batch]
    negative_prompts = [item["negative_prompt"] for item in batch]
    anchor_scores = torch.stack([item["anchor_score"] for item in batch])
    anchor_converged = torch.stack([item["anchor_converged"] for item in batch])
    anchor_voltage = torch.stack([item["anchor_voltage"] for item in batch])
    encodings = tokenizer(
        anchor_prompts + positive_prompts + negative_prompts,
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    return {
        "input_ids": encodings["input_ids"],
        "attention_mask": encodings["attention_mask"],
        "batch_size": len(batch),
        "anchor_scores": anchor_scores,
        "anchor_converged": anchor_converged,
        "anchor_voltage": anchor_voltage,
    }


class PlanPreferenceDataset(Dataset):
    def __init__(self, rows: List[Dict[str, str]]):
        self.rows = list(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, str | torch.Tensor]:
        row = self.rows[idx]
        reward_gap = float(row.get("preferred_reward_delta", 0.0)) - float(row.get("rejected_reward_delta", 0.0))
        margin = max(0.05, min(abs(reward_gap), 1.0))
        return {
            "preferred_prompt": row["preferred_prompt"],
            "rejected_prompt": row["rejected_prompt"],
            "margin": torch.tensor(margin, dtype=torch.float32),
        }


class CriticV2Dataset(Dataset):
    def __init__(self, rows: List[Dict[str, str]]):
        self.rows = list(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.rows[idx]
        preferred_structured = json.loads(row["preferred_numeric_vector_json"])
        rejected_structured = json.loads(row["rejected_numeric_vector_json"])
        pair_margin = max(0.05, min(float(row.get("pair_strength", 0.2)), 1.5))
        return {
            "preferred_prompt": row["preferred_prompt"],
            "rejected_prompt": row["rejected_prompt"],
            "preferred_context_json": row["preferred_context_json"],
            "rejected_context_json": row["rejected_context_json"],
            "preferred_structured": torch.tensor(preferred_structured, dtype=torch.float32),
            "rejected_structured": torch.tensor(rejected_structured, dtype=torch.float32),
            "pair_margin": torch.tensor(pair_margin, dtype=torch.float32),
            "preferred_targets": torch.tensor([
                float(row["preferred_convergence_risk_target"]),
                float(row["preferred_voltage_risk_target"]),
                float(row["preferred_overload_risk_target"]),
                float(row["preferred_schedule_conflict_target"]),
                float(row["preferred_total_safety_target"]),
            ], dtype=torch.float32),
            "rejected_targets": torch.tensor([
                float(row["rejected_convergence_risk_target"]),
                float(row["rejected_voltage_risk_target"]),
                float(row["rejected_overload_risk_target"]),
                float(row["rejected_schedule_conflict_target"]),
                float(row["rejected_total_safety_target"]),
            ], dtype=torch.float32),
            "hard_negative_type": row.get("hard_negative_type", ""),
        }


def collate_preference(batch, tokenizer, max_len: int):
    preferred_prompts = [item["preferred_prompt"] for item in batch]
    rejected_prompts = [item["rejected_prompt"] for item in batch]
    margins = torch.stack([item["margin"] for item in batch])
    encodings = tokenizer(
        preferred_prompts + rejected_prompts,
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    return {
        "input_ids": encodings["input_ids"],
        "attention_mask": encodings["attention_mask"],
        "batch_size": len(batch),
        "margins": margins,
    }


def collate_critic_v2(batch, tokenizer, max_len: int):
    preferred_prompts = [item["preferred_prompt"] for item in batch]
    rejected_prompts = [item["rejected_prompt"] for item in batch]
    encodings = tokenizer(
        preferred_prompts + rejected_prompts,
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    return {
        "input_ids": encodings["input_ids"],
        "attention_mask": encodings["attention_mask"],
        "batch_size": len(batch),
        "pair_margins": torch.stack([item["pair_margin"] for item in batch]),
        "preferred_structured": torch.stack([item["preferred_structured"] for item in batch]),
        "rejected_structured": torch.stack([item["rejected_structured"] for item in batch]),
        "preferred_targets": torch.stack([item["preferred_targets"] for item in batch]),
        "rejected_targets": torch.stack([item["rejected_targets"] for item in batch]),
        "preferred_context_json": [item["preferred_context_json"] for item in batch],
        "rejected_context_json": [item["rejected_context_json"] for item in batch],
        "hard_negative_type": [item["hard_negative_type"] for item in batch],
    }


class ContrastiveDiscriminator(nn.Module):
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

    def forward(self, input_ids, attention_mask):
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        last_hidden = outputs.hidden_states[-1]
        mask = attention_mask.unsqueeze(-1)
        pooled_output = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1)
        pooled_output = pooled_output.to(torch.float32)
        projection = F.normalize(self.projection_head(pooled_output), dim=-1)
        score = self.score_head(pooled_output).squeeze(-1)
        converged = self.converge_head(pooled_output).squeeze(-1)
        voltage = self.voltage_head(pooled_output).squeeze(-1)
        return projection, score, converged, voltage


def contrastive_loss(anchor_proj, positive_proj, negative_proj, temperature: float = TEMPERATURE):
    pos_sim = torch.sum(anchor_proj * positive_proj, dim=-1) / temperature
    neg_sim = torch.sum(anchor_proj * negative_proj, dim=-1) / temperature
    logits = torch.cat([pos_sim.unsqueeze(1), neg_sim.unsqueeze(1)], dim=1)
    labels = torch.zeros(anchor_proj.size(0), dtype=torch.long, device=anchor_proj.device)
    return F.cross_entropy(logits, labels)


def pairwise_margin_loss(preferred_scores, rejected_scores, margins):
    return F.relu(margins - (preferred_scores - rejected_scores)).mean()


def resolve_dataset_format(rows: List[Dict[str, str]], requested_format: str) -> str:
    if requested_format != "auto":
        return requested_format
    columns = set(rows[0].keys()) if rows else set()
    if {
        "preferred_numeric_vector_json",
        "rejected_numeric_vector_json",
        "preferred_convergence_risk_target",
        "rejected_convergence_risk_target",
    }.issubset(columns):
        return "critic_v2_multitask"
    if {"preferred_prompt", "rejected_prompt"}.issubset(columns):
        return "plan_preference"
    if {"prompt", "converged", "min_voltage"}.issubset(columns):
        return "legacy_contrastive"
    raise ValueError("Could not auto-detect dataset format from CSV columns.")


def limit_rows(rows: List[Dict[str, str]], max_rows: int | None, seed: int) -> List[Dict[str, str]]:
    rows = list(rows)
    if max_rows is None or len(rows) <= max_rows:
        return rows
    rng = random.Random(seed)
    return rng.sample(rows, max_rows)


def split_rows(rows: List[Dict[str, str]], val_ratio: float, seed: int) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    rows = list(rows)
    if len(rows) <= 1 or val_ratio <= 0:
        return rows, rows
    if len(rows) == 2:
        return rows[:1], rows[1:]
    rng = random.Random(seed)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    val_size = max(1, int(round(len(shuffled) * val_ratio)))
    val_size = min(val_size, len(shuffled) - 1)
    return shuffled[val_size:], shuffled[:val_size]


def _load_peft_checkpoint(base_model, checkpoint_path: str):
    from peft import PeftModel

    checkpoint_path = os.path.abspath(checkpoint_path)
    try:
        return PeftModel.from_pretrained(base_model, checkpoint_path, is_trainable=True)
    except TypeError:
        model = PeftModel.from_pretrained(base_model, checkpoint_path)
        for _, param in model.named_parameters():
            if "lora_" in _:
                param.requires_grad = True
        return model


def _load_peft_checkpoint_eval(base_model, checkpoint_path: str):
    from peft import PeftModel

    checkpoint_path = os.path.abspath(checkpoint_path)
    return PeftModel.from_pretrained(base_model, checkpoint_path)


def _load_heads_if_present(model, checkpoint_path: str, map_location=None) -> None:
    heads_path = os.path.join(checkpoint_path, "heads.pth")
    if not os.path.exists(heads_path):
        return
    heads_state = torch.load(heads_path, map_location=map_location or DEVICE)
    model.projection_head.load_state_dict(heads_state["projection_head"])
    model.score_head.load_state_dict(heads_state["score_head"])
    model.converge_head.load_state_dict(heads_state["converge_head"])
    model.voltage_head.load_state_dict(heads_state["voltage_head"])


def _module_device(model: nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return DEVICE


def _resolve_lora_target_modules(base_model, requested: str) -> List[str]:
    requested = str(requested or "").strip()
    if requested and requested.lower() != "auto":
        return [item.strip() for item in requested.split(",") if item.strip()]
    module_names = {name.rsplit(".", 1)[-1] for name, _ in base_model.named_modules()}
    for group in (
        ["q_proj", "k_proj", "v_proj", "o_proj"],
        ["query_key_value", "dense"],
        ["query", "key", "value", "dense"],
    ):
        matched = [name for name in group if name in module_names]
        if matched:
            return matched
    return ["q_proj", "k_proj", "v_proj", "o_proj"]


def _apply_memory_options(base_model, args: argparse.Namespace) -> None:
    if args.gradient_checkpointing and hasattr(base_model, "gradient_checkpointing_enable"):
        base_model.gradient_checkpointing_enable()
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()
        if hasattr(base_model, "config"):
            base_model.config.use_cache = False


def _resolve_lora_init(value: str):
    normalized = str(value or "true").strip()
    if normalized.lower() in {"true", "1", "yes"}:
        return True
    if normalized.lower() in {"false", "0", "no"}:
        return False
    return normalized


def _build_lora_config(base_model, args: argparse.Namespace) -> LoraConfig:
    return LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=_resolve_lora_target_modules(base_model, args.lora_target_modules),
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        use_dora=bool(args.use_dora),
        use_rslora=bool(args.use_rslora),
        init_lora_weights=_resolve_lora_init(args.lora_init),
    )


def build_model(args: argparse.Namespace):
    tokenizer_source = args.init_checkpoint if args.init_checkpoint else args.model_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )
    _apply_memory_options(base_model, args)
    base_model = base_model.to(DEVICE)
    if args.init_checkpoint:
        base_model = _load_peft_checkpoint(base_model, args.init_checkpoint)
    else:
        base_model = get_peft_model(base_model, _build_lora_config(base_model, args))
    model = ContrastiveDiscriminator(base_model).to(DEVICE)
    if args.init_checkpoint:
        _load_heads_if_present(model, args.init_checkpoint)
    if args.freeze_backbone:
        for parameter in model.base_model.parameters():
            parameter.requires_grad = False
        for parameter in model.projection_head.parameters():
            parameter.requires_grad = False
    if args.freeze_physics_heads:
        for parameter in model.converge_head.parameters():
            parameter.requires_grad = False
        for parameter in model.voltage_head.parameters():
            parameter.requires_grad = False
    base_model.print_trainable_parameters()
    return tokenizer, base_model, model


def build_teacher_model(args: argparse.Namespace):
    teacher_ckpt = args.teacher_ckpt or args.init_checkpoint
    if not teacher_ckpt:
        raise ValueError("physics_preserving_preference requires --teacher-ckpt or --init-checkpoint")
    teacher_model_path = args.teacher_base_model_path or args.model_path
    teacher_device = torch.device(args.teacher_device) if args.teacher_device else DEVICE
    teacher_dtype = torch.bfloat16 if str(teacher_device).startswith("cuda") else torch.float32
    metadata_path = os.path.join(teacher_ckpt, "model_metadata.json")
    if args.teacher_base_model_path is None and os.path.exists(metadata_path):
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            teacher_model_path = metadata.get("base_model_path") or metadata.get("base_model_id") or teacher_model_path
        except Exception:
            pass
    base_model = AutoModelForCausalLM.from_pretrained(
        teacher_model_path,
        trust_remote_code=True,
        torch_dtype=teacher_dtype,
    )
    _apply_memory_options(base_model, args)
    base_model = base_model.to(teacher_device)
    teacher_base = _load_peft_checkpoint_eval(base_model, teacher_ckpt)
    teacher_model = ContrastiveDiscriminator(teacher_base).to(teacher_device)
    _load_heads_if_present(teacher_model, teacher_ckpt, map_location=teacher_device)
    teacher_model.eval()
    for parameter in teacher_model.parameters():
        parameter.requires_grad = False
    return teacher_model


def build_model_v2(args: argparse.Namespace):
    tokenizer_source = args.init_checkpoint if args.init_checkpoint else args.model_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )
    _apply_memory_options(base_model, args)
    base_model = base_model.to(DEVICE)
    if args.init_checkpoint:
        base_model = _load_peft_checkpoint(base_model, args.init_checkpoint)
    else:
        base_model = get_peft_model(base_model, _build_lora_config(base_model, args))
    model = CriticV2MultiHead(base_model, structured_dim=structured_numeric_dim()).to(DEVICE)
    if args.freeze_backbone:
        for parameter in model.base_model.parameters():
            parameter.requires_grad = False
    base_model.print_trainable_parameters()
    return tokenizer, base_model, model


def save_model(model, base_model, tokenizer, output_dir: str, summary: Dict[str, object]) -> None:
    save_path = os.path.join(output_dir, "best_model")
    os.makedirs(save_path, exist_ok=True)
    base_model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    if summary.get("dataset_format") == "critic_v2_multitask":
        heads_state = export_v2_heads_state(model)
    else:
        heads_state = {
            "projection_head": model.projection_head.state_dict(),
            "score_head": model.score_head.state_dict(),
            "converge_head": model.converge_head.state_dict(),
            "voltage_head": model.voltage_head.state_dict(),
        }
    torch.save(heads_state, os.path.join(save_path, "heads.pth"))
    model_metadata = {
        "dataset_format": summary.get("dataset_format"),
        "supports_physics_heads": bool(summary.get("dataset_format") != "plan_preference"),
        "freeze_backbone": bool(summary.get("freeze_backbone", False)),
        "physics_heads_frozen": bool(summary.get("freeze_physics_heads", False)),
        "use_multihead_risk": bool(summary.get("dataset_format") == "critic_v2_multitask"),
        "structured_dim": int(summary.get("structured_dim", structured_numeric_dim())),
        "base_model_path": summary.get("base_model_path"),
        "base_model_id": summary.get("base_model_id"),
        "base_model_revision": summary.get("base_model_revision"),
        "backend_type": summary.get("backend_type"),
        "lora_target_modules": summary.get("lora_target_modules"),
        "use_dora": bool(summary.get("use_dora", False)),
        "use_rslora": bool(summary.get("use_rslora", False)),
        "lora_init": summary.get("lora_init", "true"),
        "score_semantics": (
            "plan_context_pairwise_preference"
            if summary.get("dataset_format") == "plan_preference"
            else "mixed_physics_preference"
            if summary.get("dataset_format") == "mixed_physics_preference"
            else "physics_preserving_risk_critic"
            if summary.get("dataset_format") == "physics_preserving_preference"
            else "critic_v2_multitask"
            if summary.get("dataset_format") == "critic_v2_multitask"
            else "convergence_voltage_quality"
        ),
    }
    with open(os.path.join(save_path, "model_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(model_metadata, f, ensure_ascii=False, indent=2)
    with open(os.path.join(output_dir, "training_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def write_training_config(args: argparse.Namespace, output_dir: str, dataset_format: str, row_count: int) -> None:
    payload = {
        "dataset_format": dataset_format,
        "data_path": args.data_path,
        "legacy_data_path": args.legacy_data_path,
        "preference_data_path": args.preference_data_path,
        "model_path": args.model_path,
        "init_checkpoint": args.init_checkpoint,
        "teacher_ckpt": args.teacher_ckpt,
        "teacher_base_model_path": args.teacher_base_model_path,
        "teacher_device": args.teacher_device or str(DEVICE),
        "freeze_backbone": bool(args.freeze_backbone),
        "freeze_physics_heads": bool(args.freeze_physics_heads),
        "use_multihead_risk": bool(args.use_multihead_risk),
        "risk_loss_weight": float(args.risk_loss_weight),
        "rank_loss_weight": float(args.rank_loss_weight),
        "distill_weight": float(args.distill_weight),
        "pref_weight": float(args.pref_weight),
        "anchor_weight": float(args.anchor_weight),
        "consistency_weight": float(args.consistency_weight),
        "batch_size": int(args.batch_size),
        "epochs": int(args.epochs),
        "learning_rate": float(args.learning_rate),
        "max_seq_len": int(args.max_seq_len),
        "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
        "lora_rank": int(LORA_R),
        "lora_alpha": int(LORA_ALPHA),
        "lora_dropout": float(LORA_DROPOUT),
        "lora_target_modules": str(args.lora_target_modules),
        "use_dora": bool(args.use_dora),
        "use_rslora": bool(args.use_rslora),
        "lora_init": str(args.lora_init),
        "gradient_checkpointing": bool(args.gradient_checkpointing),
        "base_model_id": args.base_model_id,
        "base_model_revision": args.base_model_revision,
        "backend_type": args.backend_type,
        "val_ratio": float(args.val_ratio),
        "seed": int(args.seed),
        "row_count": int(row_count),
        "structured_dim": int(structured_numeric_dim()) if (args.use_multihead_risk or dataset_format == "critic_v2_multitask") else 0,
        "device": str(DEVICE),
    }
    with open(os.path.join(output_dir, "training_config.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def compute_legacy_batch_loss(model, batch, score_loss_fn, converge_loss_fn, voltage_loss_fn):
    input_ids = batch["input_ids"].to(DEVICE)
    attention_mask = batch["attention_mask"].to(DEVICE)
    batch_size = batch["batch_size"]
    projections, pred_scores, pred_converged, pred_voltage = model(input_ids, attention_mask)
    anchor_proj = projections[:batch_size]
    positive_proj = projections[batch_size:2 * batch_size]
    negative_proj = projections[2 * batch_size:]
    anchor_scores = pred_scores[:batch_size]
    anchor_converged = pred_converged[:batch_size]
    anchor_voltage = pred_voltage[:batch_size]

    target_scores = batch["anchor_scores"].to(DEVICE)
    target_converged = batch["anchor_converged"].to(DEVICE)
    target_voltage = batch["anchor_voltage"].to(DEVICE)

    loss_contrastive = contrastive_loss(anchor_proj, positive_proj, negative_proj)
    loss_score = score_loss_fn(anchor_scores, target_scores)
    loss_converge = converge_loss_fn(anchor_converged, target_converged)
    success_mask = target_converged == 1
    loss_voltage = (
        voltage_loss_fn(anchor_voltage[success_mask], target_voltage[success_mask])
        if success_mask.any()
        else torch.tensor(0.0, device=DEVICE)
    )
    loss_pred = loss_score * 0.5 + loss_converge * 0.3 + loss_voltage * 0.2
    loss = 0.5 * loss_contrastive + 0.5 * loss_pred
    return loss, {
        "contrastive": float(loss_contrastive.detach().item()),
        "score": float(loss_score.detach().item()),
        "converge": float(loss_converge.detach().item()),
        "voltage": float(loss_voltage.detach().item()),
        "total": float(loss.detach().item()),
    }


def compute_preference_batch_loss(model, batch):
    input_ids = batch["input_ids"].to(DEVICE)
    attention_mask = batch["attention_mask"].to(DEVICE)
    batch_size = batch["batch_size"]
    _, pred_scores, _, _ = model(input_ids, attention_mask)
    preferred_scores = pred_scores[:batch_size]
    rejected_scores = pred_scores[batch_size:]
    margins = batch["margins"].to(DEVICE)
    loss = pairwise_margin_loss(preferred_scores, rejected_scores, margins)
    return loss, {"total": float(loss.detach().item())}


def compute_physics_preserving_preference_batch_loss(
    student_model,
    teacher_model,
    batch,
    score_loss_fn,
    voltage_loss_fn,
    args: argparse.Namespace,
):
    input_ids = batch["input_ids"].to(DEVICE)
    attention_mask = batch["attention_mask"].to(DEVICE)
    batch_size = batch["batch_size"]
    _, student_scores, student_converged, student_voltage = student_model(input_ids, attention_mask)
    preferred_scores = student_scores[:batch_size]
    rejected_scores = student_scores[batch_size:]
    margins = batch["margins"].to(DEVICE)
    preference_loss = pairwise_margin_loss(preferred_scores, rejected_scores, margins)

    with torch.no_grad():
        teacher_device = _module_device(teacher_model)
        teacher_input_ids = batch["input_ids"].to(teacher_device)
        teacher_attention_mask = batch["attention_mask"].to(teacher_device)
        _, teacher_scores, teacher_converged, teacher_voltage = teacher_model(teacher_input_ids, teacher_attention_mask)

    anchor_loss = score_loss_fn(student_scores, teacher_scores.detach().to(DEVICE))
    distill_converge_loss = score_loss_fn(student_converged, teacher_converged.detach().to(DEVICE))
    distill_voltage_loss = voltage_loss_fn(student_voltage, teacher_voltage.detach().to(DEVICE))
    distill_loss = 0.5 * distill_converge_loss + 0.5 * distill_voltage_loss

    total_loss = (
        args.pref_weight * preference_loss
        + args.anchor_weight * anchor_loss
        + args.distill_weight * distill_loss
    )
    return total_loss, {
        "preference": float(preference_loss.detach().item()),
        "anchor": float(anchor_loss.detach().item()),
        "distill_converge": float(distill_converge_loss.detach().item()),
        "distill_voltage": float(distill_voltage_loss.detach().item()),
        "distill": float(distill_loss.detach().item()),
        "total": float(total_loss.detach().item()),
    }


def _teacher_targets_from_batch(teacher_model, batch):
    teacher_device = _module_device(teacher_model)
    input_ids = batch["input_ids"].to(teacher_device)
    attention_mask = batch["attention_mask"].to(teacher_device)
    batch_size = batch["batch_size"]
    with torch.no_grad():
        _, teacher_scores, teacher_converged, teacher_voltage = teacher_model(input_ids, attention_mask)
    teacher_scores = teacher_scores.detach().cpu().tolist()
    teacher_converged = teacher_converged.detach().cpu().tolist()
    teacher_voltage = teacher_voltage.detach().cpu().tolist()

    preferred_contexts = [json.loads(item) for item in batch["preferred_context_json"]]
    rejected_contexts = [json.loads(item) for item in batch["rejected_context_json"]]
    preferred_assessments = []
    rejected_assessments = []
    for idx in range(batch_size):
        preferred_assessments.append(
            compute_risk_assessment(
                context=preferred_contexts[idx],
                raw_score=float(teacher_scores[idx]),
                converge_prob=float(teacher_converged[idx]),
                predicted_voltage=float(teacher_voltage[idx]),
                supports_physics_heads=True,
            )
        )
        rejected_assessments.append(
            compute_risk_assessment(
                context=rejected_contexts[idx],
                raw_score=float(teacher_scores[idx + batch_size]),
                converge_prob=float(teacher_converged[idx + batch_size]),
                predicted_voltage=float(teacher_voltage[idx + batch_size]),
                supports_physics_heads=True,
            )
        )
    return preferred_assessments, rejected_assessments


def compute_critic_v2_batch_loss(student_model, teacher_model, batch, args: argparse.Namespace):
    input_ids = batch["input_ids"].to(DEVICE)
    attention_mask = batch["attention_mask"].to(DEVICE)
    batch_size = batch["batch_size"]
    structured_features = torch.cat(
        [
            batch["preferred_structured"].to(DEVICE),
            batch["rejected_structured"].to(DEVICE),
        ],
        dim=0,
    )
    outputs = student_model(input_ids, attention_mask, structured_features)
    total_scores = outputs["total_score"]
    convergence_risk = outputs["convergence_risk"]
    voltage_risk = outputs["voltage_risk"]
    overload_risk = outputs["overload_risk"]
    schedule_conflict_risk = outputs["schedule_conflict_risk"]

    preferred_total = torch.sigmoid(total_scores[:batch_size])
    rejected_total = torch.sigmoid(total_scores[batch_size:])
    pair_margins = batch["pair_margins"].to(DEVICE)
    hard_negative_flags = torch.tensor(
        [float(args.hard_negative_weight) if item and item != "strong_pair" else 1.0 for item in batch["hard_negative_type"]],
        dtype=torch.float32,
        device=DEVICE,
    )
    rank_losses = F.relu(pair_margins - (preferred_total - rejected_total)) * hard_negative_flags
    rank_loss = rank_losses.mean()

    preferred_targets = batch["preferred_targets"].to(DEVICE)
    rejected_targets = batch["rejected_targets"].to(DEVICE)
    risk_targets = torch.cat([preferred_targets, rejected_targets], dim=0)
    risk_preds = torch.stack(
        [
            convergence_risk,
            voltage_risk,
            overload_risk,
            schedule_conflict_risk,
            torch.sigmoid(total_scores),
        ],
        dim=1,
    )
    overload_focus_flags = torch.tensor(
        [
            float(args.overload_hard_negative_weight)
            if ("overload" in str(item).lower() or "failure_seed" in str(item).lower())
            else 1.0
            for item in batch["hard_negative_type"]
        ]
        * 2,
        dtype=torch.float32,
        device=DEVICE,
    )
    head_weights = torch.tensor(
        [
            float(args.convergence_head_weight),
            float(args.voltage_head_weight),
            float(args.overload_head_weight),
            float(args.schedule_conflict_head_weight),
            float(args.total_head_weight),
        ],
        dtype=torch.float32,
        device=DEVICE,
    )
    risk_per_row = ((risk_preds - risk_targets) ** 2 * head_weights).mean(dim=1)
    risk_loss = (risk_per_row * overload_focus_flags).mean()
    overload_aux_loss = (
        ((overload_risk - risk_targets[:, 2]) ** 2) * overload_focus_flags
    ).mean()

    teacher_pref, teacher_rej = _teacher_targets_from_batch(teacher_model, batch)
    teacher_total = torch.tensor(
        [item["safety_score"] for item in teacher_pref] + [item["safety_score"] for item in teacher_rej],
        dtype=torch.float32,
        device=DEVICE,
    )
    teacher_conv = torch.tensor(
        [1.0 - item["converge_prob"] for item in teacher_pref] + [1.0 - item["converge_prob"] for item in teacher_rej],
        dtype=torch.float32,
        device=DEVICE,
    )
    teacher_voltage = torch.tensor(
        [item["predicted_voltage_risk"] for item in teacher_pref] + [item["predicted_voltage_risk"] for item in teacher_rej],
        dtype=torch.float32,
        device=DEVICE,
    )
    teacher_overload = torch.tensor(
        [item["overload_risk"] for item in teacher_pref] + [item["overload_risk"] for item in teacher_rej],
        dtype=torch.float32,
        device=DEVICE,
    )

    anchor_loss = F.mse_loss(torch.sigmoid(total_scores), teacher_total)
    distill_loss = (
        F.mse_loss(convergence_risk, teacher_conv)
        + F.mse_loss(voltage_risk, teacher_voltage)
        + F.mse_loss(overload_risk, teacher_overload)
    ) / 3.0

    consistency_target = (
        0.40 * (1.0 - convergence_risk)
        + 0.22 * (1.0 - voltage_risk)
        + 0.22 * (1.0 - overload_risk)
        + 0.16 * (1.0 - schedule_conflict_risk)
    )
    consistency_loss = F.mse_loss(torch.sigmoid(total_scores), consistency_target)

    total_loss = (
        args.risk_loss_weight * risk_loss
        + args.rank_loss_weight * rank_loss
        + args.anchor_weight * anchor_loss
        + args.distill_weight * distill_loss
        + args.consistency_weight * consistency_loss
        + args.overload_aux_weight * overload_aux_loss
    )
    return total_loss, {
        "risk": float(risk_loss.detach().item()),
        "rank": float(rank_loss.detach().item()),
        "anchor": float(anchor_loss.detach().item()),
        "distill": float(distill_loss.detach().item()),
        "consistency": float(consistency_loss.detach().item()),
        "overload_aux": float(overload_aux_loss.detach().item()),
        "total": float(total_loss.detach().item()),
    }


def cycling_loader(loader: DataLoader) -> Iterable[Dict[str, torch.Tensor]]:
    while True:
        for batch in loader:
            yield batch


def train_legacy(rows: List[Dict[str, str]], args: argparse.Namespace) -> None:
    train_rows, val_rows = split_rows(rows, args.val_ratio, args.seed)
    tokenizer, base_model, model = build_model(args)
    train_dataset = LegacyContrastiveDataset(train_rows, tokenizer, args.max_seq_len)
    val_dataset = LegacyContrastiveDataset(val_rows, tokenizer, args.max_seq_len)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_legacy(batch, tokenizer, args.max_seq_len),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_legacy(batch, tokenizer, args.max_seq_len),
    )

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
    grad_accum = max(int(args.gradient_accumulation_steps), 1)
    num_training_steps = max(len(train_loader) * args.epochs // grad_accum, 1)
    scheduler = get_scheduler(
        name="cosine",
        optimizer=optimizer,
        num_warmup_steps=max(num_training_steps // 10, 1),
        num_training_steps=num_training_steps,
    )
    score_loss_fn = nn.MSELoss()
    converge_loss_fn = nn.BCELoss()
    voltage_loss_fn = nn.MSELoss()
    best_val_loss = float("inf")

    for epoch in range(args.epochs):
        model.train()
        progress_bar = tqdm(train_loader, desc=f"legacy epoch {epoch + 1}/{args.epochs}")
        for step, batch in enumerate(progress_bar):
            loss, _ = compute_legacy_batch_loss(model, batch, score_loss_fn, converge_loss_fn, voltage_loss_fn)
            loss = loss / grad_accum
            loss.backward()
            if (step + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            progress_bar.set_postfix(loss=f"{loss.item() * grad_accum:.4f}")

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                loss, _ = compute_legacy_batch_loss(model, batch, score_loss_fn, converge_loss_fn, voltage_loss_fn)
                val_loss += float(loss.item())
        avg_val_loss = val_loss / max(len(val_loader), 1)
        print(f"epoch {epoch + 1}: val_loss={avg_val_loss:.4f}")
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_model(
                model,
                base_model,
                tokenizer,
                args.output_dir,
                {
                    "dataset_format": "legacy_contrastive",
                    "data_path": args.data_path,
                    "best_val_loss": best_val_loss,
                    "row_count": len(rows),
                    "freeze_physics_heads": bool(args.freeze_physics_heads),
                },
            )


def train_preference(rows: List[Dict[str, str]], args: argparse.Namespace) -> None:
    train_rows, val_rows = split_rows(rows, args.val_ratio, args.seed)
    tokenizer, base_model, model = build_model(args)
    train_dataset = PlanPreferenceDataset(train_rows)
    val_dataset = PlanPreferenceDataset(val_rows)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_preference(batch, tokenizer, args.max_seq_len),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_preference(batch, tokenizer, args.max_seq_len),
    )

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
    grad_accum = max(int(args.gradient_accumulation_steps), 1)
    num_training_steps = max(len(train_loader) * args.epochs // grad_accum, 1)
    scheduler = get_scheduler(
        name="cosine",
        optimizer=optimizer,
        num_warmup_steps=max(num_training_steps // 10, 1),
        num_training_steps=num_training_steps,
    )
    best_val_loss = float("inf")

    for epoch in range(args.epochs):
        model.train()
        progress_bar = tqdm(train_loader, desc=f"preference epoch {epoch + 1}/{args.epochs}")
        for step, batch in enumerate(progress_bar):
            loss, _ = compute_preference_batch_loss(model, batch)
            loss = loss / grad_accum
            loss.backward()
            if (step + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            progress_bar.set_postfix(loss=f"{loss.item() * grad_accum:.4f}")

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                loss, _ = compute_preference_batch_loss(model, batch)
                val_loss += float(loss.item())
        avg_val_loss = val_loss / max(len(val_loader), 1)
        print(f"epoch {epoch + 1}: val_loss={avg_val_loss:.4f}")
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_model(
                model,
                base_model,
                tokenizer,
                args.output_dir,
                {
                    "dataset_format": "plan_preference",
                    "data_path": args.data_path,
                    "best_val_loss": best_val_loss,
                    "row_count": len(rows),
                    "freeze_physics_heads": bool(args.freeze_physics_heads),
                },
            )


def train_mixed(legacy_rows: List[Dict[str, str]], preference_rows: List[Dict[str, str]], args: argparse.Namespace) -> None:
    legacy_train_rows, legacy_val_rows = split_rows(legacy_rows, args.val_ratio, args.seed)
    preference_train_rows, preference_val_rows = split_rows(preference_rows, args.val_ratio, args.seed + 1)
    tokenizer, base_model, model = build_model(args)

    legacy_train_dataset = LegacyContrastiveDataset(legacy_train_rows, tokenizer, args.max_seq_len)
    legacy_val_dataset = LegacyContrastiveDataset(legacy_val_rows, tokenizer, args.max_seq_len)
    preference_train_dataset = PlanPreferenceDataset(preference_train_rows)
    preference_val_dataset = PlanPreferenceDataset(preference_val_rows)

    legacy_train_loader = DataLoader(
        legacy_train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_legacy(batch, tokenizer, args.max_seq_len),
    )
    legacy_val_loader = DataLoader(
        legacy_val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_legacy(batch, tokenizer, args.max_seq_len),
    )
    preference_train_loader = DataLoader(
        preference_train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_preference(batch, tokenizer, args.max_seq_len),
    )
    preference_val_loader = DataLoader(
        preference_val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_preference(batch, tokenizer, args.max_seq_len),
    )

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
    steps_per_epoch = max(len(legacy_train_loader), len(preference_train_loader))
    grad_accum = max(int(args.gradient_accumulation_steps), 1)
    num_training_steps = max(steps_per_epoch * args.epochs // grad_accum, 1)
    scheduler = get_scheduler(
        name="cosine",
        optimizer=optimizer,
        num_warmup_steps=max(num_training_steps // 10, 1),
        num_training_steps=num_training_steps,
    )
    score_loss_fn = nn.MSELoss()
    converge_loss_fn = nn.BCELoss()
    voltage_loss_fn = nn.MSELoss()
    best_val_loss = float("inf")

    for epoch in range(args.epochs):
        model.train()
        legacy_iter = cycling_loader(legacy_train_loader)
        preference_iter = cycling_loader(preference_train_loader)
        progress_bar = tqdm(range(steps_per_epoch), desc=f"mixed epoch {epoch + 1}/{args.epochs}")
        optimizer.zero_grad()
        for step in progress_bar:
            legacy_batch = next(legacy_iter)
            preference_batch = next(preference_iter)
            legacy_loss, legacy_parts = compute_legacy_batch_loss(
                model, legacy_batch, score_loss_fn, converge_loss_fn, voltage_loss_fn
            )
            preference_loss, _ = compute_preference_batch_loss(model, preference_batch)
            total_loss = args.legacy_loss_weight * legacy_loss + args.preference_loss_weight * preference_loss
            (total_loss / grad_accum).backward()
            if (step + 1) % grad_accum == 0 or (step + 1) == steps_per_epoch:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            progress_bar.set_postfix(
                legacy=f"{legacy_parts['total']:.4f}",
                pref=f"{float(preference_loss.detach().item()):.4f}",
                total=f"{float(total_loss.detach().item()):.4f}",
            )

        model.eval()
        legacy_val_iter = cycling_loader(legacy_val_loader)
        preference_val_iter = cycling_loader(preference_val_loader)
        val_steps = max(len(legacy_val_loader), len(preference_val_loader))
        legacy_val_total = 0.0
        preference_val_total = 0.0
        with torch.no_grad():
            for _ in range(val_steps):
                legacy_batch = next(legacy_val_iter)
                preference_batch = next(preference_val_iter)
                legacy_loss, _ = compute_legacy_batch_loss(
                    model, legacy_batch, score_loss_fn, converge_loss_fn, voltage_loss_fn
                )
                preference_loss, _ = compute_preference_batch_loss(model, preference_batch)
                legacy_val_total += float(legacy_loss.item())
                preference_val_total += float(preference_loss.item())
        avg_legacy_val = legacy_val_total / max(val_steps, 1)
        avg_preference_val = preference_val_total / max(val_steps, 1)
        avg_val_loss = args.legacy_loss_weight * avg_legacy_val + args.preference_loss_weight * avg_preference_val
        print(
            f"epoch {epoch + 1}: val_loss={avg_val_loss:.4f} "
            f"(legacy={avg_legacy_val:.4f}, preference={avg_preference_val:.4f})"
        )
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_model(
                model,
                base_model,
                tokenizer,
                args.output_dir,
                {
                    "dataset_format": "mixed_physics_preference",
                    "legacy_data_path": args.legacy_data_path,
                    "preference_data_path": args.preference_data_path,
                    "best_val_loss": best_val_loss,
                    "legacy_row_count": len(legacy_rows),
                    "preference_row_count": len(preference_rows),
                    "legacy_loss_weight": args.legacy_loss_weight,
                    "preference_loss_weight": args.preference_loss_weight,
                    "init_checkpoint": args.init_checkpoint,
                    "freeze_physics_heads": bool(args.freeze_physics_heads),
                },
            )


def train_physics_preserving_preference(rows: List[Dict[str, str]], args: argparse.Namespace) -> None:
    train_rows, val_rows = split_rows(rows, args.val_ratio, args.seed)
    tokenizer, base_model, student_model = build_model(args)
    teacher_model = build_teacher_model(args)
    train_dataset = PlanPreferenceDataset(train_rows)
    val_dataset = PlanPreferenceDataset(val_rows)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_preference(batch, tokenizer, args.max_seq_len),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_preference(batch, tokenizer, args.max_seq_len),
    )

    optimizer = torch.optim.AdamW((p for p in student_model.parameters() if p.requires_grad), lr=args.learning_rate)
    grad_accum = max(int(args.gradient_accumulation_steps), 1)
    num_training_steps = max(len(train_loader) * args.epochs // grad_accum, 1)
    scheduler = get_scheduler(
        name="cosine",
        optimizer=optimizer,
        num_warmup_steps=max(num_training_steps // 10, 1),
        num_training_steps=num_training_steps,
    )
    score_loss_fn = nn.MSELoss()
    voltage_loss_fn = nn.MSELoss()
    best_val_loss = float("inf")

    for epoch in range(args.epochs):
        student_model.train()
        progress_bar = tqdm(train_loader, desc=f"physics-preserving epoch {epoch + 1}/{args.epochs}")
        for step, batch in enumerate(progress_bar):
            loss, parts = compute_physics_preserving_preference_batch_loss(
                student_model,
                teacher_model,
                batch,
                score_loss_fn,
                voltage_loss_fn,
                args,
            )
            loss = loss / grad_accum
            loss.backward()
            if (step + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(student_model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            progress_bar.set_postfix(
                pref=f"{parts['preference']:.4f}",
                anchor=f"{parts['anchor']:.4f}",
                distill=f"{parts['distill']:.4f}",
                total=f"{parts['total']:.4f}",
            )

        student_model.eval()
        val_total = 0.0
        pref_total = 0.0
        anchor_total = 0.0
        distill_total = 0.0
        with torch.no_grad():
            for batch in val_loader:
                loss, parts = compute_physics_preserving_preference_batch_loss(
                    student_model,
                    teacher_model,
                    batch,
                    score_loss_fn,
                    voltage_loss_fn,
                    args,
                )
                val_total += float(loss.item())
                pref_total += float(parts["preference"])
                anchor_total += float(parts["anchor"])
                distill_total += float(parts["distill"])
        avg_val_loss = val_total / max(len(val_loader), 1)
        avg_pref = pref_total / max(len(val_loader), 1)
        avg_anchor = anchor_total / max(len(val_loader), 1)
        avg_distill = distill_total / max(len(val_loader), 1)
        print(
            f"epoch {epoch + 1}: val_loss={avg_val_loss:.4f} "
            f"(pref={avg_pref:.4f}, anchor={avg_anchor:.4f}, distill={avg_distill:.4f})"
        )
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_model(
                student_model,
                base_model,
                tokenizer,
                args.output_dir,
                {
                    "dataset_format": "physics_preserving_preference",
                    "data_path": args.data_path,
                    "best_val_loss": best_val_loss,
                    "row_count": len(rows),
                    "teacher_ckpt": args.teacher_ckpt,
                    "init_checkpoint": args.init_checkpoint,
                    "freeze_backbone": bool(args.freeze_backbone),
                    "freeze_physics_heads": bool(args.freeze_physics_heads),
                    "distill_weight": float(args.distill_weight),
                    "pref_weight": float(args.pref_weight),
                    "anchor_weight": float(args.anchor_weight),
                },
            )


def train_critic_v2(rows: List[Dict[str, str]], args: argparse.Namespace) -> None:
    train_rows, val_rows = split_rows(rows, args.val_ratio, args.seed)
    tokenizer, base_model, student_model = build_model_v2(args)
    teacher_model = build_teacher_model(args)
    train_dataset = CriticV2Dataset(train_rows)
    val_dataset = CriticV2Dataset(val_rows)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_critic_v2(batch, tokenizer, args.max_seq_len),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_critic_v2(batch, tokenizer, args.max_seq_len),
    )
    optimizer = torch.optim.AdamW((p for p in student_model.parameters() if p.requires_grad), lr=args.learning_rate)
    grad_accum = max(int(args.gradient_accumulation_steps), 1)
    num_training_steps = max(len(train_loader) * args.epochs // grad_accum, 1)
    scheduler = get_scheduler(
        name="cosine",
        optimizer=optimizer,
        num_warmup_steps=max(num_training_steps // 10, 1),
        num_training_steps=num_training_steps,
    )
    best_val_loss = float("inf")

    for epoch in range(args.epochs):
        student_model.train()
        progress_bar = tqdm(train_loader, desc=f"critic_v2 epoch {epoch + 1}/{args.epochs}")
        optimizer.zero_grad()
        for step, batch in enumerate(progress_bar):
            loss, parts = compute_critic_v2_batch_loss(student_model, teacher_model, batch, args)
            (loss / grad_accum).backward()
            if (step + 1) % grad_accum == 0 or (step + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(student_model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            progress_bar.set_postfix(
                risk=f"{parts['risk']:.4f}",
                rank=f"{parts['rank']:.4f}",
                distill=f"{parts['distill']:.4f}",
                overload=f"{parts['overload_aux']:.4f}",
                total=f"{parts['total']:.4f}",
            )

        student_model.eval()
        val_total = 0.0
        part_totals = {"risk": 0.0, "rank": 0.0, "anchor": 0.0, "distill": 0.0, "consistency": 0.0, "overload_aux": 0.0}
        with torch.no_grad():
            for batch in val_loader:
                loss, parts = compute_critic_v2_batch_loss(student_model, teacher_model, batch, args)
                val_total += float(loss.item())
                for key in part_totals:
                    part_totals[key] += float(parts[key])
        avg_val_loss = val_total / max(len(val_loader), 1)
        averaged_parts = {key: value / max(len(val_loader), 1) for key, value in part_totals.items()}
        print(
            f"epoch {epoch + 1}: val_loss={avg_val_loss:.4f} "
            f"(risk={averaged_parts['risk']:.4f}, rank={averaged_parts['rank']:.4f}, "
            f"anchor={averaged_parts['anchor']:.4f}, distill={averaged_parts['distill']:.4f}, "
            f"consistency={averaged_parts['consistency']:.4f}, overload_aux={averaged_parts['overload_aux']:.4f})"
        )
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_model(
                student_model,
                base_model,
                tokenizer,
                args.output_dir,
                {
                    "dataset_format": "critic_v2_multitask",
                    "data_path": args.data_path,
                    "best_val_loss": best_val_loss,
                    "row_count": len(rows),
                    "teacher_ckpt": args.teacher_ckpt,
                    "init_checkpoint": args.init_checkpoint,
                    "freeze_backbone": bool(args.freeze_backbone),
                    "use_multihead_risk": True,
                    "risk_loss_weight": float(args.risk_loss_weight),
                    "rank_loss_weight": float(args.rank_loss_weight),
                    "distill_weight": float(args.distill_weight),
                    "anchor_weight": float(args.anchor_weight),
                    "consistency_weight": float(args.consistency_weight),
                    "convergence_head_weight": float(args.convergence_head_weight),
                    "voltage_head_weight": float(args.voltage_head_weight),
                    "overload_head_weight": float(args.overload_head_weight),
                    "schedule_conflict_head_weight": float(args.schedule_conflict_head_weight),
                    "total_head_weight": float(args.total_head_weight),
                    "overload_aux_weight": float(args.overload_aux_weight),
                    "hard_negative_weight": float(args.hard_negative_weight),
                    "overload_hard_negative_weight": float(args.overload_hard_negative_weight),
                    "structured_dim": int(structured_numeric_dim()),
                    "base_model_path": args.model_path,
                    "base_model_id": args.base_model_id or args.model_path,
                    "base_model_revision": args.base_model_revision,
                    "backend_type": args.backend_type,
                    "teacher_base_model_path": args.teacher_base_model_path,
                    "teacher_device": args.teacher_device or str(DEVICE),
                    "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
                    "lora_target_modules": _resolve_lora_target_modules(base_model, args.lora_target_modules),
                    "use_dora": bool(args.use_dora),
                    "use_rslora": bool(args.use_rslora),
                    "lora_init": str(args.lora_init),
                    "gradient_checkpointing": bool(args.gradient_checkpointing),
                },
            )


def main() -> int:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    print(f"🔥 正在使用设备: {DEVICE}")
    if args.dataset_format == "mixed_physics_preference":
        if not args.legacy_data_path or not args.preference_data_path:
            raise ValueError("mixed_physics_preference requires both --legacy-data-path and --preference-data-path")
        print(f"📊 加载 legacy 数据: {args.legacy_data_path}")
        legacy_rows = read_csv_rows(args.legacy_data_path)
        legacy_rows = limit_rows(legacy_rows, args.legacy_max_rows, args.seed)
        print(f"📊 加载 preference 数据: {args.preference_data_path}")
        preference_rows = read_csv_rows(args.preference_data_path)
        preference_rows = limit_rows(preference_rows, args.preference_max_rows, args.seed)
        summary = {
            "dataset_format": "mixed_physics_preference",
            "legacy_row_count": int(len(legacy_rows)),
            "preference_row_count": int(len(preference_rows)),
            "legacy_columns": list(legacy_rows[0].keys()) if legacy_rows else [],
            "preference_columns": list(preference_rows[0].keys()) if preference_rows else [],
            "legacy_data_path": args.legacy_data_path,
            "preference_data_path": args.preference_data_path,
            "device": str(DEVICE),
            "init_checkpoint": args.init_checkpoint,
            "freeze_physics_heads": bool(args.freeze_physics_heads),
            "legacy_loss_weight": args.legacy_loss_weight,
            "preference_loss_weight": args.preference_loss_weight,
        }
    else:
        print(f"📊 加载数据: {args.data_path}")
        rows = read_csv_rows(args.data_path)
        rows = limit_rows(rows, args.max_rows, args.seed)
        dataset_format = resolve_dataset_format(rows, args.dataset_format)
        summary = {
            "dataset_format": dataset_format,
            "row_count": int(len(rows)),
            "columns": list(rows[0].keys()) if rows else [],
            "data_path": args.data_path,
            "device": str(DEVICE),
            "init_checkpoint": args.init_checkpoint,
            "teacher_ckpt": args.teacher_ckpt,
            "teacher_device": args.teacher_device or str(DEVICE),
            "freeze_backbone": bool(args.freeze_backbone),
            "freeze_physics_heads": bool(args.freeze_physics_heads),
            "distill_weight": float(args.distill_weight),
            "pref_weight": float(args.pref_weight),
            "anchor_weight": float(args.anchor_weight),
            "risk_loss_weight": float(args.risk_loss_weight),
            "rank_loss_weight": float(args.rank_loss_weight),
            "consistency_weight": float(args.consistency_weight),
            "overload_head_weight": float(args.overload_head_weight),
            "overload_aux_weight": float(args.overload_aux_weight),
            "hard_negative_weight": float(args.hard_negative_weight),
            "overload_hard_negative_weight": float(args.overload_hard_negative_weight),
            "use_multihead_risk": bool(args.use_multihead_risk or dataset_format == "critic_v2_multitask"),
            "use_dora": bool(args.use_dora),
            "use_rslora": bool(args.use_rslora),
            "lora_init": str(args.lora_init),
        }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.dry_run:
        with open(os.path.join(args.output_dir, "dataset_dry_run_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        return 0

    dataset_format = summary["dataset_format"]
    write_training_config(
        args=args,
        output_dir=args.output_dir,
        dataset_format=dataset_format,
        row_count=int(summary.get("row_count", summary.get("legacy_row_count", 0) + summary.get("preference_row_count", 0))),
    )
    if dataset_format == "legacy_contrastive":
        train_legacy(rows, args)
    elif dataset_format == "plan_preference":
        train_preference(rows, args)
    elif dataset_format == "mixed_physics_preference":
        train_mixed(legacy_rows, preference_rows, args)
    elif dataset_format == "physics_preserving_preference":
        train_physics_preserving_preference(rows, args)
    elif dataset_format == "critic_v2_multitask":
        train_critic_v2(rows, args)
    else:
        raise ValueError(f"Unsupported dataset format: {dataset_format}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
