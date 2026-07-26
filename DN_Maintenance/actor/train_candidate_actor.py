#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

CURRENT_DIR = Path(__file__).resolve().parent
DN_DIR = CURRENT_DIR.parent
PROJECT_ROOT = DN_DIR.parent
for path in (PROJECT_ROOT, DN_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

try:
    from DN_Maintenance.actor.candidate_actor import CandidateActorNetwork
except ImportError:  # pragma: no cover
    from actor.candidate_actor import CandidateActorNetwork


class ActorPairDataset(Dataset):
    def __init__(self, rows: Sequence[Dict[str, Any]]):
        self.rows = list(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        row = self.rows[index]
        preferred = torch.tensor(json.loads(row["preferred_features_json"]), dtype=torch.float32)
        rejected = torch.tensor(json.loads(row["rejected_features_json"]), dtype=torch.float32)
        reward_delta = float(row.get("reward_delta", 0.0))
        sample_weight = float(row.get("sample_weight", 1.0))
        return {
            "preferred": preferred,
            "rejected": rejected,
            "target_margin": torch.tensor(max(reward_delta, 0.05), dtype=torch.float32),
            "sample_weight": torch.tensor(sample_weight, dtype=torch.float32),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train candidate actor from offline pair dataset")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20260421)
    return parser.parse_args()


def load_rows(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def split_rows(rows: List[Dict[str, Any]], val_ratio: float, seed: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    val_count = max(1, int(len(shuffled) * val_ratio)) if len(shuffled) >= 4 else max(1, len(shuffled) // 3)
    return shuffled[val_count:], shuffled[:val_count]


def collate_fn(batch: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    return {
        "preferred": torch.stack([item["preferred"] for item in batch]),
        "rejected": torch.stack([item["rejected"] for item in batch]),
        "target_margin": torch.stack([item["target_margin"] for item in batch]),
        "sample_weight": torch.stack([item["sample_weight"] for item in batch]),
    }


def pair_accuracy(model: nn.Module, rows: Sequence[Dict[str, Any]], device: torch.device) -> float:
    if not rows:
        return 0.0
    hits = 0
    with torch.no_grad():
        for row in rows:
            preferred = torch.tensor(json.loads(row["preferred_features_json"]), dtype=torch.float32, device=device).unsqueeze(0)
            rejected = torch.tensor(json.loads(row["rejected_features_json"]), dtype=torch.float32, device=device).unsqueeze(0)
            if float(model(preferred).item()) > float(model(rejected).item()):
                hits += 1
    return float(hits / len(rows))


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.dataset)
    if not rows:
        raise RuntimeError("actor dataset is empty")
    train_rows, val_rows = split_rows(rows, args.val_ratio, args.seed)
    input_dim = len(json.loads(rows[0]["preferred_features_json"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CandidateActorNetwork(input_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    ranking_loss = nn.MarginRankingLoss(margin=0.1, reduction="none")

    train_loader = DataLoader(
        ActorPairDataset(train_rows),
        batch_size=min(args.batch_size, max(len(train_rows), 1)),
        shuffle=True,
        collate_fn=collate_fn,
    )
    history: List[Dict[str, Any]] = []
    best_state = None
    best_val_acc = -1.0
    for epoch in range(args.epochs):
        model.train()
        loss_sum = 0.0
        batch_count = 0
        for batch in train_loader:
            preferred = batch["preferred"].to(device)
            rejected = batch["rejected"].to(device)
            sample_weight = batch["sample_weight"].to(device)
            target = torch.ones(preferred.size(0), dtype=torch.float32, device=device)
            preferred_score = model(preferred)
            rejected_score = model(rejected)
            pair_loss = ranking_loss(preferred_score, rejected_score, target)
            pair_loss = (pair_loss * sample_weight).sum() / sample_weight.sum().clamp_min(1e-6)
            margin_penalty = torch.relu(batch["target_margin"].to(device) - (preferred_score - rejected_score))
            margin_penalty = (margin_penalty * sample_weight).sum() / sample_weight.sum().clamp_min(1e-6)
            loss = pair_loss + 0.05 * margin_penalty
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item())
            batch_count += 1
        model.eval()
        train_acc = pair_accuracy(model, train_rows, device)
        val_acc = pair_accuracy(model, val_rows, device)
        history.append(
            {
                "epoch": int(epoch + 1),
                "train_loss": float(loss_sum / max(batch_count, 1)),
                "train_pair_accuracy": float(train_acc),
                "val_pair_accuracy": float(val_acc),
            }
        )
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {
                "input_dim": int(input_dim),
                "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            }

    if best_state is None:
        raise RuntimeError("actor training did not produce a checkpoint")

    torch.save(best_state, output_dir / "actor_model.pt")
    metadata = {
        "actor_version": "candidate_actor_v1_mlp",
        "feature_version": "candidate_actor_features_v1",
        "trained": True,
        "input_dim": int(input_dim),
        "device": str(device),
    }
    (output_dir / "actor_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "dataset_path": args.dataset,
        "row_count": int(len(rows)),
        "train_rows": int(len(train_rows)),
        "val_rows": int(len(val_rows)),
        "best_val_pair_accuracy": float(best_val_acc),
        "final_train_pair_accuracy": float(history[-1]["train_pair_accuracy"]) if history else 0.0,
        "history": history,
        "actor_version": metadata["actor_version"],
    }
    (output_dir / "training_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
