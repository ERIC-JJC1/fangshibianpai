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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

CURRENT_DIR = Path(__file__).resolve().parent
DN_DIR = CURRENT_DIR.parent
PROJECT_ROOT = DN_DIR.parent
for path in (PROJECT_ROOT, DN_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

try:
    from DN_Maintenance.shield.fast_surrogate_screen import SurrogateRiskNetwork
except ImportError:  # pragma: no cover
    from shield.fast_surrogate_screen import SurrogateRiskNetwork


class SurrogateDataset(Dataset):
    def __init__(self, rows: Sequence[Dict[str, Any]]):
        self.rows = list(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        row = self.rows[index]
        return {
            "x": torch.tensor(json.loads(row["features_json"]), dtype=torch.float32),
            "converged": torch.tensor(1.0 if float(row["power_flow_success_rate"]) >= 0.999 else 0.0, dtype=torch.float32),
            "voltage_risk": torch.tensor(float(row["target_voltage_risk"]), dtype=torch.float32),
            "overload_risk": torch.tensor(float(row["target_overload_risk"]), dtype=torch.float32),
            "sample_weight": torch.tensor(float(row.get("sample_weight", 1.0)), dtype=torch.float32),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train fast surrogate screen from real candidate outcomes")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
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
        "x": torch.stack([item["x"] for item in batch]),
        "converged": torch.stack([item["converged"] for item in batch]),
        "voltage_risk": torch.stack([item["voltage_risk"] for item in batch]),
        "overload_risk": torch.stack([item["overload_risk"] for item in batch]),
        "sample_weight": torch.stack([item["sample_weight"] for item in batch]),
    }


def evaluate(model: SurrogateRiskNetwork, rows: Sequence[Dict[str, Any]], device: torch.device) -> Dict[str, float]:
    if not rows:
        return {"converge_brier": 0.0, "voltage_mae": 0.0, "overload_mae": 0.0}
    converge_errors: List[float] = []
    voltage_errors: List[float] = []
    overload_errors: List[float] = []
    model.eval()
    with torch.no_grad():
        for row in rows:
            x = torch.tensor(json.loads(row["features_json"]), dtype=torch.float32, device=device).unsqueeze(0)
            out = model(x)
            converge_prob = torch.sigmoid(out["converge_logit"]).item()
            voltage_risk = float(out["voltage_risk"].item())
            overload_risk = float(out["overload_risk"].item())
            target_converged = 1.0 if float(row["power_flow_success_rate"]) >= 0.999 else 0.0
            target_voltage = float(row["target_voltage_risk"])
            target_overload = float(row["target_overload_risk"])
            converge_errors.append((converge_prob - target_converged) ** 2)
            voltage_errors.append(abs(voltage_risk - target_voltage))
            overload_errors.append(abs(overload_risk - target_overload))
    return {
        "converge_brier": float(sum(converge_errors) / len(converge_errors)),
        "voltage_mae": float(sum(voltage_errors) / len(voltage_errors)),
        "overload_mae": float(sum(overload_errors) / len(overload_errors)),
    }


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.dataset)
    if not rows:
        raise RuntimeError("surrogate dataset is empty")
    train_rows, val_rows = split_rows(rows, args.val_ratio, args.seed)
    input_dim = len(json.loads(rows[0]["features_json"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SurrogateRiskNetwork(input_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loader = DataLoader(
        SurrogateDataset(train_rows),
        batch_size=min(args.batch_size, max(len(train_rows), 1)),
        shuffle=True,
        collate_fn=collate_fn,
    )
    history: List[Dict[str, Any]] = []
    best_val = None
    best_state = None
    for epoch in range(args.epochs):
        model.train()
        loss_sum = 0.0
        batch_count = 0
        for batch in loader:
            x = batch["x"].to(device)
            converged = batch["converged"].to(device)
            voltage_risk = batch["voltage_risk"].to(device)
            overload_risk = batch["overload_risk"].to(device)
            sample_weight = batch["sample_weight"].to(device)
            out = model(x)
            converge_loss = F.binary_cross_entropy_with_logits(out["converge_logit"], converged, reduction="none")
            converge_loss = (converge_loss * sample_weight).sum() / sample_weight.sum().clamp_min(1e-6)
            voltage_loss = F.mse_loss(out["voltage_risk"], voltage_risk, reduction="none")
            voltage_loss = (voltage_loss * sample_weight).sum() / sample_weight.sum().clamp_min(1e-6)
            overload_loss = F.mse_loss(out["overload_risk"], overload_risk, reduction="none")
            overload_loss = (overload_loss * sample_weight).sum() / sample_weight.sum().clamp_min(1e-6)
            loss = converge_loss + voltage_loss + overload_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item())
            batch_count += 1
        train_metrics = evaluate(model, train_rows, device)
        val_metrics = evaluate(model, val_rows, device)
        history.append(
            {
                "epoch": int(epoch + 1),
                "train_loss": float(loss_sum / max(batch_count, 1)),
                **{f"train_{key}": value for key, value in train_metrics.items()},
                **{f"val_{key}": value for key, value in val_metrics.items()},
            }
        )
        val_key = val_metrics["converge_brier"] + val_metrics["voltage_mae"] + val_metrics["overload_mae"]
        if best_val is None or val_key < best_val:
            best_val = val_key
            best_state = {
                "input_dim": int(input_dim),
                "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            }
    if best_state is None:
        raise RuntimeError("surrogate training did not produce a checkpoint")

    torch.save(best_state, output_dir / "surrogate_model.pt")
    metadata = {
        "surrogate_version": "fast_surrogate_screen_v1_trained",
        "input_dim": int(input_dim),
        "trained": True,
        "device": str(device),
    }
    (output_dir / "surrogate_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "dataset_path": args.dataset,
        "row_count": int(len(rows)),
        "train_rows": int(len(train_rows)),
        "val_rows": int(len(val_rows)),
        "best_val_objective": float(best_val),
        "history": history,
        "surrogate_version": metadata["surrogate_version"],
    }
    (output_dir / "training_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
