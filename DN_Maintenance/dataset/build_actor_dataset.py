#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build actor pair dataset from sample-bank pair table or legacy critic dataset")
    parser.add_argument("--pair-dataset", default=None)
    parser.add_argument("--critic-dataset", default=None, help="Legacy alias for pair dataset input")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_path = args.pair_dataset or args.critic_dataset
    if not source_path:
        raise RuntimeError("either --pair-dataset or --critic-dataset is required")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    with open(source_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                {
                    "case_id": row["case_id"],
                    "seed": row["seed"],
                    "task_id": row["task_id"],
                    "hard_negative_type": row["hard_negative_type"],
                    "pair_bucket": row.get("pair_bucket", "legacy_pair"),
                    "label_quality": row.get("label_quality", "legacy"),
                    "sample_weight": row.get("sample_weight", "1.0"),
                    "oracle_source": row.get("oracle_source", "legacy_critic_dataset"),
                    "preferred_candidate_id": row["preferred_candidate_id"],
                    "rejected_candidate_id": row["rejected_candidate_id"],
                    "preferred_features_json": row["preferred_numeric_vector_json"],
                    "rejected_features_json": row["rejected_numeric_vector_json"],
                    "reward_delta": row["reward_delta"],
                    "convergence_delta": row["convergence_delta"],
                    "voltage_delta": row["voltage_delta"],
                    "overload_delta": row["overload_delta"],
                    "task_snapshot_sha": row["task_snapshot_sha"],
                    "candidate_bundle_sha": row["candidate_bundle_sha"],
                }
            )
    csv_path = output_dir / "actor_dataset.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    summary = {
        "row_count": len(rows),
        "source_pair_dataset": source_path,
        "dataset_format": "actor_pair_ranking_v2",
        "source_schema": "sample_bank_pair_v1" if rows and "pair_bucket" in rows[0] else "legacy_critic_pair",
    }
    (output_dir / "actor_dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
