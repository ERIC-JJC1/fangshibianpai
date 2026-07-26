#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build surrogate dataset from sample-bank candidate table or legacy critic dataset")
    parser.add_argument("--candidate-dataset", default=None)
    parser.add_argument("--critic-dataset", default=None, help="Legacy fallback input when candidate table is unavailable")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def _emit_single_rows(row: Dict[str, str], prefix: str) -> Dict[str, Any]:
    structured = json.loads(row[f"{prefix}_structured_json"])
    return {
        "case_id": row["case_id"],
        "seed": row["seed"],
        "task_id": row["task_id"],
        "candidate_id": row[f"{prefix}_candidate_id"],
        "features_json": row[f"{prefix}_numeric_vector_json"],
        "structured_json": row[f"{prefix}_structured_json"],
        "power_flow_success_rate": row[f"{prefix}_power_flow_success_rate"],
        "avg_voltage_deviation": row[f"{prefix}_avg_voltage_deviation"],
        "voltage_violations": row[f"{prefix}_voltage_violations"],
        "line_overloads": row[f"{prefix}_line_overloads"],
        "max_line_loading": row[f"{prefix}_max_line_loading"],
        "target_convergence_risk": row[f"{prefix}_convergence_risk_target"],
        "target_voltage_risk": row[f"{prefix}_voltage_risk_target"],
        "target_overload_risk": row[f"{prefix}_overload_risk_target"],
        "partial_schedule_conflict_count": structured.get("partial_schedule_conflict_count", 0),
        "hard_negative_type": row["hard_negative_type"],
        "sample_weight": row.get("sample_weight", "1.0"),
        "label_quality": row.get("label_quality", "legacy"),
        "oracle_source": row.get("oracle_source", "legacy_critic_dataset"),
    }


def _emit_candidate_row(row: Dict[str, str]) -> Dict[str, Any]:
    return {
        "case_id": row["case_id"],
        "seed": row["seed"],
        "task_id": row["task_id"],
        "candidate_id": row["candidate_id"],
        "features_json": row["numeric_vector_json"],
        "structured_json": row["structured_json"],
        "power_flow_success_rate": row["power_flow_success_rate"],
        "avg_voltage_deviation": row["avg_voltage_deviation"],
        "voltage_violations": row["voltage_violations"],
        "line_overloads": row["line_overloads"],
        "max_line_loading": row["max_line_loading"],
        "target_convergence_risk": row["convergence_risk_target"],
        "target_voltage_risk": row["voltage_risk_target"],
        "target_overload_risk": row["overload_risk_target"],
        "partial_schedule_conflict_count": json.loads(row["structured_json"]).get("partial_schedule_conflict_count", 0),
        "hard_negative_type": row.get("hard_negative_types_json", row.get("hard_negative_type", "")),
        "sample_weight": row.get("sample_weight", "1.0"),
        "label_quality": row.get("label_quality", "sample_bank"),
        "oracle_source": row.get("oracle_source", "physics_backed_local_counterfactual"),
        "candidate_bucket": row.get("candidate_bucket", "unknown"),
    }


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    source_schema = "legacy_critic_pair"
    source_path = args.candidate_dataset or args.critic_dataset
    if not source_path:
        raise RuntimeError("either --candidate-dataset or --critic-dataset is required")
    with open(source_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        use_candidate_bank = "candidate_id" in fieldnames and "numeric_vector_json" in fieldnames
        for row in reader:
            if use_candidate_bank:
                rows.append(_emit_candidate_row(row))
            else:
                rows.append(_emit_single_rows(row, "preferred"))
                rows.append(_emit_single_rows(row, "rejected"))
        if use_candidate_bank:
            source_schema = "sample_bank_candidate_v1"
    csv_path = output_dir / "surrogate_dataset.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    summary = {
        "row_count": len(rows),
        "dataset_format": "surrogate_single_candidate_v2",
        "source_dataset": source_path,
        "source_schema": source_schema,
    }
    (output_dir / "surrogate_dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
