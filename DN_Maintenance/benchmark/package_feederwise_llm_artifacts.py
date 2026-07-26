#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Package feeder-specific LLM/progress-critic artifacts into stable folders.

The training pipeline writes timestamped reports.  This script creates a stable
per-feeder registry so every feeder has one place for:

- fine-tuned LoRA critic checkpoint;
- safety-first sample splits;
- frozen sidecar/framework config;
- held-out candidate-level evaluation;
- planner-level A/B validation summaries.

It is intentionally conservative: missing artifacts are recorded as pending
instead of guessed.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SAMPLE_ROOT = REPO_ROOT / "reports" / "feederwise_llm_sample_preparation_20260517_160803"
DEFAULT_PAIR_EVAL_ROOT = REPO_ROOT / "reports" / "feederwise_lora_effect_eval_20260517_173251"
DEFAULT_PLANNER_AB_ROOT = REPO_ROOT / "reports" / "feederwise_lora_planner_ab_summary_20260517_202137"
DEFAULT_CONVERTED_ROOT = REPO_ROOT / "data" / "converted_feeder_groups"
DEFAULT_REGISTRY_ROOT = REPO_ROOT / "LLM_GP_Project" / "checkpoints" / "feederwise_progress_critic"


METHOD_CONFIG = {
    "problem_definition": "fixed-duration maintenance start-slot selection + predefined transfer/mode selection",
    "duration_h": "fixed_input_not_optimized",
    "backbone": "old_physics_aware_baseline",
    "candidate_scope": "safe_shortlist",
    "progress_critic_role": "sidecar_residual_process_verifier",
    "progress_critic_forbidden_roles": [
        "global_planner",
        "global_veto_center",
        "global_fallback_center",
        "whole_candidate_pool_judge",
        "operation_ticket_generator",
    ],
    "shield": "softshield_v2",
    "applicability_gate": "feeder/case-aware gate; light-load and transfer-tight are restricted, high-load/complex feeders are preferred enable domains",
    "final_judge": "full_physics_verification",
    "calibrator": "shadow_only",
    "training_policy": "safety_first_pair_preference",
    "base_critic": "402 progress critic checkpoint initialized from LLM_GP_Project/checkpoints/contrastive_discriminator/best_model",
    "model_family": "Qwen2.5-1.5B-Instruct + LoRA progress critic heads",
    "claim_boundary": "converted/simplified feeder validation; not actual engineering validation",
}


def feeder_sort_key(path_or_name: Any) -> tuple[int, str]:
    name = path_or_name.name if hasattr(path_or_name, "name") else str(path_or_name)
    match = re.search(r"(\d+)", name)
    return (int(match.group(1)) if match else 10**9, name)


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)


def copy_file(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def copy_tree_filtered(src: Path, dst: Path, patterns: Optional[Iterable[str]] = None) -> List[str]:
    copied: List[str] = []
    if not src.exists():
        return copied
    dst.mkdir(parents=True, exist_ok=True)
    paths = [p for p in src.rglob("*") if p.is_file()]
    for path in paths:
        if patterns and not any(path.match(pattern) or path.name == pattern for pattern in patterns):
            continue
        rel = path.relative_to(src)
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        copied.append(str(target))
    return copied


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def filtered_csv(src: Path, dst: Path, feeder: str, feeder_col_candidates: Iterable[str]) -> int:
    df = load_csv(src)
    if df.empty:
        return 0
    feeder_col = next((col for col in feeder_col_candidates if col in df.columns), None)
    if feeder_col:
        df = df[df[feeder_col].astype(str) == feeder]
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False, encoding="utf-8-sig")
    return int(len(df))


def model_ready(model_dir: Path) -> bool:
    best = model_dir / "best_model"
    return (best / "adapter_model.safetensors").exists() and (best / "heads.pth").exists()


def package_feeder(
    feeder: str,
    *,
    registry_root: Path,
    sample_root: Path,
    pair_eval_root: Path,
    planner_ab_root: Path,
    converted_root: Path,
    model_subdir: str,
) -> Dict[str, Any]:
    feeder_dir = registry_root / feeder
    for sub in ["model", "sample_bank", "config", "evaluation", "planner_ab"]:
        (feeder_dir / sub).mkdir(parents=True, exist_ok=True)

    converted_dir = converted_root / feeder
    sample_bank_dir = sample_root / "sample_banks" / feeder
    source_model_dir = sample_root / "models" / feeder / model_subdir
    best_model_dir = source_model_dir / "best_model"
    stable_model_dir = feeder_dir / "model" / "best_model"

    status = "pending"
    missing: List[str] = []
    copied_files: List[str] = []

    if model_ready(source_model_dir):
        if stable_model_dir.exists():
            shutil.rmtree(stable_model_dir)
        shutil.copytree(best_model_dir, stable_model_dir)
        copied_files.append(str(stable_model_dir))
        status = "trained_packaged"
    else:
        missing.append(str(best_model_dir / "adapter_model.safetensors"))
        missing.append(str(best_model_dir / "heads.pth"))

    # Copy training summary if present.
    copied_files.extend(
        path
        for path in [
            str(feeder_dir / "model" / "training_summary.json")
            if copy_file(source_model_dir / "training_summary.json", feeder_dir / "model" / "training_summary.json")
            else "",
            str(feeder_dir / "model" / "dataset_dry_run_summary.json")
            if copy_file(source_model_dir / "dataset_dry_run_summary.json", feeder_dir / "model" / "dataset_dry_run_summary.json")
            else "",
        ]
        if path
    )

    # Copy compact sample artifacts.  These are not huge and make each feeder folder self-contained.
    if sample_bank_dir.exists():
        copied_files.extend(
            copy_tree_filtered(
                sample_bank_dir / "raw_critic_dataset" / "dataset",
                feeder_dir / "sample_bank" / "raw_critic_dataset",
                patterns=[
                    "critic_v2_dataset.csv",
                    "critic_v2_dataset_train.csv",
                    "critic_v2_dataset_val.csv",
                    "critic_v2_dataset_test.csv",
                ],
            )
        )
        copied_files.extend(
            copy_tree_filtered(
                sample_bank_dir / "sample_bank",
                feeder_dir / "sample_bank" / "sample_bank",
                patterns=["*.csv", "*.json", "*.md"],
            )
        )
    else:
        missing.append(str(sample_bank_dir))

    # Per-feeder method config.
    config_payload = dict(METHOD_CONFIG)
    config_payload.update(
        {
            "feeder_group": feeder,
            "converted_data_dir": str(converted_dir),
            "stable_model_dir": str(stable_model_dir),
            "source_model_dir": str(source_model_dir),
            "source_sample_bank_dir": str(sample_bank_dir),
            "packaged_at": datetime.now().isoformat(timespec="seconds"),
        }
    )
    write_json(feeder_dir / "config" / "sidecar_method_config.json", config_payload)

    # Evaluation artifacts, filtered to this feeder where possible.
    heldout_rows = filtered_csv(
        pair_eval_root / "feederwise_lora_effect_summary.csv",
        feeder_dir / "evaluation" / "heldout_pair_effect_summary.csv",
        feeder,
        ["feeder_group_id", "feeder_group"],
    )
    filtered_csv(
        pair_eval_root / "model_effect_summary.csv",
        feeder_dir / "evaluation" / "heldout_model_effect_summary.csv",
        feeder,
        ["feeder_group_id", "feeder_group"],
    )
    filtered_csv(
        pair_eval_root / "pair_eval_results.csv",
        feeder_dir / "evaluation" / "heldout_pair_eval_results.csv",
        feeder,
        ["feeder_group_id", "feeder_group"],
    )
    copy_file(pair_eval_root / "feederwise_lora_effect_report.md", feeder_dir / "evaluation" / "global_heldout_pair_effect_report.md")

    planner_rows = filtered_csv(
        planner_ab_root / "tables" / "planner_ab_tuned_vs_base.csv",
        feeder_dir / "planner_ab" / "planner_ab_tuned_vs_base.csv",
        feeder,
        ["feeder_group"],
    )
    filtered_csv(
        planner_ab_root / "tables" / "planner_ab_feeder_summary.csv",
        feeder_dir / "planner_ab" / "planner_ab_feeder_summary.csv",
        feeder,
        ["feeder_group"],
    )
    filtered_csv(
        planner_ab_root / "tables" / "planner_ab_seed_level.csv",
        feeder_dir / "planner_ab" / "planner_ab_seed_level.csv",
        feeder,
        ["feeder_group"],
    )
    copy_file(planner_ab_root / "feederwise_lora_planner_ab_report.md", feeder_dir / "planner_ab" / "global_planner_ab_report.md")

    if status == "trained_packaged" and heldout_rows <= 0:
        status = "trained_packaged_missing_heldout_eval"
    if status.startswith("trained") and planner_rows <= 0:
        status = "trained_packaged_missing_planner_ab"

    conversion_summary = read_json(converted_dir / "conversion_summary.json", default={}) or {}
    manifest = {
        "feeder_group": feeder,
        "status": status,
        "registry_dir": str(feeder_dir),
        "converted_data_dir": str(converted_dir),
        "converted_data_exists": converted_dir.exists(),
        "source_model_dir": str(source_model_dir),
        "stable_model_dir": str(stable_model_dir),
        "model_ready": model_ready(source_model_dir),
        "sample_bank_exists": sample_bank_dir.exists(),
        "heldout_eval_rows": heldout_rows,
        "planner_ab_rows": planner_rows,
        "method_config": config_payload,
        "conversion_summary": conversion_summary,
        "missing_artifacts": missing,
        "copied_artifacts_count": len([p for p in copied_files if p]),
        "packaged_at": datetime.now().isoformat(timespec="seconds"),
    }
    write_json(feeder_dir / "MANIFEST.json", manifest)

    readme = [
        f"# {feeder} feeder-wise progress critic package",
        "",
        f"- status: `{status}`",
        f"- converted data: `{converted_dir}`",
        f"- stable model: `{stable_model_dir}`",
        "",
        "## Fixed Method Framework",
        "",
        "- safety backbone: old_physics_aware_baseline",
        "- sidecar role: safe-shortlist progress critic / process verifier",
        "- shield: softshield_v2",
        "- applicability gate: feeder/case-aware enable/disable rule",
        "- final judge: full physics verification",
        "- calibrator: SHADOW-ONLY",
        "",
        "## Files",
        "",
        "- `model/best_model/`: packaged LoRA adapter and risk heads if trained.",
        "- `sample_bank/`: safety-first critic sample splits if generated.",
        "- `config/sidecar_method_config.json`: fixed per-feeder method config.",
        "- `evaluation/`: held-out candidate-pair effect reports.",
        "- `planner_ab/`: planner-level base-vs-feeder-LoRA A/B summaries.",
        "- `MANIFEST.json`: machine-readable registry entry.",
        "",
        "## Caveat",
        "",
        "This package is for converted/simplified feeder validation. It is not actual engineering validation.",
    ]
    (feeder_dir / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-root", default=str(DEFAULT_SAMPLE_ROOT))
    parser.add_argument("--pair-eval-root", default=str(DEFAULT_PAIR_EVAL_ROOT))
    parser.add_argument("--planner-ab-root", default=str(DEFAULT_PLANNER_AB_ROOT))
    parser.add_argument("--converted-root", default=str(DEFAULT_CONVERTED_ROOT))
    parser.add_argument("--registry-root", default=str(DEFAULT_REGISTRY_ROOT))
    parser.add_argument("--model-subdir", default="critic_lora_safety_first_e1_init402")
    parser.add_argument("--feeders", nargs="*", default=[])
    parser.add_argument(
        "--preserve-existing-registry",
        action="store_true",
        help="When packaging a subset of feeders, update existing registry rows instead of replacing the registry with only the subset.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sample_root = Path(args.sample_root).resolve()
    pair_eval_root = Path(args.pair_eval_root).resolve()
    planner_ab_root = Path(args.planner_ab_root).resolve()
    converted_root = Path(args.converted_root).resolve()
    registry_root = Path(args.registry_root).resolve()
    registry_root.mkdir(parents=True, exist_ok=True)

    if args.feeders:
        feeders = sorted(args.feeders, key=feeder_sort_key)
    else:
        feeders = sorted([p.name for p in converted_root.glob("馈线组*") if p.is_dir()], key=feeder_sort_key)

    manifests = [
        package_feeder(
            feeder,
            registry_root=registry_root,
            sample_root=sample_root,
            pair_eval_root=pair_eval_root,
            planner_ab_root=planner_ab_root,
            converted_root=converted_root,
            model_subdir=args.model_subdir,
        )
        for feeder in feeders
    ]

    registry_rows: List[Dict[str, Any]] = []
    existing_registry_path = registry_root / "feederwise_model_registry.csv"
    if args.feeders and args.preserve_existing_registry and existing_registry_path.exists():
        existing_df = load_csv(existing_registry_path)
        if not existing_df.empty:
            registry_rows.extend(existing_df.to_dict("records"))

    updated_rows: List[Dict[str, Any]] = []
    for manifest in manifests:
        updated_rows.append(
            {
                "feeder_group": manifest["feeder_group"],
                "status": manifest["status"],
                "model_ready": manifest["model_ready"],
                "sample_bank_exists": manifest["sample_bank_exists"],
                "heldout_eval_rows": manifest["heldout_eval_rows"],
                "planner_ab_rows": manifest["planner_ab_rows"],
                "converted_data_exists": manifest["converted_data_exists"],
                "registry_dir": manifest["registry_dir"],
            }
        )
    if registry_rows:
        by_feeder = {str(row.get("feeder_group")): row for row in registry_rows}
        for row in updated_rows:
            by_feeder[str(row.get("feeder_group"))] = row
        registry_rows = [by_feeder[key] for key in sorted(by_feeder.keys(), key=feeder_sort_key)]
    else:
        registry_rows = updated_rows
    registry_df = pd.DataFrame(registry_rows)
    registry_df.to_csv(registry_root / "feederwise_model_registry.csv", index=False, encoding="utf-8-sig")

    status_series = registry_df["status"] if "status" in registry_df.columns else pd.Series(dtype=str)
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "registry_root": str(registry_root),
        "total_feeders": int(len(registry_df)),
        "trained_packaged_count": int(sum(str(status).startswith("trained") for status in status_series)),
        "fully_validated_count": int(sum(str(status) == "trained_packaged" for status in status_series)),
        "pending_count": int(sum(str(status) == "pending" for status in status_series)),
        "statuses": status_series.value_counts().to_dict() if not registry_df.empty else {},
        "method_config": METHOD_CONFIG,
    }
    write_json(registry_root / "feederwise_model_registry_summary.json", summary)

    lines = [
        "# Feeder-wise LLM Model Registry",
        "",
        "This directory fixes one feeder-specific progress-critic package per feeder group.",
        "",
        f"- total feeders: {summary['total_feeders']}",
        f"- trained/package-related feeders: {summary['trained_packaged_count']}",
        f"- fully validated trained packages: {summary['fully_validated_count']}",
        f"- pending feeders: {summary['pending_count']}",
        "",
        "| feeder | status | model | sample bank | heldout rows | planner A/B rows |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in registry_rows:
        lines.append(
            f"| {row['feeder_group']} | {row['status']} | {row['model_ready']} | {row['sample_bank_exists']} | {row['heldout_eval_rows']} | {row['planner_ab_rows']} |"
        )
    (registry_root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(registry_root)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
