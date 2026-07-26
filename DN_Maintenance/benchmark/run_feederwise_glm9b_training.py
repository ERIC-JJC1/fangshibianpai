#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train feeder-specific GLM-4-9B progress-critic adapters.

This runner is intentionally feeder-wise and conservative:

- every feeder starts from the GLM-4-9B base model, not from a previous Qwen
  adapter;
- existing critic_v2 sample banks are reused unchanged;
- results are written into one stable folder per feeder;
- failures are recorded in a status table instead of being silently skipped.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shlex
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


REPO_ROOT = Path(__file__).resolve().parents[2]
REPORTS_ROOT = REPO_ROOT / "reports"
DEFAULT_SAMPLE_ROOT = REPORTS_ROOT / "feederwise_llm_sample_preparation_20260517_160803"
DEFAULT_REGISTRY_ROOT = REPO_ROOT / "LLM_GP_Project" / "checkpoints" / "feederwise_glm9b_progress_critic"
DEFAULT_GLM9B_MODEL_PATH = (
    Path.home()
    / ".cache/huggingface/hub/models--zai-org--glm-4-9b-chat-hf/"
    / "snapshots/8599336fc6c125203efb2360bfaf4c80eef1d1bf"
)
DEFAULT_TEACHER_CKPT = REPO_ROOT / "LLM_GP_Project" / "checkpoints" / "contrastive_discriminator" / "best_model"
DEFAULT_TEACHER_BASE = Path.home() / ".cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"
DEFAULT_PYTHON = Path.home() / "anaconda3/envs/LLM_DN/bin/python"
DEFAULT_GLM_REVISION = "8599336fc6c125203efb2360bfaf4c80eef1d1bf"
DEFAULT_GLM_ID = "zai-org/glm-4-9b-chat-hf"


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
    "applicability_gate": "feeder/case-aware gate",
    "final_judge": "full_physics_verification",
    "calibrator": "shadow_only",
    "base_model": "GLM-4-9B-Chat-HF",
    "base_model_id": DEFAULT_GLM_ID,
    "adapter_training": "fresh_lora_or_dora_per_feeder_from_glm9b_base",
    "claim_boundary": "converted/simplified feeder validation; not actual engineering validation",
}


def feeder_sort_key(name: Any) -> tuple[int, str]:
    text = str(name)
    match = re.search(r"(\d+)", text)
    return (int(match.group(1)) if match else 10**9, text)


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        if not fields:
            fh.write("")
            return
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def find_sample_feeders(sample_root: Path, requested: Iterable[str] | None = None) -> List[str]:
    sample_banks = sample_root / "sample_banks"
    feeders = sorted((p.name for p in sample_banks.glob("馈线组*") if p.is_dir()), key=feeder_sort_key)
    if requested:
        allowed = set(requested)
        feeders = [feeder for feeder in feeders if feeder in allowed]
    return feeders


def dataset_path(sample_root: Path, feeder: str) -> Path:
    return sample_root / "sample_banks" / feeder / "raw_critic_dataset" / "dataset" / "critic_v2_dataset.csv"


def dataset_summary_path(sample_root: Path, feeder: str) -> Path:
    return dataset_path(sample_root, feeder).parent / "critic_v2_dataset_summary.json"


def dataset_ready(sample_root: Path, feeder: str, min_rows: int) -> tuple[bool, int, str]:
    csv_path = dataset_path(sample_root, feeder)
    summary_path = dataset_summary_path(sample_root, feeder)
    if not csv_path.exists() or not summary_path.exists():
        return False, 0, "missing_critic_v2_dataset"
    summary = read_json(summary_path, default={}) or {}
    rows = int(summary.get("row_count", 0))
    if rows < int(min_rows):
        return False, rows, f"row_count_below_min:{rows}<{min_rows}"
    return True, rows, ""


def model_ready(output_dir: Path) -> bool:
    best = output_dir / "best_model"
    return (best / "adapter_model.safetensors").exists() and (best / "heads.pth").exists()


def build_command(args: argparse.Namespace, feeder: str, output_dir: Path) -> List[str]:
    command = [
        str(Path(args.python).resolve()),
        str(REPO_ROOT / "LLM_GP_Project" / "train_contrastive_discriminator.py"),
        "--data-path",
        str(dataset_path(Path(args.sample_root).resolve(), feeder)),
        "--output-dir",
        str(output_dir),
        "--model-path",
        str(Path(args.model_path).resolve()),
        "--dataset-format",
        "critic_v2_multitask",
        "--teacher-ckpt",
        str(Path(args.teacher_ckpt).resolve()),
        "--teacher-base-model-path",
        str(Path(args.teacher_base_model_path).resolve()),
        "--teacher-device",
        str(args.teacher_device),
        "--use-multihead-risk",
        "--batch-size",
        str(args.batch_size),
        "--epochs",
        str(args.epochs),
        "--learning-rate",
        str(args.learning_rate),
        "--max-seq-len",
        str(args.max_seq_len),
        "--gradient-accumulation-steps",
        str(args.gradient_accumulation_steps),
        "--lora-target-modules",
        str(args.lora_target_modules),
        "--gradient-checkpointing",
        "--base-model-id",
        DEFAULT_GLM_ID,
        "--base-model-revision",
        DEFAULT_GLM_REVISION,
        "--backend-type",
        "glm4_9b_chat_hf_dora_progress_critic" if args.use_dora else "glm4_9b_chat_hf_progress_critic",
        "--seed",
        str(args.seed),
    ]
    if args.use_dora:
        command.append("--use-dora")
    if args.use_rslora:
        command.append("--use-rslora")
    if args.lora_init:
        command.extend(["--lora-init", str(args.lora_init)])
    if args.max_rows is not None:
        command.extend(["--max-rows", str(args.max_rows)])
    if args.dry_run:
        command.append("--dry-run")
    return command


def write_feeder_manifest(feeder: str, registry_root: Path, output_dir: Path, row: Dict[str, Any]) -> None:
    feeder_dir = registry_root / feeder
    config_dir = feeder_dir / "config"
    config = dict(METHOD_CONFIG)
    config.update(
        {
            "feeder_group": feeder,
            "model_dir": str(output_dir),
            "stable_model_dir": str(output_dir / "best_model"),
            "status": row.get("status"),
            "row_count": row.get("row_count"),
            "trained_at": row.get("finished_at"),
        }
    )
    write_json(config_dir / "glm9b_sidecar_method_config.json", config)
    write_json(feeder_dir / "MANIFEST.json", {**row, "method_config": config})
    readme = [
        f"# {feeder} GLM-9B progress critic",
        "",
        f"- status: `{row.get('status')}`",
        f"- model dir: `{output_dir}`",
        "- base model: GLM-4-9B-Chat-HF",
        "- adapter policy: fresh per-feeder LoRA/DoRA from GLM base",
        "- role: safe-shortlist sidecar / process verifier",
        "- final safety judge: full physics verification",
        "",
        "This is a converted/simplified feeder research artifact, not actual engineering validation.",
    ]
    (feeder_dir / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-root", default=str(DEFAULT_SAMPLE_ROOT))
    parser.add_argument("--registry-root", default=str(DEFAULT_REGISTRY_ROOT))
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--python", default=str(DEFAULT_PYTHON))
    parser.add_argument("--model-path", default=str(DEFAULT_GLM9B_MODEL_PATH))
    parser.add_argument("--teacher-ckpt", default=str(DEFAULT_TEACHER_CKPT))
    parser.add_argument("--teacher-base-model-path", default=str(DEFAULT_TEACHER_BASE))
    parser.add_argument("--teacher-device", default="cuda:1")
    parser.add_argument("--feeders", nargs="*", default=None)
    parser.add_argument("--max-jobs", type=int, default=None)
    parser.add_argument("--min-rows", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--lora-target-modules", default="auto")
    parser.add_argument("--use-dora", action="store_true")
    parser.add_argument("--use-rslora", action="store_true")
    parser.add_argument("--lora-init", default="true")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sample_root = Path(args.sample_root).resolve()
    registry_root = Path(args.registry_root).resolve()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root = Path(args.output_dir).resolve() if args.output_dir else REPORTS_ROOT / f"feederwise_glm9b_training_{timestamp}"
    run_root.mkdir(parents=True, exist_ok=True)
    registry_root.mkdir(parents=True, exist_ok=True)
    subprocess_env = os.environ.copy()
    pythonpath_parts = [str(REPO_ROOT), str(REPO_ROOT / "DN_Maintenance"), str(REPO_ROOT / "LLM_GP_Project")]
    existing_pythonpath = subprocess_env.get("PYTHONPATH", "")
    subprocess_env["PYTHONPATH"] = (
        ":".join(pythonpath_parts + [existing_pythonpath])
        if existing_pythonpath
        else ":".join(pythonpath_parts)
    )

    feeders = find_sample_feeders(sample_root, args.feeders)
    if args.max_jobs is not None:
        feeders = feeders[: max(int(args.max_jobs), 0)]

    status_rows: List[Dict[str, Any]] = []
    completed = failed = skipped = planned = 0
    for index, feeder in enumerate(feeders, start=1):
        model_name = "glm9b_dora_from_base" if args.use_dora else "glm9b_lora_from_base"
        output_dir = registry_root / feeder / "model" / model_name
        log_path = run_root / "logs" / f"{feeder}_glm9b_training.log"
        ready, row_count, reason = dataset_ready(sample_root, feeder, args.min_rows)
        row: Dict[str, Any] = {
            "index": index,
            "feeder_group": feeder,
            "status": "pending",
            "row_count": row_count,
            "dataset_path": str(dataset_path(sample_root, feeder)),
            "model_output_dir": str(output_dir),
            "best_model_dir": str(output_dir / "best_model"),
            "log_path": str(log_path),
            "started_at": "",
            "finished_at": "",
            "returncode": "",
            "error_message": "",
            "command": "",
        }
        if not ready:
            row["status"] = "skipped_dataset_not_ready"
            row["error_message"] = reason
            skipped += 1
            status_rows.append(row)
            write_feeder_manifest(feeder, registry_root, output_dir, row)
            write_csv(run_root / "feederwise_glm9b_training_status.csv", status_rows)
            continue
        if args.resume and model_ready(output_dir):
            row["status"] = "skipped_existing_model"
            skipped += 1
            status_rows.append(row)
            write_feeder_manifest(feeder, registry_root, output_dir, row)
            write_csv(run_root / "feederwise_glm9b_training_status.csv", status_rows)
            continue

        command = build_command(args, feeder, output_dir)
        row["command"] = " ".join(shlex.quote(item) for item in command)
        if args.dry_run:
            row["status"] = "dry_run_planned"
            planned += 1
            status_rows.append(row)
            write_feeder_manifest(feeder, registry_root, output_dir, row)
            write_csv(run_root / "feederwise_glm9b_training_status.csv", status_rows)
            continue

        row["status"] = "running"
        row["started_at"] = datetime.now().isoformat(timespec="seconds")
        status_rows.append(row)
        write_csv(run_root / "feederwise_glm9b_training_status.csv", status_rows)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with log_path.open("w", encoding="utf-8") as log_fh:
                proc = subprocess.run(
                    command,
                    cwd=str(REPO_ROOT),
                    env=subprocess_env,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    timeout=max(int(args.timeout_seconds), 1),
                    check=False,
                )
            row["returncode"] = proc.returncode
            row["finished_at"] = datetime.now().isoformat(timespec="seconds")
            if proc.returncode == 0 and model_ready(output_dir):
                row["status"] = "completed"
                completed += 1
            elif proc.returncode == 0:
                row["status"] = "failed_model_missing"
                row["error_message"] = "training_returned_zero_but_best_model_missing"
                failed += 1
            else:
                row["status"] = "failed"
                row["error_message"] = f"nonzero_returncode:{proc.returncode}"
                failed += 1
        except subprocess.TimeoutExpired:
            row["status"] = "timeout"
            row["finished_at"] = datetime.now().isoformat(timespec="seconds")
            row["error_message"] = "timeout"
            failed += 1
        except Exception as exc:
            row["status"] = "failed"
            row["finished_at"] = datetime.now().isoformat(timespec="seconds")
            row["error_message"] = repr(exc)
            failed += 1
        write_feeder_manifest(feeder, registry_root, output_dir, row)
        write_csv(run_root / "feederwise_glm9b_training_status.csv", status_rows)

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "run_root": str(run_root),
        "sample_root": str(sample_root),
        "registry_root": str(registry_root),
        "base_model": str(Path(args.model_path).resolve()),
        "teacher_ckpt": str(Path(args.teacher_ckpt).resolve()),
        "selected_feeder_count": len(feeders),
        "completed": completed,
        "failed": failed,
        "skipped": skipped,
        "dry_run_planned": planned,
        "use_dora": bool(args.use_dora),
        "fresh_adapter_from_glm_base": True,
        "status_csv": str(run_root / "feederwise_glm9b_training_status.csv"),
    }
    write_json(run_root / "feederwise_glm9b_training_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
