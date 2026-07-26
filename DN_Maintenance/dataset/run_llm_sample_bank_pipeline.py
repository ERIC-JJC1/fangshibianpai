#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


CURRENT_DIR = Path(__file__).resolve().parent
DN_ROOT = CURRENT_DIR.parent
PROJECT_ROOT = DN_ROOT.parent
LLM_ROOT = PROJECT_ROOT / "LLM_GP_Project"
REPORTS_ROOT = PROJECT_ROOT / "reports"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build medium-scale feeder sample bank and unified actor/surrogate datasets")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--builder-python",
        default=None,
        help="Interpreter used for raw critic dataset and dataset builders. Defaults to DN_Maintenance/venv/bin/python.",
    )
    parser.add_argument(
        "--trainer-python",
        default=None,
        help="Interpreter used for actor/surrogate smoke training. Defaults to current python.",
    )
    parser.add_argument(
        "--teacher-ckpt",
        default=str(LLM_ROOT / "checkpoints" / "contrastive_discriminator" / "best_model"),
    )
    parser.add_argument("--teacher-batch-size", type=int, default=16)
    parser.add_argument("--data-dir", default=str(DN_ROOT))
    parser.add_argument("--system-name", default="yantian_402")
    parser.add_argument("--feeder-group-id", default=None)
    parser.add_argument("--train-seeds", nargs="*", type=int, default=[101, 103])
    parser.add_argument("--hard-seeds", nargs="*", type=int, default=[11, 83])
    parser.add_argument("--tasks-per-case", type=int, default=3)
    parser.add_argument("--candidates-per-task", type=int, default=5)
    parser.add_argument("--max-pairs-per-task", type=int, default=5)
    parser.add_argument("--preference-policy", choices=["safety_first", "legacy_reward_first"], default="safety_first")
    parser.add_argument("--reward-parallel-jobs", type=int, default=1)
    parser.add_argument("--run-train-smoke", action="store_true")
    parser.add_argument("--smoke-epochs", type=int, default=3)
    parser.add_argument("--run-critic-dry-run", action="store_true")
    parser.add_argument("--run-critic-smoke", action="store_true")
    parser.add_argument("--critic-smoke-epochs", type=int, default=1)
    parser.add_argument("--critic-smoke-max-rows", type=int, default=128)
    return parser.parse_args()


def run(cmd: List[str], env: Dict[str, str]) -> None:
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env, check=True)


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv_rows(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_rows(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        if not rows:
            f.write("")
            return
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_raw_split_csvs(raw_dataset: Path, seed_split_map: Dict[str, str]) -> Dict[str, str]:
    rows = read_csv_rows(raw_dataset)
    split_rows: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for row in rows:
        split = seed_split_map.get(str(row.get("seed")), "train")
        split_rows.setdefault(split, []).append(row)
    paths: Dict[str, str] = {}
    for split, split_subset in split_rows.items():
        split_path = raw_dataset.parent / f"critic_v2_dataset_{split}.csv"
        write_csv_rows(split_path, split_subset)
        paths[f"raw_{split}_dataset"] = str(split_path)
    return paths


def main() -> int:
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) if args.output_dir else REPORTS_ROOT / f"llm_sample_bank_402_medium_{timestamp}"
    raw_dir = output_dir / "raw_critic_dataset"
    bank_dir = output_dir / "sample_bank"
    actor_dataset_dir = output_dir / "actor_dataset"
    surrogate_dataset_dir = output_dir / "surrogate_dataset"
    actor_smoke_dir = output_dir / "actor_train_smoke"
    surrogate_smoke_dir = output_dir / "surrogate_train_smoke"
    critic_dry_run_dir = output_dir / "critic_train_dry_run"
    critic_smoke_dir = output_dir / "critic_train_smoke"
    output_dir.mkdir(parents=True, exist_ok=True)

    default_builder = DN_ROOT / "venv" / "bin" / "python"
    builder_python = Path(args.builder_python) if args.builder_python else (default_builder if default_builder.exists() else Path(sys.executable))
    trainer_python = Path(args.trainer_python) if args.trainer_python else Path(sys.executable)

    env = os.environ.copy()
    env["DN_MAINTENANCE_REWARD_PARALLEL_JOBS"] = str(max(int(args.reward_parallel_jobs), 1))
    existing_pythonpath = env.get("PYTHONPATH", "")
    prefix = f"{PROJECT_ROOT}:{DN_ROOT}"
    env["PYTHONPATH"] = (
        f"{prefix}:{existing_pythonpath}" if existing_pythonpath else prefix
    )

    run(
        [
            str(builder_python),
            str(LLM_ROOT / "datasets" / "build_critic_v2_dataset.py"),
            "--output-dir", str(raw_dir),
            "--data-dir", str(args.data_dir),
            "--system-name", str(args.system_name),
            "--feeder-group-id", str(args.feeder_group_id or args.system_name),
            "--teacher-ckpt", str(args.teacher_ckpt),
            "--teacher-batch-size", str(args.teacher_batch_size),
            "--train-seeds", *[str(seed) for seed in args.train_seeds],
            "--hard-seeds", *[str(seed) for seed in args.hard_seeds],
            "--tasks-per-case", str(args.tasks_per_case),
            "--candidates-per-task", str(args.candidates_per_task),
            "--max-pairs-per-task", str(args.max_pairs_per_task),
            "--preference-policy", str(args.preference_policy),
            "--reward-parallel-jobs", str(args.reward_parallel_jobs),
        ],
        env,
    )

    raw_dataset = raw_dir / "dataset" / "critic_v2_dataset.csv"
    run(
        [
            str(builder_python),
            str(CURRENT_DIR / "build_llm_sample_bank.py"),
            "--critic-dataset", str(raw_dataset),
            "--output-dir", str(bank_dir),
        ],
        env,
    )

    pair_dataset = bank_dir / "pair_samples.csv"
    candidate_dataset = bank_dir / "candidate_samples.csv"
    run(
        [
            str(builder_python),
            str(CURRENT_DIR / "build_actor_dataset.py"),
            "--pair-dataset", str(pair_dataset),
            "--output-dir", str(actor_dataset_dir),
        ],
        env,
    )
    run(
        [
            str(builder_python),
            str(CURRENT_DIR / "build_surrogate_dataset.py"),
            "--candidate-dataset", str(candidate_dataset),
            "--output-dir", str(surrogate_dataset_dir),
        ],
        env,
    )

    smoke_outputs: Dict[str, str] = {}
    if args.run_critic_dry_run:
        run(
            [
                str(trainer_python),
                str(LLM_ROOT / "train_contrastive_discriminator.py"),
                "--data-path", str(raw_dataset),
                "--output-dir", str(critic_dry_run_dir),
                "--dataset-format", "critic_v2_multitask",
                "--dry-run",
            ],
            env,
        )
        smoke_outputs["critic_dry_run_summary"] = str(critic_dry_run_dir / "dataset_dry_run_summary.json")
    if args.run_critic_smoke:
        run(
            [
                str(trainer_python),
                str(LLM_ROOT / "train_contrastive_discriminator.py"),
                "--data-path", str(raw_dataset),
                "--output-dir", str(critic_smoke_dir),
                "--dataset-format", "critic_v2_multitask",
                "--epochs", str(args.critic_smoke_epochs),
                "--max-rows", str(args.critic_smoke_max_rows),
            ],
            env,
        )
        smoke_outputs["critic_training_summary"] = str(critic_smoke_dir / "training_summary.json")
    if args.run_train_smoke:
        run(
            [
                str(trainer_python),
                str(DN_ROOT / "actor" / "train_candidate_actor.py"),
                "--dataset", str(actor_dataset_dir / "actor_dataset.csv"),
                "--output-dir", str(actor_smoke_dir),
                "--epochs", str(args.smoke_epochs),
            ],
            env,
        )
        run(
            [
                str(trainer_python),
                str(DN_ROOT / "shield" / "train_fast_surrogate.py"),
                "--dataset", str(surrogate_dataset_dir / "surrogate_dataset.csv"),
                "--output-dir", str(surrogate_smoke_dir),
                "--epochs", str(args.smoke_epochs),
            ],
            env,
        )
        smoke_outputs = {
            "actor_training_summary": str(actor_smoke_dir / "training_summary.json"),
            "surrogate_training_summary": str(surrogate_smoke_dir / "training_summary.json"),
        }

    raw_summary = read_json(raw_dir / "dataset" / "critic_v2_dataset_summary.json")
    bank_summary = read_json(bank_dir / "sample_bank_summary.json")
    actor_summary = read_json(actor_dataset_dir / "actor_dataset_summary.json")
    surrogate_summary = read_json(surrogate_dataset_dir / "surrogate_dataset_summary.json")
    raw_split_paths = build_raw_split_csvs(
        raw_dataset,
        bank_summary.get("split_summary", {}).get("seed_split_map", {}),
    )
    critic_dry_run_summary = read_json(critic_dry_run_dir / "dataset_dry_run_summary.json") if args.run_critic_dry_run else {}
    critic_train_summary = read_json(critic_smoke_dir / "training_summary.json") if args.run_critic_smoke else {}

    pipeline_summary = {
        "builder_python": str(builder_python),
        "trainer_python": str(trainer_python),
        "data_dir": str(args.data_dir),
        "system_name": str(args.system_name),
        "feeder_group_id": str(args.feeder_group_id or args.system_name),
        "preference_policy": str(args.preference_policy),
        "raw_pair_rows": int(raw_summary.get("row_count", 0)),
        "candidate_rows": int(bank_summary.get("candidate_row_count", 0)),
        "pair_rows": int(bank_summary.get("pair_row_count", 0)),
        "candidate_bucket_breakdown": bank_summary.get("candidate_bucket_breakdown", {}),
        "pair_bucket_breakdown": bank_summary.get("pair_bucket_breakdown", {}),
        "split_summary": bank_summary.get("split_summary", {}),
        "quality_summary": bank_summary.get("quality_summary", {}),
        "fine_tuning_readiness": bank_summary.get("fine_tuning_readiness", {}),
        "actor_dataset_rows": int(actor_summary.get("row_count", 0)),
        "surrogate_dataset_rows": int(surrogate_summary.get("row_count", 0)),
        "paths": {
            "raw_dataset": str(raw_dataset),
            "sample_bank_dir": str(bank_dir),
            "actor_dataset_csv": str(actor_dataset_dir / "actor_dataset.csv"),
            "surrogate_dataset_csv": str(surrogate_dataset_dir / "surrogate_dataset.csv"),
            **raw_split_paths,
            **smoke_outputs,
        },
        "gate_checks": {
            "has_positive_negative_boundary_mix": all(
                int(bank_summary.get("candidate_bucket_breakdown", {}).get(key, 0)) > 0
                for key in ("strong_positive", "strong_negative", "boundary")
            ),
            "has_failure_seed_pairs": int(bank_summary.get("pair_bucket_breakdown", {}).get("failure_seed", 0)) > 0,
            "has_teacher_disagreement_pairs": int(bank_summary.get("pair_bucket_breakdown", {}).get("teacher_disagreement", 0)) > 0,
            "actor_dataset_nonempty": int(actor_summary.get("row_count", 0)) > 0,
            "surrogate_dataset_nonempty": int(surrogate_summary.get("row_count", 0)) > 0,
            "candidate_json_parse_ok": bool(bank_summary.get("fine_tuning_readiness", {}).get("candidate_context_json_ok", False) and bank_summary.get("fine_tuning_readiness", {}).get("candidate_numeric_vector_ok", False)),
            "pair_json_parse_ok": bool(bank_summary.get("fine_tuning_readiness", {}).get("pair_context_json_ok", False) and bank_summary.get("fine_tuning_readiness", {}).get("pair_numeric_vector_ok", False)),
            "has_nontrain_split": bool(bank_summary.get("fine_tuning_readiness", {}).get("has_val_or_test_split", False)),
            "critic_dry_run_ok": bool(bool(critic_dry_run_summary) and critic_dry_run_summary.get("dataset_format") == "critic_v2_multitask"),
            "critic_smoke_completed": bool(bool(critic_train_summary)),
        },
    }
    (output_dir / "pipeline_summary.json").write_text(json.dumps(pipeline_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# LLM Sample Bank Pipeline",
        "",
        "## Configuration",
        f"- train_seeds: `{args.train_seeds}`",
        f"- hard_seeds: `{args.hard_seeds}`",
        f"- tasks_per_case: `{args.tasks_per_case}`",
        f"- candidates_per_task: `{args.candidates_per_task}`",
        f"- max_pairs_per_task: `{args.max_pairs_per_task}`",
        f"- run_train_smoke: `{args.run_train_smoke}`",
        f"- run_critic_dry_run: `{args.run_critic_dry_run}`",
        f"- run_critic_smoke: `{args.run_critic_smoke}`",
        "",
        "## Outputs",
        f"- Raw dataset: `{raw_dataset.as_posix()}`",
        f"- Sample bank: `{bank_dir.as_posix()}`",
        f"- Actor dataset: `{(actor_dataset_dir / 'actor_dataset.csv').as_posix()}`",
        f"- Surrogate dataset: `{(surrogate_dataset_dir / 'surrogate_dataset.csv').as_posix()}`",
        "",
        "## Summary",
        f"- Raw pair rows: `{pipeline_summary['raw_pair_rows']}`",
        f"- Candidate rows: `{pipeline_summary['candidate_rows']}`",
        f"- Pair rows: `{pipeline_summary['pair_rows']}`",
        f"- Candidate buckets: `{json.dumps(pipeline_summary['candidate_bucket_breakdown'], ensure_ascii=False)}`",
        f"- Pair buckets: `{json.dumps(pipeline_summary['pair_bucket_breakdown'], ensure_ascii=False)}`",
        f"- Split summary: `{json.dumps(pipeline_summary['split_summary'], ensure_ascii=False)}`",
        f"- Actor dataset rows: `{pipeline_summary['actor_dataset_rows']}`",
        f"- Surrogate dataset rows: `{pipeline_summary['surrogate_dataset_rows']}`",
        "",
        "## Gate Checks",
    ]
    for key, value in pipeline_summary["gate_checks"].items():
        lines.append(f"- `{key}`: `{value}`")
    (output_dir / "pipeline_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(pipeline_summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
