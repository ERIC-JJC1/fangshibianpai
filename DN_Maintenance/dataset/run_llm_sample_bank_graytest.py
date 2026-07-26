#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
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
    parser = argparse.ArgumentParser(description="Run a small 402 gray test for the unified LLM sample bank")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--python-executable",
        default=None,
        help="Interpreter used for the raw dataset builder and sample-bank builder. Defaults to DN_Maintenance/venv/bin/python when available.",
    )
    parser.add_argument(
        "--teacher-ckpt",
        default=str(LLM_ROOT / "checkpoints" / "contrastive_discriminator" / "best_model"),
    )
    parser.add_argument("--train-seeds", nargs="*", type=int, default=[101, 103, 107])
    parser.add_argument("--hard-seeds", nargs="*", type=int, default=[11, 83])
    parser.add_argument("--tasks-per-case", type=int, default=4)
    parser.add_argument("--candidates-per-task", type=int, default=6)
    parser.add_argument("--max-pairs-per-task", type=int, default=8)
    parser.add_argument("--reward-parallel-jobs", type=int, default=1)
    return parser.parse_args()


def run_cmd(cmd: List[str], workdir: Path) -> None:
    completed = subprocess.run(cmd, cwd=str(workdir), check=True)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) if args.output_dir else REPORTS_ROOT / f"llm_sample_bank_graytest_{timestamp}"
    raw_dir = output_dir / "raw_critic_dataset"
    bank_dir = output_dir / "sample_bank"
    output_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["DN_MAINTENANCE_REWARD_PARALLEL_JOBS"] = str(max(int(args.reward_parallel_jobs), 1))

    default_runner = DN_ROOT / "venv" / "bin" / "python"
    runner = Path(args.python_executable) if args.python_executable else (default_runner if default_runner.exists() else Path(sys.executable))

    raw_cmd = [
        str(runner),
        str(LLM_ROOT / "datasets" / "build_critic_v2_dataset.py"),
        "--output-dir", str(raw_dir),
        "--data-dir", str(DN_ROOT),
        "--teacher-ckpt", str(args.teacher_ckpt),
        "--train-seeds", *[str(seed) for seed in args.train_seeds],
        "--hard-seeds", *[str(seed) for seed in args.hard_seeds],
        "--tasks-per-case", str(args.tasks_per_case),
        "--candidates-per-task", str(args.candidates_per_task),
        "--max-pairs-per-task", str(args.max_pairs_per_task),
        "--reward-parallel-jobs", str(args.reward_parallel_jobs),
    ]
    subprocess.run(raw_cmd, cwd=str(PROJECT_ROOT), check=True, env=env)

    raw_dataset = raw_dir / "dataset" / "critic_v2_dataset.csv"
    bank_cmd = [
        str(runner),
        str(CURRENT_DIR / "build_llm_sample_bank.py"),
        "--critic-dataset", str(raw_dataset),
        "--output-dir", str(bank_dir),
    ]
    subprocess.run(bank_cmd, cwd=str(PROJECT_ROOT), check=True, env=env)

    raw_summary = read_json(raw_dir / "dataset" / "critic_v2_dataset_summary.json")
    bank_summary = read_json(bank_dir / "sample_bank_summary.json")

    candidate_buckets = bank_summary.get("candidate_bucket_breakdown", {})
    pair_buckets = bank_summary.get("pair_bucket_breakdown", {})
    graytest_summary = {
        "python_executable": str(runner),
        "raw_summary_path": str(raw_dir / "dataset" / "critic_v2_dataset_summary.json"),
        "sample_bank_summary_path": str(bank_dir / "sample_bank_summary.json"),
        "raw_pair_rows": int(raw_summary.get("row_count", 0)),
        "candidate_rows": int(bank_summary.get("candidate_row_count", 0)),
        "pair_rows": int(bank_summary.get("pair_row_count", 0)),
        "candidate_bucket_breakdown": candidate_buckets,
        "pair_bucket_breakdown": pair_buckets,
        "gate_checks": {
            "has_strong_negative_candidates": int(candidate_buckets.get("strong_negative", 0)) > 0,
            "has_boundary_candidates": int(candidate_buckets.get("boundary", 0)) > 0,
            "has_failure_seed_pairs": int(pair_buckets.get("failure_seed", 0)) > 0,
            "has_teacher_disagreement_pairs": int(pair_buckets.get("teacher_disagreement", 0)) > 0,
        },
    }

    summary_path = output_dir / "graytest_summary.json"
    report_path = output_dir / "graytest_report.md"
    summary_path.write_text(json.dumps(graytest_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# LLM Sample Bank Gray Test",
        "",
        "## Outputs",
        f"- Raw critic dataset: `{raw_dataset.as_posix()}`",
        f"- Sample bank dir: `{bank_dir.as_posix()}`",
        f"- Summary json: `{summary_path.as_posix()}`",
        "",
        "## Gray-Test Configuration",
        f"- train_seeds: `{args.train_seeds}`",
        f"- hard_seeds: `{args.hard_seeds}`",
        f"- tasks_per_case: `{args.tasks_per_case}`",
        f"- candidates_per_task: `{args.candidates_per_task}`",
        f"- max_pairs_per_task: `{args.max_pairs_per_task}`",
        "",
        "## Results",
        f"- Raw pair rows: `{graytest_summary['raw_pair_rows']}`",
        f"- Candidate rows: `{graytest_summary['candidate_rows']}`",
        f"- Pair rows: `{graytest_summary['pair_rows']}`",
        f"- Candidate buckets: `{json.dumps(candidate_buckets, ensure_ascii=False)}`",
        f"- Pair buckets: `{json.dumps(pair_buckets, ensure_ascii=False)}`",
        "",
        "## Gate Checks",
    ]
    for key, value in graytest_summary["gate_checks"].items():
        lines.append(f"- `{key}`: `{value}`")
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(graytest_summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
