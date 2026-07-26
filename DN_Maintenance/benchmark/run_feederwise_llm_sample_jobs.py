#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run feeder-wise LLM sample generation jobs with resume and status tracking."""

from __future__ import annotations

import argparse
import csv
import json
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_ROOT = PROJECT_ROOT / "reports"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run feeder-wise sample generation jobs from a plan directory.")
    parser.add_argument("--plan-dir", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--feeder-groups", nargs="*", default=None)
    parser.add_argument("--feeder-types", nargs="*", default=None)
    parser.add_argument("--max-jobs", type=int, default=None)
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tasks-per-case", type=int, default=None)
    parser.add_argument("--candidates-per-task", type=int, default=None)
    parser.add_argument("--max-pairs-per-task", type=int, default=None)
    parser.add_argument("--train-seeds", nargs="*", type=int, default=None)
    parser.add_argument("--hard-seeds", nargs="*", type=int, default=None)
    parser.add_argument("--builder-python", default=None, help="Override builder interpreter used by run_llm_sample_bank_pipeline.py.")
    parser.add_argument("--trainer-python", default=None, help="Override trainer interpreter used by run_llm_sample_bank_pipeline.py.")
    parser.add_argument(
        "--reward-parallel-jobs",
        type=int,
        default=None,
        help="Override full-physics/reward parallel jobs passed to run_llm_sample_bank_pipeline.py.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_rows(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        if not fields:
            f.write("")
            return
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def latest_plan_dir() -> Path:
    candidates = sorted(
        REPORTS_ROOT.glob("feederwise_llm_sample_preparation_*"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError("No feederwise_llm_sample_preparation_* report directory exists.")
    return candidates[0]


def replace_arg(tokens: List[str], name: str, values: Sequence[str]) -> List[str]:
    result: List[str] = []
    idx = 0
    while idx < len(tokens):
        token = tokens[idx]
        if token == name:
            idx += 1
            while idx < len(tokens) and not tokens[idx].startswith("--"):
                idx += 1
            result.append(name)
            result.extend(values)
            continue
        result.append(token)
        idx += 1
    if name not in result:
        result.append(name)
        result.extend(values)
    return result


def apply_overrides(command: str, args: argparse.Namespace) -> List[str]:
    tokens = shlex.split(command)
    if args.tasks_per_case is not None:
        tokens = replace_arg(tokens, "--tasks-per-case", [str(args.tasks_per_case)])
    if args.candidates_per_task is not None:
        tokens = replace_arg(tokens, "--candidates-per-task", [str(args.candidates_per_task)])
    if args.max_pairs_per_task is not None:
        tokens = replace_arg(tokens, "--max-pairs-per-task", [str(args.max_pairs_per_task)])
    if args.train_seeds is not None:
        tokens = replace_arg(tokens, "--train-seeds", [str(seed) for seed in args.train_seeds])
    if args.hard_seeds is not None:
        tokens = replace_arg(tokens, "--hard-seeds", [str(seed) for seed in args.hard_seeds])
    if args.builder_python:
        tokens = replace_arg(tokens, "--builder-python", [str(args.builder_python)])
    if args.trainer_python:
        tokens = replace_arg(tokens, "--trainer-python", [str(args.trainer_python)])
    if args.reward_parallel_jobs is not None:
        tokens = replace_arg(tokens, "--reward-parallel-jobs", [str(max(int(args.reward_parallel_jobs), 1))])
    return tokens


def dataset_ready(row: Dict[str, str]) -> bool:
    expected = Path(row.get("expected_raw_dataset", ""))
    if not expected.exists():
        return False
    summary = expected.parent / "critic_v2_dataset_summary.json"
    if not summary.exists():
        return False
    try:
        payload = json.loads(summary.read_text(encoding="utf-8"))
    except Exception:
        return False
    return int(payload.get("row_count", 0)) > 0


def select_jobs(rows: List[Dict[str, str]], args: argparse.Namespace) -> List[Dict[str, str]]:
    selected = list(rows)
    if args.feeder_groups:
        allowed = set(args.feeder_groups)
        selected = [row for row in selected if row.get("feeder_group") in allowed]
    if args.feeder_types:
        allowed = set(args.feeder_types)
        selected = [row for row in selected if row.get("feeder_type") in allowed]
    if args.resume:
        selected = [row for row in selected if not dataset_ready(row)]
    if args.max_jobs is not None:
        selected = selected[: max(args.max_jobs, 0)]
    return selected


def main() -> int:
    args = parse_args()
    plan_dir = latest_plan_dir() if args.plan_dir == "latest" else Path(args.plan_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) if args.output_dir else plan_dir / "job_runs" / f"run_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    jobs_path = plan_dir / "tables" / "sample_generation_jobs.csv"
    jobs = read_csv_rows(jobs_path)
    selected = select_jobs(jobs, args)

    status_rows: List[Dict[str, Any]] = []
    completed = failed = skipped = 0
    for index, job in enumerate(selected, start=1):
        feeder_group = job.get("feeder_group", "")
        feeder_type = job.get("feeder_type", "")
        expected_raw_dataset = Path(job.get("expected_raw_dataset", ""))
        log_path = output_dir / "logs" / f"{feeder_group}_sample_generation.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        command_tokens = apply_overrides(job.get("command", ""), args)
        started_at = datetime.now().isoformat(timespec="seconds")
        row: Dict[str, Any] = {
            "index": index,
            "feeder_group": feeder_group,
            "feeder_type": feeder_type,
            "status": "pending",
            "started_at": started_at,
            "finished_at": "",
            "returncode": "",
            "row_count": "",
            "expected_raw_dataset": str(expected_raw_dataset),
            "log_path": str(log_path),
            "command": " ".join(shlex.quote(item) for item in command_tokens),
            "error_message": "",
        }
        if args.resume and dataset_ready(job):
            row["status"] = "skipped_existing"
            skipped += 1
            status_rows.append(row)
            write_csv_rows(output_dir / "sample_generation_status.csv", status_rows)
            continue
        if args.dry_run:
            row["status"] = "dry_run_planned"
            skipped += 1
            status_rows.append(row)
            write_csv_rows(output_dir / "sample_generation_status.csv", status_rows)
            continue

        row["status"] = "running"
        status_rows.append(row)
        write_csv_rows(output_dir / "sample_generation_status.csv", status_rows)
        try:
            with log_path.open("w", encoding="utf-8") as log_file:
                proc = subprocess.run(
                    command_tokens,
                    cwd=str(PROJECT_ROOT),
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    timeout=max(int(args.timeout_seconds), 1),
                    check=False,
                )
            row["returncode"] = proc.returncode
            row["finished_at"] = datetime.now().isoformat(timespec="seconds")
            if proc.returncode != 0:
                row["status"] = "failed"
                row["error_message"] = f"nonzero_returncode:{proc.returncode}"
                failed += 1
            elif dataset_ready(job):
                summary_path = expected_raw_dataset.parent / "critic_v2_dataset_summary.json"
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                row["status"] = "completed"
                row["row_count"] = int(summary.get("row_count", 0))
                completed += 1
            else:
                row["status"] = "failed"
                row["error_message"] = "dataset_missing_or_zero_rows"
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
        write_csv_rows(output_dir / "sample_generation_status.csv", status_rows)

    summary = {
        "plan_dir": str(plan_dir),
        "output_dir": str(output_dir),
        "selected_job_count": len(selected),
        "completed": completed,
        "failed": failed,
        "skipped": skipped,
        "dry_run": bool(args.dry_run),
        "resume": bool(args.resume),
        "timeout_seconds": int(args.timeout_seconds),
        "status_csv": str(output_dir / "sample_generation_status.csv"),
    }
    write_json(output_dir / "sample_generation_run_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
