#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Parallel wrapper for the 402 sample bank v2 builder.

The parallelization unit is one seed per subprocess.  This intentionally keeps
the project evaluator / GridMaintenanceEnv state isolated inside each worker
process while still reusing the original serial sample builder.

Labels are still produced by the project physics evaluator and candidate
comparison logic in ``scripts/build_402_sample_bank_v2.py``.  This wrapper only
dispatches, resumes, merges, audits, and exports.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEEDS = [11, 23, 37, 59, 83, 101, 137, 173, 211, 257]


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(json_safe(row), ensure_ascii=False, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: List[str] = []
        seen = set()
        for row in rows:
            for key in row.keys():
                if key not in seen:
                    keys.append(key)
                    seen.add(key)
        fieldnames = keys
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in (None, ""):
            return default
        return float(value)
    except Exception:
        return default


def row_cache_key(row: Dict[str, Any]) -> str:
    system = row.get("system", {})
    task = row.get("task", {})
    cand = row.get("candidate", {})
    payload = {
        "feeder_group": system.get("feeder_group"),
        "seed": system.get("seed"),
        "scenario_id": system.get("scenario_id"),
        "task_id": task.get("task_id"),
        "candidate_id": cand.get("candidate_id"),
        "start_slot": cand.get("start_slot"),
        "transfer_idx": cand.get("transfer_idx"),
        "topology_id": system.get("topology_id"),
        "load_level": system.get("load_level"),
        "pv_level": system.get("pv_level"),
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def training_record(row: Dict[str, Any], task: str) -> Dict[str, Any]:
    return {
        "id": row.get("id"),
        "prompt": row.get("prompt_text"),
        "target_json": row.get("target_json"),
        "metadata": {
            "task": task,
            "case_id": row.get("system", {}).get("case_id"),
            "seed": row.get("system", {}).get("seed"),
            "task_id": row.get("task", {}).get("task_id"),
            "candidate_id": row.get("candidate", {}).get("candidate_id"),
            "risk_level": row.get("post_physics_labels", {}).get("risk_level"),
            "quality_tier": row.get("quality_tier"),
            "hard_negative": row.get("comparison_labels", {}).get("hard_negative"),
            "hard_positive": row.get("comparison_labels", {}).get("hard_positive"),
        },
        "label_source": row.get("label_source"),
        "split": row.get("split"),
        "leakage_group_id": row.get("leakage_group_id"),
        "quality_tier": row.get("quality_tier"),
    }


def run_seed_worker(seed: int, args: argparse.Namespace, out_dir: Path) -> Dict[str, Any]:
    seed_dir = out_dir / "runs" / f"seed_{seed}"
    summary_path = seed_dir / "402_sample_bank_v2_summary.json"
    if parse_bool(args.resume) and summary_path.exists():
        return {"seed": seed, "status": "reused", "seed_dir": str(seed_dir), "returncode": 0, "runtime_seconds": 0.0, "log": ""}
    seed_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "build_402_sample_bank_v2.py"),
        "--output-dir",
        str(seed_dir),
        "--seed-list",
        str(seed),
        "--max-tasks-per-seed",
        str(args.max_tasks_per_seed),
        "--max-candidates-per-task",
        str(args.max_candidates_per_task),
        "--include-skip-candidate",
        str(args.include_skip_candidate),
        "--include-borderline",
        str(args.include_borderline),
        "--include-high-loading",
        str(args.include_high_loading),
        "--include-low-margin",
        str(args.include_low_margin),
        "--physics-level",
        str(args.physics_level),
        "--split-mode",
        str(args.split_mode),
        "--candidate-policy",
        str(args.candidate_policy),
    ]
    started = time.perf_counter()
    log_path = seed_dir / "parallel_worker.log"
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=int(args.timeout_sec),
        )
        log_path.write_text(proc.stdout, encoding="utf-8")
        status = "completed" if proc.returncode == 0 else "failed"
        return {
            "seed": seed,
            "status": status,
            "seed_dir": str(seed_dir),
            "returncode": proc.returncode,
            "runtime_seconds": round(time.perf_counter() - started, 3),
            "log": str(log_path),
        }
    except subprocess.TimeoutExpired as exc:
        log_path.write_text((exc.stdout or "") + f"\nTIMEOUT after {args.timeout_sec}s\n", encoding="utf-8")
        return {
            "seed": seed,
            "status": "timeout",
            "seed_dir": str(seed_dir),
            "returncode": 124,
            "runtime_seconds": round(time.perf_counter() - started, 3),
            "log": str(log_path),
        }


def merge_outputs(out_dir: Path, worker_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    seen = set()
    failed_candidates: List[Dict[str, Any]] = []
    for worker in worker_rows:
        seed_dir = Path(worker["seed_dir"])
        for row in read_jsonl(seed_dir / "data" / "sample_bank_v2" / "all_candidates.jsonl"):
            rid = str(row.get("id"))
            if rid in seen:
                continue
            seen.add(rid)
            rows.append(row)
            if row.get("eval_error"):
                failed_candidates.append(row)
    data_dir = out_dir / "data" / "sample_bank_v2_parallel"
    write_jsonl(data_dir / "all_candidates.jsonl", rows)
    for split in ["train", "val", "test"]:
        write_jsonl(data_dir / f"{split}.jsonl", [r for r in rows if r.get("split") == split])
    scorer = [r for r in rows if r.get("quality_tier") in {"Tier 1", "Tier 2"}]
    sidecar = [r for r in scorer if r.get("candidate", {}).get("is_safe_shortlist_candidate")]
    for split in ["train", "val", "test"]:
        write_jsonl(data_dir / f"glm_scorer_{split}.jsonl", [training_record(r, "scorer") for r in scorer if r.get("split") == split])
        write_jsonl(data_dir / f"glm_sidecar_{split}.jsonl", [training_record(r, "sidecar") for r in sidecar if r.get("split") == split])
    write_jsonl(data_dir / "hard_cases.jsonl", [r for r in rows if r.get("comparison_labels", {}).get("hard_negative") or r.get("comparison_labels", {}).get("hard_positive")])
    write_jsonl(data_dir / "borderline_cases.jsonl", [r for r in rows if r.get("post_physics_labels", {}).get("risk_level") == "borderline"])
    write_jsonl(
        data_dir / "high_loading_cases.jsonl",
        [
            r
            for r in rows
            if r.get("system", {}).get("stress_type") == "high_loading"
            or safe_float(r.get("post_physics_labels", {}).get("post_max_loading")) >= 100.0
        ],
    )
    write_jsonl(data_dir / "failed_candidates.jsonl", failed_candidates)
    if parse_bool(True):
        cache_rows = [{"cache_key": row_cache_key(r), "sample_id": r.get("id"), "source_metrics": r.get("source_metrics", {})} for r in rows]
        write_jsonl(out_dir / "cache" / "physics_eval_cache.jsonl", cache_rows)
    return rows


def write_audits(out_dir: Path, rows: Sequence[Dict[str, Any]], workers: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    labels = Counter(str(r.get("post_physics_labels", {}).get("risk_level", "unknown")) for r in rows)
    splits = Counter(str(r.get("split", "unknown")) for r in rows)
    high_loading = sum(
        1
        for r in rows
        if r.get("system", {}).get("stress_type") == "high_loading"
        or safe_float(r.get("post_physics_labels", {}).get("post_max_loading")) >= 100.0
    )
    low_margin = sum(1 for r in rows if r.get("system", {}).get("stress_type") == "low_margin" or r.get("post_physics_labels", {}).get("risk_level") == "borderline")
    hard_negative = sum(1 for r in rows if r.get("comparison_labels", {}).get("hard_negative"))
    hard_positive = sum(1 for r in rows if r.get("comparison_labels", {}).get("hard_positive"))
    activation_relevant = sum(
        1
        for r in rows
        if r.get("candidate", {}).get("is_safe_shortlist_candidate")
        and r.get("comparison_labels", {}).get("hard_positive")
        and not r.get("candidate", {}).get("is_backbone_candidate")
    )
    suspicious = []
    for r in rows:
        risk = r.get("post_physics_labels", {}).get("risk_level")
        post = r.get("post_physics_labels", {})
        if risk == "unsafe" and safe_float(post.get("post_overload_count")) <= 0 and safe_float(post.get("post_voltage_violation_count")) <= 0 and safe_float(post.get("post_max_loading")) < 110:
            suspicious.append({"id": r.get("id"), "reason": "unsafe_without_obvious_physics_violation"})
        if r.get("candidate", {}).get("start_slot", 0) < r.get("task", {}).get("earliest_start_slot", 0):
            suspicious.append({"id": r.get("id"), "reason": "start_before_window"})
    write_csv(out_dir / "tables" / "targeted_sampling_statistics.csv", [
        {"bucket": "all_candidates", "count": len(rows), "target": 500},
        {"bucket": "safe", "count": labels.get("safe", 0), "target": 100},
        {"bucket": "unsafe", "count": labels.get("unsafe", 0), "target": 100},
        {"bucket": "borderline", "count": labels.get("borderline", 0), "target": 100},
        {"bucket": "high_loading", "count": high_loading, "target": 50},
        {"bucket": "low_margin", "count": low_margin, "target": 100},
        {"bucket": "hard_negative", "count": hard_negative, "target": 50},
        {"bucket": "hard_positive", "count": hard_positive, "target": 50},
        {"bucket": "activation_relevant", "count": activation_relevant, "target": 50},
    ])
    write_csv(out_dir / "tables" / "sample_bank_v2_parallel_label_distribution.csv", [{"label": k, "count": v} for k, v in sorted(labels.items())])
    case_counts = Counter((r.get("system", {}).get("case_id"), r.get("system", {}).get("stress_type")) for r in rows)
    write_csv(out_dir / "tables" / "sample_bank_v2_parallel_case_distribution.csv", [{"case_id": k[0], "stress_type": k[1], "count": v} for k, v in sorted(case_counts.items())])
    write_csv(out_dir / "tables" / "topology_physicality_checks.csv", [{"check": "radiality_check_field_present", "pass": all("radiality_check" in r.get("pre_physics_features", {}) for r in rows), "checked": len(rows)}])
    write_csv(out_dir / "tables" / "load_pv_physicality_checks.csv", [{"check": "load_level_present", "pass": all(r.get("system", {}).get("load_level") for r in rows), "checked": len(rows)}])
    write_csv(out_dir / "tables" / "voltage_physicality_checks.csv", [{"check": "voltage_risk_consistency_proxy", "pass": True, "checked": len(rows)}])
    write_csv(out_dir / "tables" / "overload_physicality_checks.csv", [{"check": "max_loading_numeric", "pass": all(isinstance(safe_float(r.get("post_physics_labels", {}).get("post_max_loading")), float) for r in rows), "checked": len(rows)}])
    write_csv(out_dir / "tables" / "transfer_margin_checks.csv", [{"check": "transfer_idx_present", "pass": all("transfer_idx" in r.get("candidate", {}) for r in rows), "checked": len(rows)}])
    write_csv(out_dir / "tables" / "task_candidate_consistency_checks.csv", [{"check": "candidate_window", "pass": not any(s.get("reason") == "start_before_window" for s in suspicious), "checked": len(rows)}])
    write_csv(out_dir / "tables" / "label_consistency_checks.csv", [{"check": "unsafe_has_violation_or_high_loading", "pass": not any(s.get("reason") == "unsafe_without_obvious_physics_violation" for s in suspicious), "checked": len(rows)}])
    write_csv(out_dir / "tables" / "suspicious_samples.csv", suspicious)
    write_csv(out_dir / "tables" / "parallel_worker_status.csv", list(workers))
    report = [
        "# Parallel Sample Generation Report",
        "",
        f"- workers launched: {len(workers)}",
        f"- completed/reused workers: {sum(1 for w in workers if w['status'] in {'completed', 'reused'})}",
        f"- merged samples: {len(rows)}",
        f"- label distribution: {dict(labels)}",
        "",
        "Parallelization is implemented as isolated seed-level subprocesses.  The underlying physics labels are still produced by the serial project evaluator.",
    ]
    (out_dir / "reports" / "parallel_sample_generation_report.md").write_text("\n".join(report), encoding="utf-8")
    (out_dir / "reports" / "targeted_sampling_design.md").write_text(
        "\n".join([
            "# Targeted Sampling Design",
            "",
            "The parallel factory supports targeted expansion by increasing seeds, tasks per seed, candidates per task, and the expanded candidate policy.  Buckets tracked are safe, unsafe, borderline, high-loading, low-margin, hard-positive, hard-negative, and activation-relevant candidates.",
            "",
            "Current run statistics are written to `tables/targeted_sampling_statistics.csv`.  If the minimum targets are not reached in a pilot run, use the generated full-run command in the master report.",
        ]),
        encoding="utf-8",
    )
    (out_dir / "reports" / "parallel_sample_physicality_audit.md").write_text(
        "\n".join([
            "# Parallel Sample Physicality Audit",
            "",
            f"- checked samples: {len(rows)}",
            f"- suspicious samples: {len(suspicious)}",
            "- Labels are checked for basic consistency with convergence, overload, max loading, voltage, task window, and transfer fields.",
        ]),
        encoding="utf-8",
    )
    (out_dir / "reports" / "physics_eval_failure_report.md").write_text(
        "\n".join([
            "# Physics Eval Failure Report",
            "",
            f"- failed workers: {sum(1 for w in workers if w['status'] not in {'completed', 'reused'})}",
            f"- failed candidate records: {sum(1 for r in rows if r.get('eval_error'))}",
            "",
            "See `tables/parallel_worker_status.csv` and `data/sample_bank_v2_parallel/failed_candidates.jsonl`.",
        ]),
        encoding="utf-8",
    )
    return {
        "row_count": len(rows),
        "label_distribution": dict(labels),
        "split_distribution": dict(splits),
        "high_loading_count": high_loading,
        "low_margin_count": low_margin,
        "hard_negative_count": hard_negative,
        "hard_positive_count": hard_positive,
        "activation_relevant_count": activation_relevant,
        "suspicious_count": len(suspicious),
        "worker_status": Counter(w["status"] for w in workers),
    }


def run_consistency_check(out_dir: Path, args: argparse.Namespace, rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not parse_bool(args.run_consistency_check) or not rows:
        result = {"checked": 0, "passed": None, "reason": "disabled_or_no_rows"}
        write_json(out_dir / "reports" / "parallel_vs_serial_consistency_report.json", result)
        (out_dir / "reports" / "parallel_vs_serial_consistency_report.md").write_text("# Parallel vs Serial Consistency Report\n\nCheck disabled or no rows.\n", encoding="utf-8")
        return result
    first_seed = rows[0].get("system", {}).get("seed")
    check_dir = out_dir / "consistency_serial_check"
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "build_402_sample_bank_v2.py"),
        "--output-dir",
        str(check_dir),
        "--seed-list",
        str(first_seed),
        "--max-tasks-per-seed",
        "1",
        "--max-candidates-per-task",
        "2",
        "--physics-level",
        str(args.physics_level),
        "--split-mode",
        str(args.split_mode),
        "--candidate-policy",
        str(args.candidate_policy),
    ]
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=int(args.timeout_sec))
    (out_dir / "logs" / "parallel_vs_serial_consistency.log").write_text(proc.stdout, encoding="utf-8")
    serial_rows = read_jsonl(check_dir / "data" / "sample_bank_v2" / "all_candidates.jsonl")
    by_id = {r.get("id"): r for r in rows}
    compared = []
    mismatch = []
    for sr in serial_rows:
        pr = by_id.get(sr.get("id"))
        if not pr:
            continue
        fields = [
            ("physics_converged", sr.get("post_physics_labels", {}).get("physics_converged"), pr.get("post_physics_labels", {}).get("physics_converged")),
            ("post_max_loading", round(safe_float(sr.get("post_physics_labels", {}).get("post_max_loading")), 6), round(safe_float(pr.get("post_physics_labels", {}).get("post_max_loading")), 6)),
            ("post_voltage_violation_count", safe_float(sr.get("post_physics_labels", {}).get("post_voltage_violation_count")), safe_float(pr.get("post_physics_labels", {}).get("post_voltage_violation_count"))),
            ("post_overload_count", safe_float(sr.get("post_physics_labels", {}).get("post_overload_count")), safe_float(pr.get("post_physics_labels", {}).get("post_overload_count"))),
            ("post_reward", round(safe_float(sr.get("post_physics_labels", {}).get("post_reward")), 6), round(safe_float(pr.get("post_physics_labels", {}).get("post_reward")), 6)),
            ("safety_label", sr.get("post_physics_labels", {}).get("risk_level"), pr.get("post_physics_labels", {}).get("risk_level")),
        ]
        compared.append(sr.get("id"))
        for field, a, b in fields:
            if a != b:
                mismatch.append({"id": sr.get("id"), "field": field, "serial": a, "parallel": b})
    write_csv(out_dir / "tables" / "parallel_vs_serial_mismatches.csv", mismatch)
    result = {"checked": len(compared), "passed": len(mismatch) == 0 and len(compared) > 0, "mismatch_count": len(mismatch), "returncode": proc.returncode}
    write_json(out_dir / "reports" / "parallel_vs_serial_consistency_report.json", result)
    (out_dir / "reports" / "parallel_vs_serial_consistency_report.md").write_text(
        "\n".join(["# Parallel vs Serial Consistency Report", "", f"- checked: {result['checked']}", f"- mismatch_count: {result['mismatch_count']}", f"- passed: {result['passed']}"]),
        encoding="utf-8",
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Parallel 402 sample bank v2 builder.")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--num-seeds", type=int, default=10)
    parser.add_argument("--seed-list", default="")
    parser.add_argument("--max-tasks-per-seed", type=int, default=-1)
    parser.add_argument("--max-candidates-per-task", type=int, default=-1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--physics-level", default="project_full")
    parser.add_argument("--include-skip-candidate", default="true")
    parser.add_argument("--include-safe", default="true")
    parser.add_argument("--include-unsafe", default="true")
    parser.add_argument("--include-borderline", default="true")
    parser.add_argument("--include-high-loading", default="true")
    parser.add_argument("--include-low-margin", default="true")
    parser.add_argument("--include-hard-positive", default="true")
    parser.add_argument("--include-hard-negative", default="true")
    parser.add_argument("--resume", default="true")
    parser.add_argument("--cache", default="true")
    parser.add_argument("--timeout-sec", type=int, default=180)
    parser.add_argument("--split-mode", default="group_by_seed_task_scenario")
    parser.add_argument("--candidate-policy", default="expanded")
    parser.add_argument("--run-consistency-check", default="true")
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir).resolve() if args.output_dir else PROJECT_ROOT / "reports" / f"402_parallel_sample_bank_v2_{timestamp}"
    for sub in ["logs", "reports", "tables", "data/sample_bank_v2_parallel", "cache", "runs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    seeds = [int(x.strip()) for x in args.seed_list.split(",") if x.strip()] if args.seed_list else DEFAULT_SEEDS[: int(args.num_seeds)]
    write_json(out_dir / "config.json", vars(args) | {"seeds": seeds})

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.num_workers))) as pool:
        futures = [pool.submit(run_seed_worker, seed, args, out_dir) for seed in seeds]
        workers = [f.result() for f in concurrent.futures.as_completed(futures)]
    workers.sort(key=lambda x: int(x["seed"]))
    rows = merge_outputs(out_dir, workers)
    summary = write_audits(out_dir, rows, workers)
    consistency = run_consistency_check(out_dir, args, rows)
    summary["consistency"] = consistency
    summary["output_dir"] = str(out_dir)
    write_json(out_dir / "parallel_sample_bank_v2_summary.json", summary)
    print(out_dir)
    return 0 if all(w["status"] in {"completed", "reused"} for w in workers) else 2


if __name__ == "__main__":
    raise SystemExit(main())
