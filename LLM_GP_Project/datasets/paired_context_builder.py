#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build real paired context samples for the physics-preserving risk critic."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import pandas as pd

CURRENT_DIR = Path(__file__).resolve().parent
LLM_ROOT = CURRENT_DIR.parent
PROJECT_ROOT = LLM_ROOT.parent
DN_ROOT = PROJECT_ROOT / "DN_Maintenance"
BENCHMARK_DIR = DN_ROOT / "benchmark"

for path in (PROJECT_ROOT, DN_ROOT, BENCHMARK_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from run_method_effectiveness_benchmark import (  # noqa: E402
    DEFAULT_EVAL_WINDOW_DAYS,
    TARGET_HORIZON_DAYS,
    build_candidate_bundle,
    build_proxy_task_snapshot,
    canonical_json,
    compare_metric_rows,
    construct_scored_plan,
    evaluate_plan,
    sha256_of,
    task_sort_key,
)
from utils.data_utils import filter_candidate_records  # noqa: E402
from utils.llm_context import build_risk_context, render_risk_prompt  # noqa: E402


DEFAULT_TRAIN_SEEDS = [101, 103, 107, 109, 113, 127]
DEFAULT_HARD_NEGATIVE_SEEDS = [11, 83]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build real paired context dataset")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-dir", default=str(DN_ROOT))
    parser.add_argument("--train-seeds", nargs="*", type=int, default=DEFAULT_TRAIN_SEEDS)
    parser.add_argument("--hard-negative-seeds", nargs="*", type=int, default=DEFAULT_HARD_NEGATIVE_SEEDS)
    parser.add_argument("--tasks-per-case", type=int, default=4)
    parser.add_argument("--candidates-per-task", type=int, default=5)
    parser.add_argument("--max-pairs-per-task", type=int, default=8)
    parser.add_argument("--reward-parallel-jobs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260420)
    return parser.parse_args()


def plan_metrics_row(eval_result: Dict[str, Any]) -> Dict[str, Any]:
    reward_summary = eval_result.get("reward_summary", {})
    total_slots = max(int(reward_summary.get("total_slots", 1)), 1)
    successful_slots = int(reward_summary.get("successful_slots", 0))
    return {
        "total_reward": float(eval_result.get("reward", 0.0)),
        "power_flow_success_rate": float(successful_slots / total_slots),
        "convergence_ratio": float(successful_slots / total_slots),
        "task_completion_ratio": 0.0,
        "voltage_violations": int(reward_summary.get("total_voltage_violations", 0)),
        "line_overloads": int(reward_summary.get("total_line_overloads", 0)),
        "max_line_loading": float(reward_summary.get("max_line_loading", 0.0)),
        "avg_voltage_deviation": float(reward_summary.get("avg_voltage_deviation", 0.0)),
    }


def build_schedule_context(
    task_snapshot: List[Dict[str, Any]],
    plan: Dict[int, Dict[str, Any]],
    skip_task_id: int,
) -> Tuple[List[Dict[str, Any]], List[Tuple[int, int]]]:
    scheduled_tasks: List[Dict[str, Any]] = []
    overlap_intervals: List[Tuple[int, int]] = []
    for task in task_snapshot:
        task_id = int(task["task_id"])
        if task_id == skip_task_id:
            continue
        selected = plan[task_id]
        if selected.get("is_skip", False):
            continue
        scheduled_task = {
            "task_id": task_id,
            "task_type": task.get("task_type"),
            "element_id": task.get("node_id") or task.get("line_id") or task.get("switch_id"),
            "feeder_id": task.get("feeder_id"),
            "region_id": task.get("region_id"),
            "start_slot": int(selected.get("start_slot", 0)),
            "duration_h": int(selected.get("duration_h", 0)),
            "transfer_idx": int(selected.get("transfer_idx", 0)),
        }
        scheduled_tasks.append(scheduled_task)
        overlap_intervals.append((scheduled_task["start_slot"], scheduled_task["duration_h"]))
    return scheduled_tasks, overlap_intervals


def candidate_context_payload(
    task: Dict[str, Any],
    candidate: Dict[str, Any],
    case_info: Dict[str, Any],
    base_plan: Dict[int, Dict[str, Any]],
    base_eval: Dict[str, Any],
) -> Dict[str, Any]:
    scheduled_tasks, overlap_intervals = build_schedule_context(
        task_snapshot=case_info["task_snapshot"],
        plan=base_plan,
        skip_task_id=int(task["task_id"]),
    )
    context = build_risk_context(
        task=task,
        time_slot=int(candidate.get("start_slot", 0)),
        transfer_option=int(candidate.get("transfer_idx", 0)),
        load_data=case_info.get("load_data"),
        planning_start_date=case_info.get("planning_start_date"),
        scheduled_tasks=scheduled_tasks,
        overlap_intervals=overlap_intervals,
        last_risk_summary=base_eval.get("reward_summary", {}),
    )
    return {
        "context": context,
        "prompt": render_risk_prompt(context),
        "scheduled_tasks": scheduled_tasks,
        "overlap_intervals": overlap_intervals,
    }


def is_hard_negative(
    case_seed: int,
    preferred_metrics: Dict[str, Any],
    rejected_metrics: Dict[str, Any],
    hard_negative_seeds: Sequence[int],
) -> Tuple[bool, str]:
    if int(case_seed) in {int(seed) for seed in hard_negative_seeds}:
        return True, f"failure_seed_{case_seed}"
    if rejected_metrics["power_flow_success_rate"] < 0.8:
        return True, "convergence_collapse"
    if rejected_metrics["voltage_violations"] - preferred_metrics["voltage_violations"] >= 500:
        return True, "voltage_collapse"
    if rejected_metrics["line_overloads"] - preferred_metrics["line_overloads"] >= 10:
        return True, "overload_collapse"
    return False, ""


def resolve_pair_preference(left_metrics: Dict[str, Any], right_metrics: Dict[str, Any]) -> int:
    comparison = compare_metric_rows(left_metrics, right_metrics)
    if comparison != 0:
        return comparison
    tie_break_keys = [
        ("total_reward", "higher"),
        ("power_flow_success_rate", "higher"),
        ("avg_voltage_deviation", "lower"),
        ("max_line_loading", "lower"),
    ]
    for key, direction in tie_break_keys:
        left_value = float(left_metrics[key])
        right_value = float(right_metrics[key])
        if abs(left_value - right_value) < 1e-9:
            continue
        if direction == "higher":
            return 1 if left_value > right_value else -1
        return 1 if left_value < right_value else -1
    return 0


def build_case_rows(
    seed: int,
    data_dir: str,
    tasks_per_case: int,
    candidates_per_task: int,
    max_pairs_per_task: int,
    hard_negative_seeds: Sequence[int],
    rng: random.Random,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    task_snapshot, metadata = build_proxy_task_snapshot(
        data_dir=data_dir,
        system_name="yantian_402",
        seed=seed,
        eval_window_days=DEFAULT_EVAL_WINDOW_DAYS,
        planning_horizon_days=TARGET_HORIZON_DAYS,
    )
    load_data = metadata.pop("load_data", None)
    candidate_bundle = build_candidate_bundle(
        task_snapshot=task_snapshot,
        data_dir=data_dir,
        eval_window_days=DEFAULT_EVAL_WINDOW_DAYS,
        planning_horizon_days=TARGET_HORIZON_DAYS,
        planning_start_date=metadata["planning_start_date"],
    )
    local_rng = random.Random(seed)
    q_table: Dict[int, Dict[str, float]] = {}
    base_plan = construct_scored_plan(
        task_snapshot=task_snapshot,
        candidate_bundle=candidate_bundle,
        eval_total_slots=int(candidate_bundle["eval_total_slots"]),
        q_table=q_table,
        predictor=None,
        rng=local_rng,
        exploration_rate=0.0,
    )
    plan_cache: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    base_eval = evaluate_plan(
        data_dir,
        task_snapshot,
        base_plan,
        DEFAULT_EVAL_WINDOW_DAYS,
        TARGET_HORIZON_DAYS,
        plan_cache,
    )

    case_info = {
        "seed": seed,
        "task_snapshot": task_snapshot,
        "candidate_bundle": candidate_bundle,
        "load_data": load_data,
        "planning_start_date": metadata["planning_start_date"],
    }
    rows: List[Dict[str, Any]] = []
    hard_negative_reasons = Counter()
    tasks = sorted(task_snapshot, key=task_sort_key)[:tasks_per_case]

    for task in tasks:
        task_id = int(task["task_id"])
        current_candidate = base_plan[task_id]
        raw_candidates = [
            candidate
            for candidate in candidate_bundle["candidates_by_task"][str(task_id)]
            if not candidate.get("is_skip", False)
        ]
        scheduled_tasks, overlap_intervals = build_schedule_context(task_snapshot, base_plan, task_id)
        kept_candidates, rejected_candidates = filter_candidate_records(
            task=task,
            candidates=raw_candidates,
            total_slots=int(candidate_bundle["eval_total_slots"]),
            overlap_intervals=overlap_intervals,
        )
        nearby_candidates = sorted(
            kept_candidates,
            key=lambda candidate: (
                abs(int(candidate.get("start_slot", 0)) - int(current_candidate.get("start_slot", 0))),
                int(candidate.get("transfer_idx", 0)) != int(current_candidate.get("transfer_idx", 0)),
                candidate["candidate_id"],
            ),
        )
        diverse_candidates = sorted(
            kept_candidates,
            key=lambda candidate: (
                -abs(int(candidate.get("start_slot", 0)) - int(current_candidate.get("start_slot", 0))),
                -int(candidate.get("transfer_idx", 0)),
                candidate["candidate_id"],
            ),
        )
        candidate_pool = []
        seen_candidate_ids = set()
        for source in (nearby_candidates, diverse_candidates):
            for candidate in source:
                if candidate["candidate_id"] in seen_candidate_ids:
                    continue
                seen_candidate_ids.add(candidate["candidate_id"])
                candidate_pool.append(candidate)
                if len(candidate_pool) >= candidates_per_task:
                    break
            if len(candidate_pool) >= candidates_per_task:
                break
        if len(candidate_pool) < 2:
            continue

        candidate_pairs = [
            (left_index, right_index)
            for left_index in range(len(candidate_pool))
            for right_index in range(left_index + 1, len(candidate_pool))
        ]
        rng.shuffle(candidate_pairs)
        candidate_pairs = candidate_pairs[:max_pairs_per_task]

        for left_index, right_index in candidate_pairs:
            left_candidate = candidate_pool[left_index]
            right_candidate = candidate_pool[right_index]
            left_plan = copy.deepcopy(base_plan)
            right_plan = copy.deepcopy(base_plan)
            left_plan[task_id] = left_candidate
            right_plan[task_id] = right_candidate
            left_eval = evaluate_plan(
                data_dir,
                task_snapshot,
                left_plan,
                DEFAULT_EVAL_WINDOW_DAYS,
                TARGET_HORIZON_DAYS,
                plan_cache,
            )
            right_eval = evaluate_plan(
                data_dir,
                task_snapshot,
                right_plan,
                DEFAULT_EVAL_WINDOW_DAYS,
                TARGET_HORIZON_DAYS,
                plan_cache,
            )
            left_metrics = plan_metrics_row(left_eval)
            right_metrics = plan_metrics_row(right_eval)
            comparison = resolve_pair_preference(left_metrics, right_metrics)
            if comparison == 0:
                continue
            if comparison > 0:
                preferred_candidate, preferred_eval, preferred_metrics = left_candidate, left_eval, left_metrics
                rejected_candidate, rejected_eval, rejected_metrics = right_candidate, right_eval, right_metrics
            else:
                preferred_candidate, preferred_eval, preferred_metrics = right_candidate, right_eval, right_metrics
                rejected_candidate, rejected_eval, rejected_metrics = left_candidate, left_eval, left_metrics

            preferred_payload = candidate_context_payload(task, preferred_candidate, case_info, base_plan, base_eval)
            rejected_payload = candidate_context_payload(task, rejected_candidate, case_info, base_plan, base_eval)
            hard_negative, hard_negative_reason = is_hard_negative(
                case_seed=seed,
                preferred_metrics=preferred_metrics,
                rejected_metrics=rejected_metrics,
                hard_negative_seeds=hard_negative_seeds,
            )
            if hard_negative_reason:
                hard_negative_reasons[hard_negative_reason] += 1

            row = {
                "case_id": f"yantian_402_seed{seed}",
                "seed": seed,
                "task_id": task_id,
                "task_priority": int(task.get("priority", 0)),
                "current_candidate_id": current_candidate["candidate_id"],
                "preferred_candidate_id": preferred_candidate["candidate_id"],
                "rejected_candidate_id": rejected_candidate["candidate_id"],
                "preferred_prompt": preferred_payload["prompt"],
                "rejected_prompt": rejected_payload["prompt"],
                "preferred_context_json": canonical_json(preferred_payload["context"]),
                "rejected_context_json": canonical_json(rejected_payload["context"]),
                "preferred_reward": float(preferred_eval.get("reward", 0.0)),
                "rejected_reward": float(rejected_eval.get("reward", 0.0)),
                "preferred_reward_delta": float(preferred_eval.get("reward", 0.0) - base_eval.get("reward", 0.0)),
                "rejected_reward_delta": float(rejected_eval.get("reward", 0.0) - base_eval.get("reward", 0.0)),
                "preferred_power_flow_success_rate": float(preferred_metrics["power_flow_success_rate"]),
                "rejected_power_flow_success_rate": float(rejected_metrics["power_flow_success_rate"]),
                "preferred_voltage_violations": int(preferred_metrics["voltage_violations"]),
                "rejected_voltage_violations": int(rejected_metrics["voltage_violations"]),
                "preferred_line_overloads": int(preferred_metrics["line_overloads"]),
                "rejected_line_overloads": int(rejected_metrics["line_overloads"]),
                "preferred_avg_voltage_deviation": float(preferred_metrics["avg_voltage_deviation"]),
                "rejected_avg_voltage_deviation": float(rejected_metrics["avg_voltage_deviation"]),
                "task_snapshot_sha": sha256_of(task_snapshot),
                "candidate_bundle_sha": sha256_of(candidate_bundle),
                "base_plan_sha": sha256_of(base_plan),
                "hard_negative": bool(hard_negative),
                "hard_negative_reason": hard_negative_reason,
                "rejected_candidate_filter_reasons": canonical_json(
                    [item.get("rejection_reasons", []) for item in rejected_candidates[:5]]
                ),
            }
            rows.append(row)

    summary = {
        "seed": seed,
        "planned_task_count": len(task_snapshot),
        "row_count": len(rows),
        "hard_negative_reasons": dict(hard_negative_reasons),
    }
    return rows, summary


def main() -> int:
    args = parse_args()
    os.environ["DN_MAINTENANCE_REWARD_PARALLEL_JOBS"] = str(max(int(args.reward_parallel_jobs), 1))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    all_rows: List[Dict[str, Any]] = []
    case_summaries: List[Dict[str, Any]] = []
    hard_negative_counter = Counter()
    seeds = list(args.train_seeds) + [seed for seed in args.hard_negative_seeds if seed not in args.train_seeds]

    for seed in seeds:
        rows, summary = build_case_rows(
            seed=seed,
            data_dir=args.data_dir,
            tasks_per_case=args.tasks_per_case,
            candidates_per_task=args.candidates_per_task,
            max_pairs_per_task=args.max_pairs_per_task,
            hard_negative_seeds=args.hard_negative_seeds,
            rng=rng,
        )
        all_rows.extend(rows)
        case_summaries.append(summary)
        hard_negative_counter.update(summary["hard_negative_reasons"])

    dataset_path = output_dir / "paired_context_dataset.csv"
    summary_path = output_dir / "paired_context_dataset_summary.json"
    hard_negative_path = output_dir / "hard_negative_summary.json"

    df = pd.DataFrame(all_rows)
    df.to_csv(dataset_path, index=False, quoting=csv.QUOTE_MINIMAL, encoding="utf-8-sig")

    label_counts = {
        "hard_negative_true": int(df["hard_negative"].fillna(False).astype(bool).sum()) if not df.empty else 0,
        "hard_negative_false": int((~df["hard_negative"].fillna(False).astype(bool)).sum()) if not df.empty else 0,
        "row_count": int(len(df)),
    }
    dataset_summary = {
        "dataset_path": str(dataset_path),
        "row_count": int(len(df)),
        "seed_count": int(len(seeds)),
        "train_seeds": list(args.train_seeds),
        "hard_negative_seeds": list(args.hard_negative_seeds),
        "case_summaries": case_summaries,
        "label_counts": label_counts,
        "schema_version": "paired_context_dataset_v1",
    }
    hard_negative_summary = {
        "hard_negative_total": int(df["hard_negative"].fillna(False).astype(bool).sum()) if not df.empty else 0,
        "reasons": dict(hard_negative_counter),
        "per_seed": {
            str(seed): int(
                df[df["seed"] == seed]["hard_negative"].fillna(False).astype(bool).sum()
            ) if not df.empty else 0
            for seed in seeds
        },
    }

    summary_path.write_text(json.dumps(dataset_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    hard_negative_path.write_text(json.dumps(hard_negative_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dataset_summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
