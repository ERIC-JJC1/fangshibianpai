#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate plan-context pairwise preference samples from real maintenance benchmark cases."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import pandas as pd

from run_method_effectiveness_benchmark import (
    CURRENT_DIR,
    DEFAULT_EVAL_WINDOW_DAYS,
    DEFAULT_FEEDER_SEEDS,
    DEFAULT_402_SEEDS,
    DN_DIR,
    PROJECT_ROOT,
    REPORTS_ROOT,
    TARGET_HORIZON_DAYS,
    build_candidate_bundle,
    build_proxy_task_snapshot,
    canonical_json,
    compare_metric_rows,
    construct_scored_plan,
    evaluate_plan,
    load_group_stats,
    select_feeder_groups,
    sha256_of,
    task_sort_key,
)


DEFAULT_MAX_CASES = 8
DEFAULT_TASKS_PER_CASE = 3
DEFAULT_CANDIDATES_PER_TASK = 4
DEFAULT_MAX_PAIRS_PER_TASK = 6
DEFAULT_402_DATASET_SEEDS = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate plan-context pairwise preference samples")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Defaults to reports/plan_preference_dataset_<timestamp>",
    )
    parser.add_argument(
        "--converted-root",
        default=str(PROJECT_ROOT / "data" / "converted_feeder_groups"),
        help="Root directory of converted feeder group bundles",
    )
    parser.add_argument(
        "--feeder-groups",
        nargs="*",
        default=None,
        help="Optional explicit feeder groups",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=DEFAULT_MAX_CASES,
        help="Maximum cases to include across 402 and feeder groups",
    )
    parser.add_argument(
        "--tasks-per-case",
        type=int,
        default=DEFAULT_TASKS_PER_CASE,
        help="Number of tasks per case to perturb into pairwise samples",
    )
    parser.add_argument(
        "--candidates-per-task",
        type=int,
        default=DEFAULT_CANDIDATES_PER_TASK,
        help="Number of top local candidates to compare per task",
    )
    parser.add_argument(
        "--max-pairs-per-task",
        type=int,
        default=DEFAULT_MAX_PAIRS_PER_TASK,
        help="Maximum pairwise comparisons to evaluate per task",
    )
    parser.add_argument(
        "--reward-parallel-jobs",
        type=int,
        default=1,
        help="Controls env-side power-flow parallelism during dataset generation",
    )
    parser.add_argument(
        "--only-402",
        action="store_true",
        help="Generate dataset using only the yantian_402 benchmark system.",
    )
    parser.add_argument(
        "--seeds-402",
        nargs="*",
        type=int,
        default=None,
        help="Explicit seed list for 402-only generation. Defaults to a built-in larger train seed list when --only-402 is set.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260419,
        help="Dataset generation seed",
    )
    return parser.parse_args()


def resolve_slot_context(load_data: Dict[str, Any], slot: int) -> Tuple[float, float]:
    slot = max(int(slot), 0)
    default_hours = len(range(6, 19))
    load_factor = 1.0
    pv_factor = 0.0
    try:
        profiles = (load_data or {}).get("p_active_profiles") or []
        pv_profiles = (load_data or {}).get("pv_output_profiles") or (load_data or {}).get("pv_output") or []
        if profiles and isinstance(profiles, list) and profiles[0]:
            slot_idx = slot % len(profiles[0])
            total_profile_load = []
            for idx in range(len(profiles[0])):
                total_profile_load.append(sum(float(profile[idx]) for profile in profiles if idx < len(profile)))
            current_load = total_profile_load[slot_idx]
            mean_load = float(sum(total_profile_load) / len(total_profile_load)) if total_profile_load else 1.0
            if mean_load > 0:
                load_factor = max(0.3, min(current_load / mean_load, 2.0))
            if pv_profiles and isinstance(pv_profiles, list) and pv_profiles[0]:
                pv_history = []
                for idx in range(len(pv_profiles[0])):
                    pv_total = sum(float(profile[idx]) for profile in pv_profiles if idx < len(profile))
                    pv_history.append(pv_total)
                if pv_history:
                    slot_pv = pv_history[slot_idx]
                    max_pv = max(pv_history)
                    if max_pv > 0:
                        pv_factor = max(0.0, min(slot_pv / max_pv, 1.5))
        else:
            hour_idx = slot % default_hours
            hour_shape = [0.75, 0.82, 0.9, 0.98, 1.0, 1.0, 0.97, 0.93, 0.95, 1.0, 1.05, 1.1, 1.0]
            pv_shape = [0.0, 0.05, 0.12, 0.3, 0.55, 0.8, 0.95, 1.0, 0.9, 0.65, 0.35, 0.1, 0.0]
            load_factor = hour_shape[min(hour_idx, len(hour_shape) - 1)]
            pv_factor = pv_shape[min(hour_idx, len(pv_shape) - 1)]
    except Exception:
        pass
    return float(load_factor), float(pv_factor)


def build_preference_prompt(
    case_info: Dict[str, Any],
    task: Dict[str, Any],
    candidate: Dict[str, Any],
    current_candidate: Dict[str, Any],
    base_eval: Dict[str, Any],
    region_scheduled_count: int,
) -> str:
    load_factor, pv_factor = resolve_slot_context(case_info.get("load_data") or {}, int(candidate.get("start_slot", 0)))
    reward_summary = base_eval.get("reward_summary", {})
    current_start = int(current_candidate.get("start_slot", 0))
    current_transfer = int(current_candidate.get("transfer_idx", 0))
    start_slot = int(candidate.get("start_slot", 0))
    transfer_idx = int(candidate.get("transfer_idx", 0))
    return (
        f"PlanCtx:System={case_info['system_name']},Seed={case_info['seed']},"
        f"BaseReward={float(base_eval.get('reward', 0.0)):.4f},"
        f"PFSuccess={int(reward_summary.get('successful_slots', 0))}/{int(reward_summary.get('total_slots', 0))},"
        f"VoltageViol={int(reward_summary.get('total_voltage_violations', 0))},"
        f"LineOver={int(reward_summary.get('total_line_overloads', 0))},"
        f"RegionSched={region_scheduled_count} || "
        f"Task={int(task['task_id'])},Pri={int(task.get('priority', 0))},"
        f"Type={task.get('task_type')},CurrentSlot={current_start},CurrentTransfer={current_transfer} || "
        f"Candidate:Load={load_factor:.2f}x,PV={pv_factor:.2f}x,StartSlot={start_slot},"
        f"Duration={int(candidate.get('duration_h', 0))},Transfer={transfer_idx}"
    )


def plan_metrics_row(eval_result: Dict[str, Any]) -> Dict[str, Any]:
    reward_summary = eval_result.get("reward_summary", {})
    total_slots = max(int(reward_summary.get("total_slots", 1)), 1)
    successful_slots = int(reward_summary.get("successful_slots", 0))
    return {
        "total_reward": float(eval_result.get("reward", 0.0)),
        "task_completion_ratio": 0.0,
        "power_flow_success_rate": float(successful_slots / total_slots),
        "voltage_violations": int(reward_summary.get("total_voltage_violations", 0)),
        "line_overloads": int(reward_summary.get("total_line_overloads", 0)),
        "max_line_loading": float(reward_summary.get("max_line_loading", 0.0)),
    }


def selected_region_count(task_snapshot: List[Dict[str, Any]], plan: Dict[int, Dict[str, Any]], region_id: int) -> int:
    count = 0
    for task in task_snapshot:
        if int(task.get("region_id", -1)) != int(region_id):
            continue
        selected = plan[int(task["task_id"])]
        if not selected.get("is_skip", False):
            count += 1
    return count


def build_dataset_cases(
    converted_root: Path,
    feeder_groups: Sequence[str] | None,
    max_cases: int,
    only_402: bool,
    seeds_402: Sequence[int] | None,
) -> List[Dict[str, Any]]:
    if only_402:
        selected_seeds = list(seeds_402) if seeds_402 else list(DEFAULT_402_DATASET_SEEDS)
        return [
            {
                "system_name": "yantian_402",
                "data_dir": str(DN_DIR),
                "seed": seed,
                "system_type": "402",
            }
            for seed in selected_seeds[:max_cases]
        ]
    selected_feeders = select_feeder_groups(converted_root, feeder_groups)
    benchmark_systems = [
        {
            "system_name": "yantian_402",
            "data_dir": str(DN_DIR),
            "seed": DEFAULT_402_SEEDS[0],
            "system_type": "402",
        }
    ]
    for feeder, seed in zip(selected_feeders, DEFAULT_FEEDER_SEEDS):
        benchmark_systems.append(
            {
                "system_name": feeder.name,
                "data_dir": feeder.data_dir,
                "seed": seed,
                "system_type": "feeder_group",
            }
        )
    return benchmark_systems[:max_cases]


def main() -> int:
    args = parse_args()
    os.environ["DN_MAINTENANCE_REWARD_PARALLEL_JOBS"] = str(max(int(args.reward_parallel_jobs), 1))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) if args.output_dir else REPORTS_ROOT / f"plan_preference_dataset_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    converted_root = Path(args.converted_root)
    rng = random.Random(args.seed)

    rows: List[Dict[str, Any]] = []
    case_summaries: List[Dict[str, Any]] = []
    dataset_cases = build_dataset_cases(
        converted_root,
        args.feeder_groups,
        args.max_cases,
        only_402=bool(args.only_402),
        seeds_402=args.seeds_402,
    )

    for case in dataset_cases:
        task_snapshot, task_metadata = build_proxy_task_snapshot(
            data_dir=case["data_dir"],
            system_name=case["system_name"],
            seed=case["seed"],
            eval_window_days=DEFAULT_EVAL_WINDOW_DAYS,
            planning_horizon_days=TARGET_HORIZON_DAYS,
        )
        load_data = task_metadata.pop("load_data", None)
        candidate_bundle = build_candidate_bundle(
            task_snapshot=task_snapshot,
            data_dir=case["data_dir"],
            eval_window_days=DEFAULT_EVAL_WINDOW_DAYS,
            planning_horizon_days=TARGET_HORIZON_DAYS,
            planning_start_date=task_metadata["planning_start_date"],
        )
        case_info = {
            **case,
            "task_snapshot": task_snapshot,
            "candidate_bundle": candidate_bundle,
            "load_data": load_data,
        }
        local_rng = random.Random(case["seed"])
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
            case["data_dir"],
            task_snapshot,
            base_plan,
            DEFAULT_EVAL_WINDOW_DAYS,
            TARGET_HORIZON_DAYS,
            plan_cache,
        )
        tasks = sorted(task_snapshot, key=task_sort_key)[: args.tasks_per_case]
        case_pair_count = 0

        for task in tasks:
            task_id = int(task["task_id"])
            current_candidate = base_plan[task_id]
            candidate_pool = [
                candidate
                for candidate in candidate_bundle["candidates_by_task"][str(task_id)]
                if not candidate.get("is_skip", False)
            ]
            candidate_pool = sorted(
                candidate_pool,
                key=lambda candidate: (
                    abs(int(candidate.get("start_slot", 0)) - int(current_candidate.get("start_slot", 0))),
                    int(candidate.get("transfer_idx", 0)) != int(current_candidate.get("transfer_idx", 0)),
                    candidate["candidate_id"],
                ),
            )[: args.candidates_per_task]
            if len(candidate_pool) < 2:
                continue
            region_count = selected_region_count(task_snapshot, base_plan, int(task.get("region_id", -1)))

            candidate_pairs = [
                (left_index, right_index)
                for left_index in range(len(candidate_pool))
                for right_index in range(left_index + 1, len(candidate_pool))
            ]
            rng.shuffle(candidate_pairs)
            if len(candidate_pairs) > args.max_pairs_per_task:
                candidate_pairs = candidate_pairs[: args.max_pairs_per_task]

            for left_index, right_index in candidate_pairs:
                left_candidate = candidate_pool[left_index]
                right_candidate = candidate_pool[right_index]

                left_plan = copy.deepcopy(base_plan)
                right_plan = copy.deepcopy(base_plan)
                left_plan[task_id] = left_candidate
                right_plan[task_id] = right_candidate

                left_eval = evaluate_plan(
                    case["data_dir"],
                    task_snapshot,
                    left_plan,
                    DEFAULT_EVAL_WINDOW_DAYS,
                    TARGET_HORIZON_DAYS,
                    plan_cache,
                )
                right_eval = evaluate_plan(
                    case["data_dir"],
                    task_snapshot,
                    right_plan,
                    DEFAULT_EVAL_WINDOW_DAYS,
                    TARGET_HORIZON_DAYS,
                    plan_cache,
                )

                left_metrics = plan_metrics_row(left_eval)
                right_metrics = plan_metrics_row(right_eval)
                comparison = compare_metric_rows(left_metrics, right_metrics)
                if comparison == 0:
                    continue

                if comparison > 0:
                    preferred_candidate, preferred_eval, preferred_metrics = left_candidate, left_eval, left_metrics
                    rejected_candidate, rejected_eval, rejected_metrics = right_candidate, right_eval, right_metrics
                    preferred_side = "left"
                else:
                    preferred_candidate, preferred_eval, preferred_metrics = right_candidate, right_eval, right_metrics
                    rejected_candidate, rejected_eval, rejected_metrics = left_candidate, left_eval, left_metrics
                    preferred_side = "right"

                preferred_prompt = build_preference_prompt(
                    case_info,
                    task,
                    preferred_candidate,
                    current_candidate,
                    base_eval,
                    region_count,
                )
                rejected_prompt = build_preference_prompt(
                    case_info,
                    task,
                    rejected_candidate,
                    current_candidate,
                    base_eval,
                    region_count,
                )
                case_pair_count += 1
                rows.append(
                    {
                        "case_id": f"{case['system_name']}_seed{case['seed']}",
                        "system_name": case["system_name"],
                        "system_type": case["system_type"],
                        "seed": case["seed"],
                        "task_id": task_id,
                        "task_priority": int(task.get("priority", 0)),
                        "current_candidate_id": current_candidate["candidate_id"],
                        "preferred_side": preferred_side,
                        "preferred_candidate_id": preferred_candidate["candidate_id"],
                        "rejected_candidate_id": rejected_candidate["candidate_id"],
                        "preferred_prompt": preferred_prompt,
                        "rejected_prompt": rejected_prompt,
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
                        "task_snapshot_sha": sha256_of(task_snapshot),
                        "candidate_bundle_sha": sha256_of(candidate_bundle),
                        "base_plan_sha": sha256_of(base_plan),
                    }
                )

        case_summaries.append(
            {
                "system_name": case["system_name"],
                "system_type": case["system_type"],
                "seed": case["seed"],
                "planned_tasks": len(task_snapshot),
                "pair_count": case_pair_count,
            }
        )

    dataset_path = output_dir / "plan_preference_dataset.csv"
    summary_path = output_dir / "plan_preference_summary.json"
    report_path = output_dir / "plan_preference_report.md"

    df = pd.DataFrame(rows)
    df.to_csv(dataset_path, index=False, quoting=csv.QUOTE_MINIMAL, encoding="utf-8-sig")

    summary = {
        "dataset_path": str(dataset_path),
        "row_count": int(len(df)),
        "case_count": int(len(case_summaries)),
        "only_402": bool(args.only_402),
        "seeds_402": list(args.seeds_402) if args.seeds_402 else ([] if not args.only_402 else list(DEFAULT_402_DATASET_SEEDS[: args.max_cases])),
        "cases": case_summaries,
        "preferred_reward_delta_mean": float(df["preferred_reward_delta"].mean()) if not df.empty else 0.0,
        "rejected_reward_delta_mean": float(df["rejected_reward_delta"].mean()) if not df.empty else 0.0,
        "system_type_counts": df["system_type"].value_counts().to_dict() if not df.empty else {},
        "schema_version": "plan_preference_dataset_v1",
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    lines = [
        "# Plan Preference Dataset Report",
        "",
        f"- dataset_path: `{dataset_path}`",
        f"- row_count: {summary['row_count']}",
        f"- case_count: {summary['case_count']}",
        f"- preferred_reward_delta_mean: {summary['preferred_reward_delta_mean']:.4f}",
        f"- rejected_reward_delta_mean: {summary['rejected_reward_delta_mean']:.4f}",
        "",
        "## Case Coverage",
        "",
        "| system_name | system_type | seed | planned_tasks | pair_count |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for item in case_summaries:
        lines.append(
            f"| {item['system_name']} | {item['system_type']} | {item['seed']} | {item['planned_tasks']} | {item['pair_count']} |"
        )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
