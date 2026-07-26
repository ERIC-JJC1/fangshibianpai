#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a residual hard-negative dataset for critic_v2 multitask training."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

CURRENT_DIR = Path(__file__).resolve().parent
LLM_ROOT = CURRENT_DIR.parent
PROJECT_ROOT = LLM_ROOT.parent
DN_ROOT = PROJECT_ROOT / "DN_Maintenance"
BENCHMARK_DIR = DN_ROOT / "benchmark"

for path in (PROJECT_ROOT, DN_ROOT, BENCHMARK_DIR, LLM_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from contrastive_discriminator_service import ContrastiveDiscriminatorService  # noqa: E402
from DN_Maintenance.utils.data_utils import validate_candidate_action  # noqa: E402
from DN_Maintenance.utils.llm_context import (  # noqa: E402
    build_risk_context,
    compute_risk_assessment,
    render_risk_prompt,
)
from run_method_effectiveness_benchmark import (  # noqa: E402
    DEFAULT_EVAL_WINDOW_DAYS,
    TARGET_HORIZON_DAYS,
    build_candidate_bundle,
    build_proxy_task_snapshot,
    canonical_json,
    construct_scored_plan,
    evaluate_plan,
    sha256_of,
    task_sort_key,
)


DEFAULT_TRAIN_SEEDS = [101, 103, 107, 109, 113, 127]
DEFAULT_HARD_SEEDS = [11, 83]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build critic_v2 dataset from maintenance scheduling contexts")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-dir", default=str(DN_ROOT))
    parser.add_argument("--system-name", default="yantian_402")
    parser.add_argument("--feeder-group-id", default=None)
    parser.add_argument("--teacher-ckpt", required=True)
    parser.add_argument(
        "--teacher-batch-size",
        type=int,
        default=16,
        help="Batch size for teacher critic inference during sample generation.",
    )
    parser.add_argument("--train-seeds", nargs="*", type=int, default=DEFAULT_TRAIN_SEEDS)
    parser.add_argument("--hard-seeds", nargs="*", type=int, default=DEFAULT_HARD_SEEDS)
    parser.add_argument("--tasks-per-case", type=int, default=8)
    parser.add_argument("--candidates-per-task", type=int, default=10)
    parser.add_argument("--max-pairs-per-task", type=int, default=12)
    parser.add_argument(
        "--preference-policy",
        choices=["safety_first", "legacy_reward_first"],
        default="safety_first",
        help="Label preference order for candidate pairs. safety_first matches the current planner evaluation policy.",
    )
    parser.add_argument("--reward-parallel-jobs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260420)
    return parser.parse_args()


def write_rows_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        else:
            f.write("")


def normalize_voltage_deviation(value: float) -> float:
    return max(0.0, min(float(value) / 0.08, 1.0))


def normalize_overload_count(value: float) -> float:
    return max(0.0, min(float(value) / 20.0, 1.0))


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


def candidate_target_from_metrics(metrics: Dict[str, Any], structured: Dict[str, Any]) -> Dict[str, float]:
    convergence_risk = max(0.0, min(1.0 - float(metrics["power_flow_success_rate"]), 1.0))
    voltage_risk = max(
        normalize_voltage_deviation(metrics["avg_voltage_deviation"]),
        max(0.0, min(float(metrics["voltage_violations"]) / 10000.0, 1.0)),
    )
    overload_risk = max(
        normalize_overload_count(metrics["line_overloads"]),
        max(0.0, min((float(metrics["max_line_loading"]) - 100.0) / 60.0, 1.0)),
    )
    schedule_conflict = max(
        0.0,
        min(float(structured["partial_schedule_conflict_count"]) / 5.0, 1.0),
    )
    total_safety = (
        0.40 * (1.0 - convergence_risk)
        + 0.22 * (1.0 - voltage_risk)
        + 0.22 * (1.0 - overload_risk)
        + 0.16 * (1.0 - schedule_conflict)
    )
    return {
        "convergence_risk_target": float(convergence_risk),
        "voltage_risk_target": float(voltage_risk),
        "overload_risk_target": float(overload_risk),
        "schedule_conflict_target": float(schedule_conflict),
        "total_safety_target": float(max(0.0, min(total_safety, 1.0))),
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


def build_candidate_payload(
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
    validator_ok, validator_reasons = validate_candidate_action(
        task=task,
        start_slot=int(candidate.get("start_slot", 0)),
        duration_h=int(candidate.get("duration_h", 0)),
        transfer_idx=int(candidate.get("transfer_idx", 0)),
        total_slots=int(case_info["candidate_bundle"]["eval_total_slots"]),
        overlap_intervals=overlap_intervals,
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
        validator_ok=validator_ok,
        validator_reasons=validator_reasons,
    )
    prompt = render_risk_prompt(context)
    return {
        "prompt": prompt,
        "context": context,
        "structured": context["structured"],
        "validator_ok": validator_ok,
        "validator_reasons": validator_reasons,
    }


def teacher_assessment(
    service: ContrastiveDiscriminatorService,
    prompt: str,
    context: Dict[str, Any],
) -> Dict[str, Any]:
    raw_scores, converge_probs, voltages = service.predict([prompt])
    return compute_risk_assessment(
        context=context,
        raw_score=float(raw_scores[0]),
        converge_prob=float(converge_probs[0]),
        predicted_voltage=float(voltages[0]),
        supports_physics_heads=service.supports_physics_heads,
    )


def teacher_assessment_batch(
    service: ContrastiveDiscriminatorService,
    payloads: Sequence[Dict[str, Any]],
    batch_size: int = 16,
) -> List[Dict[str, Any]]:
    assessments: List[Dict[str, Any]] = []
    prompts = [str(payload["prompt"]) for payload in payloads]
    contexts = [payload["context"] for payload in payloads]
    for start in range(0, len(prompts), max(int(batch_size), 1)):
        end = start + max(int(batch_size), 1)
        raw_scores, converge_probs, voltages = service.predict(prompts[start:end])
        for idx, context in enumerate(contexts[start:end]):
            assessments.append(
                compute_risk_assessment(
                    context=context,
                    raw_score=float(raw_scores[idx]),
                    converge_prob=float(converge_probs[idx]),
                    predicted_voltage=float(voltages[idx]),
                    supports_physics_heads=service.supports_physics_heads,
                )
            )
    return assessments


def pair_strength(left_metrics: Dict[str, Any], right_metrics: Dict[str, Any]) -> float:
    return (
        abs(float(left_metrics["total_reward"]) - float(right_metrics["total_reward"])) * 1.0
        + abs(float(left_metrics["power_flow_success_rate"]) - float(right_metrics["power_flow_success_rate"])) * 8.0
        + abs(float(left_metrics["avg_voltage_deviation"]) - float(right_metrics["avg_voltage_deviation"])) * 120.0
        + abs(float(left_metrics["line_overloads"]) - float(right_metrics["line_overloads"])) * 0.15
        + abs(float(left_metrics["max_line_loading"]) - float(right_metrics["max_line_loading"])) * 0.03
    )


def hard_negative_type(
    seed: int,
    preferred_metrics: Dict[str, Any],
    rejected_metrics: Dict[str, Any],
    preferred_teacher: Dict[str, Any],
    rejected_teacher: Dict[str, Any],
    hard_seeds: Sequence[int],
) -> str:
    if int(seed) in {int(item) for item in hard_seeds}:
        return f"failure_seed_{seed}"
    teacher_pref = float(preferred_teacher["safety_score"]) >= float(rejected_teacher["safety_score"])
    label_pref = True
    if teacher_pref != label_pref:
        return "teacher_misrank"
    if abs(float(preferred_metrics["power_flow_success_rate"]) - float(rejected_metrics["power_flow_success_rate"])) >= 0.02:
        return "convergence_boundary"
    if abs(float(preferred_metrics["avg_voltage_deviation"]) - float(rejected_metrics["avg_voltage_deviation"])) >= 0.002 or abs(
        float(preferred_metrics["voltage_violations"]) - float(rejected_metrics["voltage_violations"])
    ) >= 200:
        return "voltage_boundary"
    if abs(float(preferred_metrics["line_overloads"]) - float(rejected_metrics["line_overloads"])) >= 5 or abs(
        float(preferred_metrics["max_line_loading"]) - float(rejected_metrics["max_line_loading"])
    ) >= 10:
        return "overload_boundary"
    return "strong_pair"


def choose_preferred(left_metrics: Dict[str, Any], right_metrics: Dict[str, Any], preference_policy: str) -> int:
    if preference_policy == "legacy_reward_first":
        keys = [
            ("total_reward", "higher"),
            ("power_flow_success_rate", "higher"),
            ("avg_voltage_deviation", "lower"),
            ("line_overloads", "lower"),
            ("max_line_loading", "lower"),
        ]
    else:
        keys = [
            ("power_flow_success_rate", "higher"),
            ("line_overloads", "lower"),
            ("max_line_loading", "lower"),
            ("voltage_violations", "lower"),
            ("avg_voltage_deviation", "lower"),
            ("total_reward", "higher"),
        ]
    for key, direction in keys:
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
    system_name: str,
    feeder_group_id: str | None,
    teacher_service: ContrastiveDiscriminatorService,
    tasks_per_case: int,
    candidates_per_task: int,
    max_pairs_per_task: int,
    hard_seeds: Sequence[int],
    preference_policy: str,
    teacher_batch_size: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Counter]:
    task_snapshot, metadata = build_proxy_task_snapshot(
        data_dir=data_dir,
        system_name=system_name,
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
    q_table: Dict[int, Dict[str, float]] = {}
    base_plan = construct_scored_plan(
        task_snapshot=task_snapshot,
        candidate_bundle=candidate_bundle,
        eval_total_slots=int(candidate_bundle["eval_total_slots"]),
        q_table=q_table,
        predictor=None,
        rng=random.Random(seed),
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
    hard_breakdown = Counter()
    task_rows = sorted(task_snapshot, key=task_sort_key)[:tasks_per_case]
    for task in task_rows:
        task_id = int(task["task_id"])
        candidate_pool = [
            candidate
            for candidate in candidate_bundle["candidates_by_task"][str(task_id)]
            if not candidate.get("is_skip", False)
        ]
        if len(candidate_pool) < 2:
            continue
        candidate_pool = candidate_pool[:candidates_per_task]

        candidate_records = []
        for candidate in candidate_pool:
            candidate_plan = copy.deepcopy(base_plan)
            candidate_plan[task_id] = candidate
            eval_result = evaluate_plan(
                data_dir,
                task_snapshot,
                candidate_plan,
                DEFAULT_EVAL_WINDOW_DAYS,
                TARGET_HORIZON_DAYS,
                plan_cache,
            )
            metrics = plan_metrics_row(eval_result)
            payload = build_candidate_payload(task, candidate, case_info, base_plan, base_eval)
            targets = candidate_target_from_metrics(metrics, payload["structured"])
            candidate_records.append(
                {
                    "candidate": candidate,
                    "metrics": metrics,
                    "payload": payload,
                    "targets": targets,
                }
            )
        teacher_outputs = teacher_assessment_batch(
            teacher_service,
            [record["payload"] for record in candidate_records],
            batch_size=teacher_batch_size,
        )
        for record, teacher in zip(candidate_records, teacher_outputs):
            record["teacher"] = teacher

        pair_candidates: List[Tuple[float, Dict[str, Any], Dict[str, Any], str]] = []
        for left_idx in range(len(candidate_records)):
            for right_idx in range(left_idx + 1, len(candidate_records)):
                left = candidate_records[left_idx]
                right = candidate_records[right_idx]
                choice = choose_preferred(left["metrics"], right["metrics"], preference_policy)
                if choice == 0:
                    continue
                preferred = left if choice > 0 else right
                rejected = right if choice > 0 else left
                strength = pair_strength(preferred["metrics"], rejected["metrics"])
                pair_type = hard_negative_type(
                    seed=seed,
                    preferred_metrics=preferred["metrics"],
                    rejected_metrics=rejected["metrics"],
                    preferred_teacher=preferred["teacher"],
                    rejected_teacher=rejected["teacher"],
                    hard_seeds=hard_seeds,
                )
                teacher_direction = float(preferred["teacher"]["safety_score"]) - float(rejected["teacher"]["safety_score"])
                if strength < 0.35 and pair_type == "strong_pair" and abs(teacher_direction) < 0.05:
                    continue
                pair_candidates.append((strength, preferred, rejected, pair_type))

        pair_candidates.sort(key=lambda item: (item[3] != "teacher_misrank", -item[0]))
        for strength, preferred, rejected, pair_type in pair_candidates[:max_pairs_per_task]:
            hard_breakdown[pair_type] += 1
            row = {
                "case_id": f"{feeder_group_id or system_name}_seed{seed}",
                "system_name": system_name,
                "feeder_group_id": feeder_group_id or system_name,
                "data_dir": str(data_dir),
                "seed": seed,
                "task_id": task_id,
                "task_priority": int(task.get("priority", 0)),
                "preferred_candidate_id": preferred["candidate"]["candidate_id"],
                "rejected_candidate_id": rejected["candidate"]["candidate_id"],
                "preferred_prompt": preferred["payload"]["prompt"],
                "rejected_prompt": rejected["payload"]["prompt"],
                "preferred_context_json": canonical_json(preferred["payload"]["context"]),
                "rejected_context_json": canonical_json(rejected["payload"]["context"]),
                "preferred_structured_json": canonical_json(preferred["payload"]["structured"]),
                "rejected_structured_json": canonical_json(rejected["payload"]["structured"]),
                "preferred_numeric_vector_json": canonical_json(preferred["payload"]["structured"]["numeric_vector"]),
                "rejected_numeric_vector_json": canonical_json(rejected["payload"]["structured"]["numeric_vector"]),
                "preferred_reward": float(preferred["metrics"]["total_reward"]),
                "rejected_reward": float(rejected["metrics"]["total_reward"]),
                "reward_delta": float(preferred["metrics"]["total_reward"] - rejected["metrics"]["total_reward"]),
                "convergence_delta": float(preferred["metrics"]["power_flow_success_rate"] - rejected["metrics"]["power_flow_success_rate"]),
                "voltage_delta": float(rejected["metrics"]["avg_voltage_deviation"] - preferred["metrics"]["avg_voltage_deviation"]),
                "overload_delta": float(rejected["metrics"]["line_overloads"] - preferred["metrics"]["line_overloads"]),
                "teacher_score_delta": float(preferred["teacher"]["safety_score"] - rejected["teacher"]["safety_score"]),
                "hard_negative_type": pair_type,
                "pair_strength": float(strength),
                "preferred_teacher_safety": float(preferred["teacher"]["safety_score"]),
                "rejected_teacher_safety": float(rejected["teacher"]["safety_score"]),
                "preferred_teacher_converge_prob": float(preferred["teacher"]["converge_prob"]),
                "rejected_teacher_converge_prob": float(rejected["teacher"]["converge_prob"]),
                "preferred_teacher_voltage_risk": float(preferred["teacher"]["predicted_voltage_risk"]),
                "rejected_teacher_voltage_risk": float(rejected["teacher"]["predicted_voltage_risk"]),
                "preferred_teacher_overload_risk": float(preferred["teacher"]["overload_risk"]),
                "rejected_teacher_overload_risk": float(rejected["teacher"]["overload_risk"]),
                "preferred_power_flow_success_rate": float(preferred["metrics"]["power_flow_success_rate"]),
                "rejected_power_flow_success_rate": float(rejected["metrics"]["power_flow_success_rate"]),
                "preferred_avg_voltage_deviation": float(preferred["metrics"]["avg_voltage_deviation"]),
                "rejected_avg_voltage_deviation": float(rejected["metrics"]["avg_voltage_deviation"]),
                "preferred_voltage_violations": int(preferred["metrics"]["voltage_violations"]),
                "rejected_voltage_violations": int(rejected["metrics"]["voltage_violations"]),
                "preferred_line_overloads": int(preferred["metrics"]["line_overloads"]),
                "rejected_line_overloads": int(rejected["metrics"]["line_overloads"]),
                "preferred_max_line_loading": float(preferred["metrics"]["max_line_loading"]),
                "rejected_max_line_loading": float(rejected["metrics"]["max_line_loading"]),
                "preferred_convergence_risk_target": float(preferred["targets"]["convergence_risk_target"]),
                "rejected_convergence_risk_target": float(rejected["targets"]["convergence_risk_target"]),
                "preferred_voltage_risk_target": float(preferred["targets"]["voltage_risk_target"]),
                "rejected_voltage_risk_target": float(rejected["targets"]["voltage_risk_target"]),
                "preferred_overload_risk_target": float(preferred["targets"]["overload_risk_target"]),
                "rejected_overload_risk_target": float(rejected["targets"]["overload_risk_target"]),
                "preferred_schedule_conflict_target": float(preferred["targets"]["schedule_conflict_target"]),
                "rejected_schedule_conflict_target": float(rejected["targets"]["schedule_conflict_target"]),
                "preferred_total_safety_target": float(preferred["targets"]["total_safety_target"]),
                "rejected_total_safety_target": float(rejected["targets"]["total_safety_target"]),
                "task_snapshot_sha": sha256_of(task_snapshot),
                "candidate_bundle_sha": sha256_of(candidate_bundle),
                "base_plan_sha": sha256_of(base_plan),
            }
            rows.append(row)

    summary = {
        "seed": seed,
        "planned_task_count": len(task_snapshot),
        "row_count": len(rows),
        "hard_negative_breakdown": dict(hard_breakdown),
    }
    return rows, summary, hard_breakdown


def main() -> int:
    args = parse_args()
    os.environ["DN_MAINTENANCE_REWARD_PARALLEL_JOBS"] = str(max(int(args.reward_parallel_jobs), 1))
    output_dir = Path(args.output_dir)
    dataset_dir = output_dir / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    teacher_service = ContrastiveDiscriminatorService(args.teacher_ckpt)

    all_rows: List[Dict[str, Any]] = []
    case_summaries: List[Dict[str, Any]] = []
    hard_breakdown = Counter()
    seeds = list(args.train_seeds) + [seed for seed in args.hard_seeds if seed not in args.train_seeds]
    partial_dir = dataset_dir / "partials"
    partial_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[critic_v2_dataset] start feeder={args.feeder_group_id or args.system_name} "
        f"seed_count={len(seeds)} tasks_per_case={args.tasks_per_case} "
        f"candidates_per_task={args.candidates_per_task}",
        flush=True,
    )
    for index, seed in enumerate(seeds, start=1):
        print(f"[critic_v2_dataset] seed {index}/{len(seeds)} begin: {seed}", flush=True)
        rows, summary, case_breakdown = build_case_rows(
            seed=seed,
            data_dir=args.data_dir,
            system_name=args.system_name,
            feeder_group_id=args.feeder_group_id,
            teacher_service=teacher_service,
            tasks_per_case=args.tasks_per_case,
            candidates_per_task=args.candidates_per_task,
            max_pairs_per_task=args.max_pairs_per_task,
            hard_seeds=args.hard_seeds,
            preference_policy=args.preference_policy,
            teacher_batch_size=args.teacher_batch_size,
        )
        all_rows.extend(rows)
        case_summaries.append(summary)
        hard_breakdown.update(case_breakdown)
        partial_csv = partial_dir / f"critic_v2_dataset_seed{seed}.csv"
        partial_summary = partial_dir / f"critic_v2_dataset_seed{seed}_summary.json"
        write_rows_csv(partial_csv, rows)
        with open(partial_summary, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(
            f"[critic_v2_dataset] seed {seed} done: rows={len(rows)} "
            f"partial={partial_csv}",
            flush=True,
        )

    dataset_path = dataset_dir / "critic_v2_dataset.csv"
    summary_path = dataset_dir / "critic_v2_dataset_summary.json"
    hard_path = dataset_dir / "hard_negative_breakdown.json"

    write_rows_csv(dataset_path, all_rows)

    summary = {
        "dataset_path": str(dataset_path),
        "row_count": len(all_rows),
        "seed_count": len(seeds),
        "system_name": args.system_name,
        "feeder_group_id": args.feeder_group_id or args.system_name,
        "data_dir": str(args.data_dir),
        "train_seeds": list(args.train_seeds),
        "hard_seeds": list(args.hard_seeds),
        "preference_policy": args.preference_policy,
        "mean_pair_strength": float(sum(float(row["pair_strength"]) for row in all_rows) / max(len(all_rows), 1)),
        "mean_reward_delta": float(sum(float(row["reward_delta"]) for row in all_rows) / max(len(all_rows), 1)),
        "mean_convergence_delta": float(sum(float(row["convergence_delta"]) for row in all_rows) / max(len(all_rows), 1)),
        "mean_voltage_delta": float(sum(float(row["voltage_delta"]) for row in all_rows) / max(len(all_rows), 1)),
        "mean_overload_delta": float(sum(float(row["overload_delta"]) for row in all_rows) / max(len(all_rows), 1)),
        "case_summaries": case_summaries,
        "hard_negative_types": dict(hard_breakdown),
        "schema_version": "critic_v2_dataset_v1",
    }
    hard_summary = {
        "row_count": len(all_rows),
        "hard_negative_breakdown": dict(hard_breakdown),
        "per_seed": {str(item["seed"]): item["row_count"] for item in case_summaries},
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    hard_path.write_text(json.dumps(hard_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
