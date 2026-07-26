#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""402-only stage-A evaluation for the upgraded physics critic."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

CURRENT_DIR = Path(__file__).resolve().parent
DN_DIR = CURRENT_DIR.parent
PROJECT_ROOT = DN_DIR.parent
LLM_DIR = PROJECT_ROOT / "LLM_GP_Project"

for path in (DN_DIR, PROJECT_ROOT, LLM_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from contrastive_discriminator_service import ContrastiveDiscriminatorService  # noqa: E402
from run_method_effectiveness_benchmark import (  # noqa: E402
    DEFAULT_EVAL_WINDOW_DAYS,
    METRIC_DEFINITION_VERSION,
    TARGET_HORIZON_DAYS,
    build_candidate_bundle,
    build_proxy_task_snapshot,
    compare_metric_rows,
    run_case_method,
)
from utils.llm_context import compute_multihead_risk_assessment, compute_risk_assessment  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate critic_v2 on 402 only")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-dir", default=str(DN_DIR))
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--old-ckpt", required=True)
    parser.add_argument("--new-ckpt", required=True)
    parser.add_argument("--planner-seeds", nargs="*", type=int, default=[11, 23, 37, 59, 83])
    parser.add_argument("--search-mutation-steps", type=int, default=2)
    return parser.parse_args()


def batched(items: Sequence[Any], batch_size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


def auc_from_binary_labels(labels: List[int], scores: List[float]) -> float:
    positives = [score for label, score in zip(labels, scores) if label == 1]
    negatives = [score for label, score in zip(labels, scores) if label == 0]
    if not positives or not negatives:
        return 0.5
    wins = 0.0
    total = 0
    for pos_score in positives:
        for neg_score in negatives:
            total += 1
            if pos_score > neg_score:
                wins += 1.0
            elif pos_score == neg_score:
                wins += 0.5
    return wins / total if total else 0.5


def expected_calibration_error(probs: List[float], labels: List[int], bins: int = 5) -> float:
    if not probs:
        return 0.0
    totals = [0 for _ in range(bins)]
    conf_sums = [0.0 for _ in range(bins)]
    acc_sums = [0.0 for _ in range(bins)]
    for prob, label in zip(probs, labels):
        idx = min(int(max(prob, 0.0) * bins), bins - 1)
        totals[idx] += 1
        conf_sums[idx] += prob
        acc_sums[idx] += label
    total_count = len(probs)
    ece = 0.0
    for idx in range(bins):
        if not totals[idx]:
            continue
        avg_conf = conf_sums[idx] / totals[idx]
        avg_acc = acc_sums[idx] / totals[idx]
        ece += (totals[idx] / total_count) * abs(avg_conf - avg_acc)
    return ece


def sigmoid(x: float) -> float:
    if x >= 0:
        z = pow(2.718281828459045, -x)
        return 1.0 / (1.0 + z)
    z = pow(2.718281828459045, x)
    return z / (1.0 + z)


def canonical_sha(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def load_rows(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def score_with_service(
    service: ContrastiveDiscriminatorService,
    prompts: List[str],
    contexts: List[Dict[str, Any]],
    numeric_vectors: List[List[float]],
) -> List[Dict[str, Any]]:
    outputs: List[Dict[str, Any]] = []
    for prompt_batch, context_batch, vector_batch in zip(
        batched(prompts, 16),
        batched(contexts, 16),
        batched(numeric_vectors, 16),
    ):
        if service.multihead_enabled:
            head_outputs = service.predict_heads(list(prompt_batch), structured_features=list(vector_batch))
            for idx, context in enumerate(context_batch):
                assessment = compute_multihead_risk_assessment(
                    context=context,
                    total_head_score=float(head_outputs["raw_total_score"][idx]),
                    convergence_risk=float(head_outputs["convergence_risk"][idx]),
                    voltage_risk=float(head_outputs["voltage_risk"][idx]),
                    overload_risk=float(head_outputs["overload_risk"][idx]),
                    schedule_conflict_risk=float(head_outputs["schedule_conflict_risk"][idx]),
                )
                assessment["ranking_score"] = float(sigmoid(float(head_outputs["raw_total_score"][idx])))
                outputs.append(assessment)
        else:
            raw_scores, converge_probs, voltages = service.predict(list(prompt_batch))
            for idx, context in enumerate(context_batch):
                assessment = compute_risk_assessment(
                    context=context,
                    raw_score=float(raw_scores[idx]),
                    converge_prob=float(converge_probs[idx]),
                    predicted_voltage=float(voltages[idx]),
                    supports_physics_heads=service.supports_physics_heads,
                )
                assessment["ranking_score"] = float(assessment["safety_score"])
                outputs.append(assessment)
    return outputs


def scorer_level_results(dataset_path: str, old_ckpt: str, new_ckpt: str) -> List[Dict[str, Any]]:
    rows = load_rows(dataset_path)
    preferred_prompts = [row["preferred_prompt"] for row in rows]
    rejected_prompts = [row["rejected_prompt"] for row in rows]
    preferred_contexts = [json.loads(row["preferred_context_json"]) for row in rows]
    rejected_contexts = [json.loads(row["rejected_context_json"]) for row in rows]
    preferred_numeric = [json.loads(row["preferred_numeric_vector_json"]) for row in rows]
    rejected_numeric = [json.loads(row["rejected_numeric_vector_json"]) for row in rows]
    hard_negative_flags = [row.get("hard_negative_type", "strong_pair") != "strong_pair" for row in rows]

    services = {
        "old_physics_aware_critic": ContrastiveDiscriminatorService(old_ckpt),
        "critic_v2": ContrastiveDiscriminatorService(new_ckpt),
    }
    results: List[Dict[str, Any]] = []

    for model_name, service in services.items():
        preferred_outputs = score_with_service(service, preferred_prompts, preferred_contexts, preferred_numeric)
        rejected_outputs = score_with_service(service, rejected_prompts, rejected_contexts, rejected_numeric)

        pair_hits = 0
        hard_hits = 0
        prompt_labels: List[int] = []
        prompt_scores: List[float] = []
        converge_labels: List[int] = []
        converge_probs: List[float] = []
        confidences: List[float] = []
        preferred_scores: List[float] = []
        rejected_scores: List[float] = []

        for row, preferred_output, rejected_output, hard_negative in zip(rows, preferred_outputs, rejected_outputs, hard_negative_flags):
            preferred_score = float(preferred_output["ranking_score"])
            rejected_score = float(rejected_output["ranking_score"])
            preferred_scores.append(preferred_score)
            rejected_scores.append(rejected_score)
            if preferred_score > rejected_score:
                pair_hits += 1
                if hard_negative:
                    hard_hits += 1

            prompt_labels.extend([1, 0])
            prompt_scores.extend([preferred_score, rejected_score])

            preferred_converged = 1 if float(row["preferred_power_flow_success_rate"]) >= 0.999 else 0
            rejected_converged = 1 if float(row["rejected_power_flow_success_rate"]) >= 0.999 else 0
            converge_labels.extend([preferred_converged, rejected_converged])
            converge_probs.extend([
                float(preferred_output["converge_prob"]),
                float(rejected_output["converge_prob"]),
            ])
            confidences.extend([
                float(preferred_output.get("critic_confidence", 0.0)),
                float(rejected_output.get("critic_confidence", 0.0)),
            ])

        hard_total = sum(1 for flag in hard_negative_flags if flag)
        results.append(
            {
                "model_name": model_name,
                "score_semantics": service.model_metadata.get("score_semantics", "unknown"),
                "uses_structured_features": bool(service.multihead_enabled),
                "pair_count": len(rows),
                "pair_accuracy": float(pair_hits / max(len(rows), 1)),
                "auc": float(auc_from_binary_labels(prompt_labels, prompt_scores)),
                "converge_brier": float(statistics.mean([(prob - label) ** 2 for prob, label in zip(converge_probs, converge_labels)])) if converge_probs else 0.0,
                "converge_ece": float(expected_calibration_error(converge_probs, converge_labels)),
                "mean_preferred_rank_score": float(statistics.mean(preferred_scores)) if preferred_scores else 0.0,
                "mean_rejected_rank_score": float(statistics.mean(rejected_scores)) if rejected_scores else 0.0,
                "mean_confidence": float(statistics.mean(confidences)) if confidences else 0.0,
                "hard_negative_pair_accuracy": float(hard_hits / max(hard_total, 1)) if hard_total else 0.0,
            }
        )
    return results


def build_cases(data_dir: str, seeds: Sequence[int]) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    for seed in seeds:
        task_snapshot, metadata = build_proxy_task_snapshot(
            data_dir=data_dir,
            system_name="yantian_402",
            seed=int(seed),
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
            candidate_policy="expanded",
        )
        cases.append(
            {
                "case_id": f"yantian_402_seed{seed}",
                "system_name": "yantian_402",
                "system_type": "402",
                "data_dir": data_dir,
                "seed": int(seed),
                "task_snapshot": task_snapshot,
                "candidate_bundle": candidate_bundle,
                "task_snapshot_sha": canonical_sha(task_snapshot),
                "candidate_snapshot_sha": canonical_sha(candidate_bundle),
                "task_definition": "30-day maintenance scheduling",
                "benchmark_mode": "7-day proxy benchmark for 30-day planning",
                "eval_window_days": DEFAULT_EVAL_WINDOW_DAYS,
                "planning_horizon_days": TARGET_HORIZON_DAYS,
                "eval_total_slots": int(candidate_bundle["eval_total_slots"]),
                "planning_start_date": metadata["planning_start_date"],
                "load_data": load_data,
            }
        )
    return cases


def planner_level_results(
    data_dir: str,
    seeds: Sequence[int],
    old_ckpt: str,
    new_ckpt: str,
    search_mutation_steps: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for case in build_cases(data_dir, seeds):
        run_specs = [
            ("rl_only_local_search", "rl_only_local_search", old_ckpt),
            ("old_physics_aware_critic", "hybrid_lora_risk_aware", old_ckpt),
            ("critic_v2", "hybrid_lora_risk_aware", new_ckpt),
        ]
        for method_name, planner_method, ckpt in run_specs:
            run = run_case_method(case, planner_method, search_mutation_steps, ckpt)
            metrics = run["metrics"]
            rows.append(
                {
                    "case_id": run["case_id"],
                    "seed": run["seed"],
                    "method_name": method_name,
                    "total_reward": float(metrics["total_reward"]),
                    "convergence_ratio": float(metrics["convergence_ratio"]),
                    "power_flow_success_rate": float(metrics["power_flow_success_rate"]),
                    "avg_voltage_deviation": float(metrics["avg_voltage_deviation"]),
                    "important_voltage_deviation": float(metrics["important_voltage_deviation"]),
                    "voltage_violations": int(metrics["voltage_violations"]),
                    "line_overloads": int(metrics["line_overloads"]),
                    "max_line_loading": float(metrics["max_line_loading"]),
                    "avg_loading": float(metrics["avg_loading"]),
                    "task_completion_ratio": float(metrics["task_completion_ratio"]),
                    "runtime_seconds": float(metrics["runtime_seconds"]),
                    "llm_enabled": bool(metrics["llm_enabled"]),
                    "llm_call_count": int(metrics["llm_call_count"]),
                    "critic_intervention_rate": float(metrics.get("critic_intervention_rate", 0.0)),
                    "critic_veto_rate": float(metrics.get("critic_veto_rate", 0.0)),
                    "critic_confidence": float(metrics.get("critic_confidence", 0.0)),
                    "critic_reason_top1": str(metrics.get("critic_reason_top1", "")),
                    "critic_reason_histogram": json.dumps(metrics.get("critic_reason_histogram", {}), ensure_ascii=False),
                    "critic_head_scores": json.dumps(metrics.get("critic_head_scores", {}), ensure_ascii=False),
                    "critic_intervention_examples": json.dumps(metrics.get("critic_intervention_examples", []), ensure_ascii=False),
                    "failure_buckets": json.dumps(metrics["failure_buckets"], ensure_ascii=False),
                }
            )
    return rows


def aggregate_planner(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["method_name"], []).append(row)
    summary: Dict[str, Dict[str, float]] = {}
    metric_keys = [
        "total_reward",
        "convergence_ratio",
        "power_flow_success_rate",
        "avg_voltage_deviation",
        "important_voltage_deviation",
        "voltage_violations",
        "line_overloads",
        "max_line_loading",
        "avg_loading",
        "task_completion_ratio",
        "runtime_seconds",
        "critic_intervention_rate",
        "critic_veto_rate",
        "critic_confidence",
    ]
    def finite_mean(items: List[Dict[str, Any]], key: str) -> float:
        values = []
        for item in items:
            value = float(item[key])
            if math.isfinite(value):
                values.append(value)
        return float(statistics.mean(values)) if values else 0.0
    for method_name, items in grouped.items():
        summary[method_name] = {
            key: finite_mean(items, key)
            for key in metric_keys
        }
    return summary


def paired_record(rows: List[Dict[str, Any]], left: str, right: str) -> Dict[str, int]:
    by_case: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for row in rows:
        by_case.setdefault(row["case_id"], {})[row["method_name"]] = row
    wins = losses = ties = 0
    for case_id, methods in by_case.items():
        if left not in methods or right not in methods:
            continue
        outcome = compare_metric_rows(methods[left], methods[right])
        if outcome > 0:
            wins += 1
        elif outcome < 0:
            losses += 1
        else:
            ties += 1
    return {"wins": wins, "losses": losses, "ties": ties}


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scorer_rows = scorer_level_results(args.dataset_path, args.old_ckpt, args.new_ckpt)
    planner_rows = planner_level_results(
        data_dir=args.data_dir,
        seeds=args.planner_seeds,
        old_ckpt=args.old_ckpt,
        new_ckpt=args.new_ckpt,
        search_mutation_steps=args.search_mutation_steps,
    )

    scorer_csv = output_dir / "scorer_level_results.csv"
    planner_csv = output_dir / "planner_level_results.csv"
    write_csv(scorer_csv, scorer_rows)
    write_csv(planner_csv, planner_rows)

    scorer_by_name = {row["model_name"]: row for row in scorer_rows}
    planner_summary = aggregate_planner(planner_rows)
    stage_a = {
        "pair_accuracy_gate": float(scorer_by_name.get("critic_v2", {}).get("pair_accuracy", 0.0)) > 0.55,
        "auc_gate": float(scorer_by_name.get("critic_v2", {}).get("auc", 0.0)) > 0.60,
        "not_weaker_than_old": paired_record(planner_rows, "critic_v2", "old_physics_aware_critic")["losses"] == 0,
        "not_behind_rl_only": paired_record(planner_rows, "critic_v2", "rl_only_local_search")["losses"] <= paired_record(planner_rows, "critic_v2", "rl_only_local_search")["wins"],
    }
    summary = {
        "metric_definition_version": METRIC_DEFINITION_VERSION,
        "dataset_path": args.dataset_path,
        "old_ckpt": args.old_ckpt,
        "new_ckpt": args.new_ckpt,
        "planner_seeds": list(args.planner_seeds),
        "scorer_rows": scorer_rows,
        "planner_summary": planner_summary,
        "paired": {
            "critic_v2_vs_old": paired_record(planner_rows, "critic_v2", "old_physics_aware_critic"),
            "critic_v2_vs_rl_only": paired_record(planner_rows, "critic_v2", "rl_only_local_search"),
            "old_vs_rl_only": paired_record(planner_rows, "old_physics_aware_critic", "rl_only_local_search"),
        },
        "stage_a_gate": stage_a,
    }
    with open(output_dir / "stage_a_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
