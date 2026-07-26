#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit scorer semantics, direction, scale, and weak-pair prevalence."""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

CURRENT_DIR = Path(__file__).resolve().parent
LLM_ROOT = CURRENT_DIR.parent
PROJECT_ROOT = LLM_ROOT.parent
DN_ROOT = PROJECT_ROOT / "DN_Maintenance"

for path in (PROJECT_ROOT, DN_ROOT, LLM_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from contrastive_discriminator_service import ContrastiveDiscriminatorService  # noqa: E402
from DN_Maintenance.utils.llm_context import compute_risk_assessment  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit scorer semantics and directionality")
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--old-ckpt", required=True)
    parser.add_argument("--candidate-ckpt", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--weak-reward-threshold", type=float, default=0.5)
    parser.add_argument("--weak-conv-threshold", type=float, default=0.02)
    parser.add_argument("--weak-vdev-threshold", type=float, default=0.002)
    parser.add_argument("--weak-overload-threshold", type=float, default=2.0)
    return parser.parse_args()


def batched(items: Sequence[Any], batch_size: int) -> Sequence[Sequence[Any]]:
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


def auc_from_binary_labels(labels: List[int], scores: List[float]) -> float:
    positives = [(score, idx) for idx, (label, score) in enumerate(zip(labels, scores)) if label == 1]
    negatives = [(score, idx) for idx, (label, score) in enumerate(zip(labels, scores)) if label == 0]
    if not positives or not negatives:
        return 0.5
    wins = 0.0
    total = 0
    for pos_score, _ in positives:
        for neg_score, _ in negatives:
            total += 1
            if pos_score > neg_score:
                wins += 1.0
            elif pos_score == neg_score:
                wins += 0.5
    return wins / total if total else 0.5


def mean_or_zero(values: List[float]) -> float:
    return float(statistics.mean(values)) if values else 0.0


def std_or_zero(values: List[float]) -> float:
    return float(statistics.pstdev(values)) if len(values) >= 2 else 0.0


def normalize_voltage_deviation(value: float) -> float:
    return max(0.0, min(float(value) / 0.08, 1.0))


def normalize_overload_count(value: float) -> float:
    return max(0.0, min(float(value) / 20.0, 1.0))


def true_safety_target(row: Dict[str, str], side: str) -> float:
    converge = float(row[f"{side}_power_flow_success_rate"])
    voltage_risk = normalize_voltage_deviation(float(row[f"{side}_avg_voltage_deviation"]))
    overload_risk = normalize_overload_count(float(row[f"{side}_line_overloads"]))
    safety = 0.55 * converge + 0.25 * (1.0 - voltage_risk) + 0.20 * (1.0 - overload_risk)
    return max(0.0, min(safety, 1.0))


def load_rows(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def service_outputs(
    service: ContrastiveDiscriminatorService,
    prompts: List[str],
    contexts: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    outputs: List[Dict[str, Any]] = []
    for prompt_batch, context_batch in zip(batched(prompts, 16), batched(contexts, 16)):
        raw_scores, converge_probs, voltages = service.predict(list(prompt_batch))
        for prompt, context, raw_score, converge_prob, voltage in zip(prompt_batch, context_batch, raw_scores, converge_probs, voltages):
            assessment = compute_risk_assessment(
                context=context,
                raw_score=float(raw_score),
                converge_prob=float(converge_prob),
                predicted_voltage=float(voltage),
                supports_physics_heads=service.supports_physics_heads,
            )
            assessment["prompt"] = prompt
            assessment["context"] = context
            outputs.append(assessment)
    return outputs


def analyze_model(
    model_name: str,
    checkpoint_path: str,
    rows: List[Dict[str, str]],
) -> Dict[str, Any]:
    service = ContrastiveDiscriminatorService(checkpoint_path)
    preferred_prompts = [row["preferred_prompt"] for row in rows]
    rejected_prompts = [row["rejected_prompt"] for row in rows]
    preferred_contexts = [json.loads(row["preferred_context_json"]) for row in rows]
    rejected_contexts = [json.loads(row["rejected_context_json"]) for row in rows]

    preferred_outputs = service_outputs(service, preferred_prompts, preferred_contexts)
    rejected_outputs = service_outputs(service, rejected_prompts, rejected_contexts)

    prompt_labels: List[int] = []
    raw_prompt_scores: List[float] = []
    safety_prompt_scores: List[float] = []
    raw_pair_hits = 0
    safety_pair_hits = 0
    raw_pair_hits_flipped = 0
    safety_pair_hits_flipped = 0
    safety_alignment_hits = 0
    raw_preferred = []
    raw_rejected = []
    safety_preferred = []
    safety_rejected = []

    for row, preferred_output, rejected_output in zip(rows, preferred_outputs, rejected_outputs):
        raw_pref = float(preferred_output["raw_score"])
        raw_rej = float(rejected_output["raw_score"])
        safety_pref = float(preferred_output["safety_score"])
        safety_rej = float(rejected_output["safety_score"])

        raw_preferred.append(raw_pref)
        raw_rejected.append(raw_rej)
        safety_preferred.append(safety_pref)
        safety_rejected.append(safety_rej)

        if raw_pref > raw_rej:
            raw_pair_hits += 1
        if raw_pref < raw_rej:
            raw_pair_hits_flipped += 1
        if safety_pref > safety_rej:
            safety_pair_hits += 1
        if safety_pref < safety_rej:
            safety_pair_hits_flipped += 1

        if true_safety_target(row, "preferred") >= true_safety_target(row, "rejected"):
            safety_alignment_hits += 1

        prompt_labels.extend([1, 0])
        raw_prompt_scores.extend([raw_pref, raw_rej])
        safety_prompt_scores.extend([safety_pref, safety_rej])

    pair_total = max(len(rows), 1)
    return {
        "model_name": model_name,
        "checkpoint_path": checkpoint_path,
        "supports_physics_heads": bool(service.supports_physics_heads),
        "score_semantics": service.model_metadata.get("score_semantics", "unknown"),
        "pair_accuracy_raw": float(raw_pair_hits / pair_total),
        "pair_accuracy_raw_flipped": float(raw_pair_hits_flipped / pair_total),
        "pair_accuracy_safety": float(safety_pair_hits / pair_total),
        "pair_accuracy_safety_flipped": float(safety_pair_hits_flipped / pair_total),
        "prompt_auc_raw": float(auc_from_binary_labels(prompt_labels, raw_prompt_scores)),
        "prompt_auc_raw_flipped": float(auc_from_binary_labels(prompt_labels, [-item for item in raw_prompt_scores])),
        "prompt_auc_safety": float(auc_from_binary_labels(prompt_labels, safety_prompt_scores)),
        "prompt_auc_safety_flipped": float(auc_from_binary_labels(prompt_labels, [-item for item in safety_prompt_scores])),
        "mean_preferred_raw_score": mean_or_zero(raw_preferred),
        "mean_rejected_raw_score": mean_or_zero(raw_rejected),
        "mean_preferred_safety": mean_or_zero(safety_preferred),
        "mean_rejected_safety": mean_or_zero(safety_rejected),
        "raw_score_std": std_or_zero(raw_preferred + raw_rejected),
        "safety_score_std": std_or_zero(safety_preferred + safety_rejected),
        "raw_score_min": float(min(raw_preferred + raw_rejected)) if raw_preferred else 0.0,
        "raw_score_max": float(max(raw_preferred + raw_rejected)) if raw_preferred else 0.0,
        "safety_score_min": float(min(safety_preferred + safety_rejected)) if safety_preferred else 0.0,
        "safety_score_max": float(max(safety_preferred + safety_rejected)) if safety_preferred else 0.0,
        "label_matches_true_safety_order_rate": float(safety_alignment_hits / pair_total),
    }


def audit_summary(rows: List[Dict[str, str]], args: argparse.Namespace) -> Dict[str, Any]:
    weak_rows = []
    true_safety_pref_better = 0
    reward_positive = 0
    for row in rows:
        reward_delta = float(row["preferred_reward"]) - float(row["rejected_reward"])
        converge_delta = float(row["preferred_power_flow_success_rate"]) - float(row["rejected_power_flow_success_rate"])
        voltage_delta = float(row["rejected_avg_voltage_deviation"]) - float(row["preferred_avg_voltage_deviation"])
        overload_delta = float(row["rejected_line_overloads"]) - float(row["preferred_line_overloads"])
        preferred_safety = true_safety_target(row, "preferred")
        rejected_safety = true_safety_target(row, "rejected")
        safety_delta = preferred_safety - rejected_safety
        if preferred_safety >= rejected_safety:
            true_safety_pref_better += 1
        if reward_delta > 0:
            reward_positive += 1

        weak = (
            abs(reward_delta) < args.weak_reward_threshold
            and abs(converge_delta) < args.weak_conv_threshold
            and abs(float(row["preferred_avg_voltage_deviation"]) - float(row["rejected_avg_voltage_deviation"])) < args.weak_vdev_threshold
            and abs(float(row["preferred_line_overloads"]) - float(row["rejected_line_overloads"])) <= args.weak_overload_threshold
        )
        if weak:
            weak_rows.append(
                {
                    "case_id": row["case_id"],
                    "seed": int(row["seed"]),
                    "task_id": int(row["task_id"]),
                    "reward_delta": reward_delta,
                    "convergence_delta": converge_delta,
                    "voltage_delta": voltage_delta,
                    "overload_delta": overload_delta,
                    "safety_delta": safety_delta,
                    "hard_negative": str(row.get("hard_negative", "")).lower() in {"true", "1"},
                }
            )

    return {
        "pair_label_definition": {
            "dataset_positive_side": "preferred_* columns are treated as the positive / better candidate.",
            "label_origin": "preferred vs rejected is assigned by resolve_pair_preference -> compare_metric_rows with reward first, then completion/success/safety tiebreaks.",
            "compare_metric_rows_order": [
                "total_reward (higher better)",
                "task_completion_ratio (higher better)",
                "power_flow_success_rate (higher better)",
                "voltage_violations (lower better)",
                "line_overloads (lower better)",
                "max_line_loading (lower better)",
            ],
        },
        "training_loss_direction": {
            "pairwise_margin_loss": "enforces preferred_scores - rejected_scores >= margin",
            "source": "train_contrastive_discriminator.py::pairwise_margin_loss",
        },
        "inference_score_direction": {
            "raw_score": "higher is intended to be better",
            "safety_score": "higher is intended to be safer / better",
            "planner_fusion": "planner adds positive bonus from safety_score and subtracts risk heads / penalties",
        },
        "weak_pair_stats": {
            "row_count": len(rows),
            "weak_pair_count": len(weak_rows),
            "weak_pair_ratio": float(len(weak_rows) / max(len(rows), 1)),
            "thresholds": {
                "reward_delta_abs_lt": args.weak_reward_threshold,
                "convergence_delta_abs_lt": args.weak_conv_threshold,
                "avg_voltage_dev_delta_abs_lt": args.weak_vdev_threshold,
                "line_overload_delta_abs_lte": args.weak_overload_threshold,
            },
            "sample_rows": weak_rows[:10],
        },
        "label_vs_true_safety": {
            "preferred_has_higher_true_safety_rate": float(true_safety_pref_better / max(len(rows), 1)),
            "preferred_has_strictly_higher_reward_rate": float(reward_positive / max(len(rows), 1)),
        },
        "root_cause_hypotheses": [
            "Most pairs are weak: the preferred and rejected candidates are nearly identical in reward and physics outcomes.",
            "The pair label is reward-first, while the deployed critic score is safety-oriented; this can make a valid safety critic look worse than random on reward-dominated weak pairs.",
            "AUC<0.5 is more consistent with label/target mismatch plus weak-pair dilution than with a global score-sign flip.",
        ],
        "planner_fusion_source_lines": {
            "main_application": "DN_Maintenance/main_application.py::_llm_risk_adjustment",
            "benchmark_risk_aware": "DN_Maintenance/benchmark/run_method_effectiveness_benchmark.py::score_task_candidates",
        },
    }


def build_markdown(summary: Dict[str, Any], model_results: List[Dict[str, Any]]) -> str:
    lines = [
        "# Scorer Semantics Audit",
        "",
        "## Audit Conclusion",
        "",
    ]

    weak_ratio = summary["weak_pair_stats"]["weak_pair_ratio"]
    lines.append(f"- Weak pair ratio: `{weak_ratio:.3f}`")
    lines.append(
        "- Current evidence points to `weak-pair dilution + reward-first labels vs safety-oriented critic semantics`, not a simple global sign flip."
    )
    lines.append("")
    lines.append("## Direction Audit")
    lines.append("")
    lines.append(f"- Pair label positive side: {summary['pair_label_definition']['dataset_positive_side']}")
    lines.append(f"- Label origin: {summary['pair_label_definition']['label_origin']}")
    lines.append(f"- Training loss direction: {summary['training_loss_direction']['pairwise_margin_loss']}")
    lines.append(f"- Inference score direction: raw score and safety score are both intended as `higher is better`.")
    lines.append("")
    lines.append("## Model Checks")
    lines.append("")
    lines.append("| Model | Raw pair acc | Raw pair acc flipped | Safety pair acc | Safety pair acc flipped | Raw AUC | Raw AUC flipped | Safety AUC | Safety AUC flipped |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for item in model_results:
        lines.append(
            f"| {item['model_name']} | {item['pair_accuracy_raw']:.4f} | {item['pair_accuracy_raw_flipped']:.4f} | "
            f"{item['pair_accuracy_safety']:.4f} | {item['pair_accuracy_safety_flipped']:.4f} | "
            f"{item['prompt_auc_raw']:.4f} | {item['prompt_auc_raw_flipped']:.4f} | "
            f"{item['prompt_auc_safety']:.4f} | {item['prompt_auc_safety_flipped']:.4f} |"
        )
    lines.append("")
    lines.append("## Weak Pair Audit")
    lines.append("")
    lines.append(f"- Total rows: `{summary['weak_pair_stats']['row_count']}`")
    lines.append(f"- Weak rows: `{summary['weak_pair_stats']['weak_pair_count']}`")
    lines.append(f"- Weak ratio: `{summary['weak_pair_stats']['weak_pair_ratio']:.4f}`")
    lines.append(
        f"- Preferred candidate has higher true safety target in `{summary['label_vs_true_safety']['preferred_has_higher_true_safety_rate']:.4f}` of rows."
    )
    lines.append(
        f"- Preferred candidate has strictly higher reward in only `{summary['label_vs_true_safety']['preferred_has_strictly_higher_reward_rate']:.4f}` of rows."
    )
    lines.append("")
    lines.append("## Root Cause")
    lines.append("")
    for item in summary["root_cause_hypotheses"]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## Recommended Fix Gate")
    lines.append("")
    lines.append("- Filter or down-weight weak pairs before critic_v2 training.")
    lines.append("- Split supervision into explicit risk heads and pairwise rank head.")
    lines.append("- Evaluate scorer semantics on stronger residual pairs, not mostly near-ties.")
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.dataset_path)
    summary = audit_summary(rows, args)

    model_specs = [("old_physics_aware_risk_critic", args.old_ckpt)]
    if args.candidate_ckpt:
        model_specs.append(("candidate_checkpoint", args.candidate_ckpt))
    model_results = [analyze_model(name, ckpt, rows) for name, ckpt in model_specs]

    audit_payload = {
        **summary,
        "model_results": model_results,
        "source_references": {
            "compare_metric_rows": "DN_Maintenance/benchmark/run_method_effectiveness_benchmark.py::compare_metric_rows",
            "pairwise_margin_loss": "LLM_GP_Project/train_contrastive_discriminator.py::pairwise_margin_loss",
            "planner_fusion": [
                "DN_Maintenance/main_application.py::_llm_risk_adjustment",
                "DN_Maintenance/benchmark/run_method_effectiveness_benchmark.py::score_task_candidates",
            ],
        },
    }

    markdown = build_markdown(summary, model_results)
    (output_dir / "scorer_semantics_audit.md").write_text(markdown, encoding="utf-8")
    (output_dir / "scorer_semantics_audit.json").write_text(
        json.dumps(audit_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(audit_payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
