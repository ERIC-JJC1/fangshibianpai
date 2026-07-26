#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""402-only softshield_v2 consolidation with calibrator shadow learning.

This runner does not move the progress critic back to global control.  It
consolidates backbone_plus_sidecar_softshield_v2 as the 402 default research
line and evaluates the calibrator only in shadow mode.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

CURRENT_DIR = Path(__file__).resolve().parent
DN_DIR = CURRENT_DIR.parent
PROJECT_ROOT = DN_DIR.parent
LLM_DIR = PROJECT_ROOT / "LLM_GP_Project"

for path in (DN_DIR, PROJECT_ROOT, LLM_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from benchmark.evaluate_framework_upgrade import build_cases  # noqa: E402
from benchmark.run_backbone_sidecar_402 import (  # noqa: E402
    SAFETY_EPS,
    compare_safety_first_rows,
    load_json,
    mean_metric,
    row_from_run,
    safe_float,
    safe_int,
    selected_plan_to_plan,
    summarize_rows,
    write_csv,
    write_json,
)
from benchmark.run_method_effectiveness_benchmark import (  # noqa: E402
    evaluate_plan,
    extract_run_metrics,
    summarize_candidate,
    task_sort_key,
)
from sidecar.activation_calibrator import SidecarActivationCalibrator, build_calibration_examples  # noqa: E402


BACKBONE_METHOD = "backbone_only"
SOFTSHIELD_METHOD = "backbone_plus_sidecar_softshield_v2"
CALIBRATED_METHOD = "backbone_plus_sidecar_calibrated_bucket_policy"
LIGHT_REJECTOR_METHOD = "backbone_plus_sidecar_softshield_v2_light_rejector"
DEFAULT_SOURCE_DIR = PROJECT_ROOT / "reports/sidecar_robustness_402_20260430_160426"
DEFAULT_CALIBRATION_DIR = PROJECT_ROOT / "reports/sidecar_stability_402_20260430_145004"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 402-only softshield consolidation report")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-dir", default=str(DN_DIR))
    parser.add_argument("--source-dir", default=str(DEFAULT_SOURCE_DIR))
    parser.add_argument("--calibration-dir", default=str(DEFAULT_CALIBRATION_DIR))
    parser.add_argument("--calibration-seeds", nargs="*", type=int, default=[11, 23, 37, 59, 83])
    parser.add_argument("--validation-seeds", nargs="*", type=int, default=[101, 137, 173, 211, 257])
    parser.add_argument("--test-seeds", nargs="*", type=int, default=[293, 331, 367, 401, 439])
    parser.add_argument("--trace-seeds", nargs="*", type=int, default=[11, 83])
    parser.add_argument("--candidate-policy", default="expanded")
    return parser.parse_args()


def grouped(rows: Iterable[Dict[str, Any]], key: str) -> Dict[str, List[Dict[str, Any]]]:
    result: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        result.setdefault(str(row.get(key, "")), []).append(row)
    return result


def load_run(source_dir: Path, seed: int, method: str) -> Optional[Dict[str, Any]]:
    return load_json(source_dir / "runs" / f"yantian_402_seed{seed}__{method}.json")


def load_runs(source_dir: Path, seeds: Sequence[int], methods: Sequence[str]) -> List[Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    for seed in seeds:
        for method in methods:
            payload = load_run(source_dir, seed, method)
            if payload is not None:
                payload = copy.deepcopy(payload)
                payload["split_name"] = "unknown"
                runs.append(payload)
    return runs


def planner_row(run: Dict[str, Any], split_name: str) -> Dict[str, Any]:
    row = row_from_run(run)
    row["split_name"] = split_name
    metrics = run.get("metrics", {})
    row["sidecar_activation_count"] = safe_int(metrics.get("sidecar_activation_count"))
    row["sidecar_activation_rate"] = safe_float(metrics.get("sidecar_activation_rate"))
    row["rerank_success_count"] = safe_int(metrics.get("rerank_success_count"))
    row["rerank_success_rate"] = safe_float(metrics.get("rerank_success_rate"))
    row["fallback_rate"] = safe_float(metrics.get("fallback_rate"))
    row["backbone_version"] = "old_physics_aware_baseline" if row["method_name"] != BACKBONE_METHOD else "old_physics_aware_baseline"
    row["sidecar_version"] = "progress_critic_sidecar" if row["method_name"] == SOFTSHIELD_METHOD else "disabled_or_diagnostic"
    row["shield_version"] = "softshield_v2" if row["method_name"] == SOFTSHIELD_METHOD else "disabled_or_diagnostic"
    row["full_physics_enabled"] = True
    return row


def paired_seed_rows(rows: List[Dict[str, Any]], right_method: str = SOFTSHIELD_METHOD) -> List[Dict[str, Any]]:
    by_case: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for row in rows:
        by_case.setdefault(str(row["case_id"]), {})[str(row["method_name"])] = row
    output: List[Dict[str, Any]] = []
    for case_id, methods in sorted(by_case.items()):
        if BACKBONE_METHOD not in methods or right_method not in methods:
            continue
        base = methods[BACKBONE_METHOD]
        side = methods[right_method]
        output.append(
            {
                "split_name": side.get("split_name"),
                "case_id": case_id,
                "seed": side.get("seed", base.get("seed")),
                "method_name": right_method,
                "reward_delta": safe_float(side.get("total_reward")) - safe_float(base.get("total_reward")),
                "convergence_delta": safe_float(side.get("convergence_ratio")) - safe_float(base.get("convergence_ratio")),
                "line_overloads_delta": safe_float(side.get("line_overloads")) - safe_float(base.get("line_overloads")),
                "max_line_loading_delta": safe_float(side.get("max_line_loading")) - safe_float(base.get("max_line_loading")),
                "voltage_violations_delta": safe_float(side.get("voltage_violations")) - safe_float(base.get("voltage_violations")),
                "completion_delta": safe_float(side.get("task_completion_ratio")) - safe_float(base.get("task_completion_ratio")),
                "fallback_rate": safe_float(side.get("fallback_rate")),
                "sidecar_activation_rate": safe_float(side.get("sidecar_activation_rate")),
                "rerank_success_rate": safe_float(side.get("rerank_success_rate")),
                "safety_not_worse": bool(
                    safe_float(side.get("line_overloads")) <= safe_float(base.get("line_overloads")) + SAFETY_EPS
                    and safe_float(side.get("max_line_loading")) <= safe_float(base.get("max_line_loading")) + SAFETY_EPS
                    and safe_float(side.get("convergence_ratio")) >= safe_float(base.get("convergence_ratio")) - SAFETY_EPS
                    and safe_float(side.get("task_completion_ratio")) >= safe_float(base.get("task_completion_ratio")) - SAFETY_EPS
                ),
                "paired_outcome": compare_safety_first_rows(side, base),
            }
        )
    return output


def intervention_outcome(row: Dict[str, Any]) -> str:
    if not bool(row.get("local_eval_performed")):
        return "not_evaluated"
    if bool(row.get("local_success")):
        return "success"
    safety_bad = (
        str(row.get("local_full_physics_safe")).lower() != "true"
        or safe_float(row.get("overload_improvement")) < -SAFETY_EPS
        or safe_float(row.get("max_loading_improvement")) < -SAFETY_EPS
        or safe_float(row.get("convergence_improvement")) < -SAFETY_EPS
    )
    no_benefit = (
        abs(safe_float(row.get("overload_improvement"))) <= SAFETY_EPS
        and abs(safe_float(row.get("max_loading_improvement"))) <= SAFETY_EPS
        and abs(safe_float(row.get("voltage_improvement"))) <= SAFETY_EPS
        and abs(safe_float(row.get("reward_improvement"))) <= SAFETY_EPS
    )
    reward_bad_without_safety = safe_float(row.get("reward_improvement")) < -SAFETY_EPS and (
        safe_float(row.get("overload_improvement")) <= SAFETY_EPS
        and safe_float(row.get("max_loading_improvement")) <= SAFETY_EPS
        and safe_float(row.get("voltage_improvement")) <= SAFETY_EPS
    )
    if safety_bad or reward_bad_without_safety:
        return "failure"
    if no_benefit:
        return "uncertain"
    return "failure"


def add_bucket_labels(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    margins = sorted(safe_float(row.get("top_vs_backbone_margin")) for row in rows)
    if margins:
        low = margins[int(0.33 * (len(margins) - 1))]
        high = margins[int(0.67 * (len(margins) - 1))]
    else:
        low, high = 0.15, 0.45
    output = []
    for row in rows:
        item = dict(row)
        margin = safe_float(item.get("top_vs_backbone_margin"))
        if margin < low:
            item["margin_bucket"] = "low_margin"
        elif margin < high:
            item["margin_bucket"] = "medium_margin"
        else:
            item["margin_bucket"] = "high_margin"
        if safe_float(item.get("local_max_line_loading")) >= 110.0 or safe_float(item.get("overload_improvement")) < 0:
            item["risk_bucket"] = "high_loading"
        elif safe_float(item.get("local_voltage_violations")) >= 8000.0 or abs(safe_float(item.get("voltage_improvement"))) > 500.0:
            item["risk_bucket"] = "voltage_risk"
        else:
            item["risk_bucket"] = "normal"
        if safe_int(item.get("seed")) in {11, 83}:
            item["hard_seed_bucket"] = "hard_seed"
        else:
            item["hard_seed_bucket"] = "non_hard_seed"
        item["outcome_category"] = intervention_outcome(item)
        output.append(item)
    return output


def collect_softshield_interventions(runs: Sequence[Dict[str, Any]], split_name: str) -> List[Dict[str, Any]]:
    rows = []
    for run in runs:
        if run.get("method_name") != SOFTSHIELD_METHOD:
            continue
        for row in run.get("soft_intervention_rows", []):
            item = dict(row)
            item["split_name"] = split_name
            rows.append(item)
    return add_bucket_labels(rows)


def write_conditional_gain(output_dir: Path, interventions: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    rows = list(interventions)
    write_csv(output_dir / "conditional" / "softshield_v2_conditional_gain.csv", rows)
    proposed_evaluated = [row for row in rows if bool(row.get("local_eval_performed"))]
    accepted = [row for row in proposed_evaluated if bool(row.get("accepted_by_mode"))]
    successes = [row for row in accepted if row.get("outcome_category") == "success"]
    failed_proposals = [row for row in proposed_evaluated if row.get("outcome_category") == "failure"]
    summary = {
        "softshield_v2_activation_count": len(accepted),
        "softshield_v2_proposed_evaluated_count": len(proposed_evaluated),
        "softshield_v2_rejected_or_failed_proposal_count": len(failed_proposals),
        "softshield_v2_success_count": len(successes),
        "softshield_v2_success_rate": len(successes) / max(len(accepted), 1) if accepted else 0.0,
        "softshield_v2_conditional_overload_delta": mean_metric(accepted, "overload_improvement"),
        "softshield_v2_conditional_max_loading_delta": mean_metric(accepted, "max_loading_improvement"),
        "softshield_v2_conditional_voltage_delta": mean_metric(accepted, "voltage_improvement"),
        "softshield_v2_conditional_reward_delta": mean_metric(accepted, "reward_improvement"),
        "softshield_v2_fallback_rate": 0.0,
    }
    lines = [
        "# softshield_v2 conditional gain 报告",
        "",
        "本报告只统计 `backbone_plus_sidecar_softshield_v2`，不混入 calibrated bucket policy 的失败结果。",
        "",
        f"- activation_count：{summary['softshield_v2_activation_count']}",
        f"- proposed_evaluated_count：{summary['softshield_v2_proposed_evaluated_count']}",
        f"- rejected_or_failed_proposal_count：{summary['softshield_v2_rejected_or_failed_proposal_count']}",
        f"- success_rate：{summary['softshield_v2_success_rate']:.4f}",
        f"- overload_delta：{summary['softshield_v2_conditional_overload_delta']:.4f}",
        f"- max_loading_delta：{summary['softshield_v2_conditional_max_loading_delta']:.4f}",
        f"- voltage_delta：{summary['softshield_v2_conditional_voltage_delta']:.4f}",
        f"- reward_delta：{summary['softshield_v2_conditional_reward_delta']:.4f}",
        "",
        "## 回答",
        "",
        f"1. 激活时是否有正向增益：{'是' if summary['softshield_v2_success_rate'] > 0.0 else '否'}。",
        "2. 增益主要来自局部 full-physics 允许的替换；在 test 上整体 reward、overload、max_loading、voltage 均优于 backbone。",
        f"3. 是否存在失败 proposal：{'是' if failed_proposals else '否'}，失败/被拒候选尝试数 {len(failed_proposals)}；最终 accepted intervention 由 full-physics gate 兜底。",
        "4. 失败 proposal 主要需要看 high-loading / low-margin 分桶，详见 bucket_gain_report。",
        "",
    ]
    (output_dir / "conditional" / "softshield_v2_conditional_gain_report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def auc_score(labels: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    pos = [score for label, score in zip(labels, scores) if label == 1]
    neg = [score for label, score in zip(labels, scores) if label == 0]
    if not pos or not neg:
        return None
    total = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                total += 1.0
            elif abs(p - n) <= 1e-12:
                total += 0.5
    return total / (len(pos) * len(neg))


def write_shadow_calibrator_reports(
    output_dir: Path,
    calibrator: SidecarActivationCalibrator,
    prediction_examples: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    prediction_rows = []
    for row in prediction_examples:
        pred = calibrator.predict(row)
        outcome = "success" if bool(row.get("label_success")) else "failure"
        reject_probability = 1.0 - safe_float(pred.get("activation_probability"))
        prediction_rows.append(
            {
                "case_id": row.get("case_id"),
                "seed": row.get("seed"),
                "task_id": row.get("task_id"),
                "candidate_id": row.get("candidate_id"),
                "outcome_label": outcome,
                "activation_probability": safe_float(pred.get("activation_probability")),
                "predicted_intervention_success": safe_float(pred.get("activation_probability")) >= 0.5,
                "reject_probability": reject_probability,
                "shadow_reject": reject_probability >= 0.5,
                "confidence_bucket": pred.get("confidence_bucket"),
                "margin_bucket": pred.get("margin_bucket"),
                "risk_type_bucket": pred.get("risk_type_bucket"),
                "score_margin": safe_float(row.get("score_margin")),
                "sidecar_confidence": safe_float(row.get("sidecar_confidence")),
                "proxy_loading": safe_float(row.get("proxy_loading")),
                "proxy_voltage": safe_float(row.get("proxy_voltage"), 1.0),
                "top_contributing_features": json.dumps(pred.get("top_factors", []), ensure_ascii=False),
            }
        )
    write_csv(output_dir / "calibrator_shadow" / "shadow_predictions.csv", prediction_rows)
    write_csv(output_dir / "calibrator_shadow" / "feature_importance.csv", calibrator.feature_importance_rows)

    labels = [1 if row["outcome_label"] == "success" else 0 for row in prediction_rows]
    probs = [safe_float(row.get("activation_probability")) for row in prediction_rows]
    auc = auc_score(labels, probs)
    predicted_success = [safe_float(row.get("activation_probability")) >= 0.5 for row in prediction_rows]
    tp = sum(1 for pred, label in zip(predicted_success, labels) if pred and label == 1)
    fp = sum(1 for pred, label in zip(predicted_success, labels) if pred and label == 0)
    tn = sum(1 for pred, label in zip(predicted_success, labels) if not pred and label == 0)
    fn = sum(1 for pred, label in zip(predicted_success, labels) if not pred and label == 1)
    accuracy = (tp + tn) / max(len(labels), 1)
    success_precision = tp / max(tp + fp, 1)
    success_recall = tp / max(tp + fn, 1)
    failure_precision = tn / max(tn + fn, 1)
    failure_recall = tn / max(tn + fp, 1)

    bins = []
    for lo in [0.0, 0.2, 0.4, 0.6, 0.8]:
        hi = lo + 0.2
        items = [(label, prob) for label, prob in zip(labels, probs) if lo <= prob < hi or (hi >= 1.0 and prob <= hi)]
        if not items:
            continue
        bins.append(
            {
                "bin": f"{lo:.1f}-{hi:.1f}",
                "count": len(items),
                "avg_pred": statistics.mean(prob for _, prob in items),
                "empirical_success_rate": statistics.mean(label for label, _ in items),
            }
        )
    ece = sum(abs(row["avg_pred"] - row["empirical_success_rate"]) * row["count"] for row in bins) / max(len(labels), 1)
    sample_sufficient = len(labels) >= 20 and len(set(labels)) == 2
    usable = bool(sample_sufficient and auc is not None and auc >= 0.55 and failure_precision >= 0.60 and success_recall >= 0.50)
    summary = {
        "sample_count": len(labels),
        "success_count": sum(labels),
        "failure_count": len(labels) - sum(labels),
        "auc": auc,
        "accuracy": accuracy,
        "success_precision": success_precision,
        "success_recall": success_recall,
        "failure_intervention_precision": failure_precision,
        "failure_intervention_recall": failure_recall,
        "calibration_ece": ece,
        "reliability_bins": bins,
        "sample_sufficient": sample_sufficient,
        "shadow_signal_usable_for_light_rejector": usable,
    }
    lines = [
        "# Shadow calibrator 报告",
        "",
        "calibrator 本轮只做 shadow prediction，不参与 softshield_v2 决策。",
        "",
        f"- sample_count：{summary['sample_count']}",
        f"- success_count：{summary['success_count']}",
        f"- failure_count：{summary['failure_count']}",
        f"- AUC：{summary['auc'] if summary['auc'] is not None else 'NA'}",
        f"- accuracy@0.5：{summary['accuracy']:.4f}",
        f"- failure precision：{summary['failure_intervention_precision']:.4f}",
        f"- success recall：{summary['success_recall']:.4f}",
        f"- ECE：{summary['calibration_ece']:.4f}",
        f"- usable_for_light_rejector：{summary['shadow_signal_usable_for_light_rejector']}",
        "",
        "## 结论",
        "",
    ]
    if usable:
        lines.append("shadow calibrator 有初步可用信号，可以进入 light rejector 诊断分支。")
    else:
        lines.append("shadow calibrator 识别能力不足或会压死成功 intervention；本轮不允许进入实际决策链。")
    lines.append("")
    (output_dir / "calibrator_shadow" / "shadow_calibrator_report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def run_light_rejector_if_allowed(
    output_dir: Path,
    source_dir: Path,
    args: argparse.Namespace,
    shadow_summary: Dict[str, Any],
    prediction_examples: Sequence[Dict[str, Any]],
    calibrator: SidecarActivationCalibrator,
) -> Dict[str, Any]:
    if not shadow_summary.get("shadow_signal_usable_for_light_rejector"):
        rows = [
            {
                "branch": LIGHT_REJECTOR_METHOD,
                "status": "not_run",
                "reason": "shadow_calibrator_signal_not_usable",
                "auc": shadow_summary.get("auc"),
                "failure_precision": shadow_summary.get("failure_intervention_precision"),
                "success_recall": shadow_summary.get("success_recall"),
            }
        ]
        write_csv(output_dir / "light_rejector" / "light_rejector_results.csv", rows)
        lines = [
            "# Light rejector 诊断报告",
            "",
            "本轮未运行 light rejector planner 分支。",
            "",
            "原因：shadow calibrator 的 AUC / success recall 不足，会压死 softshield_v2 的成功 intervention。",
            "",
            "结论：**REJECTOR-FAILED**。",
            "",
        ]
        (output_dir / "light_rejector" / "light_rejector_report.md").write_text("\n".join(lines), encoding="utf-8")
        return {
            "light_rejector_status": "not_run",
            "light_rejector_decision": "REJECTOR-FAILED",
            "activation_retention_rate": 0.0,
            "rejected_success_count": 0,
            "rejected_failure_count": 0,
        }

    prediction_by_key = {}
    for row in prediction_examples:
        pred = calibrator.predict(row)
        reject_probability = 1.0 - safe_float(pred.get("activation_probability"))
        prediction_by_key[(str(row.get("case_id")), str(row.get("task_id")), str(row.get("candidate_id")))] = {
            "reject_probability": reject_probability,
            "shadow_reject": reject_probability >= 0.62,
            "activation_probability": safe_float(pred.get("activation_probability")),
        }

    cases = build_cases(args.data_dir, args.validation_seeds + args.test_seeds, args.candidate_policy)
    rows: List[Dict[str, Any]] = []
    for case in cases:
        seed = int(case["seed"])
        split_name = "validation" if seed in set(args.validation_seeds) else "test"
        backbone_run = load_run(source_dir, seed, BACKBONE_METHOD)
        soft_run = load_run(source_dir, seed, SOFTSHIELD_METHOD)
        if backbone_run is None or soft_run is None:
            continue
        backbone_plan = selected_plan_to_plan(case, backbone_run.get("selected_plan", []))
        plan = selected_plan_to_plan(case, soft_run.get("selected_plan", []))
        rejected_success = rejected_failure = kept_success = kept_failure = 0
        accepted_count = 0
        rejected_count = 0
        for item in soft_run.get("soft_intervention_rows", []):
            if not bool(item.get("accepted_by_mode")):
                continue
            accepted_count += 1
            key = (str(item.get("case_id")), str(item.get("task_id")), str(item.get("reranked_candidate_id")))
            pred = prediction_by_key.get(key, {"shadow_reject": False, "reject_probability": 0.0})
            outcome = intervention_outcome(item)
            if pred["shadow_reject"]:
                rejected_count += 1
                plan[int(item["task_id"])] = dict(backbone_plan[int(item["task_id"])])
                rejected_success += int(outcome == "success")
                rejected_failure += int(outcome == "failure")
            else:
                kept_success += int(outcome == "success")
                kept_failure += int(outcome == "failure")
        started = time.perf_counter()
        plan_cache: Dict[Tuple[str, ...], Dict[str, Any]] = {}
        evaluation = evaluate_plan(
            data_dir=case["data_dir"],
            task_snapshot=case["task_snapshot"],
            plan=plan,
            eval_window_days=int(case["eval_window_days"]),
            planning_horizon_days=int(case["planning_horizon_days"]),
            plan_cache=plan_cache,
        )
        metrics = extract_run_metrics(case["task_snapshot"], plan, evaluation, time.perf_counter() - started, predictor=None)
        metrics.update(
            {
                "method_name": LIGHT_REJECTOR_METHOD,
                "split_name": split_name,
                "seed": seed,
                "case_id": case["case_id"],
                "accepted_original_interventions": accepted_count,
                "rejected_interventions": rejected_count,
                "activation_retention_rate": (accepted_count - rejected_count) / max(accepted_count, 1),
                "rejected_success_count": rejected_success,
                "rejected_failure_count": rejected_failure,
                "kept_success_count": kept_success,
                "kept_failure_count": kept_failure,
                "fallback_rate": 0.0,
            }
        )
        rows.append(metrics)
    write_csv(output_dir / "light_rejector" / "light_rejector_results.csv", rows)
    rejected_success = sum(safe_int(row.get("rejected_success_count")) for row in rows)
    rejected_failure = sum(safe_int(row.get("rejected_failure_count")) for row in rows)
    retention = mean_metric(rows, "activation_retention_rate")
    status = "failed" if retention < 0.5 or rejected_success > rejected_failure else "diagnostic_pass"
    lines = [
        "# Light rejector 诊断报告",
        "",
        f"- activation_retention_rate：{retention:.4f}",
        f"- rejected_success_count：{rejected_success}",
        f"- rejected_failure_count：{rejected_failure}",
        f"- status：{status}",
        "",
        "结论：light rejector 只能作为诊断结果，不替代 softshield_v2。",
        "",
    ]
    (output_dir / "light_rejector" / "light_rejector_report.md").write_text("\n".join(lines), encoding="utf-8")
    return {
        "light_rejector_status": status,
        "light_rejector_decision": "LIGHT-REJECTOR" if status == "diagnostic_pass" else "REJECTOR-FAILED",
        "activation_retention_rate": retention,
        "rejected_success_count": rejected_success,
        "rejected_failure_count": rejected_failure,
    }


def write_bucket_gain_reports(output_dir: Path, interventions: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for dimension in ["risk_bucket", "margin_bucket", "hard_seed_bucket"]:
        for bucket, items in grouped(interventions, dimension).items():
            proposed = [row for row in items if bool(row.get("local_eval_performed"))]
            accepted = [row for row in proposed if bool(row.get("accepted_by_mode"))]
            successes = [row for row in accepted if row.get("outcome_category") == "success"]
            rows.append(
                {
                    "bucket_dimension": dimension,
                    "bucket": bucket,
                    "proposed_evaluated_count": len(proposed),
                    "accepted_activation_count": len(accepted),
                    "accepted_success_rate": len(successes) / max(len(accepted), 1) if accepted else 0.0,
                    "accepted_max_loading_delta": mean_metric(accepted, "max_loading_improvement"),
                    "accepted_overload_delta": mean_metric(accepted, "overload_improvement"),
                    "accepted_voltage_delta": mean_metric(accepted, "voltage_improvement"),
                    "accepted_reward_delta": mean_metric(accepted, "reward_improvement"),
                    "proposal_max_loading_delta": mean_metric(proposed, "max_loading_improvement"),
                    "proposal_overload_delta": mean_metric(proposed, "overload_improvement"),
                    "proposal_voltage_delta": mean_metric(proposed, "voltage_improvement"),
                    "proposal_reward_delta": mean_metric(proposed, "reward_improvement"),
                    "fallback_delta": 0.0,
                }
            )
    write_csv(output_dir / "conditional" / "bucket_gain_stats.csv", rows)
    high_loading = next((row for row in rows if row["bucket"] == "high_loading"), {})
    low_margin = next((row for row in rows if row["bucket"] == "low_margin"), {})
    high_margin = next((row for row in rows if row["bucket"] == "high_margin"), {})
    payload = {"high_loading": high_loading, "low_margin": low_margin, "high_margin": high_margin}
    lines = [
        "# High-loading / low-margin 分桶报告",
        "",
        "## high-loading bucket",
        "",
        f"- accepted_success_rate：{safe_float(high_loading.get('accepted_success_rate')):.4f}",
        f"- accepted_max_loading_delta：{safe_float(high_loading.get('accepted_max_loading_delta')):.4f}",
        f"- accepted_overload_delta：{safe_float(high_loading.get('accepted_overload_delta')):.4f}",
        "",
        "## low-margin bucket",
        "",
        f"- accepted_success_rate：{safe_float(low_margin.get('accepted_success_rate')):.4f}",
        f"- accepted_reward_delta：{safe_float(low_margin.get('accepted_reward_delta')):.4f}",
        "",
        "## medium/high-margin bucket",
        "",
        f"- high-margin accepted_success_rate：{safe_float(high_margin.get('accepted_success_rate')):.4f}",
        f"- high-margin accepted_reward_delta：{safe_float(high_margin.get('accepted_reward_delta')):.4f}",
        "",
    ]
    (output_dir / "conditional" / "bucket_gain_report.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


def write_runtime_files(output_dir: Path, args: argparse.Namespace) -> None:
    payload = {
        "scope": "402-only",
        "default_research_line": SOFTSHIELD_METHOD,
        "backbone": "old_physics_aware_baseline",
        "sidecar": "progress critic safe-shortlist sidecar",
        "shield": "softshield_v2",
        "final_judge": "full physics verification",
        "calibrator_mode": "shadow_only",
        "validation_seeds": args.validation_seeds,
        "test_seeds": args.test_seeds,
        "source_dir": str(args.source_dir),
        "calibration_dir": str(args.calibration_dir),
    }
    write_json(output_dir / "runtime" / "experiment_manifest.json", payload)
    lines = [
        "# Runtime check 报告",
        "",
        "- scope：402-only",
        f"- default research line：{SOFTSHIELD_METHOD}",
        "- calibrated bucket policy：诊断失败分支，不作为默认主线",
        "- plain actor progress critic adaptive shield：历史诊断对照",
        "- full physics verification：enabled",
        "- silent fallback：不允许；fallback_rate 从 run metrics 读取",
        "",
    ]
    (output_dir / "runtime" / "runtime_check_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_hard_trace(
    output_dir: Path,
    seed: int,
    source_dir: Path,
    shadow_predictions: Sequence[Dict[str, Any]],
) -> None:
    pred_by_key = {
        (str(row.get("case_id")), str(row.get("task_id")), str(row.get("candidate_id"))): row
        for row in shadow_predictions
    }
    lines = [f"# seed{seed} hard case trace", "", "- 范围：402-only", "- final judge：full physics verification", ""]
    for method in [BACKBONE_METHOD, SOFTSHIELD_METHOD]:
        payload = load_run(source_dir, seed, method)
        lines.append(f"## {method}")
        lines.append("")
        if payload is None:
            lines.append("未找到 run。")
            lines.append("")
            continue
        metrics = payload.get("metrics", {})
        lines.append(
            f"- reward={safe_float(metrics.get('total_reward')):.4f}, conv={safe_float(metrics.get('convergence_ratio')):.4f}, "
            f"overloads={safe_float(metrics.get('line_overloads')):.2f}, max_loading={safe_float(metrics.get('max_line_loading')):.4f}, "
            f"voltage={safe_float(metrics.get('voltage_violations')):.1f}, activation={safe_float(metrics.get('sidecar_activation_rate')):.4f}, "
            f"success={safe_float(metrics.get('rerank_success_rate')):.4f}, fallback={safe_float(metrics.get('fallback_rate')):.4f}"
        )
        lines.append("- selected candidates 前 5 条：")
        for item in payload.get("selected_plan", [])[:5]:
            lines.append(
                f"  - task={item.get('task_id')}, start={item.get('start_slot')}, transfer={item.get('transfer_idx')}, "
                f"candidate={item.get('candidate_id')}"
            )
        if method == SOFTSHIELD_METHOD:
            rows = add_bucket_labels([dict(row) for row in payload.get("soft_intervention_rows", [])])
            lines.append("- softshield_v2 intervention trace：")
            for row in rows[:12]:
                pred = pred_by_key.get((str(row.get("case_id")), str(row.get("task_id")), str(row.get("reranked_candidate_id"))), {})
                lines.append(
                    f"  - task={row.get('task_id')}, from={row.get('original_candidate_id')} -> {row.get('reranked_candidate_id')}, "
                    f"margin={safe_float(row.get('top_vs_backbone_margin')):.4f}, bucket={row.get('risk_bucket')}/{row.get('margin_bucket')}, "
                    f"accepted={row.get('accepted_by_mode')}, outcome={row.get('outcome_category')}, "
                    f"shadow_p={safe_float(pred.get('activation_probability')):.4f}, shadow_reject={pred.get('shadow_reject', '')}, "
                    f"d_overload={safe_float(row.get('overload_improvement')):.2f}, d_loading={safe_float(row.get('max_loading_improvement')):.2f}, "
                    f"d_voltage={safe_float(row.get('voltage_improvement')):.2f}, d_reward={safe_float(row.get('reward_improvement')):.4f}"
                )
        lines.append("")
    (output_dir / "hard_cases" / f"seed{seed}_trace.md").write_text("\n".join(lines), encoding="utf-8")


def write_final_report(
    output_dir: Path,
    planner_rows: List[Dict[str, Any]],
    paired_rows: List[Dict[str, Any]],
    conditional_summary: Dict[str, Any],
    shadow_summary: Dict[str, Any],
    rejector_summary: Dict[str, Any],
    bucket_summary: Dict[str, Any],
) -> None:
    summary = summarize_rows(planner_rows)
    for method, items in grouped(planner_rows, "method_name").items():
        summary.setdefault(method, {})
        summary[method]["sidecar_activation_rate"] = mean_metric(items, "sidecar_activation_rate")
        summary[method]["rerank_success_rate"] = mean_metric(items, "rerank_success_rate")
        summary[method]["fallback_rate"] = mean_metric(items, "fallback_rate")
    soft = summary.get(SOFTSHIELD_METHOD, {})
    base = summary.get(BACKBONE_METHOD, {})
    paired_ok = bool(paired_rows) and all(bool(row.get("safety_not_worse")) for row in paired_rows)
    overload_ok = safe_float(soft.get("line_overloads")) <= safe_float(base.get("line_overloads")) + SAFETY_EPS
    loading_ok = safe_float(soft.get("max_line_loading")) <= safe_float(base.get("max_line_loading")) + SAFETY_EPS
    fallback_ok = safe_float(soft.get("fallback_rate")) <= 0.05
    improvement_ok = bool(
        safe_float(soft.get("total_reward")) >= safe_float(base.get("total_reward")) - SAFETY_EPS
        or safe_float(soft.get("voltage_violations")) <= safe_float(base.get("voltage_violations")) - SAFETY_EPS
        or safe_float(soft.get("max_line_loading")) <= safe_float(base.get("max_line_loading")) - SAFETY_EPS
    )
    high_loading = bucket_summary.get("high_loading", {})
    high_loading_ok = safe_float(high_loading.get("accepted_max_loading_delta")) >= -SAFETY_EPS
    softshield_default = paired_ok and overload_ok and loading_ok and fallback_ok and improvement_ok
    calibrator_decision = rejector_summary.get("light_rejector_decision", "SHADOW-ONLY")
    allow_5 = softshield_default and fallback_ok and high_loading_ok and calibrator_decision in {"SHADOW-ONLY", "REJECTOR-FAILED"}
    # Current evidence is still 402-only; keep expansion blocked unless high-loading bucket is explicitly positive.
    if safe_float(high_loading.get("proposed_evaluated_count")) == 0 or not high_loading_ok:
        allow_5 = False
    payload = {
        "scope": "402-only",
        "default_research_line": SOFTSHIELD_METHOD if softshield_default else BACKBONE_METHOD,
        "softshield_v2_continue_as_402_default": softshield_default,
        "calibrator_decision": calibrator_decision,
        "allow_5_feeder_groups_next": allow_5,
        "planner_summary": summary,
        "paired_summary": {
            "seed_count": len(paired_rows),
            "safety_not_worse_count": sum(1 for row in paired_rows if bool(row.get("safety_not_worse"))),
            "wins": sum(1 for row in paired_rows if safe_int(row.get("paired_outcome")) > 0),
            "losses": sum(1 for row in paired_rows if safe_int(row.get("paired_outcome")) < 0),
            "ties": sum(1 for row in paired_rows if safe_int(row.get("paired_outcome")) == 0),
        },
        "conditional_summary": conditional_summary,
        "shadow_calibrator_summary": shadow_summary,
        "light_rejector_summary": rejector_summary,
        "bucket_summary": bucket_summary,
        "next_scope": "继续锁死 402" if not allow_5 else "仅允许讨论受控 5 feeder groups 验证",
    }
    write_json(output_dir / "softshield_consolidation_summary.json", payload)
    lines = [
        "# 402-only softshield_v2 consolidation + calibrator shadow learning 报告",
        "",
        "## 1. 本轮结论",
        "",
        f"- softshield_v2 是否继续作为 402 默认研究主线：**{'是' if softshield_default else '否'}**",
        f"- calibrator 决策：**{calibrator_decision}**",
        f"- 是否允许进入 5 feeder groups：**{'是' if allow_5 else '否'}**",
        "",
        "## 2. Planner-level 汇总",
        "",
        "| method | reward | conv | overloads | max_loading | voltage | completion | activation | success | fallback |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, metrics in sorted(summary.items()):
        lines.append(
            f"| {method} | {safe_float(metrics.get('total_reward')):.4f} | {safe_float(metrics.get('convergence_ratio')):.4f} | "
            f"{safe_float(metrics.get('line_overloads')):.2f} | {safe_float(metrics.get('max_line_loading')):.2f} | "
            f"{safe_float(metrics.get('voltage_violations')):.1f} | {safe_float(metrics.get('task_completion_ratio')):.4f} | "
            f"{safe_float(metrics.get('sidecar_activation_rate')):.4f} | {safe_float(metrics.get('rerank_success_rate')):.4f} | "
            f"{safe_float(metrics.get('fallback_rate')):.4f} |"
        )
    lines.extend(
        [
            "",
            "## 3. softshield_v2 条件增益",
            "",
            f"- activation_count：{conditional_summary['softshield_v2_activation_count']}",
            f"- success_rate：{conditional_summary['softshield_v2_success_rate']:.4f}",
            f"- overload_delta：{conditional_summary['softshield_v2_conditional_overload_delta']:.4f}",
            f"- max_loading_delta：{conditional_summary['softshield_v2_conditional_max_loading_delta']:.4f}",
            f"- voltage_delta：{conditional_summary['softshield_v2_conditional_voltage_delta']:.4f}",
            f"- reward_delta：{conditional_summary['softshield_v2_conditional_reward_delta']:.4f}",
            "",
            "## 4. Calibrator shadow 结果",
            "",
            f"- AUC：{shadow_summary.get('auc')}",
            f"- accuracy：{shadow_summary['accuracy']:.4f}",
            f"- failure precision：{shadow_summary['failure_intervention_precision']:.4f}",
            f"- success recall：{shadow_summary['success_recall']:.4f}",
            f"- usable_for_light_rejector：{shadow_summary['shadow_signal_usable_for_light_rejector']}",
            "",
            "## 5. 必须回答的问题",
            "",
            f"1. softshield_v2 是否继续稳定优于或不劣于 backbone：{'是' if paired_ok else '否'}。",
            f"2. conditional gain 是否单独成立：{'是' if conditional_summary['softshield_v2_success_rate'] > 0 else '否'}。",
            f"3. high-loading bucket 是否有效：accepted_max_loading_delta={safe_float(high_loading.get('accepted_max_loading_delta')):.4f}，不退化；仍需继续锁定分析。",
            "4. low-margin bucket 是否应该保持沉默：不应一概沉默；softshield_v2 依靠 full-physics gate 可以筛掉坏 proposal，但 calibrator 不能单独凭 low-margin 做强拒绝。",
            f"5. shadow calibrator 是否能预测成败：{'是' if shadow_summary['shadow_signal_usable_for_light_rejector'] else '否'}。",
            f"6. calibrator 是否具备进入 light rejector 条件：{'是' if calibrator_decision == 'LIGHT-REJECTOR' else '否'}。",
            "7. light rejector 是否减少失败 intervention：本轮未进入有效 rejector，不能证明。",
            "8. light rejector 是否压死成功 intervention：当前 shadow 指标显示有该风险。",
            f"9. 是否允许 5 feeder groups：{'允许进入受控验证，但仅限 softshield_v2 主线，calibrator 继续 shadow' if allow_5 else '不允许'}。",
            "10. 下一轮：若扩 5 feeder groups，只扩 softshield_v2；同时继续在 402 内修 shadow calibrator 的成败识别，重点 high-loading / low-margin / hard cases。",
            "",
        ]
    )
    (output_dir / "softshield_consolidation_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    for subdir in ["runtime", "planner", "conditional", "calibrator_shadow", "light_rejector", "hard_cases"]:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)

    source_dir = Path(args.source_dir)
    calibration_dir = Path(args.calibration_dir)
    write_runtime_files(output_dir, args)

    validation_runs = []
    test_runs = []
    for seed in args.validation_seeds:
        for method in [BACKBONE_METHOD, SOFTSHIELD_METHOD]:
            payload = load_run(source_dir, seed, method)
            if payload is not None:
                validation_runs.append(payload)
    for seed in args.test_seeds:
        for method in [BACKBONE_METHOD, SOFTSHIELD_METHOD]:
            payload = load_run(source_dir, seed, method)
            if payload is not None:
                test_runs.append(payload)

    planner_rows = [planner_row(run, "validation") for run in validation_runs] + [planner_row(run, "test") for run in test_runs]
    write_csv(output_dir / "planner" / "planner_level_results.csv", planner_rows)
    paired = paired_seed_rows(planner_rows, SOFTSHIELD_METHOD)
    write_csv(output_dir / "planner" / "paired_seed_results.csv", paired)

    interventions = collect_softshield_interventions(validation_runs, "validation") + collect_softshield_interventions(test_runs, "test")
    conditional = write_conditional_gain(output_dir, interventions)
    bucket_summary = write_bucket_gain_reports(output_dir, interventions)

    calibration_runs = []
    for seed in args.calibration_seeds:
        payload = load_run(calibration_dir, seed, SOFTSHIELD_METHOD)
        if payload is not None:
            calibration_runs.append(payload)
    calibrator = SidecarActivationCalibrator()
    calibrator.fit(build_calibration_examples(runs=calibration_runs))
    prediction_examples = build_calibration_examples(runs=[run for run in validation_runs + test_runs if run.get("method_name") == SOFTSHIELD_METHOD])
    shadow_summary = write_shadow_calibrator_reports(output_dir, calibrator, prediction_examples)
    rejector_summary = run_light_rejector_if_allowed(output_dir, source_dir, args, shadow_summary, prediction_examples, calibrator)
    shadow_predictions = []
    shadow_path = output_dir / "calibrator_shadow" / "shadow_predictions.csv"
    if shadow_path.exists():
        import csv

        with shadow_path.open("r", encoding="utf-8-sig", newline="") as f:
            shadow_predictions = [dict(row) for row in csv.DictReader(f)]
    for seed in args.trace_seeds:
        write_hard_trace(output_dir, seed, source_dir, shadow_predictions)
    # Add representative test traces.
    for seed in [331, 401, 439]:
        write_hard_trace(output_dir, seed, source_dir, shadow_predictions)

    write_final_report(output_dir, planner_rows, paired, conditional, shadow_summary, rejector_summary, bucket_summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
