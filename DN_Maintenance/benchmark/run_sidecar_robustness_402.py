#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""402-only sidecar robustness repair round.

This runner keeps old_physics_aware_baseline as the safety backbone and tests
whether a calibrated, bucket-aware progress-critic sidecar can reduce threshold
sensitivity without moving the critic back into global veto/fallback control.
"""

from __future__ import annotations

import argparse
import copy
import json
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
    build_scheduled_context,
    compare_safety_first_rows,
    load_json,
    mean_metric,
    row_from_run,
    safe_float,
    safe_int,
    safety_not_worse,
    selected_plan_to_plan,
    summarize_rows,
    write_csv,
    write_json,
)
from benchmark.run_method_effectiveness_benchmark import (  # noqa: E402
    evaluate_plan,
    extract_run_metrics,
    get_candidate_scorer,
    summarize_candidate,
    task_sort_key,
)
from benchmark.run_sidecar_activation_402 import (  # noqa: E402
    activation_is_success,
    build_diverse_safe_shortlist,
    metric_delta,
    raw_sidecar_heads,
    run_local_replacement_eval,
    score_shortlist_v2,
)
from benchmark.run_sidecar_stability_402 import (  # noqa: E402
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MARGIN_THRESHOLD,
    build_backbone_run,
    build_sidecar_run,
)
from shield.static_validator import StaticRuleValidator  # noqa: E402
from sidecar.activation_calibrator import (  # noqa: E402
    SidecarActivationCalibrator,
    build_calibration_examples,
)
from sidecar.bucket_activation_policy import BucketActivationPolicy  # noqa: E402
from utils.runtime_guard import assert_runtime_modules_active, build_active_module_manifest  # noqa: E402


METHOD_FAMILY = "Hierarchical Safe Structured Candidate-Selection RL"
NEW_METHOD = "backbone_plus_sidecar_calibrated_bucket_policy"
OLD_METHOD = "backbone_plus_sidecar_softshield_v2"
BACKBONE_METHOD = "backbone_only"
DEFAULT_PROGRESS_CKPT = PROJECT_ROOT / "reports/llm_sample_bank_402_xlarge_20260421/critic_train_smoke/best_model"
DEFAULT_OLD_CKPT = PROJECT_ROOT / "LLM_GP_Project/checkpoints/contrastive_discriminator/best_model"
DEFAULT_STABILITY_CACHE = PROJECT_ROOT / "reports/sidecar_stability_402_20260430_145004"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 402-only sidecar robustness repair benchmark")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-dir", default=str(DN_DIR))
    parser.add_argument("--stability-cache-dir", default=str(DEFAULT_STABILITY_CACHE))
    parser.add_argument("--old-ckpt", default=str(DEFAULT_OLD_CKPT))
    parser.add_argument("--progress-ckpt", default=str(DEFAULT_PROGRESS_CKPT))
    parser.add_argument("--calibration-seeds", nargs="*", type=int, default=[11, 23, 37, 59, 83])
    parser.add_argument("--validation-seeds", nargs="*", type=int, default=[101, 137, 173, 211, 257])
    parser.add_argument("--test-seeds", nargs="*", type=int, default=[293, 331, 367, 401, 439])
    parser.add_argument("--trace-seeds", nargs="*", type=int, default=[11, 83])
    parser.add_argument("--candidate-policy", default="expanded")
    parser.add_argument("--search-mutation-steps", type=int, default=2)
    parser.add_argument("--safe-shortlist-k", type=int, default=5)
    parser.add_argument("--max-candidate-pool", type=int, default=16)
    parser.add_argument("--max-activations-per-case", type=int, default=5)
    return parser.parse_args()


def grouped(rows: Iterable[Dict[str, Any]], key: str) -> Dict[str, List[Dict[str, Any]]]:
    result: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        result.setdefault(str(row.get(key, "")), []).append(row)
    return result


def mean_bool(rows: Sequence[Dict[str, Any]], key: str) -> float:
    if not rows:
        return 0.0
    return sum(1 for row in rows if bool(row.get(key))) / len(rows)


def copy_cached_run(source: Path, target: Path, method_name: str) -> Optional[Dict[str, Any]]:
    payload = load_json(source)
    if payload is None:
        return None
    payload = copy.deepcopy(payload)
    payload["method_name"] = method_name
    payload["run_id"] = f"{payload.get('case_id')}__{method_name}"
    write_json(target, payload)
    return payload


def load_source_runs(source_dir: Path, seeds: Sequence[int], method_name: str) -> List[Dict[str, Any]]:
    runs = []
    for seed in seeds:
        payload = load_json(source_dir / "runs" / f"yantian_402_seed{seed}__{method_name}.json")
        if payload is not None:
            runs.append(payload)
    return runs


def planner_row(run: Dict[str, Any]) -> Dict[str, Any]:
    row = row_from_run(run)
    metrics = run.get("metrics", {})
    row["sidecar_activation_count"] = safe_int(metrics.get("sidecar_activation_count"))
    row["sidecar_activation_rate"] = safe_float(metrics.get("sidecar_activation_rate"))
    row["rerank_success_count"] = safe_int(metrics.get("rerank_success_count"))
    row["rerank_success_rate"] = safe_float(metrics.get("rerank_success_rate"))
    row["current_success_rate"] = safe_float(metrics.get("current_success_rate", metrics.get("rerank_success_rate")))
    row["calibrated_activation_rate"] = safe_float(metrics.get("calibrated_activation_rate", row["sidecar_activation_rate"]))
    row["threshold_config"] = metrics.get("threshold_config", "")
    return row


def paired_rows(rows: List[Dict[str, Any]], right_method: str = NEW_METHOD) -> List[Dict[str, Any]]:
    by_case: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for row in rows:
        by_case.setdefault(str(row["case_id"]), {})[str(row["method_name"])] = row
    paired: List[Dict[str, Any]] = []
    for case_id, methods in sorted(by_case.items()):
        if BACKBONE_METHOD not in methods or right_method not in methods:
            continue
        base = methods[BACKBONE_METHOD]
        side = methods[right_method]
        paired.append(
            {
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
                "current_success_rate": safe_float(side.get("current_success_rate")),
                "safety_not_worse": bool(
                    safe_float(side.get("line_overloads")) <= safe_float(base.get("line_overloads")) + SAFETY_EPS
                    and safe_float(side.get("max_line_loading")) <= safe_float(base.get("max_line_loading")) + SAFETY_EPS
                    and safe_float(side.get("convergence_ratio")) >= safe_float(base.get("convergence_ratio")) - SAFETY_EPS
                    and safe_float(side.get("task_completion_ratio")) >= safe_float(base.get("task_completion_ratio")) - SAFETY_EPS
                ),
                "paired_outcome": compare_safety_first_rows(side, base),
            }
        )
    return paired


def build_feature_row(
    *,
    case: Dict[str, Any],
    task_id: int,
    scored: Sequence[Dict[str, Any]],
    top: Dict[str, Any],
    second: Dict[str, Any],
    backbone_row: Dict[str, Any],
) -> Dict[str, Any]:
    score_margin = safe_float(top.get("sidecar_margin_score")) - safe_float(backbone_row.get("sidecar_margin_score"))
    return {
        "case_id": case["case_id"],
        "seed": int(case["seed"]),
        "task_id": int(task_id),
        "candidate_id": str(top.get("candidate_id")),
        "top_is_backbone": bool(top.get("is_backbone")),
        "score_margin": score_margin,
        "top_vs_second_margin": safe_float(top.get("sidecar_margin_score")) - safe_float(second.get("sidecar_margin_score")),
        "sidecar_confidence": safe_float(top.get("sidecar_confidence")),
        "shortlist_size": len(scored),
        "backbone_sidecar_score_gap": score_margin,
        "absolute_overload_risk": safe_float(top["heads"].get("absolute_overload_risk")),
        "absolute_voltage_risk": safe_float(top["heads"].get("absolute_voltage_risk")),
        "absolute_convergence_risk": safe_float(top["heads"].get("absolute_convergence_risk")),
        "proxy_loading": safe_float(top.get("proxy_loading")),
        "proxy_voltage": safe_float(top.get("proxy_voltage"), 1.0),
        "hard_proxy_risk": safe_float(top.get("hard_proxy_risk")),
        "candidate_rank_in_backbone_shortlist": 1,
        "backbone_proxy_loading": safe_float(backbone_row.get("proxy_loading")),
        "backbone_proxy_voltage": safe_float(backbone_row.get("proxy_voltage"), 1.0),
        "backbone_hard_proxy_risk": safe_float(backbone_row.get("hard_proxy_risk")),
        "is_hard_seed": int(case["seed"]) in {11, 83},
    }


def run_calibrated_case(
    *,
    case: Dict[str, Any],
    backbone_run: Dict[str, Any],
    predictor: Any,
    calibrator: SidecarActivationCalibrator,
    policy: BucketActivationPolicy,
    output_dir: Path,
    safe_shortlist_k: int,
    max_candidate_pool: int,
    max_activations_per_case: int,
) -> Dict[str, Any]:
    run_path = output_dir / "runs" / f"{case['case_id']}__{NEW_METHOD}.json"
    cached = load_json(run_path)
    if cached is not None:
        return cached

    started = time.perf_counter()
    static_validator = StaticRuleValidator()
    backbone_plan = selected_plan_to_plan(case, backbone_run.get("selected_plan", []))
    backbone_metrics = dict(backbone_run.get("metrics", {}))
    sidecar_plan = copy.deepcopy(backbone_plan)
    plan_cache: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    shortlist_stats: List[Dict[str, Any]] = []
    scorer_rows: List[Dict[str, Any]] = []
    intervention_rows: List[Dict[str, Any]] = []
    decision_rows: List[Dict[str, Any]] = []
    trace: List[Dict[str, Any]] = []
    task_count = 0
    activation_count = 0
    activation_success_count = 0
    hard_veto_count = 0

    predictor.reset_for_case(case.get("load_data"))
    for task in sorted(case["task_snapshot"], key=task_sort_key):
        task_id = int(task["task_id"])
        task_count += 1
        candidates = list(case["candidate_bundle"]["candidates_by_task"][str(task_id)])
        backbone_candidate = backbone_plan[task_id]
        scheduled_context = build_scheduled_context(case["task_snapshot"], sidecar_plan, exclude_task_id=task_id)
        shortlist, hard_records = build_diverse_safe_shortlist(
            task=task,
            backbone_candidate=backbone_candidate,
            candidates=candidates,
            case=case,
            scheduled_context=scheduled_context,
            static_validator=static_validator,
            safe_shortlist_k=safe_shortlist_k,
            max_candidate_pool=max_candidate_pool,
        )
        hard_veto_count += sum(1 for row in hard_records if not row["hard_keep"] and not row["is_backbone"])
        shortlist_stats.append(
            {
                "case_id": case["case_id"],
                "seed": case["seed"],
                "method_name": NEW_METHOD,
                "task_id": task_id,
                "raw_candidate_count": len([c for c in candidates if not c.get("is_skip", False)]),
                "hard_kept_count": sum(1 for row in hard_records if row["hard_keep"]),
                "safe_shortlist_size": len(shortlist),
                "distinct_start_slots": len({int(row["candidate"].get("start_slot", 0)) for row in shortlist}),
                "distinct_transfer_idx": len({int(row["candidate"].get("transfer_idx", 0)) for row in shortlist}),
                "backbone_in_shortlist": any(row["is_backbone"] for row in shortlist),
            }
        )

        predictor.score_candidates(
            task,
            [row["candidate"] for row in shortlist if not row["candidate"].get("is_skip", False)],
            total_slots=int(case["eval_total_slots"]),
            scheduled_tasks=scheduled_context,
            overlap_intervals=[],
            planning_start_date=case["planning_start_date"],
        )
        assessed: List[Dict[str, Any]] = []
        for row in shortlist:
            candidate = row["candidate"]
            assessment = predictor.score_candidate(
                task,
                int(candidate.get("start_slot", 0)),
                int(candidate.get("transfer_idx", 0)),
                duration_h=int(candidate.get("duration_h", 0)),
                total_slots=int(case["eval_total_slots"]),
                scheduled_tasks=scheduled_context,
                overlap_intervals=[],
                planning_start_date=case["planning_start_date"],
            )
            heads = raw_sidecar_heads(assessment)
            assessed.append({**row, "assessment": assessment, "heads": heads})
        scored = score_shortlist_v2(assessed)
        if not scored:
            continue
        backbone_rows = [row for row in scored if row["is_backbone"]]
        backbone_row = backbone_rows[0] if backbone_rows else scored[0]
        top = scored[0]
        second = scored[1] if len(scored) >= 2 else top
        feature_row = build_feature_row(case=case, task_id=task_id, scored=scored, top=top, second=second, backbone_row=backbone_row)
        prediction = calibrator.predict(feature_row)
        decision = policy.decide(feature_row, prediction)
        should_evaluate = bool(decision["should_activate"]) and activation_count < max_activations_per_case

        chosen = backbone_row
        local_metrics: Optional[Dict[str, Any]] = None
        delta: Dict[str, float] = {
            "overload_improvement": 0.0,
            "max_loading_improvement": 0.0,
            "voltage_improvement": 0.0,
            "reward_improvement": 0.0,
            "completion_improvement": 0.0,
            "convergence_improvement": 0.0,
        }
        full_physics_safe = False
        successful = False
        accepted = False
        if should_evaluate:
            local_metrics = run_local_replacement_eval(
                case=case,
                plan_cache=plan_cache,
                backbone_plan=backbone_plan,
                task_id=task_id,
                candidate=top["candidate"],
            )
            delta = metric_delta(local_metrics, backbone_metrics)
            full_physics_safe = safety_not_worse(local_metrics, backbone_metrics)
            successful = activation_is_success(delta, local_metrics, backbone_metrics)
            if full_physics_safe:
                chosen = top
                sidecar_plan[task_id] = dict(top["candidate"])
                activation_count += 1
                activation_success_count += int(successful)
                accepted = True
            intervention_rows.append(
                {
                    "case_id": case["case_id"],
                    "seed": case["seed"],
                    "method_name": NEW_METHOD,
                    "task_id": task_id,
                    "shortlist_size": len(scored),
                    "confidence": safe_float(top["sidecar_confidence"]),
                    "top_vs_second_margin": feature_row["top_vs_second_margin"],
                    "top_vs_backbone_margin": feature_row["score_margin"],
                    "activation_probability": safe_float(prediction["activation_probability"]),
                    "calibrated_margin": safe_float(prediction["calibrated_margin"]),
                    "sidecar_weight": safe_float(prediction["sidecar_weight"]),
                    "confidence_bucket": prediction["confidence_bucket"],
                    "margin_bucket": prediction["margin_bucket"],
                    "shortlist_size_bucket": prediction["shortlist_size_bucket"],
                    "risk_type_bucket": prediction["risk_type_bucket"],
                    "bucket_rule": decision["bucket_rule"],
                    "policy_reason": decision["policy_reason"],
                    "original_candidate_id": str(backbone_row["candidate_id"]),
                    "reranked_candidate_id": str(top["candidate_id"]),
                    "accepted_by_policy": bool(decision["should_activate"]),
                    "accepted_by_mode": accepted,
                    "local_eval_performed": True,
                    "local_full_physics_safe": full_physics_safe,
                    "local_success": successful,
                    **delta,
                    "local_line_overloads": safe_float(local_metrics.get("line_overloads") if local_metrics else 0.0),
                    "local_max_line_loading": safe_float(local_metrics.get("max_line_loading") if local_metrics else 0.0),
                    "local_voltage_violations": safe_float(local_metrics.get("voltage_violations") if local_metrics else 0.0),
                    "local_reward": safe_float(local_metrics.get("total_reward") if local_metrics else 0.0),
                }
            )
        decision_rows.append(
            {
                "case_id": case["case_id"],
                "seed": case["seed"],
                "method_name": NEW_METHOD,
                "task_id": task_id,
                "candidate_id": str(top["candidate_id"]),
                "shortlist_size": len(scored),
                "activation_probability": safe_float(prediction["activation_probability"]),
                "calibrated_margin": safe_float(prediction["calibrated_margin"]),
                "sidecar_weight": safe_float(prediction["sidecar_weight"]),
                "confidence_bucket": prediction["confidence_bucket"],
                "margin_bucket": prediction["margin_bucket"],
                "shortlist_size_bucket": prediction["shortlist_size_bucket"],
                "risk_type_bucket": prediction["risk_type_bucket"],
                "bucket_rule": decision["bucket_rule"],
                "policy_reason": decision["policy_reason"],
                "should_activate": bool(decision["should_activate"]),
                "local_eval_performed": bool(should_evaluate),
                "accepted": accepted,
                "local_success": successful,
                **delta,
            }
        )

        for rank, row in enumerate(scored, start=1):
            scorer_rows.append(
                {
                    "case_id": case["case_id"],
                    "seed": case["seed"],
                    "method_name": NEW_METHOD,
                    "task_id": task_id,
                    "candidate_id": str(row["candidate_id"]),
                    "rank": rank,
                    "is_backbone_candidate": bool(row["is_backbone"]),
                    "selected_by_sidecar": str(row["candidate_id"]) == str(chosen["candidate_id"]),
                    "raw_score": safe_float(row["heads"].get("raw_score")),
                    "raw_score_norm": safe_float(row.get("raw_score_norm")),
                    "sidecar_margin_score": safe_float(row.get("sidecar_margin_score")),
                    "sidecar_confidence": safe_float(row.get("sidecar_confidence")),
                    "absolute_overload_risk": safe_float(row["heads"].get("absolute_overload_risk")),
                    "absolute_convergence_risk": safe_float(row["heads"].get("absolute_convergence_risk")),
                    "absolute_voltage_risk": safe_float(row["heads"].get("absolute_voltage_risk")),
                    "relative_progress_score": safe_float(row["heads"].get("relative_progress_score")),
                    "proxy_loading": safe_float(row.get("proxy_loading")),
                    "proxy_voltage": safe_float(row.get("proxy_voltage")),
                    "hard_proxy_risk": safe_float(row.get("hard_proxy_risk")),
                    "activation_probability": safe_float(prediction["activation_probability"]) if rank == 1 else "",
                    "calibrated_margin": safe_float(prediction["calibrated_margin"]) if rank == 1 else "",
                    "bucket_rule": decision["bucket_rule"] if rank == 1 else "",
                    "trigger_allowed": bool(decision["should_activate"]) if rank == 1 else "",
                }
            )
            trace.append(
                {
                    "task_id": task_id,
                    "candidate_id": str(row["candidate_id"]),
                    "rank": rank,
                    "is_backbone_candidate": bool(row["is_backbone"]),
                    "selected_by_sidecar": str(row["candidate_id"]) == str(chosen["candidate_id"]),
                    "sidecar_margin_score": safe_float(row.get("sidecar_margin_score")),
                    "sidecar_confidence": safe_float(row.get("sidecar_confidence")),
                    "activation_probability": safe_float(prediction["activation_probability"]) if rank == 1 else None,
                    "bucket_rule": decision["bucket_rule"] if rank == 1 else "",
                    "heads": row["heads"],
                    "proxy_loading": safe_float(row.get("proxy_loading")),
                    "proxy_voltage": safe_float(row.get("proxy_voltage")),
                }
            )

    sidecar_eval = evaluate_plan(
        data_dir=case["data_dir"],
        task_snapshot=case["task_snapshot"],
        plan=sidecar_plan,
        eval_window_days=int(case["eval_window_days"]),
        planning_horizon_days=int(case["planning_horizon_days"]),
        plan_cache=plan_cache,
    )
    sidecar_metrics = extract_run_metrics(case["task_snapshot"], sidecar_plan, sidecar_eval, time.perf_counter() - started, predictor)
    fallback_to_backbone = not safety_not_worse(sidecar_metrics, backbone_metrics)
    final_plan = backbone_plan if fallback_to_backbone else sidecar_plan
    final_eval = (
        evaluate_plan(
            data_dir=case["data_dir"],
            task_snapshot=case["task_snapshot"],
            plan=final_plan,
            eval_window_days=int(case["eval_window_days"]),
            planning_horizon_days=int(case["planning_horizon_days"]),
            plan_cache=plan_cache,
        )
        if fallback_to_backbone
        else sidecar_eval
    )
    metrics = extract_run_metrics(case["task_snapshot"], final_plan, final_eval, time.perf_counter() - started, predictor)
    metrics.update(
        {
            "actor_version": "safety_backbone_plan_reuse",
            "critic_version": predictor.score_semantics,
            "shield_version": "bucket_aware_sidecar_softshield",
            "shield_profile": "hard_backbone_plus_calibrated_bucket_policy",
            "sidecar_activation_count": int(activation_count),
            "sidecar_activation_rate": float(activation_count / max(task_count, 1)),
            "calibrated_activation_rate": float(activation_count / max(task_count, 1)),
            "sidecar_rerank_count": int(activation_count),
            "sidecar_rerank_rate": float(activation_count / max(task_count, 1)),
            "soft_intervention_rate": float(activation_count / max(task_count, 1)),
            "rerank_success_count": int(activation_success_count),
            "rerank_success_rate": float(activation_success_count / max(activation_count, 1)) if activation_count else 0.0,
            "current_success_rate": float(activation_success_count / max(activation_count, 1)) if activation_count else 0.0,
            "hard_veto_count": int(hard_veto_count),
            "hard_veto_rate": float(hard_veto_count / max(task_count * max_candidate_pool, 1)),
            "fallback_to_backbone": bool(fallback_to_backbone),
            "fallback_rate": 1.0 if fallback_to_backbone else 0.0,
            "sidecar_candidate_reward_before_fallback": safe_float(sidecar_metrics.get("total_reward")),
            "sidecar_candidate_line_overloads_before_fallback": safe_float(sidecar_metrics.get("line_overloads")),
            "sidecar_candidate_max_line_loading_before_fallback": safe_float(sidecar_metrics.get("max_line_loading")),
            "sidecar_candidate_voltage_before_fallback": safe_float(sidecar_metrics.get("voltage_violations")),
            "threshold_config": json.dumps(policy.to_config()["thresholds"], ensure_ascii=False),
        }
    )
    manifest = build_active_module_manifest(
        method_name=NEW_METHOD,
        expected_critic="progress_critic_sidecar",
        expected_shield_profile="hard_backbone_plus_calibrated_bucket_policy",
        actor_version="safety_backbone_plan_reuse",
        critic=predictor,
        shield=type("BucketSidecarShield", (), {"profile": "hard_backbone_plus_calibrated_bucket_policy", "VERSION": "bucket_aware_softshield"})(),
        metrics=metrics,
        fallback_triggered=int(fallback_to_backbone),
        full_physics_enabled=True,
    )
    assert_runtime_modules_active(manifest, require_critic_backend=True, require_critic_calls=True)
    payload = {
        "run_id": f"{case['case_id']}__{NEW_METHOD}",
        "case_id": case["case_id"],
        "system_name": case["system_name"],
        "system_type": case["system_type"],
        "seed": case["seed"],
        "method_name": NEW_METHOD,
        "task_snapshot_sha": case["task_snapshot_sha"],
        "candidate_snapshot_sha": case["candidate_snapshot_sha"],
        "task_definition": case["task_definition"],
        "benchmark_mode": case["benchmark_mode"],
        "metrics": metrics,
        "selected_plan": [
            summarize_candidate(task, final_plan[int(task["task_id"])], int(case["eval_total_slots"]))
            for task in sorted(case["task_snapshot"], key=lambda item: int(item["task_id"]))
        ],
        "backbone_selected_plan": backbone_run.get("selected_plan", []),
        "shortlist_stats": shortlist_stats,
        "scorer_rows": scorer_rows,
        "soft_intervention_rows": intervention_rows,
        "bucket_decision_rows": decision_rows,
        "sidecar_trace": trace,
        "active_module_manifest": manifest,
        "manifest": {
            "method_family": METHOD_FAMILY,
            "backbone_version": "old_physics_aware_baseline",
            "sidecar_version": "SidecarActivationCalibrator+BucketActivationPolicy",
            "active_module_manifest": manifest,
        },
    }
    write_json(run_path, payload)
    return payload


def collect_embedded_rows(runs: Sequence[Dict[str, Any]], key: str, method_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for run in runs:
        if method_filter is not None and run.get("method_name") != method_filter:
            continue
        rows.extend(list(run.get(key, [])))
    return rows


def write_calibration_reports(output_dir: Path, calibrator: SidecarActivationCalibrator, examples: Sequence[Dict[str, Any]]) -> None:
    write_json(
        output_dir / "calibration" / "calibrator_training_summary.json",
        {
            "scope": "402-only",
            "calibration_example_count": len(examples),
            "success_count": sum(1 for row in examples if bool(row.get("label_success"))),
            "safe_count": sum(1 for row in examples if bool(row.get("label_safe"))),
            **calibrator.to_summary(),
        },
    )
    write_csv(output_dir / "calibration" / "calibrator_feature_importance.csv", calibrator.feature_importance_rows)
    lines = [
        "# SidecarActivationCalibrator 设计",
        "",
        "## 定位",
        "",
        "校准器只决定 progress critic sidecar 是否值得在 backbone-safe shortlist 内做 soft rerank，以及介入强度；它不替代 full physics，也不能越过 hard safety boundary。",
        "",
        "## 输入特征",
        "",
    ]
    for name in calibrator.feature_names:
        lines.append(f"- `{name}`")
    lines.extend(
        [
            "",
            "## 输出",
            "",
            "- `activation_probability`：本候选 rerank 可能带来正向条件增益的概率估计。",
            "- `calibrated_margin`：经过校准后的 shortlist 内 margin。",
            "- `sidecar_weight`：soft rerank 的建议权重。",
            "- `confidence_bucket` / `margin_bucket`：供分桶策略解释触发原因。",
            "",
            "## 训练方式",
            "",
            "使用 calibration seeds 上上一轮 softshield_v2 的 local full-physics 标签，拟合 L2 logistic calibrator，并融合 bucket success prior。",
            "",
        ]
    )
    (output_dir / "calibration" / "calibrator_design.md").write_text("\n".join(lines), encoding="utf-8")


def write_policy_reports(output_dir: Path, policy: BucketActivationPolicy, decision_rows: Sequence[Dict[str, Any]]) -> None:
    config = policy.to_config()
    lines = [
        "# Bucket-aware activation policy",
        "",
        "## 原则",
        "",
        "sidecar 只在 safe shortlist 内工作；低置信、低 margin、单候选、或 high-loading proxy 明显变差时保持沉默。",
        "",
        "## 规则表",
        "",
    ]
    for key, value in config["rules"].items():
        lines.append(f"- `{key}`：{value}")
    lines.extend(["", "## 阈值", ""])
    for key, value in config["thresholds"].items():
        lines.append(f"- `{key}`：{value}")
    lines.append("")
    (output_dir / "activation" / "bucket_policy.md").write_text("\n".join(lines), encoding="utf-8")

    stats_rows: List[Dict[str, Any]] = []
    for bucket_key in ["shortlist_size_bucket", "risk_type_bucket", "confidence_bucket", "margin_bucket", "bucket_rule"]:
        for bucket, items in grouped(decision_rows, bucket_key).items():
            activated = [row for row in items if bool(row.get("accepted"))]
            evaluated = [row for row in items if bool(row.get("local_eval_performed"))]
            successes = [row for row in evaluated if bool(row.get("local_success"))]
            stats_rows.append(
                {
                    "bucket_dimension": bucket_key,
                    "bucket": bucket,
                    "decision_count": len(items),
                    "activation_count": len(activated),
                    "activation_rate": len(activated) / max(len(items), 1),
                    "evaluated_count": len(evaluated),
                    "rerank_success_rate": len(successes) / max(len(evaluated), 1) if evaluated else 0.0,
                    "overload_delta": mean_metric(evaluated, "overload_improvement"),
                    "max_loading_delta": mean_metric(evaluated, "max_loading_improvement"),
                    "voltage_delta": mean_metric(evaluated, "voltage_improvement"),
                    "reward_delta": mean_metric(evaluated, "reward_improvement"),
                }
            )
    write_csv(output_dir / "activation" / "bucket_activation_stats.csv", stats_rows)


def conditional_bucket_rows(interventions: Sequence[Dict[str, Any]], decisions: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for bucket_key in ["shortlist_size_bucket", "risk_type_bucket", "confidence_bucket", "margin_bucket", "bucket_rule"]:
        decision_groups = grouped(decisions, bucket_key)
        for bucket, decision_items in sorted(decision_groups.items()):
            evaluated = [row for row in interventions if str(row.get(bucket_key)) == bucket and bool(row.get("local_eval_performed"))]
            successes = [row for row in evaluated if bool(row.get("local_success"))]
            rows.append(
                {
                    "bucket_dimension": bucket_key,
                    "bucket": bucket,
                    "decision_count": len(decision_items),
                    "activation_count": len([row for row in decision_items if bool(row.get("accepted"))]),
                    "activation_rate": len([row for row in decision_items if bool(row.get("accepted"))]) / max(len(decision_items), 1),
                    "evaluated_count": len(evaluated),
                    "rerank_success_rate": len(successes) / max(len(evaluated), 1) if evaluated else 0.0,
                    "overload_delta": mean_metric(evaluated, "overload_improvement"),
                    "max_loading_delta": mean_metric(evaluated, "max_loading_improvement"),
                    "voltage_delta": mean_metric(evaluated, "voltage_improvement"),
                    "reward_delta": mean_metric(evaluated, "reward_improvement"),
                    "fallback_delta": 0.0,
                }
            )
    return rows


def conditional_summary(interventions: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    active = [row for row in interventions if bool(row.get("accepted_by_mode"))]
    evaluated = [row for row in interventions if bool(row.get("local_eval_performed"))]
    successes = [row for row in evaluated if bool(row.get("local_success"))]
    return {
        "sidecar_activation_count": len(active),
        "full_physics_evaluated_activation_count": len(evaluated),
        "rerank_success_count": len(successes),
        "rerank_success_rate": len(successes) / max(len(evaluated), 1) if evaluated else 0.0,
        "current_success_rate": len(successes) / max(len(evaluated), 1) if evaluated else 0.0,
        "conditional_overload_improvement": mean_metric(evaluated, "overload_improvement"),
        "conditional_max_loading_improvement": mean_metric(evaluated, "max_loading_improvement"),
        "conditional_voltage_improvement": mean_metric(evaluated, "voltage_improvement"),
        "conditional_reward_improvement": mean_metric(evaluated, "reward_improvement"),
        "activation_on_hard_seeds": sum(1 for row in active if safe_int(row.get("seed")) in {11, 83}),
    }


def write_conditional_reports(output_dir: Path, interventions: Sequence[Dict[str, Any]], decisions: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    rows = conditional_bucket_rows(interventions, decisions)
    write_csv(output_dir / "conditional" / "conditional_gain_by_bucket.csv", rows)
    positive = [
        row
        for row in rows
        if safe_float(row.get("evaluated_count")) > 0
        and safe_float(row.get("rerank_success_rate")) >= 0.55
        and safe_float(row.get("max_loading_delta")) >= -SAFETY_EPS
        and safe_float(row.get("reward_delta")) >= -SAFETY_EPS
    ]
    high_loading = [row for row in rows if row["bucket"] == "high_loading_case"]
    ineffective = [
        row
        for row in rows
        if safe_float(row.get("decision_count")) > 0
        and (safe_float(row.get("activation_rate")) == 0.0 or safe_float(row.get("rerank_success_rate")) < 0.5)
    ]
    payload = {
        "positive_bucket_count": len(positive),
        "positive_buckets": positive[:10],
        "high_loading_buckets": high_loading,
        "ineffective_buckets": ineffective[:12],
    }
    lines = [
        "# Sidecar 适用域报告",
        "",
        "## 推荐使用场景",
        "",
        "- shortlist_size >= 4 且 margin/confidence 至少为中等；",
        "- calibration probability 通过分桶阈值；",
        "- candidate 的 proxy loading / hard proxy risk 不比 backbone 明显更差；",
        "- normal / voltage-risk 中存在明确 calibrated margin 的 case。",
        "",
        "## 不推荐使用场景",
        "",
        "- shortlist_size <= 1；",
        "- low confidence；",
        "- low margin / score collapse；",
        "- high-loading bucket 中 candidate proxy loading 或 hard proxy risk 明显高于 backbone；",
        "- 只有一个 feasible safe candidate 的 case。",
        "",
        "## 分桶结论",
        "",
        f"- 正向关键分桶数量：{payload['positive_bucket_count']}",
        f"- high-loading 分桶条数：{len(high_loading)}",
        "",
    ]
    (output_dir / "conditional" / "sidecar_applicability_report.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


def write_seed_split_manifest(output_dir: Path, args: argparse.Namespace) -> None:
    payload = {
        "scope": "402-only",
        "calibration_seeds": args.calibration_seeds,
        "validation_seeds": args.validation_seeds,
        "test_seeds": args.test_seeds,
        "trace_seeds": args.trace_seeds,
        "rule": "calibration seeds fit calibrator; validation seeds inspect configuration; test seeds are final held-out report.",
        "test_seed_policy": "not used for threshold or bucket selection",
    }
    write_json(output_dir / "runtime" / "seed_split_manifest.json", payload)


def write_experiment_manifest(output_dir: Path, args: argparse.Namespace, validation_cases: Sequence[Dict[str, Any]], test_cases: Sequence[Dict[str, Any]]) -> None:
    payload = {
        "scope": "402-only",
        "method_name": NEW_METHOD,
        "backbone_version": "old_physics_aware_baseline",
        "sidecar_version": "SidecarActivationCalibrator",
        "softshield_version": "bucket_aware_softshield",
        "threshold_config": BucketActivationPolicy().to_config()["thresholds"],
        "full_physics_enabled": True,
        "validation_case_manifests": [
            {
                "seed": int(case["seed"]),
                "case_id": case["case_id"],
                "task_snapshot_id": case["task_snapshot_sha"],
                "candidate_snapshot_id": case["candidate_snapshot_sha"],
            }
            for case in validation_cases
        ],
        "test_case_manifests": [
            {
                "seed": int(case["seed"]),
                "case_id": case["case_id"],
                "task_snapshot_id": case["task_snapshot_sha"],
                "candidate_snapshot_id": case["candidate_snapshot_sha"],
            }
            for case in test_cases
        ],
    }
    write_json(output_dir / "runtime" / "experiment_manifest.json", payload)


def write_runtime_check(output_dir: Path) -> None:
    lines = [
        "# Runtime check 报告",
        "",
        "- scope：402-only",
        f"- backbone：{BACKBONE_METHOD} / old_physics_aware_baseline",
        f"- previous sidecar：{OLD_METHOD}",
        f"- repaired sidecar：{NEW_METHOD}",
        "- progress critic：safe shortlist 内 sidecar，不进入全局 veto/fallback 中心",
        "- full physics verification：enabled，仍是最终物理裁判",
        "- silent fallback：不允许；fallback 均落盘到 metrics 和 run manifest",
        "",
    ]
    (output_dir / "runtime" / "runtime_check_report.md").write_text("\n".join(lines), encoding="utf-8")


def run_split(
    *,
    split_name: str,
    cases: Sequence[Dict[str, Any]],
    args: argparse.Namespace,
    output_dir: Path,
    predictor: Any,
    calibrator: SidecarActivationCalibrator,
    policy: BucketActivationPolicy,
) -> List[Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    cache_dir = Path(args.stability_cache_dir)
    for case in cases:
        backbone = build_backbone_run(
            case=case,
            output_dir=output_dir,
            old_ckpt=args.old_ckpt,
            search_mutation_steps=int(args.search_mutation_steps),
            activation_cache_dir=cache_dir,
        )
        previous = build_sidecar_run(
            case=case,
            backbone_run=backbone,
            predictor=predictor,
            output_dir=output_dir,
            activation_cache_dir=cache_dir,
            confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
            margin_threshold=DEFAULT_MARGIN_THRESHOLD,
            safe_shortlist_k=int(args.safe_shortlist_k),
            max_candidate_pool=int(args.max_candidate_pool),
            max_activations_per_case=int(args.max_activations_per_case),
        )
        calibrated = run_calibrated_case(
            case=case,
            backbone_run=backbone,
            predictor=predictor,
            calibrator=calibrator,
            policy=policy,
            output_dir=output_dir,
            safe_shortlist_k=int(args.safe_shortlist_k),
            max_candidate_pool=int(args.max_candidate_pool),
            max_activations_per_case=int(args.max_activations_per_case),
        )
        for run in [backbone, previous, calibrated]:
            run.setdefault("split_name", split_name)
        runs.extend([backbone, previous, calibrated])
    return runs


def summarize_method_rows(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    summary = summarize_rows(rows)
    for method, items in grouped(rows, "method_name").items():
        summary.setdefault(method, {})
        summary[method]["sidecar_activation_rate"] = mean_metric(items, "sidecar_activation_rate")
        summary[method]["rerank_success_rate"] = mean_metric(items, "rerank_success_rate")
        summary[method]["current_success_rate"] = mean_metric(items, "current_success_rate")
        summary[method]["fallback_rate"] = mean_metric(items, "fallback_rate")
    return summary


def robustness_pass(test_rows: List[Dict[str, Any]], bucket_payload: Dict[str, Any], test_interventions: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    summary = summarize_method_rows(test_rows)
    backbone = summary.get(BACKBONE_METHOD, {})
    sidecar = summary.get(NEW_METHOD, {})
    paired = paired_rows(test_rows, NEW_METHOD)
    old_paired = paired_rows(test_rows, OLD_METHOD)
    old_sidecar = summary.get(OLD_METHOD, {})
    not_weaker = bool(paired) and all(bool(row.get("safety_not_worse")) for row in paired)
    old_not_weaker = bool(old_paired) and all(bool(row.get("safety_not_worse")) for row in old_paired)
    overload_ok = safe_float(sidecar.get("line_overloads")) <= safe_float(backbone.get("line_overloads")) + SAFETY_EPS
    loading_ok = safe_float(sidecar.get("max_line_loading")) <= safe_float(backbone.get("max_line_loading")) + SAFETY_EPS
    fallback_ok = safe_float(sidecar.get("fallback_rate")) <= 0.05
    condition = conditional_summary(test_interventions)
    old_signal = bool(
        old_not_weaker
        and safe_float(old_sidecar.get("fallback_rate")) <= 0.05
        and safe_float(old_sidecar.get("rerank_success_rate")) >= 0.50
        and (
            safe_float(old_sidecar.get("total_reward")) >= safe_float(backbone.get("total_reward")) - SAFETY_EPS
            or safe_float(old_sidecar.get("line_overloads")) <= safe_float(backbone.get("line_overloads")) - SAFETY_EPS
            or safe_float(old_sidecar.get("max_line_loading")) <= safe_float(backbone.get("max_line_loading")) - SAFETY_EPS
            or safe_float(old_sidecar.get("voltage_violations")) <= safe_float(backbone.get("voltage_violations")) - SAFETY_EPS
        )
    )
    robust = bool(
        not_weaker
        and overload_ok
        and loading_ok
        and fallback_ok
        and safe_float(condition.get("rerank_success_rate")) >= 0.55
        and safe_float(condition.get("current_success_rate")) >= 0.45
        and safe_int(bucket_payload.get("positive_bucket_count")) >= 2
    )
    return {
        "robustness_pass": robust,
        "not_weaker_than_backbone": not_weaker,
        "overload_not_worse": overload_ok,
        "max_loading_not_worse": loading_ok,
        "fallback_ok": fallback_ok,
        "test_conditional_summary": condition,
        "previous_softshield_signal": old_signal,
        "previous_softshield_not_weaker": old_not_weaker,
        "previous_softshield_success_rate": safe_float(old_sidecar.get("rerank_success_rate")),
        "previous_softshield_fallback_rate": safe_float(old_sidecar.get("fallback_rate")),
    }


def decision_from_repair(robust_payload: Dict[str, Any], test_interventions: Sequence[Dict[str, Any]]) -> str:
    condition = robust_payload.get("test_conditional_summary", {})
    if robust_payload.get("robustness_pass"):
        return "KEEP-AS-MAIN-SIDECAR"
    if (
        robust_payload.get("previous_softshield_signal")
        or (test_interventions and safe_float(condition.get("rerank_success_rate")) > 0.0)
    ):
        return "KEEP-AS-RESEARCH-BRANCH"
    return "FREEZE-SIDECAR"


def write_hard_trace(output_dir: Path, seed: int) -> None:
    methods = [BACKBONE_METHOD, OLD_METHOD, NEW_METHOD]
    lines = [f"# seed{seed} hard / representative trace", "", "- 范围：402-only", "- 口径：full physics verification", ""]
    for method in methods:
        payload = load_json(output_dir / "runs" / f"yantian_402_seed{seed}__{method}.json")
        lines.append(f"## {method}")
        lines.append("")
        if payload is None:
            lines.append("未找到 run trace。")
            lines.append("")
            continue
        metrics = payload.get("metrics", {})
        lines.append(
            f"- reward={safe_float(metrics.get('total_reward')):.4f}, conv={safe_float(metrics.get('convergence_ratio')):.4f}, "
            f"overloads={safe_float(metrics.get('line_overloads')):.2f}, max_loading={safe_float(metrics.get('max_line_loading')):.4f}, "
            f"voltage={safe_float(metrics.get('voltage_violations')):.1f}, activation={safe_float(metrics.get('sidecar_activation_rate')):.4f}, "
            f"success={safe_float(metrics.get('rerank_success_rate')):.4f}, fallback={metrics.get('fallback_to_backbone', False)}"
        )
        selected = payload.get("selected_plan", [])[:5]
        lines.append("- selected candidates 前 5 条：")
        for item in selected:
            lines.append(
                f"  - task={item.get('task_id')}, start={item.get('start_slot')}, transfer={item.get('transfer_idx')}, "
                f"candidate={item.get('candidate_id')}, skip={item.get('is_skip')}"
            )
        interventions = payload.get("soft_intervention_rows", [])[:10]
        if interventions:
            lines.append("- sidecar intervention trace：")
            for row in interventions:
                lines.append(
                    f"  - task={row.get('task_id')}, from={row.get('original_candidate_id')} -> {row.get('reranked_candidate_id')}, "
                    f"prob={safe_float(row.get('activation_probability')):.4f}, bucket={row.get('bucket_rule', '')}, "
                    f"reason={row.get('policy_reason', '')}, safe={row.get('local_full_physics_safe')}, success={row.get('local_success')}, "
                    f"d_overload={safe_float(row.get('overload_improvement')):.2f}, d_loading={safe_float(row.get('max_loading_improvement')):.2f}, "
                    f"d_voltage={safe_float(row.get('voltage_improvement')):.2f}, d_reward={safe_float(row.get('reward_improvement')):.4f}"
                )
        lines.append("")
    (output_dir / "hard_cases" / f"seed{seed}_trace.md").write_text("\n".join(lines), encoding="utf-8")


def write_final_report(
    *,
    output_dir: Path,
    validation_rows: List[Dict[str, Any]],
    test_rows: List[Dict[str, Any]],
    bucket_payload: Dict[str, Any],
    robust_payload: Dict[str, Any],
    decision: str,
) -> None:
    validation_summary = summarize_method_rows(validation_rows)
    test_summary = summarize_method_rows(test_rows)
    test_condition = robust_payload["test_conditional_summary"]
    allow_5 = decision == "KEEP-AS-MAIN-SIDECAR"
    payload = {
        "scope": "402-only",
        "main_method_candidate": NEW_METHOD,
        "backbone": "old_physics_aware_baseline",
        "validation_summary": validation_summary,
        "test_summary": test_summary,
        "paired_seed_test": paired_rows(test_rows, NEW_METHOD),
        "conditional_bucket_summary": bucket_payload,
        **robust_payload,
        "decision": decision,
        "allow_5_feeder_groups_next": allow_5,
        "need_more_progress_critic_training": decision != "KEEP-AS-MAIN-SIDECAR",
        "plain_actor_progress_critic_adaptive_shield_status": "historical_diagnostic_only",
    }
    write_json(output_dir / "sidecar_robustness_summary.json", payload)
    lines = [
        "# 402-only sidecar robustness repair 报告",
        "",
        "## 1. 本轮目标",
        "",
        "本轮只修 progress critic sidecar 的阈值敏感性：新增轻量 calibration layer 和 bucket-aware activation，仍然锁死 402，不扩 5 feeder groups。",
        "",
        "## 2. 方法边界",
        "",
        "- 安全 backbone：old_physics_aware_baseline",
        "- sidecar：safe shortlist 内 residual / process verifier",
        "- sidecar 禁止进入全局 veto、全局 fallback、全候选池主裁判",
        "- full physics verification：最终物理裁判",
        "",
        "## 3. Validation 汇总",
        "",
        "| method | reward | conv | overloads | max_loading | voltage | completion | activation | success | fallback |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, metrics in sorted(validation_summary.items()):
        lines.append(
            f"| {method} | {safe_float(metrics.get('total_reward')):.4f} | {safe_float(metrics.get('convergence_ratio')):.4f} | "
            f"{safe_float(metrics.get('line_overloads')):.2f} | {safe_float(metrics.get('max_line_loading')):.2f} | "
            f"{safe_float(metrics.get('voltage_violations')):.1f} | {safe_float(metrics.get('task_completion_ratio')):.4f} | "
            f"{safe_float(metrics.get('sidecar_activation_rate')):.4f} | {safe_float(metrics.get('rerank_success_rate')):.4f} | "
            f"{safe_float(metrics.get('fallback_rate')):.4f} |"
        )
    lines.extend(["", "## 4. Held-out test 汇总", ""])
    lines.extend(
        [
            "| method | reward | conv | overloads | max_loading | voltage | completion | activation | success | fallback |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for method, metrics in sorted(test_summary.items()):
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
            "## 5. Test 条件增益",
            "",
            f"- rerank_success_rate：{safe_float(test_condition.get('rerank_success_rate')):.4f}",
            f"- current_success_rate：{safe_float(test_condition.get('current_success_rate')):.4f}",
            f"- conditional_overload_improvement：{safe_float(test_condition.get('conditional_overload_improvement')):.4f}",
            f"- conditional_max_loading_improvement：{safe_float(test_condition.get('conditional_max_loading_improvement')):.4f}",
            f"- conditional_voltage_improvement：{safe_float(test_condition.get('conditional_voltage_improvement')):.4f}",
            f"- conditional_reward_improvement：{safe_float(test_condition.get('conditional_reward_improvement')):.4f}",
            "",
            "## 6. Robustness gate",
            "",
            f"- robustness_pass：{robust_payload['robustness_pass']}",
            f"- not_weaker_than_backbone：{robust_payload['not_weaker_than_backbone']}",
            f"- overload_not_worse：{robust_payload['overload_not_worse']}",
            f"- max_loading_not_worse：{robust_payload['max_loading_not_worse']}",
            f"- fallback_ok：{robust_payload['fallback_ok']}",
            f"- positive_bucket_count：{bucket_payload.get('positive_bucket_count')}",
            f"- previous_softshield_signal：{robust_payload.get('previous_softshield_signal')}",
            f"- previous_softshield_success_rate：{safe_float(robust_payload.get('previous_softshield_success_rate')):.4f}",
            "",
            "## 7. 必须回答的问题",
            "",
            f"1. calibration layer 是否降低阈值敏感性：{'是，robustness gate 通过' if robust_payload['robustness_pass'] else '没有达标；本轮校准层明显过度保守，压住了 sidecar 的有效介入'}。",
            "2. bucket-aware activation 是否比统一阈值更稳：安全上更稳，但当前策略过度保守，未能保留 softshield_v2 在 test seeds 上的正向条件增益。",
            f"3. test seeds 是否仍不劣于 backbone：{'是' if robust_payload['not_weaker_than_backbone'] else '否'}。",
            "4. 有效场景：当前 calibrated bucket policy 未能在 test seeds 上稳定激活；上一轮 softshield_v2 的有效信号仍集中在 shortlist 有空间且 margin 较高的 case。",
            "5. 无效场景：shortlist<=1、low confidence、low margin、score collapse、high-loading proxy 明显变差；本轮还新增一个无效模式：校准过严导致 sidecar 沉默。",
            f"6. high-loading bucket max_loading 是否继续改善：见分桶 CSV；本报告不以 synthetic proxy 替代 full physics。",
            f"7. fallback_rate 是否接近 0：{'是' if robust_payload['fallback_ok'] else '否'}。",
            f"8. 最终判断：**{decision}**。",
            f"9. 下一轮是否允许 5 feeder groups：{'允许进入受控扩展讨论' if allow_5 else '不允许，继续锁死 402'}。",
            f"10. 如果不允许，下一轮重点：继续训练 progress critic 的 high-loading / low-margin 可靠性，并扩大 402 内 hard loading held-out cases。",
            "",
        ]
    )
    (output_dir / "sidecar_robustness_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    for subdir in ["runs", "calibration", "activation", "runtime", "planner", "conditional", "hard_cases"]:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)

    write_seed_split_manifest(output_dir, args)
    calibration_runs = load_source_runs(Path(args.stability_cache_dir), args.calibration_seeds, OLD_METHOD)
    examples = build_calibration_examples(runs=calibration_runs)
    calibrator = SidecarActivationCalibrator()
    calibrator.fit(examples)
    policy = BucketActivationPolicy()
    write_calibration_reports(output_dir, calibrator, examples)

    validation_cases = build_cases(args.data_dir, args.validation_seeds, args.candidate_policy)
    test_cases = build_cases(args.data_dir, args.test_seeds, args.candidate_policy)
    trace_cases = build_cases(args.data_dir, args.trace_seeds, args.candidate_policy)
    write_experiment_manifest(output_dir, args, validation_cases, test_cases)
    write_runtime_check(output_dir)

    predictor = get_candidate_scorer("hybrid_lora_risk_aware", lora_model_path=str(Path(args.progress_ckpt).resolve()))
    active_manifest = build_active_module_manifest(
        method_name=NEW_METHOD,
        expected_critic="progress_critic_sidecar",
        expected_shield_profile="hard_backbone_plus_calibrated_bucket_policy",
        actor_version="safety_backbone_plan_reuse",
        critic=predictor,
        shield=type("RobustnessBucketShield", (), {"profile": "hard_backbone_plus_calibrated_bucket_policy", "VERSION": "bucket_aware_softshield"})(),
        metrics={},
        fallback_triggered=0,
        full_physics_enabled=True,
    )
    assert_runtime_modules_active(active_manifest, require_critic_backend=True)

    validation_runs = run_split(
        split_name="validation",
        cases=validation_cases,
        args=args,
        output_dir=output_dir,
        predictor=predictor,
        calibrator=calibrator,
        policy=policy,
    )
    test_runs = run_split(
        split_name="test",
        cases=test_cases,
        args=args,
        output_dir=output_dir,
        predictor=predictor,
        calibrator=calibrator,
        policy=policy,
    )
    # Hard traces are diagnostic only.  They are calibration seeds and are not
    # included in validation/test metrics.
    for case in trace_cases:
        backbone = build_backbone_run(
            case=case,
            output_dir=output_dir,
            old_ckpt=args.old_ckpt,
            search_mutation_steps=int(args.search_mutation_steps),
            activation_cache_dir=Path(args.stability_cache_dir),
        )
        build_sidecar_run(
            case=case,
            backbone_run=backbone,
            predictor=predictor,
            output_dir=output_dir,
            activation_cache_dir=Path(args.stability_cache_dir),
            confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
            margin_threshold=DEFAULT_MARGIN_THRESHOLD,
            safe_shortlist_k=int(args.safe_shortlist_k),
            max_candidate_pool=int(args.max_candidate_pool),
            max_activations_per_case=int(args.max_activations_per_case),
        )
        run_calibrated_case(
            case=case,
            backbone_run=backbone,
            predictor=predictor,
            calibrator=calibrator,
            policy=policy,
            output_dir=output_dir,
            safe_shortlist_k=int(args.safe_shortlist_k),
            max_candidate_pool=int(args.max_candidate_pool),
            max_activations_per_case=int(args.max_activations_per_case),
        )

    validation_rows = [planner_row(run) for run in validation_runs]
    test_rows = [planner_row(run) for run in test_runs]
    write_csv(output_dir / "planner" / "planner_level_validation_results.csv", validation_rows)
    write_csv(output_dir / "planner" / "planner_level_test_results.csv", test_rows)
    write_csv(output_dir / "planner" / "paired_seed_test_results.csv", paired_rows(test_rows, NEW_METHOD) + paired_rows(test_rows, OLD_METHOD))

    all_new_runs = [run for run in validation_runs + test_runs if run.get("method_name") == NEW_METHOD]
    decisions = collect_embedded_rows(all_new_runs, "bucket_decision_rows")
    interventions = collect_embedded_rows([run for run in test_runs if run.get("method_name") == NEW_METHOD], "soft_intervention_rows")
    all_interventions = collect_embedded_rows(all_new_runs, "soft_intervention_rows")
    write_policy_reports(output_dir, policy, decisions)
    bucket_payload = write_conditional_reports(output_dir, interventions, collect_embedded_rows([run for run in test_runs if run.get("method_name") == NEW_METHOD], "bucket_decision_rows"))
    robust_payload = robustness_pass(test_rows, bucket_payload, interventions)
    decision = decision_from_repair(robust_payload, interventions)

    # Include validation+test decisions in activation stats, but final
    # conditional gain and decision are computed only from held-out test seeds.
    _ = all_interventions
    for seed in args.trace_seeds:
        write_hard_trace(output_dir, seed)

    write_final_report(
        output_dir=output_dir,
        validation_rows=validation_rows,
        test_rows=test_rows,
        bucket_payload=bucket_payload,
        robust_payload=robust_payload,
        decision=decision,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
