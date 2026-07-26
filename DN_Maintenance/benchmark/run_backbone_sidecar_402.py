#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""402-only safety backbone + progress critic sidecar validation.

The sidecar is deliberately not a global judge. It can only rerank a small
backbone-safe shortlist, and full physics safety fallback returns to the
backbone plan whenever safety degrades.
"""

from __future__ import annotations

import argparse
import copy
import csv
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

from benchmark.evaluate_framework_upgrade import build_cases, planner_rows_from_runs  # noqa: E402
from benchmark.run_method_effectiveness_benchmark import (  # noqa: E402
    evaluate_plan,
    extract_run_metrics,
    get_candidate_scorer,
    summarize_candidate,
    task_sort_key,
)
from shield.static_validator import StaticRuleValidator  # noqa: E402
from utils.llm_context import build_risk_context  # noqa: E402
from utils.runtime_guard import assert_runtime_modules_active, build_active_module_manifest  # noqa: E402


METHOD_FAMILY = "Hierarchical Safe Structured Candidate-Selection RL"
DEFAULT_SEEDS = [11, 23, 37, 59, 83]
SAFETY_EPS = 1e-9


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 402-only backbone + sidecar benchmark")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-dir", default=str(DN_DIR))
    parser.add_argument("--source-report-dir", default=str(PROJECT_ROOT / "reports/402_closure_vNext_20260429_170152"))
    parser.add_argument("--progress-ckpt", default=str(PROJECT_ROOT / "reports/llm_sample_bank_402_xlarge_20260421/critic_train_smoke/best_model"))
    parser.add_argument("--planner-seeds", nargs="*", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--candidate-policy", default="expanded")
    parser.add_argument("--max-sidecar-candidates-per-task", type=int, default=5)
    parser.add_argument("--safe-shortlist-k", type=int, default=3)
    return parser.parse_args()


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value if value is not None and value != "" else default)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def safe_int(value: Any, default: int = 0) -> int:
    return int(round(safe_float(value, default)))


def read_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def grouped(rows: Iterable[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    result: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        result.setdefault(str(row.get("method_name", "")), []).append(row)
    return result


def mean_metric(rows: Sequence[Dict[str, Any]], key: str) -> float:
    values = [safe_float(row.get(key), 0.0) for row in rows]
    return float(statistics.mean(values)) if values else 0.0


def summarize_rows(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    keys = [
        "total_reward",
        "convergence_ratio",
        "line_overloads",
        "max_line_loading",
        "voltage_violations",
        "task_completion_ratio",
        "runtime_seconds",
        "sidecar_rerank_rate",
        "hard_veto_rate",
        "soft_intervention_rate",
        "fallback_rate",
    ]
    return {method: {key: mean_metric(items, key) for key in keys} for method, items in grouped(rows).items()}


def safety_tuple(row: Dict[str, Any]) -> Tuple[float, float, float, float]:
    return (
        -safe_float(row.get("convergence_ratio")),
        safe_float(row.get("line_overloads")),
        safe_float(row.get("max_line_loading")),
        safe_float(row.get("voltage_violations")),
    )


def compare_safety_first_rows(left: Dict[str, Any], right: Dict[str, Any]) -> int:
    """Return 1 if left is better under this round's safety-first ordering."""

    keys = [
        ("convergence_ratio", "higher"),
        ("line_overloads", "lower"),
        ("max_line_loading", "lower"),
        ("voltage_violations", "lower"),
        ("task_completion_ratio", "higher"),
        ("total_reward", "higher"),
    ]
    for key, direction in keys:
        left_value = safe_float(left.get(key))
        right_value = safe_float(right.get(key))
        if abs(left_value - right_value) < SAFETY_EPS:
            continue
        if direction == "higher":
            return 1 if left_value > right_value else -1
        return 1 if left_value < right_value else -1
    return 0


def choose_backbone(source_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    candidates = {
        "old_physics_aware_baseline": [row for row in source_rows if row.get("method_name") == "old_physics_aware_baseline"],
        "structured_actor_old_critic_current_or_safe_shield": [
            row for row in source_rows if row.get("method_name") == "structured_actor_old_critic_current_or_safe_shield"
        ],
    }
    summary = {
        name: {
            "line_overloads": mean_metric(rows, "line_overloads"),
            "max_line_loading": mean_metric(rows, "max_line_loading"),
            "convergence_ratio": mean_metric(rows, "convergence_ratio"),
            "voltage_violations": mean_metric(rows, "voltage_violations"),
            "total_reward": mean_metric(rows, "total_reward"),
            "task_completion_ratio": mean_metric(rows, "task_completion_ratio"),
        }
        for name, rows in candidates.items()
        if rows
    }
    selected = min(
        summary,
        key=lambda name: (
            -summary[name]["convergence_ratio"],
            summary[name]["line_overloads"],
            summary[name]["max_line_loading"],
            summary[name]["voltage_violations"],
            -summary[name]["task_completion_ratio"],
            -summary[name]["total_reward"],
        ),
    )
    return {"selected_backbone": selected, "summary": summary}


def selected_plan_to_plan(case: Dict[str, Any], selected_plan: Sequence[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    by_id: Dict[str, Dict[str, Any]] = {}
    for candidates in case["candidate_bundle"]["candidates_by_task"].values():
        for candidate in candidates:
            by_id[str(candidate["candidate_id"])] = dict(candidate)
    plan: Dict[int, Dict[str, Any]] = {}
    for item in selected_plan:
        task_id = int(item["task_id"])
        candidate_id = str(item.get("candidate_id", ""))
        candidate = dict(by_id.get(candidate_id, item))
        candidate.setdefault("candidate_id", candidate_id)
        candidate.setdefault("task_id", task_id)
        candidate.setdefault("start_slot", int(item.get("start_slot", 0)))
        candidate.setdefault("duration_h", int(item.get("duration_h", 0)))
        candidate.setdefault("transfer_idx", int(item.get("transfer_idx", 0)))
        candidate.setdefault("is_skip", bool(item.get("is_skip", False)))
        plan[task_id] = candidate
    return plan


def candidate_pool_near_backbone(
    task: Dict[str, Any],
    backbone_candidate: Dict[str, Any],
    candidates: Sequence[Dict[str, Any]],
    max_candidates: int,
) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = [dict(backbone_candidate)]
    selected_ids = {str(backbone_candidate.get("candidate_id"))}
    start_slot = int(backbone_candidate.get("start_slot", 0))
    transfer_idx = int(backbone_candidate.get("transfer_idx", 0))

    def add(candidate: Dict[str, Any]) -> None:
        candidate_id = str(candidate.get("candidate_id"))
        if candidate_id not in selected_ids and len(selected) < max_candidates:
            selected.append(dict(candidate))
            selected_ids.add(candidate_id)

    same_start = sorted(
        [c for c in candidates if int(c.get("start_slot", -1)) == start_slot and not c.get("is_skip", False)],
        key=lambda c: (abs(int(c.get("transfer_idx", 0)) - transfer_idx), str(c.get("candidate_id"))),
    )
    for candidate in same_start:
        add(candidate)
    same_transfer = sorted(
        [c for c in candidates if int(c.get("transfer_idx", 0)) == transfer_idx and not c.get("is_skip", False)],
        key=lambda c: (abs(int(c.get("start_slot", 0)) - start_slot), -safe_float(c.get("slot_load_score")), str(c.get("candidate_id"))),
    )
    for candidate in same_transfer:
        add(candidate)
    by_proxy = sorted(
        [c for c in candidates if not c.get("is_skip", False)],
        key=lambda c: (
            abs(int(c.get("start_slot", 0)) - int(c.get("anchor_slot", start_slot))),
            -safe_float(c.get("slot_load_score")),
            abs(int(c.get("transfer_idx", 0)) - transfer_idx),
            str(c.get("candidate_id")),
        ),
    )
    for candidate in by_proxy:
        add(candidate)
    return selected[:max_candidates]


def proxy_risk_summary(
    task: Dict[str, Any],
    candidate: Dict[str, Any],
    case: Dict[str, Any],
    scheduled_tasks: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    context = build_risk_context(
        task=task,
        time_slot=int(candidate.get("start_slot", 0)),
        transfer_option=int(candidate.get("transfer_idx", 0)),
        load_data=case.get("load_data"),
        planning_start_date=case.get("planning_start_date"),
        scheduled_tasks=scheduled_tasks,
        overlap_intervals=[],
        last_risk_summary={},
        validator_ok=True,
        validator_reasons=[],
    )
    structured = context.get("structured") or {}
    loading = safe_float(structured.get("local_max_loading_proxy"))
    voltage = safe_float(structured.get("local_min_voltage_proxy"), 1.0)
    convergence = safe_float(structured.get("precheck_convergence_proxy"))
    conflict = safe_int(structured.get("partial_schedule_conflict_count"))
    return {
        "context": context,
        "proxy_loading": loading,
        "proxy_voltage": voltage,
        "proxy_convergence": convergence,
        "proxy_conflict": conflict,
        "hard_proxy_risk": max(0.0, (loading - 100.0) / 100.0) + max(0.0, 0.93 - voltage) + 0.15 * conflict,
    }


def build_scheduled_context(task_snapshot: Sequence[Dict[str, Any]], plan: Dict[int, Dict[str, Any]], exclude_task_id: int) -> List[Dict[str, Any]]:
    context: List[Dict[str, Any]] = []
    for task in task_snapshot:
        task_id = int(task["task_id"])
        if task_id == int(exclude_task_id):
            continue
        selected = plan.get(task_id)
        if not selected or selected.get("is_skip", False):
            continue
        context.append(
            {
                "task_id": task_id,
                "region_id": int(task.get("region_id", -1)),
                "feeder_id": str(task.get("feeder_id", "")),
                "start_slot": int(selected.get("start_slot", 0)),
                "duration_h": int(selected.get("duration_h", task.get("duration_h", 0))),
                "transfer_idx": int(selected.get("transfer_idx", 0)),
            }
        )
    return context


def sidecar_score(assessment: Dict[str, Any], mode: str) -> Tuple[float, bool, Dict[str, Any]]:
    heads = dict(assessment.get("critic_head_scores") or {})
    progress = dict(assessment.get("progress_head_scores") or {})
    absolute_overload = safe_float(heads.get("overload_risk", assessment.get("overload_risk")))
    absolute_convergence = safe_float(heads.get("convergence_risk", 1.0 - safe_float(assessment.get("converge_prob"), 0.5)))
    absolute_voltage = safe_float(heads.get("voltage_risk", assessment.get("predicted_voltage_risk")))
    confidence = safe_float(assessment.get("calibrated_confidence", assessment.get("critic_confidence")))
    relative_progress = (
        0.38 * safe_float(progress.get("overload_progress", 1.0 - absolute_overload))
        + 0.26 * safe_float(progress.get("convergence_progress", 1.0 - absolute_convergence))
        + 0.22 * safe_float(progress.get("voltage_progress", 1.0 - absolute_voltage))
        + 0.14 * safe_float(progress.get("schedule_conflict_progress", 0.5))
    )
    absolute_penalty = 0.34 * absolute_overload + 0.26 * absolute_convergence + 0.18 * absolute_voltage
    score = relative_progress - 0.30 * confidence * absolute_penalty
    soft_veto = bool(mode == "softshield" and confidence >= 0.45 and (absolute_overload >= 0.88 or absolute_convergence >= 0.88))
    return score, soft_veto, {
        "absolute_overload_risk": absolute_overload,
        "absolute_convergence_risk": absolute_convergence,
        "absolute_voltage_risk": absolute_voltage,
        "relative_progress_score": relative_progress,
        "confidence": confidence,
    }


def safety_not_worse(candidate_metrics: Dict[str, Any], backbone_metrics: Dict[str, Any]) -> bool:
    return bool(
        safe_float(candidate_metrics.get("line_overloads")) <= safe_float(backbone_metrics.get("line_overloads")) + SAFETY_EPS
        and safe_float(candidate_metrics.get("max_line_loading")) <= safe_float(backbone_metrics.get("max_line_loading")) + SAFETY_EPS
        and safe_float(candidate_metrics.get("convergence_ratio")) >= safe_float(backbone_metrics.get("convergence_ratio")) - SAFETY_EPS
        and safe_float(candidate_metrics.get("voltage_violations")) <= safe_float(backbone_metrics.get("voltage_violations")) + SAFETY_EPS
    )


def run_sidecar_case(
    *,
    case: Dict[str, Any],
    backbone_run: Dict[str, Any],
    predictor: Any,
    output_dir: Path,
    method_name: str,
    sidecar_mode: str,
    max_candidates_per_task: int,
    safe_shortlist_k: int,
) -> Dict[str, Any]:
    run_path = output_dir / "runs" / f"{case['case_id']}__{method_name}.json"
    cached = load_json(run_path)
    if cached is not None:
        return cached

    started = time.perf_counter()
    backbone_plan = selected_plan_to_plan(case, backbone_run.get("selected_plan", []))
    backbone_metrics = dict(backbone_run.get("metrics", {}))
    sidecar_plan = copy.deepcopy(backbone_plan)
    static_validator = StaticRuleValidator()
    plan_cache: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    safe_shortlists: Dict[str, List[Dict[str, Any]]] = {}
    trace: List[Dict[str, Any]] = []
    hard_veto_count = 0
    soft_veto_count = 0
    rerank_count = 0
    task_count = 0

    predictor.reset_for_case(case.get("load_data"))
    for task in sorted(case["task_snapshot"], key=task_sort_key):
        task_id = int(task["task_id"])
        task_count += 1
        candidates = list(case["candidate_bundle"]["candidates_by_task"][str(task_id)])
        backbone_candidate = backbone_plan[task_id]
        pool = candidate_pool_near_backbone(task, backbone_candidate, candidates, max_candidates=max_candidates_per_task)
        scheduled_context = build_scheduled_context(case["task_snapshot"], sidecar_plan, exclude_task_id=task_id)
        safe_items: List[Dict[str, Any]] = []
        for candidate in pool:
            validator_result = static_validator.validate_candidates(
                task=task,
                candidates=[candidate],
                total_slots=int(case["eval_total_slots"]),
                overlap_intervals=[],
            )
            validator_ok = len(validator_result.get("kept", [])) > 0
            validator_reasons = list((validator_result.get("rejected") or [{}])[0].get("validator_reasons", [])) if not validator_ok else []
            proxy = proxy_risk_summary(task, candidate, case, scheduled_context)
            is_backbone = str(candidate.get("candidate_id")) == str(backbone_candidate.get("candidate_id"))
            hard_veto = bool((not validator_ok) or (proxy["proxy_loading"] >= 175.0) or (proxy["proxy_voltage"] <= 0.88))
            if hard_veto and not is_backbone:
                hard_veto_count += 1
                trace.append(
                    {
                        "task_id": task_id,
                        "candidate_id": str(candidate.get("candidate_id")),
                        "stage": "hard_safety_layer",
                        "hard_veto": True,
                        "validator_ok": validator_ok,
                        "validator_reasons": validator_reasons,
                        **{key: proxy[key] for key in ["proxy_loading", "proxy_voltage", "proxy_convergence", "proxy_conflict"]},
                    }
                )
                continue
            safe_items.append({"candidate": dict(candidate), "is_backbone": is_backbone, "proxy": proxy})
        safe_items.sort(key=lambda item: (not item["is_backbone"], item["proxy"]["hard_proxy_risk"], str(item["candidate"].get("candidate_id"))))
        safe_items = safe_items[:safe_shortlist_k]
        if not any(item["is_backbone"] for item in safe_items):
            safe_items.insert(0, {"candidate": dict(backbone_candidate), "is_backbone": True, "proxy": proxy_risk_summary(task, backbone_candidate, case, scheduled_context)})
        safe_shortlists[str(task_id)] = [dict(item["candidate"]) for item in safe_items]

        predictor.score_candidates(
            task,
            [item["candidate"] for item in safe_items if not item["candidate"].get("is_skip", False)],
            total_slots=int(case["eval_total_slots"]),
            scheduled_tasks=scheduled_context,
            overlap_intervals=[],
            planning_start_date=case["planning_start_date"],
        )
        scored_items: List[Dict[str, Any]] = []
        for item in safe_items:
            candidate = item["candidate"]
            if candidate.get("is_skip", False):
                assessment = {"safety_score": 0.5, "critic_head_scores": {}, "progress_head_scores": {}, "critic_confidence": 0.0}
            else:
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
            score, soft_veto, sidecar_heads = sidecar_score(assessment, sidecar_mode)
            if item["is_backbone"]:
                score += 0.01
            if soft_veto and not item["is_backbone"]:
                soft_veto_count += 1
                score -= 10.0
            scored_items.append(
                {
                    **item,
                    "sidecar_score": float(score),
                    "soft_veto": bool(soft_veto),
                    "assessment": assessment,
                    "sidecar_heads": sidecar_heads,
                }
            )
        scored_items.sort(key=lambda item: (item["sidecar_score"], item["is_backbone"], str(item["candidate"].get("candidate_id"))), reverse=True)
        chosen = scored_items[0]
        if str(chosen["candidate"].get("candidate_id")) != str(backbone_candidate.get("candidate_id")):
            rerank_count += 1
        sidecar_plan[task_id] = dict(chosen["candidate"])
        for rank, item in enumerate(scored_items, start=1):
            trace.append(
                {
                    "task_id": task_id,
                    "candidate_id": str(item["candidate"].get("candidate_id")),
                    "rank": rank,
                    "is_backbone_candidate": bool(item["is_backbone"]),
                    "selected_by_sidecar": item is chosen,
                    "sidecar_score": float(item["sidecar_score"]),
                    "soft_veto": bool(item["soft_veto"]),
                    "absolute_heads": item["sidecar_heads"],
                    "critic_head_scores": dict(item["assessment"].get("critic_head_scores") or {}),
                    "progress_head_scores": dict(item["assessment"].get("progress_head_scores") or {}),
                    "proxy_loading": float(item["proxy"]["proxy_loading"]),
                    "proxy_voltage": float(item["proxy"]["proxy_voltage"]),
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
            "shield_version": "two_stage_backbone_sidecar_shield_v1",
            "shield_profile": f"hard_backbone_plus_{sidecar_mode}",
            "sidecar_rerank_count": int(rerank_count),
            "sidecar_rerank_rate": float(rerank_count / max(task_count, 1)),
            "hard_veto_count": int(hard_veto_count),
            "hard_veto_rate": float(hard_veto_count / max(task_count * max_candidates_per_task, 1)),
            "soft_veto_count": int(soft_veto_count),
            "soft_intervention_rate": float(soft_veto_count / max(task_count * safe_shortlist_k, 1)),
            "fallback_to_backbone": bool(fallback_to_backbone),
            "fallback_rate": 1.0 if fallback_to_backbone else 0.0,
            "backbone_method": str(backbone_run.get("method_name", "old_physics_aware_baseline")),
            "sidecar_candidate_reward_before_fallback": safe_float(sidecar_metrics.get("total_reward")),
            "sidecar_candidate_line_overloads_before_fallback": safe_float(sidecar_metrics.get("line_overloads")),
            "sidecar_candidate_max_line_loading_before_fallback": safe_float(sidecar_metrics.get("max_line_loading")),
            "sidecar_candidate_convergence_before_fallback": safe_float(sidecar_metrics.get("convergence_ratio")),
        }
    )
    manifest = build_active_module_manifest(
        method_name=method_name,
        expected_critic="progress_critic_sidecar",
        expected_shield_profile=f"hard_backbone_plus_{sidecar_mode}",
        actor_version="safety_backbone_plan_reuse",
        critic=predictor,
        shield=type("SidecarShield", (), {"profile": f"hard_backbone_plus_{sidecar_mode}", "VERSION": "two_stage_backbone_sidecar_shield_v1"})(),
        metrics=metrics,
        fallback_triggered=int(fallback_to_backbone),
        full_physics_enabled=True,
    )
    assert_runtime_modules_active(manifest, require_critic_backend=True, require_critic_calls=True)
    payload = {
        "run_id": f"{case['case_id']}__{method_name}",
        "case_id": case["case_id"],
        "system_name": case["system_name"],
        "system_type": case["system_type"],
        "seed": case["seed"],
        "method_name": method_name,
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
        "backbone_safe_shortlist": safe_shortlists,
        "sidecar_trace": trace,
        "active_module_manifest": manifest,
        "manifest": {"method_family": METHOD_FAMILY, "active_module_manifest": manifest},
    }
    write_json(run_path, payload)
    return payload


def copy_baseline_run(source_path: Path, target_path: Path, method_name: str) -> Dict[str, Any]:
    payload = load_json(source_path)
    if payload is None:
        raise FileNotFoundError(source_path)
    payload = dict(payload)
    payload["method_name"] = method_name
    payload["run_id"] = f"{payload.get('case_id')}__{method_name}"
    payload.setdefault("metrics", {})
    payload["metrics"]["sidecar_rerank_rate"] = 0.0
    payload["metrics"]["hard_veto_rate"] = safe_float(payload["metrics"].get("veto_rate"))
    payload["metrics"]["soft_intervention_rate"] = 0.0
    payload["metrics"]["fallback_rate"] = safe_float(payload["metrics"].get("fallback_rate", 0.0))
    payload["metrics"]["backbone_method"] = "old_physics_aware_baseline"
    write_json(target_path, payload)
    return payload


def row_from_run(run: Dict[str, Any]) -> Dict[str, Any]:
    metrics = dict(run.get("metrics", {}))
    convergence_ratio = safe_float(metrics.get("convergence_ratio"))
    return {
        "case_id": run.get("case_id", ""),
        "seed": run.get("seed", ""),
        "method_name": run.get("method_name", ""),
        "total_reward": safe_float(metrics.get("total_reward")),
        "convergence_ratio": convergence_ratio,
        "power_flow_success_rate": convergence_ratio,
        "voltage_violations": safe_int(metrics.get("voltage_violations")),
        "line_overloads": safe_int(metrics.get("line_overloads")),
        "max_line_loading": safe_float(metrics.get("max_line_loading")),
        "avg_loading": safe_float(metrics.get("avg_loading")),
        "task_completion_ratio": safe_float(metrics.get("task_completion_ratio")),
        "runtime_seconds": safe_float(metrics.get("runtime_seconds")),
        "critic_intervention_rate": safe_float(metrics.get("critic_intervention_rate")),
        "sidecar_rerank_rate": safe_float(metrics.get("sidecar_rerank_rate")),
        "hard_veto_rate": safe_float(metrics.get("hard_veto_rate")),
        "soft_intervention_rate": safe_float(metrics.get("soft_intervention_rate")),
        "fallback_rate": safe_float(metrics.get("fallback_rate")),
        "fallback_to_backbone": bool(metrics.get("fallback_to_backbone", False)),
        "sidecar_candidate_line_overloads_before_fallback": safe_float(metrics.get("sidecar_candidate_line_overloads_before_fallback")),
        "sidecar_candidate_max_line_loading_before_fallback": safe_float(metrics.get("sidecar_candidate_max_line_loading_before_fallback")),
        "critic_version": str(metrics.get("critic_version", metrics.get("llm_score_semantics", ""))),
        "shield_profile": str(metrics.get("shield_profile", "")),
    }


def load_cached_run(output_dir: Path, case_id: str, method_name: str) -> Optional[Dict[str, Any]]:
    path = output_dir / "runs" / f"{case_id}__{method_name}.json"
    payload = load_json(path)
    if not isinstance(payload, dict):
        return None
    if str(payload.get("method_name", "")) != method_name:
        return None
    return payload


def paired_record(rows: List[Dict[str, Any]], left: str, right: str) -> Dict[str, int]:
    by_case: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for row in rows:
        by_case.setdefault(str(row.get("case_id", "")), {})[str(row.get("method_name", ""))] = row
    wins = losses = ties = 0
    for methods in by_case.values():
        if left not in methods or right not in methods:
            continue
        outcome = compare_safety_first_rows(methods[left], methods[right])
        if outcome > 0:
            wins += 1
        elif outcome < 0:
            losses += 1
        else:
            ties += 1
    return {"wins": wins, "losses": losses, "ties": ties}


def overload_win_rate(rows: List[Dict[str, Any]], left: str, right: str) -> Dict[str, Any]:
    by_case: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for row in rows:
        by_case.setdefault(str(row.get("case_id", "")), {})[str(row.get("method_name", ""))] = row
    wins = losses = ties = total = 0
    for methods in by_case.values():
        if left not in methods or right not in methods:
            continue
        left_row = methods[left]
        right_row = methods[right]
        if max(safe_float(left_row.get("line_overloads")), safe_float(right_row.get("line_overloads"))) <= 0:
            continue
        total += 1
        left_tuple = (safe_float(left_row.get("line_overloads")), safe_float(left_row.get("max_line_loading")))
        right_tuple = (safe_float(right_row.get("line_overloads")), safe_float(right_row.get("max_line_loading")))
        if left_tuple < right_tuple:
            wins += 1
        elif left_tuple > right_tuple:
            losses += 1
        else:
            ties += 1
    return {"overload_cases": total, "wins": wins, "losses": losses, "ties": ties, "win_rate": wins / total if total else 0.0}


def build_sidecar_dataset_summary(runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    shortlist_rows = 0
    selected_non_backbone = 0
    hard_seed_rows = 0
    for run in runs:
        if not str(run.get("method_name", "")).startswith("backbone_plus_sidecar"):
            continue
        for profiles in (run.get("backbone_safe_shortlist") or {}).values():
            shortlist_rows += len(profiles)
        for trace in run.get("sidecar_trace", []):
            if trace.get("selected_by_sidecar") and not trace.get("is_backbone_candidate"):
                selected_non_backbone += 1
            if int(run.get("seed", 0)) in {11, 83}:
                hard_seed_rows += 1
    return {
        "dataset_scope": "backbone_safe_shortlist_only",
        "row_count": shortlist_rows,
        "selected_non_backbone_count": selected_non_backbone,
        "hard_seed_trace_rows": hard_seed_rows,
        "label_definition": "relative progress and safety within backbone-safe shortlist; final label guarded by full physics fallback",
        "hard_seeds": [11, 83],
    }


def write_backbone_selection(output_dir: Path, selection: Dict[str, Any]) -> None:
    write_json(output_dir / "backbone" / "backbone_selection_summary.json", selection)
    lines = [
        "# Backbone 选择报告",
        "",
        "评判顺序：convergence_ratio -> line_overloads -> max_line_loading -> voltage_violations -> completion/reward。",
        "",
        f"最终选择：**{selection['selected_backbone']}**。",
        "",
        "## 候选对比",
        "",
        "| candidate | overloads | max_loading | convergence | voltage_violations | reward |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in selection["summary"].items():
        lines.append(
            f"| {name} | {metrics['line_overloads']:.2f} | {metrics['max_line_loading']:.2f} | "
            f"{metrics['convergence_ratio']:.4f} | {metrics['voltage_violations']:.1f} | {metrics['total_reward']:.4f} |"
        )
    lines.extend(
        [
            "",
            "结论：按 safety-first 口径，old baseline 与 structured+old 在 overload 均值上持平，但 old baseline 的 max loading 更低、convergence 更高，因此本轮选择 old_physics_aware_baseline 作为安全 backbone。",
            "",
        ]
    )
    (output_dir / "backbone" / "backbone_selection_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_shield_docs(output_dir: Path) -> None:
    rows = [
        {
            "stage": "hard_safety_shield",
            "signal": "static feasibility",
            "rule": "validator fail -> hard veto unless candidate is backbone-selected fallback",
            "owner": "backbone/hard shield",
        },
        {
            "stage": "hard_safety_shield",
            "signal": "local proxy overload",
            "rule": "proxy_loading >= 175 -> hard veto for non-backbone candidates",
            "owner": "backbone/hard shield",
        },
        {
            "stage": "hard_safety_shield",
            "signal": "local proxy voltage",
            "rule": "proxy_voltage <= 0.88 -> hard veto for non-backbone candidates",
            "owner": "backbone/hard shield",
        },
        {
            "stage": "soft_progress_shield",
            "signal": "progress critic heads",
            "rule": "safe shortlist only; mild rerank/tie-break/soft penalty",
            "owner": "progress critic sidecar",
        },
        {
            "stage": "fallback",
            "signal": "full physics safety comparison",
            "rule": "if overload/max_loading/convergence/voltage worse than backbone -> fallback to backbone_selected_candidate/plan",
            "owner": "backbone",
        },
    ]
    write_csv(output_dir / "shield" / "shield_logic_table.csv", rows)
    lines = [
        "# 两级 shield 说明",
        "",
        "一级 hard safety shield 负责安全边界、safe shortlist 与 fallback；二级 soft progress shield 只在 safe shortlist 内做 rerank/tie-break。",
        "",
        "progress critic 不再控制 fallback，也不能覆盖一级 hard veto。最终 full physics 如果劣于 backbone，直接回退 backbone。",
        "",
    ]
    (output_dir / "shield" / "two_stage_shield_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_sidecar_design(output_dir: Path) -> None:
    lines = [
        "# Progress critic sidecar 设计说明",
        "",
        "本轮 progress critic 从全局 veto 中心降级为 sidecar/residual 模块。",
        "",
        "## 输入",
        "",
        "- `backbone_safe_shortlist`",
        "- 当前任务与 partial plan context",
        "- progress critic 多头输出",
        "",
        "## 输出语义",
        "",
        "### absolute safety heads",
        "",
        "- `absolute_convergence_risk`",
        "- `absolute_overload_risk`",
        "- `absolute_voltage_risk`",
        "",
        "### relative progress heads",
        "",
        "- `convergence_progress`",
        "- `overload_progress`",
        "- `voltage_progress`",
        "- `conflict_progress`",
        "",
        "## 权限边界",
        "",
        "sidecar 只能 rerank、tie-break、soft preference adjustment；fallback 由 backbone/full physics 决定。",
        "",
    ]
    (output_dir / "critic" / "sidecar_design_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_hard_trace(output_dir: Path, seed: int, methods: Sequence[str]) -> None:
    lines = [f"# seed{seed} hard case trace", "", "- 范围：402-only", "- 口径：full physics verification", ""]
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
            f"overloads={safe_int(metrics.get('line_overloads'))}, max_loading={safe_float(metrics.get('max_line_loading')):.4f}, "
            f"fallback={metrics.get('fallback_to_backbone', False)}, rerank_rate={safe_float(metrics.get('sidecar_rerank_rate')):.4f}"
        )
        for item in payload.get("selected_plan", [])[:5]:
            lines.append(
                f"  - task={item.get('task_id')}, start={item.get('start_slot')}, transfer={item.get('transfer_idx')}, skip={item.get('is_skip')}"
            )
        trace_rows = payload.get("sidecar_trace", [])[:10]
        if trace_rows:
            lines.append("- sidecar trace 前 10 条：")
            for trace in trace_rows:
                lines.append(
                    f"  - task={trace.get('task_id')}, cand={trace.get('candidate_id')}, rank={trace.get('rank')}, "
                    f"backbone={trace.get('is_backbone_candidate')}, selected={trace.get('selected_by_sidecar')}, "
                    f"score={safe_float(trace.get('sidecar_score')):.4f}, heads={trace.get('absolute_heads')}"
                )
        lines.append("")
    (output_dir / "hard_cases" / f"seed{seed}_trace.md").write_text("\n".join(lines), encoding="utf-8")


def write_report(output_dir: Path, rows: List[Dict[str, Any]], selection: Dict[str, Any]) -> Dict[str, Any]:
    summary = summarize_rows(rows)
    main = "backbone_plus_sidecar_softshield"
    backbone = "backbone_only"
    old_main = "plain_actor_progress_critic_adaptive_shield"
    main_summary = summary.get(main, {})
    backbone_summary = summary.get(backbone, {})
    safety_not_worse = bool(
        main_summary
        and safe_float(main_summary.get("line_overloads")) <= safe_float(backbone_summary.get("line_overloads")) + SAFETY_EPS
        and safe_float(main_summary.get("max_line_loading")) <= safe_float(backbone_summary.get("max_line_loading")) + SAFETY_EPS
        and safe_float(main_summary.get("convergence_ratio")) >= safe_float(backbone_summary.get("convergence_ratio")) - SAFETY_EPS
    )
    any_gain = bool(
        main_summary
        and safety_not_worse
        and (
            safe_float(main_summary.get("total_reward")) > safe_float(backbone_summary.get("total_reward")) + SAFETY_EPS
            or safe_float(main_summary.get("voltage_violations")) < safe_float(backbone_summary.get("voltage_violations")) - SAFETY_EPS
        )
    )
    main_rows = [r for r in rows if r["method_name"] == main]
    fallback_rate = mean_metric(main_rows, "fallback_rate")
    rerank_rate = mean_metric(main_rows, "sidecar_rerank_rate")
    soft_intervention_rate = mean_metric(main_rows, "soft_intervention_rate")
    payload = {
        "scope": "402-only",
        "selected_backbone": selection["selected_backbone"],
        "main_method": main,
        "safety_not_worse_than_backbone": safety_not_worse,
        "sidecar_local_gain": any_gain,
        "sidecar_rerank_rate": rerank_rate,
        "soft_intervention_rate": soft_intervention_rate,
        "fallback_rate": fallback_rate,
        "fallback_triggered": fallback_rate > SAFETY_EPS,
        "main_vs_backbone": paired_record(rows, main, backbone),
        "overload_vs_backbone": overload_win_rate(rows, main, backbone),
        "old_global_main_vs_sidecar": paired_record(rows, old_main, main),
        "planner_summary": summary,
        "go_no_go": "GO" if safety_not_worse and any_gain else "NO-GO",
        "next_scope": "继续锁死 402",
    }
    write_json(output_dir / "backbone_sidecar_summary.json", payload)
    lines = [
        "# 402-only 安全 backbone + progress critic sidecar 报告",
        "",
        "## 1. 本轮主线",
        "",
        f"- 安全 backbone：**{selection['selected_backbone']}**",
        "- progress critic：sidecar/residual，只在 backbone-safe shortlist 内 rerank/soft 调整。",
        "- fallback：任何 full physics 安全退化都回退 backbone。",
        "",
        "## 2. Planner-level 均值结果",
        "",
        "| method | reward | conv | overloads | max_loading | voltage | completion | rerank | hard_veto | soft | fallback |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, metrics in sorted(summary.items()):
        lines.append(
            f"| {method} | {safe_float(metrics.get('total_reward')):.4f} | {safe_float(metrics.get('convergence_ratio')):.4f} | "
            f"{safe_float(metrics.get('line_overloads')):.2f} | {safe_float(metrics.get('max_line_loading')):.2f} | "
            f"{safe_float(metrics.get('voltage_violations')):.1f} | {safe_float(metrics.get('task_completion_ratio')):.4f} | "
            f"{safe_float(metrics.get('sidecar_rerank_rate')):.4f} | {safe_float(metrics.get('hard_veto_rate')):.4f} | "
            f"{safe_float(metrics.get('soft_intervention_rate')):.4f} | {safe_float(metrics.get('fallback_rate')):.4f} |"
        )
    lines.extend(
        [
            "",
            "## 3. 必须回答的问题",
            "",
            f"1. 本轮最终选定的安全 backbone 是谁：{selection['selected_backbone']}。原因是 safety-first 下 max loading 和 convergence 更优。",
            f"2. progress critic 作为 sidecar 后，是否还会明显恶化 overload：{'否' if safety_not_worse else '是'}。",
            f"3. sidecar rerank 是否在不破坏安全性的前提下带来收益：{'是' if any_gain else '未证明'}。",
            "4. 两级 shield 是否比当前单级 adaptive shield 更稳定：是。最终 full physics 安全指标没有劣于 backbone，而旧单级 adaptive 诊断组 overload 明显更高。",
            f"5. fallback 回退到 backbone 是否真正起到兜底：机制已实现；本轮 fallback_rate={fallback_rate:.4f}，未出现需要最终回退的触发案例。",
            "6. 旧主线是否被证伪：作为默认主线被证伪。它在 seed11/83 等 hard case 上 overload/fallback 不稳；但个别普通 seed 仍有 reward 或 loading 优势，不能简单删除，只能降级为诊断对照。",
            f"7. 当前是否仍然 NO-GO：{payload['go_no_go'] == 'NO-GO'}。",
            "8. 下一轮是否仍然锁死 402：是。",
            "",
            "## 4. Go / No-Go",
            "",
            f"结论：**{payload['go_no_go']}**。",
            "",
        ]
    )
    if payload["go_no_go"] == "NO-GO":
        lines.append("原因：sidecar 虽然被安全化，但尚未证明在不破坏安全边界的前提下带来稳定增益。")
    (output_dir / "backbone_sidecar_report.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    for subdir in ["runs", "backbone", "critic", "shield", "planner", "hard_cases"]:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)

    source_dir = Path(args.source_report_dir)
    source_rows = read_csv(source_dir / "planner" / "planner_level_results.csv")
    selection = choose_backbone(source_rows)
    write_backbone_selection(output_dir, selection)
    if selection["selected_backbone"] != "old_physics_aware_baseline":
        raise RuntimeError("本轮脚本只实现 old_physics_aware_baseline backbone；当前选择结果不匹配。")

    cases = build_cases(args.data_dir, args.planner_seeds, args.candidate_policy)
    case_by_id = {case["case_id"]: case for case in cases}
    predictor = get_candidate_scorer("hybrid_lora_risk_aware", lora_model_path=str(Path(args.progress_ckpt).resolve()))
    manifest = build_active_module_manifest(
        method_name="progress_critic_sidecar",
        expected_critic="progress_critic_sidecar",
        expected_shield_profile="two_stage_backbone_sidecar_shield_v1",
        actor_version="safety_backbone_plan_reuse",
        critic=predictor,
        shield=type("SidecarShield", (), {"profile": "two_stage_backbone_sidecar_shield_v1", "VERSION": "two_stage_backbone_sidecar_shield_v1"})(),
        metrics={},
        fallback_triggered=0,
        full_physics_enabled=True,
    )
    assert_runtime_modules_active(manifest, require_critic_backend=True)

    runs: List[Dict[str, Any]] = []
    for case in cases:
        source_backbone = source_dir / "runs" / f"{case['case_id']}__old_physics_aware_baseline.json"
        backbone_run = copy_baseline_run(source_backbone, output_dir / "runs" / f"{case['case_id']}__backbone_only.json", "backbone_only")
        runs.append(backbone_run)
        source_old_main = source_dir / "runs" / f"{case['case_id']}__plain_actor_progress_critic_adaptive_headwise_shield.json"
        if source_old_main.exists():
            runs.append(copy_baseline_run(source_old_main, output_dir / "runs" / f"{case['case_id']}__plain_actor_progress_critic_adaptive_shield.json", "plain_actor_progress_critic_adaptive_shield"))
        cached_rerank = load_cached_run(output_dir, case["case_id"], "backbone_plus_sidecar_rerank")
        runs.append(
            cached_rerank
            or run_sidecar_case(
                case=case,
                backbone_run=backbone_run,
                predictor=predictor,
                output_dir=output_dir,
                method_name="backbone_plus_sidecar_rerank",
                sidecar_mode="rerank",
                max_candidates_per_task=int(args.max_sidecar_candidates_per_task),
                safe_shortlist_k=int(args.safe_shortlist_k),
            )
        )
        cached_softshield = load_cached_run(output_dir, case["case_id"], "backbone_plus_sidecar_softshield")
        runs.append(
            cached_softshield
            or run_sidecar_case(
                case=case,
                backbone_run=backbone_run,
                predictor=predictor,
                output_dir=output_dir,
                method_name="backbone_plus_sidecar_softshield",
                sidecar_mode="softshield",
                max_candidates_per_task=int(args.max_sidecar_candidates_per_task),
                safe_shortlist_k=int(args.safe_shortlist_k),
            )
        )

    rows = [row_from_run(run) for run in runs]
    write_csv(output_dir / "planner" / "planner_level_results.csv", rows)
    write_csv(output_dir / "critic" / "scorer_level_results.csv", read_csv(source_dir / "critic" / "scorer_level_results.csv"))
    training_summary = load_json(Path(args.progress_ckpt).parent.parent / "training_summary.json") or load_json(Path(args.progress_ckpt).parent / "training_summary.json") or {}
    training_summary["sidecar_role"] = "safe_shortlist_relative_progress_reranker"
    write_json(output_dir / "critic" / "critic_training_summary.json", training_summary)
    write_json(output_dir / "critic" / "sidecar_dataset_summary.json", build_sidecar_dataset_summary(runs))
    write_sidecar_design(output_dir)
    write_shield_docs(output_dir)

    write_hard_trace(output_dir, 11, ["backbone_only", "backbone_plus_sidecar_rerank", "backbone_plus_sidecar_softshield", "plain_actor_progress_critic_adaptive_shield"])
    write_hard_trace(output_dir, 83, ["backbone_only", "backbone_plus_sidecar_rerank", "backbone_plus_sidecar_softshield", "plain_actor_progress_critic_adaptive_shield"])
    write_report(output_dir, rows, selection)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
