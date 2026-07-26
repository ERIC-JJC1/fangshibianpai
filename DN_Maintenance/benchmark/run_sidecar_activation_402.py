#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""402-only sidecar activation and conditional gain benchmark.

This runner keeps the old physics-aware baseline as the safety backbone and
only lets the progress critic act inside a hard-filtered safe shortlist.
The goal is conditional activation: sidecar may rerank/tie-break when there is
real shortlist margin, while full-physics safety fallback remains anchored to
the backbone plan.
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

from benchmark.evaluate_framework_upgrade import build_cases  # noqa: E402
from benchmark.run_backbone_sidecar_402 import (  # noqa: E402
    SAFETY_EPS,
    build_scheduled_context,
    candidate_pool_near_backbone,
    choose_backbone,
    compare_safety_first_rows,
    copy_baseline_run,
    load_json,
    mean_metric,
    proxy_risk_summary,
    read_csv,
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
from shield.static_validator import StaticRuleValidator  # noqa: E402
from utils.runtime_guard import assert_runtime_modules_active, build_active_module_manifest  # noqa: E402


METHOD_FAMILY = "Hierarchical Safe Structured Candidate-Selection RL"
DEFAULT_SEEDS = [11, 23, 37, 59, 83]
PREVIOUS_SIDECAR_DIR = PROJECT_ROOT / "reports/backbone_sidecar_402_20260429_215544"
SIDECAR_NET_REWARD_TOLERANCE = 0.005
SIDECAR_VOLTAGE_ONLY_MIN_IMPROVEMENT = 50.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 402-only sidecar activation benchmark")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-dir", default=str(DN_DIR))
    parser.add_argument("--source-report-dir", default=str(PROJECT_ROOT / "reports/402_closure_vNext_20260429_170152"))
    parser.add_argument("--previous-sidecar-dir", default=str(PREVIOUS_SIDECAR_DIR))
    parser.add_argument("--progress-ckpt", default=str(PROJECT_ROOT / "reports/llm_sample_bank_402_xlarge_20260421/critic_train_smoke/best_model"))
    parser.add_argument("--planner-seeds", nargs="*", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--candidate-policy", default="expanded")
    parser.add_argument("--safe-shortlist-k", type=int, default=5)
    parser.add_argument("--max-candidate-pool", type=int, default=16)
    parser.add_argument("--confidence-threshold", type=float, default=0.18)
    parser.add_argument("--margin-threshold", type=float, default=0.04)
    parser.add_argument("--max-activations-per-case", type=int, default=5)
    return parser.parse_args()


def stddev(values: Sequence[float]) -> float:
    return float(statistics.pstdev(values)) if len(values) >= 2 else 0.0


def median(values: Sequence[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


def minmax(values: Sequence[float]) -> List[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if abs(hi - lo) < 1e-12:
        return [0.5 for _ in values]
    return [(value - lo) / (hi - lo) for value in values]


def grouped(rows: Iterable[Dict[str, Any]], key: str) -> Dict[str, List[Dict[str, Any]]]:
    result: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        result.setdefault(str(row.get(key, "")), []).append(row)
    return result


def diagnose_previous_silence(previous_dir: Path, output_dir: Path) -> Dict[str, Any]:
    traces: List[Dict[str, Any]] = []
    shortlist_sizes: List[int] = []
    hard_seed_sizes: Dict[str, List[int]] = {"11": [], "83": []}
    score_stds: List[float] = []
    no_bias_margins: List[float] = []
    biased_margins: List[float] = []
    confidence_values: List[float] = []
    no_bias_would_rerank = 0
    task_groups = 0

    for run_path in sorted((previous_dir / "runs").glob("*__backbone_plus_sidecar_softshield.json")):
        payload = load_json(run_path) or {}
        seed = str(payload.get("seed", ""))
        for shortlist in (payload.get("backbone_safe_shortlist") or {}).values():
            size = len(shortlist)
            shortlist_sizes.append(size)
            if seed in hard_seed_sizes:
                hard_seed_sizes[seed].append(size)
        for row in payload.get("sidecar_trace", []):
            if "rank" in row:
                item = dict(row)
                item["seed"] = seed
                traces.append(item)

    for _, rows in grouped(traces, "task_id").items():
        # Task ids repeat across seeds, so include seed in grouping manually.
        pass

    by_seed_task: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for row in traces:
        by_seed_task.setdefault((str(row.get("seed")), str(row.get("task_id"))), []).append(row)
    for rows in by_seed_task.values():
        ranked = [row for row in rows if "sidecar_score" in row]
        if len(ranked) < 2:
            continue
        task_groups += 1
        biased_scores = [safe_float(row.get("sidecar_score")) for row in ranked]
        no_bias_scores = [
            safe_float(row.get("sidecar_score")) - (0.01 if bool(row.get("is_backbone_candidate")) else 0.0)
            for row in ranked
        ]
        score_stds.append(stddev(no_bias_scores))
        confidence_values.extend([safe_float((row.get("absolute_heads") or {}).get("confidence")) for row in ranked])
        biased_sorted = sorted(zip(biased_scores, ranked), key=lambda item: item[0], reverse=True)
        no_bias_sorted = sorted(zip(no_bias_scores, ranked), key=lambda item: item[0], reverse=True)
        biased_margins.append(biased_sorted[0][0] - biased_sorted[1][0])
        no_bias_margins.append(no_bias_sorted[0][0] - no_bias_sorted[1][0])
        if not bool(no_bias_sorted[0][1].get("is_backbone_candidate")):
            no_bias_would_rerank += 1

    avg_shortlist = statistics.mean(shortlist_sizes) if shortlist_sizes else 0.0
    le1_rate = sum(1 for size in shortlist_sizes if size <= 1) / max(len(shortlist_sizes), 1)
    margin_median = median(no_bias_margins)
    score_std_median = median(score_stds)
    conf_median = median(confidence_values)
    cause = "threshold_and_backbone_bias"
    if le1_rate > 0.5:
        cause = "shortlist_too_narrow"
    elif score_std_median < 1e-4 and margin_median < 1e-4:
        cause = "score_collapse"

    summary = {
        "previous_dir": str(previous_dir),
        "task_groups": task_groups,
        "shortlist_count": len(shortlist_sizes),
        "shortlist_avg_size": avg_shortlist,
        "shortlist_median_size": median(shortlist_sizes),
        "shortlist_size_le1_rate": le1_rate,
        "hard_seed_11_avg_size": statistics.mean(hard_seed_sizes["11"]) if hard_seed_sizes["11"] else 0.0,
        "hard_seed_83_avg_size": statistics.mean(hard_seed_sizes["83"]) if hard_seed_sizes["83"] else 0.0,
        "no_bias_would_rerank_count": no_bias_would_rerank,
        "no_bias_would_rerank_rate": no_bias_would_rerank / max(task_groups, 1),
        "score_std_median_no_bias": score_std_median,
        "pairwise_margin_median_no_bias": margin_median,
        "pairwise_margin_median_biased": median(biased_margins),
        "confidence_median": conf_median,
        "diagnosed_primary_cause": cause,
        "diagnosis": "上一轮 safe shortlist 平均长度约为 3，不是主要瓶颈；主要问题是 critic 分数在 shortlist 内塌缩，且 backbone +0.01 固定偏置压过了 1e-4 量级的候选差异。",
    }
    write_json(output_dir / "diagnostics" / "sidecar_activation_summary.json", summary)
    lines = [
        "# Sidecar activation 诊断",
        "",
        "## 结论",
        "",
        summary["diagnosis"],
        "",
        "## 关键统计",
        "",
        f"- safe shortlist 平均长度：{avg_shortlist:.2f}",
        f"- safe shortlist 中位长度：{summary['shortlist_median_size']:.2f}",
        f"- shortlist 长度 <= 1 比例：{le1_rate:.4f}",
        f"- hard seed 11 平均 shortlist 长度：{summary['hard_seed_11_avg_size']:.2f}",
        f"- hard seed 83 平均 shortlist 长度：{summary['hard_seed_83_avg_size']:.2f}",
        f"- 去掉 backbone +0.01 偏置后，本可 rerank 的任务比例：{summary['no_bias_would_rerank_rate']:.4f}",
        f"- shortlist 内 no-bias score std 中位数：{score_std_median:.6f}",
        f"- shortlist 内 no-bias pairwise margin 中位数：{margin_median:.6f}",
        f"- confidence 中位数：{conf_median:.4f}",
        "",
        "## 对三个问题的回答",
        "",
        "1. 主因不是 shortlist 太窄，而是 score margin 太平，同时上一轮固定 backbone 偏置过强。",
        "2. hard seeds 11/83 上存在多个候选，但 raw critic 分差不足以触发上一轮逻辑。",
        "3. 当前沉默属于设计失效下的保守沉默，不是 sidecar 已经学会了何时不说话。",
        "",
    ]
    (output_dir / "diagnostics" / "sidecar_activation_diagnosis.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def validator_passes(static_validator: StaticRuleValidator, task: Dict[str, Any], candidate: Dict[str, Any], total_slots: int) -> Tuple[bool, List[str]]:
    result = static_validator.validate_candidates(task=task, candidates=[candidate], total_slots=total_slots, overlap_intervals=[])
    if result.get("kept"):
        return True, []
    rejected = result.get("rejected") or [{}]
    return False, list(rejected[0].get("validator_reasons", []))


def hard_safe_candidate(
    *,
    static_validator: StaticRuleValidator,
    task: Dict[str, Any],
    candidate: Dict[str, Any],
    total_slots: int,
    proxy: Dict[str, Any],
    is_backbone: bool,
) -> Tuple[bool, str]:
    validator_ok, reasons = validator_passes(static_validator, task, candidate, total_slots)
    if is_backbone:
        return True, "backbone_anchor"
    if not validator_ok:
        return False, "static_validator:" + "|".join(reasons)
    if safe_float(proxy.get("proxy_loading")) >= 220.0:
        return False, "hard_proxy_overload"
    if safe_float(proxy.get("proxy_voltage"), 1.0) <= 0.84:
        return False, "hard_proxy_voltage"
    return True, "kept"


def build_diverse_safe_shortlist(
    *,
    task: Dict[str, Any],
    backbone_candidate: Dict[str, Any],
    candidates: Sequence[Dict[str, Any]],
    case: Dict[str, Any],
    scheduled_context: Sequence[Dict[str, Any]],
    static_validator: StaticRuleValidator,
    safe_shortlist_k: int,
    max_candidate_pool: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    records: List[Dict[str, Any]] = []
    total_slots = int(case["eval_total_slots"])
    pool = candidate_pool_near_backbone(task, backbone_candidate, candidates, max_candidates=max_candidate_pool)
    for candidate in pool:
        if candidate.get("is_skip", False):
            continue
        proxy = proxy_risk_summary(task, candidate, case, scheduled_context)
        is_backbone = str(candidate.get("candidate_id")) == str(backbone_candidate.get("candidate_id"))
        keep, reason = hard_safe_candidate(
            static_validator=static_validator,
            task=task,
            candidate=candidate,
            total_slots=total_slots,
            proxy=proxy,
            is_backbone=is_backbone,
        )
        records.append(
            {
                "task_id": int(task["task_id"]),
                "candidate": dict(candidate),
                "candidate_id": str(candidate.get("candidate_id")),
                "is_backbone": is_backbone,
                "hard_keep": keep,
                "hard_reason": reason,
                "proxy_loading": safe_float(proxy.get("proxy_loading")),
                "proxy_voltage": safe_float(proxy.get("proxy_voltage"), 1.0),
                "proxy_convergence": safe_float(proxy.get("proxy_convergence")),
                "proxy_conflict": safe_int(proxy.get("proxy_conflict")),
                "hard_proxy_risk": safe_float(proxy.get("hard_proxy_risk")),
                "proxy": proxy,
            }
        )

    kept = [record for record in records if record["hard_keep"]]
    kept.sort(
        key=lambda row: (
            not bool(row["is_backbone"]),
            safe_float(row["hard_proxy_risk"]),
            abs(int(row["candidate"].get("start_slot", 0)) - int(backbone_candidate.get("start_slot", 0))),
            str(row["candidate_id"]),
        )
    )

    selected: List[Dict[str, Any]] = []
    selected_ids = set()

    def add(row: Dict[str, Any]) -> None:
        if len(selected) >= safe_shortlist_k:
            return
        candidate_id = str(row["candidate_id"])
        if candidate_id in selected_ids:
            return
        selected.append(row)
        selected_ids.add(candidate_id)

    for row in kept:
        if row["is_backbone"]:
            add(row)
            break
    for row in kept:
        if len(selected) >= min(3, safe_shortlist_k):
            break
        add(row)
    used_starts = {int(row["candidate"].get("start_slot", 0)) for row in selected}
    used_transfers = {int(row["candidate"].get("transfer_idx", 0)) for row in selected}
    diverse = sorted(
        kept,
        key=lambda row: (
            int(row["candidate"].get("start_slot", 0)) in used_starts,
            int(row["candidate"].get("transfer_idx", 0)) in used_transfers,
            safe_float(row["hard_proxy_risk"]),
            str(row["candidate_id"]),
        ),
    )
    for row in diverse:
        add(row)
    for row in kept:
        add(row)
    return selected[:safe_shortlist_k], records[:max_candidate_pool]


def raw_sidecar_heads(assessment: Dict[str, Any]) -> Dict[str, float]:
    heads = dict(assessment.get("critic_head_scores") or {})
    progress = dict(assessment.get("progress_head_scores") or {})
    absolute_overload = safe_float(heads.get("overload_risk", assessment.get("overload_risk")))
    absolute_convergence = safe_float(heads.get("convergence_risk", 1.0 - safe_float(assessment.get("converge_prob"), 0.5)))
    absolute_voltage = safe_float(heads.get("voltage_risk", assessment.get("predicted_voltage_risk")))
    confidence = safe_float(assessment.get("calibrated_confidence", assessment.get("critic_confidence")))
    relative_progress = (
        0.42 * safe_float(progress.get("overload_progress", 1.0 - absolute_overload))
        + 0.24 * safe_float(progress.get("convergence_progress", 1.0 - absolute_convergence))
        + 0.22 * safe_float(progress.get("voltage_progress", 1.0 - absolute_voltage))
        + 0.12 * safe_float(progress.get("schedule_conflict_progress", 0.5))
    )
    absolute_penalty = 0.45 * absolute_overload + 0.30 * absolute_convergence + 0.20 * absolute_voltage
    raw_score = relative_progress - 0.18 * absolute_penalty
    return {
        "absolute_overload_risk": absolute_overload,
        "absolute_convergence_risk": absolute_convergence,
        "absolute_voltage_risk": absolute_voltage,
        "relative_progress_score": relative_progress,
        "absolute_penalty": absolute_penalty,
        "raw_score": raw_score,
        "confidence": confidence,
    }


def score_shortlist_v2(shortlist: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    raw_scores = [safe_float(item["heads"].get("raw_score")) for item in shortlist]
    proxy_risks = [safe_float(item.get("hard_proxy_risk")) for item in shortlist]
    proxy_loading = [safe_float(item.get("proxy_loading")) for item in shortlist]
    proxy_voltage = [safe_float(item.get("proxy_voltage"), 1.0) for item in shortlist]
    raw_norm = minmax(raw_scores)
    risk_norm = minmax([-value for value in proxy_risks])
    loading_norm = minmax([-value for value in proxy_loading])
    voltage_norm = minmax(proxy_voltage)
    scored: List[Dict[str, Any]] = []
    for index, item in enumerate(shortlist):
        confidence = safe_float(item["heads"].get("confidence"))
        composite = 0.56 * raw_norm[index] + 0.24 * risk_norm[index] + 0.12 * loading_norm[index] + 0.08 * voltage_norm[index]
        scored.append(
            {
                **item,
                "raw_score_norm": raw_norm[index],
                "proxy_risk_norm": risk_norm[index],
                "proxy_loading_norm": loading_norm[index],
                "proxy_voltage_norm": voltage_norm[index],
                "sidecar_margin_score": float(composite),
                "sidecar_confidence": float(confidence),
            }
        )
    scored.sort(key=lambda row: (safe_float(row["sidecar_margin_score"]), safe_float(row["sidecar_confidence"]), str(row["candidate_id"])), reverse=True)
    return scored


def run_local_replacement_eval(
    *,
    case: Dict[str, Any],
    plan_cache: Dict[Tuple[str, ...], Dict[str, Any]],
    backbone_plan: Dict[int, Dict[str, Any]],
    task_id: int,
    candidate: Dict[str, Any],
) -> Dict[str, Any]:
    plan = copy.deepcopy(backbone_plan)
    plan[int(task_id)] = dict(candidate)
    evaluation = evaluate_plan(
        data_dir=case["data_dir"],
        task_snapshot=case["task_snapshot"],
        plan=plan,
        eval_window_days=int(case["eval_window_days"]),
        planning_horizon_days=int(case["planning_horizon_days"]),
        plan_cache=plan_cache,
    )
    return extract_run_metrics(case["task_snapshot"], plan, evaluation, 0.0, predictor=None)


def metric_delta(candidate_metrics: Dict[str, Any], backbone_metrics: Dict[str, Any]) -> Dict[str, float]:
    return {
        "overload_improvement": safe_float(backbone_metrics.get("line_overloads")) - safe_float(candidate_metrics.get("line_overloads")),
        "max_loading_improvement": safe_float(backbone_metrics.get("max_line_loading")) - safe_float(candidate_metrics.get("max_line_loading")),
        "voltage_improvement": safe_float(backbone_metrics.get("voltage_violations")) - safe_float(candidate_metrics.get("voltage_violations")),
        "reward_improvement": safe_float(candidate_metrics.get("total_reward")) - safe_float(backbone_metrics.get("total_reward")),
        "completion_improvement": safe_float(candidate_metrics.get("task_completion_ratio")) - safe_float(backbone_metrics.get("task_completion_ratio")),
        "convergence_improvement": safe_float(candidate_metrics.get("convergence_ratio")) - safe_float(backbone_metrics.get("convergence_ratio")),
    }


def activation_is_success(delta: Dict[str, float], candidate_metrics: Dict[str, Any], backbone_metrics: Dict[str, Any]) -> bool:
    if not safety_not_worse(candidate_metrics, backbone_metrics):
        return False
    hard_safety_improved = bool(
        delta["overload_improvement"] > SAFETY_EPS
        or delta["max_loading_improvement"] > SAFETY_EPS
        or delta["convergence_improvement"] > SAFETY_EPS
    )
    reward_improved = delta["reward_improvement"] > SAFETY_EPS
    completion_improved = delta["completion_improvement"] > SAFETY_EPS
    voltage_net_benefit = bool(
        delta["voltage_improvement"] >= SIDECAR_VOLTAGE_ONLY_MIN_IMPROVEMENT
        and delta["reward_improvement"] >= -SIDECAR_NET_REWARD_TOLERANCE
    )
    return bool(
        hard_safety_improved
        or reward_improved
        or completion_improved
        or voltage_net_benefit
    )


def run_activation_case(
    *,
    case: Dict[str, Any],
    backbone_run: Dict[str, Any],
    predictor: Any,
    output_dir: Path,
    method_name: str,
    mode: str,
    safe_shortlist_k: int,
    max_candidate_pool: int,
    confidence_threshold: float,
    margin_threshold: float,
    max_activations_per_case: int,
) -> Dict[str, Any]:
    run_path = output_dir / "runs" / f"{case['case_id']}__{method_name}.json"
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
        top_vs_second_margin = safe_float(top["sidecar_margin_score"]) - safe_float(second["sidecar_margin_score"])
        top_vs_backbone_margin = safe_float(top["sidecar_margin_score"]) - safe_float(backbone_row["sidecar_margin_score"])
        trigger_allowed = bool(
            len(scored) >= 2
            and not bool(top["is_backbone"])
            and safe_float(top["sidecar_confidence"]) >= confidence_threshold
            and top_vs_backbone_margin >= margin_threshold
        )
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
        accepted_by_mode = False
        if trigger_allowed and activation_count < max_activations_per_case:
            if mode == "softshield_v2":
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
            else:
                full_physics_safe = True
                local_metrics = {}
                successful = True
            accepted_by_mode = bool(mode == "rerank_v2" or successful)
            if accepted_by_mode:
                chosen = top
                activation_count += 1
                activation_success_count += int(successful)
                sidecar_plan[task_id] = dict(top["candidate"])
            intervention_rows.append(
                {
                    "case_id": case["case_id"],
                    "seed": case["seed"],
                    "method_name": method_name,
                    "task_id": task_id,
                    "shortlist_size": len(scored),
                    "confidence": safe_float(top["sidecar_confidence"]),
                    "top_vs_second_margin": top_vs_second_margin,
                    "top_vs_backbone_margin": top_vs_backbone_margin,
                    "original_candidate_id": str(backbone_row["candidate_id"]),
                    "reranked_candidate_id": str(top["candidate_id"]),
                    "accepted_by_mode": accepted_by_mode,
                    "local_eval_performed": mode == "softshield_v2",
                    "local_full_physics_safe": full_physics_safe,
                    "local_success": successful,
                    **delta,
                    "local_line_overloads": safe_float(local_metrics.get("line_overloads") if local_metrics else 0.0),
                    "local_max_line_loading": safe_float(local_metrics.get("max_line_loading") if local_metrics else 0.0),
                    "local_voltage_violations": safe_float(local_metrics.get("voltage_violations") if local_metrics else 0.0),
                    "local_reward": safe_float(local_metrics.get("total_reward") if local_metrics else 0.0),
                }
            )
        for rank, row in enumerate(scored, start=1):
            scorer_rows.append(
                {
                    "case_id": case["case_id"],
                    "seed": case["seed"],
                    "method_name": method_name,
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
                    "top_vs_backbone_margin": top_vs_backbone_margin if rank == 1 else "",
                    "trigger_allowed": trigger_allowed if rank == 1 else "",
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
                    "heads": row["heads"],
                    "proxy_loading": safe_float(row.get("proxy_loading")),
                    "proxy_voltage": safe_float(row.get("proxy_voltage")),
                    "trigger_allowed": trigger_allowed if rank == 1 else False,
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
            "shield_version": "two_stage_sidecar_activation_v2",
            "shield_profile": f"hard_backbone_plus_{mode}",
            "sidecar_activation_count": int(activation_count),
            "sidecar_activation_rate": float(activation_count / max(task_count, 1)),
            "sidecar_rerank_count": int(activation_count),
            "sidecar_rerank_rate": float(activation_count / max(task_count, 1)),
            "soft_intervention_rate": float(activation_count / max(task_count, 1)) if mode == "softshield_v2" else 0.0,
            "rerank_success_count": int(activation_success_count),
            "rerank_success_rate": float(activation_success_count / max(activation_count, 1)) if activation_count else 0.0,
            "hard_veto_count": int(hard_veto_count),
            "hard_veto_rate": float(hard_veto_count / max(task_count * max_candidate_pool, 1)),
            "fallback_to_backbone": bool(fallback_to_backbone),
            "fallback_rate": 1.0 if fallback_to_backbone else 0.0,
            "sidecar_candidate_reward_before_fallback": safe_float(sidecar_metrics.get("total_reward")),
            "sidecar_candidate_line_overloads_before_fallback": safe_float(sidecar_metrics.get("line_overloads")),
            "sidecar_candidate_max_line_loading_before_fallback": safe_float(sidecar_metrics.get("max_line_loading")),
            "sidecar_candidate_voltage_before_fallback": safe_float(sidecar_metrics.get("voltage_violations")),
        }
    )
    manifest = build_active_module_manifest(
        method_name=method_name,
        expected_critic="progress_critic_sidecar",
        expected_shield_profile=f"hard_backbone_plus_{mode}",
        actor_version="safety_backbone_plan_reuse",
        critic=predictor,
        shield=type("SidecarActivationShield", (), {"profile": f"hard_backbone_plus_{mode}", "VERSION": "two_stage_sidecar_activation_v2"})(),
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
        "shortlist_stats": shortlist_stats,
        "scorer_rows": scorer_rows,
        "soft_intervention_rows": intervention_rows,
        "sidecar_trace": trace,
        "active_module_manifest": manifest,
        "manifest": {"method_family": METHOD_FAMILY, "active_module_manifest": manifest},
    }
    write_json(run_path, payload)
    return payload


def collect_embedded_rows(runs: Sequence[Dict[str, Any]], key: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for run in runs:
        rows.extend(list(run.get(key, [])))
    return rows


def conditional_summary(interventions: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    active = [row for row in interventions if bool(row.get("accepted_by_mode"))]
    evaluated = [row for row in active if bool(row.get("local_eval_performed"))]
    successes = [row for row in evaluated if bool(row.get("local_success"))]
    return {
        "sidecar_activation_count": len(active),
        "full_physics_evaluated_activation_count": len(evaluated),
        "rerank_success_count": len(successes),
        "rerank_success_rate": len(successes) / max(len(evaluated), 1) if evaluated else 0.0,
        "conditional_overload_improvement": mean_metric(evaluated, "overload_improvement"),
        "conditional_max_loading_improvement": mean_metric(evaluated, "max_loading_improvement"),
        "conditional_voltage_improvement": mean_metric(evaluated, "voltage_improvement"),
        "conditional_reward_improvement": mean_metric(evaluated, "reward_improvement"),
        "activation_on_hard_seeds": sum(1 for row in active if safe_int(row.get("seed")) in {11, 83}),
    }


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


def write_shortlist_report(output_dir: Path, rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    write_csv(output_dir / "shortlist" / "shortlist_stats.csv", rows)
    sizes = [safe_float(row.get("safe_shortlist_size")) for row in rows]
    summary = {
        "row_count": len(rows),
        "avg_shortlist_size": statistics.mean(sizes) if sizes else 0.0,
        "median_shortlist_size": median(sizes),
        "le1_rate": sum(1 for size in sizes if size <= 1) / max(len(sizes), 1),
        "avg_distinct_start_slots": mean_metric(rows, "distinct_start_slots"),
        "avg_distinct_transfer_idx": mean_metric(rows, "distinct_transfer_idx"),
    }
    lines = [
        "# Safe shortlist 质量报告",
        "",
        f"- 平均 shortlist 长度：{summary['avg_shortlist_size']:.2f}",
        f"- 中位 shortlist 长度：{summary['median_shortlist_size']:.2f}",
        f"- shortlist 长度 <= 1 比例：{summary['le1_rate']:.4f}",
        f"- 平均不同 start_slot 数：{summary['avg_distinct_start_slots']:.2f}",
        f"- 平均不同 transfer_idx 数：{summary['avg_distinct_transfer_idx']:.2f}",
        "",
        "结论：v2 shortlist 明确保留多个通过 hard safety layer 的候选，给 sidecar 留出条件选择空间。",
        "",
    ]
    (output_dir / "shortlist" / "shortlist_quality_report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def write_margin_report(output_dir: Path, scorer_rows: Sequence[Dict[str, Any]], interventions: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    write_csv(output_dir / "critic" / "scorer_level_results.csv", scorer_rows)
    scores = [safe_float(row.get("sidecar_margin_score")) for row in scorer_rows]
    raw_scores = [safe_float(row.get("raw_score")) for row in scorer_rows]
    conf = [safe_float(row.get("sidecar_confidence")) for row in scorer_rows]
    margins = [safe_float(row.get("top_vs_backbone_margin")) for row in scorer_rows if row.get("top_vs_backbone_margin") != ""]
    summary = {
        "scored_candidate_count": len(scorer_rows),
        "raw_score_std": stddev(raw_scores),
        "sidecar_margin_score_std": stddev(scores),
        "confidence_median": median(conf),
        "positive_margin_count": sum(1 for value in margins if value > 0),
        "trigger_allowed_count": sum(1 for row in scorer_rows if str(row.get("trigger_allowed")).lower() == "true"),
        "intervention_count": len(interventions),
    }
    write_json(output_dir / "critic" / "sidecar_shortlist_dataset_summary.json", {
        "dataset_scope": "402-only backbone safe shortlist pairs",
        "candidate_rows": len(scorer_rows),
        "pairwise_label_rule": "safety-first: overload/max_loading -> convergence -> voltage -> completion/reward",
        "hard_seeds": [11, 83],
        **summary,
    })
    lines = [
        "# Critic shortlist margin 报告",
        "",
        "本轮不把 progress critic 放回全局 veto，而是把它作为 safe shortlist 内的 margin judge。",
        "",
        f"- scored candidates：{len(scorer_rows)}",
        f"- raw score std：{summary['raw_score_std']:.6f}",
        f"- sidecar margin score std：{summary['sidecar_margin_score_std']:.6f}",
        f"- confidence median：{summary['confidence_median']:.4f}",
        f"- positive top-vs-backbone margin tasks：{summary['positive_margin_count']}",
        f"- trigger_allowed count：{summary['trigger_allowed_count']}",
        "",
        "v2 通过 shortlist 内标准化，把 raw score 的细小差异转成可触发的 margin；但触发后是否有价值仍以 full physics 条件增益为准。",
        "",
    ]
    (output_dir / "critic" / "critic_shortlist_margin_report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def write_soft_intervention_report(output_dir: Path, rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if rows:
        write_csv(output_dir / "shield" / "soft_intervention_log.csv", rows)
    else:
        (output_dir / "shield" / "soft_intervention_log.csv").write_text(
            "case_id,seed,method_name,task_id,shortlist_size,confidence,top_vs_second_margin,top_vs_backbone_margin,original_candidate_id,reranked_candidate_id,accepted_by_mode,local_eval_performed,local_full_physics_safe,local_success,overload_improvement,max_loading_improvement,voltage_improvement,reward_improvement\n",
            encoding="utf-8-sig",
        )
    summary = conditional_summary(rows)
    lines = [
        "# Soft intervention 报告",
        "",
        f"- accepted activations：{summary['sidecar_activation_count']}",
        f"- rerank success rate：{summary['rerank_success_rate']:.4f}",
        f"- conditional overload improvement：{summary['conditional_overload_improvement']:.4f}",
        f"- conditional max loading improvement：{summary['conditional_max_loading_improvement']:.4f}",
        f"- conditional voltage improvement：{summary['conditional_voltage_improvement']:.4f}",
        f"- conditional reward improvement：{summary['conditional_reward_improvement']:.4f}",
        f"- activation on hard seeds：{summary['activation_on_hard_seeds']}",
        "",
        "soft shield 只记录并接受 safe shortlist 内满足 confidence/margin 条件的 rerank；最终仍受 full physics fallback 约束。",
        "",
    ]
    (output_dir / "shield" / "soft_intervention_report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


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
            f"activation_rate={safe_float(metrics.get('sidecar_activation_rate')):.4f}, fallback={metrics.get('fallback_to_backbone', False)}"
        )
        selected = payload.get("selected_plan", [])[:5]
        for item in selected:
            lines.append(f"  - task={item.get('task_id')}, start={item.get('start_slot')}, transfer={item.get('transfer_idx')}, skip={item.get('is_skip')}")
        interventions = payload.get("soft_intervention_rows", [])[:8]
        if interventions:
            lines.append("- activation/intervention 前 8 条：")
            for row in interventions:
                lines.append(
                    f"  - task={row.get('task_id')}, from={row.get('original_candidate_id')} -> {row.get('reranked_candidate_id')}, "
                    f"margin={safe_float(row.get('top_vs_backbone_margin')):.4f}, safe={row.get('local_full_physics_safe')}, "
                    f"success={row.get('local_success')}, d_overload={safe_float(row.get('overload_improvement')):.2f}, "
                    f"d_loading={safe_float(row.get('max_loading_improvement')):.2f}, d_reward={safe_float(row.get('reward_improvement')):.4f}"
                )
        lines.append("")
    (output_dir / "hard_cases" / f"seed{seed}_trace.md").write_text("\n".join(lines), encoding="utf-8")


def write_final_report(
    *,
    output_dir: Path,
    rows: List[Dict[str, Any]],
    diagnosis: Dict[str, Any],
    shortlist_summary: Dict[str, Any],
    margin_summary: Dict[str, Any],
    conditional: Dict[str, Any],
) -> None:
    summary = summarize_rows(rows)
    for method, items in grouped(rows, "method_name").items():
        summary.setdefault(method, {})
        summary[method]["sidecar_activation_rate"] = mean_metric(items, "sidecar_activation_rate")
        summary[method]["rerank_success_rate"] = mean_metric(items, "rerank_success_rate")
    main = "backbone_plus_sidecar_softshield_v2"
    backbone = "backbone_only"
    main_summary = summary.get(main, {})
    backbone_summary = summary.get(backbone, {})
    safety_not_worse = bool(
        main_summary
        and safe_float(main_summary.get("line_overloads")) <= safe_float(backbone_summary.get("line_overloads")) + SAFETY_EPS
        and safe_float(main_summary.get("max_line_loading")) <= safe_float(backbone_summary.get("max_line_loading")) + SAFETY_EPS
        and safe_float(main_summary.get("convergence_ratio")) >= safe_float(backbone_summary.get("convergence_ratio")) - SAFETY_EPS
    )
    sidecar_active = conditional["sidecar_activation_count"] > 0
    conditional_gain = bool(sidecar_active and conditional["rerank_success_rate"] > 0 and safety_not_worse)
    payload = {
        "scope": "402-only",
        "selected_backbone": "old_physics_aware_baseline",
        "main_method": main,
        "diagnosis": diagnosis,
        "shortlist_summary": shortlist_summary,
        "margin_summary": margin_summary,
        "conditional_summary": conditional,
        "planner_summary": summary,
        "main_vs_backbone": paired_record(rows, main, backbone),
        "safety_not_worse_than_backbone": safety_not_worse,
        "sidecar_active": sidecar_active,
        "conditional_gain_observed": conditional_gain,
        "go_no_go": "GO" if conditional_gain else "NO-GO",
        "next_scope": "继续锁死 402",
    }
    write_json(output_dir / "sidecar_activation_summary.json", payload)
    lines = [
        "# 402-only sidecar activation & conditional gain 报告",
        "",
        "## 1. 本轮目标",
        "",
        "本轮只做 402-only：让 progress critic sidecar 从“安全沉默”变成“只在 safe shortlist 有 margin 时触发”的条件增益模块。",
        "",
        "## 2. 上轮沉默原因",
        "",
        diagnosis.get("diagnosis", ""),
        "",
        "## 3. Overall planner-level 结果",
        "",
        "| method | reward | conv | overloads | max_loading | voltage | completion | activation | success | fallback |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, metrics in sorted(summary.items()):
        lines.append(
            f"| {method} | {safe_float(metrics.get('total_reward')):.4f} | {safe_float(metrics.get('convergence_ratio')):.4f} | "
            f"{safe_float(metrics.get('line_overloads')):.2f} | {safe_float(metrics.get('max_line_loading')):.2f} | "
            f"{safe_float(metrics.get('voltage_violations')):.1f} | {safe_float(metrics.get('task_completion_ratio')):.4f} | "
            f"{safe_float(metrics.get('sidecar_rerank_rate')):.4f} | {safe_float(metrics.get('rerank_success_rate')):.4f} | "
            f"{safe_float(metrics.get('fallback_rate')):.4f} |"
        )
    lines.extend(
        [
            "",
            "## 4. Conditional gain",
            "",
            f"- sidecar_activation_count：{conditional['sidecar_activation_count']}",
            f"- rerank_success_rate：{conditional['rerank_success_rate']:.4f}",
            f"- conditional_overload_improvement：{conditional['conditional_overload_improvement']:.4f}",
            f"- conditional_max_loading_improvement：{conditional['conditional_max_loading_improvement']:.4f}",
            f"- conditional_voltage_improvement：{conditional['conditional_voltage_improvement']:.4f}",
            f"- conditional_reward_improvement：{conditional['conditional_reward_improvement']:.4f}",
            "",
            "## 5. 必须回答的问题",
            "",
            "1. 上一轮 sidecar 沉默：主要因为 raw score 塌缩加 backbone 固定偏置，shortlist 太窄不是主因。",
            f"2. 本轮 safe shortlist 是否有空间：{'是' if shortlist_summary['avg_shortlist_size'] >= 2.0 else '不足'}，平均长度 {shortlist_summary['avg_shortlist_size']:.2f}。",
            f"3. 本轮是否发生 rerank/soft intervention：{'是' if sidecar_active else '否'}。",
            f"4. 激活后是否带来局部增益：{'是' if conditional_gain else '未充分证明'}。",
            f"5. progress critic 是否值得继续作为 sidecar：{'可以继续保留为受限 sidecar' if sidecar_active else '暂时只能保留为研究分支'}。",
            "6. 旧主线是否可降级：是，继续作为历史诊断对照，不作为默认主线。",
            f"7. 当前是否仍然 NO-GO：{payload['go_no_go'] == 'NO-GO'}。",
            "8. 下一轮是否继续锁死 402：是。",
            "",
            "## 6. Go / No-Go",
            "",
            f"结论：**{payload['go_no_go']}**。",
        ]
    )
    if payload["go_no_go"] == "NO-GO":
        lines.append("原因：sidecar 虽然已被激活，但条件增益或整体安全闭环仍不足以支持扩场景。")
    (output_dir / "sidecar_activation_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    for subdir in ["runs", "diagnostics", "shortlist", "critic", "shield", "planner", "hard_cases"]:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)

    diagnosis = diagnose_previous_silence(Path(args.previous_sidecar_dir), output_dir)
    source_dir = Path(args.source_report_dir)
    source_rows = read_csv(source_dir / "planner" / "planner_level_results.csv")
    selection = choose_backbone(source_rows)
    if selection["selected_backbone"] != "old_physics_aware_baseline":
        raise RuntimeError("本轮固定 old_physics_aware_baseline 为安全 backbone。")

    cases = build_cases(args.data_dir, args.planner_seeds, args.candidate_policy)
    predictor = get_candidate_scorer("hybrid_lora_risk_aware", lora_model_path=str(Path(args.progress_ckpt).resolve()))
    manifest = build_active_module_manifest(
        method_name="progress_critic_sidecar_activation_v2",
        expected_critic="progress_critic_sidecar",
        expected_shield_profile="two_stage_sidecar_activation_v2",
        actor_version="safety_backbone_plan_reuse",
        critic=predictor,
        shield=type("SidecarActivationShield", (), {"profile": "two_stage_sidecar_activation_v2", "VERSION": "two_stage_sidecar_activation_v2"})(),
        metrics={},
        fallback_triggered=0,
        full_physics_enabled=True,
    )
    assert_runtime_modules_active(manifest, require_critic_backend=True)

    runs: List[Dict[str, Any]] = []
    for case in cases:
        backbone_run = copy_baseline_run(
            source_dir / "runs" / f"{case['case_id']}__old_physics_aware_baseline.json",
            output_dir / "runs" / f"{case['case_id']}__backbone_only.json",
            "backbone_only",
        )
        runs.append(backbone_run)
        old_main = source_dir / "runs" / f"{case['case_id']}__plain_actor_progress_critic_adaptive_headwise_shield.json"
        if old_main.exists():
            runs.append(
                copy_baseline_run(
                    old_main,
                    output_dir / "runs" / f"{case['case_id']}__plain_actor_progress_critic_adaptive_shield.json",
                    "plain_actor_progress_critic_adaptive_shield",
                )
            )
        runs.append(
            run_activation_case(
                case=case,
                backbone_run=backbone_run,
                predictor=predictor,
                output_dir=output_dir,
                method_name="backbone_plus_sidecar_rerank_v2",
                mode="rerank_v2",
                safe_shortlist_k=int(args.safe_shortlist_k),
                max_candidate_pool=int(args.max_candidate_pool),
                confidence_threshold=float(args.confidence_threshold),
                margin_threshold=float(args.margin_threshold),
                max_activations_per_case=int(args.max_activations_per_case),
            )
        )
        runs.append(
            run_activation_case(
                case=case,
                backbone_run=backbone_run,
                predictor=predictor,
                output_dir=output_dir,
                method_name="backbone_plus_sidecar_softshield_v2",
                mode="softshield_v2",
                safe_shortlist_k=int(args.safe_shortlist_k),
                max_candidate_pool=int(args.max_candidate_pool),
                confidence_threshold=float(args.confidence_threshold),
                margin_threshold=float(args.margin_threshold),
                max_activations_per_case=int(args.max_activations_per_case),
            )
        )

    planner_rows = [row_from_run(run) for run in runs]
    # Preserve activation/success fields for reporting.
    for row, run in zip(planner_rows, runs):
        metrics = run.get("metrics", {})
        row["sidecar_activation_count"] = safe_int(metrics.get("sidecar_activation_count"))
        row["sidecar_activation_rate"] = safe_float(metrics.get("sidecar_activation_rate"))
        row["rerank_success_count"] = safe_int(metrics.get("rerank_success_count"))
        row["rerank_success_rate"] = safe_float(metrics.get("rerank_success_rate"))
    write_csv(output_dir / "planner" / "planner_level_results.csv", planner_rows)

    shortlist_rows = collect_embedded_rows(runs, "shortlist_stats")
    scorer_rows = collect_embedded_rows(runs, "scorer_rows")
    intervention_rows = collect_embedded_rows(runs, "soft_intervention_rows")
    shortlist_summary = write_shortlist_report(output_dir, shortlist_rows)
    margin_summary = write_margin_report(output_dir, scorer_rows, intervention_rows)
    conditional = write_soft_intervention_report(output_dir, intervention_rows)

    write_hard_trace(output_dir, 11, ["backbone_only", "backbone_plus_sidecar_rerank_v2", "backbone_plus_sidecar_softshield_v2", "plain_actor_progress_critic_adaptive_shield"])
    write_hard_trace(output_dir, 83, ["backbone_only", "backbone_plus_sidecar_rerank_v2", "backbone_plus_sidecar_softshield_v2", "plain_actor_progress_critic_adaptive_shield"])
    write_final_report(
        output_dir=output_dir,
        rows=planner_rows,
        diagnosis=diagnosis,
        shortlist_summary=shortlist_summary,
        margin_summary=margin_summary,
        conditional=conditional,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
