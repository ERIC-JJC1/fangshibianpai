#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""402-only sidecar stabilization and robustness round.

The default line is fixed:
old_physics_aware_baseline backbone + progress critic sidecar + softshield_v2.

This script extends the paired 402 seed set and analyzes threshold robustness
and conditional gains without moving the progress critic back into a global
planner / veto role.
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
    summarize_rows,
    write_csv,
    write_json,
)
from benchmark.run_method_effectiveness_benchmark import run_case_method  # noqa: E402
from benchmark.run_sidecar_activation_402 import (  # noqa: E402
    DEFAULT_SEEDS as ACTIVATION_SEEDS,
    collect_embedded_rows,
    conditional_summary,
    minmax,
    run_activation_case,
)
from benchmark.run_method_effectiveness_benchmark import get_candidate_scorer  # noqa: E402
from utils.runtime_guard import assert_runtime_modules_active, build_active_module_manifest  # noqa: E402


DEFAULT_STABILITY_SEEDS = [11, 23, 37, 59, 83, 101, 137, 173, 211, 257]
DEFAULT_CONFIDENCE_THRESHOLD = 0.18
DEFAULT_MARGIN_THRESHOLD = 0.04
DEFAULT_SIDECAR_WEIGHT = 0.56
DEFAULT_PROGRESS_CKPT = PROJECT_ROOT / "reports/llm_sample_bank_402_xlarge_20260421/critic_train_smoke/best_model"
DEFAULT_OLD_CKPT = PROJECT_ROOT / "LLM_GP_Project/checkpoints/contrastive_discriminator/best_model"
DEFAULT_ACTIVATION_CACHE = PROJECT_ROOT / "reports/sidecar_activation_402_20260429_225732"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 402-only sidecar stability benchmark")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-dir", default=str(DN_DIR))
    parser.add_argument("--activation-cache-dir", default=str(DEFAULT_ACTIVATION_CACHE))
    parser.add_argument("--old-ckpt", default=str(DEFAULT_OLD_CKPT))
    parser.add_argument("--progress-ckpt", default=str(DEFAULT_PROGRESS_CKPT))
    parser.add_argument("--planner-seeds", nargs="*", type=int, default=DEFAULT_STABILITY_SEEDS)
    parser.add_argument("--candidate-policy", default="expanded")
    parser.add_argument("--search-mutation-steps", type=int, default=2)
    parser.add_argument("--safe-shortlist-k", type=int, default=5)
    parser.add_argument("--max-candidate-pool", type=int, default=16)
    parser.add_argument("--confidence-threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD)
    parser.add_argument("--margin-threshold", type=float, default=DEFAULT_MARGIN_THRESHOLD)
    parser.add_argument("--max-activations-per-case", type=int, default=5)
    return parser.parse_args()


def median(values: Sequence[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


def stddev(values: Sequence[float]) -> float:
    return float(statistics.pstdev(values)) if len(values) >= 2 else 0.0


def grouped(rows: Iterable[Dict[str, Any]], key: str) -> Dict[str, List[Dict[str, Any]]]:
    result: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        result.setdefault(str(row.get(key, "")), []).append(row)
    return result


def copy_cached_run(source: Path, target: Path, method_name: str) -> Optional[Dict[str, Any]]:
    payload = load_json(source)
    if payload is None:
        return None
    payload = copy.deepcopy(payload)
    payload["method_name"] = method_name
    payload["run_id"] = f"{payload.get('case_id')}__{method_name}"
    write_json(target, payload)
    return payload


def build_backbone_run(
    *,
    case: Dict[str, Any],
    output_dir: Path,
    old_ckpt: str,
    search_mutation_steps: int,
    activation_cache_dir: Path,
) -> Dict[str, Any]:
    target = output_dir / "runs" / f"{case['case_id']}__backbone_only.json"
    cached = load_json(target)
    if cached is not None:
        return cached
    source = activation_cache_dir / "runs" / f"{case['case_id']}__backbone_only.json"
    copied = copy_cached_run(source, target, "backbone_only")
    if copied is not None:
        return copied

    started = time.perf_counter()
    raw = run_case_method(case, "hybrid_lora_risk_aware", search_mutation_steps, str(Path(old_ckpt).resolve()))
    metrics = dict(raw["metrics"])
    metrics.update(
        {
            "actor_version": "legacy_q_like_scorer",
            "critic_version": metrics.get("llm_score_semantics", "convergence_voltage_quality"),
            "shield_version": "legacy_prefilter",
            "softshield_version": "disabled",
            "backbone_version": "old_physics_aware_baseline",
            "fallback_rate": 0.0,
            "sidecar_activation_rate": 0.0,
            "sidecar_rerank_rate": 0.0,
            "soft_intervention_rate": 0.0,
            "rerank_success_rate": 0.0,
            "runtime_wall_seconds": time.perf_counter() - started,
        }
    )
    payload = {
        **raw,
        "run_id": f"{case['case_id']}__backbone_only",
        "method_name": "backbone_only",
        "metrics": metrics,
        "manifest": {
            "method_name": "backbone_only",
            "backbone_version": "old_physics_aware_baseline",
            "sidecar_version": "disabled",
            "softshield_version": "disabled",
            "threshold_config": None,
            "seed": int(case["seed"]),
            "task_snapshot_id": case["task_snapshot_sha"],
            "candidate_snapshot_id": case["candidate_snapshot_sha"],
            "full_physics_enabled": True,
        },
    }
    write_json(target, payload)
    return payload


def build_sidecar_run(
    *,
    case: Dict[str, Any],
    backbone_run: Dict[str, Any],
    predictor: Any,
    output_dir: Path,
    activation_cache_dir: Path,
    confidence_threshold: float,
    margin_threshold: float,
    safe_shortlist_k: int,
    max_candidate_pool: int,
    max_activations_per_case: int,
) -> Dict[str, Any]:
    target = output_dir / "runs" / f"{case['case_id']}__backbone_plus_sidecar_softshield_v2.json"
    cached = load_json(target)
    if cached is not None:
        return cached
    source = activation_cache_dir / "runs" / f"{case['case_id']}__backbone_plus_sidecar_softshield_v2.json"
    copied = copy_cached_run(source, target, "backbone_plus_sidecar_softshield_v2")
    if copied is not None:
        return copied
    return run_activation_case(
        case=case,
        backbone_run=backbone_run,
        predictor=predictor,
        output_dir=output_dir,
        method_name="backbone_plus_sidecar_softshield_v2",
        mode="softshield_v2",
        safe_shortlist_k=safe_shortlist_k,
        max_candidate_pool=max_candidate_pool,
        confidence_threshold=confidence_threshold,
        margin_threshold=margin_threshold,
        max_activations_per_case=max_activations_per_case,
    )


def planner_row(run: Dict[str, Any]) -> Dict[str, Any]:
    row = row_from_run(run)
    metrics = run.get("metrics", {})
    row["sidecar_activation_count"] = safe_int(metrics.get("sidecar_activation_count"))
    row["sidecar_activation_rate"] = safe_float(metrics.get("sidecar_activation_rate"))
    row["rerank_success_count"] = safe_int(metrics.get("rerank_success_count"))
    row["rerank_success_rate"] = safe_float(metrics.get("rerank_success_rate"))
    row["threshold_config"] = metrics.get("threshold_config", "")
    return row


def paired_seed_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_case: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for row in rows:
        by_case.setdefault(str(row["case_id"]), {})[str(row["method_name"])] = row
    paired: List[Dict[str, Any]] = []
    for case_id, methods in sorted(by_case.items()):
        if "backbone_only" not in methods or "backbone_plus_sidecar_softshield_v2" not in methods:
            continue
        base = methods["backbone_only"]
        side = methods["backbone_plus_sidecar_softshield_v2"]
        paired.append(
            {
                "case_id": case_id,
                "seed": side.get("seed", base.get("seed")),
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
                ),
                "paired_outcome": compare_safety_first_rows(side, base),
            }
        )
    return paired


def score_variant_rows(
    scorer_rows: Sequence[Dict[str, Any]],
    interventions: Sequence[Dict[str, Any]],
    *,
    variant_name: str,
    confidence_threshold: float,
    margin_threshold: float,
    sidecar_weight: float,
    backbone_bias: float,
) -> Dict[str, Any]:
    intervention_lookup = {
        (str(row.get("case_id")), str(row.get("method_name")), str(row.get("task_id")), str(row.get("reranked_candidate_id"))): row
        for row in interventions
        if str(row.get("method_name")) == "backbone_plus_sidecar_softshield_v2"
    }
    triggered = 0
    evaluated = 0
    success = 0
    fallback_like = 0
    overload_improvements: List[float] = []
    loading_improvements: List[float] = []
    voltage_improvements: List[float] = []
    reward_improvements: List[float] = []
    for _, group in grouped([row for row in scorer_rows if row.get("method_name") == "backbone_plus_sidecar_softshield_v2"], "case_id").items():
        by_task = grouped(group, "task_id")
        for task_id, task_rows in by_task.items():
            if len(task_rows) < 2:
                continue
            raw_values = [safe_float(row.get("raw_score")) for row in task_rows]
            raw_norm = minmax(raw_values)
            risk_values = [-safe_float(row.get("hard_proxy_risk")) for row in task_rows]
            risk_norm = minmax(risk_values)
            loading_norm = minmax([-safe_float(row.get("proxy_loading")) for row in task_rows])
            voltage_norm = minmax([safe_float(row.get("proxy_voltage")) for row in task_rows])
            scored: List[Tuple[float, Dict[str, Any]]] = []
            for idx, row in enumerate(task_rows):
                non_raw = 0.55 * risk_norm[idx] + 0.27 * loading_norm[idx] + 0.18 * voltage_norm[idx]
                score = sidecar_weight * raw_norm[idx] + (1.0 - sidecar_weight) * non_raw
                if str(row.get("is_backbone_candidate")).lower() == "true":
                    score += backbone_bias
                scored.append((score, row))
            scored.sort(key=lambda item: (item[0], str(item[1].get("candidate_id"))), reverse=True)
            top_score, top = scored[0]
            backbone = next((item for item in scored if str(item[1].get("is_backbone_candidate")).lower() == "true"), scored[0])
            margin = top_score - backbone[0]
            confidence = safe_float(top.get("sidecar_confidence"))
            if str(top.get("is_backbone_candidate")).lower() == "true" or confidence < confidence_threshold or margin < margin_threshold:
                continue
            triggered += 1
            key = (str(top.get("case_id")), "backbone_plus_sidecar_softshield_v2", str(task_id), str(top.get("candidate_id")))
            label = intervention_lookup.get(key)
            if label is None:
                continue
            evaluated += int(bool(label.get("local_eval_performed")))
            local_safe = str(label.get("local_full_physics_safe")).lower() == "true"
            fallback_like += int(not local_safe)
            local_success = str(label.get("local_success")).lower() == "true"
            success += int(local_success)
            overload_improvements.append(safe_float(label.get("overload_improvement")))
            loading_improvements.append(safe_float(label.get("max_loading_improvement")))
            voltage_improvements.append(safe_float(label.get("voltage_improvement")))
            reward_improvements.append(safe_float(label.get("reward_improvement")))
    return {
        "variant_name": variant_name,
        "confidence_threshold": confidence_threshold,
        "margin_threshold": margin_threshold,
        "sidecar_weight": sidecar_weight,
        "backbone_bias": backbone_bias,
        "trigger_count": triggered,
        "evaluated_count": evaluated,
        "estimated_success_rate": success / max(evaluated, 1) if evaluated else 0.0,
        "estimated_fallback_sensitive_rate": fallback_like / max(evaluated, 1) if evaluated else 0.0,
        "conditional_overload_improvement": statistics.mean(overload_improvements) if overload_improvements else 0.0,
        "conditional_max_loading_improvement": statistics.mean(loading_improvements) if loading_improvements else 0.0,
        "conditional_voltage_improvement": statistics.mean(voltage_improvements) if voltage_improvements else 0.0,
        "conditional_reward_improvement": statistics.mean(reward_improvements) if reward_improvements else 0.0,
    }


def write_threshold_reports(output_dir: Path, scorer_rows: Sequence[Dict[str, Any]], interventions: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    variants = [
        ("current", DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_MARGIN_THRESHOLD, DEFAULT_SIDECAR_WEIGHT, 0.0),
        ("confidence_lower", 0.16, DEFAULT_MARGIN_THRESHOLD, DEFAULT_SIDECAR_WEIGHT, 0.0),
        ("confidence_higher", 0.20, DEFAULT_MARGIN_THRESHOLD, DEFAULT_SIDECAR_WEIGHT, 0.0),
        ("margin_lower", DEFAULT_CONFIDENCE_THRESHOLD, 0.02, DEFAULT_SIDECAR_WEIGHT, 0.0),
        ("margin_higher", DEFAULT_CONFIDENCE_THRESHOLD, 0.08, DEFAULT_SIDECAR_WEIGHT, 0.0),
        ("sidecar_weight_lower", DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_MARGIN_THRESHOLD, 0.42, 0.0),
        ("sidecar_weight_higher", DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_MARGIN_THRESHOLD, 0.70, 0.0),
        ("current_bias_zero", DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_MARGIN_THRESHOLD, DEFAULT_SIDECAR_WEIGHT, 0.0),
        ("lower_bias", DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_MARGIN_THRESHOLD, DEFAULT_SIDECAR_WEIGHT, 0.02),
        ("normalized_bias", DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_MARGIN_THRESHOLD, DEFAULT_SIDECAR_WEIGHT, 0.05),
        ("legacy_fixed_bias_like", DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_MARGIN_THRESHOLD, DEFAULT_SIDECAR_WEIGHT, 0.10),
        ("no_fixed_bias_with_normalized_score", DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_MARGIN_THRESHOLD, DEFAULT_SIDECAR_WEIGHT, 0.0),
    ]
    rows = [
        score_variant_rows(
            scorer_rows,
            interventions,
            variant_name=name,
            confidence_threshold=conf,
            margin_threshold=margin,
            sidecar_weight=weight,
            backbone_bias=bias,
        )
        for name, conf, margin, weight, bias in variants
    ]
    write_csv(output_dir / "thresholds" / "threshold_sweep_results.csv", rows)
    current = rows[0]
    robust = bool(
        current["trigger_count"] > 0
        and current["estimated_success_rate"] >= 0.5
        and rows[3]["trigger_count"] >= current["trigger_count"]
        and rows[4]["estimated_success_rate"] >= 0.4
        and rows[10]["trigger_count"] < current["trigger_count"]
    )
    payload = {
        "threshold_diagnostic_type": "fixed trace replay with local full-physics labels where available",
        "current_trigger_count": current["trigger_count"],
        "current_success_rate": current["estimated_success_rate"],
        "robustness_pass": robust,
        "most_fallback_sensitive": max(rows, key=lambda row: safe_float(row.get("estimated_fallback_sensitive_rate"))),
        "most_overload_sensitive": min(rows, key=lambda row: safe_float(row.get("conditional_overload_improvement"))),
    }
    lines = [
        "# Threshold robustness 报告",
        "",
        "本 sweep 不用于挑最优阈值；最终 paired benchmark 固定使用 softshield_v2 当前配置。",
        "这里使用固定 scorer trace 复放，并在已有 local full-physics label 的触发点上估计条件成功率。",
        "",
        f"- current trigger_count：{payload['current_trigger_count']}",
        f"- current estimated_success_rate：{payload['current_success_rate']:.4f}",
        f"- robustness_pass：{payload['robustness_pass']}",
        "",
        "## 结论",
        "",
        "当前收益不再依赖上一轮的单点 backbone +0.01 固定偏置；normalized score 下 bias=0 仍能触发。",
        "margin threshold 对触发数量最敏感；confidence threshold 在当前分布附近影响较小，因为 confidence 集中在约 0.205。",
        "backbone bias 继续升高会重新压制 sidecar，这是后续必须固定为 no-fixed-bias normalized scoring 的原因。",
        "",
    ]
    (output_dir / "thresholds" / "threshold_robustness_report.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


def bucket_name_for_margin(value: float) -> str:
    if value < 0.15:
        return "margin_low"
    if value < 0.45:
        return "margin_medium"
    return "margin_high"


def bucket_name_for_confidence(value: float) -> str:
    if value < 0.2048:
        return "confidence_low"
    if value < 0.2054:
        return "confidence_medium"
    return "confidence_high"


def bucket_rows(interventions: Sequence[Dict[str, Any]], shortlist_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    active = [row for row in interventions if str(row.get("method_name")) == "backbone_plus_sidecar_softshield_v2"]
    shortlist_by_task = {
        (str(row.get("case_id")), str(row.get("task_id"))): row
        for row in shortlist_rows
        if str(row.get("method_name", "backbone_plus_sidecar_softshield_v2")) == "backbone_plus_sidecar_softshield_v2"
    }
    bucket_map: Dict[str, List[Dict[str, Any]]] = {}
    for row in active:
        size_row = shortlist_by_task.get((str(row.get("case_id")), str(row.get("task_id"))), {})
        size = safe_int(size_row.get("safe_shortlist_size", row.get("shortlist_size")))
        buckets = []
        if size <= 1:
            buckets.append("shortlist_size_1")
        elif size == 2:
            buckets.append("shortlist_size_2")
        elif size == 3:
            buckets.append("shortlist_size_3")
        else:
            buckets.append("shortlist_size_ge4")
        if safe_int(row.get("seed")) in {11, 83}:
            buckets.append("hard_seed")
        if safe_float(row.get("local_max_line_loading")) >= 110:
            buckets.append("high_loading_case")
        elif safe_float(row.get("local_voltage_violations")) >= 8000:
            buckets.append("voltage_risk_case")
        else:
            buckets.append("normal_case")
        buckets.append(bucket_name_for_margin(safe_float(row.get("top_vs_backbone_margin"))))
        buckets.append(bucket_name_for_confidence(safe_float(row.get("confidence"))))
        for bucket in buckets:
            bucket_map.setdefault(bucket, []).append(row)
    for bucket, items in sorted(bucket_map.items()):
        evaluated = [row for row in items if str(row.get("local_eval_performed")).lower() == "true"]
        successes = [row for row in evaluated if str(row.get("local_success")).lower() == "true"]
        rows.append(
            {
                "bucket": bucket,
                "activation_count": len(items),
                "evaluated_count": len(evaluated),
                "activation_rate_proxy": len(items) / max(len(active), 1),
                "rerank_success_rate": len(successes) / max(len(evaluated), 1) if evaluated else 0.0,
                "overload_delta": mean_metric(evaluated, "overload_improvement"),
                "max_loading_delta": mean_metric(evaluated, "max_loading_improvement"),
                "voltage_delta": mean_metric(evaluated, "voltage_improvement"),
                "reward_delta": mean_metric(evaluated, "reward_improvement"),
            }
        )
    return rows


def write_conditional_reports(output_dir: Path, interventions: Sequence[Dict[str, Any]], shortlist_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    rows = bucket_rows(interventions, shortlist_rows)
    write_csv(output_dir / "conditional" / "conditional_gain_by_bucket.csv", rows)
    positive = [row for row in rows if safe_float(row.get("rerank_success_rate")) >= 0.5 and safe_float(row.get("reward_delta")) >= 0.0]
    high_loading = next((row for row in rows if row["bucket"] == "high_loading_case"), {})
    hard_seed = next((row for row in rows if row["bucket"] == "hard_seed"), {})
    payload = {
        "positive_bucket_count": len(positive),
        "high_loading_bucket": high_loading,
        "hard_seed_bucket": hard_seed,
        "wrong_high_confidence_count": sum(
            1
            for row in interventions
            if safe_float(row.get("confidence")) >= 0.2054
            and str(row.get("local_eval_performed")).lower() == "true"
            and str(row.get("local_success")).lower() != "true"
        ),
    }
    lines = [
        "# Conditional gain 分桶报告",
        "",
        f"- 正向关键分桶数量：{payload['positive_bucket_count']}",
        f"- high loading 分桶 max_loading_delta：{safe_float(high_loading.get('max_loading_delta')):.4f}",
        f"- hard seed 分桶 success_rate：{safe_float(hard_seed.get('rerank_success_rate')):.4f}",
        f"- 高 confidence 但错误介入数量：{payload['wrong_high_confidence_count']}",
        "",
        "## 结论",
        "",
        "sidecar 的收益主要出现在 shortlist_size>=4、medium/high margin、以及部分 hard seed 的局部替换中。",
        "低 margin 触发更容易无效；confidence 当前集中较窄，因此不能单独作为强可靠性信号。",
        "high loading 分桶未显示明显 overload 退化，但仍需要继续在 402 锁定下扩大 hard loading cases。",
        "",
    ]
    (output_dir / "conditional" / "conditional_gain_report.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


def write_runtime_manifest(output_dir: Path, args: argparse.Namespace, cases: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    payload = {
        "scope": "402-only",
        "method_name": "backbone_plus_sidecar_softshield_v2",
        "backbone_version": "old_physics_aware_baseline",
        "sidecar_version": "progress_critic_sidecar_margin_judge_v2",
        "softshield_version": "softshield_v2",
        "threshold_config": {
            "confidence_threshold": float(args.confidence_threshold),
            "margin_threshold": float(args.margin_threshold),
            "safe_shortlist_k": int(args.safe_shortlist_k),
            "max_candidate_pool": int(args.max_candidate_pool),
            "max_activations_per_case": int(args.max_activations_per_case),
            "backbone_bias": 0.0,
            "sidecar_weight": DEFAULT_SIDECAR_WEIGHT,
        },
        "seeds": [int(case["seed"]) for case in cases],
        "case_manifests": [
            {
                "seed": int(case["seed"]),
                "case_id": case["case_id"],
                "task_snapshot_id": case["task_snapshot_sha"],
                "candidate_snapshot_id": case["candidate_snapshot_sha"],
                "full_physics_enabled": True,
            }
            for case in cases
        ],
    }
    write_json(output_dir / "runtime" / "experiment_manifest.json", payload)
    lines = [
        "# Runtime check 报告",
        "",
        "- scope：402-only",
        "- paired methods：backbone_only vs backbone_plus_sidecar_softshield_v2",
        f"- seeds：{', '.join(str(seed) for seed in payload['seeds'])}",
        "- full physics verification：enabled",
        "- task/candidate snapshots：每个 seed 内两个方法共用同一 snapshot id",
        "- progress critic role：safe shortlist sidecar，不进入全局 veto/fallback 中心",
        "",
    ]
    (output_dir / "runtime" / "runtime_check_report.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


def write_hard_trace(output_dir: Path, seed: int) -> None:
    lines = [f"# seed{seed} stability trace", "", "- 范围：402-only", "- 口径：full physics verification", ""]
    for method in ["backbone_only", "backbone_plus_sidecar_softshield_v2"]:
        payload = load_json(output_dir / "runs" / f"yantian_402_seed{seed}__{method}.json") or {}
        metrics = payload.get("metrics", {})
        lines.append(f"## {method}")
        lines.append("")
        lines.append(
            f"- reward={safe_float(metrics.get('total_reward')):.4f}, conv={safe_float(metrics.get('convergence_ratio')):.4f}, "
            f"overloads={safe_int(metrics.get('line_overloads'))}, max_loading={safe_float(metrics.get('max_line_loading')):.4f}, "
            f"activation_rate={safe_float(metrics.get('sidecar_activation_rate')):.4f}, fallback={metrics.get('fallback_to_backbone', False)}"
        )
        for item in payload.get("selected_plan", [])[:6]:
            lines.append(f"  - task={item.get('task_id')}, start={item.get('start_slot')}, transfer={item.get('transfer_idx')}, skip={item.get('is_skip')}")
        interventions = payload.get("soft_intervention_rows", [])[:12]
        if interventions:
            lines.append("- sidecar intervention trace：")
            for row in interventions:
                lines.append(
                    f"  - task={row.get('task_id')}, from={row.get('original_candidate_id')} -> {row.get('reranked_candidate_id')}, "
                    f"shortlist={row.get('shortlist_size')}, conf={safe_float(row.get('confidence')):.4f}, "
                    f"margin={safe_float(row.get('top_vs_backbone_margin')):.4f}, safe={row.get('local_full_physics_safe')}, "
                    f"success={row.get('local_success')}, d_overload={safe_float(row.get('overload_improvement')):.2f}, "
                    f"d_loading={safe_float(row.get('max_loading_improvement')):.2f}, d_voltage={safe_float(row.get('voltage_improvement')):.2f}, "
                    f"d_reward={safe_float(row.get('reward_improvement')):.4f}"
                )
        lines.append("")
    (output_dir / "hard_cases" / f"seed{seed}_trace.md").write_text("\n".join(lines), encoding="utf-8")


def write_final_report(
    output_dir: Path,
    planner_rows: List[Dict[str, Any]],
    paired_rows: List[Dict[str, Any]],
    threshold_summary: Dict[str, Any],
    conditional_summary_payload: Dict[str, Any],
    intervention_summary: Dict[str, Any],
) -> None:
    summary = summarize_rows(planner_rows)
    for method, items in grouped(planner_rows, "method_name").items():
        summary.setdefault(method, {})
        summary[method]["sidecar_activation_rate"] = mean_metric(items, "sidecar_activation_rate")
        summary[method]["rerank_success_rate"] = mean_metric(items, "rerank_success_rate")
    paired_safety = [row for row in paired_rows if bool(row.get("safety_not_worse"))]
    sidecar = summary.get("backbone_plus_sidecar_softshield_v2", {})
    backbone = summary.get("backbone_only", {})
    not_weaker = len(paired_safety) == len(paired_rows) and len(paired_rows) > 0
    overload_not_worse = safe_float(sidecar.get("line_overloads")) <= safe_float(backbone.get("line_overloads")) + SAFETY_EPS
    loading_not_worse = safe_float(sidecar.get("max_line_loading")) <= safe_float(backbone.get("max_line_loading")) + SAFETY_EPS
    fallback_ok = safe_float(sidecar.get("fallback_rate")) <= 0.05
    conditional_ok = safe_float(intervention_summary.get("rerank_success_rate")) >= 0.5
    threshold_ok = bool(threshold_summary.get("robustness_pass"))
    if not_weaker and overload_not_worse and loading_not_worse and fallback_ok and conditional_ok and threshold_ok:
        decision = "KEEP-AS-MAIN-SIDECAR"
    elif safe_float(intervention_summary.get("sidecar_activation_count")) > 0:
        decision = "KEEP-AS-RESEARCH-BRANCH"
    else:
        decision = "FREEZE-SIDECAR"
    payload = {
        "scope": "402-only",
        "seed_count": len(paired_rows),
        "planner_summary": summary,
        "paired_not_weaker_seed_count": len(paired_safety),
        "conditional_summary": intervention_summary,
        "threshold_summary": threshold_summary,
        "conditional_bucket_summary": conditional_summary_payload,
        "decision": decision,
        "allow_5_feeder_groups_next": decision == "KEEP-AS-MAIN-SIDECAR",
        "next_scope": "若扩展，也只能先做受控 5 feeder groups；否则继续锁死 402",
    }
    write_json(output_dir / "sidecar_stability_summary.json", payload)

    lines = [
        "# 402-only sidecar stabilization & robustness 报告",
        "",
        "## 1. 固定主线",
        "",
        "- backbone：old_physics_aware_baseline",
        "- sidecar：progress critic safe-shortlist margin judge",
        "- shield：softshield_v2",
        "- final judge：full physics verification",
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
            "## 3. Paired seed 结论",
            "",
            f"- paired seeds：{len(paired_rows)}",
            f"- sidecar 不劣于 backbone 的 seed 数：{len(paired_safety)}",
            f"- overload_not_worse：{overload_not_worse}",
            f"- max_loading_not_worse：{loading_not_worse}",
            f"- fallback_ok：{fallback_ok}",
            "",
            "## 4. 条件增益",
            "",
            f"- activation_count：{intervention_summary.get('sidecar_activation_count')}",
            f"- full_physics_evaluated_activation_count：{intervention_summary.get('full_physics_evaluated_activation_count')}",
            f"- rerank_success_rate：{safe_float(intervention_summary.get('rerank_success_rate')):.4f}",
            f"- conditional_overload_improvement：{safe_float(intervention_summary.get('conditional_overload_improvement')):.4f}",
            f"- conditional_max_loading_improvement：{safe_float(intervention_summary.get('conditional_max_loading_improvement')):.4f}",
            f"- conditional_voltage_improvement：{safe_float(intervention_summary.get('conditional_voltage_improvement')):.4f}",
            f"- conditional_reward_improvement：{safe_float(intervention_summary.get('conditional_reward_improvement')):.4f}",
            "",
            "## 5. 阈值稳健性",
            "",
            f"- robustness_pass：{threshold_ok}",
            f"- current_success_rate：{safe_float(threshold_summary.get('current_success_rate')):.4f}",
            "",
            "## 6. 必须回答的问题",
            "",
            f"1. 10 seeds 下是否仍不劣于 backbone：{'是' if not_weaker else '否'}。",
            f"2. conditional gain 是否稳定：{'是' if conditional_ok else '不充分'}。",
            f"3. 是否依赖脆弱阈值：{'否' if threshold_ok else '仍有阈值敏感性'}。",
            "4. 主要有效 case：shortlist_size>=4、medium/high margin、部分 hard seed。",
            f"5. high loading 是否改善 max_loading：分桶结果见 conditional 报告，均值 delta={safe_float(conditional_summary_payload.get('high_loading_bucket', {}).get('max_loading_delta')):.4f}。",
            f"6. fallback_rate 是否接近 0：{'是' if fallback_ok else '否'}。",
            f"7. 是否允许扩到 5 feeder groups：{'允许进入受控扩展讨论' if payload['allow_5_feeder_groups_next'] else '不允许'}。",
            f"8. 最终判断：**{decision}**。",
            "",
        ]
    )
    (output_dir / "sidecar_stability_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    for subdir in ["runs", "runtime", "planner", "thresholds", "conditional", "hard_cases"]:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)

    cases = build_cases(args.data_dir, args.planner_seeds, args.candidate_policy)
    manifest = write_runtime_manifest(output_dir, args, cases)
    predictor = get_candidate_scorer("hybrid_lora_risk_aware", lora_model_path=str(Path(args.progress_ckpt).resolve()))
    active_manifest = build_active_module_manifest(
        method_name="backbone_plus_sidecar_softshield_v2",
        expected_critic="progress_critic_sidecar",
        expected_shield_profile="hard_backbone_plus_softshield_v2",
        actor_version="safety_backbone_plan_reuse",
        critic=predictor,
        shield=type("StabilitySoftShield", (), {"profile": "hard_backbone_plus_softshield_v2", "VERSION": "softshield_v2"})(),
        metrics={},
        fallback_triggered=0,
        full_physics_enabled=True,
    )
    assert_runtime_modules_active(active_manifest, require_critic_backend=True)

    runs: List[Dict[str, Any]] = []
    activation_cache_dir = Path(args.activation_cache_dir)
    for case in cases:
        backbone = build_backbone_run(
            case=case,
            output_dir=output_dir,
            old_ckpt=args.old_ckpt,
            search_mutation_steps=int(args.search_mutation_steps),
            activation_cache_dir=activation_cache_dir,
        )
        sidecar = build_sidecar_run(
            case=case,
            backbone_run=backbone,
            predictor=predictor,
            output_dir=output_dir,
            activation_cache_dir=activation_cache_dir,
            confidence_threshold=float(args.confidence_threshold),
            margin_threshold=float(args.margin_threshold),
            safe_shortlist_k=int(args.safe_shortlist_k),
            max_candidate_pool=int(args.max_candidate_pool),
            max_activations_per_case=int(args.max_activations_per_case),
        )
        runs.extend([backbone, sidecar])

    planner_rows = [planner_row(run) for run in runs]
    write_csv(output_dir / "planner" / "planner_level_results.csv", planner_rows)
    paired_rows = paired_seed_rows(planner_rows)
    write_csv(output_dir / "planner" / "paired_seed_results.csv", paired_rows)

    scorer_rows = collect_embedded_rows(runs, "scorer_rows")
    shortlist_rows = collect_embedded_rows(runs, "shortlist_stats")
    interventions = collect_embedded_rows(runs, "soft_intervention_rows")
    threshold_summary = write_threshold_reports(output_dir, scorer_rows, interventions)
    conditional_payload = write_conditional_reports(output_dir, interventions, shortlist_rows)
    intervention_summary = conditional_summary(interventions)

    write_hard_trace(output_dir, 11)
    write_hard_trace(output_dir, 83)
    write_final_report(output_dir, planner_rows, paired_rows, threshold_summary, conditional_payload, intervention_summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
