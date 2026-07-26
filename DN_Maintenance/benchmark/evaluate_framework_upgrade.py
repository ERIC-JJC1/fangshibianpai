#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Canonical 402-only benchmark for the frozen five-layer candidate-selection chain.

Primary chain:
Hierarchical Scheduler + Structured Candidate Actor + Calibrated Multi-Head
Progress Critic + Adaptive Runtime Safety Shield + Full Physics Verification.

Method family:
Hierarchical Safe Structured Candidate-Selection RL.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

CURRENT_DIR = Path(__file__).resolve().parent
DN_DIR = CURRENT_DIR.parent
PROJECT_ROOT = DN_DIR.parent
LLM_DIR = PROJECT_ROOT / "LLM_GP_Project"

for path in (DN_DIR, PROJECT_ROOT, LLM_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from actor.candidate_actor import CandidateActorService  # noqa: E402
from benchmark.run_method_effectiveness_benchmark import (  # noqa: E402
    DEFAULT_EVAL_WINDOW_DAYS,
    METRIC_DEFINITION_VERSION,
    TARGET_HORIZON_DAYS,
    build_candidate_bundle,
    build_proxy_task_snapshot,
    canonical_json,
    compare_metric_rows,
    extract_run_metrics,
    get_candidate_scorer,
    run_case_method,
    sha256_of,
    summarize_candidate,
)
from planner.local_execution_planner import LocalExecutionPlanner, PlannerServices  # noqa: E402
from shield.fast_surrogate_screen import FastSurrogateScreen  # noqa: E402
from shield.runtime_shield import RuntimeSafetyShield  # noqa: E402
from shield.static_validator import StaticRuleValidator  # noqa: E402
from utils.runtime_guard import assert_runtime_modules_active, build_active_module_manifest  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the upgraded framework on 402")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-dir", default=str(DN_DIR))
    parser.add_argument("--critic-dataset", required=True)
    parser.add_argument("--old-ckpt", required=True)
    parser.add_argument("--new-ckpt", required=True)
    parser.add_argument("--actor-ckpt", required=True)
    parser.add_argument("--surrogate-ckpt", required=True)
    parser.add_argument("--planner-seeds", nargs="*", type=int, default=[11, 23, 37, 59, 83])
    parser.add_argument("--search-mutation-steps", type=int, default=2)
    parser.add_argument("--candidate-policy", default="expanded")
    return parser.parse_args()


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_cases(data_dir: str, seeds: Sequence[int], candidate_policy: str) -> List[Dict[str, Any]]:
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
            candidate_policy=candidate_policy,
        )
        cases.append(
            {
                **metadata,
                "case_id": f"yantian_402_seed{seed}",
                "data_dir": data_dir,
                "system_name": "yantian_402",
                "system_type": "402_only",
                "feeder_group": None,
                "seed": int(seed),
                "task_snapshot": task_snapshot,
                "task_snapshot_sha": sha256_of(task_snapshot),
                "candidate_bundle": candidate_bundle,
                "candidate_snapshot_sha": sha256_of(candidate_bundle),
                "task_definition": candidate_bundle["task_definition"],
                "benchmark_mode": candidate_bundle["benchmark_mode"],
                "metric_definition_version": METRIC_DEFINITION_VERSION,
                "eval_window_days": DEFAULT_EVAL_WINDOW_DAYS,
                "planning_horizon_days": TARGET_HORIZON_DAYS,
                "eval_total_slots": int(candidate_bundle["eval_total_slots"]),
                "planning_start_date": metadata["planning_start_date"],
                "load_data": load_data,
            }
        )
    return cases


def safe_mean(rows: List[Dict[str, Any]], key: str) -> float:
    values = []
    for row in rows:
        value = safe_float(row.get(key, 0.0))
        if math.isfinite(value):
            values.append(value)
    return float(statistics.mean(values)) if values else 0.0


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value if value is not None else default)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def safe_int(value: Any, default: int = 0) -> int:
    return int(round(safe_float(value, float(default))))


def paired_record(rows: List[Dict[str, Any]], left: str, right: str) -> Dict[str, int]:
    by_case: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for row in rows:
        by_case.setdefault(str(row["case_id"]), {})[str(row["method_name"])] = row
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


def actor_module_results(actor_summary: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "module_name": "actor",
        "version": "candidate_actor_v1_mlp",
        "metric_1": "val_pair_accuracy",
        "value_1": float(actor_summary.get("best_val_pair_accuracy", 0.0)),
        "metric_2": "train_pair_accuracy",
        "value_2": float(actor_summary.get("final_train_pair_accuracy", 0.0)),
        "metric_3": "row_count",
        "value_3": float(actor_summary.get("row_count", 0)),
    }


def surrogate_module_results(summary: Dict[str, Any]) -> Dict[str, Any]:
    history = list(summary.get("history", []))
    best = min(
        history,
        key=lambda item: float(item.get("val_converge_brier", 0.0)) + float(item.get("val_voltage_mae", 0.0)) + float(item.get("val_overload_mae", 0.0)),
    ) if history else {}
    return {
        "module_name": "surrogate",
        "version": str(summary.get("surrogate_version", "fast_surrogate_screen_v1_trained")),
        "metric_1": "val_converge_brier",
        "value_1": float(best.get("val_converge_brier", 0.0)),
        "metric_2": "val_voltage_mae",
        "value_2": float(best.get("val_voltage_mae", 0.0)),
        "metric_3": "val_overload_mae",
        "value_3": float(best.get("val_overload_mae", 0.0)),
    }


def shield_module_results(planner_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    upgraded_rows = [row for row in planner_rows if row["method_name"] in {"actor_old_critic_shield", "actor_critic_v2_shield", "actor_critic_v2_shield_surrogate"}]
    return {
        "module_name": "shield",
        "version": "runtime_safety_shield_v1",
        "metric_1": "avg_shield_filtered_count",
        "value_1": safe_mean(upgraded_rows, "shield_filtered_count"),
        "metric_2": "avg_veto_rate",
        "value_2": safe_mean(upgraded_rows, "veto_rate"),
        "metric_3": "avg_fallback_rate",
        "value_3": safe_mean(upgraded_rows, "fallback_rate"),
    }


def critic_module_results(rows: List[Dict[str, Any]], model_name: str) -> Dict[str, Any]:
    row = next(item for item in rows if item["model_name"] == model_name)
    return {
        "module_name": f"critic::{model_name}",
        "version": str(row["score_semantics"]),
        "metric_1": "pair_accuracy",
        "value_1": float(row["pair_accuracy"]),
        "metric_2": "auc",
        "value_2": float(row["auc"]),
        "metric_3": "hard_negative_pair_accuracy",
        "value_3": float(row["hard_negative_pair_accuracy"]),
    }


def run_upgraded_case(
    case: Dict[str, Any],
    method_name: str,
    actor_ckpt: str,
    critic_ckpt: str,
    use_surrogate: bool,
    search_mutation_steps: int,
    shield_profile: str = "physical_max_v1",
    structured_actor: bool = False,
    require_critic_backend: bool = False,
    require_critic_calls: bool = False,
    require_shield_profile: str | None = None,
) -> Dict[str, Any]:
    actor_service = CandidateActorService(actor_ckpt, enable_structured_rerank=structured_actor)
    predictor = get_candidate_scorer("hybrid_lora_risk_aware", load_data=case.get("load_data"), lora_model_path=critic_ckpt)
    runtime_shield = RuntimeSafetyShield(profile=shield_profile)
    pre_manifest = build_active_module_manifest(
        method_name=method_name,
        expected_critic="hybrid_lora_risk_aware",
        expected_shield_profile=shield_profile,
        actor_version=actor_service.actor_version,
        critic=predictor,
        shield=runtime_shield,
        metrics={},
        fallback_triggered=0,
        full_physics_enabled=True,
    )
    assert_runtime_modules_active(
        pre_manifest,
        require_critic_backend=require_critic_backend,
        require_critic_calls=False,
        require_shield_profile=require_shield_profile or shield_profile,
    )
    services = PlannerServices(
        actor=actor_service,
        critic=predictor,
        static_validator=StaticRuleValidator(),
        surrogate=None,
        runtime_shield=runtime_shield,
    )
    if use_surrogate:
        services.surrogate = FastSurrogateScreen()
        services.surrogate.load(case["_surrogate_ckpt"])
    else:
        services.surrogate = None
    planner = LocalExecutionPlanner(services=services, actor_top_k=5, runtime_top_k=3)
    started_at = time.perf_counter()
    result = planner.run_case(case, search_mutation_steps=search_mutation_steps)
    runtime_seconds = time.perf_counter() - started_at
    metrics = extract_run_metrics(case["task_snapshot"], result["plan"], result["eval_result"], runtime_seconds, predictor)
    module_stats = dict(result["module_stats"])
    active_manifest = build_active_module_manifest(
        method_name=method_name,
        expected_critic="hybrid_lora_risk_aware",
        expected_shield_profile=shield_profile,
        actor_version=actor_service.actor_version,
        critic=predictor,
        shield=services.runtime_shield,
        metrics=metrics,
        fallback_triggered=int(module_stats.get("fallback_triggered", 0)),
        full_physics_enabled=True,
    )
    assert_runtime_modules_active(
        active_manifest,
        require_critic_backend=require_critic_backend,
        require_critic_calls=require_critic_calls,
        require_shield_profile=require_shield_profile or shield_profile,
    )
    metrics.update(
        {
            "shield_filtered_count": int(module_stats.get("shield_filtered_count", 0)),
            "shield_veto_count": int(module_stats.get("shield_veto_count", 0)),
            "veto_rate": float(module_stats.get("shield_veto_count", 0) / max(metrics.get("planned_task_count", 1), 1)),
            "fallback_rate": float(module_stats.get("fallback_triggered", 0) / max(metrics.get("planned_task_count", 1), 1)),
            "actor_version": actor_service.actor_version,
            "critic_version": predictor.score_semantics if predictor else "disabled",
            "shield_version": RuntimeSafetyShield.VERSION,
            "shield_profile": str(module_stats.get("shield_profile", shield_profile)),
            "surrogate_version": services.surrogate.surrogate_version if services.surrogate is not None else "disabled",
            "surrogate_enabled": bool(use_surrogate),
            "critic_intervention_rate": float(metrics.get("critic_intervention_rate", 0.0)),
            "critic_veto_rate": float(metrics.get("critic_veto_rate", 0.0)),
            "shield_action_breakdown": dict(module_stats.get("action_breakdown", {})),
            "shield_veto_reason_breakdown": dict(module_stats.get("veto_reason_breakdown", {})),
            "active_module_manifest": active_manifest,
        }
    )
    return {
        "run_id": f"{case['case_id']}__{method_name}",
        "case_id": case["case_id"],
        "system_name": case["system_name"],
        "system_type": case["system_type"],
        "seed": case["seed"],
        "feeder_group": case.get("feeder_group"),
        "method_name": method_name,
        "task_snapshot_sha": case["task_snapshot_sha"],
        "candidate_snapshot_sha": case["candidate_snapshot_sha"],
        "task_definition": case["task_definition"],
        "benchmark_mode": case["benchmark_mode"],
        "metrics": metrics,
        "selected_plan": [
            summarize_candidate(task, result["plan"][int(task["task_id"])], int(case["eval_total_slots"]))
            for task in sorted(case["task_snapshot"], key=lambda item: int(item["task_id"]))
        ],
        "search_trace": result["search_trace"],
        "planner_trace": result["planner_trace"],
        "candidate_trace": result.get("candidate_trace", []),
        "intervention_examples": result.get("intervention_examples", []),
        "manifest": {
            "seed": int(case["seed"]),
            "feeder_group": case.get("feeder_group"),
            "task_snapshot_sha": case["task_snapshot_sha"],
            "candidate_snapshot_sha": case["candidate_snapshot_sha"],
            "actor_version": actor_service.actor_version,
            "critic_version": predictor.score_semantics if predictor else "disabled",
            "shield_version": RuntimeSafetyShield.VERSION,
            "shield_profile": str(module_stats.get("shield_profile", shield_profile)),
            "surrogate_version": services.surrogate.surrogate_version if services.surrogate is not None else "disabled",
            "task_definition": case["task_definition"],
            "benchmark_mode": case["benchmark_mode"],
            "llm_enabled": bool(metrics["llm_enabled"]),
            "critic_intervention_rate": float(metrics.get("critic_intervention_rate", 0.0)),
            "veto_rate": float(metrics.get("veto_rate", 0.0)),
            "fallback_rate": float(metrics.get("fallback_rate", 0.0)),
            "active_module_manifest": active_manifest,
        },
        "active_module_manifest": active_manifest,
    }


def planner_rows_from_runs(run_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for run in run_results:
        metrics = run["metrics"]
        rows.append(
            {
                "case_id": run["case_id"],
                "seed": run["seed"],
                "method_name": run["method_name"],
                "total_reward": safe_float(metrics["total_reward"]),
                "convergence_ratio": safe_float(metrics["convergence_ratio"]),
                "power_flow_success_rate": safe_float(metrics["power_flow_success_rate"]),
                "avg_voltage_deviation": safe_float(metrics["avg_voltage_deviation"]),
                "important_voltage_deviation": safe_float(metrics["important_voltage_deviation"]),
                "voltage_violations": safe_int(metrics["voltage_violations"]),
                "line_overloads": safe_int(metrics["line_overloads"]),
                "max_line_loading": safe_float(metrics["max_line_loading"]),
                "avg_loading": safe_float(metrics.get("avg_loading", 0.0)),
                "task_completion_ratio": safe_float(metrics["task_completion_ratio"]),
                "runtime_seconds": safe_float(metrics["runtime_seconds"]),
                "critic_intervention_rate": safe_float(metrics.get("critic_intervention_rate", 0.0)),
                "veto_rate": safe_float(metrics.get("veto_rate", 0.0)),
                "fallback_rate": safe_float(metrics.get("fallback_rate", 0.0)),
                "shield_filtered_count": safe_int(metrics.get("shield_filtered_count", 0)),
                "shield_veto_count": safe_int(metrics.get("shield_veto_count", 0)),
                "llm_enabled": bool(metrics["llm_enabled"]),
                "actor_version": str(metrics.get("actor_version", "")),
                "critic_version": str(metrics.get("critic_version", "")),
                "shield_profile": str(metrics.get("shield_profile", "")),
                "surrogate_version": str(metrics.get("surrogate_version", "")),
                "shield_action_breakdown": json.dumps(metrics.get("shield_action_breakdown", {}), ensure_ascii=False),
                "shield_veto_reason_breakdown": json.dumps(metrics.get("shield_veto_reason_breakdown", {}), ensure_ascii=False),
            }
        )
    return rows


def maybe_load_run(run_path: Path) -> Optional[Dict[str, Any]]:
    if not run_path.exists():
        return None
    return json.loads(run_path.read_text(encoding="utf-8"))


def summarize_planner(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    by_method: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        by_method.setdefault(str(row["method_name"]), []).append(row)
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
        "veto_rate",
        "fallback_rate",
        "shield_filtered_count",
    ]
    for method_name, items in by_method.items():
        summary[method_name] = {key: safe_mean(items, key) for key in metric_keys}
    return summary


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = output_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    from benchmark.evaluate_llm_risk_critic_upgrade import scorer_level_results  # noqa: E402

    scorer_rows = scorer_level_results(args.critic_dataset, args.old_ckpt, args.new_ckpt)
    cases = build_cases(args.data_dir, args.planner_seeds, args.candidate_policy)
    for case in cases:
        case["_surrogate_ckpt"] = args.surrogate_ckpt

    run_results: List[Dict[str, Any]] = []
    for case in cases:
        baseline_specs = [
            ("rl_only_legacy_planner", "rl_only_local_search", args.old_ckpt),
            ("old_physics_aware_plus_rl", "hybrid_lora_risk_aware", args.old_ckpt),
        ]
        for public_name, planner_method, ckpt in baseline_specs:
            run_path = runs_dir / f"{case['case_id']}__{public_name}.json"
            cached = maybe_load_run(run_path)
            if cached is not None:
                run_results.append(cached)
                continue
            run = run_case_method(case, planner_method, args.search_mutation_steps, ckpt)
            metrics = run["metrics"]
            payload = {
                **run,
                "run_id": f"{case['case_id']}__{public_name}",
                "method_name": public_name,
                "metrics": {
                    **metrics,
                    "actor_version": "legacy_q_like_scorer",
                    "critic_version": metrics.get("llm_score_semantics", "disabled"),
                    "shield_version": "legacy_prefilter",
                    "surrogate_version": "disabled",
                    "veto_rate": float(metrics.get("critic_veto_rate", 0.0)),
                    "fallback_rate": 0.0,
                    "shield_filtered_count": int(metrics.get("static_candidate_rejections", 0) + metrics.get("prefilter_candidate_rejections", 0)),
                },
                "manifest": {
                    "seed": int(case["seed"]),
                    "feeder_group": case.get("feeder_group"),
                    "task_snapshot_sha": case["task_snapshot_sha"],
                    "candidate_snapshot_sha": case["candidate_snapshot_sha"],
                    "actor_version": "legacy_q_like_scorer",
                    "critic_version": metrics.get("llm_score_semantics", "disabled"),
                    "shield_version": "legacy_prefilter",
                    "surrogate_version": "disabled",
                    "task_definition": case["task_definition"],
                    "benchmark_mode": case["benchmark_mode"],
                    "llm_enabled": bool(metrics["llm_enabled"]),
                    "critic_intervention_rate": float(metrics.get("critic_intervention_rate", 0.0)),
                    "veto_rate": float(metrics.get("critic_veto_rate", 0.0)),
                    "fallback_rate": 0.0,
                },
            }
            run_results.append(payload)
            run_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        upgraded_specs = [
            ("actor_old_critic_shield", args.old_ckpt, False),
            ("actor_critic_v2_shield", args.new_ckpt, False),
            ("actor_critic_v2_shield_surrogate", args.new_ckpt, True),
        ]
        for public_name, critic_ckpt, use_surrogate in upgraded_specs:
            run_path = runs_dir / f"{case['case_id']}__{public_name}.json"
            cached = maybe_load_run(run_path)
            if cached is not None:
                run_results.append(cached)
                continue
            payload = run_upgraded_case(
                case=case,
                method_name=public_name,
                actor_ckpt=args.actor_ckpt,
                critic_ckpt=critic_ckpt,
                use_surrogate=use_surrogate,
                search_mutation_steps=args.search_mutation_steps,
            )
            payload["run_id"] = f"{case['case_id']}__{public_name}"
            run_results.append(payload)
            run_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    planner_rows = planner_rows_from_runs(run_results)
    write_csv(output_dir / "planner_level_results.csv", planner_rows)
    write_csv(output_dir / "scorer_level_results.csv", scorer_rows)

    actor_training_summary = json.loads((Path(args.actor_ckpt) / "training_summary.json").read_text(encoding="utf-8"))
    surrogate_training_summary = json.loads((Path(args.surrogate_ckpt) / "training_summary.json").read_text(encoding="utf-8"))
    module_rows = [
        actor_module_results(actor_training_summary),
        critic_module_results(scorer_rows, "old_physics_aware_critic"),
        critic_module_results(scorer_rows, "critic_v2"),
        surrogate_module_results(surrogate_training_summary),
        shield_module_results(planner_rows),
    ]
    write_csv(output_dir / "module_level_results.csv", module_rows)

    planner_summary = summarize_planner(planner_rows)
    paired = {
        "actor_old_critic_shield_vs_old": paired_record(planner_rows, "actor_old_critic_shield", "old_physics_aware_plus_rl"),
        "actor_critic_v2_shield_vs_old": paired_record(planner_rows, "actor_critic_v2_shield", "old_physics_aware_plus_rl"),
        "actor_critic_v2_shield_vs_rl_only": paired_record(planner_rows, "actor_critic_v2_shield", "rl_only_legacy_planner"),
        "actor_critic_v2_shield_surrogate_vs_actor_critic_v2_shield": paired_record(
            planner_rows,
            "actor_critic_v2_shield_surrogate",
            "actor_critic_v2_shield",
        ),
    }
    stage2_gate = {
        "pair_accuracy_gate": float(next(row["pair_accuracy"] for row in scorer_rows if row["model_name"] == "critic_v2")) > 0.55,
        "auc_gate": float(next(row["auc"] for row in scorer_rows if row["model_name"] == "critic_v2")) > 0.60,
        "not_weaker_than_old": paired["actor_critic_v2_shield_vs_old"]["losses"] == 0,
        "not_behind_rl_only": paired["actor_critic_v2_shield_vs_rl_only"]["losses"] <= paired["actor_critic_v2_shield_vs_rl_only"]["wins"],
    }
    summary = {
        "task_definition": "30-day maintenance scheduling",
        "benchmark_mode": "7-day proxy benchmark for 30-day planning",
        "metric_definition_version": METRIC_DEFINITION_VERSION,
        "planner_seeds": list(args.planner_seeds),
        "planner_summary": planner_summary,
        "paired": paired,
        "stage2_gate": stage2_gate,
        "module_rows": module_rows,
        "scorer_rows": scorer_rows,
    }
    (output_dir / "framework_upgrade_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
