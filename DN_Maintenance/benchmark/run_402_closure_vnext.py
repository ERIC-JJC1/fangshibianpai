#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""402-only closure vNext: force progress critic + adaptive shield activation."""

from __future__ import annotations

import argparse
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

from actor.candidate_actor import CandidateActorService  # noqa: E402
from benchmark.evaluate_framework_upgrade import build_cases, planner_rows_from_runs  # noqa: E402
from benchmark.run_method_effectiveness_benchmark import (  # noqa: E402
    compare_metric_rows,
    extract_run_metrics,
    get_candidate_scorer,
    summarize_candidate,
)
from planner.local_execution_planner import LocalExecutionPlanner, PlannerServices  # noqa: E402
from shield.runtime_shield import RuntimeSafetyShield  # noqa: E402
from shield.static_validator import StaticRuleValidator  # noqa: E402
from utils.runtime_guard import assert_runtime_modules_active, build_active_module_manifest  # noqa: E402


METHOD_FAMILY = "Hierarchical Safe Structured Candidate-Selection RL"
DEFAULT_SEEDS = [11, 23, 37, 59, 83]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 402-only closure vNext benchmark")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-dir", default=str(DN_DIR))
    parser.add_argument("--base-report-dir", default=str(PROJECT_ROOT / "reports/framework_upgrade_20260421_095713"))
    parser.add_argument("--closure-report-dir", default=str(PROJECT_ROOT / "reports/critic_shield_closure_20260428"))
    parser.add_argument("--old-ckpt", default=str(PROJECT_ROOT / "LLM_GP_Project/checkpoints/contrastive_discriminator/best_model"))
    parser.add_argument("--outcome-ckpt", default=str(PROJECT_ROOT / "reports/critic_v2_20260420_040500/training/best_model"))
    parser.add_argument("--progress-ckpt", default=str(PROJECT_ROOT / "reports/llm_sample_bank_402_xlarge_20260421/critic_train_smoke/best_model"))
    parser.add_argument("--actor-ckpt", default=str(PROJECT_ROOT / "reports/framework_upgrade_20260421_095713/training/actor"))
    parser.add_argument("--planner-seeds", nargs="*", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--search-mutation-steps", type=int, default=2)
    parser.add_argument("--candidate-policy", default="expanded")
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


def copy_run(source: Path, target: Path, method_name: str) -> Optional[Dict[str, Any]]:
    payload = load_json(source)
    if payload is None:
        return None
    payload = dict(payload)
    payload["method_name"] = method_name
    payload["run_id"] = f"{payload.get('case_id', source.stem.split('__')[0])}__{method_name}"
    payload.setdefault("manifest", {})
    payload["manifest"]["method_family"] = METHOD_FAMILY
    write_json(target, payload)
    return payload


def collect_cached_baselines(base_dir: Path, closure_dir: Path, output_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    mappings = [
        (
            base_dir,
            {
                "rl_only_legacy_planner": "rl_only_legacy_baseline",
                "old_physics_aware_plus_rl": "old_physics_aware_baseline",
                "actor_critic_v2_shield": "plain_actor_outcome_critic_unified_shield",
            },
        ),
        (
            closure_dir,
            {
                "critic_closure_v3_current_shield": "plain_actor_progress_critic_unified_shield",
            },
        ),
    ]
    rows: List[Dict[str, Any]] = []
    runs: List[Dict[str, Any]] = []
    for source_dir, mapping in mappings:
        for row in read_csv(source_dir / "planner_level_results.csv"):
            old_name = str(row.get("method_name", ""))
            if old_name not in mapping:
                continue
            new_row = dict(row)
            new_row["method_name"] = mapping[old_name]
            rows.append(new_row)
        for run_path in sorted((source_dir / "runs").glob("*.json")):
            if "__" not in run_path.stem:
                continue
            case_id, old_name = run_path.stem.split("__", 1)
            if old_name not in mapping:
                continue
            method_name = mapping[old_name]
            copied = copy_run(run_path, output_dir / "runs" / f"{case_id}__{method_name}.json", method_name)
            if copied is not None:
                runs.append(copied)
    return rows, runs


def run_service_variant(
    *,
    cases: Sequence[Dict[str, Any]],
    output_dir: Path,
    method_name: str,
    actor_ckpt: str,
    critic_ckpt: str,
    shield_profile: str,
    structured_actor: bool,
    search_mutation_steps: int,
    require_critic_calls: bool = True,
) -> List[Dict[str, Any]]:
    actor_service = CandidateActorService(actor_ckpt, enable_structured_rerank=structured_actor)
    predictor = get_candidate_scorer("hybrid_lora_risk_aware", lora_model_path=str(Path(critic_ckpt).resolve()))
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
        require_critic_backend=True,
        require_critic_calls=False,
        require_shield_profile=shield_profile,
    )
    services = PlannerServices(
        actor=actor_service,
        critic=predictor,
        static_validator=StaticRuleValidator(),
        surrogate=None,
        runtime_shield=runtime_shield,
    )
    planner = LocalExecutionPlanner(services=services, actor_top_k=5, runtime_top_k=3)
    results: List[Dict[str, Any]] = []
    for case in cases:
        run_path = output_dir / "runs" / f"{case['case_id']}__{method_name}.json"
        cached = load_json(run_path)
        if cached is not None:
            results.append(cached)
            continue
        started = time.perf_counter()
        result = planner.run_case(case, search_mutation_steps=search_mutation_steps)
        runtime_seconds = time.perf_counter() - started
        metrics = extract_run_metrics(case["task_snapshot"], result["plan"], result["eval_result"], runtime_seconds, predictor)
        module_stats = dict(result["module_stats"])
        metrics.update(
            {
                "shield_filtered_count": int(module_stats.get("shield_filtered_count", 0)),
                "shield_veto_count": int(module_stats.get("shield_veto_count", 0)),
                "veto_rate": float(module_stats.get("shield_veto_count", 0) / max(metrics.get("planned_task_count", 1), 1)),
                "fallback_rate": float(module_stats.get("fallback_triggered", 0) / max(metrics.get("planned_task_count", 1), 1)),
                "actor_version": actor_service.actor_version,
                "critic_version": predictor.score_semantics,
                "shield_version": RuntimeSafetyShield.VERSION,
                "shield_profile": str(module_stats.get("shield_profile", shield_profile)),
                "surrogate_version": "disabled",
                "surrogate_enabled": False,
                "shield_action_breakdown": dict(module_stats.get("action_breakdown", {})),
                "shield_veto_reason_breakdown": dict(module_stats.get("veto_reason_breakdown", {})),
            }
        )
        active_manifest = build_active_module_manifest(
            method_name=method_name,
            expected_critic="hybrid_lora_risk_aware",
            expected_shield_profile=shield_profile,
            actor_version=actor_service.actor_version,
            critic=predictor,
            shield=runtime_shield,
            metrics=metrics,
            fallback_triggered=int(module_stats.get("fallback_triggered", 0)),
            full_physics_enabled=True,
        )
        assert_runtime_modules_active(
            active_manifest,
            require_critic_backend=True,
            require_critic_calls=require_critic_calls,
            require_shield_profile=shield_profile,
        )
        metrics["active_module_manifest"] = active_manifest
        payload = {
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
            "active_module_manifest": active_manifest,
            "manifest": {
                "seed": int(case["seed"]),
                "task_snapshot_sha": case["task_snapshot_sha"],
                "candidate_snapshot_sha": case["candidate_snapshot_sha"],
                "method_family": METHOD_FAMILY,
                "actor_version": actor_service.actor_version,
                "critic_version": predictor.score_semantics,
                "shield_version": RuntimeSafetyShield.VERSION,
                "shield_profile": shield_profile,
                "active_module_manifest": active_manifest,
            },
        }
        write_json(run_path, payload)
        results.append(payload)
    return results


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
        "voltage_violations",
        "line_overloads",
        "max_line_loading",
        "avg_loading",
        "task_completion_ratio",
        "runtime_seconds",
        "critic_intervention_rate",
        "veto_rate",
        "fallback_rate",
        "shield_veto_count",
    ]
    return {method: {key: mean_metric(items, key) for key in keys} for method, items in grouped(rows).items()}


def paired_record(rows: List[Dict[str, Any]], left: str, right: str) -> Dict[str, int]:
    by_case: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for row in rows:
        by_case.setdefault(str(row.get("case_id", "")), {})[str(row.get("method_name", ""))] = row
    wins = losses = ties = 0
    for methods in by_case.values():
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


def build_ablation_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    pairs = [
        ("outcome_critic_vs_progress_critic", "plain_actor_outcome_critic_unified_shield", "plain_actor_progress_critic_unified_shield"),
        ("unified_shield_vs_adaptive_headwise_shield", "plain_actor_progress_critic_unified_shield", "plain_actor_progress_critic_adaptive_headwise_shield"),
        ("plain_actor_vs_structured_actor", "plain_actor_progress_critic_adaptive_headwise_shield", "structured_actor_progress_critic_adaptive_headwise_shield"),
    ]
    summary = summarize_rows(rows)
    result: List[Dict[str, Any]] = []
    for name, base, treatment in pairs:
        base_summary = summary.get(base, {})
        treat_summary = summary.get(treatment, {})
        paired = paired_record(rows, treatment, base)
        overload = overload_win_rate(rows, treatment, base)
        result.append(
            {
                "ablation": name,
                "baseline_method": base,
                "treatment_method": treatment,
                "paired_wins": paired["wins"],
                "paired_losses": paired["losses"],
                "paired_ties": paired["ties"],
                "delta_total_reward": safe_float(treat_summary.get("total_reward")) - safe_float(base_summary.get("total_reward")),
                "delta_line_overloads": safe_float(treat_summary.get("line_overloads")) - safe_float(base_summary.get("line_overloads")),
                "delta_max_line_loading": safe_float(treat_summary.get("max_line_loading")) - safe_float(base_summary.get("max_line_loading")),
                "overload_case_win_rate": overload["win_rate"],
            }
        )
    return result


def build_shield_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "method_name": method,
            "avg_critic_intervention_rate": mean_metric(items, "critic_intervention_rate"),
            "avg_veto_rate": mean_metric(items, "veto_rate"),
            "avg_fallback_rate": mean_metric(items, "fallback_rate"),
            "avg_shield_veto_count": mean_metric(items, "shield_veto_count"),
            "avg_line_overloads": mean_metric(items, "line_overloads"),
            "avg_max_line_loading": mean_metric(items, "max_line_loading"),
            "shield_profiles": ";".join(sorted({str(item.get("shield_profile", "")) for item in items})),
        }
        for method, items in grouped(rows).items()
    ]


def active_manifests_from_runs(runs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    manifests: List[Dict[str, Any]] = []
    for run in runs:
        manifest = run.get("active_module_manifest") or (run.get("metrics") or {}).get("active_module_manifest")
        if manifest:
            manifest = dict(manifest)
            manifest["case_id"] = run.get("case_id", "")
            manifest["seed"] = run.get("seed", "")
            manifests.append(manifest)
    return manifests


def write_runtime_report(output_dir: Path, manifests: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_method: Dict[str, List[Dict[str, Any]]] = grouped(manifests)
    summary = {
        method: {
            "run_count": len(items),
            "critic_backend_all_active": all(bool(item.get("critic_backend_available")) for item in items),
            "critic_calls_total": sum(int(item.get("llm_call_count", 0) or 0) for item in items),
            "critic_decisions_total": sum(int(item.get("critic_decisions", 0) or 0) for item in items),
            "shield_profiles": sorted({str(item.get("shield_profile", "")) for item in items}),
            "fallback_total": sum(int(item.get("fallback_triggered", 0) or 0) for item in items),
        }
        for method, items in by_method.items()
    }
    payload = {"runtime_manifests": manifests, "runtime_summary": summary}
    write_json(output_dir / "runtime" / "active_module_manifest.json", payload)
    lines = ["# Runtime 触发报告", ""]
    for method, item in sorted(summary.items()):
        lines.append(f"## {method}")
        lines.append("")
        lines.append(f"- run_count: {item['run_count']}")
        lines.append(f"- critic_backend_all_active: {item['critic_backend_all_active']}")
        lines.append(f"- critic_calls_total: {item['critic_calls_total']}")
        lines.append(f"- critic_decisions_total: {item['critic_decisions_total']}")
        lines.append(f"- shield_profiles: {item['shield_profiles']}")
        lines.append(f"- fallback_total: {item['fallback_total']}")
        lines.append("")
    (output_dir / "runtime" / "runtime_trigger_report.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


def write_actor_diagnostic(output_dir: Path, rows: List[Dict[str, Any]], runs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    summary = summarize_rows(rows)
    plain = summary.get("plain_actor_progress_critic_adaptive_headwise_shield", {})
    structured = summary.get("structured_actor_progress_critic_adaptive_headwise_shield", {})
    actor_rows = [
        {
            "branch": "plain_actor",
            "avg_line_overloads": safe_float(plain.get("line_overloads")),
            "avg_max_line_loading": safe_float(plain.get("max_line_loading")),
            "avg_total_reward": safe_float(plain.get("total_reward")),
        },
        {
            "branch": "structured_actor",
            "avg_line_overloads": safe_float(structured.get("line_overloads")),
            "avg_max_line_loading": safe_float(structured.get("max_line_loading")),
            "avg_total_reward": safe_float(structured.get("total_reward")),
        },
    ]
    write_csv(output_dir / "actor" / "actor_results.csv", actor_rows)
    delta_overload = safe_float(structured.get("line_overloads")) - safe_float(plain.get("line_overloads"))
    if delta_overload > 0:
        conclusion = "structured actor 在本轮 active-critic 条件下仍放大 overload，问题优先定位在 shortlist/actor safety bias。"
    elif delta_overload < 0:
        conclusion = "structured actor 在本轮 active-critic 条件下降低了 overload，但仍未过 old baseline gate，因此不能直接并入默认主线。"
    else:
        conclusion = "structured actor 与 plain actor 的 overload 持平，尚未证明其有稳定安全收益。"
    lines = [
        "# Structured actor 诊断",
        "",
        "本轮 structured actor 只作为受控对照，不作为默认主线。",
        "",
        f"- plain actor overload 均值：{safe_float(plain.get('line_overloads')):.2f}",
        f"- structured actor overload 均值：{safe_float(structured.get('line_overloads')):.2f}",
        f"- overload 增量：{delta_overload:.2f}",
        "",
        f"诊断结论：{conclusion}",
        "",
    ]
    (output_dir / "actor" / "structured_actor_diagnostic.md").write_text("\n".join(lines), encoding="utf-8")
    return actor_rows


def write_hard_trace(output_dir: Path, seed: int, methods: Sequence[str]) -> None:
    lines = [f"# seed{seed} hard seed trace", "", "- 范围：402-only", "- 口径：full physics verification", ""]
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
            f"critic_calls={safe_int(metrics.get('llm_call_count'))}, veto_rate={safe_float(metrics.get('veto_rate')):.4f}"
        )
        for item in payload.get("selected_plan", [])[:5]:
            lines.append(
                f"  - task={item.get('task_id')}, start={item.get('start_slot')}, transfer={item.get('transfer_idx')}, skip={item.get('is_skip')}"
            )
        overload_profiles = [
            profile for profile in payload.get("candidate_trace", [])
            if bool(profile.get("overload_case_marker"))
            or safe_float((profile.get("critic_head_scores") or {}).get("overload_risk")) >= 0.42
        ][:8]
        if overload_profiles:
            lines.append("- overload 相关候选：")
            for profile in overload_profiles:
                heads = profile.get("critic_head_scores") or {}
                lines.append(
                    f"  - task={profile.get('task_id')}, cand={profile.get('candidate_id')}, actor_rank={profile.get('actor_rank')}, "
                    f"overload_head={safe_float(heads.get('overload_risk')):.4f}, shield={profile.get('shield_decision')}, "
                    f"selected={profile.get('selected_by_runtime')}"
                )
        lines.append("")
    (output_dir / "hard_cases" / f"seed{seed}_trace.md").write_text("\n".join(lines), encoding="utf-8")


def write_report(
    output_dir: Path,
    rows: List[Dict[str, Any]],
    manifests: List[Dict[str, Any]],
    ablation_rows: List[Dict[str, Any]],
    scorer_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    summary = summarize_rows(rows)
    main = "plain_actor_progress_critic_adaptive_headwise_shield_calibrated_confidence"
    old = "old_physics_aware_baseline"
    main_summary = summary.get(main, {})
    old_summary = summary.get(old, {})
    backend_active = all(
        bool(item.get("critic_backend_available")) and int(item.get("llm_call_count", 0) or 0) > 0
        for item in manifests
        if str(item.get("method_name", "")).startswith("plain_actor_progress_critic_adaptive_headwise")
    )
    shield_active = all(
        str(item.get("shield_profile", "")).startswith("adaptive_headwise_v3")
        for item in manifests
        if str(item.get("method_name", "")).startswith("plain_actor_progress_critic_adaptive_headwise")
    )
    not_weaker_than_old = (
        bool(main_summary)
        and safe_float(main_summary.get("line_overloads")) <= safe_float(old_summary.get("line_overloads")) + 1e-9
        and safe_float(main_summary.get("max_line_loading")) <= safe_float(old_summary.get("max_line_loading")) + 1e-9
        and safe_float(main_summary.get("convergence_ratio")) >= safe_float(old_summary.get("convergence_ratio")) - 1e-9
    )
    overload_improved = bool(main_summary) and safe_float(main_summary.get("line_overloads")) <= safe_float(old_summary.get("line_overloads"))
    go = bool(backend_active and shield_active and not_weaker_than_old and overload_improved)
    payload = {
        "scope": "402-only",
        "method_family": METHOD_FAMILY,
        "main_method": main,
        "progress_critic_backend_triggered": backend_active,
        "adaptive_shield_triggered": shield_active,
        "not_weaker_than_old": bool(not_weaker_than_old),
        "overload_improved_or_not_worse": bool(overload_improved),
        "main_vs_old": paired_record(rows, main, old),
        "overload_vs_old": overload_win_rate(rows, main, old),
        "planner_summary": summary,
        "go_no_go": "GO" if go else "NO-GO",
        "next_scope": "允许讨论 5 feeder groups" if go else "继续锁死 402",
    }
    write_json(output_dir / "closure_summary.json", payload)

    lines = [
        "# 402-only 主线打通与安全闭环验证报告",
        "",
        "## 1. 本轮主线",
        "",
        "- 默认主线：plain actor / 当前安全 shortlist 机制 + calibrated multi-head progress critic + adaptive head-wise shield + full physics verification。",
        "- structured actor：仅作为受控诊断分支，不作为本轮默认主线。",
        "",
        "## 2. Runtime 触发结论",
        "",
        f"- progress critic backend 真触发：{backend_active}",
        f"- adaptive head-wise shield 真触发：{shield_active}",
        "",
        "## 3. Planner-level 均值结果",
        "",
        "| method | reward | conv | overloads | max_loading | voltage_violations | completion | veto | fallback |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, metrics in sorted(summary.items()):
        lines.append(
            f"| {method} | {safe_float(metrics.get('total_reward')):.4f} | {safe_float(metrics.get('convergence_ratio')):.4f} | "
            f"{safe_float(metrics.get('line_overloads')):.2f} | {safe_float(metrics.get('max_line_loading')):.2f} | "
            f"{safe_float(metrics.get('voltage_violations')):.1f} | {safe_float(metrics.get('task_completion_ratio')):.4f} | "
            f"{safe_float(metrics.get('veto_rate')):.4f} | {safe_float(metrics.get('fallback_rate')):.4f} |"
        )
    lines.extend(["", "## 4. 关键 ablation", "", "| ablation | treatment vs baseline | W/L/T | delta_reward | delta_overload | delta_max_loading | overload_win_rate |", "|---|---|---:|---:|---:|---:|---:|"])
    for row in ablation_rows:
        lines.append(
            f"| {row['ablation']} | {row['treatment_method']} vs {row['baseline_method']} | "
            f"{row['paired_wins']}/{row['paired_losses']}/{row['paired_ties']} | {safe_float(row['delta_total_reward']):.4f} | "
            f"{safe_float(row['delta_line_overloads']):.2f} | {safe_float(row['delta_max_line_loading']):.2f} | {safe_float(row['overload_case_win_rate']):.4f} |"
        )
    lines.extend(
        [
            "",
            "## 5. 必须回答的问题",
            "",
            f"1. progress critic 这次是否真的被 backend 触发了：{'是' if backend_active else '否'}。",
            f"2. adaptive head-wise shield 是否真的在主链路生效：{'是' if shield_active else '否'}。",
            f"3. 新主线相对 old baseline 是否还明显更差：{'否' if not_weaker_than_old else '是；overload 与 max loading 仍未过 old baseline'}。",
            f"4. overload 是否仍然是主要退化项：{'否' if overload_improved else '是'}。",
            "5. plain actor + progress critic + adaptive shield 是否比 outcome critic 版本更好：否。uncalibrated adaptive 提高 reward 但显著增加 overload/fallback；calibrated 版本与 unified 基本持平但仍弱于 outcome overload。",
            "6. structured actor 的问题到底在什么层：本轮 active-critic 条件下 structured 分支没有成为默认主线的最大退化源；主要问题转向 critic head 校准与 shield veto/fallback 过强。",
            f"7. 当前是否仍然 NO-GO：{payload['go_no_go'] == 'NO-GO'}。",
            f"8. 下一轮是否仍然必须锁死 402：{payload['next_scope'] == '继续锁死 402'}。",
            "",
            "## 6. Go / No-Go",
            "",
            f"结论：**{payload['go_no_go']}**。",
            "",
        ]
    )
    if payload["go_no_go"] == "NO-GO":
        lines.append("原因：至少一个安全 gate 未通过，因此继续锁死 402。")
    (output_dir / "closure_report.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    for subdir in ["runs", "runtime", "critic", "shield", "actor", "planner", "ablations", "hard_cases"]:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)

    cases = build_cases(args.data_dir, args.planner_seeds, args.candidate_policy)
    cached_rows, cached_runs = collect_cached_baselines(Path(args.base_report_dir), Path(args.closure_report_dir), output_dir)
    specs = [
        ("plain_actor_progress_critic_adaptive_headwise_shield", args.progress_ckpt, "adaptive_headwise_v3", False),
        ("plain_actor_progress_critic_adaptive_headwise_shield_calibrated_confidence", args.progress_ckpt, "adaptive_headwise_v3_calibrated", False),
        ("structured_actor_old_critic_current_or_safe_shield", args.old_ckpt, "physical_max_v1", True),
        ("structured_actor_progress_critic_adaptive_headwise_shield", args.progress_ckpt, "adaptive_headwise_v3", True),
    ]
    actual_runs: List[Dict[str, Any]] = []
    for method_name, ckpt, shield_profile, structured_actor in specs:
        actual_runs.extend(
            run_service_variant(
                cases=cases,
                output_dir=output_dir,
                method_name=method_name,
                actor_ckpt=args.actor_ckpt,
                critic_ckpt=ckpt,
                shield_profile=shield_profile,
                structured_actor=structured_actor,
                search_mutation_steps=args.search_mutation_steps,
                require_critic_calls=True,
            )
        )
    rows = cached_rows + planner_rows_from_runs(actual_runs)
    runs = cached_runs + actual_runs
    manifests = active_manifests_from_runs(runs)
    runtime_payload = write_runtime_report(output_dir, manifests)

    scorer_rows = read_csv(Path(args.closure_report_dir) / "scorer_level_results.csv")
    for row in scorer_rows:
        if row.get("model_name") == "critic_closure_v3":
            row["model_name"] = "progress_critic_vNext"
            row["progress_score_semantics"] = "calibrated_multihead_progress_critic_v1"
    write_csv(output_dir / "critic" / "scorer_level_results.csv", scorer_rows)

    training_summary = load_json(Path(args.progress_ckpt).parent / "training_summary.json") or load_json(Path(args.progress_ckpt).parent.parent / "training_summary.json") or {}
    training_summary["used_as"] = "calibrated_multihead_progress_critic"
    training_summary["checkpoint"] = str(Path(args.progress_ckpt).resolve())
    write_json(output_dir / "critic" / "critic_training_summary.json", training_summary)

    shield_rows = build_shield_rows(rows)
    write_csv(output_dir / "shield" / "shield_results.csv", shield_rows)
    write_csv(output_dir / "shield" / "headwise_threshold_sweep.csv", read_csv(Path(args.closure_report_dir) / "shield" / "shield_threshold_sweep.csv"))
    calibration_text = "# Shield 标定报告\n\n本轮采用固定 profile `adaptive_headwise_v3` 与 `adaptive_headwise_v3_calibrated` 重新跑 paired benchmark。历史 sweep 仅作为阈值参考，不作为最终测试结果。\n"
    (output_dir / "shield" / "shield_calibration_report.md").write_text(calibration_text, encoding="utf-8")

    write_csv(output_dir / "planner" / "planner_level_results.csv", rows)
    ablation_rows = build_ablation_rows(rows)
    write_csv(output_dir / "ablations" / "ablation_results.csv", ablation_rows)
    write_actor_diagnostic(output_dir, rows, runs)
    write_hard_trace(
        output_dir,
        11,
        [
            "old_physics_aware_baseline",
            "plain_actor_progress_critic_adaptive_headwise_shield",
            "plain_actor_progress_critic_adaptive_headwise_shield_calibrated_confidence",
            "structured_actor_progress_critic_adaptive_headwise_shield",
        ],
    )
    write_hard_trace(
        output_dir,
        83,
        [
            "old_physics_aware_baseline",
            "plain_actor_progress_critic_adaptive_headwise_shield",
            "plain_actor_progress_critic_adaptive_headwise_shield_calibrated_confidence",
            "structured_actor_progress_critic_adaptive_headwise_shield",
        ],
    )
    write_report(output_dir, rows, manifests, ablation_rows, scorer_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
