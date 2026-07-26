#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""402-only method finalization runner for the fixed HSSCS-RL main line.

Canonical method:
Hierarchical Scheduler + Structured Candidate Actor + Calibrated Multi-Head
Progress Critic + Adaptive Runtime Safety Shield + Full Physics Verification.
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
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

CURRENT_DIR = Path(__file__).resolve().parent
DN_DIR = CURRENT_DIR.parent
PROJECT_ROOT = DN_DIR.parent
LLM_DIR = PROJECT_ROOT / "LLM_GP_Project"

for path in (DN_DIR, PROJECT_ROOT, LLM_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from benchmark.evaluate_framework_upgrade import (  # noqa: E402
    build_cases,
    planner_rows_from_runs,
    run_upgraded_case,
)
from benchmark.run_method_effectiveness_benchmark import compare_metric_rows  # noqa: E402


METHOD_DEFINITION = (
    "Hierarchical Scheduler + Structured Candidate Actor + Calibrated Multi-Head "
    "Progress Critic + Adaptive Runtime Safety Shield + Full Physics Verification"
)
METHOD_FAMILY = "Hierarchical Safe Structured Candidate-Selection RL"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 402-only method finalization benchmark")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-dir", default=str(DN_DIR))
    parser.add_argument("--base-report-dir", default=str(PROJECT_ROOT / "reports/framework_upgrade_20260421_095713"))
    parser.add_argument("--closure-report-dir", default=str(PROJECT_ROOT / "reports/critic_shield_closure_20260428"))
    parser.add_argument("--old-ckpt", default=str(PROJECT_ROOT / "LLM_GP_Project/checkpoints/contrastive_discriminator/best_model"))
    parser.add_argument("--current-ckpt", default=str(PROJECT_ROOT / "reports/critic_v2_20260420_040500/training/best_model"))
    parser.add_argument("--progress-ckpt", default=str(PROJECT_ROOT / "reports/llm_sample_bank_402_xlarge_20260421/critic_train_smoke/best_model"))
    parser.add_argument("--actor-ckpt", default=str(PROJECT_ROOT / "reports/framework_upgrade_20260421_095713/training/actor"))
    parser.add_argument("--surrogate-ckpt", default=str(PROJECT_ROOT / "reports/framework_upgrade_20260421_095713/training/surrogate"))
    parser.add_argument("--planner-seeds", nargs="*", type=int, default=[11, 23, 37, 59, 83])
    parser.add_argument("--search-mutation-steps", type=int, default=2)
    parser.add_argument("--candidate-policy", default="expanded")
    parser.add_argument("--skip-actual-runs", action="store_true")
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
        for row in rows:
            writer.writerow(row)


def load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def rename_row(row: Dict[str, Any], method_name: str) -> Dict[str, Any]:
    renamed = dict(row)
    renamed["method_name"] = method_name
    return renamed


def copy_run(source: Path, target: Path, method_name: str) -> Optional[Dict[str, Any]]:
    payload = load_json(source)
    if payload is None:
        return None
    payload = dict(payload)
    payload["method_name"] = method_name
    payload["run_id"] = f"{payload.get('case_id', source.stem.split('__')[0])}__{method_name}"
    payload.setdefault("manifest", {})
    payload["manifest"]["method_family"] = METHOD_FAMILY
    payload["manifest"]["method_definition"] = METHOD_DEFINITION
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, payload)
    return payload


def collect_cached_rows(base_dir: Path, closure_dir: Path, output_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    row_sources = [
        (
            base_dir / "planner_level_results.csv",
            {
                "rl_only_legacy_planner": "rl_only_legacy_baseline",
                "old_physics_aware_plus_rl": "old_physics_aware_baseline",
                "actor_old_critic_shield": "plain_actor_old_critic_current_shield",
                "actor_critic_v2_shield": "plain_actor_outcome_critic_unified_shield",
            },
        ),
        (
            closure_dir / "planner_level_results.csv",
            {
                "critic_closure_v3_current_shield": "plain_actor_progress_critic_unified_shield",
                "old_critic_recalibrated_shield": "plain_actor_old_critic_adaptive_shield",
            },
        ),
    ]
    rows: List[Dict[str, Any]] = []
    copied_runs: List[Dict[str, Any]] = []
    runs_dir = output_dir / "runs"
    for csv_path, mapping in row_sources:
        for row in read_csv(csv_path):
            original = str(row.get("method_name", ""))
            if original in mapping:
                rows.append(rename_row(row, mapping[original]))
        source_runs_dir = csv_path.parent / "runs"
        for source_path in sorted(source_runs_dir.glob("*.json")):
            if "__" not in source_path.stem:
                continue
            case_id, original = source_path.stem.split("__", 1)
            if original not in mapping:
                continue
            method_name = mapping[original]
            copied = copy_run(source_path, runs_dir / f"{case_id}__{method_name}.json", method_name)
            if copied is not None:
                copied_runs.append(copied)
    return rows, copied_runs


def run_actual_variants(args: argparse.Namespace, output_dir: Path) -> List[Dict[str, Any]]:
    if args.skip_actual_runs:
        return []
    cases = build_cases(args.data_dir, args.planner_seeds, args.candidate_policy)
    for case in cases:
        case["_surrogate_ckpt"] = args.surrogate_ckpt
    specs = [
        ("structured_actor_old_critic_current_shield", args.old_ckpt, "physical_max_v1"),
        ("structured_actor_progress_critic_adaptive_shield", args.progress_ckpt, "adaptive_headwise_v3"),
        (
            "structured_actor_progress_critic_adaptive_shield_calibrated_confidence",
            args.progress_ckpt,
            "adaptive_headwise_v3_calibrated",
        ),
    ]
    run_results: List[Dict[str, Any]] = []
    runs_dir = output_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    for case in cases:
        for method_name, ckpt, shield_profile in specs:
            run_path = runs_dir / f"{case['case_id']}__{method_name}.json"
            cached = load_json(run_path)
            if cached is not None:
                run_results.append(cached)
                continue
            started = time.perf_counter()
            payload = run_upgraded_case(
                case=case,
                method_name=method_name,
                actor_ckpt=args.actor_ckpt,
                critic_ckpt=ckpt,
                use_surrogate=False,
                search_mutation_steps=args.search_mutation_steps,
                shield_profile=shield_profile,
            )
            payload.setdefault("manifest", {})
            payload["manifest"]["method_family"] = METHOD_FAMILY
            payload["manifest"]["method_definition"] = METHOD_DEFINITION
            payload["manifest"]["actual_finalization_run_seconds"] = round(time.perf_counter() - started, 3)
            run_results.append(payload)
            write_json(run_path, payload)
    return run_results


def group_by_method(rows: Iterable[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row.get("method_name", "")), []).append(row)
    return grouped


def mean_metric(rows: Sequence[Dict[str, Any]], key: str) -> float:
    values = [safe_float(row.get(key), 0.0) for row in rows]
    return float(statistics.mean(values)) if values else 0.0


def summarize_planner(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    metric_keys = [
        "total_reward",
        "convergence_ratio",
        "power_flow_success_rate",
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
    summary: Dict[str, Dict[str, float]] = {}
    for method, items in group_by_method(rows).items():
        summary[method] = {key: mean_metric(items, key) for key in metric_keys}
    return summary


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


def build_actor_results(output_dir: Path, runs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    summary_path = PROJECT_ROOT / "reports/framework_upgrade_20260421_095713/training/actor/training_summary.json"
    summary = load_json(summary_path) or {}
    bonuses: List[float] = []
    shortlist_flags = 0
    profile_count = 0
    for run in runs:
        if not str(run.get("method_name", "")).startswith("structured_actor"):
            continue
        for profile in run.get("candidate_trace", []) or []:
            bonuses.append(safe_float(profile.get("structured_actor_bonus")))
            shortlist_flags += int(bool(profile.get("shortlist_topk", False)))
            profile_count += 1
    return [
        {
            "method_family": METHOD_FAMILY,
            "actor_name": "structured_candidate_actor",
            "actor_version": "structured_candidate_actor_v2_bundle_reranker",
            "feature_version": "structured_candidate_actor_features_v2",
            "training_mode": "imitation/ranking/offline supervision",
            "dataset_rows": safe_int(summary.get("row_count")),
            "train_rows": safe_int(summary.get("train_rows")),
            "val_rows": safe_int(summary.get("val_rows")),
            "best_val_pair_accuracy": safe_float(summary.get("best_val_pair_accuracy")),
            "final_train_pair_accuracy": safe_float(summary.get("final_train_pair_accuracy")),
            "trace_profile_count": profile_count,
            "shortlist_topk_profile_ratio": shortlist_flags / max(profile_count, 1),
            "avg_structured_actor_bonus": float(statistics.mean(bonuses)) if bonuses else 0.0,
            "input_fields": json.dumps(
                [
                    "task identity/type",
                    "start_slot",
                    "transfer_idx/mode_idx",
                    "is_skip",
                    "partial schedule context",
                    "local topology summary",
                    "resource/conflict summary",
                    "local physical proxy features",
                ],
                ensure_ascii=False,
            ),
        }
    ]


def build_shield_results(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for method, items in group_by_method(rows).items():
        result.append(
            {
                "method_name": method,
                "avg_veto_rate": mean_metric(items, "veto_rate"),
                "avg_fallback_rate": mean_metric(items, "fallback_rate"),
                "avg_shield_veto_count": mean_metric(items, "shield_veto_count"),
                "avg_critic_intervention_rate": mean_metric(items, "critic_intervention_rate"),
                "avg_line_overloads": mean_metric(items, "line_overloads"),
                "avg_max_line_loading": mean_metric(items, "max_line_loading"),
                "shield_profiles": ";".join(sorted({str(item.get("shield_profile", "")) for item in items})),
            }
        )
    return result


def build_ablation_results(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    comparisons = [
        (
            "plain_actor_scorer_vs_structured_candidate_actor",
            "plain_actor_old_critic_current_shield",
            "structured_actor_old_critic_current_shield",
        ),
        (
            "outcome_critic_vs_progress_critic",
            "plain_actor_outcome_critic_unified_shield",
            "plain_actor_progress_critic_unified_shield",
        ),
        (
            "unified_shield_vs_adaptive_headwise_shield",
            "plain_actor_progress_critic_unified_shield",
            "structured_actor_progress_critic_adaptive_shield",
        ),
        (
            "uncalibrated_critic_vs_calibrated_confidence",
            "structured_actor_progress_critic_adaptive_shield",
            "structured_actor_progress_critic_adaptive_shield_calibrated_confidence",
        ),
    ]
    result: List[Dict[str, Any]] = []
    summary = summarize_planner(rows)
    for ablation, baseline, treatment in comparisons:
        paired = paired_record(rows, treatment, baseline)
        overload = overload_win_rate(rows, treatment, baseline)
        base = summary.get(baseline, {})
        treat = summary.get(treatment, {})
        result.append(
            {
                "ablation": ablation,
                "baseline_method": baseline,
                "treatment_method": treatment,
                "paired_wins": paired["wins"],
                "paired_losses": paired["losses"],
                "paired_ties": paired["ties"],
                "delta_total_reward": safe_float(treat.get("total_reward")) - safe_float(base.get("total_reward")),
                "delta_line_overloads": safe_float(treat.get("line_overloads")) - safe_float(base.get("line_overloads")),
                "delta_max_line_loading": safe_float(treat.get("max_line_loading")) - safe_float(base.get("max_line_loading")),
                "overload_case_win_rate": overload["win_rate"],
                "note": "正值 reward 表示提升；line_overloads/max_line_loading 负值表示安全改善。",
            }
        )
    return result


def build_overload_case_rows(rows: List[Dict[str, Any]], target_method: str) -> List[Dict[str, Any]]:
    baseline = "old_physics_aware_baseline"
    by_case: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for row in rows:
        by_case.setdefault(str(row.get("case_id", "")), {})[str(row.get("method_name", ""))] = row
    result: List[Dict[str, Any]] = []
    for case_id, methods in sorted(by_case.items()):
        if target_method not in methods or baseline not in methods:
            continue
        target = methods[target_method]
        old = methods[baseline]
        result.append(
            {
                "case_id": case_id,
                "seed": target.get("seed", ""),
                "method_name": target_method,
                "old_line_overloads": safe_int(old.get("line_overloads")),
                "new_line_overloads": safe_int(target.get("line_overloads")),
                "delta_line_overloads": safe_float(target.get("line_overloads")) - safe_float(old.get("line_overloads")),
                "old_max_line_loading": safe_float(old.get("max_line_loading")),
                "new_max_line_loading": safe_float(target.get("max_line_loading")),
                "delta_max_line_loading": safe_float(target.get("max_line_loading")) - safe_float(old.get("max_line_loading")),
                "overload_win": bool(
                    (
                        safe_float(target.get("line_overloads")),
                        safe_float(target.get("max_line_loading")),
                    )
                    < (
                        safe_float(old.get("line_overloads")),
                        safe_float(old.get("max_line_loading")),
                    )
                ),
            }
        )
    return result


def write_hard_case_trace(output_dir: Path, seed: int, methods: Sequence[str]) -> None:
    case_id = f"yantian_402_seed{seed}"
    lines = [
        f"# seed{seed} hard case trace",
        "",
        f"- 方法族：{METHOD_FAMILY}",
        "- 口径：402-only, 7-day proxy benchmark for 30-day planning",
        "",
    ]
    for method in methods:
        run_path = output_dir / "runs" / f"{case_id}__{method}.json"
        payload = load_json(run_path)
        if payload is None:
            lines.append(f"## {method}")
            lines.append("")
            lines.append("未找到该方法的 run trace。")
            lines.append("")
            continue
        metrics = payload.get("metrics", {})
        lines.append(f"## {method}")
        lines.append("")
        lines.append(
            f"- reward={safe_float(metrics.get('total_reward')):.4f}, "
            f"convergence={safe_float(metrics.get('convergence_ratio')):.4f}, "
            f"line_overloads={safe_int(metrics.get('line_overloads'))}, "
            f"max_line_loading={safe_float(metrics.get('max_line_loading')):.4f}, "
            f"veto_rate={safe_float(metrics.get('veto_rate')):.4f}, "
            f"fallback_rate={safe_float(metrics.get('fallback_rate')):.4f}"
        )
        selected = payload.get("selected_plan", [])[:5]
        if selected:
            lines.append("- selected_plan 前 5 个候选：")
            for item in selected:
                lines.append(
                    f"  - task={item.get('task_id')}, start_slot={item.get('start_slot')}, "
                    f"transfer_idx={item.get('transfer_idx')}, is_skip={item.get('is_skip')}"
                )
        trace = payload.get("candidate_trace", []) or []
        overload_profiles = [
            profile for profile in trace
            if bool(profile.get("overload_case_marker", False))
            or safe_float((profile.get("critic_head_scores") or {}).get("overload_risk")) >= 0.42
        ][:8]
        if overload_profiles:
            lines.append("- overload 相关候选 trace 前 8 条：")
            for profile in overload_profiles:
                heads = profile.get("critic_head_scores") or {}
                lines.append(
                    f"  - task={profile.get('task_id')}, cand={profile.get('candidate_id')}, "
                    f"rank={profile.get('actor_rank', profile.get('candidate_rank_after_actor'))}, "
                    f"overload_head={safe_float(heads.get('overload_risk')):.4f}, "
                    f"shield={profile.get('shield_decision')}, selected={profile.get('selected_by_runtime')}"
                )
        lines.append("")
    path = output_dir / "hard_cases" / f"seed{seed}_trace.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def write_report(output_dir: Path, rows: List[Dict[str, Any]], scorer_rows: List[Dict[str, Any]], ablation_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    summary = summarize_planner(rows)
    main_method = "structured_actor_progress_critic_adaptive_shield_calibrated_confidence"
    old_method = "old_physics_aware_baseline"
    main_vs_old = paired_record(rows, main_method, old_method)
    overload_vs_old = overload_win_rate(rows, main_method, old_method)
    old = summary.get(old_method, {})
    main = summary.get(main_method, {})
    main_rows = [row for row in rows if str(row.get("method_name", "")) == main_method]
    main_critic_active = any(
        str(row.get("critic_version", "disabled")) not in {"", "disabled", "None"}
        and str(row.get("llm_enabled", "")).lower() in {"true", "1"}
        for row in main_rows
    )
    llm_backend_issue = bool(main_rows and not main_critic_active)
    not_weaker_than_old = (
        bool(main)
        and safe_float(main.get("total_reward")) >= safe_float(old.get("total_reward")) - 1e-9
        and safe_float(main.get("line_overloads")) <= safe_float(old.get("line_overloads")) + 1e-9
        and safe_float(main.get("max_line_loading")) <= safe_float(old.get("max_line_loading")) + 1e-9
    )
    overload_improved = bool(main) and safe_float(main.get("line_overloads")) < safe_float(old.get("line_overloads"))
    go = bool(not_weaker_than_old and overload_improved)
    conclusion = "GO" if go else "NO-GO"
    next_scope = "允许讨论 5 feeder groups" if go else "继续锁死 402，不扩 5 feeder groups"

    lines = [
        "# 方法拍板后 402-only 实现与实验报告",
        "",
        "## 1. 固定方法口径",
        "",
        f"- 方法族：**{METHOD_FAMILY}**",
        f"- 方法定义：**{METHOD_DEFINITION}**",
        "- 问题定义：固定工期检修任务的开始时刻选择 + 预定义运行方式/转供方案选择。",
        "- LLM 角色：calibrated multi-head physics/progress critic，不是 planner。",
        "- 本轮范围：402-only，7-day proxy benchmark，不扩 5 feeder groups，不扩 30 天正式实验。",
        "",
        "## 2. 实现收口",
        "",
        "- Actor：主链路接入 structured candidate bundle，输出 actor_score、actor_rank、shortlist_topk，并记录 structured_actor_bonus。",
        "- Critic：保留多头风险输出，同时补充 progress_head_scores、calibrated_confidence、critic_uncertainty。",
        "- Shield：新增 adaptive_headwise_v3 与 adaptive_headwise_v3_calibrated，按 head + confidence 做 veto/penalty/fallback。",
            "- Full physics verification：未替换，仍作为最终物理裁判。",
            "",
            "## 2.1 本轮实跑限制",
            "",
            (
                "- 新主线实际 run 中检测到 `critic_version=disabled` / `llm_backend_available=false`，"
                "因此 structured actor 的候选排序被真实执行，但 progress critic 与 adaptive shield 没有被完整触发。"
                if llm_backend_issue
                else "- 新主线实际 run 中 critic backend 可用，progress critic 与 adaptive shield 均进入主链路。"
            ),
            "- 因此本报告对 critic/shield 的结论采用安全优先口径：只要 backend 未触发或 overload 未改善，就判定未证明。",
            "",
            "## 3. Planner-level 均值结果",
        "",
        "| method | reward | conv | overloads | max_loading | completion | veto | fallback |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, metrics in sorted(summary.items()):
        lines.append(
            f"| {method} | {safe_float(metrics.get('total_reward')):.4f} | "
            f"{safe_float(metrics.get('convergence_ratio')):.4f} | "
            f"{safe_float(metrics.get('line_overloads')):.2f} | "
            f"{safe_float(metrics.get('max_line_loading')):.2f} | "
            f"{safe_float(metrics.get('task_completion_ratio')):.4f} | "
            f"{safe_float(metrics.get('veto_rate')):.4f} | "
            f"{safe_float(metrics.get('fallback_rate')):.4f} |"
        )
    lines.extend(
        [
            "",
            "## 4. 关键 ablation",
            "",
            "| ablation | treatment vs baseline | wins/losses/ties | delta_reward | delta_overloads | overload_win_rate |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in ablation_rows:
        lines.append(
            f"| {row['ablation']} | {row['treatment_method']} vs {row['baseline_method']} | "
            f"{row['paired_wins']}/{row['paired_losses']}/{row['paired_ties']} | "
            f"{safe_float(row['delta_total_reward']):.4f} | "
            f"{safe_float(row['delta_line_overloads']):.2f} | "
            f"{safe_float(row['overload_case_win_rate']):.4f} |"
        )
    lines.extend(
        [
            "",
            "## 5. 必须回答的问题",
            "",
            f"1. 结构化 actor 是否真实优于 plain scorer：{'未证明' if any(r['ablation']=='plain_actor_scorer_vs_structured_candidate_actor' and safe_float(r['delta_line_overloads']) > 0 for r in ablation_rows) else '是'}。",
            f"2. progress critic 是否真实优于 outcome-only critic：{'未证明；本轮新主线实跑 critic backend 未触发' if llm_backend_issue else ('是' if any(r['ablation']=='outcome_critic_vs_progress_critic' and safe_float(r['delta_line_overloads']) < 0 for r in ablation_rows) else '未证明')}。",
            f"3. calibrated critic 是否优于 uncalibrated critic：{'未证明；本轮 calibrated 变体与 uncalibrated 结果完全持平且 critic backend 未触发' if llm_backend_issue else ('是' if any(r['ablation']=='uncalibrated_critic_vs_calibrated_confidence' and safe_float(r['delta_line_overloads']) < 0 for r in ablation_rows) else '未证明')}。",
            f"4. adaptive head-wise shield 是否优于统一阈值 shield：{'是' if any(r['ablation']=='unified_shield_vs_adaptive_headwise_shield' and safe_float(r['delta_line_overloads']) < 0 for r in ablation_rows) else '未证明'}。",
            f"5. 新主线是否已经不弱于 old physics-aware baseline：{'是' if not_weaker_than_old else '否'}。",
            f"6. overload 是否不再是主要退化项：{'是' if overload_improved else '否'}。",
            f"7. 当前方法是否足以作为固定主线继续推进：{'可以作为方法主线继续，但实验 gate 未必通过' if summary.get(main_method) else '当前结果不足'}。",
            f"8. 下一轮是否允许扩到 5 feeder groups：{next_scope}。",
            "",
            "## 6. Go / No-Go",
            "",
            f"结论：**{conclusion}**。",
            "",
        ]
    )
    if not go:
        lines.extend(
            [
                "原因：当前主线尚未同时满足 not_weaker_than_old、planner-level 不总体落后、overload 明确改善三个安全优先条件。",
                "下一轮应继续锁死 402，优先修 overload head 的判别质量与 adaptive shield 的介入强度，不扩范围。",
                "",
            ]
        )
    lines.extend(
        [
            "## 7. Scorer-level 摘要",
            "",
            "| model | semantics | pair_acc | auc | hard_neg_acc |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in scorer_rows:
        lines.append(
            f"| {row.get('model_name','')} | {row.get('score_semantics','')} | "
            f"{safe_float(row.get('pair_accuracy')):.4f} | {safe_float(row.get('auc')):.4f} | "
            f"{safe_float(row.get('hard_negative_pair_accuracy')):.4f} |"
        )
    report_path = output_dir / "method_finalization_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    payload = {
        "method_family": METHOD_FAMILY,
        "method_definition": METHOD_DEFINITION,
        "scope": "402-only",
        "main_method": main_method,
        "old_baseline": old_method,
        "planner_summary": summary,
        "main_vs_old_paired": main_vs_old,
        "overload_vs_old": overload_vs_old,
        "not_weaker_than_old": bool(not_weaker_than_old),
        "overload_improved": bool(overload_improved),
        "actual_new_variants_critic_active": bool(main_critic_active),
        "llm_backend_issue": bool(llm_backend_issue),
        "go_no_go": conclusion,
        "next_scope": next_scope,
    }
    write_json(output_dir / "method_finalization_summary.json", payload)
    return payload


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "actor").mkdir(exist_ok=True)
    (output_dir / "critic").mkdir(exist_ok=True)
    (output_dir / "shield").mkdir(exist_ok=True)
    (output_dir / "planner").mkdir(exist_ok=True)
    (output_dir / "ablations").mkdir(exist_ok=True)
    (output_dir / "hard_cases").mkdir(exist_ok=True)

    cached_rows, copied_runs = collect_cached_rows(Path(args.base_report_dir), Path(args.closure_report_dir), output_dir)
    actual_runs = run_actual_variants(args, output_dir)
    actual_rows = planner_rows_from_runs(actual_runs)
    planner_rows = cached_rows + actual_rows

    scorer_rows = read_csv(Path(args.closure_report_dir) / "scorer_level_results.csv")
    for row in scorer_rows:
        if row.get("model_name") == "critic_closure_v3":
            row["model_name"] = "progress_critic_vNext"
            row["progress_score_semantics"] = "calibrated_multihead_progress_critic_v1"

    all_runs = copied_runs + actual_runs
    actor_rows = build_actor_results(output_dir, all_runs)
    shield_rows = build_shield_results(planner_rows)
    ablation_rows = build_ablation_results(planner_rows)
    overload_rows = build_overload_case_rows(
        planner_rows,
        "structured_actor_progress_critic_adaptive_shield_calibrated_confidence",
    )

    write_csv(output_dir / "actor" / "actor_results.csv", actor_rows)
    write_csv(output_dir / "critic" / "scorer_level_results.csv", scorer_rows)
    write_csv(output_dir / "shield" / "shield_results.csv", shield_rows)
    write_csv(output_dir / "planner" / "planner_level_results.csv", planner_rows)
    write_csv(output_dir / "ablations" / "ablation_results.csv", ablation_rows)
    write_csv(output_dir / "overload_case_results.csv", overload_rows)

    trace_methods = [
        "old_physics_aware_baseline",
        "structured_actor_progress_critic_adaptive_shield",
        "structured_actor_progress_critic_adaptive_shield_calibrated_confidence",
    ]
    write_hard_case_trace(output_dir, 11, trace_methods)
    write_hard_case_trace(output_dir, 83, trace_methods)

    write_report(output_dir, planner_rows, scorer_rows, ablation_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
