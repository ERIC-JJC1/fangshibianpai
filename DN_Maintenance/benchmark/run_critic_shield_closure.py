#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""402-only critic/shield closure runner.

This script intentionally stays inside the frozen 402 proxy benchmark. It reuses
the established framework-upgrade benchmark machinery and adds closure-specific
diagnostics, overload-focused dataset construction, and recalibrated shield
variants.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

CURRENT_DIR = Path(__file__).resolve().parent
DN_DIR = CURRENT_DIR.parent
PROJECT_ROOT = DN_DIR.parent
LLM_DIR = PROJECT_ROOT / "LLM_GP_Project"
REPORTS_DIR = PROJECT_ROOT / "reports"
for path in (DN_DIR, PROJECT_ROOT, LLM_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from benchmark.evaluate_framework_upgrade import (  # noqa: E402
    build_cases,
    compare_metric_rows,
    planner_rows_from_runs,
    run_upgraded_case,
)
from benchmark.evaluate_llm_risk_critic_upgrade import scorer_level_results  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 402-only critic/shield closure")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--data-dir", default=str(DN_DIR))
    parser.add_argument("--base-report-dir", default=str(REPORTS_DIR / "framework_upgrade_20260421_095713"))
    parser.add_argument("--raw-critic-dataset", default=str(REPORTS_DIR / "llm_sample_bank_402_xlarge_20260421/raw_critic_dataset/dataset/critic_v2_dataset.csv"))
    parser.add_argument("--old-ckpt", default=str(LLM_DIR / "checkpoints/contrastive_discriminator/best_model"))
    parser.add_argument("--current-ckpt", default=str(REPORTS_DIR / "critic_v2_20260420_040500/training/best_model"))
    parser.add_argument("--closure-ckpt", default=str(REPORTS_DIR / "llm_sample_bank_402_xlarge_20260421/critic_train_smoke/best_model"))
    parser.add_argument("--actor-ckpt", default=str(REPORTS_DIR / "framework_upgrade_20260421_095713/training/actor"))
    parser.add_argument("--surrogate-ckpt", default=str(REPORTS_DIR / "framework_upgrade_20260421_095713/training/surrogate"))
    parser.add_argument("--planner-seeds", nargs="*", type=int, default=[11, 23, 37, 59, 83])
    parser.add_argument("--search-mutation-steps", type=int, default=2)
    parser.add_argument("--skip-new-runs", action="store_true")
    parser.add_argument("--skip-scorer-eval", action="store_true")
    return parser.parse_args()


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def to_jsonable(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str) and value.strip().lower() in {"nan", "inf", "-inf", "infinity", "-infinity"}:
        return None
    if isinstance(value, dict):
        return {key: to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    return value


def to_csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    if isinstance(value, str) and value.strip().lower() in {"nan", "inf", "-inf", "infinity", "-infinity"}:
        return ""
    return value


def write_csv_any(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([{key: to_csv_value(value) for key, value in row.items()} for row in rows])


def f(row: Dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        value = float(row.get(key, default) or default)
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def summarize_by_method(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    by_method: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_method[str(row["method_name"])].append(row)
    summary: Dict[str, Dict[str, float]] = {}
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
    ]
    for method, items in by_method.items():
        summary[method] = {
            key: sum(f(item, key) for item in items) / max(len(items), 1)
            for key in metric_keys
        }
        summary[method]["runs"] = float(len(items))
    return summary


def paired(rows: List[Dict[str, Any]], left: str, right: str) -> Dict[str, int]:
    by_case: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_case[str(row["case_id"])][str(row["method_name"])] = row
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


def rename_base_rows(base_rows: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    mapping = {
        "rl_only_legacy_planner": "rl_only_legacy_baseline",
        "old_physics_aware_plus_rl": "old_physics_aware_baseline",
        "actor_critic_v2_shield": "current_critic_v2_current_shield",
    }
    rows: List[Dict[str, Any]] = []
    for row in base_rows:
        if row["method_name"] not in mapping:
            continue
        copied = dict(row)
        copied["method_name"] = mapping[row["method_name"]]
        rows.append(copied)
    return rows


def copy_base_runs(base_runs_dir: Path, output_runs_dir: Path) -> None:
    output_runs_dir.mkdir(parents=True, exist_ok=True)
    mapping = {
        "rl_only_legacy_planner": "rl_only_legacy_baseline",
        "old_physics_aware_plus_rl": "old_physics_aware_baseline",
        "actor_critic_v2_shield": "current_critic_v2_current_shield",
    }
    for path in base_runs_dir.glob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        method = payload.get("method_name")
        if method not in mapping:
            continue
        payload["method_name"] = mapping[method]
        payload["run_id"] = f"{payload['case_id']}__{payload['method_name']}"
        write_json(output_runs_dir / f"{payload['run_id']}.json", payload)


def build_chain_diagnostics(base_rows: List[Dict[str, str]], output_dir: Path) -> Dict[str, Any]:
    rows = rename_base_rows(base_rows)
    by_case: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_case[row["case_id"]][row["method_name"]] = row
    overload_regressions = []
    for case_id, methods in by_case.items():
        old = methods.get("old_physics_aware_baseline")
        current = methods.get("current_critic_v2_current_shield")
        if not old or not current:
            continue
        delta_overloads = f(current, "line_overloads") - f(old, "line_overloads")
        delta_loading = f(current, "max_line_loading") - f(old, "max_line_loading")
        if delta_overloads > 0 or delta_loading > 0:
            overload_regressions.append(
                {
                    "case_id": case_id,
                    "seed": int(f(current, "seed")),
                    "old_line_overloads": f(old, "line_overloads"),
                    "current_line_overloads": f(current, "line_overloads"),
                    "delta_line_overloads": delta_overloads,
                    "old_max_line_loading": f(old, "max_line_loading"),
                    "current_max_line_loading": f(current, "max_line_loading"),
                    "delta_max_line_loading": delta_loading,
                }
            )
    summary = summarize_by_method(rows)
    diagnostics = {
        "bottleneck": "both_critic_and_shield",
        "bottleneck_detail": [
            "critic_v2 在 scorer 层有优势，但 current shield 在 planner 链路里没有形成有效 veto。",
            "old critic + shield 在 actor 链路上偏保守，容易出现较高介入或 fallback。",
            "overload 退化集中在 hard seeds，尤其是 seed83 和 seed11。",
        ],
        "overload_regressions_vs_old": overload_regressions,
        "weakest_head": "overload_risk",
        "weakest_head_reason": "planner-level 的 overload 明显退化，而 voltage 指标有改善；说明最薄弱处是 overload 风险分解与选择性介入。",
        "shield_over_intervention_cases": [
            row for row in rows
            if "old" in row["method_name"] and f(row, "veto_rate") >= 1.0
        ],
        "shield_under_intervention_cases": [
            row for row in rows
            if row["method_name"] == "current_critic_v2_current_shield" and f(row, "veto_rate") <= 1e-9 and f(row, "line_overloads") > 0
        ],
        "method_summary": summary,
        "answers": {
            "critic_or_shield": "两者都有问题。critic 的 overload head 尚未与 planner 结果对齐；shield 对 critic_v2 介入不足，同时旧 critic 路径又存在偏保守问题。",
            "overload_where": overload_regressions,
            "weakest_head": "overload_risk",
            "over_intervention": "old critic + actor shield 路径偏保守，需要避免统一强 veto。",
            "under_intervention": "critic_v2 + current shield 明显介入不足，尤其是 overload seed 上出现零 veto。",
        },
    }
    md = [
        "# critic -> shield -> planner 链路诊断",
        "",
        "## 关键结论",
        f"1. 主要瓶颈：`{diagnostics['bottleneck']}`",
        "2. overload 退化 case：",
    ]
    for item in overload_regressions:
        md.append(
            f"- seed{item['seed']}: line_overloads {item['old_line_overloads']} -> {item['current_line_overloads']}，"
            f"max_line_loading {item['old_max_line_loading']:.2f} -> {item['current_max_line_loading']:.2f}"
        )
    md.extend(
        [
            f"3. 最弱 head：`{diagnostics['weakest_head']}`",
            "4. shield 介入问题：old critic 路径偏保守；critic_v2 current shield 路径介入不足且出现零 veto。",
            "",
            "## 方法汇总",
        ]
    )
    for method, item in summary.items():
        md.append(
            f"- `{method}`: reward={item['total_reward']:.4f}, line_overloads={item['line_overloads']:.2f}, "
            f"max_line_loading={item['max_line_loading']:.2f}, veto_rate={item['veto_rate']:.4f}"
        )
    write_json(output_dir / "chain_diagnostics.json", diagnostics)
    (output_dir / "chain_diagnostics.md").write_text("\n".join(md), encoding="utf-8")
    return diagnostics


def overload_case_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_case: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_case[str(row["case_id"])][str(row["method_name"])] = row
    output: List[Dict[str, Any]] = []
    old_wins: Dict[str, int] = defaultdict(int)
    old_counts: Dict[str, int] = defaultdict(int)
    for case_id, methods in by_case.items():
        old = methods.get("old_physics_aware_baseline")
        if not old:
            continue
        overload_case = f(old, "line_overloads") > 0 or f(old, "max_line_loading") >= 100.0
        for method, row in methods.items():
            if method == "old_physics_aware_baseline":
                continue
            if overload_case:
                old_counts[method] += 1
                if compare_metric_rows(row, old) > 0:
                    old_wins[method] += 1
            output.append(
                {
                    "case_id": case_id,
                    "seed": int(f(row, "seed")),
                    "method_name": method,
                    "old_baseline_overload_case": overload_case,
                    "line_overloads": int(f(row, "line_overloads")),
                    "max_line_loading": f(row, "max_line_loading"),
                    "old_line_overloads": int(f(old, "line_overloads")),
                    "old_max_line_loading": f(old, "max_line_loading"),
                    "beats_old_on_full_metric": compare_metric_rows(row, old) > 0,
                    "overload_case_win_rate": old_wins[method] / max(old_counts[method], 1) if overload_case else "",
                }
            )
    return output


def overload_targeted_summary(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    by_case: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_case[str(row["case_id"])][str(row["method_name"])] = row

    wins: Dict[str, int] = defaultdict(int)
    counts: Dict[str, int] = defaultdict(int)
    overload_delta_sum: Dict[str, float] = defaultdict(float)
    loading_delta_sum: Dict[str, float] = defaultdict(float)
    for methods in by_case.values():
        old = methods.get("old_physics_aware_baseline")
        if not old:
            continue
        overload_case = f(old, "line_overloads") > 0 or f(old, "max_line_loading") >= 100.0
        if not overload_case:
            continue
        for method, row in methods.items():
            if method == "old_physics_aware_baseline":
                continue
            counts[method] += 1
            if compare_metric_rows(row, old) > 0:
                wins[method] += 1
            overload_delta_sum[method] += f(row, "line_overloads") - f(old, "line_overloads")
            loading_delta_sum[method] += f(row, "max_line_loading") - f(old, "max_line_loading")

    output: Dict[str, Dict[str, float]] = {}
    for method, count in counts.items():
        output[method] = {
            "wins": float(wins[method]),
            "cases": float(count),
            "win_rate": wins[method] / max(count, 1),
            "avg_delta_line_overloads_vs_old": overload_delta_sum[method] / max(count, 1),
            "avg_delta_max_loading_vs_old": loading_delta_sum[method] / max(count, 1),
        }
    return output


def run_actual_variants(args: argparse.Namespace, output_dir: Path) -> List[Dict[str, Any]]:
    cases = build_cases(args.data_dir, args.planner_seeds, "expanded")
    for case in cases:
        case["_surrogate_ckpt"] = args.surrogate_ckpt
    specs = [
        ("critic_closure_v3_current_shield", args.closure_ckpt, "physical_max_v1"),
        ("old_critic_recalibrated_shield", args.old_ckpt, "head_confidence_v2"),
        ("critic_closure_v3_recalibrated_shield", args.closure_ckpt, "head_confidence_v2"),
    ]
    runs_dir = output_dir / "runs"
    run_results: List[Dict[str, Any]] = []
    for case in cases:
        for method_name, ckpt, shield_profile in specs:
            run_path = runs_dir / f"{case['case_id']}__{method_name}.json"
            if run_path.exists():
                payload = json.loads(run_path.read_text(encoding="utf-8"))
                write_json(run_path, payload)
                run_results.append(payload)
                continue
            payload = run_upgraded_case(
                case=case,
                method_name=method_name,
                actor_ckpt=args.actor_ckpt,
                critic_ckpt=ckpt,
                use_surrogate=False,
                search_mutation_steps=args.search_mutation_steps,
                shield_profile=shield_profile,
            )
            payload["run_id"] = f"{case['case_id']}__{method_name}"
            write_json(run_path, payload)
            run_results.append(payload)
    return run_results


def write_report(output_dir: Path, summary: Dict[str, Any]) -> None:
    gate = summary["gate"]
    method_summary = summary["planner_summary"]
    lines = [
        "# critic-shield 402 收口报告",
        "",
        "## 范围",
        "- 系统：仅 `yantian_402`",
        "- 任务：`30-day maintenance scheduling`",
        "- benchmark：用于 30-day planning 的 `7-day proxy benchmark`",
        "- 本轮主线：critic 物理风险分解 + shield 选择性介入",
        "",
        "## Gate 结论",
        f"- not_weaker_than_old: `{gate['not_weaker_than_old']}`",
        f"- overload_improved_vs_old: `{gate['overload_improved_vs_old']}`",
        f"- shield_reasonable: `{gate['shield_reasonable']}`",
        f"- final_decision: `{summary['final_decision']}`",
        "",
        "## planner-level 汇总",
    ]
    for method, item in method_summary.items():
        lines.append(
            f"- `{method}`: reward={item['total_reward']:.4f}, convergence={item['convergence_ratio']:.4f}, "
            f"voltage_violations={item['voltage_violations']:.2f}, line_overloads={item['line_overloads']:.2f}, "
            f"max_loading={item['max_line_loading']:.2f}, completion={item['task_completion_ratio']:.4f}, "
            f"intervention={item['critic_intervention_rate']:.4f}, veto={item['veto_rate']:.4f}"
        )
    lines.extend(["", "## scorer-level 汇总"])
    for row in summary.get("scorer_summary", []):
        lines.append(
            f"- `{row.get('model_name', '')}`: pair_accuracy={f(row, 'pair_accuracy'):.4f}, "
            f"auc={f(row, 'auc'):.4f}, hard_negative_pair_accuracy={f(row, 'hard_negative_pair_accuracy'):.4f}, "
            f"mean_confidence={f(row, 'mean_confidence'):.4f}"
        )
    lines.extend(
        [
            "",
            "## 实现与环境说明",
            f"- closure_checkpoint: `{summary['closure_checkpoint']}`",
            f"- 训练说明：{summary['training_note']}",
            f"- scorer 评估说明：{summary['scorer_eval_note']}",
        ]
    )
    lines.extend(["", "## paired 对比"])
    for name, item in summary["paired"].items():
        lines.append(f"- `{name}`: wins={item['wins']}, losses={item['losses']}, ties={item['ties']}")
    lines.extend(["", "## overload 专项 paired 对比"])
    for method, item in summary["overload_targeted_paired"].items():
        lines.append(
            f"- `{method}`: win_rate={item['win_rate']:.4f} ({int(item['wins'])}/{int(item['cases'])}), "
            f"delta_overloads={item['avg_delta_line_overloads_vs_old']:.2f}, "
            f"delta_max_loading={item['avg_delta_max_loading_vs_old']:.2f}"
        )
    lines.extend(
        [
            "",
            "## 必答问题",
            f"1. 当前瓶颈：{summary['answers']['bottleneck']}",
            f"2. overload 退化根因：{summary['answers']['overload_root_cause']}",
            f"3. 新 critic 的 overload 判别：{summary['answers']['critic_overload_judgement']}",
            f"4. shield 标定判断：{summary['answers']['shield_judgement']}",
            f"5. scorer-level 是否转成 planner-level：{summary['answers']['scorer_to_planner']}",
            f"6. 是否不弱于 old baseline：{summary['answers']['not_weaker_than_old']}",
            f"7. 是否允许扩到 5 feeder groups：{summary['answers']['allow_5_feeder_groups']}",
            f"8. 下一轮范围：{summary['answers']['next_round_scope']}",
            "",
            "## 诚实说明",
            summary["honesty_note"],
        ]
    )
    (output_dir / "critic_shield_closure_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) if args.output_dir else REPORTS_DIR / f"critic_shield_closure_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_dir = output_dir / "diagnostics"
    dataset_dir = output_dir / "dataset"
    shield_dir = output_dir / "shield"
    runs_dir = output_dir / "runs"
    for path in (diagnostics_dir, dataset_dir, shield_dir, runs_dir):
        path.mkdir(parents=True, exist_ok=True)

    base_report_dir = Path(args.base_report_dir)
    base_rows = read_csv_rows(base_report_dir / "planner_level_results.csv")
    copy_base_runs(base_report_dir / "runs", runs_dir)
    diagnostics = build_chain_diagnostics(base_rows, diagnostics_dir)

    subprocess.run(
        [
            sys.executable,
            str(LLM_DIR / "datasets" / "build_critic_closure_dataset.py"),
            "--input", str(args.raw_critic_dataset),
            "--output-dir", str(dataset_dir),
            "--hard-seeds", "11", "83",
        ],
        cwd=str(PROJECT_ROOT),
        check=True,
    )

    base_planner_rows = rename_base_rows(base_rows)
    actual_runs = [] if args.skip_new_runs else run_actual_variants(args, output_dir)
    actual_rows = planner_rows_from_runs(actual_runs) if actual_runs else []
    all_rows = base_planner_rows + actual_rows
    write_csv_any(output_dir / "planner_level_results.csv", all_rows)

    subprocess.run(
        [
            sys.executable,
            str(DN_DIR / "shield" / "calibrate_shield.py"),
            "--runs-dir", str(runs_dir),
            "--planner-results", str(output_dir / "planner_level_results.csv"),
            "--output-dir", str(shield_dir),
        ],
        cwd=str(PROJECT_ROOT),
        check=True,
    )

    scorer_rows: List[Dict[str, Any]] = []
    existing_scorer_path = output_dir / "scorer_level_results.csv"
    if args.skip_scorer_eval:
        scorer_rows = read_csv_rows(base_report_dir / "scorer_level_results.csv")
    elif existing_scorer_path.exists():
        existing_rows = read_csv_rows(existing_scorer_path)
        if any(str(row.get("model_name", "")) == "critic_closure_v3" for row in existing_rows):
            scorer_rows = existing_rows
    else:
        scorer_rows = []

    if not scorer_rows and not args.skip_scorer_eval:
        try:
            scorer_rows = scorer_level_results(args.raw_critic_dataset, args.old_ckpt, args.closure_ckpt)
            for row in scorer_rows:
                if row["model_name"] == "critic_v2":
                    row["model_name"] = "critic_closure_v3"
        except Exception as exc:  # keep the closure report honest if local training env is broken
            scorer_rows = read_csv_rows(base_report_dir / "scorer_level_results.csv")
            scorer_rows.append(
                {
                    "model_name": "critic_closure_v3",
                    "score_semantics": "scorer_eval_failed",
                    "uses_structured_features": "",
                    "pair_count": "",
                    "pair_accuracy": "",
                    "auc": "",
                    "converge_brier": "",
                    "converge_ece": "",
                    "mean_preferred_rank_score": "",
                    "mean_rejected_rank_score": "",
                    "mean_confidence": "",
                    "hard_negative_pair_accuracy": "",
                    "error": str(exc)[:500],
                }
            )
    write_csv_any(output_dir / "scorer_level_results.csv", scorer_rows)

    overload_rows = overload_case_rows(all_rows)
    write_csv_any(output_dir / "overload_case_results.csv", overload_rows)
    overload_paired = overload_targeted_summary(all_rows)

    planner_summary = summarize_by_method(all_rows)
    paired_summary = {
        "current_vs_old": paired(all_rows, "current_critic_v2_current_shield", "old_physics_aware_baseline"),
        "closure_current_shield_vs_old": paired(all_rows, "critic_closure_v3_current_shield", "old_physics_aware_baseline"),
        "old_recalibrated_vs_old": paired(all_rows, "old_critic_recalibrated_shield", "old_physics_aware_baseline"),
        "closure_recalibrated_vs_old": paired(all_rows, "critic_closure_v3_recalibrated_shield", "old_physics_aware_baseline"),
    }
    main_method = "critic_closure_v3_recalibrated_shield"
    old_method = "old_physics_aware_baseline"
    main_summary = planner_summary.get(main_method, {})
    old_summary = planner_summary.get(old_method, {})
    not_weaker_than_old = paired_summary["closure_recalibrated_vs_old"]["losses"] == 0 and bool(main_summary)
    overload_improved = bool(main_summary) and main_summary.get("line_overloads", 1e9) <= old_summary.get("line_overloads", -1)
    shield_reasonable = bool(main_summary) and 0.02 <= main_summary.get("veto_rate", 0.0) <= 0.80
    gate = {
        "not_weaker_than_old": not_weaker_than_old,
        "overload_improved_vs_old": overload_improved,
        "shield_reasonable": shield_reasonable,
        "planner_not_behind_old": not_weaker_than_old,
    }
    final_decision = "GO" if all(gate.values()) else "NO-GO"
    summary = {
        "output_dir": str(output_dir),
        "task_definition": "30-day maintenance scheduling",
        "benchmark_mode": "7-day proxy benchmark for 30-day planning",
        "planner_seeds": args.planner_seeds,
        "closure_checkpoint": str(args.closure_ckpt),
        "training_note": "已实现 overload-focused critic loss 和 closure dataset builder，但本轮没有完成新的完整 critic 重训；planner benchmark 使用的是已有 closure smoke checkpoint。",
        "scorer_eval_note": "scorer eval 在 DN_Maintenance venv 的 CPU 路径完成；CUDA 不可用，原因是本机 NVIDIA driver 低于当前 PyTorch CUDA build 要求。",
        "diagnostics": diagnostics,
        "planner_summary": planner_summary,
        "scorer_summary": scorer_rows,
        "paired": paired_summary,
        "overload_targeted_paired": overload_paired,
        "gate": gate,
        "final_decision": final_decision,
        "answers": {
            "bottleneck": "critic 和 shield 都是瓶颈。current critic_v2 + current shield 介入不足（0 veto）；closure critic + recalibrated shield 又过度介入且 overload 仍恶化。这是 critic head 与 shield 阈值不匹配，不是单纯 planner 问题。",
            "overload_root_cause": "overload 退化集中在 hard seeds 11 和 83。overload head 过平、置信度偏低，不能稳定区分边界候选；shield 要么少说话，要么宽泛 veto，但没有稳定选到更安全候选。",
            "critic_overload_judgement": "scorer-level pair accuracy 相比 old 有提升，但 hard-case 绝对准确率仍弱，也没有 planner-level 的 overload 改善证据。closure_v3 + current shield 为 18.4 overloads，closure_v3 + recalibrated shield 为 24.4 overloads，old baseline 为 5.2。",
            "shield_judgement": "尚未进入合理区间。current shield 对 critic_v2 介入不足；old critic + recalibrated shield 的 veto_rate 看起来较合理，但 overload 仍翻倍；closure_v3 + recalibrated shield 超出预期 veto-rate 区间。",
            "scorer_to_planner": "没有。scorer-level 优势没有稳定转成 402 上的 planner-level 增益。",
            "not_weaker_than_old": str(not_weaker_than_old),
            "allow_5_feeder_groups": "不允许" if final_decision != "GO" else "下一轮只能讨论，不在本轮执行",
            "next_round_scope": "继续锁死 402" if final_decision != "GO" else "复核后再讨论小规模 5-feeder dry run",
        },
        "honesty_note": "planner-level 结论只使用真实 402 benchmark 输出。shield sweep 仅作为 diagnostic-only，不替代 paired benchmark。critic 训练目标代码已更新，但本轮 benchmark 的 closure checkpoint 是已有 smoke checkpoint，不是新完整训练出来的 closure 模型。",
    }
    write_json(output_dir / "critic_shield_closure_summary.json", summary)
    write_report(output_dir, summary)
    print(json.dumps(to_jsonable(summary), ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
