#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit whether LLM candidate scores carry useful signal under coupled plan contexts."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

CURRENT_DIR = Path(__file__).resolve().parent
DN_DIR = CURRENT_DIR.parent
PROJECT_ROOT = DN_DIR.parent
REPORTS_ROOT = PROJECT_ROOT / "reports"

import sys

if str(DN_DIR) not in sys.path:
    sys.path.insert(0, str(DN_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from DN_Maintenance.benchmark.run_method_effectiveness_benchmark import (
    DEFAULT_EVAL_WINDOW_DAYS,
    TARGET_HORIZON_DAYS,
    CandidateScorer,
    build_candidate_bundle,
    build_proxy_task_snapshot,
    compare_metric_rows,
    construct_scored_plan,
    evaluate_plan,
    task_sort_key,
)
from DN_Maintenance.task_definition import build_task_definition_metadata


DEFAULT_CASES = [
    {"system_name": "yantian_402", "data_dir": str(DN_DIR), "seed": 11, "reason": "402 基准系统"},
    {
        "system_name": "馈线组24",
        "data_dir": str(PROJECT_ROOT / "data" / "converted_feeder_groups" / "馈线组24"),
        "seed": 101,
        "reason": "重载代表馈线组",
    },
    {
        "system_name": "馈线组32",
        "data_dir": str(PROJECT_ROOT / "data" / "converted_feeder_groups" / "馈线组32"),
        "seed": 101,
        "reason": "复杂拓扑代表馈线组",
    },
    {
        "system_name": "馈线组44",
        "data_dir": str(PROJECT_ROOT / "data" / "converted_feeder_groups" / "馈线组44"),
        "seed": 101,
        "reason": "转供紧张代表馈线组",
    },
]
AUDIT_METHODS = ["hybrid_base", "hybrid_lora"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit LLM candidate-signal validity under coupled plans.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Audit output directory. Defaults to reports/llm_candidate_signal_audit_<timestamp>",
    )
    parser.add_argument(
        "--tasks-per-case",
        type=int,
        default=3,
        help="How many tasks to audit per case (sorted by priority and task id).",
    )
    return parser.parse_args()


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def summarize_group(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {
            "row_count": 0,
            "predicted_negative_rate": 0.0,
            "avg_reward_delta": 0.0,
            "avg_success_rate": 0.0,
            "avg_line_overloads": 0.0,
        }
    predicted_negative = [row for row in rows if not row["pred_converged"]]
    positive = [row for row in rows if row["pred_converged"]]
    ranked = sorted(rows, key=lambda row: row["pred_score"], reverse=True)
    band = max(1, len(ranked) // 3)
    top_band = ranked[:band]
    bottom_band = ranked[-band:]
    return {
        "row_count": len(rows),
        "predicted_negative_rate": len(predicted_negative) / len(rows),
        "avg_reward_delta": statistics.mean(row["reward_delta"] for row in rows),
        "avg_success_rate": statistics.mean(row["actual_success_rate"] for row in rows),
        "avg_line_overloads": statistics.mean(row["actual_line_overloads"] for row in rows),
        "positive_avg_reward_delta": statistics.mean(row["reward_delta"] for row in positive) if positive else None,
        "negative_avg_reward_delta": statistics.mean(row["reward_delta"] for row in predicted_negative) if predicted_negative else None,
        "positive_avg_line_overloads": statistics.mean(row["actual_line_overloads"] for row in positive) if positive else None,
        "negative_avg_line_overloads": statistics.mean(row["actual_line_overloads"] for row in predicted_negative) if predicted_negative else None,
        "top_band_avg_reward_delta": statistics.mean(row["reward_delta"] for row in top_band),
        "bottom_band_avg_reward_delta": statistics.mean(row["reward_delta"] for row in bottom_band),
        "top_band_avg_line_overloads": statistics.mean(row["actual_line_overloads"] for row in top_band),
        "bottom_band_avg_line_overloads": statistics.mean(row["actual_line_overloads"] for row in bottom_band),
    }


def actual_candidate_rank(task_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    ranked = sorted(
        task_rows,
        key=lambda row: (
            row["actual_reward"],
            row["task_completion_ratio"],
            row["actual_success_rate"],
            -row["actual_voltage_violations"],
            -row["actual_line_overloads"],
            -row["actual_max_line_loading"],
        ),
        reverse=True,
    )
    return ranked


def audit_case(case_spec: Dict[str, Any], tasks_per_case: int) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    task_snapshot, task_metadata = build_proxy_task_snapshot(
        data_dir=case_spec["data_dir"],
        system_name=case_spec["system_name"],
        seed=case_spec["seed"],
        eval_window_days=DEFAULT_EVAL_WINDOW_DAYS,
        planning_horizon_days=TARGET_HORIZON_DAYS,
    )
    candidate_bundle = build_candidate_bundle(
        task_snapshot=task_snapshot,
        data_dir=case_spec["data_dir"],
        eval_window_days=DEFAULT_EVAL_WINDOW_DAYS,
        planning_horizon_days=TARGET_HORIZON_DAYS,
        planning_start_date=task_metadata["planning_start_date"],
    )
    base_plan = construct_scored_plan(
        task_snapshot=task_snapshot,
        candidate_bundle=candidate_bundle,
        eval_total_slots=DEFAULT_EVAL_WINDOW_DAYS * 13,
        q_table={},
        predictor=None,
        rng=__import__("random").Random(case_spec["seed"]),
        exploration_rate=0.22,
    )
    plan_cache: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    base_result = evaluate_plan(
        case_spec["data_dir"],
        task_snapshot,
        base_plan,
        DEFAULT_EVAL_WINDOW_DAYS,
        TARGET_HORIZON_DAYS,
        plan_cache,
    )
    audited_tasks = sorted(task_snapshot, key=task_sort_key)[:tasks_per_case]

    case_rows: List[Dict[str, Any]] = []
    per_method_summary: Dict[str, Any] = {}
    for method_name in AUDIT_METHODS:
        scorer = CandidateScorer(method_name, load_data=task_metadata.get("load_data"))
        scorer.reset_for_case(task_metadata.get("load_data"))
        method_rows: List[Dict[str, Any]] = []
        task_level = []
        for task in audited_tasks:
            task_id = int(task["task_id"])
            current_candidate = base_plan[task_id]
            task_rows: List[Dict[str, Any]] = []
            for candidate in candidate_bundle["candidates_by_task"][str(task_id)]:
                mutated_plan = copy.deepcopy(base_plan)
                mutated_plan[task_id] = copy.deepcopy(candidate)
                pred_converged, pred_voltage, pred_score = scorer.score_candidate(
                    task,
                    int(candidate["start_slot"]),
                    int(candidate["transfer_idx"]),
                )
                eval_result = evaluate_plan(
                    case_spec["data_dir"],
                    task_snapshot,
                    mutated_plan,
                    DEFAULT_EVAL_WINDOW_DAYS,
                    TARGET_HORIZON_DAYS,
                    plan_cache,
                )
                reward_summary = eval_result["reward_summary"]
                successful_slots = int(reward_summary.get("successful_slots", 0))
                total_slots = int(reward_summary.get("total_slots", 1))
                row = {
                    "system_name": case_spec["system_name"],
                    "seed": case_spec["seed"],
                    "method_name": method_name,
                    "task_id": task_id,
                    "candidate_id": candidate["candidate_id"],
                    "is_current_plan_candidate": candidate["candidate_id"] == current_candidate["candidate_id"],
                    "is_skip": bool(candidate.get("is_skip", False)),
                    "pred_converged": bool(pred_converged),
                    "pred_voltage": float(pred_voltage),
                    "pred_score": float(pred_score),
                    "actual_reward": float(eval_result["reward"]),
                    "reward_delta": float(eval_result["reward"] - base_result["reward"]),
                    "actual_success_rate": float(successful_slots / max(total_slots, 1)),
                    "task_completion_ratio": float(
                        sum(
                            1
                            for selected in mutated_plan.values()
                            if not selected.get("is_skip", False)
                            and int(selected.get("start_slot", 0)) < DEFAULT_EVAL_WINDOW_DAYS * 13
                        )
                        / max(len(task_snapshot), 1)
                    ),
                    "actual_voltage_violations": int(reward_summary.get("total_voltage_violations", 0)),
                    "actual_line_overloads": int(reward_summary.get("total_line_overloads", 0)),
                    "actual_max_line_loading": float(reward_summary.get("max_line_loading", 0.0)),
                }
                method_rows.append(row)
                task_rows.append(row)
                case_rows.append(row)

            predicted_best = max(task_rows, key=lambda item: (item["pred_score"], item["candidate_id"]))
            actual_best = actual_candidate_rank(task_rows)[0]
            task_level.append(
                {
                    "task_id": task_id,
                    "predicted_best_candidate": predicted_best["candidate_id"],
                    "actual_best_candidate": actual_best["candidate_id"],
                    "top1_hit": predicted_best["candidate_id"] == actual_best["candidate_id"],
                    "predicted_best_reward_delta": predicted_best["reward_delta"],
                    "actual_best_reward_delta": actual_best["reward_delta"],
                }
            )

        per_method_summary[method_name] = {
            **summarize_group(method_rows),
            "llm_call_count": scorer.llm_call_count,
            "llm_cache_hits": scorer.llm_cache_hits,
            "top1_hit_rate": (
                statistics.mean(1.0 if item["top1_hit"] else 0.0 for item in task_level)
                if task_level
                else 0.0
            ),
            "task_level": task_level,
        }

    return case_rows, {
        "system_name": case_spec["system_name"],
        "seed": case_spec["seed"],
        "reason": case_spec["reason"],
        "data_dir": case_spec["data_dir"],
        "base_plan_reward": float(base_result["reward"]),
        "audited_task_ids": [int(task["task_id"]) for task in audited_tasks],
        "per_method": per_method_summary,
    }


def render_report(summary: Dict[str, Any]) -> str:
    lines = [
        "# LLM Candidate Signal Audit",
        "",
        "## 1. Audit Scope",
        "",
        f"- task_definition: `{summary['task_definition']}`",
        f"- benchmark_mode: `{summary['benchmark_mode']}`",
        f"- tasks_per_case: `{summary['tasks_per_case']}`",
        f"- audited_cases: `{len(summary['cases'])}`",
        "",
        "## 2. Data Flow Check",
        "",
        "- Prompt fields come from real load profile context, task id/type/feeder/priority, calendar slot, and transfer index.",
        "- Candidate physical outcomes are audited under a coupled-plan context: start from an RL-only base plan, replace one task candidate, then run a real environment power-flow callback.",
        "- This audit treats score quality as useful only if it aligns with post-replacement reward or physical-risk reduction.",
        "",
        "## 3. Case Summaries",
        "",
    ]
    for case in summary["cases"]:
        lines.extend(
            [
                f"### {case['system_name']} seed {case['seed']}",
                "",
                f"- reason: {case['reason']}",
                f"- base_plan_reward: `{case['base_plan_reward']:.4f}`",
                f"- audited_task_ids: `{case['audited_task_ids']}`",
                "",
                "| method | row_count | predicted_negative_rate | top1_hit_rate | positive_avg_reward_delta | negative_avg_reward_delta | top_band_avg_reward_delta | bottom_band_avg_reward_delta | top_band_avg_line_overloads | bottom_band_avg_line_overloads |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for method_name, metrics in case["per_method"].items():
            lines.append(
                f"| {method_name} | {metrics['row_count']} | {metrics['predicted_negative_rate']:.3f} | {metrics['top1_hit_rate']:.3f} | "
                f"{metrics['positive_avg_reward_delta'] if metrics['positive_avg_reward_delta'] is not None else 'N/A'} | "
                f"{metrics['negative_avg_reward_delta'] if metrics['negative_avg_reward_delta'] is not None else 'N/A'} | "
                f"{metrics['top_band_avg_reward_delta']:.4f} | {metrics['bottom_band_avg_reward_delta']:.4f} | "
                f"{metrics['top_band_avg_line_overloads']:.2f} | {metrics['bottom_band_avg_line_overloads']:.2f} |"
            )
        lines.append("")

    overall = summary["overall"]
    lines.extend(
        [
            "## 4. Overall Findings",
            "",
            "| method | row_count | predicted_negative_rate | top1_hit_rate | positive_avg_reward_delta | negative_avg_reward_delta | top_band_avg_reward_delta | bottom_band_avg_reward_delta | top_band_avg_line_overloads | bottom_band_avg_line_overloads |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for method_name, metrics in overall.items():
        lines.append(
            f"| {method_name} | {metrics['row_count']} | {metrics['predicted_negative_rate']:.3f} | {metrics['top1_hit_rate']:.3f} | "
            f"{metrics['positive_avg_reward_delta'] if metrics['positive_avg_reward_delta'] is not None else 'N/A'} | "
            f"{metrics['negative_avg_reward_delta'] if metrics['negative_avg_reward_delta'] is not None else 'N/A'} | "
            f"{metrics['top_band_avg_reward_delta']:.4f} | {metrics['bottom_band_avg_reward_delta']:.4f} | "
            f"{metrics['top_band_avg_line_overloads']:.2f} | {metrics['bottom_band_avg_line_overloads']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Interpretation",
            "",
            "- If top-band score candidates are not consistently better in reward delta than bottom-band candidates, score should not be used as an aggressive hard-ranking oracle.",
            "- If predicted-negative candidates carry higher overloads or lower success rates, a conservative instability prefilter is justified.",
            "- The preferred next step is therefore a conservative prefilter that removes only model-clearly-unstable candidates while keeping a fallback reserve candidate.",
            "",
            "## Artifact Paths",
            "",
            f"- raw_csv: `{summary['raw_csv_path']}`",
            f"- summary_json: `{summary['summary_json_path']}`",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) if args.output_dir else REPORTS_ROOT / f"llm_candidate_signal_audit_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict[str, Any]] = []
    cases = []
    for case_spec in DEFAULT_CASES:
        rows, summary = audit_case(case_spec, tasks_per_case=args.tasks_per_case)
        all_rows.extend(rows)
        cases.append(summary)

    overall = {}
    for method_name in AUDIT_METHODS:
        method_rows = [row for row in all_rows if row["method_name"] == method_name]
        top1_hits = []
        for case in cases:
            top1_hits.extend(
                1.0 if item["top1_hit"] else 0.0
                for item in case["per_method"][method_name]["task_level"]
            )
        overall[method_name] = {
            **summarize_group(method_rows),
            "top1_hit_rate": statistics.mean(top1_hits) if top1_hits else 0.0,
        }

    raw_csv_path = output_dir / "candidate_signal_rows.csv"
    with raw_csv_path.open("w", newline="", encoding="utf-8-sig") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    summary = {
        **build_task_definition_metadata(
            eval_window_days=DEFAULT_EVAL_WINDOW_DAYS,
            planning_horizon_days=TARGET_HORIZON_DAYS,
        ),
        "created_at": datetime.now().isoformat(),
        "tasks_per_case": int(args.tasks_per_case),
        "cases": cases,
        "overall": overall,
        "raw_csv_path": str(raw_csv_path),
    }
    summary_json_path = output_dir / "candidate_signal_audit_summary.json"
    summary["summary_json_path"] = str(summary_json_path)
    write_json(summary_json_path, summary)

    report_path = output_dir / "candidate_signal_audit_report.md"
    report_path.write_text(render_report(summary), encoding="utf-8")

    print(f"raw_csv: {raw_csv_path}")
    print(f"summary_json: {summary_json_path}")
    print(f"report_markdown: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
