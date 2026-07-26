#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""402-only shield calibration diagnostics for critic -> shield -> planner closure."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate runtime shield thresholds from actual 402 planner traces")
    parser.add_argument("--runs-dir", required=True)
    parser.add_argument("--planner-results", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def f(value: Any, default: float = 0.0) -> float:
    try:
        if value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def iter_profiles(run: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    for profile in run.get("candidate_trace", []) or []:
        yield profile
    if run.get("candidate_trace"):
        return
    for task_trace in run.get("planner_trace", []) or []:
        for profile in task_trace.get("candidate_profiles", []) or []:
            yield profile


def head_value(profile: Dict[str, Any], head: str) -> float:
    heads = profile.get("critic_head_scores") or {}
    if head in heads:
        return f(heads.get(head))
    if head == "overload_risk":
        return f(profile.get("physical_risk_max"))
    return f(profile.get("physical_risk_max"))


def sweep_decision(profile: Dict[str, Any], overload_threshold: float, overload_confidence: float, voltage_threshold: float, convergence_threshold: float) -> str:
    confidence = f(profile.get("critic_confidence"))
    if confidence <= 0.0:
        return "none"
    if confidence >= overload_confidence and head_value(profile, "overload_risk") >= overload_threshold:
        return "veto_overload"
    if confidence >= 0.16 and head_value(profile, "convergence_risk") >= convergence_threshold:
        return "veto_convergence"
    if confidence >= 0.12 and head_value(profile, "voltage_risk") >= voltage_threshold:
        return "soft_voltage"
    return "none"


def summarize_actual(planner_rows: List[Dict[str, str]]) -> Dict[str, Any]:
    by_method: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in planner_rows:
        by_method[row["method_name"]].append(row)
    summary = {}
    for method, rows in by_method.items():
        summary[method] = {
            "avg_reward": statistics.mean(f(row.get("total_reward")) for row in rows),
            "avg_line_overloads": statistics.mean(f(row.get("line_overloads")) for row in rows),
            "avg_max_line_loading": statistics.mean(f(row.get("max_line_loading")) for row in rows),
            "avg_veto_rate": statistics.mean(f(row.get("veto_rate")) for row in rows),
            "avg_intervention_rate": statistics.mean(f(row.get("critic_intervention_rate")) for row in rows),
            "runs": len(rows),
        }
    return summary


def main() -> int:
    args = parse_args()
    runs_dir = Path(args.runs_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    planner_rows = read_csv(Path(args.planner_results))
    actual_summary = summarize_actual(planner_rows)

    run_payloads = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(runs_dir.glob("*.json"))]
    sweep_rows: List[Dict[str, Any]] = []
    overload_thresholds = [0.46, 0.50, 0.54, 0.58]
    overload_confidences = [0.06, 0.08, 0.10, 0.12, 0.16]
    for overload_threshold in overload_thresholds:
        for overload_confidence in overload_confidences:
            counter: Counter[str] = Counter()
            selected_counter: Counter[str] = Counter()
            by_method: Counter[str] = Counter()
            candidate_count = 0
            overload_marker_count = 0
            selected_overload_marker_count = 0
            for run in run_payloads:
                method = str(run.get("method_name", ""))
                if "critic" not in method:
                    continue
                for profile in iter_profiles(run):
                    candidate_count += 1
                    if profile.get("overload_case_marker"):
                        overload_marker_count += 1
                    decision = sweep_decision(
                        profile,
                        overload_threshold=overload_threshold,
                        overload_confidence=overload_confidence,
                        voltage_threshold=0.62,
                        convergence_threshold=0.78,
                    )
                    counter[decision] += 1
                    if profile.get("selected_by_runtime"):
                        selected_counter[decision] += 1
                        if profile.get("overload_case_marker"):
                            selected_overload_marker_count += 1
                    if decision != "none":
                        by_method[method] += 1
            veto_count = counter["veto_overload"] + counter["veto_convergence"]
            selected_veto_count = selected_counter["veto_overload"] + selected_counter["veto_convergence"]
            sweep_rows.append(
                {
                    "diagnostic_only": True,
                    "overload_threshold": overload_threshold,
                    "overload_confidence": overload_confidence,
                    "candidate_count": candidate_count,
                    "overload_marker_count": overload_marker_count,
                    "selected_overload_marker_count": selected_overload_marker_count,
                    "veto_count": veto_count,
                    "soft_voltage_count": counter["soft_voltage"],
                    "selected_veto_count": selected_veto_count,
                    "selected_soft_voltage_count": selected_counter["soft_voltage"],
                    "veto_rate": veto_count / max(candidate_count, 1),
                    "selected_veto_rate": selected_veto_count / max(sum(selected_counter.values()), 1),
                    "interventions_by_method": json.dumps(dict(by_method), ensure_ascii=False),
                }
            )
    write_csv(output_dir / "shield_threshold_sweep.csv", sweep_rows)

    best_row = min(
        sweep_rows,
        key=lambda row: (
            abs(float(row["selected_veto_rate"]) - 0.18),
            -float(row["veto_rate"]),
        ),
    ) if sweep_rows else {}
    report = [
        "# shield 标定报告",
        "",
        "## 范围",
        "- 系统：仅 `yantian_402`",
        "- sweep 类型：基于真实 planner candidate trace 的诊断回放",
        "- 注意：该 sweep 只用于判断阈值区间，不替代最终 paired benchmark。",
        "",
        "## 当前真实 planner 结果汇总",
    ]
    for method, item in sorted(actual_summary.items()):
        report.append(
            f"- `{method}`: reward={item['avg_reward']:.4f}, line_overloads={item['avg_line_overloads']:.2f}, "
            f"max_loading={item['avg_max_line_loading']:.2f}, intervention={item['avg_intervention_rate']:.4f}, veto={item['avg_veto_rate']:.4f}"
        )
    report.extend(
        [
            "",
            "## 建议阈值区间",
            f"- overload_threshold: `{best_row.get('overload_threshold', '')}`",
            f"- overload_confidence: `{best_row.get('overload_confidence', '')}`",
            f"- selected_veto_rate: `{float(best_row.get('selected_veto_rate', 0.0)):.4f}`",
            "",
            "## 解读",
            "- old critic 的 shield 行为在 actor 路径上偏保守。",
            "- critic_v2 的 current shield 偏温和，现有 physical-max 阈值基本无法触发。",
            "- closure profile 需要使用 overload-head-specific 阈值，并把 confidence gate 调得比 legacy physical-max 路径更低。",
        ]
    )
    (output_dir / "shield_calibration_report.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"actual_summary": actual_summary, "recommended_band": best_row}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
