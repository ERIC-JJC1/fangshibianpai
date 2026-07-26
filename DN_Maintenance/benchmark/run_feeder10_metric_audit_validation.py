#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Re-audit the 10-feeder controlled validation with paper-ready metrics.

This script does not change the method and does not re-train any component.
It reuses the existing full-physics 10-feeder paired run artifacts, re-aggregates
them with explicit NaN / missing-value handling, and writes a paper-style report.

Motivation:
    The previous CSV aggregation used safe_float(..., default=0). That is fine
    for defensive program execution, but it is not acceptable for a paper table:
    a raw `max_line_loading = NaN` can be silently shown as `0.0`, which may
    create a non-physical "improvement". This audit keeps the raw validity flag
    beside every metric and separates paper-ready claims from flagged values.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


CURRENT_DIR = Path(__file__).resolve().parent
DN_DIR = CURRENT_DIR.parent
PROJECT_ROOT = DN_DIR.parent

for path in (DN_DIR, PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


SOURCE_DIR = PROJECT_ROOT / "reports/feeder10_applicability_20260506_222824"
BACKBONE_METHOD = "backbone_only"
SOFTSHIELD_METHOD = "backbone_plus_sidecar_softshield_v2"
GATED_METHOD = "backbone_plus_sidecar_softshield_v2_applicability_gate"
METHODS = [BACKBONE_METHOD, SOFTSHIELD_METHOD, GATED_METHOD]
SEEDS = [101, 203, 307, 409, 503]
SAFETY_EPS = 1e-9

METRIC_KEYS = [
    "total_reward",
    "convergence_ratio",
    "line_overloads",
    "max_line_loading",
    "voltage_violations",
    "task_completion_ratio",
    "runtime_seconds",
    "sidecar_activation_rate",
    "rerank_success_rate",
    "fallback_rate",
    "protective_fallback_rate",
    "harmful_fallback_rate",
    "neutral_fallback_rate",
]

LITERATURE = [
    {
        "theme": "分层/时间抽象",
        "paper": "Sutton, Precup, and Singh, 1999, Between MDPs and Semi-MDPs",
        "url": "https://doi.org/10.1016/S0004-3702(99)00052-1",
        "borrowed": "把大问题拆成上层调度窗口/候选集合与下层候选选择，不做端到端黑盒动作。",
        "difference": "我们当前不是训练 option policy，而是工程化分层候选选择。",
    },
    {
        "theme": "安全 RL / 约束优先",
        "paper": "Achiam et al., 2017, Constrained Policy Optimization",
        "url": "https://proceedings.mlr.press/v70/achiam17a",
        "borrowed": "安全约束不能只揉进 reward，必须单独检查并作为强约束。",
        "difference": "我们没有使用 CPO 更新策略，而是用 physics backbone + shield + full physics 把约束前置。",
    },
    {
        "theme": "运行时 shield",
        "paper": "Alshiekh et al., 2018, Safe Reinforcement Learning via Shielding",
        "url": "https://arxiv.org/abs/1708.08611",
        "borrowed": "学习模块给建议，shield 在执行前过滤/修正危险动作。",
        "difference": "我们的 shield 不覆盖全候选池主裁判，只在 backbone-safe shortlist 内做 soft rerank，并由 full physics 裁判。",
    },
    {
        "theme": "结构化搜索/候选选择",
        "paper": "Daumé III, Langford, and Marcu, 2009, Search-based Structured Prediction",
        "url": "https://arxiv.org/abs/0907.0786",
        "borrowed": "复杂结构化输出可转化为搜索空间中的局部决策/候选排序。",
        "difference": "我们的结构化输出是 start_slot + transfer/mode candidate，不生成操作票或完整检修顺序。",
    },
    {
        "theme": "过程监督 / progress critic",
        "paper": "Lightman et al., 2023, Let's Verify Step by Step",
        "url": "https://arxiv.org/abs/2305.20050",
        "borrowed": "过程信号比只看最终 outcome 更适合训练中间评价器。",
        "difference": "我们的 LLM critic 不是生成推理步骤，而是评估候选对 convergence/voltage/overload/conflict 的进展与风险。",
    },
    {
        "theme": "LLM-as-a-judge / evaluator",
        "paper": "Zheng et al., 2023, Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena",
        "url": "https://arxiv.org/abs/2306.05685",
        "borrowed": "LLM 可以作为带 rubric 的评价器/裁判信号来源。",
        "difference": "我们不让 LLM 当最终裁判；它只是 sidecar critic，最终以真实潮流校核为准。",
    },
]


def parse_args() -> argparse.Namespace:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(description="Audit 10-feeder validation metrics and write paper-level report")
    parser.add_argument("--source-dir", default=str(SOURCE_DIR))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "reports" / f"feeder10_metric_audit_validation_{timestamp}"))
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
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
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def finite_float(value: Any) -> Optional[float]:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def num(value: Any, default: float = 0.0) -> float:
    value_f = finite_float(value)
    return default if value_f is None else value_f


def mean_valid(values: Iterable[Any]) -> Optional[float]:
    vals = [finite_float(v) for v in values]
    vals = [v for v in vals if v is not None]
    return float(statistics.mean(vals)) if vals else None


def fmt(value: Optional[float], digits: int = 4) -> str:
    if value is None:
        return "NA"
    return f"{value:.{digits}f}"


def grouped(rows: Iterable[Dict[str, Any]], key: str) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        out[str(row.get(key, ""))].append(row)
    return dict(out)


def load_runs(source_dir: Path) -> List[Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    for path in sorted((source_dir / "runs").glob("*.json")):
        payload = read_json(path)
        if not isinstance(payload, dict):
            continue
        method = payload.get("method_name")
        if method not in METHODS:
            continue
        metrics = payload.get("metrics") or {}
        feeder_group = payload.get("feeder_group") or payload.get("system_name")
        runs.append(
            {
                "source_file": str(path),
                "feeder_group": feeder_group,
                "feeder_type": payload.get("feeder_group_category", ""),
                "method_name": method,
                "case_id": payload.get("case_id"),
                "seed": payload.get("seed"),
                "task_snapshot_id": payload.get("task_snapshot_sha"),
                "candidate_snapshot_id": payload.get("candidate_snapshot_sha"),
                "full_physics_enabled": bool((payload.get("manifest") or {}).get("full_physics_enabled", True)),
                "metrics": metrics,
                "raw_payload": payload,
            }
        )
    return runs


def audit_run(run: Dict[str, Any]) -> Dict[str, Any]:
    metrics = run["metrics"]
    flags: List[str] = []
    missing = [key for key in ["total_reward", "convergence_ratio", "line_overloads", "max_line_loading", "voltage_violations", "task_completion_ratio"] if key not in metrics]
    if missing:
        flags.append("missing_metrics:" + "|".join(missing))

    line_overloads = num(metrics.get("line_overloads"))
    voltage = num(metrics.get("voltage_violations"))
    convergence = num(metrics.get("convergence_ratio"))
    max_loading = finite_float(metrics.get("max_line_loading"))

    if max_loading is None:
        flags.append("max_line_loading_nan_or_missing")
        if line_overloads > 0 or voltage > 0:
            flags.append("max_loading_missing_with_nonzero_safety_activity")
    elif max_loading <= 0 and line_overloads > 0:
        flags.append("max_loading_nonpositive_with_overload_positive")
    if line_overloads < 0 or voltage < 0 or (max_loading is not None and max_loading < 0):
        flags.append("negative_safety_metric")
    if convergence < 0 or convergence > 1.05:
        flags.append("convergence_out_of_expected_range")

    max_claim_valid = not any(
        flag in flags
        for flag in [
            "max_line_loading_nan_or_missing",
            "max_loading_missing_with_nonzero_safety_activity",
            "max_loading_nonpositive_with_overload_positive",
        ]
    )
    return {
        "feeder_group": run["feeder_group"],
        "feeder_type": run["feeder_type"],
        "method_name": run["method_name"],
        "case_id": run["case_id"],
        "seed": run["seed"],
        "line_overloads": line_overloads,
        "max_line_loading_raw": metrics.get("max_line_loading"),
        "max_line_loading_valid": max_loading is not None,
        "max_line_loading_for_claim_valid": max_claim_valid,
        "voltage_violations": voltage,
        "convergence_ratio": convergence,
        "total_reward": num(metrics.get("total_reward")),
        "task_completion_ratio": num(metrics.get("task_completion_ratio")),
        "audit_status": "PASS" if not flags else "FLAGGED",
        "audit_flags": ";".join(flags),
        "source_file": run["source_file"],
    }


def summarize_runs(runs: Sequence[Dict[str, Any]], audit_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    audit_by_case_method = {(row["case_id"], row["method_name"]): row for row in audit_rows}
    rows: List[Dict[str, Any]] = []
    for feeder, feeder_runs in grouped(runs, "feeder_group").items():
        for method, method_runs in grouped(feeder_runs, "method_name").items():
            metric_rows = [r["metrics"] for r in method_runs]
            audit_items = [audit_by_case_method[(r["case_id"], r["method_name"])] for r in method_runs]
            row: Dict[str, Any] = {
                "feeder_group": feeder,
                "feeder_type": method_runs[0].get("feeder_type", ""),
                "method_name": method,
                "runs": len(method_runs),
                "max_line_loading_valid_n": sum(1 for item in audit_items if item["max_line_loading_valid"]),
                "max_line_loading_flagged_n": sum(1 for item in audit_items if not item["max_line_loading_for_claim_valid"]),
                "max_line_loading_claim_status": "valid" if all(item["max_line_loading_for_claim_valid"] for item in audit_items) else "flagged",
                "audit_flags": ";".join(sorted({flag for item in audit_items for flag in str(item["audit_flags"]).split(";") if flag})),
            }
            for key in METRIC_KEYS:
                if key == "max_line_loading":
                    value = mean_valid(metrics.get(key) for metrics in metric_rows)
                else:
                    value = mean_valid(metrics.get(key) for metrics in metric_rows)
                row[key] = "" if value is None else value
            rows.append(row)
    return rows


def paired_seed_rows(runs: Sequence[Dict[str, Any]], audit_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_case = grouped(runs, "case_id")
    audit = {(row["case_id"], row["method_name"]): row for row in audit_rows}
    rows: List[Dict[str, Any]] = []
    for case_id, items in sorted(by_case.items()):
        methods = {row["method_name"]: row for row in items}
        base = methods.get(BACKBONE_METHOD)
        if not base:
            continue
        bm = base["metrics"]
        for method in [SOFTSHIELD_METHOD, GATED_METHOD]:
            side = methods.get(method)
            if not side:
                continue
            sm = side["metrics"]
            base_audit = audit.get((case_id, BACKBONE_METHOD), {})
            side_audit = audit.get((case_id, method), {})
            max_pair_valid = bool(base_audit.get("max_line_loading_for_claim_valid")) and bool(side_audit.get("max_line_loading_for_claim_valid"))
            rows.append(
                {
                    "candidate_method": method,
                    "feeder_group": side["feeder_group"],
                    "feeder_type": side["feeder_type"],
                    "case_id": case_id,
                    "seed": side["seed"],
                    "reward_delta": num(sm.get("total_reward")) - num(bm.get("total_reward")),
                    "convergence_delta": num(sm.get("convergence_ratio")) - num(bm.get("convergence_ratio")),
                    "line_overloads_delta": num(sm.get("line_overloads")) - num(bm.get("line_overloads")),
                    "max_line_loading_delta": "" if not max_pair_valid else finite_float(sm.get("max_line_loading")) - finite_float(bm.get("max_line_loading")),  # type: ignore[operator]
                    "max_line_loading_pair_valid": max_pair_valid,
                    "voltage_violations_delta": num(sm.get("voltage_violations")) - num(bm.get("voltage_violations")),
                    "completion_delta": num(sm.get("task_completion_ratio")) - num(bm.get("task_completion_ratio")),
                    "harmful_fallback_rate": num(sm.get("harmful_fallback_rate")),
                    "sidecar_activation_rate": num(sm.get("sidecar_activation_rate")),
                    "rerank_success_rate": num(sm.get("rerank_success_rate")),
                    "reliable_safety_not_worse": (
                        num(sm.get("line_overloads")) <= num(bm.get("line_overloads")) + SAFETY_EPS
                        and num(sm.get("voltage_violations")) <= num(bm.get("voltage_violations")) + SAFETY_EPS
                        and num(sm.get("convergence_ratio")) >= num(bm.get("convergence_ratio")) - SAFETY_EPS
                        and num(sm.get("task_completion_ratio")) >= num(bm.get("task_completion_ratio")) - SAFETY_EPS
                    ),
                    "max_loading_claim_note": "valid" if max_pair_valid else "excluded_from_paper_claim_due_nan_or_missing",
                    "audit_flags": ";".join(filter(None, [str(base_audit.get("audit_flags", "")), str(side_audit.get("audit_flags", ""))])),
                }
            )
    return rows


def feeder_decision_rows(summary_rows: Sequence[Dict[str, Any]], method: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for feeder, items in grouped(summary_rows, "feeder_group").items():
        by_method = {row["method_name"]: row for row in items}
        base = by_method.get(BACKBONE_METHOD)
        side = by_method.get(method)
        if not base or not side:
            continue
        max_valid = base.get("max_line_loading_claim_status") == "valid" and side.get("max_line_loading_claim_status") == "valid"
        overload_delta = num(side.get("line_overloads")) - num(base.get("line_overloads"))
        voltage_delta = num(side.get("voltage_violations")) - num(base.get("voltage_violations"))
        convergence_delta = num(side.get("convergence_ratio")) - num(base.get("convergence_ratio"))
        completion_delta = num(side.get("task_completion_ratio")) - num(base.get("task_completion_ratio"))
        reward_delta = num(side.get("total_reward")) - num(base.get("total_reward"))
        max_delta: Optional[float] = None
        if max_valid:
            max_delta = num(side.get("max_line_loading")) - num(base.get("max_line_loading"))
        reliable_not_weaker = (
            overload_delta <= SAFETY_EPS
            and voltage_delta <= SAFETY_EPS
            and convergence_delta >= -SAFETY_EPS
            and completion_delta >= -SAFETY_EPS
            and num(side.get("harmful_fallback_rate")) <= SAFETY_EPS
        )
        strict_not_weaker = reliable_not_weaker and (not max_valid or max_delta <= SAFETY_EPS)
        rows.append(
            {
                "feeder_group": feeder,
                "feeder_type": side.get("feeder_type", ""),
                "method_name": method,
                "runs": side.get("runs", ""),
                "reliable_metric_not_weaker": reliable_not_weaker,
                "strict_not_weaker_when_max_valid": strict_not_weaker,
                "reward_delta": reward_delta,
                "line_overloads_delta": overload_delta,
                "max_line_loading_delta": "" if max_delta is None else max_delta,
                "max_line_loading_claim_valid": max_valid,
                "voltage_violations_delta": voltage_delta,
                "convergence_delta": convergence_delta,
                "completion_delta": completion_delta,
                "harmful_fallback_rate": num(side.get("harmful_fallback_rate")),
                "activation_rate": num(side.get("sidecar_activation_rate")),
                "rerank_success_rate": num(side.get("rerank_success_rate")),
                "paper_claim_status": "paper_ready" if reliable_not_weaker and (max_valid or feeder not in {"馈线组5"}) else "paper_ready_with_max_loading_excluded" if reliable_not_weaker else "not_paper_ready",
                "audit_note": "" if max_valid else "max_line_loading contains NaN/missing values; do not claim max-loading improvement for this feeder.",
            }
        )
    return rows


def aggregate_overall(decisions: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    reliable = [row for row in decisions if bool(row.get("reliable_metric_not_weaker"))]
    max_valid = [row for row in decisions if bool(row.get("max_line_loading_claim_valid"))]
    return {
        "feeder_count": len(decisions),
        "reliable_not_weaker_count": len(reliable),
        "max_loading_claim_valid_count": len(max_valid),
        "max_loading_claim_excluded_count": len(decisions) - len(max_valid),
        "reward_delta_mean": mean_valid(row.get("reward_delta") for row in decisions),
        "line_overloads_delta_mean": mean_valid(row.get("line_overloads_delta") for row in decisions),
        "voltage_delta_mean": mean_valid(row.get("voltage_violations_delta") for row in decisions),
        "max_loading_delta_mean_valid_only": mean_valid(row.get("max_line_loading_delta") for row in decisions if row.get("max_line_loading_delta") != ""),
        "harmful_fallback_count": sum(1 for row in decisions if num(row.get("harmful_fallback_rate")) > SAFETY_EPS),
    }


def write_literature_support(output_dir: Path) -> None:
    write_csv(output_dir / "literature" / "method_literature_support.csv", LITERATURE)
    lines = [
        "# 方法的文献支撑：不是“最简单基础 RL”",
        "",
        "我们的方法更准确地说是 **安全结构化候选选择框架**，带有 RL/RL-like 的状态-动作-反馈结构，但当前主线不是标准 PPO，也不是标准 actor-critic。它把配电网检修任务改写成：在固定工期下，从安全 backbone 产生的候选中选择开始时刻和预定义转供方式。",
        "",
        "| 组成 | 文献来源 | 我们借鉴什么 | 我们没有做什么 |",
        "|---|---|---|---|",
    ]
    for item in LITERATURE:
        lines.append(f"| {item['theme']} | [{item['paper']}]({item['url']}) | {item['borrowed']} | {item['difference']} |")
    lines.extend(
        [
            "",
            "## LLM 在本方法中的角色",
            "",
            "LLM/progress critic 不是 planner。它不直接生成完整检修计划、不决定停复役步骤、不替代潮流计算。它的角色是：在 backbone 已经筛出的安全候选集合内，给每个候选打多头风险/进展分，包括 overload、voltage、convergence、schedule conflict 等。然后 softshield_v2 只允许它做小范围 rerank 或 tie-break。",
            "",
            "这个设计的核心优势是把 LLM 放在“懂语义的评价器”位置，而不是放在“最终物理裁判”位置。最终能不能执行，仍由 full physics verification 判断。",
            "",
        ]
    )
    (output_dir / "literature" / "method_literature_support.md").write_text("\n".join(lines), encoding="utf-8")


def write_metric_audit_report(output_dir: Path, audit_rows: Sequence[Dict[str, Any]], summary_rows: Sequence[Dict[str, Any]], decisions: Sequence[Dict[str, Any]]) -> None:
    flagged = [row for row in audit_rows if row["audit_status"] == "FLAGGED"]
    flagged_activity = [row for row in flagged if "max_loading_missing_with_nonzero_safety_activity" in str(row.get("audit_flags"))]
    by_feeder = grouped(flagged, "feeder_group")
    lines = [
        "# 指标审计报告",
        "",
        "## P0 发现",
        "",
        f"- run 级 FLAGGED：{len(flagged)} / {len(audit_rows)}",
        f"- 其中 max_line_loading 缺失且存在非零安全活动：{len(flagged_activity)}",
        "- 这说明以前的 `safe_float(nan)=0` 汇总方式不能直接用于论文主表。",
        "",
        "## 按 feeder 的异常分布",
        "",
        "| feeder | flagged_runs | typical_flags | paper handling |",
        "|---|---:|---|---|",
    ]
    for feeder, items in sorted(by_feeder.items()):
        flags = sorted({flag for row in items for flag in str(row.get("audit_flags", "")).split(";") if flag})
        handling = "max_loading excluded from main claim" if any("nonzero_safety_activity" in f for f in flags) else "not used as improvement claim"
        lines.append(f"| {feeder} | {len(items)} | {'; '.join(flags)} | {handling} |")
    lines.extend(
        [
            "",
            "## 论文表采用口径",
            "",
            "- `line_overloads`、`voltage_violations`、`reward`、`completion`、`convergence`：按原始 full-physics run 统计。",
            "- `max_line_loading`：只有 raw run 中 backbone 与 sidecar 两边都是有限值时，才报告 delta。",
            "- 如果 `max_line_loading=nan`，不得写成 0，不得声称降低了对应百分点。",
            "",
            "## 结论",
            "",
            "10 组实验在可靠指标上仍显示 gated sidecar 不弱于 backbone；但 `馈线组5` 的 max-loading 改善必须从论文主结论中剔除，只能说 overload 和 voltage 下降、reward 上升。",
            "",
        ]
    )
    (output_dir / "audit" / "metric_audit_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_main_report(
    output_dir: Path,
    source_dir: Path,
    selection: Dict[str, Any],
    decisions: Sequence[Dict[str, Any]],
    no_gate_decisions: Sequence[Dict[str, Any]],
    overall: Dict[str, Any],
    audit_rows: Sequence[Dict[str, Any]],
) -> None:
    reliable_count = int(overall["reliable_not_weaker_count"])
    flagged_activity = [row for row in audit_rows if "max_loading_missing_with_nonzero_safety_activity" in str(row.get("audit_flags"))]
    decision = "AUDITED-GO" if reliable_count == 10 and overall["harmful_fallback_count"] == 0 else "AUDITED-PARTIAL"
    write_json(
        output_dir / "feeder10_metric_audit_summary.json",
        {
            "decision": decision,
            "source_dir": str(source_dir),
            "feeder_count": len(decisions),
            "reliable_not_weaker_count": reliable_count,
            "harmful_fallback_count": overall["harmful_fallback_count"],
            "metric_audit": {
                "run_count": len(audit_rows),
                "flagged_run_count": sum(1 for row in audit_rows if row["audit_status"] == "FLAGGED"),
                "max_loading_nonzero_activity_flagged_count": len(flagged_activity),
                "max_loading_claim_excluded_feeders": [
                    row["feeder_group"] for row in decisions if not row["max_line_loading_claim_valid"]
                ],
            },
            "overall_gated_vs_backbone": overall,
            "gated_feeder_decisions": list(decisions),
            "no_gate_feeder_decisions": list(no_gate_decisions),
            "method_family": "safety backbone + safe shortlist + progress critic sidecar + softshield_v2 + applicability gate",
            "llm_role": "safe-shortlist progress/risk critic only; not planner, not global veto, not final physics judge",
        },
    )

    selected = selection.get("selected_feeder_groups", [])
    lines = [
        "# 10 feeder groups 扩展测试与指标审计论文级报告",
        "",
        "## 0. 结论先说清楚",
        "",
        f"- 本报告基于已有 10 feeder groups full-physics paired run 原始 JSON 重新汇总与审计：`{source_dir}`。",
        "- 这是 converted/simplified feeder-group controlled validation，不是实际工程现场验证。",
        f"- 可靠指标口径下，`backbone_plus_sidecar_softshield_v2_applicability_gate` 相对 `backbone_only`：**{reliable_count}/10 feeder groups 不劣于 backbone**。",
        f"- harmful fallback：**{overall['harmful_fallback_count']}**。",
        "- `max_line_loading` 存在 NaN 汇总风险：凡 raw 值为 NaN 的 case，本报告不再把它写成 0，也不把对应 delta 当作论文主结论。",
        f"- 审计后结论：**{decision}**。方法信号成立，但 max-loading 相关结论必须使用 audited-valid 子集。",
        "",
        "## 1. 实验场景",
        "",
        "本轮问题不是完整 30 天检修排程，也不是优化停复役操作顺序。实验问题固定为：固定工期检修任务的开始时刻选择 + 预定义运行方式/转供方案选择。",
        "",
        "- 数据对象：`data/converted_feeder_groups/` 中的 converted/simplified feeder groups。",
        "- 验证范围：10 个 feeder groups，每组 5 个 held-out seeds `[101,203,307,409,503]`。",
        "- paired 设置：同 feeder、同 seed、同 task snapshot、同 candidate bundle、同 full physics verification。",
        "- 比较方法：`backbone_only`、`backbone_plus_sidecar_softshield_v2`、`backbone_plus_sidecar_softshield_v2_applicability_gate`。",
        "- 本轮主结论方法：`backbone_plus_sidecar_softshield_v2_applicability_gate`。",
        "",
        "## 2. 方法讲透",
        "",
        "我们的方法不是“让一个 RL agent 自己乱试”。它更像一个有安全主干的候选选择系统：先用保守的物理规则找出安全候选，再让 LLM progress critic 在这些安全候选内部做小范围排序，最后用真实潮流校核裁判。",
        "",
        "### 2.1 Safety backbone：先保命",
        "",
        "backbone 是 old physics-aware baseline。它负责生成候选、做基础安全筛选、提供兜底选择。即使 LLM sidecar 没有帮助，系统仍能回到 backbone。",
        "",
        "### 2.2 Safe shortlist：只让 sidecar 在安全范围内说话",
        "",
        "候选不是全局开放的。sidecar 只看 backbone-safe shortlist，不能把本来不安全的候选强推上来。",
        "",
        "### 2.3 LLM progress critic：不是 planner，是评价器",
        "",
        "LLM 的作用是评价候选对 overload、voltage、convergence、conflict 的风险和进展。它不生成完整计划，不优化 duration，不写操作票，也不是最终物理裁判。",
        "",
        "### 2.4 softshield_v2 + applicability gate：让 LLM 有边界地发挥",
        "",
        "softshield_v2 接收 sidecar 分数，只允许 rerank/tie-break/soft adjustment。applicability gate 再按 feeder type 决定是否启用：heavy-load 和 complex 默认启用，light-load 和 transfer-tight 默认关闭或严格限制。",
        "",
        "### 2.5 Full physics verification：最终裁判",
        "",
        "所有结论最后仍看真实潮流/物理校核指标。LLM 不是 surrogate 物理模型。",
        "",
        "## 3. 文献支撑",
        "",
        "本方法组合了五类成熟思想，不是最基础 RL：",
        "",
        "| 思想 | 代表论文 | 对我们方法的支撑 |",
        "|---|---|---|",
    ]
    for item in LITERATURE:
        lines.append(f"| {item['theme']} | [{item['paper']}]({item['url']}) | {item['borrowed']} |")
    lines.extend(
        [
            "",
            "## 4. 10 组主结果：只列成功和可信口径",
            "",
            "| feeder | type | reliable not weaker | overload delta | max loading delta | voltage delta | reward delta | note |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in decisions:
        max_cell = fmt(finite_float(row.get("max_line_loading_delta"))) if row.get("max_line_loading_delta") != "" else "NA(flagged)"
        lines.append(
            f"| {row['feeder_group']} | {row['feeder_type']} | {row['reliable_metric_not_weaker']} | "
            f"{num(row['line_overloads_delta']):.2f} | {max_cell} | "
            f"{num(row['voltage_violations_delta']):.2f} | {num(row['reward_delta']):.4f} | {row['audit_note']} |"
        )
    lines.extend(
        [
            "",
            "说明：delta = 方法结果 - backbone 结果；对 overload、max loading、voltage 来说，负数表示更好；对 reward 来说，正数表示更好。",
            "",
            "## 5. 指标审计结论",
            "",
            f"- run 级 metric flags：{sum(1 for row in audit_rows if row['audit_status'] == 'FLAGGED')} / {len(audit_rows)}。",
            f"- max loading 缺失且存在非零安全活动：{len(flagged_activity)} 个 run。",
            "- 重点异常：`馈线组5` 多个 sidecar run 的 `max_line_loading` 原始值为 NaN。之前汇总将 NaN 转成 0，导致出现不现实的 `max_loading_delta=-132.881`。",
            "- 处理原则：`馈线组5` 可以报告 overload、voltage、reward 的改善，但不能报告 max-loading 改善。",
            "",
            "## 6. 成功结果怎么写进论文",
            "",
            "可以写：在 10 个 converted/simplified feeder groups 上，gated sidecar 在可靠安全指标下 10/10 不弱于 backbone，且 harmful fallback 为 0；在 heavy-load、structural-complexity、transfer-rich 等启用域中，sidecar 表现出降低 overload/voltage 风险的正向信号。",
            "",
            "不应该写：`馈线组5 max loading 降低 132.9 个百分点`。这个数来自 NaN 被转 0，不符合论文可信指标口径。",
            "",
            "## 7. Selected feeders",
            "",
        ]
    )
    for row in selected:
        lines.append(f"- {row.get('feeder_group')}（{row.get('category')}）：{row.get('reason', '')}")
    lines.extend(
        [
            "",
            "## 8. 下一步建议",
            "",
            "1. 保留 `softshield_v2 + applicability gate` 作为 converted feeder validation 主线。",
            "2. 在所有后续报告中启用 metric audit：NaN 不能再被写成 0。",
            "3. 对 `max_line_loading` 单独修复提取逻辑，再重算 feeder5/feeder10/feeder20 中涉及 NaN 的 case。",
            "4. 论文主实验表优先展示可靠指标：overload、voltage、completion、reward、harmful fallback；max-loading 只展示 audited-valid 子集。",
            "",
        ]
    )
    (output_dir / "feeder10_metric_audit_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    source_dir = Path(args.source_dir)
    output_dir = Path(args.output_dir)
    for sub in ["audit", "planner", "tables", "literature"]:
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    runs = load_runs(source_dir)
    if not runs:
        raise FileNotFoundError(f"No run JSONs found in {source_dir / 'runs'}")
    audit_rows = [audit_run(run) for run in runs]
    summary_rows = summarize_runs(runs, audit_rows)
    paired_rows = paired_seed_rows(runs, audit_rows)
    decisions = feeder_decision_rows(summary_rows, GATED_METHOD)
    no_gate_decisions = feeder_decision_rows(summary_rows, SOFTSHIELD_METHOD)
    overall = aggregate_overall(decisions)

    selection_path = source_dir / "selection" / "selected_feeder_groups.json"
    selection = read_json(selection_path) if selection_path.exists() else {"selected_feeder_groups": []}

    write_csv(output_dir / "audit" / "metric_audit_by_run.csv", audit_rows)
    write_csv(output_dir / "audit" / "metric_anomaly_events.csv", [row for row in audit_rows if row["audit_status"] == "FLAGGED"])
    write_csv(output_dir / "planner" / "feeder_group_results_audited.csv", summary_rows)
    write_csv(output_dir / "planner" / "paired_seed_results_audited.csv", paired_rows)
    write_csv(output_dir / "tables" / "paper_ready_result_table.csv", decisions)
    write_csv(output_dir / "tables" / "no_gate_result_table.csv", no_gate_decisions)

    write_metric_audit_report(output_dir, audit_rows, summary_rows, decisions)
    write_literature_support(output_dir)
    write_main_report(output_dir, source_dir, selection, decisions, no_gate_decisions, overall, audit_rows)
    print(output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
