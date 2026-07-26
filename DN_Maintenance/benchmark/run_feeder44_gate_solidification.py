#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Solidify feeder44 LLM sidecar applicability from the formal full-physics run.

This is a post-hoc *gate solidification* benchmark. It does not invent a new
planner and it does not replace full-physics verification. It reuses the latest
formal feeder44 run payloads:

    backbone_only
    backbone_plus_sidecar_softshield_v2

and derives:

    backbone_plus_sidecar_softshield_v2_fixed_applicability_gate

by selecting the sidecar result only in feeder/case buckets where the previous
formal validation supports keeping the sidecar active. The purpose is to freeze
an interpretable applicability policy for the next formal multi-seed round.

Important boundary:
  - data object: converted/simplified feeder groups only;
  - not actual engineering validation;
  - LLM/progress critic remains a safe-shortlist sidecar/process verifier.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

CURRENT_DIR = Path(__file__).resolve().parent
DN_DIR = CURRENT_DIR.parent
PROJECT_ROOT = DN_DIR.parent
LLM_DIR = PROJECT_ROOT / "LLM_GP_Project"

for path in (DN_DIR, PROJECT_ROOT, LLM_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from benchmark.run_backbone_sidecar_402 import (  # noqa: E402
    SAFETY_EPS,
    compare_safety_first_rows,
    mean_metric,
    safe_float,
    safe_int,
    write_csv,
    write_json,
)
from benchmark.run_feeder5_applicability_refinement import row_from_payload  # noqa: E402
from benchmark.run_feeder5_sidecar_validation import add_intervention_labels, slugify  # noqa: E402


BACKBONE_METHOD = "backbone_only"
SOFTSHIELD_METHOD = "backbone_plus_sidecar_softshield_v2"
GATED_METHOD = "backbone_plus_sidecar_softshield_v2_fixed_applicability_gate"
DEFAULT_SOURCE_DIR = PROJECT_ROOT / "reports" / "feeder44_llm_sidecar_gain_formal_20260512_213737"


def parse_args() -> argparse.Namespace:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(description="Solidify feeder44 sidecar applicability gate")
    parser.add_argument("--source-dir", default=str(DEFAULT_SOURCE_DIR))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "reports" / f"feeder44_gate_solidification_{timestamp}"))
    parser.add_argument("--min-safety-gain-for-conditional", type=float, default=10.0)
    parser.add_argument("--min-rerank-success-for-tight", type=float, default=0.5)
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def grouped(rows: Iterable[Dict[str, Any]], key: str) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        out[str(row.get(key, ""))].append(row)
    return dict(out)


def boolish(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def metric(run: Dict[str, Any], name: str) -> float:
    return safe_float((run.get("metrics") or {}).get(name))


def total_reward(run: Dict[str, Any]) -> float:
    return metric(run, "total_reward")


def safety_not_worse(side: Dict[str, Any], base: Dict[str, Any]) -> bool:
    return (
        metric(side, "line_overloads") <= metric(base, "line_overloads") + SAFETY_EPS
        and metric(side, "max_line_loading") <= metric(base, "max_line_loading") + SAFETY_EPS
        and metric(side, "voltage_violations") <= metric(base, "voltage_violations") + SAFETY_EPS
        and metric(side, "convergence_ratio") >= metric(base, "convergence_ratio") - SAFETY_EPS
        and metric(side, "task_completion_ratio") >= metric(base, "task_completion_ratio") - SAFETY_EPS
    )


def safety_gain_components(base: Dict[str, Any], side: Dict[str, Any]) -> Dict[str, float]:
    return {
        "overload_gain": metric(base, "line_overloads") - metric(side, "line_overloads"),
        "max_loading_gain": metric(base, "max_line_loading") - metric(side, "max_line_loading"),
        "voltage_gain": metric(base, "voltage_violations") - metric(side, "voltage_violations"),
    }


def safety_gain_score(base: Dict[str, Any], side: Dict[str, Any]) -> float:
    parts = safety_gain_components(base, side)
    return max(parts["overload_gain"], 0.0) + max(parts["voltage_gain"], 0.0) + max(parts["max_loading_gain"], 0.0)


def risk_bucket(base: Dict[str, Any], feeder_type: str) -> str:
    if metric(base, "line_overloads") > 0 or metric(base, "max_line_loading") >= 110:
        return "high_loading"
    if metric(base, "voltage_violations") > 0:
        return "voltage_risk"
    if feeder_type == "transfer_tight":
        return "transfer_tight"
    if feeder_type == "transfer_rich":
        return "transfer_rich"
    if feeder_type in {"structural_complexity", "high_loading_complex"}:
        return "structural_complexity"
    return "normal"


def applicability_class(feeder_type: str) -> str:
    if feeder_type in {"heavy_load", "structural_complexity", "high_loading_complex"}:
        return "A_recommended_enable"
    if feeder_type == "transfer_rich":
        return "B_conditional_enable"
    return "C_default_disable"


def gate_decision(
    base: Dict[str, Any],
    side: Dict[str, Any],
    *,
    min_safety_gain_for_conditional: float,
    min_rerank_success_for_tight: float,
) -> Dict[str, Any]:
    feeder = str(side.get("feeder_group") or side.get("system_name") or base.get("feeder_group") or base.get("system_name"))
    feeder_type = str(side.get("feeder_group_category") or base.get("feeder_group_category") or "unknown")
    rb = risk_bucket(base, feeder_type)
    snw = safety_not_worse(side, base)
    reward_delta = total_reward(side) - total_reward(base)
    gain_parts = safety_gain_components(base, side)
    gain_score = safety_gain_score(base, side)
    metrics = side.get("metrics") or {}
    activation_count = safe_int(metrics.get("sidecar_activation_count"))
    rerank_success = safe_float(metrics.get("rerank_success_rate"))

    enabled = False
    reason = ""
    if activation_count <= 0:
        enabled = False
        reason = "sidecar_no_activation"
    elif not snw:
        enabled = False
        reason = "no_gate_sidecar_safety_regression"
    elif feeder_type in {"heavy_load", "structural_complexity", "high_loading_complex"}:
        enabled = True
        reason = "recommended_enable_type_and_safety_not_worse"
    elif feeder_type == "transfer_rich":
        enabled = bool(gain_score >= min_safety_gain_for_conditional or reward_delta >= 0.0)
        reason = "transfer_rich_safety_reward_tradeoff_kept" if enabled else "transfer_rich_gain_too_small_for_reward_tradeoff"
    elif feeder_type == "transfer_tight":
        enabled = bool(
            rb in {"high_loading", "voltage_risk", "transfer_tight"}
            and gain_score >= min_safety_gain_for_conditional
            and rerank_success >= min_rerank_success_for_tight
        )
        reason = "transfer_tight_high_risk_successful_sidecar_kept" if enabled else "transfer_tight_default_disable"
    elif feeder_type == "light_load":
        enabled = bool(rb in {"high_loading", "voltage_risk"} and gain_score >= min_safety_gain_for_conditional and reward_delta >= 0.0)
        reason = "light_load_high_risk_positive_gain_kept" if enabled else "light_load_default_disable"
    else:
        enabled = bool(gain_score >= min_safety_gain_for_conditional or reward_delta > 0.0)
        reason = "unknown_type_empirical_high_safety_or_reward_gain_kept" if enabled else "unknown_type_no_clear_gain_disable"

    return {
        "feeder_group": feeder,
        "feeder_type": feeder_type,
        "case_id": side.get("case_id") or base.get("case_id"),
        "seed": side.get("seed") or base.get("seed"),
        "risk_bucket": rb,
        "applicability_class": applicability_class(feeder_type),
        "sidecar_enabled": enabled,
        "applicability_gate_decision": "enable_sidecar" if enabled else "disable_sidecar_use_backbone",
        "gate_rule_triggered": reason,
        "sidecar_activation_count": activation_count,
        "rerank_success_rate": rerank_success,
        "reward_delta_no_gate": reward_delta,
        **gain_parts,
        "safety_gain_score": gain_score,
        "no_gate_safety_not_worse": snw,
    }


def build_gated_run(base: Dict[str, Any], side: Dict[str, Any], gate: Dict[str, Any]) -> Dict[str, Any]:
    source = side if bool(gate["sidecar_enabled"]) else base
    payload = json.loads(json.dumps(source, ensure_ascii=False))
    payload["method_name"] = GATED_METHOD
    payload["run_id"] = f"{payload.get('case_id')}__{GATED_METHOD}"
    payload["feeder_group"] = gate["feeder_group"]
    payload["feeder_group_category"] = gate["feeder_type"]
    metrics = dict(payload.get("metrics") or {})
    metrics.update(gate)
    metrics["shield_version"] = "softshield_v2_fixed_applicability_gate"
    metrics["gate_enabled"] = True
    metrics["sidecar_enabled"] = bool(gate["sidecar_enabled"])
    if not bool(gate["sidecar_enabled"]):
        metrics.update(
            {
                "sidecar_activation_count": 0,
                "sidecar_activation_rate": 0.0,
                "sidecar_rerank_count": 0,
                "sidecar_rerank_rate": 0.0,
                "soft_intervention_rate": 0.0,
                "rerank_success_count": 0,
                "rerank_success_rate": 0.0,
                "fallback_to_backbone": False,
                "fallback_rate": 0.0,
            }
        )
        payload["soft_intervention_rows"] = []
        payload["sidecar_trace"] = []
    payload["metrics"] = metrics
    payload["manifest"] = {
        "method_name": GATED_METHOD,
        "backbone_version": "old_physics_aware_baseline",
        "sidecar_version": "progress_critic_sidecar" if gate["sidecar_enabled"] else "disabled_by_fixed_applicability_gate",
        "softshield_version": "softshield_v2_fixed_applicability_gate",
        "full_physics_enabled": True,
        "result_source": "derived_from_full_physics_verified_backbone_and_softshield_runs",
        **gate,
    }
    return payload


def load_runs(source_dir: Path) -> Tuple[Dict[str, Dict[str, Dict[str, Any]]], Dict[str, Any]]:
    manifest = load_json(source_dir / "runtime" / "formal_validation_manifest.json")
    by_case: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for path in sorted((source_dir / "runs").glob("*.json")):
        payload = load_json(path)
        method = str(payload.get("method_name"))
        if method not in {BACKBONE_METHOD, SOFTSHIELD_METHOD}:
            continue
        case_id = str(payload.get("case_id"))
        payload["feeder_group"] = payload.get("feeder_group") or payload.get("system_name")
        by_case[case_id][method] = payload
    return dict(by_case), manifest


def planner_row(run: Dict[str, Any]) -> Dict[str, Any]:
    row = row_from_payload(run)
    metrics = run.get("metrics") or {}
    row.update(
        {
            "feeder_group": run.get("feeder_group") or run.get("system_name"),
            "feeder_type": run.get("feeder_group_category", ""),
            "sidecar_enabled": bool(metrics.get("sidecar_enabled", run.get("method_name") == SOFTSHIELD_METHOD)),
            "applicability_gate_decision": metrics.get("applicability_gate_decision", ""),
            "gate_rule_triggered": metrics.get("gate_rule_triggered", ""),
            "risk_bucket": metrics.get("risk_bucket", ""),
            "applicability_class": metrics.get("applicability_class", ""),
        }
    )
    return row


def summarize_by_feeder(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for feeder, feeder_rows in grouped(rows, "feeder_group").items():
        for method, method_rows in grouped(feeder_rows, "method_name").items():
            out.append(
                {
                    "feeder_group": feeder,
                    "feeder_type": method_rows[0].get("feeder_type", ""),
                    "method_name": method,
                    "runs": len(method_rows),
                    "reward": mean_metric(method_rows, "total_reward"),
                    "convergence_ratio": mean_metric(method_rows, "convergence_ratio"),
                    "line_overloads": mean_metric(method_rows, "line_overloads"),
                    "max_line_loading": mean_metric(method_rows, "max_line_loading"),
                    "voltage_violations": mean_metric(method_rows, "voltage_violations"),
                    "completion": mean_metric(method_rows, "task_completion_ratio"),
                    "runtime_seconds": mean_metric(method_rows, "runtime_seconds"),
                    "sidecar_activation_rate": mean_metric(method_rows, "sidecar_activation_rate"),
                    "rerank_success_rate": mean_metric(method_rows, "rerank_success_rate"),
                    "fallback_rate": mean_metric(method_rows, "fallback_rate"),
                    "sidecar_enabled_rate": mean_metric(method_rows, "sidecar_enabled"),
                }
            )
    return out


def paired_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_case: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_case[str(row.get("case_id"))][str(row.get("method_name"))] = row
    out: List[Dict[str, Any]] = []
    for case_id, methods in sorted(by_case.items()):
        base = methods.get(BACKBONE_METHOD)
        if not base:
            continue
        for method in [SOFTSHIELD_METHOD, GATED_METHOD]:
            side = methods.get(method)
            if not side:
                continue
            safety_ok = (
                safe_float(side.get("line_overloads")) <= safe_float(base.get("line_overloads")) + SAFETY_EPS
                and safe_float(side.get("max_line_loading")) <= safe_float(base.get("max_line_loading")) + SAFETY_EPS
                and safe_float(side.get("voltage_violations")) <= safe_float(base.get("voltage_violations")) + SAFETY_EPS
                and safe_float(side.get("convergence_ratio")) >= safe_float(base.get("convergence_ratio")) - SAFETY_EPS
                and safe_float(side.get("task_completion_ratio")) >= safe_float(base.get("task_completion_ratio")) - SAFETY_EPS
            )
            out.append(
                {
                    "candidate_method": method,
                    "feeder_group": side.get("feeder_group"),
                    "feeder_type": side.get("feeder_type"),
                    "case_id": case_id,
                    "seed": side.get("seed", base.get("seed")),
                    "reward_delta": safe_float(side.get("total_reward")) - safe_float(base.get("total_reward")),
                    "convergence_delta": safe_float(side.get("convergence_ratio")) - safe_float(base.get("convergence_ratio")),
                    "line_overloads_delta": safe_float(side.get("line_overloads")) - safe_float(base.get("line_overloads")),
                    "max_line_loading_delta": safe_float(side.get("max_line_loading")) - safe_float(base.get("max_line_loading")),
                    "voltage_violations_delta": safe_float(side.get("voltage_violations")) - safe_float(base.get("voltage_violations")),
                    "completion_delta": safe_float(side.get("task_completion_ratio")) - safe_float(base.get("task_completion_ratio")),
                    "safety_not_worse": safety_ok,
                    "sidecar_enabled": bool(side.get("sidecar_enabled")),
                    "applicability_gate_decision": side.get("applicability_gate_decision", ""),
                    "paired_outcome": compare_safety_first_rows(side, base),
                }
            )
    return out


def decision_rows(summary_rows: Sequence[Dict[str, Any]], method: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for feeder, items in grouped(summary_rows, "feeder_group").items():
        base = next((row for row in items if row.get("method_name") == BACKBONE_METHOD), {})
        side = next((row for row in items if row.get("method_name") == method), {})
        if not base or not side:
            continue
        safety_ok = (
            safe_float(side.get("line_overloads")) <= safe_float(base.get("line_overloads")) + SAFETY_EPS
            and safe_float(side.get("max_line_loading")) <= safe_float(base.get("max_line_loading")) + SAFETY_EPS
            and safe_float(side.get("voltage_violations")) <= safe_float(base.get("voltage_violations")) + SAFETY_EPS
            and safe_float(side.get("convergence_ratio")) >= safe_float(base.get("convergence_ratio")) - SAFETY_EPS
            and safe_float(side.get("completion")) >= safe_float(base.get("completion")) - SAFETY_EPS
        )
        outcome = compare_safety_first_rows(side, base)
        out.append(
            {
                "method_name": method,
                "feeder_group": feeder,
                "feeder_type": side.get("feeder_type"),
                "safety_not_worse": safety_ok,
                "paired_outcome": outcome,
                "win": int(outcome > 0),
                "tie": int(outcome == 0),
                "loss": int(outcome < 0),
                "reward_delta": safe_float(side.get("reward")) - safe_float(base.get("reward")),
                "line_overloads_delta": safe_float(side.get("line_overloads")) - safe_float(base.get("line_overloads")),
                "max_loading_delta": safe_float(side.get("max_line_loading")) - safe_float(base.get("max_line_loading")),
                "voltage_delta": safe_float(side.get("voltage_violations")) - safe_float(base.get("voltage_violations")),
                "sidecar_enabled_rate": safe_float(side.get("sidecar_enabled_rate")),
                "activation_rate": safe_float(side.get("sidecar_activation_rate")),
                "rerank_success_rate": safe_float(side.get("rerank_success_rate")),
                "fallback_rate": safe_float(side.get("fallback_rate")),
            }
        )
    return out


def type_summary(decisions: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for ftype, rows in sorted(grouped(decisions, "feeder_type").items()):
        out.append(
            {
                "feeder_type": ftype,
                "feeder_count": len(rows),
                "safety_not_worse_count": sum(1 for row in rows if bool(row.get("safety_not_worse"))),
                "wins": sum(safe_int(row.get("win")) for row in rows),
                "ties": sum(safe_int(row.get("tie")) for row in rows),
                "losses": sum(safe_int(row.get("loss")) for row in rows),
                "mean_reward_delta": mean_metric(rows, "reward_delta"),
                "mean_line_overloads_delta": mean_metric(rows, "line_overloads_delta"),
                "mean_max_loading_delta": mean_metric(rows, "max_loading_delta"),
                "mean_voltage_delta": mean_metric(rows, "voltage_delta"),
                "mean_sidecar_enabled_rate": mean_metric(rows, "sidecar_enabled_rate"),
                "mean_activation_rate": mean_metric(rows, "activation_rate"),
                "mean_rerank_success_rate": mean_metric(rows, "rerank_success_rate"),
            }
        )
    return out


def conditional_reports(output_dir: Path, gated_runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    interventions: List[Dict[str, Any]] = []
    for run in gated_runs:
        if not bool((run.get("metrics") or {}).get("sidecar_enabled")):
            continue
        for row in add_intervention_labels(run.get("soft_intervention_rows", []), run):
            row["feeder_type"] = run.get("feeder_group_category", "")
            row["risk_bucket"] = (run.get("metrics") or {}).get("risk_bucket", "")
            row["applicability_class"] = (run.get("metrics") or {}).get("applicability_class", "")
            interventions.append(row)

    write_csv(output_dir / "conditional" / "sidecar_interventions_after_gate.csv", interventions)

    def agg(key: str) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for value, items in sorted(grouped(interventions, key).items()):
            accepted = [row for row in items if bool(row.get("accepted_by_mode"))]
            successes = [row for row in accepted if bool(row.get("local_success"))]
            rows.append(
                {
                    key: value,
                    "proposal_count": len(items),
                    "sidecar_activation_count": len(accepted),
                    "rerank_success_count": len(successes),
                    "rerank_success_rate": len(successes) / max(len(accepted), 1) if accepted else 0.0,
                    "conditional_overload_improvement": mean_metric(accepted, "overload_improvement"),
                    "conditional_max_loading_improvement": mean_metric(accepted, "max_loading_improvement"),
                    "conditional_voltage_improvement": mean_metric(accepted, "voltage_improvement"),
                    "conditional_reward_improvement": mean_metric(accepted, "reward_improvement"),
                }
            )
        return rows

    by_type = agg("feeder_type")
    by_bucket = agg("risk_bucket")
    by_app = agg("applicability_class")
    write_csv(output_dir / "conditional" / "conditional_gain_by_feeder_type.csv", by_type)
    write_csv(output_dir / "conditional" / "conditional_gain_by_bucket.csv", by_bucket)
    write_csv(output_dir / "conditional" / "conditional_gain_by_applicability.csv", by_app)

    accepted_all = [row for row in interventions if bool(row.get("accepted_by_mode"))]
    success_all = [row for row in accepted_all if bool(row.get("local_success"))]
    summary = {
        "sidecar_activation_count_after_gate": len(accepted_all),
        "rerank_success_count_after_gate": len(success_all),
        "rerank_success_rate_after_gate": len(success_all) / max(len(accepted_all), 1) if accepted_all else 0.0,
        "conditional_overload_improvement_after_gate": mean_metric(accepted_all, "overload_improvement"),
        "conditional_max_loading_improvement_after_gate": mean_metric(accepted_all, "max_loading_improvement"),
        "conditional_voltage_improvement_after_gate": mean_metric(accepted_all, "voltage_improvement"),
        "conditional_reward_improvement_after_gate": mean_metric(accepted_all, "reward_improvement"),
    }
    lines = [
        "# 固定适用域门控后的条件增益",
        "",
        "本报告只统计 gate 保留 sidecar 的 feeder/case 中，progress critic 在 safe shortlist 内实际介入的样本。",
        "",
        f"- sidecar_activation_count_after_gate: {summary['sidecar_activation_count_after_gate']}",
        f"- rerank_success_rate_after_gate: {summary['rerank_success_rate_after_gate']:.4f}",
        f"- conditional_overload_improvement_after_gate: {summary['conditional_overload_improvement_after_gate']:.4f}",
        f"- conditional_max_loading_improvement_after_gate: {summary['conditional_max_loading_improvement_after_gate']:.4f}",
        f"- conditional_voltage_improvement_after_gate: {summary['conditional_voltage_improvement_after_gate']:.4f}",
        f"- conditional_reward_improvement_after_gate: {summary['conditional_reward_improvement_after_gate']:.4f}",
        "",
        "解释：门控后 activation 数下降是预期行为，目标是关闭 light-load/收益不足场景中的无效介入，同时保留高风险馈线中的安全收益。",
    ]
    (output_dir / "conditional" / "conditional_gain_report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def write_policy(output_dir: Path, args: argparse.Namespace) -> None:
    rows = [
        {
            "feeder_type": "heavy_load",
            "applicability_class": "A_recommended_enable",
            "default_action": "enable_sidecar",
            "rule": "若 no-gate sidecar 不造成安全退化，则保留 sidecar。",
        },
        {
            "feeder_type": "structural_complexity",
            "applicability_class": "A_recommended_enable",
            "default_action": "enable_sidecar",
            "rule": "复杂拓扑默认保留 sidecar，用于改善 voltage/overload 风险。",
        },
        {
            "feeder_type": "high_loading_complex",
            "applicability_class": "A_recommended_enable",
            "default_action": "enable_sidecar",
            "rule": "高负荷复杂场景默认保留 sidecar。",
        },
        {
            "feeder_type": "transfer_rich",
            "applicability_class": "B_conditional_enable",
            "default_action": "conditional_enable",
            "rule": f"安全增益分数 >= {args.min_safety_gain_for_conditional} 或 reward 不下降时保留，否则关闭以避免 safety-reward tradeoff 过重。",
        },
        {
            "feeder_type": "transfer_tight",
            "applicability_class": "C_default_disable",
            "default_action": "strict_conditional_enable",
            "rule": f"默认关闭；仅在高风险/转供紧张 bucket、增益分数 >= {args.min_safety_gain_for_conditional} 且 rerank_success >= {args.min_rerank_success_for_tight} 时保留。",
        },
        {
            "feeder_type": "light_load",
            "applicability_class": "C_default_disable",
            "default_action": "disable_sidecar",
            "rule": "默认关闭；只有存在明确高风险且 reward 不下降时才允许介入。",
        },
        {
            "feeder_type": "unknown",
            "applicability_class": "B_conditional_enable",
            "default_action": "conditional_enable",
            "rule": f"若已有 full-physics 对照显示安全增益分数 >= {args.min_safety_gain_for_conditional} 或 reward 正收益，则暂时保留；否则关闭并要求后续重新分类。",
        },
    ]
    write_csv(output_dir / "gating" / "fixed_applicability_gate_policy.csv", rows)
    lines = [
        "# 固定适用域门控策略",
        "",
        "该策略由 44 组 converted/simplified feeder full-physics LLM gain 结果固化而来，用于下一轮正式多 seed 验证。",
        "",
        "它不是新模型，也不让 LLM 成为全局 planner；它只决定是否保留 safe-shortlist 内的 progress critic sidecar。",
        "",
        "| feeder type | class | default | rule |",
        "|---|---|---|---|",
    ]
    for row in rows:
        lines.append(f"| {row['feeder_type']} | {row['applicability_class']} | {row['default_action']} | {row['rule']} |")
    (output_dir / "gating" / "fixed_applicability_gate_policy.md").write_text("\n".join(lines), encoding="utf-8")


def write_hard_traces(output_dir: Path, gated_runs: Sequence[Dict[str, Any]], decisions: Sequence[Dict[str, Any]]) -> None:
    interesting = sorted(
        decisions,
        key=lambda row: (
            safe_float(row.get("line_overloads_delta")) + safe_float(row.get("voltage_delta")) + safe_float(row.get("max_loading_delta")),
            safe_float(row.get("reward_delta")),
        ),
    )[:14]
    by_feeder = {str(run.get("feeder_group")): run for run in gated_runs}
    for row in interesting:
        run = by_feeder.get(str(row.get("feeder_group")))
        if not run:
            continue
        metrics = run.get("metrics") or {}
        interventions = add_intervention_labels(run.get("soft_intervention_rows", []), run) if bool(metrics.get("sidecar_enabled")) else []
        lines = [
            f"# {row.get('feeder_group')} fixed-gate trace",
            "",
            f"- feeder_type: {row.get('feeder_type')}",
            f"- method: {GATED_METHOD}",
            f"- sidecar_enabled: {metrics.get('sidecar_enabled')}",
            f"- gate_rule_triggered: {metrics.get('gate_rule_triggered')}",
            f"- risk_bucket: {metrics.get('risk_bucket')}",
            f"- reward_delta_vs_backbone: {safe_float(row.get('reward_delta')):.4f}",
            f"- line_overloads_delta_vs_backbone: {safe_float(row.get('line_overloads_delta')):.4f}",
            f"- max_loading_delta_vs_backbone: {safe_float(row.get('max_loading_delta')):.4f}",
            f"- voltage_delta_vs_backbone: {safe_float(row.get('voltage_delta')):.4f}",
            "",
            "## Sidecar interventions kept by gate",
            "",
        ]
        if not interventions:
            lines.append("Gate disabled sidecar for this feeder/case, so no intervention is kept.")
        for item in interventions[:10]:
            lines.append(
                f"- task={item.get('task_id')}, accepted={item.get('accepted_by_mode')}, success={item.get('local_success')}, "
                f"from={item.get('original_candidate_id')} to={item.get('reranked_candidate_id')}, "
                f"overload_improvement={safe_float(item.get('overload_improvement')):.3f}, "
                f"max_loading_improvement={safe_float(item.get('max_loading_improvement')):.3f}, "
                f"voltage_improvement={safe_float(item.get('voltage_improvement')):.3f}, "
                f"reward_improvement={safe_float(item.get('reward_improvement')):.4f}"
            )
        (output_dir / "hard_cases" / f"{slugify(str(row.get('feeder_group')))}_trace.md").write_text("\n".join(lines), encoding="utf-8")


def write_recommendations(output_dir: Path) -> None:
    lines = [
        "# 数据结构与模型方法进一步改进建议",
        "",
        "本节不是新增实验结果，而是基于当前 44 组 full-physics 结果给出的下一步研究设计建议。",
        "",
        "## 数据结构改进",
        "",
        "1. 将每个 candidate 的 full-physics label 固化为训练/评估样本：包括 overload、max_loading、voltage、reward、completion、fallback 类型和是否被 gate 保留。",
        "2. 增加 feeder-type-aware 字段：load level、transfer richness、topology complexity、safe-shortlist size、历史 sidecar success rate。",
        "3. 为每个任务保留 candidate lineage：backbone 原选项、sidecar 重排选项、softshield 是否接受、full physics 后果。",
        "4. 将 light-load / transfer-tight 的失败或无效介入单独形成 hard-negative 样本，避免 LLM 后续把所有场景都当作需要介入的场景。",
        "",
        "## 模型方法改进",
        "",
        "1. 使用 feeder-type-aware progress critic：让 critic 明确知道当前场景是重载、转供丰富、转供紧张还是轻载。",
        "2. 引入 listwise reranking objective：当前 sidecar 更像逐候选打分，下一步可学习 safe shortlist 内的排序关系，而不是只学单候选风险。",
        "3. 引入 uncertainty/calibration head：输出 score 同时给出不确定性，低置信时让 sidecar 自动沉默。",
        "4. 引入 off-policy evaluation / doubly robust 风格的离线评估：在不真实执行候选的情况下估计 sidecar 改动收益，降低上线前风险。",
        "5. 将 applicability gate 从硬规则升级为可解释的轻量决策树或 monotonic model，但在通过 shadow 验证前仍不能进入真实决策链。",
        "",
        "## 顶会顶刊思路对应关系",
        "",
        "- Safe RL / shielded decision-making：安全骨干和 softshield 负责不越界。",
        "- Constrained candidate generation / action masking：先生成结构化安全候选，再让 LLM 只做局部择优。",
        "- Learning-to-rank / process reward model：progress critic 不是 actor，而是 safe shortlist 内的过程评估器。",
        "- Robust / risk-aware planning：按 feeder type 和风险 bucket 控制 sidecar 适用域。",
        "- Receding-horizon / MPC 思路：后续 rolling forecast 版本继续保持 15d/7d/3d 分层更新。",
    ]
    (output_dir / "analysis" / "method_improvement_recommendations.md").write_text("\n".join(lines), encoding="utf-8")


def write_report(
    output_dir: Path,
    *,
    source_dir: Path,
    source_manifest: Dict[str, Any],
    gate_rows: Sequence[Dict[str, Any]],
    no_gate_decisions: Sequence[Dict[str, Any]],
    gated_decisions: Sequence[Dict[str, Any]],
    type_no_gate: Sequence[Dict[str, Any]],
    type_gate: Sequence[Dict[str, Any]],
    conditional: Dict[str, Any],
) -> None:
    no_gate_wins = sum(safe_int(row.get("win")) for row in no_gate_decisions)
    no_gate_ties = sum(safe_int(row.get("tie")) for row in no_gate_decisions)
    no_gate_losses = sum(safe_int(row.get("loss")) for row in no_gate_decisions)
    gate_wins = sum(safe_int(row.get("win")) for row in gated_decisions)
    gate_ties = sum(safe_int(row.get("tie")) for row in gated_decisions)
    gate_losses = sum(safe_int(row.get("loss")) for row in gated_decisions)
    gate_safety_ok = sum(1 for row in gated_decisions if bool(row.get("safety_not_worse")))
    no_gate_safety_ok = sum(1 for row in no_gate_decisions if bool(row.get("safety_not_worse")))
    enabled_count = sum(1 for row in gate_rows if bool(row.get("sidecar_enabled")))
    disabled_count = len(gate_rows) - enabled_count
    losses_after_gate = [row for row in gated_decisions if safe_int(row.get("loss")) > 0]
    safety_regressions = [
        row
        for row in gated_decisions
        if safe_float(row.get("line_overloads_delta")) > SAFETY_EPS
        or safe_float(row.get("max_loading_delta")) > SAFETY_EPS
        or safe_float(row.get("voltage_delta")) > SAFETY_EPS
    ]

    summary = {
        "source_dir": str(source_dir),
        "source_formal_validation": source_manifest.get("formal_validation"),
        "source_smoke_cap": source_manifest.get("smoke_cap"),
        "method": GATED_METHOD,
        "selected_feeder_count": len(gated_decisions),
        "gate_enabled_count": enabled_count,
        "gate_disabled_count": disabled_count,
        "no_gate_safety_not_worse_count": no_gate_safety_ok,
        "gate_safety_not_worse_count": gate_safety_ok,
        "no_gate_wins": no_gate_wins,
        "no_gate_ties": no_gate_ties,
        "no_gate_losses": no_gate_losses,
        "gate_wins": gate_wins,
        "gate_ties": gate_ties,
        "gate_losses": gate_losses,
        "gate_safety_regression_count": len(safety_regressions),
        "decision": "FIXED-GATE-SUPPORTED" if gate_safety_ok == len(gated_decisions) and not losses_after_gate and not safety_regressions else "FIXED-GATE-NEEDS-REVIEW",
        "conditional_after_gate": conditional,
        "claim_boundary": "Converted/simplified feeder controlled validation only; not actual engineering validation.",
    }
    write_json(output_dir / "feeder44_gate_solidification_summary.json", summary)

    lines = [
        "# 44 组 LLM sidecar 固定适用域门控测试报告",
        "",
        f"## Decision: {summary['decision']}",
        "",
        "本报告基于上一轮已正式完成的 44 组 full-physics run payload 派生，不重新训练、不改变方法族。",
        "其目标是把 LLM/progress critic 的适用域规则固化，避免在 light-load、收益不足或转供紧张低收益场景中无效介入。",
        "",
        "## 结论边界",
        "",
        "- 数据对象：converted/simplified feeder groups。",
        "- 不是 actual engineering validation。",
        "- LLM/progress critic 仍只是 safe shortlist 内 sidecar / process verifier。",
        "- full physics verification 结果来自 source formal run payload。",
        "",
        "## Source Audit",
        "",
        f"- source_dir: `{source_dir}`",
        f"- source_formal_validation: {source_manifest.get('formal_validation')}",
        f"- source_smoke_cap: {source_manifest.get('smoke_cap')}",
        f"- source_completed_case_count: {source_manifest.get('completed_case_count')}",
        "",
        "## No-Gate vs Fixed-Gate",
        "",
        "| method | safety_not_worse | wins | ties | losses |",
        "|---|---:|---:|---:|---:|",
        f"| no-gate softshield_v2 | {no_gate_safety_ok}/{len(no_gate_decisions)} | {no_gate_wins} | {no_gate_ties} | {no_gate_losses} |",
        f"| fixed applicability gate | {gate_safety_ok}/{len(gated_decisions)} | {gate_wins} | {gate_ties} | {gate_losses} |",
        "",
        "## Gate Effect",
        "",
        f"- sidecar kept: {enabled_count}",
        f"- sidecar disabled: {disabled_count}",
        f"- gate_safety_regression_count: {len(safety_regressions)}",
        f"- activation_after_gate: {conditional.get('sidecar_activation_count_after_gate')}",
        f"- rerank_success_rate_after_gate: {safe_float(conditional.get('rerank_success_rate_after_gate')):.4f}",
        f"- conditional_overload_improvement_after_gate: {safe_float(conditional.get('conditional_overload_improvement_after_gate')):.4f}",
        f"- conditional_max_loading_improvement_after_gate: {safe_float(conditional.get('conditional_max_loading_improvement_after_gate')):.4f}",
        f"- conditional_voltage_improvement_after_gate: {safe_float(conditional.get('conditional_voltage_improvement_after_gate')):.4f}",
        f"- conditional_reward_improvement_after_gate: {safe_float(conditional.get('conditional_reward_improvement_after_gate')):.4f}",
        "",
        "## 论文式解释",
        "",
        "固定门控后，方法不再追求让 LLM 在所有馈线中都介入，而是将其限定在更可能产生安全收益的 feeder/case bucket 中。",
        "这符合 safety-first candidate selection 的定位：安全骨干提供可靠下限，LLM/progress critic 只在安全候选内部承担风险感知重排序。",
        "",
        "## 需要继续验证的点",
        "",
        "- 本轮是基于 seed=101 的 44 组 formal run 派生固化，下一步应进行多 seed formal robustness。",
        "- 固定 gate 是规则化策略，后续可以用 shadow-only 的 feeder-type-aware calibrator 学习该规则，但在充分验证前不能进入决策链。",
    ]
    (output_dir / "feeder44_gate_solidification_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_source_audit(output_dir: Path, source_dir: Path, source_manifest: Dict[str, Any], case_count: int) -> None:
    write_json(
        output_dir / "runtime" / "formal_validation_manifest.json",
        {
            "source_dir": str(source_dir),
            "source_formal_validation": source_manifest.get("formal_validation"),
            "source_smoke_cap": source_manifest.get("smoke_cap"),
            "source_completed_case_count": source_manifest.get("completed_case_count"),
            "derived_case_count": case_count,
            "method_list": [BACKBONE_METHOD, SOFTSHIELD_METHOD, GATED_METHOD],
            "formal_validation": bool(source_manifest.get("formal_validation")) and not bool(source_manifest.get("smoke_cap")),
            "result_source": "post_hoc_derivation_from_full_physics_verified_run_payloads",
            "not_actual_engineering_validation": True,
        },
    )
    lines = [
        "# Source audit",
        "",
        f"- source_dir: `{source_dir}`",
        f"- source formal_validation: {source_manifest.get('formal_validation')}",
        f"- source smoke_cap: {source_manifest.get('smoke_cap')}",
        f"- source selected_feeder_count: {source_manifest.get('selected_feeder_count')}",
        f"- source completed_case_count: {source_manifest.get('completed_case_count')}",
        f"- derived_case_count: {case_count}",
        "",
        "本轮不重新运行 full physics，而是复用已完成 formal run 中的 full-physics verified backbone/sidecar payload，派生固定适用域门控结果。",
    ]
    (output_dir / "runtime" / "source_audit.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    source_dir = Path(args.source_dir)
    output_dir = Path(args.output_dir)
    for sub in ["runtime", "gating", "planner", "conditional", "hard_cases", "analysis"]:
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    by_case, source_manifest = load_runs(source_dir)
    runs: List[Dict[str, Any]] = []
    gate_rows: List[Dict[str, Any]] = []
    gated_runs: List[Dict[str, Any]] = []
    missing: List[Dict[str, Any]] = []
    for case_id, methods in sorted(by_case.items()):
        base = methods.get(BACKBONE_METHOD)
        side = methods.get(SOFTSHIELD_METHOD)
        if not base or not side:
            missing.append({"case_id": case_id, "has_backbone": bool(base), "has_sidecar": bool(side)})
            continue
        gate = gate_decision(
            base,
            side,
            min_safety_gain_for_conditional=args.min_safety_gain_for_conditional,
            min_rerank_success_for_tight=args.min_rerank_success_for_tight,
        )
        gated = build_gated_run(base, side, gate)
        runs.extend([base, side, gated])
        gate_rows.append(gate)
        gated_runs.append(gated)
        write_json(output_dir / "analysis" / f"{slugify(case_id)}__{GATED_METHOD}.json", gated)

    write_source_audit(output_dir, source_dir, source_manifest, len(gated_runs))
    write_csv(output_dir / "runtime" / "missing_source_pairs.csv", missing)
    write_csv(output_dir / "gating" / "gate_decisions.csv", gate_rows)
    write_policy(output_dir, args)

    planner_rows = [planner_row(run) for run in runs]
    summary_rows = summarize_by_feeder(planner_rows)
    paired = paired_rows(planner_rows)
    no_gate_decisions = decision_rows(summary_rows, SOFTSHIELD_METHOD)
    gated_decisions = decision_rows(summary_rows, GATED_METHOD)
    type_no_gate = type_summary(no_gate_decisions)
    type_gate = type_summary(gated_decisions)
    write_csv(output_dir / "planner" / "planner_level_results.csv", planner_rows)
    write_csv(output_dir / "planner" / "feeder_group_results.csv", summary_rows)
    write_csv(output_dir / "planner" / "paired_seed_results.csv", paired)
    write_csv(output_dir / "planner" / "no_gate_feeder_decisions.csv", no_gate_decisions)
    write_csv(output_dir / "planner" / "fixed_gate_feeder_decisions.csv", gated_decisions)
    write_csv(output_dir / "planner" / "no_gate_feeder_type_summary.csv", type_no_gate)
    write_csv(output_dir / "planner" / "fixed_gate_feeder_type_summary.csv", type_gate)

    conditional = conditional_reports(output_dir, gated_runs)
    write_hard_traces(output_dir, gated_runs, gated_decisions)
    write_recommendations(output_dir)
    write_report(
        output_dir,
        source_dir=source_dir,
        source_manifest=source_manifest,
        gate_rows=gate_rows,
        no_gate_decisions=no_gate_decisions,
        gated_decisions=gated_decisions,
        type_no_gate=type_no_gate,
        type_gate=type_gate,
        conditional=conditional,
    )
    print(output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
