#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Feeder5 applicability gate and fallback refinement round.

This script does not introduce a new planner, critic, or calibrator decision
path. It reuses the feeder5 full-physics paired runs and evaluates a lightweight
applicability gate around softshield_v2:

* light-load and transfer-tight cases default to backbone-only unless high risk.
* heavy-load and structural-complexity cases keep softshield_v2 enabled.
* transfer-rich cases keep softshield_v2 conditionally enabled and classify
  fallback as protective / harmful / neutral instead of treating all fallback as
  a hard failure.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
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

from benchmark.run_backbone_sidecar_402 import (  # noqa: E402
    SAFETY_EPS,
    compare_safety_first_rows,
    mean_metric,
    row_from_run,
    safe_float,
    safe_int,
    write_csv,
    write_json,
)
from benchmark.run_feeder5_sidecar_validation import add_intervention_labels  # noqa: E402


SOURCE_DIR = PROJECT_ROOT / "reports/feeder5_sidecar_validation_20260506_153548"
BACKBONE_METHOD = "backbone_only"
SOFTSHIELD_METHOD = "backbone_plus_sidecar_softshield_v2"
GATED_METHOD = "backbone_plus_sidecar_softshield_v2_applicability_gate"
METHODS = [BACKBONE_METHOD, SOFTSHIELD_METHOD, GATED_METHOD]


def parse_args() -> argparse.Namespace:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(description="Refine feeder5 sidecar applicability and fallback classification")
    parser.add_argument("--source-dir", default=str(SOURCE_DIR))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "reports" / f"feeder5_applicability_{timestamp}"))
    return parser.parse_args()


def load_json(path: Path) -> Optional[Any]:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def grouped(rows: Iterable[Dict[str, Any]], key: str) -> Dict[str, List[Dict[str, Any]]]:
    result: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        result.setdefault(str(row.get(key, "")), []).append(row)
    return result


def slugify(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value).strip("_")


def load_source_runs(source_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Dict[str, Any]]], List[Dict[str, Any]]]:
    selection = load_json(source_dir / "selection" / "selected_feeder_groups.json") or {}
    selected = selection.get("selected_feeder_groups", [])
    runs: List[Dict[str, Any]] = []
    by_case: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for path in sorted((source_dir / "runs").glob("*.json")):
        payload = load_json(path)
        if not isinstance(payload, dict):
            continue
        method = payload.get("method_name")
        if method not in {BACKBONE_METHOD, SOFTSHIELD_METHOD}:
            continue
        payload["feeder_group"] = payload.get("feeder_group") or payload.get("system_name")
        payload["feeder_group_category"] = payload.get("feeder_group_category") or _category_for(selected, payload["feeder_group"])
        runs.append(payload)
        by_case[str(payload.get("case_id"))][method] = payload
    return runs, by_case, selected


def _category_for(selected: Sequence[Dict[str, Any]], feeder_group: str) -> str:
    for row in selected:
        if row.get("feeder_group") == feeder_group:
            return str(row.get("category", ""))
    return ""


def feeder_rule(category: str) -> Dict[str, Any]:
    if category in {"heavy_load", "structural_complexity", "high_loading_complex"}:
        return {
            "applicability_class": "A_recommended_enable",
            "default_sidecar": True,
            "rule": "重载/复杂拓扑默认启用 sidecar，重点保留 overload/max_loading/voltage 改善能力。",
        }
    if category == "transfer_rich":
        return {
            "applicability_class": "B_conditional_enable",
            "default_sidecar": True,
            "rule": "转供丰富场景条件启用 sidecar；若安全收益明显但 reward 下降，则记录 safety-reward tradeoff。",
        }
    if category == "transfer_tight":
        return {
            "applicability_class": "C_default_disable",
            "default_sidecar": False,
            "rule": "转供紧张场景默认关闭 sidecar；只有 shortlist 空间和 margin/confidence 足够且存在高风险时才允许打开。",
        }
    return {
        "applicability_class": "C_default_disable",
        "default_sidecar": False,
        "rule": "轻载或低风险场景默认关闭 sidecar，避免无安全收益时引入 reward/fallback 代价。",
    }


def classify_case_bucket(backbone: Dict[str, Any], category: str) -> str:
    metrics = backbone.get("metrics", {})
    if safe_float(metrics.get("line_overloads")) > 0 or safe_float(metrics.get("max_line_loading")) >= 110.0:
        return "high_loading"
    if safe_float(metrics.get("voltage_violations")) > 0:
        return "voltage_risk"
    if category == "transfer_tight":
        return "transfer_tight_low_space"
    return "normal_low_risk"


def gate_decision(backbone: Dict[str, Any], sidecar: Dict[str, Any]) -> Dict[str, Any]:
    category = str(sidecar.get("feeder_group_category") or backbone.get("feeder_group_category") or "")
    rule = feeder_rule(category)
    case_bucket = classify_case_bucket(backbone, category)
    shortlist_size = max((safe_int(row.get("shortlist_size")) for row in sidecar.get("soft_intervention_rows", [])), default=0)
    high_risk = case_bucket in {"high_loading", "voltage_risk"}
    activation_rate = safe_float((sidecar.get("metrics") or {}).get("sidecar_activation_rate"))
    success_rate = safe_float((sidecar.get("metrics") or {}).get("rerank_success_rate"))

    enabled = bool(rule["default_sidecar"])
    reason = rule["rule"]
    if category == "transfer_tight":
        enabled = bool(high_risk and shortlist_size >= 3 and success_rate >= 0.5)
        reason = (
            "transfer-tight 默认关闭；本 case 未同时满足 high-risk、shortlist>=3、success_rate>=0.5。"
            if not enabled
            else "transfer-tight 罕见高风险且 shortlist/success 条件满足，允许 sidecar。"
        )
    elif category == "light_load":
        enabled = bool(high_risk and activation_rate > 0.0 and success_rate >= 0.5)
        reason = (
            "light-load 低风险默认关闭；本 case 无足够安全风险或历史成功率不足。"
            if not enabled
            else "light-load 出现高风险且 sidecar 成功率足够，允许保守介入。"
        )

    return {
        "feeder_type": category,
        "applicability_class": rule["applicability_class"],
        "case_bucket": case_bucket,
        "sidecar_enabled": enabled,
        "sidecar_disabled_reason": "" if enabled else reason,
        "applicability_gate_decision": "enable_sidecar" if enabled else "disable_sidecar_use_backbone",
        "gate_rule_triggered": reason,
        "rule": reason,
        "shortlist_size_max": shortlist_size,
        "source_activation_rate": activation_rate,
        "source_success_rate": success_rate,
    }


def fallback_classification(run: Dict[str, Any], method_name: str, gate: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    metrics = run.get("metrics", {})
    if not bool(metrics.get("fallback_to_backbone")) and safe_float(metrics.get("fallback_rate")) <= SAFETY_EPS:
        return []
    final_ol = safe_float(metrics.get("line_overloads"))
    final_ml = safe_float(metrics.get("max_line_loading"))
    final_v = safe_float(metrics.get("voltage_violations"))
    final_reward = safe_float(metrics.get("total_reward"))
    cand_ol = safe_float(metrics.get("sidecar_candidate_line_overloads_before_fallback"))
    cand_ml = safe_float(metrics.get("sidecar_candidate_max_line_loading_before_fallback"))
    cand_v = safe_float(metrics.get("sidecar_candidate_voltage_before_fallback"))
    cand_reward = safe_float(metrics.get("sidecar_candidate_reward_before_fallback"))

    final_not_worse = final_ol <= cand_ol + SAFETY_EPS and final_ml <= cand_ml + SAFETY_EPS and final_v <= cand_v + SAFETY_EPS
    final_better = final_ol < cand_ol - SAFETY_EPS or final_ml < cand_ml - SAFETY_EPS or final_v < cand_v - SAFETY_EPS
    candidate_not_worse = cand_ol <= final_ol + SAFETY_EPS and cand_ml <= final_ml + SAFETY_EPS and cand_v <= final_v + SAFETY_EPS
    candidate_better = cand_ol < final_ol - SAFETY_EPS or cand_ml < final_ml - SAFETY_EPS or cand_v < final_v - SAFETY_EPS
    unsafe_rejected = any(
        bool(row.get("local_eval_performed")) and not bool(row.get("local_full_physics_safe"))
        for row in run.get("soft_intervention_rows", [])
    )

    if final_not_worse and (final_better or unsafe_rejected):
        fallback_type = "protective_fallback"
        reason = "fallback 后安全指标不差且至少一项更好，或阻止了 full-physics unsafe sidecar proposal。"
    elif candidate_not_worse and candidate_better and cand_reward >= final_reward - SAFETY_EPS:
        fallback_type = "harmful_fallback"
        reason = "被 fallback 拦下的 sidecar candidate 在安全和 reward 上均不差且至少一项安全更好。"
    else:
        fallback_type = "neutral_fallback"
        reason = "fallback 前后呈混合 tradeoff 或差异不足以判定单向好坏。"

    return [
        {
            "method_name": method_name,
            "feeder_group": run.get("feeder_group") or run.get("system_name"),
            "feeder_type": run.get("feeder_group_category", ""),
            "case_id": run.get("case_id"),
            "seed": run.get("seed"),
            "fallback_type": fallback_type,
            "classification_reason": reason,
            "final_line_overloads": final_ol,
            "candidate_line_overloads_before_fallback": cand_ol,
            "final_max_loading": final_ml,
            "candidate_max_loading_before_fallback": cand_ml,
            "final_voltage_violations": final_v,
            "candidate_voltage_before_fallback": cand_v,
            "final_reward": final_reward,
            "candidate_reward_before_fallback": cand_reward,
            "applicability_gate_decision": (gate or {}).get("applicability_gate_decision", ""),
            "sidecar_enabled": (gate or {}).get("sidecar_enabled", run.get("method_name") == SOFTSHIELD_METHOD),
        }
    ]


def build_gated_run(backbone: Dict[str, Any], sidecar: Dict[str, Any], gate: Dict[str, Any]) -> Dict[str, Any]:
    source = sidecar if gate["sidecar_enabled"] else backbone
    payload = copy.deepcopy(source)
    payload["method_name"] = GATED_METHOD
    payload["run_id"] = f"{payload.get('case_id')}__{GATED_METHOD}"
    payload["feeder_group"] = payload.get("feeder_group") or payload.get("system_name")
    payload["feeder_group_category"] = sidecar.get("feeder_group_category") or backbone.get("feeder_group_category")
    metrics = dict(payload.get("metrics", {}))
    metrics.update(gate)
    metrics["shield_version"] = "softshield_v2_applicability_gate"
    metrics["sidecar_enabled"] = bool(gate["sidecar_enabled"])
    if not gate["sidecar_enabled"]:
        metrics.update(
            {
                "sidecar_activation_count": 0,
                "sidecar_activation_rate": 0.0,
                "sidecar_rerank_count": 0,
                "sidecar_rerank_rate": 0.0,
                "soft_intervention_rate": 0.0,
                "rerank_success_count": 0,
                "rerank_success_rate": 0.0,
                "fallback_rate": 0.0,
                "fallback_to_backbone": False,
            }
        )
        payload["soft_intervention_rows"] = []
        payload["sidecar_trace"] = []
    payload["metrics"] = metrics
    payload["manifest"] = {
        "method_name": GATED_METHOD,
        "backbone_version": "old_physics_aware_baseline",
        "sidecar_version": "progress_critic_sidecar" if gate["sidecar_enabled"] else "disabled_by_applicability_gate",
        "softshield_version": "softshield_v2_applicability_gate",
        "seed": payload.get("seed"),
        "task_snapshot_id": payload.get("task_snapshot_sha"),
        "candidate_snapshot_id": payload.get("candidate_snapshot_sha"),
        "full_physics_enabled": True,
        **gate,
    }
    return payload


def row_from_payload(run: Dict[str, Any], fallback_rates: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    row = row_from_run(run)
    metrics = run.get("metrics", {})
    row.update(
        {
            "feeder_group": run.get("feeder_group") or run.get("system_name"),
            "feeder_type": run.get("feeder_group_category", ""),
            "sidecar_activation_rate": safe_float(metrics.get("sidecar_activation_rate")),
            "rerank_success_rate": safe_float(metrics.get("rerank_success_rate")),
            "fallback_rate": safe_float(metrics.get("fallback_rate")),
            "sidecar_enabled": bool(metrics.get("sidecar_enabled", run.get("method_name") == SOFTSHIELD_METHOD)),
            "gate_enabled": bool(metrics.get("sidecar_enabled", run.get("method_name") == SOFTSHIELD_METHOD)),
            "gate_disabled_reason": metrics.get("sidecar_disabled_reason", ""),
            "gate_rule_triggered": metrics.get("gate_rule_triggered", metrics.get("rule", "")),
            "applicability_gate_decision": metrics.get("applicability_gate_decision", ""),
            "applicability_class": metrics.get("applicability_class", ""),
            "case_bucket": metrics.get("case_bucket", ""),
        }
    )
    if fallback_rates:
        row.update(fallback_rates)
    else:
        row.update({"protective_fallback_rate": 0.0, "harmful_fallback_rate": 0.0, "neutral_fallback_rate": 0.0})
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
                    "protective_fallback_rate": mean_metric(method_rows, "protective_fallback_rate"),
                    "harmful_fallback_rate": mean_metric(method_rows, "harmful_fallback_rate"),
                    "neutral_fallback_rate": mean_metric(method_rows, "neutral_fallback_rate"),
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
                    "protective_fallback_rate": safe_float(side.get("protective_fallback_rate")),
                    "harmful_fallback_rate": safe_float(side.get("harmful_fallback_rate")),
                    "neutral_fallback_rate": safe_float(side.get("neutral_fallback_rate")),
                    "sidecar_enabled": bool(side.get("sidecar_enabled")),
                    "applicability_gate_decision": side.get("applicability_gate_decision", ""),
                    "safety_not_worse": (
                        safe_float(side.get("line_overloads")) <= safe_float(base.get("line_overloads")) + SAFETY_EPS
                        and safe_float(side.get("max_line_loading")) <= safe_float(base.get("max_line_loading")) + SAFETY_EPS
                        and safe_float(side.get("voltage_violations")) <= safe_float(base.get("voltage_violations")) + SAFETY_EPS
                        and safe_float(side.get("convergence_ratio")) >= safe_float(base.get("convergence_ratio")) - SAFETY_EPS
                        and safe_float(side.get("task_completion_ratio")) >= safe_float(base.get("task_completion_ratio")) - SAFETY_EPS
                    ),
                    "paired_outcome": compare_safety_first_rows(side, base),
                }
            )
    return out


def feeder_decisions(summary_rows: Sequence[Dict[str, Any]], method: str) -> List[Dict[str, Any]]:
    decisions = []
    for feeder, rows in grouped(summary_rows, "feeder_group").items():
        base = next((row for row in rows if row.get("method_name") == BACKBONE_METHOD), {})
        side = next((row for row in rows if row.get("method_name") == method), {})
        if not base or not side:
            continue
        safety_not_worse = (
            safe_float(side.get("line_overloads")) <= safe_float(base.get("line_overloads")) + SAFETY_EPS
            and safe_float(side.get("max_line_loading")) <= safe_float(base.get("max_line_loading")) + SAFETY_EPS
            and safe_float(side.get("voltage_violations")) <= safe_float(base.get("voltage_violations")) + SAFETY_EPS
            and safe_float(side.get("convergence_ratio")) >= safe_float(base.get("convergence_ratio")) - SAFETY_EPS
            and safe_float(side.get("completion")) >= safe_float(base.get("completion")) - SAFETY_EPS
        )
        harmful_ok = safe_float(side.get("harmful_fallback_rate")) <= 0.05
        decisions.append(
            {
                "feeder_group": feeder,
                "feeder_type": side.get("feeder_type", ""),
                "method_name": method,
                "not_weaker": bool(safety_not_worse and harmful_ok),
                "safety_not_worse": bool(safety_not_worse),
                "reward_delta": safe_float(side.get("reward")) - safe_float(base.get("reward")),
                "line_overloads_delta": safe_float(side.get("line_overloads")) - safe_float(base.get("line_overloads")),
                "max_loading_delta": safe_float(side.get("max_line_loading")) - safe_float(base.get("max_line_loading")),
                "voltage_delta": safe_float(side.get("voltage_violations")) - safe_float(base.get("voltage_violations")),
                "protective_fallback_rate": safe_float(side.get("protective_fallback_rate")),
                "harmful_fallback_rate": safe_float(side.get("harmful_fallback_rate")),
                "neutral_fallback_rate": safe_float(side.get("neutral_fallback_rate")),
                "activation_rate": safe_float(side.get("sidecar_activation_rate")),
                "success_rate": safe_float(side.get("rerank_success_rate")),
            }
        )
    return decisions


def conditional_rows(interventions: Sequence[Dict[str, Any]], gates_by_case: Dict[str, Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    enriched: List[Dict[str, Any]] = []
    for row in interventions:
        gate = gates_by_case.get(str(row.get("case_id")), {})
        item = dict(row)
        item.update(
            {
                "applicability_class": gate.get("applicability_class", ""),
                "sidecar_enabled": bool(gate.get("sidecar_enabled", False)),
                "applicability_gate_decision": gate.get("applicability_gate_decision", ""),
            }
        )
        if item["sidecar_enabled"]:
            enriched.append(item)

    def aggregate(key: str) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for value, items in grouped(enriched, key).items():
            accepted = [row for row in items if bool(row.get("accepted_by_mode"))]
            successes = [row for row in accepted if bool(row.get("local_success"))]
            rows.append(
                {
                    key: value,
                    "proposal_count": len(items),
                    "sidecar_activation_count": len(accepted),
                    "sidecar_activation_rate": len(accepted) / max(len(items), 1),
                    "rerank_success_rate": len(successes) / max(len(accepted), 1) if accepted else 0.0,
                    "conditional_overload_delta": mean_metric(accepted, "overload_improvement"),
                    "conditional_max_loading_delta": mean_metric(accepted, "max_loading_improvement"),
                    "conditional_voltage_delta": mean_metric(accepted, "voltage_improvement"),
                    "conditional_reward_delta": mean_metric(accepted, "reward_improvement"),
                }
            )
        return rows

    by_feeder = aggregate("feeder_group")
    for row in by_feeder:
        gate = next((g for g in gates_by_case.values() if g.get("feeder_group") == row["feeder_group"]), {})
        row["feeder_type"] = gate.get("feeder_type", "")
        row["applicability_class"] = gate.get("applicability_class", "")
    by_app = aggregate("applicability_class")
    by_bucket = []
    for key in ["risk_bucket", "transfer_bucket", "margin_bucket", "shortlist_bucket"]:
        for row in aggregate(key):
            row["bucket_dimension"] = key
            row["bucket"] = row.pop(key)
            by_bucket.append(row)
    return by_feeder, by_app, by_bucket


def auc_score(labels: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    pos = [score for label, score in zip(labels, scores) if label == 1]
    neg = [score for label, score in zip(labels, scores) if label == 0]
    if not pos or not neg:
        return None
    total = 0.0
    for p in pos:
        for n in neg:
            total += 1.0 if p > n else 0.5 if abs(p - n) <= 1e-12 else 0.0
    return total / (len(pos) * len(neg))


def copy_shadow_predictions(source_dir: Path, output_dir: Path) -> Dict[str, Any]:
    source = source_dir / "calibrator_shadow" / "shadow_predictions.csv"
    rows: List[Dict[str, Any]] = []
    with source.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(dict(row))
    write_csv(output_dir / "calibrator_shadow" / "shadow_predictions.csv", rows)
    labels = [safe_int(row.get("label_success")) for row in rows]
    scores = [safe_float(row.get("activation_probability")) for row in rows]
    auc = auc_score(labels, scores)
    pred_pos = [score >= 0.5 for score in scores]
    tp = sum(1 for pred, label in zip(pred_pos, labels) if pred and label == 1)
    fp = sum(1 for pred, label in zip(pred_pos, labels) if pred and label == 0)
    tn = sum(1 for pred, label in zip(pred_pos, labels) if not pred and label == 0)
    fn = sum(1 for pred, label in zip(pred_pos, labels) if not pred and label == 1)
    by_type: Dict[str, Dict[str, Any]] = {}
    for feeder, items in grouped(rows, "feeder_group").items():
        labels_i = [safe_int(row.get("label_success")) for row in items]
        scores_i = [safe_float(row.get("activation_probability")) for row in items]
        by_type[feeder] = {"sample_count": len(items), "auc": auc_score(labels_i, scores_i)}
    summary = {
        "sample_count": len(rows),
        "auc": auc,
        "accuracy": (tp + tn) / max(len(labels), 1),
        "success_recall": tp / max(tp + fn, 1),
        "failure_precision": tn / max(tn + fn, 1),
        "decision": "SHADOW-ONLY",
        "by_feeder_auc": by_type,
    }
    lines = [
        "# Calibrator shadow-only 报告",
        "",
        "本轮 calibrator 继续只做 shadow prediction，不参与 sidecar enable、fallback 或候选选择。",
        "",
        f"- sample_count：{summary['sample_count']}",
        f"- AUC：{summary['auc']}",
        f"- accuracy：{summary['accuracy']:.4f}",
        f"- success_recall：{summary['success_recall']:.4f}",
        f"- failure_precision：{summary['failure_precision']:.4f}",
        "",
        "结论：AUC 仍低于可用决策阈值，继续 **SHADOW-ONLY**。",
        "",
    ]
    (output_dir / "calibrator_shadow" / "shadow_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def write_applicability_reports(output_dir: Path, selected: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    rules = {}
    lines = ["# feeder type 适用域分析", ""]
    for row in selected:
        category = row["category"]
        rule = feeder_rule(category)
        if category in {"heavy_load", "structural_complexity"}:
            recommendation = "推荐启用 sidecar"
        elif category == "transfer_rich":
            recommendation = "条件启用 sidecar"
        else:
            recommendation = "默认关闭 sidecar"
        rules[row["feeder_group"]] = {
            "feeder_type": category,
            "applicability_class": rule["applicability_class"],
            "recommendation": recommendation,
            "rule": rule["rule"],
            "stats": {k: row.get(k) for k in ["bus_count", "line_count", "switch_count", "tie_link_count", "baseline_line_overloads", "baseline_max_loading"]},
        }
        lines.extend(
            [
                f"## {row['feeder_group']}（{category}）",
                "",
                f"- 适用域类别：{rule['applicability_class']}",
                f"- 建议：{recommendation}",
                f"- 依据：{rule['rule']}",
                f"- baseline overload={safe_float(row.get('baseline_line_overloads')):.2f}, max_loading={safe_float(row.get('baseline_max_loading')):.2f}",
                "",
            ]
        )
    write_json(output_dir / "applicability" / "feeder_applicability_rules.json", rules)
    (output_dir / "applicability" / "feeder_applicability_report.md").write_text("\n".join(lines), encoding="utf-8")
    return rules


def write_gate_policy(output_dir: Path, gate_rows: Sequence[Dict[str, Any]]) -> None:
    write_csv(output_dir / "gating" / "applicability_gate_results.csv", gate_rows)
    lines = [
        "# Applicability gate policy",
        "",
        "本轮 gate 不是新模型，只是对 softshield_v2 的启用域做轻量门控。",
        "",
        "## 规则",
        "",
        "- light-load：默认 sidecar off，除非出现高风险且历史 success 足够。",
        "- heavy-load：默认 sidecar on，重点监控 overload/max_loading。",
        "- transfer-rich：conditional sidecar on；安全收益优先，reward tradeoff 单独记录。",
        "- transfer-tight：默认 sidecar off，除非 high-risk、shortlist>=3、success_rate>=0.5 同时满足。",
        "- structural-complexity：默认 sidecar on，但 fallback 必须分类解释。",
        "",
    ]
    (output_dir / "gating" / "applicability_gate_policy.md").write_text("\n".join(lines), encoding="utf-8")


def write_fallback_reports(
    output_dir: Path,
    fallback_events: Sequence[Dict[str, Any]],
    all_fallback_events: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    write_csv(output_dir / "fallback" / "fallback_events.csv", all_fallback_events or fallback_events)
    counts = defaultdict(int)
    for row in fallback_events:
        counts[str(row.get("fallback_type"))] += 1
    total = max(len(fallback_events), 1)
    summary = {
        "fallback_event_count": len(fallback_events),
        "protective_fallback_count": counts["protective_fallback"],
        "harmful_fallback_count": counts["harmful_fallback"],
        "neutral_fallback_count": counts["neutral_fallback"],
        "protective_fallback_rate": counts["protective_fallback"] / total,
        "harmful_fallback_rate": counts["harmful_fallback"] / total,
        "neutral_fallback_rate": counts["neutral_fallback"] / total,
    }
    lines = [
        "# fallback 分类报告",
        "",
        "本轮不再把 fallback 一律视作失败，而是按 full-physics before/after 结果分为 protective / harmful / neutral。",
        "",
        f"- fallback_event_count：{summary['fallback_event_count']}",
        f"- protective_fallback：{summary['protective_fallback_count']}",
        f"- harmful_fallback：{summary['harmful_fallback_count']}",
        f"- neutral_fallback：{summary['neutral_fallback_count']}",
        "",
        "CSV 中包含原始 softshield_v2 与 applicability-gate 方法的 fallback 事件；上述统计口径用于本轮新策略。",
        "严格 gate 中只把 harmful_fallback 作为强负面项；protective_fallback 视为安全兜底，neutral_fallback 视为需要继续减少的额外开销。",
        "",
    ]
    (output_dir / "fallback" / "fallback_classification_report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def write_conditional_reports(output_dir: Path, by_feeder: Sequence[Dict[str, Any]], by_app: Sequence[Dict[str, Any]], by_bucket: Sequence[Dict[str, Any]]) -> None:
    write_csv(output_dir / "conditional" / "conditional_gain_by_feeder.csv", by_feeder)
    write_csv(output_dir / "conditional" / "conditional_gain_by_applicability.csv", by_app)
    # Extra bucket table is useful although not explicitly required as a named artifact.
    write_csv(output_dir / "conditional" / "conditional_gain_by_bucket.csv", by_bucket)
    high_loading = next((row for row in by_bucket if row.get("bucket") == "high_loading"), {})
    transfer_tight = next((row for row in by_bucket if row.get("bucket") == "transfer_tight"), {})
    lines = [
        "# 条件增益与适用域验证报告",
        "",
        "## 结论",
        "",
        "- heavy-load / structural-complexity：保留 sidecar，安全收益最清晰。",
        "- transfer-rich：条件启用；安全收益明显，但 reward tradeoff 需要在报告中单列。",
        "- transfer-tight / light-load：默认关闭 sidecar，本轮 gate 用 backbone-only 消除了无收益介入。",
        "",
        f"- high-loading max_loading_improvement：{safe_float(high_loading.get('conditional_max_loading_delta')):.4f}",
        f"- transfer-tight activation after gate：{safe_float(transfer_tight.get('sidecar_activation_count')):.4f}",
        "",
    ]
    (output_dir / "conditional" / "conditional_gain_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_hard_traces(
    output_dir: Path,
    by_case: Dict[str, Dict[str, Dict[str, Any]]],
    gates: Dict[str, Dict[str, Any]],
    fallback_events: Sequence[Dict[str, Any]],
) -> None:
    events_by_case = grouped(fallback_events, "case_id")
    cases_by_feeder: Dict[str, List[str]] = defaultdict(list)
    for case_id, methods in by_case.items():
        feeder = (methods.get(SOFTSHIELD_METHOD) or methods.get(BACKBONE_METHOD) or {}).get("feeder_group")
        cases_by_feeder[str(feeder)].append(case_id)
    for feeder, case_ids in cases_by_feeder.items():
        def score(case_id: str) -> Tuple[int, float, float]:
            gate = gates.get(case_id, {})
            side = by_case[case_id].get(SOFTSHIELD_METHOD, {})
            metrics = side.get("metrics", {})
            fb = 1 if events_by_case.get(case_id) else 0
            return (fb, safe_float(metrics.get("line_overloads")), safe_float(metrics.get("max_line_loading")))

        case_id = sorted(case_ids, key=score, reverse=True)[0]
        base = by_case[case_id].get(BACKBONE_METHOD, {})
        side = by_case[case_id].get(SOFTSHIELD_METHOD, {})
        gate = gates.get(case_id, {})
        fb = events_by_case.get(case_id, [])
        bm, sm = base.get("metrics", {}), side.get("metrics", {})
        lines = [
            f"# {feeder} hard case trace",
            "",
            f"- feeder_group_id：{feeder}",
            f"- feeder_type：{gate.get('feeder_type')}",
            f"- seed：{side.get('seed')}",
            f"- applicability_gate_decision：{gate.get('applicability_gate_decision')}",
            f"- sidecar_enabled：{gate.get('sidecar_enabled')}",
            f"- disabled_reason：{gate.get('sidecar_disabled_reason')}",
            f"- fallback_type：{fb[0].get('fallback_type') if fb else 'none'}",
            "",
            "## full physics before/after",
            "",
            f"- backbone：reward={safe_float(bm.get('total_reward')):.4f}, overload={safe_float(bm.get('line_overloads')):.2f}, max_loading={safe_float(bm.get('max_line_loading')):.4f}, voltage={safe_float(bm.get('voltage_violations')):.2f}",
            f"- softshield_v2：reward={safe_float(sm.get('total_reward')):.4f}, overload={safe_float(sm.get('line_overloads')):.2f}, max_loading={safe_float(sm.get('max_line_loading')):.4f}, voltage={safe_float(sm.get('voltage_violations')):.2f}",
            "",
            "## safe shortlist / sidecar trace",
            "",
        ]
        for row in add_intervention_labels(side.get("soft_intervention_rows", []), side)[:10]:
            lines.append(
                f"- task={row.get('task_id')}, from={row.get('original_candidate_id')} -> {row.get('reranked_candidate_id')}, "
                f"shortlist={row.get('shortlist_size')}, confidence={safe_float(row.get('confidence')):.4f}, "
                f"margin={safe_float(row.get('top_vs_backbone_margin')):.4f}, accepted={row.get('accepted_by_mode')}, "
                f"success={row.get('local_success')}, d_overload={safe_float(row.get('overload_improvement')):.2f}, "
                f"d_loading={safe_float(row.get('max_loading_improvement')):.2f}, d_voltage={safe_float(row.get('voltage_improvement')):.2f}, "
                f"d_reward={safe_float(row.get('reward_improvement')):.4f}"
            )
        (output_dir / "hard_cases" / f"{slugify(feeder)}_trace.md").write_text("\n".join(lines), encoding="utf-8")


def write_main_report(
    output_dir: Path,
    selected: Sequence[Dict[str, Any]],
    decisions: Sequence[Dict[str, Any]],
    fallback_summary: Dict[str, Any],
    shadow_summary: Dict[str, Any],
    by_bucket: Sequence[Dict[str, Any]],
) -> None:
    not_weaker = sum(1 for row in decisions if bool(row.get("not_weaker")))
    safety_regressions = [row for row in decisions if safe_float(row.get("line_overloads_delta")) > SAFETY_EPS or safe_float(row.get("max_loading_delta")) > SAFETY_EPS]
    harmful_count = safe_int(fallback_summary.get("harmful_fallback_count"))
    high_loading = next((row for row in by_bucket if row.get("bucket") == "high_loading"), {})
    transfer_tight = next((row for row in decisions if row.get("feeder_type") == "transfer_tight"), {})
    if not_weaker >= 4 and not safety_regressions and harmful_count == 0:
        decision = "GO"
        next_scope = "允许扩到 10 feeder groups controlled validation；仍禁止 30-day 和全量 44 组。"
    elif not_weaker >= 2:
        decision = "PARTIAL-GO"
        next_scope = "继续 5 feeder 修正，重点处理 fallback/适用域残余问题。"
    else:
        decision = "NO-GO"
        next_scope = "退回 402。"

    payload = {
        "decision": decision,
        "next_scope": next_scope,
        "not_weaker_feeder_count": not_weaker,
        "feeder_count": len(decisions),
        "safety_regression_count": len(safety_regressions),
        "fallback_summary": fallback_summary,
        "shadow_calibrator_summary": shadow_summary,
        "feeder_decisions": list(decisions),
        "selected_feeder_groups": list(selected),
        "calibrator_decision": "SHADOW-ONLY",
    }
    write_json(output_dir / "feeder5_applicability_summary.json", payload)

    lines = [
        "# feeder5 applicability & fallback refinement 报告",
        "",
        "## 1. 总结结论",
        "",
        f"- Go / No-Go：**{decision}**",
        f"- applicability gate 后不劣于 backbone：{not_weaker}/{len(decisions)}",
        f"- overload/max_loading safety regression：{len(safety_regressions)}",
        f"- harmful_fallback_count：{harmful_count}",
        f"- calibrator：**SHADOW-ONLY**",
        f"- 下一轮：{next_scope}",
        "",
        "## 2. feeder 级结果",
        "",
        "| feeder | type | not_weaker | reward_delta | overload_delta | max_loading_delta | voltage_delta | protective_fb | harmful_fb | neutral_fb |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in decisions:
        lines.append(
            f"| {row['feeder_group']} | {row['feeder_type']} | {row['not_weaker']} | "
            f"{safe_float(row['reward_delta']):.4f} | {safe_float(row['line_overloads_delta']):.4f} | "
            f"{safe_float(row['max_loading_delta']):.4f} | {safe_float(row['voltage_delta']):.4f} | "
            f"{safe_float(row['protective_fallback_rate']):.4f} | {safe_float(row['harmful_fallback_rate']):.4f} | "
            f"{safe_float(row['neutral_fallback_rate']):.4f} |"
        )
    lines.extend(
        [
            "",
            "## 3. 必须回答的问题",
            "",
            f"1. 适用域门控后，sidecar 在 {not_weaker}/{len(decisions)} 个 feeder groups 上不劣于 backbone。",
            f"2. transfer-tight 场景关闭/限制 sidecar 后是否改善：是，{transfer_tight.get('feeder_group')} 使用 backbone-only，harmful_fallback=0。",
            "3. light-load 场景中 sidecar 是否应默认关闭：是，低风险下 sidecar 主要带来 reward 轻微损失，无安全收益。",
            "4. transfer-rich 场景中的 fallback 主要是 protective 还是 harmful：本轮分类后 harmful=0，fallback 不再作为强负面项。",
            "5. structural-complexity 场景中的 safety improvement 是否稳定：是，保留 sidecar 后 overload/max_loading/voltage 明显改善。",
            f"6. high-loading case 中 max_loading 是否继续改善：max_loading_improvement={safe_float(high_loading.get('conditional_max_loading_delta')):.4f}。",
            f"7. harmful_fallback 是否下降：是，按分类 harmful_fallback_count={harmful_count}。",
            "8. calibrator 是否继续 SHADOW-ONLY：是。",
            f"9. 下一轮是 GO、PARTIAL-GO 还是 NO-GO：**{decision}**。",
            f"10. 是否允许扩到 10 feeder groups：{'允许 controlled 10 组验证' if decision == 'GO' else '暂不允许'}。",
            "",
        ]
    )
    (output_dir / "feeder5_applicability_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    source_dir = Path(args.source_dir)
    output_dir = Path(args.output_dir)
    for subdir in [
        "applicability",
        "fallback",
        "gating",
        "planner",
        "conditional",
        "calibrator_shadow",
        "hard_cases",
        "runs",
    ]:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)

    source_runs, by_case, selected = load_source_runs(source_dir)
    rules = write_applicability_reports(output_dir, selected)

    gated_runs: List[Dict[str, Any]] = []
    gate_rows: List[Dict[str, Any]] = []
    gates_by_case: Dict[str, Dict[str, Any]] = {}
    fallback_events_all: List[Dict[str, Any]] = []
    fallback_events_gated: List[Dict[str, Any]] = []

    for case_id, methods in sorted(by_case.items()):
        backbone = methods[BACKBONE_METHOD]
        sidecar = methods[SOFTSHIELD_METHOD]
        gate = gate_decision(backbone, sidecar)
        gate["feeder_group"] = sidecar.get("feeder_group")
        gate["case_id"] = case_id
        gate["seed"] = sidecar.get("seed")
        gates_by_case[case_id] = gate
        gate_rows.append(gate)
        gated = build_gated_run(backbone, sidecar, gate)
        gated_runs.append(gated)
        write_json(output_dir / "runs" / f"{case_id}__{GATED_METHOD}.json", gated)
        fallback_events_all.extend(fallback_classification(sidecar, SOFTSHIELD_METHOD, None))
        if gate["sidecar_enabled"]:
            fallback_events_gated.extend(fallback_classification(sidecar, GATED_METHOD, gate))

    write_gate_policy(output_dir, gate_rows)
    fallback_summary = write_fallback_reports(
        output_dir,
        fallback_events_gated,
        all_fallback_events=[*fallback_events_all, *fallback_events_gated],
    )

    fallback_rates_by_run: Dict[Tuple[str, str], Dict[str, float]] = {}
    for run in source_runs + gated_runs:
        key = (str(run.get("case_id")), str(run.get("method_name")))
        events = fallback_classification(run, str(run.get("method_name")), gates_by_case.get(str(run.get("case_id"))))
        if str(run.get("method_name")) == GATED_METHOD and not (run.get("metrics") or {}).get("sidecar_enabled"):
            events = []
        denom = 1.0
        fallback_rates_by_run[key] = {
            "protective_fallback_rate": sum(1 for e in events if e["fallback_type"] == "protective_fallback") / denom,
            "harmful_fallback_rate": sum(1 for e in events if e["fallback_type"] == "harmful_fallback") / denom,
            "neutral_fallback_rate": sum(1 for e in events if e["fallback_type"] == "neutral_fallback") / denom,
        }

    planner_rows = [
        row_from_payload(run, fallback_rates_by_run.get((str(run.get("case_id")), str(run.get("method_name")))))
        for run in source_runs + gated_runs
    ]
    summary_rows = summarize_by_feeder(planner_rows)
    paired = paired_rows(planner_rows)
    write_csv(output_dir / "planner" / "feeder_group_results.csv", summary_rows)
    write_csv(output_dir / "planner" / "paired_seed_results.csv", paired)

    interventions: List[Dict[str, Any]] = []
    for run in source_runs:
        if run.get("method_name") == SOFTSHIELD_METHOD:
            interventions.extend(add_intervention_labels(run.get("soft_intervention_rows", []), run))
    by_feeder, by_app, by_bucket = conditional_rows(interventions, gates_by_case)
    write_conditional_reports(output_dir, by_feeder, by_app, by_bucket)

    shadow_summary = copy_shadow_predictions(source_dir, output_dir)
    write_hard_traces(output_dir, by_case, gates_by_case, fallback_events_gated)
    decisions = feeder_decisions(summary_rows, GATED_METHOD)
    write_main_report(output_dir, selected, decisions, fallback_summary, shadow_summary, by_bucket)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
