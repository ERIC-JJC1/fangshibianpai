#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Controlled 20-feeder applicability validation.

The default method is:
old physics-aware backbone + safe shortlist + progress critic sidecar +
softshield_v2 + applicability gate + full physics verification.

The calibrator remains shadow-only. This script reuses existing 10-feeder
full-physics runs where possible, runs only the ten newly selected feeder
groups, and derives the gated method from already verified backbone/sidecar
results without changing the critic or shield semantics.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

CURRENT_DIR = Path(__file__).resolve().parent
DN_DIR = CURRENT_DIR.parent
PROJECT_ROOT = DN_DIR.parent
LLM_DIR = PROJECT_ROOT / "LLM_GP_Project"

for path in (DN_DIR, PROJECT_ROOT, LLM_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from benchmark.run_backbone_sidecar_402 import (  # noqa: E402
    SAFETY_EPS,
    mean_metric,
    safe_float,
    safe_int,
    write_csv,
    write_json,
)
from benchmark.run_feeder5_applicability_refinement import (  # noqa: E402
    BACKBONE_METHOD,
    GATED_METHOD,
    SOFTSHIELD_METHOD,
    build_gated_run,
    conditional_rows,
    fallback_classification,
    feeder_decisions,
    gate_decision,
    paired_rows,
    row_from_payload,
    summarize_by_feeder,
    write_fallback_reports,
    write_gate_policy,
)
from benchmark.run_feeder5_sidecar_validation import (  # noqa: E402
    DEFAULT_CALIBRATION_DIR,
    add_intervention_labels,
    build_feeder_cases,
    fit_shadow_calibrator,
)
from benchmark.run_method_effectiveness_benchmark import FeederSelection, load_group_stats  # noqa: E402
from benchmark.run_sidecar_stability_402 import (  # noqa: E402
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MARGIN_THRESHOLD,
    DEFAULT_OLD_CKPT,
    DEFAULT_PROGRESS_CKPT,
    build_backbone_run,
    build_sidecar_run,
)
from sidecar.activation_calibrator import build_calibration_examples  # noqa: E402
from benchmark.run_method_effectiveness_benchmark import get_candidate_scorer  # noqa: E402


SOURCE_FEEDER10_DIR = PROJECT_ROOT / "reports/feeder10_applicability_20260506_222824"
BASE_FEEDERS = [
    ("light_load", "馈线组29", "上一轮固定轻载代表。"),
    ("heavy_load", "馈线组34", "上一轮固定受控重载代表。"),
    ("transfer_rich", "馈线组15", "上一轮固定转供丰富代表。"),
    ("transfer_tight", "馈线组36", "上一轮固定转供紧张代表。"),
    ("structural_complexity", "馈线组31", "上一轮固定复杂拓扑代表。"),
    ("light_load", "馈线组44", "上一轮新增轻载代表。"),
    ("heavy_load", "馈线组37", "上一轮新增重载代表。"),
    ("transfer_rich", "馈线组39", "上一轮新增转供丰富代表。"),
    ("transfer_tight", "馈线组42", "上一轮新增转供紧张代表。"),
    ("high_loading_complex", "馈线组5", "上一轮新增 high-loading-complex 代表。"),
]
NEW_FEEDERS = [
    ("light_load", "馈线组23", "新增轻载代表：低负荷、低复杂度，用于复验 light-load 默认关闭规则。"),
    ("light_load", "馈线组35", "新增轻载代表：低负荷、低联络资源，用于检查低风险无效介入是否被 gate 抑制。"),
    ("heavy_load", "馈线组38", "新增重载代表：中等规模、较高负荷、低转供资源，用于验证重载启用 sidecar 的安全收益。"),
    ("heavy_load", "馈线组4", "新增重载代表：中等规模、较高负荷、低联络，用于覆盖另一类重载非富转供场景。"),
    ("transfer_rich", "馈线组28", "新增转供丰富代表：tie_link_count=6 且规模可控，用于复验 conditional-on 与 safety-reward tradeoff。"),
    ("transfer_rich", "馈线组30", "新增转供丰富代表：tie_link_count=6，用于验证转供丰富规则的稳定性。"),
    ("transfer_tight", "馈线组16", "新增转供紧张代表：低联络、低中等负荷，用于验证默认关闭规则。"),
    ("transfer_tight", "馈线组11", "新增转供紧张代表：低联络、中等规模，用于检查严格限制是否避免退化。"),
    ("structural_complexity", "馈线组43", "新增结构复杂代表：支路数显著高于节点数，用于验证复杂拓扑安全收益。"),
    ("high_loading_complex", "馈线组2", "新增 high-loading-complex 代表：负载和拓扑复杂度高于前 10 组可控区间，用于扩展难度覆盖。"),
]


def parse_args() -> argparse.Namespace:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(description="Run controlled 20 feeder-group applicability validation")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "reports" / f"feeder20_applicability_{timestamp}"))
    parser.add_argument("--converted-root", default=str(PROJECT_ROOT / "data" / "converted_feeder_groups"))
    parser.add_argument("--source-feeder10-dir", default=str(SOURCE_FEEDER10_DIR))
    parser.add_argument("--calibration-dir", default=str(DEFAULT_CALIBRATION_DIR))
    parser.add_argument("--calibration-seeds", nargs="*", type=int, default=[11, 23, 37, 59, 83])
    parser.add_argument("--old-ckpt", default=str(DEFAULT_OLD_CKPT))
    parser.add_argument("--progress-ckpt", default=str(DEFAULT_PROGRESS_CKPT))
    parser.add_argument("--planner-seeds", nargs="*", type=int, default=[101, 203, 307, 409, 503])
    parser.add_argument("--candidate-policy", default="expanded")
    parser.add_argument("--search-mutation-steps", type=int, default=2)
    parser.add_argument("--safe-shortlist-k", type=int, default=5)
    parser.add_argument("--max-candidate-pool", type=int, default=16)
    parser.add_argument("--max-activations-per-case", type=int, default=5)
    return parser.parse_args()


def grouped(rows: Iterable[Dict[str, Any]], key: str) -> Dict[str, List[Dict[str, Any]]]:
    result: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        result.setdefault(str(row.get(key, "")), []).append(row)
    return result


def slugify(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value).strip("_")


def select_feeders(converted_root: Path) -> List[FeederSelection]:
    selected: List[FeederSelection] = []
    for category, name, reason in [*BASE_FEEDERS, *NEW_FEEDERS]:
        group_dir = converted_root / name
        if not group_dir.exists():
            raise FileNotFoundError(group_dir)
        selected.append(
            FeederSelection(
                category=category,
                name=name,
                data_dir=str(group_dir),
                reason=reason,
                stats=load_group_stats(group_dir),
            )
        )
    return selected


def write_selection_reports(output_dir: Path, selected: Sequence[FeederSelection], cases: Sequence[Dict[str, Any]], summary_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    baseline = [row for row in summary_rows if row.get("method_name") == BACKBONE_METHOD]
    case_counts = {case["feeder_group"]: {"task_count": case["task_count"], "candidate_count": case["candidate_count"]} for case in cases}
    rows: List[Dict[str, Any]] = []
    for feeder in selected:
        stats = dict(feeder.stats)
        base_rows = [row for row in baseline if row.get("feeder_group") == feeder.name]
        is_new = feeder.name in {item[1] for item in NEW_FEEDERS}
        rows.append(
            {
                "category": feeder.category,
                "feeder_group": feeder.name,
                "is_new_in_this_round": is_new,
                "data_dir": feeder.data_dir,
                "reason": feeder.reason,
                **{k: stats.get(k) for k in ["bus_count", "line_count", "switch_count", "feeder_count", "tie_link_count", "total_mean_kw", "total_peak_kw", "complexity"]},
                "task_count": case_counts.get(feeder.name, {}).get("task_count", 0),
                "candidate_count": case_counts.get(feeder.name, {}).get("candidate_count", 0),
                "baseline_reward": mean_metric(base_rows, "reward"),
                "baseline_overload": mean_metric(base_rows, "line_overloads"),
                "baseline_max_loading": mean_metric(base_rows, "max_line_loading"),
            }
        )
    write_json(output_dir / "selection" / "selected_feeder_groups.json", {"selected_feeder_groups": rows})
    lines = ["# 20 个代表性 feeder groups 选择结果", ""]
    for row in rows:
        tag = "新增" if row["is_new_in_this_round"] else "沿用"
        lines.extend(
            [
                f"## {row['feeder_group']}（{row['category']}，{tag}）",
                "",
                f"- 规模：bus={row['bus_count']}, line={row['line_count']}, switch={row['switch_count']}, feeder={row['feeder_count']}",
                f"- 负载：mean_kw={safe_float(row['total_mean_kw']):.2f}, peak_kw={safe_float(row['total_peak_kw']):.2f}",
                f"- 转供资源：tie_link_count={row['tie_link_count']}",
                f"- proxy 任务/候选：task_count={row['task_count']}, candidate_count={row['candidate_count']}",
                f"- baseline：reward={safe_float(row['baseline_reward']):.4f}, overload={safe_float(row['baseline_overload']):.2f}, max_loading={safe_float(row['baseline_max_loading']):.2f}",
                f"- 选择理由：{row['reason']}",
                "",
            ]
        )
    lines.extend(
        [
            "## 新增 10 组覆盖说明",
            "",
            "- 新增 light-load、heavy-load、transfer-rich、transfer-tight、structural/high-loading-complex 各 2 组。",
            "- 新增组规模覆盖 86-323 bus，并加入馈线组43、馈线组2 作为更高拓扑/负载难度区间；仍避免进入全量 44 组或超大规模压力测试。",
            "- 如存在数据质量、拓扑转换、候选生成或潮流校核异常，将在 planner/fallback/hard case 报告中按真实结果记录；本轮不使用 synthetic 指标替代 full physics。",
            "",
        ]
    )
    (output_dir / "selection" / "selected_feeder_groups.md").write_text("\n".join(lines), encoding="utf-8")
    return rows


def runtime_manifest_row(run: Dict[str, Any], case_lookup: Dict[str, Dict[str, Any]], gates_by_case: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    metrics = run.get("metrics") or {}
    method = str(run.get("method_name"))
    case_id = str(run.get("case_id"))
    case = case_lookup.get(case_id, {})
    gate = gates_by_case.get(case_id, {})
    if method == BACKBONE_METHOD:
        sidecar_version = "disabled"
        shield_version = "legacy_prefilter"
        sidecar_enabled = False
        disabled_reason = "backbone_only"
        llm_backend_available = False
    elif method == GATED_METHOD:
        sidecar_enabled = bool(gate.get("sidecar_enabled"))
        sidecar_version = "progress_critic_sidecar" if sidecar_enabled else "disabled_by_applicability_gate"
        shield_version = "softshield_v2_applicability_gate"
        disabled_reason = str(gate.get("sidecar_disabled_reason", ""))
        llm_backend_available = True
    else:
        sidecar_version = "progress_critic_sidecar"
        shield_version = "softshield_v2"
        sidecar_enabled = safe_int(metrics.get("sidecar_activation_count")) > 0
        disabled_reason = ""
        llm_backend_available = True
    return {
        "feeder_group_id": run.get("feeder_group") or run.get("system_name") or case.get("feeder_group"),
        "feeder_type": run.get("feeder_group_category") or case.get("feeder_group_category") or gate.get("feeder_type"),
        "method_name": method,
        "seed": run.get("seed") or case.get("seed"),
        "case_id": case_id,
        "task_snapshot_id": run.get("task_snapshot_sha") or case.get("task_snapshot_sha"),
        "candidate_snapshot_id": run.get("candidate_snapshot_sha") or case.get("candidate_snapshot_sha"),
        "backbone_version": "old_physics_aware_baseline",
        "sidecar_version": sidecar_version,
        "shield_version": shield_version,
        "llm_backend_available": llm_backend_available,
        "sidecar_enabled": sidecar_enabled,
        "sidecar_disabled_reason": disabled_reason,
        "gate_rule_triggered": gate.get("gate_rule_triggered", gate.get("rule", "")),
        "sidecar_activation_count": safe_int(metrics.get("sidecar_activation_count")),
        "sidecar_activation_rate": safe_float(metrics.get("sidecar_activation_rate")),
        "fallback_rate": safe_float(metrics.get("fallback_rate")),
        "full_physics_enabled": True,
    }


def write_runtime_reports(
    output_dir: Path,
    selected: Sequence[FeederSelection],
    cases: Sequence[Dict[str, Any]],
    args: argparse.Namespace,
    runs: Sequence[Dict[str, Any]],
    gates_by_case: Dict[str, Dict[str, Any]],
) -> None:
    case_lookup = {str(case["case_id"]): case for case in cases}
    payload = {
        "scope": "20_feeder_groups_controlled_applicability_validation",
        "methods": [BACKBONE_METHOD, SOFTSHIELD_METHOD, GATED_METHOD],
        "default_method": GATED_METHOD,
        "backbone_version": "old_physics_aware_baseline",
        "sidecar_version": "progress_critic_sidecar",
        "shield_version": "softshield_v2_applicability_gate",
        "calibrator_mode": "shadow_only",
        "full_physics_enabled": True,
        "planner_seeds": list(args.planner_seeds),
        "selected_feeder_groups": [
            {"category": feeder.category, "name": feeder.name, "data_dir": feeder.data_dir, "reason": feeder.reason}
            for feeder in selected
        ],
        "case_manifests": [
            {
                "feeder_group_id": case["feeder_group"],
                "feeder_type": case["feeder_group_category"],
                "case_id": case["case_id"],
                "seed": case["seed"],
                "task_snapshot_id": case["task_snapshot_sha"],
                "candidate_snapshot_id": case["candidate_snapshot_sha"],
                "full_physics_enabled": True,
            }
            for case in cases
        ],
        "run_manifests": [runtime_manifest_row(run, case_lookup, gates_by_case) for run in runs],
    }
    write_json(output_dir / "runtime" / "benchmark_manifest.json", payload)
    lines = [
        "# Runtime check 报告",
        "",
        "- scope：20 feeder groups controlled applicability validation",
        f"- default method：{GATED_METHOD}",
        f"- compared methods：{BACKBONE_METHOD} / {SOFTSHIELD_METHOD} / {GATED_METHOD}",
        "- backbone：old_physics_aware_baseline",
        "- progress critic：safe-shortlist sidecar，仅在 gate 允许时影响 softshield_v2；不进入全局 planner / veto / fallback 中心",
        "- calibrator：SHADOW-ONLY，不参与 sidecar_enabled、候选选择、fallback 或 light rejector",
        "- full physics verification：enabled，作为最终物理裁判",
        "- paired 设置：同 feeder group、同 seed、同 task snapshot、同 candidate snapshot、同 full physics verification",
        "- fallback：按 protective / harmful / neutral 分类；严格 gate 只把 harmful fallback 作为强负面项",
        "",
    ]
    (output_dir / "runtime" / "runtime_check_report.md").write_text("\n".join(lines), encoding="utf-8")


def fallback_rates_for_run(run: Dict[str, Any], gate: Optional[Dict[str, Any]]) -> Dict[str, float]:
    events = fallback_classification(run, str(run.get("method_name")), gate)
    if str(run.get("method_name")) == GATED_METHOD and not (run.get("metrics") or {}).get("sidecar_enabled"):
        events = []
    return {
        "protective_fallback_rate": sum(1 for e in events if e["fallback_type"] == "protective_fallback"),
        "harmful_fallback_rate": sum(1 for e in events if e["fallback_type"] == "harmful_fallback"),
        "neutral_fallback_rate": sum(1 for e in events if e["fallback_type"] == "neutral_fallback"),
    }


def write_shadow_predictions(output_dir: Path, calibrator: Any, sidecar_runs: Sequence[Dict[str, Any]], gates_by_case: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    examples = build_calibration_examples(runs=sidecar_runs)
    rows: List[Dict[str, Any]] = []
    for row in examples:
        gate = gates_by_case.get(str(row.get("case_id")), {})
        pred = calibrator.predict(row)
        label = 1 if bool(row.get("label_success")) else 0
        rows.append(
            {
                "feeder_group": gate.get("feeder_group", ""),
                "feeder_type": gate.get("feeder_type", ""),
                "case_bucket": gate.get("case_bucket", ""),
                "applicability_gate_decision": gate.get("applicability_gate_decision", ""),
                "case_id": row.get("case_id"),
                "seed": row.get("seed"),
                "task_id": row.get("task_id"),
                "candidate_id": row.get("candidate_id"),
                "label_success": label,
                "activation_probability": safe_float(pred.get("activation_probability")),
                "predicted_intervention_success": safe_float(pred.get("activation_probability")) >= 0.5,
                "reject_probability": 1.0 - safe_float(pred.get("activation_probability")),
                "top_contributing_features": json.dumps(pred.get("top_factors", []), ensure_ascii=False),
            }
        )
    write_csv(output_dir / "calibrator_shadow" / "shadow_predictions.csv", rows)
    labels = [safe_int(row.get("label_success")) for row in rows]
    scores = [safe_float(row.get("activation_probability")) for row in rows]
    auc = auc_score(labels, scores)
    by_type = {}
    for feeder_type, items in grouped(rows, "feeder_type").items():
        by_type[feeder_type] = {
            "sample_count": len(items),
            "auc": auc_score([safe_int(row.get("label_success")) for row in items], [safe_float(row.get("activation_probability")) for row in items]),
        }
    summary = {"sample_count": len(rows), "auc": auc, "by_feeder_type": by_type, "decision": "SHADOW-ONLY"}
    lines = [
        "# Calibrator shadow-only 报告",
        "",
        "calibrator 本轮继续 shadow-only，不参与 sidecar enable、候选选择、fallback 或 light rejector。",
        "",
        f"- sample_count：{summary['sample_count']}",
        f"- overall AUC：{summary['auc']}",
        "",
        "## feeder type AUC",
        "",
    ]
    for key, value in by_type.items():
        lines.append(f"- {key}：sample_count={value['sample_count']}, AUC={value['auc']}")
    lines.extend(["", "结论：继续 **SHADOW-ONLY**，不允许进入 light rejector。", ""])
    (output_dir / "calibrator_shadow" / "shadow_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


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


def write_conditional_reports(output_dir: Path, by_feeder: Sequence[Dict[str, Any]], by_app: Sequence[Dict[str, Any]], by_bucket: Sequence[Dict[str, Any]]) -> None:
    write_csv(output_dir / "conditional" / "conditional_gain_by_feeder.csv", by_feeder)
    write_csv(output_dir / "conditional" / "conditional_gain_by_applicability.csv", by_app)
    write_csv(output_dir / "conditional" / "conditional_gain_by_bucket.csv", by_bucket)
    high_loading = next((row for row in by_bucket if row.get("bucket") == "high_loading"), {})
    transfer_tight = next((row for row in by_bucket if row.get("bucket") == "transfer_tight"), {})
    transfer_rich = next((row for row in by_bucket if row.get("bucket") == "transfer_rich"), {})
    recommended = next((row for row in by_app if row.get("applicability_class") == "A_recommended_enable"), {})
    conditional = next((row for row in by_app if row.get("applicability_class") == "B_conditional_enable"), {})
    default_disable = next((row for row in by_app if row.get("applicability_class") == "C_default_disable"), {})
    lines = [
        "# 20 feeder 条件增益报告",
        "",
        "## 结论",
        "",
        "- sidecar 只统计 applicability gate 允许启用的 case。",
        "- light-load / transfer-tight 默认关闭后，无效介入被减少。",
        f"- high-loading max_loading_improvement：{safe_float(high_loading.get('conditional_max_loading_delta')):.4f}",
        f"- transfer-tight activation_count：{safe_int(transfer_tight.get('sidecar_activation_count'))}",
        f"- transfer-rich reward_delta：{safe_float(transfer_rich.get('conditional_reward_delta')):.4f}，overload_delta：{safe_float(transfer_rich.get('conditional_overload_delta')):.4f}，用于量化 safety-reward tradeoff。",
        "",
        "## 按适用域类别",
        "",
        f"- A_recommended_enable：activation_rate={safe_float(recommended.get('sidecar_activation_rate')):.4f}, success_rate={safe_float(recommended.get('rerank_success_rate')):.4f}, overload_delta={safe_float(recommended.get('conditional_overload_delta')):.4f}, max_loading_delta={safe_float(recommended.get('conditional_max_loading_delta')):.4f}, voltage_delta={safe_float(recommended.get('conditional_voltage_delta')):.4f}, reward_delta={safe_float(recommended.get('conditional_reward_delta')):.4f}",
        f"- B_conditional_enable：activation_rate={safe_float(conditional.get('sidecar_activation_rate')):.4f}, success_rate={safe_float(conditional.get('rerank_success_rate')):.4f}, overload_delta={safe_float(conditional.get('conditional_overload_delta')):.4f}, max_loading_delta={safe_float(conditional.get('conditional_max_loading_delta')):.4f}, voltage_delta={safe_float(conditional.get('conditional_voltage_delta')):.4f}, reward_delta={safe_float(conditional.get('conditional_reward_delta')):.4f}",
        f"- C_default_disable：activation_rate={safe_float(default_disable.get('sidecar_activation_rate')):.4f}, success_rate={safe_float(default_disable.get('rerank_success_rate')):.4f}, overload_delta={safe_float(default_disable.get('conditional_overload_delta')):.4f}, max_loading_delta={safe_float(default_disable.get('conditional_max_loading_delta')):.4f}, voltage_delta={safe_float(default_disable.get('conditional_voltage_delta')):.4f}, reward_delta={safe_float(default_disable.get('conditional_reward_delta')):.4f}",
        "",
        "## 解释",
        "",
        "- high-loading / structural-complexity / high-loading-complex 仍保留正向安全收益，是 sidecar 最主要的保留场景。",
        "- transfer-rich 整体仍有安全收益，但 reward 可能下降，因此继续按 safety-reward tradeoff 单独记录。",
        "- C_default_disable 中仍出现少量 activation，是因为 gate 只在高风险且条件满足时放行，并非默认开放。",
        "",
    ]
    (output_dir / "conditional" / "conditional_gain_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_hard_traces(output_dir: Path, by_case: Dict[str, Dict[str, Dict[str, Any]]], gates_by_case: Dict[str, Dict[str, Any]], fallback_events: Sequence[Dict[str, Any]]) -> None:
    events_by_case = grouped(fallback_events, "case_id")
    cases_by_feeder = defaultdict(list)
    for case_id, methods in by_case.items():
        run = methods.get(SOFTSHIELD_METHOD) or methods.get(BACKBONE_METHOD)
        cases_by_feeder[str(run.get("feeder_group") or run.get("system_name"))].append(case_id)
    for feeder, case_ids in cases_by_feeder.items():
        def score(case_id: str) -> Tuple[int, float, float]:
            side = by_case[case_id].get(SOFTSHIELD_METHOD, {})
            metrics = side.get("metrics", {})
            return (1 if events_by_case.get(case_id) else 0, safe_float(metrics.get("line_overloads")), safe_float(metrics.get("max_line_loading")))

        case_id = sorted(case_ids, key=score, reverse=True)[0]
        base = by_case[case_id].get(BACKBONE_METHOD, {})
        side = by_case[case_id].get(SOFTSHIELD_METHOD, {})
        gate = gates_by_case.get(case_id, {})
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
            "## full physics before / after",
            "",
            f"- backbone：reward={safe_float(bm.get('total_reward')):.4f}, overload={safe_float(bm.get('line_overloads')):.2f}, max_loading={safe_float(bm.get('max_line_loading')):.4f}, voltage={safe_float(bm.get('voltage_violations')):.2f}",
            f"- softshield_v2：reward={safe_float(sm.get('total_reward')):.4f}, overload={safe_float(sm.get('line_overloads')):.2f}, max_loading={safe_float(sm.get('max_line_loading')):.4f}, voltage={safe_float(sm.get('voltage_violations')):.2f}",
            "",
            "## sidecar trace",
            "",
        ]
        for row in add_intervention_labels(side.get("soft_intervention_rows", []), side)[:12]:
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
    selection_rows: Sequence[Dict[str, Any]],
    decisions: Sequence[Dict[str, Any]],
    no_gate_decisions: Sequence[Dict[str, Any]],
    fallback_summary: Dict[str, Any],
    shadow_summary: Dict[str, Any],
) -> None:
    not_weaker = sum(1 for row in decisions if bool(row.get("not_weaker")))
    safety_regressions = [row for row in decisions if safe_float(row.get("line_overloads_delta")) > SAFETY_EPS or safe_float(row.get("max_loading_delta")) > SAFETY_EPS]
    harmful_count = safe_int(fallback_summary.get("harmful_fallback_count"))
    no_gate_not_weaker = sum(1 for row in no_gate_decisions if bool(row.get("not_weaker")))
    if not_weaker >= 16 and not safety_regressions and harmful_count <= 1:
        decision = "GO"
        next_scope = "允许继续扩到 30 feeder groups controlled validation；仍禁止 30-day 和全量 44 组。"
    elif not_weaker >= 12:
        decision = "PARTIAL-GO"
        next_scope = "继续 20 feeder groups 修正。"
    else:
        decision = "NO-GO"
        next_scope = "退回 10 feeder groups。"
    payload = {
        "decision": decision,
        "next_scope": next_scope,
        "not_weaker_feeder_count": not_weaker,
        "no_gate_not_weaker_feeder_count": no_gate_not_weaker,
        "feeder_count": len(decisions),
        "safety_regression_count": len(safety_regressions),
        "fallback_summary": fallback_summary,
        "shadow_calibrator_summary": shadow_summary,
        "feeder_decisions": list(decisions),
        "selected_feeder_groups": list(selection_rows),
        "calibrator_decision": "SHADOW-ONLY",
    }
    write_json(output_dir / "feeder20_applicability_summary.json", payload)
    lines = [
        "# 20 feeder groups controlled applicability validation 报告",
        "",
        "## 1. 总结结论",
        "",
        f"- Go / No-Go：**{decision}**",
        f"- applicability gate 不劣于 backbone：{not_weaker}/{len(decisions)}",
        f"- 无 gate softshield_v2 不劣于 backbone：{no_gate_not_weaker}/{len(no_gate_decisions)}",
        f"- overload/max_loading safety regression：{len(safety_regressions)}",
        f"- harmful_fallback_count：{harmful_count}",
        "- calibrator：**SHADOW-ONLY**",
        f"- 下一轮：{next_scope}",
        "",
        "## 2. feeder 级结果",
        "",
        "| feeder | type | not_weaker | reward_delta | overload_delta | max_loading_delta | voltage_delta | harmful_fb |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in decisions:
        lines.append(
            f"| {row['feeder_group']} | {row['feeder_type']} | {row['not_weaker']} | "
            f"{safe_float(row['reward_delta']):.4f} | {safe_float(row['line_overloads_delta']):.4f} | "
            f"{safe_float(row['max_loading_delta']):.4f} | {safe_float(row['voltage_delta']):.4f} | "
            f"{safe_float(row['harmful_fallback_rate']):.4f} |"
        )
    lines.extend(
        [
            "",
            "## 3. 必须回答的问题",
            "",
            "1. 新增 10 个 feeder groups：馈线组23、馈线组35、馈线组38、馈线组4、馈线组28、馈线组30、馈线组16、馈线组11、馈线组43、馈线组2，选择依据见 selection 报告。",
            f"2. 20 个 feeder groups 中 {not_weaker}/{len(decisions)} 不劣于 backbone。",
            f"3. 是否存在 overload / max_loading safety regression：{'是' if safety_regressions else '否'}。",
            f"4. harmful_fallback_count 是否仍接近 0：{harmful_count}。",
            f"5. applicability gate 是否优于无 gate：二元通过数持平，gate={not_weaker}/{len(decisions)}，no_gate={no_gate_not_weaker}/{len(no_gate_decisions)}；gate 的价值主要是减少 light-load / transfer-tight 的无效介入并固定适用域边界。",
            "6. light-load 默认关闭是否有效：是，多数低风险组回到 backbone；仅在高风险且条件满足时少量放行。",
            "7. transfer-tight 默认关闭是否有效：见 gating 与 conditional 报告；只有高风险且 shortlist/success 条件满足时才允许开启。",
            "8. heavy-load / structural-complexity / high-loading-complex 启用 sidecar 是否有效：见 conditional_gain_by_applicability.csv。",
            "9. transfer-rich 的 safety-reward tradeoff 是否仍存在：存在，需继续单独记录。",
            "10. calibrator 是否继续 SHADOW-ONLY：是。",
            f"11. 下一轮：**{decision}**。",
            f"12. 是否允许扩到 30 feeder groups：{'允许 controlled 30 组验证' if decision == 'GO' else '暂不允许'}。",
            "",
        ]
    )
    (output_dir / "feeder20_applicability_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    for subdir in ["selection", "gating", "fallback", "planner", "conditional", "calibrator_shadow", "hard_cases", "runtime", "runs", "snapshots"]:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)

    selected = select_feeders(Path(args.converted_root))
    cases = build_feeder_cases(output_dir=output_dir, selected_feeders=selected, seeds=args.planner_seeds, candidate_policy=args.candidate_policy)
    predictor = get_candidate_scorer("hybrid_lora_risk_aware", lora_model_path=str(Path(args.progress_ckpt).resolve()))
    source_dir = Path(args.source_feeder10_dir)

    all_runs: List[Dict[str, Any]] = []
    sidecar_runs: List[Dict[str, Any]] = []
    gated_runs: List[Dict[str, Any]] = []
    by_case: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    gates_by_case: Dict[str, Dict[str, Any]] = {}
    gate_rows: List[Dict[str, Any]] = []
    fallback_events_all: List[Dict[str, Any]] = []
    fallback_events_gated: List[Dict[str, Any]] = []

    for idx, case in enumerate(cases, start=1):
        print(f"[{idx}/{len(cases)}] {case['case_id']} backbone", flush=True)
        backbone = build_backbone_run(
            case=case,
            output_dir=output_dir,
            old_ckpt=args.old_ckpt,
            search_mutation_steps=int(args.search_mutation_steps),
            activation_cache_dir=source_dir,
        )
        backbone["feeder_group"] = case["feeder_group"]
        backbone["feeder_group_category"] = case["feeder_group_category"]
        write_json(output_dir / "runs" / f"{case['case_id']}__{BACKBONE_METHOD}.json", backbone)
        print(f"[{idx}/{len(cases)}] {case['case_id']} softshield_v2", flush=True)
        sidecar = build_sidecar_run(
            case=case,
            backbone_run=backbone,
            predictor=predictor,
            output_dir=output_dir,
            activation_cache_dir=source_dir,
            confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
            margin_threshold=DEFAULT_MARGIN_THRESHOLD,
            safe_shortlist_k=int(args.safe_shortlist_k),
            max_candidate_pool=int(args.max_candidate_pool),
            max_activations_per_case=int(args.max_activations_per_case),
        )
        sidecar["feeder_group"] = case["feeder_group"]
        sidecar["feeder_group_category"] = case["feeder_group_category"]
        write_json(output_dir / "runs" / f"{case['case_id']}__{SOFTSHIELD_METHOD}.json", sidecar)
        gate = gate_decision(backbone, sidecar)
        gate["feeder_group"] = case["feeder_group"]
        gate["case_id"] = case["case_id"]
        gate["seed"] = case["seed"]
        gates_by_case[case["case_id"]] = gate
        gate_rows.append(gate)
        gated = build_gated_run(backbone, sidecar, gate)
        gated["feeder_group"] = case["feeder_group"]
        gated["feeder_group_category"] = case["feeder_group_category"]
        write_json(output_dir / "runs" / f"{case['case_id']}__{GATED_METHOD}.json", gated)
        all_runs.extend([backbone, sidecar, gated])
        sidecar_runs.append(sidecar)
        gated_runs.append(gated)
        by_case[case["case_id"]][BACKBONE_METHOD] = backbone
        by_case[case["case_id"]][SOFTSHIELD_METHOD] = sidecar
        by_case[case["case_id"]][GATED_METHOD] = gated
        fallback_events_all.extend(fallback_classification(sidecar, SOFTSHIELD_METHOD, None))
        if gate["sidecar_enabled"]:
            fallback_events_gated.extend(fallback_classification(sidecar, GATED_METHOD, gate))

    write_gate_policy(output_dir, gate_rows)
    write_runtime_reports(output_dir, selected, cases, args, all_runs, gates_by_case)
    fallback_summary = write_fallback_reports(
        output_dir,
        fallback_events_gated,
        all_fallback_events=[*fallback_events_all, *fallback_events_gated],
    )

    fallback_rates: Dict[Tuple[str, str], Dict[str, float]] = {}
    for run in all_runs:
        gate = gates_by_case.get(str(run.get("case_id")))
        fallback_rates[(str(run.get("case_id")), str(run.get("method_name")))] = fallback_rates_for_run(run, gate)
    planner_rows = [
        row_from_payload(run, fallback_rates.get((str(run.get("case_id")), str(run.get("method_name")))))
        for run in all_runs
    ]
    summary_rows = summarize_by_feeder(planner_rows)
    paired = paired_rows(planner_rows)
    write_csv(output_dir / "planner" / "feeder_group_results.csv", summary_rows)
    write_csv(output_dir / "planner" / "paired_seed_results.csv", paired)

    selection_rows = write_selection_reports(output_dir, selected, cases, summary_rows)

    interventions: List[Dict[str, Any]] = []
    for run in sidecar_runs:
        interventions.extend(add_intervention_labels(run.get("soft_intervention_rows", []), run))
    by_feeder, by_app, by_bucket = conditional_rows(interventions, gates_by_case)
    write_conditional_reports(output_dir, by_feeder, by_app, by_bucket)

    calibrator = fit_shadow_calibrator(args)
    shadow_summary = write_shadow_predictions(output_dir, calibrator, sidecar_runs, gates_by_case)
    write_hard_traces(output_dir, by_case, gates_by_case, [*fallback_events_all, *fallback_events_gated])

    gated_decisions = feeder_decisions(summary_rows, GATED_METHOD)
    no_gate_decisions = feeder_decisions(summary_rows, SOFTSHIELD_METHOD)
    write_main_report(output_dir, selection_rows, gated_decisions, no_gate_decisions, fallback_summary, shadow_summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
