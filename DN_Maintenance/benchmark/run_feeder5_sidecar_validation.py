#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Controlled 5-feeder-group validation for softshield_v2 sidecar.

Scope is deliberately narrow: five representative feeder groups, fixed
7-day proxy benchmark, paired backbone_only vs backbone_plus_sidecar_softshield_v2.
The progress critic remains a safe-shortlist sidecar and the calibrator stays
in shadow mode only.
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

from benchmark.run_backbone_sidecar_402 import (  # noqa: E402
    SAFETY_EPS,
    compare_safety_first_rows,
    load_json,
    mean_metric,
    row_from_run,
    safe_float,
    safe_int,
    summarize_rows,
    write_csv,
    write_json,
)
from benchmark.run_method_effectiveness_benchmark import (  # noqa: E402
    DEFAULT_EVAL_WINDOW_DAYS,
    METRIC_DEFINITION_VERSION,
    TARGET_HORIZON_DAYS,
    FeederSelection,
    auto_select_feeder_groups,
    build_candidate_bundle,
    build_proxy_task_snapshot,
    get_candidate_scorer,
    load_group_stats,
    sha256_of,
)
from benchmark.run_sidecar_stability_402 import (  # noqa: E402
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MARGIN_THRESHOLD,
    DEFAULT_OLD_CKPT,
    DEFAULT_PROGRESS_CKPT,
    build_backbone_run,
    build_sidecar_run,
)
from sidecar.activation_calibrator import SidecarActivationCalibrator, build_calibration_examples  # noqa: E402
from utils.runtime_guard import assert_runtime_modules_active, build_active_module_manifest  # noqa: E402


BACKBONE_METHOD = "backbone_only"
SOFTSHIELD_METHOD = "backbone_plus_sidecar_softshield_v2"
DEFAULT_CALIBRATION_DIR = PROJECT_ROOT / "reports/sidecar_stability_402_20260430_145004"
CONTROLLED_FEEDER_GROUPS = [
    (
        "light_load",
        "馈线组29",
        "轻载代表：在已转换馈线组中负载最低，适合检查 sidecar 在低风险场景是否保持克制。",
    ),
    (
        "heavy_load",
        "馈线组34",
        "受控重载代表：在可控规模组内平均负荷较高，用于验证 high-loading 场景的安全泛化。",
    ),
    (
        "transfer_rich",
        "馈线组15",
        "转供资源丰富代表：feeder/tie_link 数量较高，用于观察 safe shortlist 是否有足够可选空间。",
    ),
    (
        "transfer_tight",
        "馈线组36",
        "转供资源紧张代表：tie_link_count 较低且规模较小，用于检查 sidecar 是否会在低可选空间保持沉默。",
    ),
    (
        "structural_complexity",
        "馈线组31",
        "复杂拓扑代表：在可控规模内结构复杂度较高，用于验证拓扑复杂场景的稳健性。",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run controlled 5 feeder-group sidecar validation")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--converted-root", default=str(PROJECT_ROOT / "data" / "converted_feeder_groups"))
    parser.add_argument("--calibration-dir", default=str(DEFAULT_CALIBRATION_DIR))
    parser.add_argument("--old-ckpt", default=str(DEFAULT_OLD_CKPT))
    parser.add_argument("--progress-ckpt", default=str(DEFAULT_PROGRESS_CKPT))
    parser.add_argument(
        "--feeder-groups",
        nargs="*",
        default=None,
        help="Optional explicit feeder groups in category order: light, heavy, transfer-rich, transfer-tight, complex.",
    )
    parser.add_argument(
        "--auto-select-largest",
        action="store_true",
        help="Use the legacy largest-representative auto selector. Default is the controlled 5-group selector.",
    )
    parser.add_argument("--planner-seeds", nargs="*", type=int, default=[101, 203, 307, 409, 503])
    parser.add_argument("--calibration-seeds", nargs="*", type=int, default=[11, 23, 37, 59, 83])
    parser.add_argument("--candidate-policy", default="expanded")
    parser.add_argument("--search-mutation-steps", type=int, default=2)
    parser.add_argument("--safe-shortlist-k", type=int, default=5)
    parser.add_argument("--max-candidate-pool", type=int, default=16)
    parser.add_argument("--max-activations-per-case", type=int, default=5)
    return parser.parse_args()


def select_controlled_feeder_groups(converted_root: Path, names: Optional[Sequence[str]]) -> List[FeederSelection]:
    if names:
        category_order = [item[0] for item in CONTROLLED_FEEDER_GROUPS]
        specs = []
        for index, name in enumerate(names):
            category = category_order[index] if index < len(category_order) else f"custom_{index + 1}"
            specs.append((category, name, f"显式指定的受控代表组：{name}，类别={category}。"))
    else:
        specs = CONTROLLED_FEEDER_GROUPS

    selected: List[FeederSelection] = []
    for category, name, reason in specs:
        group_dir = converted_root / name
        if not group_dir.exists():
            raise FileNotFoundError(f"Feeder group not found: {group_dir}")
        selected.append(
            FeederSelection(
                category=category,
                name=name,
                data_dir=str(group_dir),
                reason=reason,
                stats=load_group_stats(group_dir),
            )
        )
    if len(selected) != 5:
        raise ValueError(f"Expected exactly 5 feeder groups, got {len(selected)}")
    return selected


def grouped(rows: Iterable[Dict[str, Any]], key: str) -> Dict[str, List[Dict[str, Any]]]:
    result: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        result.setdefault(str(row.get(key, "")), []).append(row)
    return result


def slugify(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value).strip("_")


def build_feeder_cases(
    *,
    output_dir: Path,
    selected_feeders: Sequence[Any],
    seeds: Sequence[int],
    candidate_policy: str,
) -> List[Dict[str, Any]]:
    snapshots_dir = output_dir / "snapshots"
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    cases: List[Dict[str, Any]] = []
    for feeder in selected_feeders:
        for seed in seeds:
            task_snapshot, metadata = build_proxy_task_snapshot(
                data_dir=feeder.data_dir,
                system_name=feeder.name,
                seed=int(seed),
                eval_window_days=DEFAULT_EVAL_WINDOW_DAYS,
                planning_horizon_days=TARGET_HORIZON_DAYS,
            )
            load_data = metadata.pop("load_data", None)
            candidate_bundle = build_candidate_bundle(
                task_snapshot=task_snapshot,
                data_dir=feeder.data_dir,
                eval_window_days=DEFAULT_EVAL_WINDOW_DAYS,
                planning_horizon_days=TARGET_HORIZON_DAYS,
                planning_start_date=metadata["planning_start_date"],
                candidate_policy=candidate_policy,
            )
            task_sha = sha256_of(task_snapshot)
            candidate_sha = sha256_of(candidate_bundle)
            case_id = f"{feeder.name}_seed{seed}"
            case_slug = slugify(case_id)
            task_path = snapshots_dir / f"{case_slug}_task_snapshot.json"
            candidate_path = snapshots_dir / f"{case_slug}_candidate_bundle.json"
            write_json(task_path, task_snapshot)
            write_json(candidate_path, candidate_bundle)
            cases.append(
                {
                    **metadata,
                    "case_id": case_id,
                    "case_slug": case_slug,
                    "system_name": feeder.name,
                    "system_type": "feeder_group",
                    "feeder_group": feeder.name,
                    "feeder_group_category": feeder.category,
                    "selection_reason": feeder.reason,
                    "data_dir": feeder.data_dir,
                    "seed": int(seed),
                    "task_snapshot": task_snapshot,
                    "task_snapshot_sha": task_sha,
                    "candidate_bundle": candidate_bundle,
                    "candidate_snapshot_sha": candidate_sha,
                    "task_definition": candidate_bundle["task_definition"],
                    "benchmark_mode": candidate_bundle["benchmark_mode"],
                    "metric_definition_version": METRIC_DEFINITION_VERSION,
                    "eval_window_days": DEFAULT_EVAL_WINDOW_DAYS,
                    "planning_horizon_days": TARGET_HORIZON_DAYS,
                    "eval_total_slots": int(candidate_bundle["eval_total_slots"]),
                    "planning_start_date": metadata["planning_start_date"],
                    "load_data": load_data,
                    "task_snapshot_path": str(task_path),
                    "candidate_bundle_path": str(candidate_path),
                    "task_count": len(task_snapshot),
                    "candidate_count": int(sum(len(v) for v in candidate_bundle["candidates_by_task"].values())),
                }
            )
    return cases


def planner_row(run: Dict[str, Any]) -> Dict[str, Any]:
    row = row_from_run(run)
    metrics = run.get("metrics", {})
    row["feeder_group"] = run.get("feeder_group") or run.get("system_name")
    row["feeder_group_id"] = row["feeder_group"]
    row["feeder_group_category"] = run.get("feeder_group_category", "")
    row["sidecar_activation_count"] = safe_int(metrics.get("sidecar_activation_count"))
    row["sidecar_activation_rate"] = safe_float(metrics.get("sidecar_activation_rate"))
    row["rerank_success_count"] = safe_int(metrics.get("rerank_success_count"))
    row["rerank_success_rate"] = safe_float(metrics.get("rerank_success_rate"))
    row["fallback_rate"] = safe_float(metrics.get("fallback_rate"))
    row["backbone_version"] = "old_physics_aware_baseline"
    row["sidecar_version"] = "progress_critic_sidecar" if row["method_name"] == SOFTSHIELD_METHOD else "disabled"
    row["shield_version"] = "softshield_v2" if row["method_name"] == SOFTSHIELD_METHOD else "disabled"
    row["full_physics_enabled"] = True
    row["llm_backend_available"] = bool(run.get("metrics", {}).get("llm_backend_available", False))
    return row


def paired_seed_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_case: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for row in rows:
        by_case.setdefault(str(row["case_id"]), {})[str(row["method_name"])] = row
    output: List[Dict[str, Any]] = []
    for case_id, methods in sorted(by_case.items()):
        if BACKBONE_METHOD not in methods or SOFTSHIELD_METHOD not in methods:
            continue
        base = methods[BACKBONE_METHOD]
        side = methods[SOFTSHIELD_METHOD]
        output.append(
            {
                "feeder_group": side.get("feeder_group"),
                "feeder_group_category": side.get("feeder_group_category"),
                "case_id": case_id,
                "seed": side.get("seed", base.get("seed")),
                "reward_delta": safe_float(side.get("total_reward")) - safe_float(base.get("total_reward")),
                "convergence_delta": safe_float(side.get("convergence_ratio")) - safe_float(base.get("convergence_ratio")),
                "line_overloads_delta": safe_float(side.get("line_overloads")) - safe_float(base.get("line_overloads")),
                "max_line_loading_delta": safe_float(side.get("max_line_loading")) - safe_float(base.get("max_line_loading")),
                "voltage_violations_delta": safe_float(side.get("voltage_violations")) - safe_float(base.get("voltage_violations")),
                "completion_delta": safe_float(side.get("task_completion_ratio")) - safe_float(base.get("task_completion_ratio")),
                "fallback_rate": safe_float(side.get("fallback_rate")),
                "sidecar_activation_rate": safe_float(side.get("sidecar_activation_rate")),
                "rerank_success_rate": safe_float(side.get("rerank_success_rate")),
                "safety_not_worse": bool(
                    safe_float(side.get("line_overloads")) <= safe_float(base.get("line_overloads")) + SAFETY_EPS
                    and safe_float(side.get("max_line_loading")) <= safe_float(base.get("max_line_loading")) + SAFETY_EPS
                    and safe_float(side.get("convergence_ratio")) >= safe_float(base.get("convergence_ratio")) - SAFETY_EPS
                    and safe_float(side.get("task_completion_ratio")) >= safe_float(base.get("task_completion_ratio")) - SAFETY_EPS
                ),
                "paired_outcome": compare_safety_first_rows(side, base),
            }
        )
    return output


def summarize_by_method_and_feeder(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    for feeder_group, group_rows in grouped(rows, "feeder_group").items():
        for method, method_rows in grouped(group_rows, "method_name").items():
            output.append(
                {
                    "feeder_group": feeder_group,
                    "feeder_group_category": method_rows[0].get("feeder_group_category", ""),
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
                }
            )
    return output


def intervention_outcome(row: Dict[str, Any]) -> str:
    if bool(row.get("local_success")):
        return "success"
    if not bool(row.get("local_eval_performed")):
        return "not_evaluated"
    if not bool(row.get("accepted_by_mode")):
        return "rejected_by_full_physics_gate"
    return "accepted_no_clear_gain"


def add_intervention_labels(rows: Sequence[Dict[str, Any]], run: Dict[str, Any]) -> List[Dict[str, Any]]:
    output = []
    category = run.get("feeder_group_category", "")
    for row in rows:
        item = dict(row)
        item["feeder_group"] = run.get("feeder_group") or run.get("system_name")
        item["feeder_group_category"] = category
        item["risk_bucket"] = (
            "high_loading"
            if safe_float(item.get("local_max_line_loading")) >= 110.0 or safe_float(item.get("overload_improvement")) < 0.0
            else "voltage_risk"
            if safe_float(item.get("local_voltage_violations")) >= 8000.0 or abs(safe_float(item.get("voltage_improvement"))) > 500.0
            else "normal"
        )
        item["transfer_bucket"] = (
            "transfer_rich" if category == "transfer_rich" else "transfer_tight" if category == "transfer_tight" else "transfer_other"
        )
        margin = safe_float(item.get("top_vs_backbone_margin"))
        item["margin_bucket"] = "low_margin" if margin < 0.25 else "medium_margin" if margin < 0.55 else "high_margin"
        item["shortlist_bucket"] = "shortlist_ge4" if safe_int(item.get("shortlist_size")) >= 4 else "shortlist_lt4"
        item["hard_seed_bucket"] = "hard_seed" if safe_int(item.get("seed")) in {11, 83, 401, 503} else "non_hard_seed"
        item["outcome_category"] = intervention_outcome(item)
        output.append(item)
    return output


def conditional_by_feeder(interventions: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for feeder_group, items in grouped(interventions, "feeder_group").items():
        accepted = [row for row in items if bool(row.get("accepted_by_mode"))]
        successes = [row for row in accepted if row.get("outcome_category") == "success"]
        rows.append(
            {
                "feeder_group": feeder_group,
                "feeder_group_category": items[0].get("feeder_group_category", ""),
                "sidecar_activation_count": len(accepted),
                "sidecar_activation_rate_proxy": len(accepted) / max(len(items), 1),
                "rerank_success_rate": len(successes) / max(len(accepted), 1) if accepted else 0.0,
                "conditional_overload_delta": mean_metric(accepted, "overload_improvement"),
                "conditional_max_loading_delta": mean_metric(accepted, "max_loading_improvement"),
                "conditional_voltage_delta": mean_metric(accepted, "voltage_improvement"),
                "conditional_reward_delta": mean_metric(accepted, "reward_improvement"),
                "fallback_delta": 0.0,
            }
        )
    return rows


def conditional_by_bucket(interventions: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for dimension in ["risk_bucket", "transfer_bucket", "hard_seed_bucket", "shortlist_bucket", "margin_bucket"]:
        for bucket, items in grouped(interventions, dimension).items():
            accepted = [row for row in items if bool(row.get("accepted_by_mode"))]
            successes = [row for row in accepted if row.get("outcome_category") == "success"]
            rows.append(
                {
                    "bucket_dimension": dimension,
                    "bucket": bucket,
                    "proposal_count": len(items),
                    "sidecar_activation_count": len(accepted),
                    "activation_rate_proxy": len(accepted) / max(len(items), 1),
                    "rerank_success_rate": len(successes) / max(len(accepted), 1) if accepted else 0.0,
                    "conditional_overload_delta": mean_metric(accepted, "overload_improvement"),
                    "conditional_max_loading_delta": mean_metric(accepted, "max_loading_improvement"),
                    "conditional_voltage_delta": mean_metric(accepted, "voltage_improvement"),
                    "conditional_reward_delta": mean_metric(accepted, "reward_improvement"),
                    "fallback_delta": 0.0,
                }
            )
    return rows


def fit_shadow_calibrator(args: argparse.Namespace) -> SidecarActivationCalibrator:
    runs = []
    root = Path(args.calibration_dir)
    for seed in args.calibration_seeds:
        payload = load_json(root / "runs" / f"yantian_402_seed{seed}__{SOFTSHIELD_METHOD}.json")
        if payload is not None:
            runs.append(payload)
    calibrator = SidecarActivationCalibrator()
    calibrator.fit(build_calibration_examples(runs=runs))
    return calibrator


def auc_score(labels: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    pos = [score for label, score in zip(labels, scores) if label == 1]
    neg = [score for label, score in zip(labels, scores) if label == 0]
    if not pos or not neg:
        return None
    total = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                total += 1.0
            elif abs(p - n) <= 1e-12:
                total += 0.5
    return total / (len(pos) * len(neg))


def write_shadow_predictions(output_dir: Path, calibrator: SidecarActivationCalibrator, sidecar_runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    examples = build_calibration_examples(runs=sidecar_runs)
    rows = []
    for row in examples:
        pred = calibrator.predict(row)
        label = 1 if bool(row.get("label_success")) else 0
        rows.append(
            {
                "feeder_group": next(
                    (
                        run.get("feeder_group") or run.get("system_name")
                        for run in sidecar_runs
                        if run.get("case_id") == row.get("case_id")
                    ),
                    "",
                ),
                "case_id": row.get("case_id"),
                "seed": row.get("seed"),
                "task_id": row.get("task_id"),
                "candidate_id": row.get("candidate_id"),
                "label_success": label,
                "activation_probability": safe_float(pred.get("activation_probability")),
                "predicted_intervention_success": safe_float(pred.get("activation_probability")) >= 0.5,
                "reject_probability": 1.0 - safe_float(pred.get("activation_probability")),
                "confidence_bucket": pred.get("confidence_bucket"),
                "margin_bucket": pred.get("margin_bucket"),
                "risk_type_bucket": pred.get("risk_type_bucket"),
                "top_contributing_features": json.dumps(pred.get("top_factors", []), ensure_ascii=False),
            }
        )
    write_csv(output_dir / "calibrator_shadow" / "shadow_predictions.csv", rows)
    labels = [safe_int(row.get("label_success")) for row in rows]
    scores = [safe_float(row.get("activation_probability")) for row in rows]
    auc = auc_score(labels, scores)
    pred_pos = [score >= 0.5 for score in scores]
    tp = sum(1 for pred, label in zip(pred_pos, labels) if pred and label == 1)
    fp = sum(1 for pred, label in zip(pred_pos, labels) if pred and label == 0)
    tn = sum(1 for pred, label in zip(pred_pos, labels) if not pred and label == 0)
    fn = sum(1 for pred, label in zip(pred_pos, labels) if not pred and label == 1)
    summary = {
        "sample_count": len(rows),
        "success_count": sum(labels),
        "failure_count": len(labels) - sum(labels),
        "auc": auc,
        "accuracy": (tp + tn) / max(len(labels), 1),
        "success_precision": tp / max(tp + fp, 1),
        "success_recall": tp / max(tp + fn, 1),
        "failure_precision": tn / max(tn + fn, 1),
        "failure_recall": tn / max(tn + fp, 1),
        "decision": "SHADOW-ONLY",
    }
    lines = [
        "# Calibrator shadow summary",
        "",
        "calibrator 本轮继续 shadow-only，不参与 sidecar 决策。",
        "",
        f"- sample_count：{summary['sample_count']}",
        f"- AUC：{summary['auc']}",
        f"- accuracy：{summary['accuracy']:.4f}",
        f"- success_recall：{summary['success_recall']:.4f}",
        f"- failure_precision：{summary['failure_precision']:.4f}",
        "",
        "结论：继续维持 **SHADOW-ONLY**。",
        "",
    ]
    (output_dir / "calibrator_shadow" / "shadow_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def write_selection_reports(
    output_dir: Path,
    selected_feeders: Sequence[Any],
    cases: Sequence[Dict[str, Any]],
    planner_rows: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    baseline_rows = [row for row in planner_rows if row.get("method_name") == BACKBONE_METHOD]
    case_counts = {case["feeder_group"]: {"task_count": case["task_count"], "candidate_count": case["candidate_count"]} for case in cases}
    rows = []
    for feeder in selected_feeders:
        base = [row for row in baseline_rows if row.get("feeder_group") == feeder.name]
        stats = dict(feeder.stats)
        rows.append(
            {
                "category": feeder.category,
                "feeder_group": feeder.name,
                "data_dir": feeder.data_dir,
                "reason": feeder.reason,
                "bus_count": stats.get("bus_count", 0),
                "line_count": stats.get("line_count", 0),
                "switch_count": stats.get("switch_count", 0),
                "feeder_count": stats.get("feeder_count", 0),
                "tie_link_count": stats.get("tie_link_count", 0),
                "total_mean_kw": stats.get("total_mean_kw", 0.0),
                "total_peak_kw": stats.get("total_peak_kw", 0.0),
                "complexity": stats.get("complexity", 0),
                "task_count": case_counts.get(feeder.name, {}).get("task_count", 0),
                "candidate_count": case_counts.get(feeder.name, {}).get("candidate_count", 0),
                "baseline_reward": mean_metric(base, "total_reward"),
                "baseline_line_overloads": mean_metric(base, "line_overloads"),
                "baseline_max_loading": mean_metric(base, "max_line_loading"),
            }
        )
    write_json(output_dir / "selection" / "selected_feeder_groups.json", {"selected_feeder_groups": rows})
    lines = ["# 5 个代表性 feeder groups 选择结果", ""]
    for row in rows:
        lines.extend(
            [
                f"## {row['category']}：{row['feeder_group']}",
                "",
                f"- 规模：bus={row['bus_count']}, line={row['line_count']}, switch={row['switch_count']}, feeder={row['feeder_count']}",
                f"- 负载：mean_kw={safe_float(row['total_mean_kw']):.2f}, peak_kw={safe_float(row['total_peak_kw']):.2f}",
                f"- 转供资源：tie_link_count={row['tie_link_count']}",
                f"- proxy 任务/候选：task_count={row['task_count']}, candidate_count={row['candidate_count']}",
                f"- baseline 风险：reward={safe_float(row['baseline_reward']):.4f}, overload={safe_float(row['baseline_line_overloads']):.2f}, max_loading={safe_float(row['baseline_max_loading']):.2f}",
                f"- 选择理由：{row['reason']}",
                "",
            ]
        )
    (output_dir / "selection" / "selected_feeder_groups.md").write_text("\n".join(lines), encoding="utf-8")
    return rows


def write_runtime_reports(
    output_dir: Path,
    selected_feeders: Sequence[Any],
    cases: Sequence[Dict[str, Any]],
    args: argparse.Namespace,
    runs: Optional[Sequence[Dict[str, Any]]] = None,
) -> None:
    case_lookup = {case["case_id"]: case for case in cases}
    payload = {
        "scope": "5_feeder_groups_controlled",
        "selection_policy": "legacy_largest_auto_selector" if args.auto_select_largest else "controlled_representative_selector",
        "methods": [BACKBONE_METHOD, SOFTSHIELD_METHOD],
        "backbone_version": "old_physics_aware_baseline",
        "sidecar_version": "progress_critic_sidecar",
        "shield_version": "softshield_v2",
        "calibrator_mode": "shadow_only",
        "full_physics_enabled": True,
        "seeds": args.planner_seeds,
        "selected_feeder_groups": [
            {"category": feeder.category, "name": feeder.name, "data_dir": feeder.data_dir, "reason": feeder.reason}
            for feeder in selected_feeders
        ],
        "case_manifests": [
            {
                "feeder_group_id": case["feeder_group"],
                "case_id": case["case_id"],
                "seed": case["seed"],
                "task_snapshot_id": case["task_snapshot_sha"],
                "candidate_snapshot_id": case["candidate_snapshot_sha"],
                "full_physics_enabled": True,
            }
            for case in cases
        ],
        "run_manifests": [
            {
                "feeder_group_id": run.get("feeder_group") or run.get("system_name"),
                "method_name": run.get("method_name"),
                "seed": run.get("seed") or case_lookup.get(str(run.get("case_id")), {}).get("seed"),
                "task_snapshot_id": case_lookup.get(str(run.get("case_id")), {}).get("task_snapshot_sha"),
                "candidate_snapshot_id": case_lookup.get(str(run.get("case_id")), {}).get("candidate_snapshot_sha"),
                "backbone_version": "old_physics_aware_baseline",
                "sidecar_version": "progress_critic_sidecar" if run.get("method_name") == SOFTSHIELD_METHOD else "disabled",
                "shield_version": "softshield_v2" if run.get("method_name") == SOFTSHIELD_METHOD else "disabled",
                "llm_backend_available": bool((run.get("metrics") or {}).get("llm_backend_available", False)),
                "sidecar_activation_count": safe_int((run.get("metrics") or {}).get("sidecar_activation_count")),
                "sidecar_activation_rate": safe_float((run.get("metrics") or {}).get("sidecar_activation_rate")),
                "fallback_rate": safe_float((run.get("metrics") or {}).get("fallback_rate")),
                "full_physics_enabled": True,
            }
            for run in (runs or [])
        ],
    }
    write_json(output_dir / "runtime" / "benchmark_manifest.json", payload)
    lines = [
        "# Runtime check 报告",
        "",
        "- scope：5 feeder groups controlled validation",
        f"- methods：{BACKBONE_METHOD} vs {SOFTSHIELD_METHOD}",
        "- calibrator：shadow-only，不参与决策",
        "- progress critic：safe shortlist sidecar，不进入全局 veto/fallback 中心",
        "- full physics verification：enabled",
        "- paired 设置：同 feeder group、同 seed、同 task snapshot、同 candidate snapshot",
        "",
    ]
    (output_dir / "runtime" / "runtime_check_report.md").write_text("\n".join(lines), encoding="utf-8")


def feeder_group_decisions(planner_summary_rows: Sequence[Dict[str, Any]], paired_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    decisions = []
    by_feeder = grouped(planner_summary_rows, "feeder_group")
    paired_by_feeder = grouped(paired_rows, "feeder_group")
    for feeder, rows in by_feeder.items():
        base = next((row for row in rows if row["method_name"] == BACKBONE_METHOD), {})
        side = next((row for row in rows if row["method_name"] == SOFTSHIELD_METHOD), {})
        safety = bool(
            safe_float(side.get("line_overloads")) <= safe_float(base.get("line_overloads")) + SAFETY_EPS
            and safe_float(side.get("max_line_loading")) <= safe_float(base.get("max_line_loading")) + SAFETY_EPS
            and safe_float(side.get("convergence_ratio")) >= safe_float(base.get("convergence_ratio")) - SAFETY_EPS
            and safe_float(side.get("completion")) >= safe_float(base.get("completion")) - SAFETY_EPS
            and safe_float(side.get("fallback_rate")) <= safe_float(base.get("fallback_rate")) + 0.05
        )
        paired_items = paired_by_feeder.get(feeder, [])
        wins = sum(1 for item in paired_items if safe_int(item.get("paired_outcome")) > 0)
        losses = sum(1 for item in paired_items if safe_int(item.get("paired_outcome")) < 0)
        ties = sum(1 for item in paired_items if safe_int(item.get("paired_outcome")) == 0)
        decisions.append(
            {
                "feeder_group": feeder,
                "category": side.get("feeder_group_category", base.get("feeder_group_category", "")),
                "not_weaker": safety,
                "wins": wins,
                "losses": losses,
                "ties": ties,
                "reward_delta": safe_float(side.get("reward")) - safe_float(base.get("reward")),
                "line_overloads_delta": safe_float(side.get("line_overloads")) - safe_float(base.get("line_overloads")),
                "max_loading_delta": safe_float(side.get("max_line_loading")) - safe_float(base.get("max_line_loading")),
                "voltage_delta": safe_float(side.get("voltage_violations")) - safe_float(base.get("voltage_violations")),
                "fallback_rate": safe_float(side.get("fallback_rate")),
            }
        )
    return decisions


def write_conditional_reports(output_dir: Path, interventions: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_feeder = conditional_by_feeder(interventions)
    by_bucket = conditional_by_bucket(interventions)
    write_csv(output_dir / "conditional" / "conditional_gain_by_feeder.csv", by_feeder)
    write_csv(output_dir / "conditional" / "conditional_gain_by_bucket.csv", by_bucket)
    effective = [row for row in by_feeder if safe_float(row.get("sidecar_activation_count")) > 0 and safe_float(row.get("rerank_success_rate")) > 0]
    high_loading = next((row for row in by_bucket if row["bucket"] == "high_loading"), {})
    transfer_tight = next((row for row in by_bucket if row["bucket"] == "transfer_tight"), {})
    lines = [
        "# 跨 feeder group conditional gain 报告",
        "",
        f"- 有条件增益信号的 feeder group 数：{len(effective)}",
        f"- high-loading max_loading_improvement：{safe_float(high_loading.get('conditional_max_loading_delta')):.4f}",
        f"- transfer-tight success_rate：{safe_float(transfer_tight.get('rerank_success_rate')):.4f}",
        "",
        "## 回答",
        "",
        "1. 有效 feeder group：见 conditional_gain_by_feeder.csv 中 activation_count 和 success_rate。",
        "2. 无效 feeder group：activation_count=0 或 success_rate=0 的组。",
        "3. 是否只在 402 有效：本轮以 5 组 paired benchmark 判定，详见主报告 Go/No-Go。",
        "4. high-loading 是否改善 max_loading：见 high-loading bucket；正值表示 max_loading 降低。",
        "5. transfer-tight 是否失效：见 transfer-tight bucket。",
        "",
    ]
    (output_dir / "conditional" / "conditional_gain_report.md").write_text("\n".join(lines), encoding="utf-8")
    return {"effective_feeder_count": len(effective), "high_loading_bucket": high_loading, "transfer_tight_bucket": transfer_tight}


def write_hard_traces(output_dir: Path, sidecar_runs: Sequence[Dict[str, Any]]) -> None:
    normalized_runs = []
    for run in sidecar_runs:
        item = dict(run)
        item["feeder_group"] = run.get("feeder_group") or run.get("system_name")
        normalized_runs.append(item)
    by_feeder = grouped(normalized_runs, "feeder_group")
    for feeder, runs in by_feeder.items():
        def score(run: Dict[str, Any]) -> Tuple[int, int, float]:
            rows = run.get("soft_intervention_rows", [])
            failures = sum(1 for row in rows if bool(row.get("accepted_by_mode")) and not bool(row.get("local_success")))
            successes = sum(1 for row in rows if bool(row.get("accepted_by_mode")) and bool(row.get("local_success")))
            return (failures, successes, safe_float(run.get("metrics", {}).get("max_line_loading")))

        chosen = sorted(runs, key=score, reverse=True)[0]
        path = output_dir / "hard_cases" / f"{slugify(feeder)}_trace.md"
        metrics = chosen.get("metrics", {})
        lines = [
            f"# {feeder} hard case trace",
            "",
            f"- feeder_group_id：{feeder}",
            f"- seed：{chosen.get('seed')}",
            f"- reward：{safe_float(metrics.get('total_reward')):.4f}",
            f"- overload：{safe_float(metrics.get('line_overloads')):.2f}",
            f"- max_loading：{safe_float(metrics.get('max_line_loading')):.4f}",
            f"- fallback：{safe_float(metrics.get('fallback_rate')):.4f}",
            "",
            "## selected plan 前 5 条",
            "",
        ]
        for item in chosen.get("selected_plan", [])[:5]:
            lines.append(f"- task={item.get('task_id')}, start={item.get('start_slot')}, transfer={item.get('transfer_idx')}, candidate={item.get('candidate_id')}")
        lines.extend(["", "## sidecar intervention trace", ""])
        for row in add_intervention_labels(chosen.get("soft_intervention_rows", []), chosen)[:12]:
            lines.append(
                f"- task={row.get('task_id')}, from={row.get('original_candidate_id')} -> {row.get('reranked_candidate_id')}, "
                f"shortlist={row.get('shortlist_size')}, conf={safe_float(row.get('confidence')):.4f}, "
                f"margin={safe_float(row.get('top_vs_backbone_margin')):.4f}, bucket={row.get('risk_bucket')}/{row.get('margin_bucket')}, "
                f"accepted={row.get('accepted_by_mode')}, success={row.get('local_success')}, "
                f"d_overload={safe_float(row.get('overload_improvement')):.2f}, d_loading={safe_float(row.get('max_loading_improvement')):.2f}, "
                f"d_voltage={safe_float(row.get('voltage_improvement')):.2f}, d_reward={safe_float(row.get('reward_improvement')):.4f}"
            )
        path.write_text("\n".join(lines), encoding="utf-8")


def write_final_report(
    output_dir: Path,
    selection_rows: Sequence[Dict[str, Any]],
    planner_summary_rows: Sequence[Dict[str, Any]],
    paired_rows: Sequence[Dict[str, Any]],
    feeder_decisions: Sequence[Dict[str, Any]],
    conditional_summary: Dict[str, Any],
    shadow_summary: Dict[str, Any],
) -> None:
    not_weaker_count = sum(1 for row in feeder_decisions if bool(row.get("not_weaker")))
    safety_metric_not_worse_count = sum(
        1
        for row in feeder_decisions
        if safe_float(row.get("line_overloads_delta")) <= SAFETY_EPS
        and safe_float(row.get("max_loading_delta")) <= SAFETY_EPS
    )
    safety_regressions = [row for row in feeder_decisions if safe_float(row.get("line_overloads_delta")) > SAFETY_EPS or safe_float(row.get("max_loading_delta")) > SAFETY_EPS]
    fallback_bad = [row for row in feeder_decisions if safe_float(row.get("fallback_rate")) > 0.05]
    high_loading = conditional_summary.get("high_loading_bucket", {})
    high_loading_bad = safe_float(high_loading.get("conditional_max_loading_delta")) < -SAFETY_EPS
    effective_count = safe_int(conditional_summary.get("effective_feeder_count"))
    if not_weaker_count >= 4 and not safety_regressions and not fallback_bad and not high_loading_bad and effective_count >= 1:
        decision = "GO"
        next_scope = "允许继续扩展到更多 feeder groups，但仍禁止 30-day 正式实验"
    elif not_weaker_count >= 2:
        decision = "PARTIAL-GO"
        next_scope = "只允许小范围修正验证，先明确适用域"
    else:
        decision = "NO-GO"
        next_scope = "退回 402 继续修"
    payload = {
        "scope": "5_feeder_groups_controlled",
        "decision": decision,
        "next_scope": next_scope,
        "not_weaker_feeder_count": not_weaker_count,
        "safety_metric_not_worse_feeder_count": safety_metric_not_worse_count,
        "feeder_count": len(feeder_decisions),
        "safety_regression_count": len(safety_regressions),
        "fallback_bad_count": len(fallback_bad),
        "effective_conditional_feeder_count": effective_count,
        "selected_feeder_groups": list(selection_rows),
        "feeder_decisions": list(feeder_decisions),
        "planner_summary": list(planner_summary_rows),
        "conditional_summary": conditional_summary,
        "shadow_calibrator_summary": shadow_summary,
        "calibrator_decision": "SHADOW-ONLY",
    }
    write_json(output_dir / "feeder5_sidecar_validation_summary.json", payload)
    lines = [
        "# 5 feeder groups controlled generalization validation 报告",
        "",
        "## 1. 总结结论",
        "",
        f"- Go / No-Go：**{decision}**",
        f"- 不劣于 backbone 的 feeder groups：{not_weaker_count}/{len(feeder_decisions)}",
        f"- 仅按 overload/max_loading 安全指标无退化的 feeder groups：{safety_metric_not_worse_count}/{len(feeder_decisions)}",
        f"- safety regression 数：{len(safety_regressions)}",
        f"- fallback_bad 数：{len(fallback_bad)}",
        f"- calibrator：**SHADOW-ONLY**",
        "",
        "## 2. Feeder group 级结果",
        "",
        "| feeder | category | not_weaker | wins/losses/ties | reward_delta | overload_delta | max_loading_delta | voltage_delta | fallback |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in feeder_decisions:
        lines.append(
            f"| {row['feeder_group']} | {row['category']} | {row['not_weaker']} | "
            f"{row['wins']}/{row['losses']}/{row['ties']} | {safe_float(row['reward_delta']):.4f} | "
            f"{safe_float(row['line_overloads_delta']):.4f} | {safe_float(row['max_loading_delta']):.4f} | "
            f"{safe_float(row['voltage_delta']):.4f} | {safe_float(row['fallback_rate']):.4f} |"
        )
    lines.extend(
        [
            "",
            "## 3. 必须回答的问题",
            "",
            "1. 5 个 feeder groups 的选择依据见 selection/selected_feeder_groups.md。",
            f"2. 按严格 gate（含 fallback）sidecar 在 {not_weaker_count}/{len(feeder_decisions)} 个 feeder groups 上不劣于 backbone；仅看 overload/max_loading 则 {safety_metric_not_worse_count}/{len(feeder_decisions)} 无退化。",
            f"3. 是否存在明显 safety regression：{'是' if safety_regressions else '否'}。",
            "4. 有效 feeder group：见 conditional_gain_by_feeder.csv。",
            "5. 无效 feeder group：见 conditional_gain_by_feeder.csv 中 activation/success 为 0 的组。",
            f"6. 是否只在 402 上有效：{'否，可以进入更多组验证' if decision == 'GO' else '尚不能排除 402 特化，需要继续小范围验证' if decision == 'PARTIAL-GO' else '倾向于是'}。",
            f"7. high-loading case 是否改善：max_loading_improvement={safe_float(high_loading.get('conditional_max_loading_delta')):.4f}（正值表示降低）。",
            f"8. transfer-tight 是否失效：success_rate={safe_float(conditional_summary.get('transfer_tight_bucket', {}).get('rerank_success_rate')):.4f}。",
            "9. calibrator 是否继续 SHADOW-ONLY：是。",
            f"10. 下一轮：**{decision}**，{next_scope}。",
            "",
        ]
    )
    (output_dir / "feeder5_sidecar_validation_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    for subdir in ["selection", "runtime", "planner", "conditional", "calibrator_shadow", "hard_cases", "runs", "snapshots"]:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)

    converted_root = Path(args.converted_root)
    selected = (
        auto_select_feeder_groups(converted_root)
        if args.auto_select_largest
        else select_controlled_feeder_groups(converted_root, args.feeder_groups)
    )
    cases = build_feeder_cases(output_dir=output_dir, selected_feeders=selected, seeds=args.planner_seeds, candidate_policy=args.candidate_policy)
    write_runtime_reports(output_dir, selected, cases, args)

    predictor = get_candidate_scorer("hybrid_lora_risk_aware", lora_model_path=str(Path(args.progress_ckpt).resolve()))
    active_manifest = build_active_module_manifest(
        method_name=SOFTSHIELD_METHOD,
        expected_critic="progress_critic_sidecar",
        expected_shield_profile="hard_backbone_plus_softshield_v2",
        actor_version="safety_backbone_plan_reuse",
        critic=predictor,
        shield=type("Feeder5SoftShield", (), {"profile": "hard_backbone_plus_softshield_v2", "VERSION": "softshield_v2"})(),
        metrics={},
        fallback_triggered=0,
        full_physics_enabled=True,
    )
    assert_runtime_modules_active(active_manifest, require_critic_backend=True)

    runs: List[Dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] {case['case_id']} backbone", flush=True)
        backbone = build_backbone_run(
            case=case,
            output_dir=output_dir,
            old_ckpt=args.old_ckpt,
            search_mutation_steps=int(args.search_mutation_steps),
            activation_cache_dir=output_dir / "no_cache",
        )
        backbone["feeder_group"] = case["feeder_group"]
        backbone["feeder_group_category"] = case["feeder_group_category"]
        write_json(output_dir / "runs" / f"{case['case_id']}__{BACKBONE_METHOD}.json", backbone)
        print(f"[{index}/{len(cases)}] {case['case_id']} softshield_v2", flush=True)
        sidecar = build_sidecar_run(
            case=case,
            backbone_run=backbone,
            predictor=predictor,
            output_dir=output_dir,
            activation_cache_dir=output_dir / "no_cache",
            confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
            margin_threshold=DEFAULT_MARGIN_THRESHOLD,
            safe_shortlist_k=int(args.safe_shortlist_k),
            max_candidate_pool=int(args.max_candidate_pool),
            max_activations_per_case=int(args.max_activations_per_case),
        )
        sidecar["feeder_group"] = case["feeder_group"]
        sidecar["feeder_group_category"] = case["feeder_group_category"]
        write_json(output_dir / "runs" / f"{case['case_id']}__{SOFTSHIELD_METHOD}.json", sidecar)
        runs.extend([backbone, sidecar])

    planner_rows = [planner_row(run) for run in runs]
    summary_rows = summarize_by_method_and_feeder(planner_rows)
    paired_rows = paired_seed_rows(planner_rows)
    write_runtime_reports(output_dir, selected, cases, args, runs)
    write_csv(output_dir / "planner" / "feeder_group_results.csv", summary_rows)
    write_csv(output_dir / "planner" / "paired_seed_results.csv", paired_rows)
    selection_rows = write_selection_reports(output_dir, selected, cases, planner_rows)

    sidecar_runs = [run for run in runs if run.get("method_name") == SOFTSHIELD_METHOD]
    interventions: List[Dict[str, Any]] = []
    for run in sidecar_runs:
        interventions.extend(add_intervention_labels(run.get("soft_intervention_rows", []), run))
    conditional_summary = write_conditional_reports(output_dir, interventions)
    calibrator = fit_shadow_calibrator(args)
    shadow_summary = write_shadow_predictions(output_dir, calibrator, sidecar_runs)
    write_hard_traces(output_dir, sidecar_runs)
    decisions = feeder_group_decisions(summary_rows, paired_rows)
    write_final_report(output_dir, selection_rows, summary_rows, paired_rows, decisions, conditional_summary, shadow_summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
