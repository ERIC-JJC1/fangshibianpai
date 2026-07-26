#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""44-feeder LLM/progress-critic sidecar gain validation.

This runner extends the 402-only sidecar protocol to converted/simplified
feeder groups:

- compare backbone_only vs backbone_plus_sidecar_softshield_v2;
- progress critic is only a safe-shortlist sidecar/process verifier;
- softshield_v2 and full physics verification remain the safety boundary;
- gains are reported overall and conditionally when sidecar actually reranks.

Any subset selected by --include-feeders or --max-feeders is marked smoke-only
and cannot emit a formal 44-feeder conclusion.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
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
    compare_safety_first_rows,
    load_json,
    mean_metric,
    safe_float,
    safe_int,
    write_csv,
    write_json,
)
from benchmark.run_feeder5_sidecar_validation import (  # noqa: E402
    BACKBONE_METHOD,
    DEFAULT_CALIBRATION_DIR,
    SOFTSHIELD_METHOD,
    add_intervention_labels,
    build_feeder_cases,
    conditional_by_bucket,
    conditional_by_feeder,
    paired_seed_rows,
    planner_row,
    slugify,
    summarize_by_method_and_feeder,
)
from benchmark.run_method_effectiveness_benchmark import (  # noqa: E402
    FeederSelection,
    get_candidate_scorer,
    load_group_stats,
)
from benchmark.run_rolling_feeder44_validation import (  # noqa: E402
    TARGET_FEEDER_COUNT,
    classify_feeder,
    feeder_sort_key,
)
from benchmark.run_sidecar_activation_402 import collect_embedded_rows, conditional_summary  # noqa: E402
from benchmark.run_sidecar_stability_402 import (  # noqa: E402
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MARGIN_THRESHOLD,
    DEFAULT_OLD_CKPT,
    DEFAULT_PROGRESS_CKPT,
    build_backbone_run,
    build_sidecar_run,
)
from utils.runtime_guard import assert_runtime_modules_active, build_active_module_manifest  # noqa: E402


def parse_args() -> argparse.Namespace:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(description="Run 44-feeder LLM sidecar gain validation")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "reports" / f"feeder44_llm_sidecar_gain_{timestamp}"))
    parser.add_argument("--converted-root", default=str(PROJECT_ROOT / "data" / "converted_feeder_groups"))
    parser.add_argument("--calibration-dir", default=str(DEFAULT_CALIBRATION_DIR))
    parser.add_argument("--old-ckpt", default=str(DEFAULT_OLD_CKPT))
    parser.add_argument("--progress-ckpt", default=str(DEFAULT_PROGRESS_CKPT))
    parser.add_argument("--planner-seeds", nargs="*", type=int, default=[101])
    parser.add_argument("--candidate-policy", default="expanded")
    parser.add_argument("--search-mutation-steps", type=int, default=2)
    parser.add_argument("--safe-shortlist-k", type=int, default=5)
    parser.add_argument("--max-candidate-pool", type=int, default=16)
    parser.add_argument("--max-activations-per-case", type=int, default=5)
    parser.add_argument("--max-feeders", type=int, default=0, help="Smoke cap. 0 means all discovered feeders.")
    parser.add_argument("--include-feeders", nargs="*", default=[], help="Targeted feeder subset; always smoke-only if <44.")
    parser.add_argument(
        "--slow-complexity-threshold",
        type=float,
        default=0.0,
        help="Optional skip guard for very large feeders. 0 disables skipping.",
    )
    return parser.parse_args()


def grouped(rows: Iterable[Dict[str, Any]], key: str) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        out.setdefault(str(row.get(key, "")), []).append(row)
    return out


def discover_feeders(converted_root: Path) -> List[FeederSelection]:
    selected: List[FeederSelection] = []
    for group_dir in sorted(converted_root.glob("馈线组*"), key=feeder_sort_key):
        if not group_dir.is_dir():
            continue
        stats = load_group_stats(group_dir)
        category = classify_feeder(group_dir.name, stats).replace("-", "_")
        selected.append(
            FeederSelection(
                category=category,
                name=group_dir.name,
                data_dir=str(group_dir),
                reason="44 组 converted/simplified LLM sidecar gain validation 自动纳入。",
                stats=stats,
            )
        )
    return selected


def append_method_progress(
    output_dir: Path,
    *,
    case: Dict[str, Any],
    method_name: str,
    status: str,
    runtime_seconds: float,
    error_message: str = "",
) -> None:
    path = output_dir / "runtime" / "method_progress_registry.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp",
        "feeder_group",
        "case_id",
        "seed",
        "method_name",
        "status",
        "runtime_seconds",
        "error_message",
    ]
    new_file = not path.exists()
    with path.open("a", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if new_file:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "feeder_group": case.get("feeder_group"),
                "case_id": case.get("case_id"),
                "seed": case.get("seed"),
                "method_name": method_name,
                "status": status,
                "runtime_seconds": runtime_seconds,
                "error_message": error_message,
            }
        )


def feeder_status_row(case: Dict[str, Any], status: str, *, completed: bool, failed: bool, skipped: bool, error: str, method_count: int, runtime: float) -> Dict[str, Any]:
    return {
        "feeder_group": case.get("feeder_group"),
        "case_id": case.get("case_id"),
        "seed": case.get("seed"),
        "status": status,
        "entered": not skipped,
        "completed": completed,
        "failed": failed,
        "skipped": skipped,
        "error_message": error,
        "method_count": method_count,
        "runtime_seconds": runtime,
    }


def planner_paired_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    paired = paired_seed_rows(rows)
    for row in paired:
        row["strict_safety_not_worse"] = bool(
            safe_float(row.get("line_overloads_delta")) <= SAFETY_EPS
            and safe_float(row.get("max_line_loading_delta")) <= SAFETY_EPS
            and safe_float(row.get("voltage_violations_delta")) <= SAFETY_EPS
            and safe_float(row.get("convergence_delta")) >= -SAFETY_EPS
            and safe_float(row.get("completion_delta")) >= -SAFETY_EPS
        )
    return paired


def feeder_decisions(summary_rows: Sequence[Dict[str, Any]], paired_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    summary_by_feeder = grouped(summary_rows, "feeder_group")
    paired_by_feeder = grouped(paired_rows, "feeder_group")
    for feeder, items in sorted(summary_by_feeder.items()):
        base = next((row for row in items if row.get("method_name") == BACKBONE_METHOD), {})
        side = next((row for row in items if row.get("method_name") == SOFTSHIELD_METHOD), {})
        paired = paired_by_feeder.get(feeder, [])
        wins = sum(1 for row in paired if safe_int(row.get("paired_outcome")) > 0)
        losses = sum(1 for row in paired if safe_int(row.get("paired_outcome")) < 0)
        ties = sum(1 for row in paired if safe_int(row.get("paired_outcome")) == 0)
        strict_ok = all(bool(row.get("strict_safety_not_worse")) for row in paired) if paired else False
        out.append(
            {
                "feeder_group": feeder,
                "feeder_type": side.get("feeder_group_category", base.get("feeder_group_category", "")),
                "run_count": len(paired),
                "strict_safety_not_worse": strict_ok,
                "wins": wins,
                "losses": losses,
                "ties": ties,
                "reward_delta": safe_float(side.get("reward")) - safe_float(base.get("reward")),
                "line_overloads_delta": safe_float(side.get("line_overloads")) - safe_float(base.get("line_overloads")),
                "max_loading_delta": safe_float(side.get("max_line_loading")) - safe_float(base.get("max_line_loading")),
                "voltage_delta": safe_float(side.get("voltage_violations")) - safe_float(base.get("voltage_violations")),
                "activation_rate": safe_float(side.get("sidecar_activation_rate")),
                "rerank_success_rate": safe_float(side.get("rerank_success_rate")),
                "fallback_rate": safe_float(side.get("fallback_rate")),
            }
        )
    return out


def write_selection_reports(output_dir: Path, selected: Sequence[FeederSelection], cases: Sequence[Dict[str, Any]]) -> None:
    case_counts = {case["feeder_group"]: {"task_count": case["task_count"], "candidate_count": case["candidate_count"]} for case in cases}
    rows = []
    for feeder in selected:
        stats = dict(feeder.stats)
        rows.append(
            {
                "feeder_group": feeder.name,
                "feeder_type": feeder.category,
                "data_dir": feeder.data_dir,
                "reason": feeder.reason,
                "bus_count": stats.get("bus_count", 0),
                "line_count": stats.get("line_count", 0),
                "switch_count": stats.get("switch_count", 0),
                "tie_link_count": stats.get("tie_link_count", 0),
                "total_mean_kw": stats.get("total_mean_kw", 0.0),
                "total_peak_kw": stats.get("total_peak_kw", 0.0),
                "complexity": stats.get("complexity", 0),
                "task_count": case_counts.get(feeder.name, {}).get("task_count", 0),
                "candidate_count": case_counts.get(feeder.name, {}).get("candidate_count", 0),
            }
        )
    write_json(output_dir / "selection" / "selected_feeder_groups.json", {"selected_feeder_groups": rows})
    lines = ["# 44 组 LLM sidecar 增益验证选择表", ""]
    lines.append("本轮对象为 converted/simplified feeder groups，不是 actual engineering validation。")
    lines.append("")
    lines.append("| feeder | type | bus | line | tie | peak_kw | complexity | tasks | candidates |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        lines.append(
            f"| {row['feeder_group']} | {row['feeder_type']} | {row['bus_count']} | {row['line_count']} | {row['tie_link_count']} | "
            f"{safe_float(row['total_peak_kw']):.1f} | {safe_float(row['complexity']):.1f} | {row['task_count']} | {row['candidate_count']} |"
        )
    (output_dir / "selection" / "selected_feeder_groups.md").write_text("\n".join(lines), encoding="utf-8")


def write_runtime_reports(
    output_dir: Path,
    *,
    args: argparse.Namespace,
    selected: Sequence[FeederSelection],
    cases: Sequence[Dict[str, Any]],
    status_rows: Sequence[Dict[str, Any]],
    smoke_cap: bool,
    formal_validation: bool,
) -> Dict[str, Any]:
    completed = sum(1 for row in status_rows if row.get("status") == "completed")
    failed = sum(1 for row in status_rows if row.get("status") == "failed")
    skipped = sum(1 for row in status_rows if row.get("status") == "skipped")
    entered = sum(1 for row in status_rows if row.get("entered"))
    manifest = {
        "target_feeder_count": TARGET_FEEDER_COUNT,
        "selected_feeder_count": len(selected),
        "case_count": len(cases),
        "entered_case_count": entered,
        "completed_case_count": completed,
        "failed_case_count": failed,
        "skipped_case_count": skipped,
        "planner_seeds": args.planner_seeds,
        "method_list": [BACKBONE_METHOD, SOFTSHIELD_METHOD],
        "formal_validation": formal_validation,
        "smoke_cap": smoke_cap,
        "max_feeders": args.max_feeders or None,
        "include_feeders": [str(name) for name in (args.include_feeders or [])],
        "llm_role": "safe_shortlist_sidecar_process_verifier",
        "calibrator_status": "SHADOW-ONLY",
        "full_physics_enabled": True,
        "not_actual_engineering_validation": True,
    }
    write_json(output_dir / "runtime" / "formal_validation_manifest.json", manifest)
    write_csv(output_dir / "runtime" / "feeder_status_registry.csv", list(status_rows))
    write_csv(output_dir / "runtime" / "failed_feeder_report.csv", [row for row in status_rows if row.get("status") != "completed"])
    lines = [
        "# Runtime Check Report",
        "",
        f"- formal_validation: {formal_validation}",
        f"- smoke_cap: {smoke_cap}",
        f"- selected_feeder_count: {len(selected)}",
        f"- case_count: {len(cases)}",
        f"- completed_case_count: {completed}",
        f"- failed_case_count: {failed}",
        f"- skipped_case_count: {skipped}",
        "- methods: backbone_only vs backbone_plus_sidecar_softshield_v2",
        "- LLM/progress critic role: safe shortlist sidecar only",
        "- full physics verification: enabled",
        "",
        "若 smoke_cap=true，本报告只能用于入口验证，不能作为正式 44 组 LLM 增益结论。",
    ]
    (output_dir / "runtime" / "runtime_check_report.md").write_text("\n".join(lines), encoding="utf-8")
    return manifest


def write_conditional_reports(output_dir: Path, sidecar_runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    interventions: List[Dict[str, Any]] = []
    for run in sidecar_runs:
        interventions.extend(add_intervention_labels(run.get("soft_intervention_rows", []), run))
    by_feeder = conditional_by_feeder(interventions)
    by_bucket = conditional_by_bucket(interventions)
    write_csv(output_dir / "conditional" / "conditional_gain_by_feeder.csv", by_feeder)
    write_csv(output_dir / "conditional" / "conditional_gain_by_bucket.csv", by_bucket)
    write_csv(output_dir / "conditional" / "sidecar_interventions.csv", interventions)
    summary = conditional_summary(interventions)
    lines = [
        "# 44 组 LLM sidecar conditional gain 报告",
        "",
        "本报告只统计 progress critic 在 safe shortlist 内真正介入/重排的样本。正的 conditional_*_improvement 表示 sidecar 介入后相对 backbone 局部候选更好。",
        "",
        f"- sidecar_activation_count: {summary.get('sidecar_activation_count')}",
        f"- full_physics_evaluated_activation_count: {summary.get('full_physics_evaluated_activation_count')}",
        f"- rerank_success_rate: {safe_float(summary.get('rerank_success_rate')):.4f}",
        f"- conditional_overload_improvement: {safe_float(summary.get('conditional_overload_improvement')):.4f}",
        f"- conditional_max_loading_improvement: {safe_float(summary.get('conditional_max_loading_improvement')):.4f}",
        f"- conditional_voltage_improvement: {safe_float(summary.get('conditional_voltage_improvement')):.4f}",
        f"- conditional_reward_improvement: {safe_float(summary.get('conditional_reward_improvement')):.4f}",
        "",
        "按 feeder 和 bucket 的细分见 CSV。",
    ]
    (output_dir / "conditional" / "conditional_gain_report.md").write_text("\n".join(lines), encoding="utf-8")
    return {**summary, "feeder_rows": by_feeder, "bucket_rows": by_bucket}


def write_hard_traces(output_dir: Path, sidecar_runs: Sequence[Dict[str, Any]]) -> None:
    for run in sidecar_runs:
        feeder = run.get("feeder_group") or run.get("system_name")
        rows = add_intervention_labels(run.get("soft_intervention_rows", []), run)
        if not rows:
            continue
        rows = sorted(rows, key=lambda row: (bool(row.get("accepted_by_mode")), bool(row.get("local_success")), safe_float(row.get("max_loading_improvement"))), reverse=True)
        path = output_dir / "hard_cases" / f"{slugify(str(feeder))}_trace.md"
        if path.exists():
            continue
        metrics = run.get("metrics", {})
        lines = [
            f"# {feeder} LLM sidecar trace",
            "",
            f"- case_id: {run.get('case_id')}",
            f"- seed: {run.get('seed')}",
            f"- activation_count: {safe_int(metrics.get('sidecar_activation_count'))}",
            f"- rerank_success_rate: {safe_float(metrics.get('rerank_success_rate')):.4f}",
            f"- fallback_rate: {safe_float(metrics.get('fallback_rate')):.4f}",
            "",
            "## interventions",
            "",
        ]
        for row in rows[:12]:
            lines.append(
                f"- task={row.get('task_id')}, from={row.get('original_candidate_id')} -> {row.get('reranked_candidate_id')}, "
                f"accepted={row.get('accepted_by_mode')}, success={row.get('local_success')}, "
                f"shortlist={row.get('shortlist_size')}, margin={safe_float(row.get('top_vs_backbone_margin')):.4f}, "
                f"confidence={safe_float(row.get('confidence')):.4f}, "
                f"d_overload={safe_float(row.get('overload_improvement')):.3f}, "
                f"d_loading={safe_float(row.get('max_loading_improvement')):.3f}, "
                f"d_voltage={safe_float(row.get('voltage_improvement')):.3f}, "
                f"d_reward={safe_float(row.get('reward_improvement')):.4f}"
            )
        path.write_text("\n".join(lines), encoding="utf-8")


def write_summary_report(
    output_dir: Path,
    *,
    manifest: Dict[str, Any],
    summary_rows: Sequence[Dict[str, Any]],
    paired_rows: Sequence[Dict[str, Any]],
    decisions: Sequence[Dict[str, Any]],
    conditional: Dict[str, Any],
) -> None:
    not_worse_count = sum(1 for row in decisions if bool(row.get("strict_safety_not_worse")))
    completed_feeders = len(decisions)
    safety_regressions = [
        row
        for row in decisions
        if safe_float(row.get("line_overloads_delta")) > SAFETY_EPS
        or safe_float(row.get("max_loading_delta")) > SAFETY_EPS
        or safe_float(row.get("voltage_delta")) > SAFETY_EPS
    ]
    activation_feeders = sum(1 for row in decisions if safe_float(row.get("activation_rate")) > 0)
    sidecar_activation_count = safe_int(conditional.get("sidecar_activation_count"))
    rerank_success_rate = safe_float(conditional.get("rerank_success_rate"))
    formal_allowed = bool(manifest.get("formal_validation")) and not bool(manifest.get("smoke_cap"))
    if not formal_allowed:
        decision = "SMOKE-ONLY"
    elif completed_feeders >= 36 and not_worse_count / max(completed_feeders, 1) >= 0.8 and not safety_regressions and sidecar_activation_count > 0:
        decision = "LLM-GAIN-SUPPORTED"
    elif completed_feeders >= 30 and sidecar_activation_count > 0 and not safety_regressions:
        decision = "PARTIAL-LLM-GAIN"
    else:
        decision = "INCOMPLETE-OR-NO-GAIN"
    payload = {
        "decision": decision,
        "formal_validation": manifest.get("formal_validation"),
        "smoke_cap": manifest.get("smoke_cap"),
        "selected_feeder_count": manifest.get("selected_feeder_count"),
        "completed_case_count": manifest.get("completed_case_count"),
        "completed_feeder_count": completed_feeders,
        "strict_safety_not_worse_feeder_count": not_worse_count,
        "safety_regression_count": len(safety_regressions),
        "activation_feeder_count": activation_feeders,
        "sidecar_activation_count": sidecar_activation_count,
        "rerank_success_rate": rerank_success_rate,
        "conditional_summary": {k: v for k, v in conditional.items() if not k.endswith("_rows")},
        "claim_boundary": "Converted/simplified feeder controlled validation only; not actual engineering validation.",
    }
    write_json(output_dir / "feeder44_llm_sidecar_gain_summary.json", payload)
    write_csv(output_dir / "planner" / "feeder_decisions.csv", list(decisions))
    lines = [
        "# 44 组 LLM sidecar 增益验证报告",
        "",
        f"## Decision: {decision}",
        "",
        "- 数据对象：converted/simplified feeder groups。",
        "- 这不是 actual engineering validation。",
        "- LLM/progress critic 只作为 safe shortlist 内 sidecar / process verifier。",
        "- full physics verification 是最终裁判。",
        "",
        "## Runtime",
        "",
        f"- formal_validation: {manifest.get('formal_validation')}",
        f"- smoke_cap: {manifest.get('smoke_cap')}",
        f"- selected_feeder_count: {manifest.get('selected_feeder_count')}",
        f"- completed_case_count: {manifest.get('completed_case_count')}",
        "",
        "## Overall Gain",
        "",
        f"- completed_feeder_count: {completed_feeders}",
        f"- strict_safety_not_worse_feeder_count: {not_worse_count}",
        f"- safety_regression_count: {len(safety_regressions)}",
        f"- activation_feeder_count: {activation_feeders}",
        f"- sidecar_activation_count: {sidecar_activation_count}",
        f"- rerank_success_rate: {rerank_success_rate:.4f}",
        f"- conditional_overload_improvement: {safe_float(conditional.get('conditional_overload_improvement')):.4f}",
        f"- conditional_max_loading_improvement: {safe_float(conditional.get('conditional_max_loading_improvement')):.4f}",
        f"- conditional_voltage_improvement: {safe_float(conditional.get('conditional_voltage_improvement')):.4f}",
        f"- conditional_reward_improvement: {safe_float(conditional.get('conditional_reward_improvement')):.4f}",
        "",
        "## Boundary",
        "",
        "若本报告为 SMOKE-ONLY，只能说明入口、LLM backend、safe-shortlist sidecar 和 full physics 链路可跑，不能作为正式 44 组 LLM 增益结论。",
    ]
    (output_dir / "feeder44_llm_sidecar_gain_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    for subdir in ["selection", "runtime", "planner", "conditional", "hard_cases", "runs", "snapshots"]:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)

    selected = discover_feeders(Path(args.converted_root))
    include = {str(name).strip() for name in (args.include_feeders or []) if str(name).strip()}
    if include:
        selected = [feeder for feeder in selected if feeder.name in include]
    if args.max_feeders and args.max_feeders > 0:
        selected = selected[: int(args.max_feeders)]
    smoke_cap = bool((include and len(selected) < TARGET_FEEDER_COUNT) or (args.max_feeders and args.max_feeders < TARGET_FEEDER_COUNT))
    formal_validation = not smoke_cap and len(selected) == TARGET_FEEDER_COUNT

    cases = build_feeder_cases(output_dir=output_dir, selected_feeders=selected, seeds=args.planner_seeds, candidate_policy=args.candidate_policy)
    write_selection_reports(output_dir, selected, cases)

    predictor = get_candidate_scorer("hybrid_lora_risk_aware", lora_model_path=str(Path(args.progress_ckpt).resolve()))
    active_manifest = build_active_module_manifest(
        method_name=SOFTSHIELD_METHOD,
        expected_critic="progress_critic_sidecar",
        expected_shield_profile="hard_backbone_plus_softshield_v2",
        actor_version="safety_backbone_plan_reuse",
        critic=predictor,
        shield=type("Feeder44SoftShield", (), {"profile": "hard_backbone_plus_softshield_v2", "VERSION": "softshield_v2"})(),
        metrics={},
        fallback_triggered=0,
        full_physics_enabled=True,
    )
    assert_runtime_modules_active(active_manifest, require_critic_backend=True)

    runs: List[Dict[str, Any]] = []
    status_rows: List[Dict[str, Any]] = []
    no_cache = output_dir / "no_cache"
    for index, case in enumerate(cases, start=1):
        started = time.perf_counter()
        complexity = safe_float(next((feeder.stats.get("complexity") for feeder in selected if feeder.name == case["feeder_group"]), 0.0))
        if safe_float(args.slow_complexity_threshold) > 0 and complexity > safe_float(args.slow_complexity_threshold):
            status_rows.append(
                feeder_status_row(
                    case,
                    "skipped",
                    completed=False,
                    failed=False,
                    skipped=True,
                    error=f"complexity={complexity} exceeds slow_complexity_threshold={args.slow_complexity_threshold}",
                    method_count=0,
                    runtime=0.0,
                )
            )
            continue
        try:
            print(f"[{index}/{len(cases)}] {case['case_id']} backbone_only", flush=True)
            append_method_progress(output_dir, case=case, method_name=BACKBONE_METHOD, status="started", runtime_seconds=0.0)
            m_start = time.perf_counter()
            backbone = build_backbone_run(
                case=case,
                output_dir=output_dir,
                old_ckpt=args.old_ckpt,
                search_mutation_steps=int(args.search_mutation_steps),
                activation_cache_dir=no_cache,
            )
            append_method_progress(output_dir, case=case, method_name=BACKBONE_METHOD, status="completed", runtime_seconds=time.perf_counter() - m_start)
            backbone["feeder_group"] = case["feeder_group"]
            backbone["feeder_group_category"] = case["feeder_group_category"]
            write_json(output_dir / "runs" / f"{case['case_id']}__{BACKBONE_METHOD}.json", backbone)
            print(f"[{index}/{len(cases)}] {case['case_id']} {SOFTSHIELD_METHOD}", flush=True)
            append_method_progress(output_dir, case=case, method_name=SOFTSHIELD_METHOD, status="started", runtime_seconds=0.0)
            m_start = time.perf_counter()
            sidecar = build_sidecar_run(
                case=case,
                backbone_run=backbone,
                predictor=predictor,
                output_dir=output_dir,
                activation_cache_dir=no_cache,
                confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
                margin_threshold=DEFAULT_MARGIN_THRESHOLD,
                safe_shortlist_k=int(args.safe_shortlist_k),
                max_candidate_pool=int(args.max_candidate_pool),
                max_activations_per_case=int(args.max_activations_per_case),
            )
            append_method_progress(output_dir, case=case, method_name=SOFTSHIELD_METHOD, status="completed", runtime_seconds=time.perf_counter() - m_start)
            sidecar["feeder_group"] = case["feeder_group"]
            sidecar["feeder_group_category"] = case["feeder_group_category"]
            write_json(output_dir / "runs" / f"{case['case_id']}__{SOFTSHIELD_METHOD}.json", sidecar)
            runs.extend([backbone, sidecar])
            status_rows.append(feeder_status_row(case, "completed", completed=True, failed=False, skipped=False, error="", method_count=2, runtime=time.perf_counter() - started))
        except BaseException as exc:
            append_method_progress(
                output_dir,
                case=case,
                method_name="case",
                status="failed",
                runtime_seconds=time.perf_counter() - started,
                error_message=f"{type(exc).__name__}: {exc}",
            )
            status_rows.append(
                feeder_status_row(
                    case,
                    "failed",
                    completed=False,
                    failed=True,
                    skipped=False,
                    error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=8)}",
                    method_count=0,
                    runtime=time.perf_counter() - started,
                )
            )
            continue

    manifest = write_runtime_reports(
        output_dir,
        args=args,
        selected=selected,
        cases=cases,
        status_rows=status_rows,
        smoke_cap=smoke_cap,
        formal_validation=formal_validation,
    )

    planner_rows = [planner_row(run) for run in runs]
    summary_rows = summarize_by_method_and_feeder(planner_rows)
    paired_rows = planner_paired_rows(planner_rows)
    write_csv(output_dir / "planner" / "planner_level_results.csv", planner_rows)
    write_csv(output_dir / "planner" / "feeder_group_results.csv", summary_rows)
    write_csv(output_dir / "planner" / "paired_seed_results.csv", paired_rows)

    sidecar_runs = [run for run in runs if run.get("method_name") == SOFTSHIELD_METHOD]
    write_csv(output_dir / "conditional" / "shortlist_stats.csv", collect_embedded_rows(sidecar_runs, "shortlist_stats"))
    write_csv(output_dir / "conditional" / "scorer_level_results.csv", collect_embedded_rows(sidecar_runs, "scorer_rows"))
    conditional = write_conditional_reports(output_dir, sidecar_runs)
    write_hard_traces(output_dir, sidecar_runs)
    decisions = feeder_decisions(summary_rows, paired_rows)
    write_summary_report(output_dir, manifest=manifest, summary_rows=summary_rows, paired_rows=paired_rows, decisions=decisions, conditional=conditional)
    print(output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
