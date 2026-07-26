#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Formal multi-seed feeder44 validation for the fixed applicability gate.

This runner is the next step after:

  1. feeder44_llm_sidecar_gain_formal_*:
     full-physics backbone_only vs softshield_v2 sidecar on seed 101.
  2. feeder44_gate_solidification_*:
     post-hoc fixed applicability gate derived from verified payloads.

It executes/reuses:
  - backbone_only
  - backbone_plus_sidecar_softshield_v2

and derives:
  - backbone_plus_sidecar_softshield_v2_fixed_applicability_gate

The derived gate result always selects between already full-physics-verified
backbone and sidecar runs, so the safety judge remains full physics.

Boundary:
  - converted/simplified feeder groups controlled validation only;
  - not actual engineering validation;
  - LLM/progress critic remains a safe-shortlist sidecar/process verifier;
  - calibrator remains SHADOW-ONLY.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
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
    compare_safety_first_rows,
    mean_metric,
    safe_float,
    safe_int,
    write_csv,
    write_json,
)
from benchmark.run_feeder44_gate_solidification import (  # noqa: E402
    BACKBONE_METHOD,
    GATED_METHOD,
    SOFTSHIELD_METHOD,
    build_gated_run,
    gate_decision,
)
from benchmark.run_feeder44_llm_sidecar_gain_validation import (  # noqa: E402
    append_method_progress,
    discover_feeders,
    planner_row as llm_gain_planner_row,
    write_selection_reports,
)
from benchmark.run_feeder5_sidecar_validation import (  # noqa: E402
    add_intervention_labels,
    build_feeder_cases,
    slugify,
)
from benchmark.run_method_effectiveness_benchmark import get_candidate_scorer  # noqa: E402
from benchmark.run_rolling_feeder44_validation import TARGET_FEEDER_COUNT  # noqa: E402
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
    parser = argparse.ArgumentParser(description="Run feeder44 fixed-gate multi-seed validation")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "reports" / f"feeder44_fixed_gate_multiseed_{timestamp}"))
    parser.add_argument("--converted-root", default=str(PROJECT_ROOT / "data" / "converted_feeder_groups"))
    parser.add_argument(
        "--source-cache-dir",
        action="append",
        default=[],
        help="Optional run-cache directory. Pass explicit cache roots; defaults to no external cache to avoid stale sidecar reuse.",
    )
    parser.add_argument("--old-ckpt", default=str(DEFAULT_OLD_CKPT))
    parser.add_argument("--progress-ckpt", default=str(DEFAULT_PROGRESS_CKPT))
    parser.add_argument("--planner-seeds", nargs="*", type=int, default=[101, 203, 307, 409, 503])
    parser.add_argument("--candidate-policy", default="expanded")
    parser.add_argument("--search-mutation-steps", type=int, default=2)
    parser.add_argument("--safe-shortlist-k", type=int, default=5)
    parser.add_argument("--max-candidate-pool", type=int, default=16)
    parser.add_argument("--max-activations-per-case", type=int, default=5)
    parser.add_argument("--max-feeders", type=int, default=0, help="Smoke cap. 0 means all discovered feeders.")
    parser.add_argument("--include-feeders", nargs="*", default=[], help="Targeted feeder subset; always smoke-only if <44.")
    parser.add_argument("--min-safety-gain-for-conditional", type=float, default=10.0)
    parser.add_argument("--min-rerank-success-for-tight", type=float, default=0.5)
    return parser.parse_args()


def load_json_optional(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return payload if isinstance(payload, dict) else None


def grouped(rows: Iterable[Dict[str, Any]], key: str) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        out[str(row.get(key, ""))].append(row)
    return dict(out)


def run_path(output_dir: Path, case_id: str, method: str) -> Path:
    return output_dir / "runs" / f"{case_id}__{method}.json"


def find_cached_run(output_dir: Path, source_dirs: Sequence[Path], case_id: str, method: str) -> Optional[Dict[str, Any]]:
    local = load_json_optional(run_path(output_dir, case_id, method))
    if local:
        local["_cache_source"] = str(run_path(output_dir, case_id, method))
        return local
    for source_dir in source_dirs:
        candidate = load_json_optional(source_dir / "runs" / f"{case_id}__{method}.json")
        if candidate:
            candidate["_cache_source"] = str(source_dir / "runs" / f"{case_id}__{method}.json")
            return candidate
    return None


def save_run(output_dir: Path, run: Dict[str, Any]) -> None:
    method = str(run.get("method_name"))
    case_id = str(run.get("case_id"))
    payload = dict(run)
    payload.pop("_cache_source", None)
    write_json(run_path(output_dir, case_id, method), payload)


def status_row(case: Dict[str, Any], status: str, methods_completed: Sequence[str], *, runtime: float, error: str = "") -> Dict[str, Any]:
    return {
        "feeder_group": case.get("feeder_group"),
        "case_id": case.get("case_id"),
        "seed": case.get("seed"),
        "status": status,
        "entered": status not in {"pending", "skipped"},
        "completed": status == "completed",
        "failed": status == "failed",
        "skipped": status == "skipped",
        "interrupted": status == "interrupted",
        "methods_completed": ";".join(methods_completed),
        "method_count": len(methods_completed),
        "runtime_seconds": runtime,
        "error_message": error,
    }


def planner_row(run: Dict[str, Any]) -> Dict[str, Any]:
    row = llm_gain_planner_row(run)
    metrics = run.get("metrics") or {}
    row.update(
        {
            "sidecar_enabled": bool(metrics.get("sidecar_enabled", run.get("method_name") == SOFTSHIELD_METHOD)),
            "applicability_gate_decision": metrics.get("applicability_gate_decision", ""),
            "gate_rule_triggered": metrics.get("gate_rule_triggered", ""),
            "risk_bucket": metrics.get("risk_bucket", ""),
            "applicability_class": metrics.get("applicability_class", ""),
        }
    )
    return row


def summarize_by_method_and_feeder(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for feeder, feeder_rows in sorted(grouped(rows, "feeder_group").items()):
        for method, method_rows in sorted(grouped(feeder_rows, "method_name").items()):
            out.append(
                {
                    "feeder_group": feeder,
                    "feeder_type": method_rows[0].get("feeder_group_category", method_rows[0].get("feeder_type", "")),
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
                    "feeder_type": side.get("feeder_group_category", side.get("feeder_type", "")),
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


def feeder_decisions(summary_rows: Sequence[Dict[str, Any]], method: str) -> List[Dict[str, Any]]:
    decisions: List[Dict[str, Any]] = []
    for feeder, items in sorted(grouped(summary_rows, "feeder_group").items()):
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
        decisions.append(
            {
                "method_name": method,
                "feeder_group": feeder,
                "feeder_type": side.get("feeder_type", ""),
                "run_count": side.get("runs", 0),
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
    return decisions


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


def conditional_summary(gated_runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    interventions: List[Dict[str, Any]] = []
    for run in gated_runs:
        if not bool((run.get("metrics") or {}).get("sidecar_enabled")):
            continue
        for row in add_intervention_labels(run.get("soft_intervention_rows", []), run):
            row["feeder_type"] = run.get("feeder_group_category", "")
            row["risk_bucket"] = (run.get("metrics") or {}).get("risk_bucket", "")
            row["applicability_class"] = (run.get("metrics") or {}).get("applicability_class", "")
            interventions.append(row)
    accepted = [row for row in interventions if bool(row.get("accepted_by_mode"))]
    successes = [row for row in accepted if bool(row.get("local_success"))]

    def agg(key: str) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for value, items in sorted(grouped(interventions, key).items()):
            acc = [row for row in items if bool(row.get("accepted_by_mode"))]
            suc = [row for row in acc if bool(row.get("local_success"))]
            rows.append(
                {
                    key: value,
                    "proposal_count": len(items),
                    "sidecar_activation_count": len(acc),
                    "rerank_success_count": len(suc),
                    "rerank_success_rate": len(suc) / max(len(acc), 1) if acc else 0.0,
                    "conditional_overload_improvement": mean_metric(acc, "overload_improvement"),
                    "conditional_max_loading_improvement": mean_metric(acc, "max_loading_improvement"),
                    "conditional_voltage_improvement": mean_metric(acc, "voltage_improvement"),
                    "conditional_reward_improvement": mean_metric(acc, "reward_improvement"),
                }
            )
        return rows

    return {
        "interventions": interventions,
        "sidecar_activation_count_after_gate": len(accepted),
        "rerank_success_count_after_gate": len(successes),
        "rerank_success_rate_after_gate": len(successes) / max(len(accepted), 1) if accepted else 0.0,
        "conditional_overload_improvement_after_gate": mean_metric(accepted, "overload_improvement"),
        "conditional_max_loading_improvement_after_gate": mean_metric(accepted, "max_loading_improvement"),
        "conditional_voltage_improvement_after_gate": mean_metric(accepted, "voltage_improvement"),
        "conditional_reward_improvement_after_gate": mean_metric(accepted, "reward_improvement"),
        "by_type": agg("feeder_type"),
        "by_bucket": agg("risk_bucket"),
        "by_applicability": agg("applicability_class"),
    }


def write_runtime(output_dir: Path, args: argparse.Namespace, selected_count: int, cases: Sequence[Dict[str, Any]], status_rows: Sequence[Dict[str, Any]], smoke_cap: bool, formal_validation: bool) -> Dict[str, Any]:
    completed = sum(1 for row in status_rows if row.get("status") == "completed")
    failed = sum(1 for row in status_rows if row.get("status") == "failed")
    skipped = sum(1 for row in status_rows if row.get("status") == "skipped")
    manifest = {
        "target_feeder_count": TARGET_FEEDER_COUNT,
        "selected_feeder_count": selected_count,
        "planner_seeds": args.planner_seeds,
        "case_count": len(cases),
        "completed_case_count": completed,
        "failed_case_count": failed,
        "skipped_case_count": skipped,
        "method_list": [BACKBONE_METHOD, SOFTSHIELD_METHOD, GATED_METHOD],
        "formal_validation": formal_validation,
        "smoke_cap": smoke_cap,
        "source_cache_dir": args.source_cache_dir,
        "llm_role": "safe_shortlist_sidecar_process_verifier",
        "calibrator_status": "SHADOW-ONLY",
        "full_physics_enabled": True,
        "not_actual_engineering_validation": True,
    }
    write_json(output_dir / "runtime" / "formal_validation_manifest.json", manifest)
    write_csv(output_dir / "runtime" / "case_status_registry.csv", list(status_rows))
    write_csv(output_dir / "runtime" / "failed_case_report.csv", [row for row in status_rows if row.get("status") != "completed"])
    lines = [
        "# Runtime Check Report",
        "",
        f"- formal_validation: {formal_validation}",
        f"- smoke_cap: {smoke_cap}",
        f"- selected_feeder_count: {selected_count}",
        f"- planner_seeds: {args.planner_seeds}",
        f"- case_count: {len(cases)}",
        f"- completed_case_count: {completed}",
        f"- failed_case_count: {failed}",
        f"- skipped_case_count: {skipped}",
        "- methods: backbone_only / backbone_plus_sidecar_softshield_v2 / fixed_applicability_gate",
        "- full physics verification: enabled for source backbone and sidecar payloads",
        "- converted/simplified feeder controlled validation only",
    ]
    (output_dir / "runtime" / "runtime_check_report.md").write_text("\n".join(lines), encoding="utf-8")
    return manifest


def write_reports(
    output_dir: Path,
    manifest: Dict[str, Any],
    summary_rows: Sequence[Dict[str, Any]],
    no_gate_decisions: Sequence[Dict[str, Any]],
    gated_decisions: Sequence[Dict[str, Any]],
    conditional: Dict[str, Any],
) -> None:
    no_gate_ok = sum(1 for row in no_gate_decisions if bool(row.get("safety_not_worse")))
    gate_ok = sum(1 for row in gated_decisions if bool(row.get("safety_not_worse")))
    gate_regressions = [
        row
        for row in gated_decisions
        if safe_float(row.get("line_overloads_delta")) > SAFETY_EPS
        or safe_float(row.get("max_loading_delta")) > SAFETY_EPS
        or safe_float(row.get("voltage_delta")) > SAFETY_EPS
    ]
    gate_wins = sum(safe_int(row.get("win")) for row in gated_decisions)
    gate_ties = sum(safe_int(row.get("tie")) for row in gated_decisions)
    gate_losses = sum(safe_int(row.get("loss")) for row in gated_decisions)
    no_gate_wins = sum(safe_int(row.get("win")) for row in no_gate_decisions)
    no_gate_ties = sum(safe_int(row.get("tie")) for row in no_gate_decisions)
    no_gate_losses = sum(safe_int(row.get("loss")) for row in no_gate_decisions)
    completed_feeders = len(gated_decisions)
    formal_allowed = bool(manifest.get("formal_validation")) and not bool(manifest.get("smoke_cap"))
    if not formal_allowed:
        decision = "SMOKE-ONLY"
    elif completed_feeders == TARGET_FEEDER_COUNT and gate_ok == completed_feeders and not gate_regressions:
        decision = "MULTISEED-FIXED-GATE-SUPPORTED"
    elif completed_feeders >= 36 and gate_ok / max(completed_feeders, 1) >= 0.8 and not gate_regressions:
        decision = "PARTIAL-MULTISEED-SUPPORTED"
    else:
        decision = "INCOMPLETE-OR-NEEDS-REPAIR"

    payload = {
        "decision": decision,
        "formal_validation": manifest.get("formal_validation"),
        "smoke_cap": manifest.get("smoke_cap"),
        "selected_feeder_count": manifest.get("selected_feeder_count"),
        "planner_seeds": manifest.get("planner_seeds"),
        "completed_case_count": manifest.get("completed_case_count"),
        "completed_feeder_count": completed_feeders,
        "no_gate_safety_not_worse_count": no_gate_ok,
        "gate_safety_not_worse_count": gate_ok,
        "gate_safety_regression_count": len(gate_regressions),
        "no_gate_wins": no_gate_wins,
        "no_gate_ties": no_gate_ties,
        "no_gate_losses": no_gate_losses,
        "gate_wins": gate_wins,
        "gate_ties": gate_ties,
        "gate_losses": gate_losses,
        "conditional_after_gate": {k: v for k, v in conditional.items() if k not in {"interventions", "by_type", "by_bucket", "by_applicability"}},
        "claim_boundary": "Converted/simplified feeder controlled validation only; not actual engineering validation.",
    }
    write_json(output_dir / "feeder44_fixed_gate_multiseed_summary.json", payload)
    lines = [
        "# 44 组 fixed applicability gate 多 seed 稳健性验证报告",
        "",
        f"## Decision: {decision}",
        "",
        "本报告比较 backbone_only、no-gate softshield_v2 sidecar 与 fixed applicability gate。",
        "LLM/progress critic 只作为 safe shortlist 内 sidecar，不是全局 planner。",
        "",
        "## Runtime",
        "",
        f"- formal_validation: {manifest.get('formal_validation')}",
        f"- smoke_cap: {manifest.get('smoke_cap')}",
        f"- selected_feeder_count: {manifest.get('selected_feeder_count')}",
        f"- planner_seeds: {manifest.get('planner_seeds')}",
        f"- completed_case_count: {manifest.get('completed_case_count')}",
        "",
        "## Result",
        "",
        "| method | safety_not_worse | wins | ties | losses |",
        "|---|---:|---:|---:|---:|",
        f"| no-gate softshield_v2 | {no_gate_ok}/{completed_feeders} | {no_gate_wins} | {no_gate_ties} | {no_gate_losses} |",
        f"| fixed applicability gate | {gate_ok}/{completed_feeders} | {gate_wins} | {gate_ties} | {gate_losses} |",
        "",
        f"- gate_safety_regression_count: {len(gate_regressions)}",
        f"- sidecar_activation_count_after_gate: {conditional.get('sidecar_activation_count_after_gate')}",
        f"- rerank_success_rate_after_gate: {safe_float(conditional.get('rerank_success_rate_after_gate')):.4f}",
        f"- conditional_overload_improvement_after_gate: {safe_float(conditional.get('conditional_overload_improvement_after_gate')):.4f}",
        f"- conditional_max_loading_improvement_after_gate: {safe_float(conditional.get('conditional_max_loading_improvement_after_gate')):.4f}",
        f"- conditional_voltage_improvement_after_gate: {safe_float(conditional.get('conditional_voltage_improvement_after_gate')):.4f}",
        f"- conditional_reward_improvement_after_gate: {safe_float(conditional.get('conditional_reward_improvement_after_gate')):.4f}",
        "",
        "## Boundary",
        "",
        "本轮仍是 converted/simplified feeder controlled validation，不是 actual engineering validation。",
    ]
    (output_dir / "feeder44_fixed_gate_multiseed_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_hard_traces(output_dir: Path, gated_runs: Sequence[Dict[str, Any]], paired: Sequence[Dict[str, Any]]) -> None:
    interesting = sorted(
        [row for row in paired if row.get("candidate_method") == GATED_METHOD],
        key=lambda row: safe_float(row.get("line_overloads_delta")) + safe_float(row.get("max_line_loading_delta")) + safe_float(row.get("voltage_violations_delta")),
    )[:20]
    by_case = {str(run.get("case_id")): run for run in gated_runs}
    for row in interesting:
        run = by_case.get(str(row.get("case_id")))
        if not run:
            continue
        metrics = run.get("metrics") or {}
        interventions = add_intervention_labels(run.get("soft_intervention_rows", []), run) if bool(metrics.get("sidecar_enabled")) else []
        lines = [
            f"# {row.get('case_id')} fixed-gate trace",
            "",
            f"- feeder_group: {row.get('feeder_group')}",
            f"- feeder_type: {row.get('feeder_type')}",
            f"- seed: {row.get('seed')}",
            f"- sidecar_enabled: {metrics.get('sidecar_enabled')}",
            f"- gate_rule_triggered: {metrics.get('gate_rule_triggered')}",
            f"- reward_delta_vs_backbone: {safe_float(row.get('reward_delta')):.4f}",
            f"- line_overloads_delta_vs_backbone: {safe_float(row.get('line_overloads_delta')):.4f}",
            f"- max_loading_delta_vs_backbone: {safe_float(row.get('max_line_loading_delta')):.4f}",
            f"- voltage_delta_vs_backbone: {safe_float(row.get('voltage_violations_delta')):.4f}",
            "",
            "## kept interventions",
            "",
        ]
        if not interventions:
            lines.append("Gate disabled sidecar for this case.")
        for item in interventions[:12]:
            lines.append(
                f"- task={item.get('task_id')}, accepted={item.get('accepted_by_mode')}, success={item.get('local_success')}, "
                f"overload_improvement={safe_float(item.get('overload_improvement')):.3f}, "
                f"max_loading_improvement={safe_float(item.get('max_loading_improvement')):.3f}, "
                f"voltage_improvement={safe_float(item.get('voltage_improvement')):.3f}, "
                f"reward_improvement={safe_float(item.get('reward_improvement')):.4f}"
            )
        (output_dir / "hard_cases" / f"{slugify(str(row.get('case_id')))}_trace.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    for sub in ["selection", "runtime", "planner", "conditional", "hard_cases", "runs", "snapshots"]:
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    source_dirs = [Path(item) for item in args.source_cache_dir or []]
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
        shield=type("Feeder44FixedGateSoftShield", (), {"profile": "hard_backbone_plus_softshield_v2", "VERSION": "softshield_v2"})(),
        metrics={},
        fallback_triggered=0,
        full_physics_enabled=True,
    )
    assert_runtime_modules_active(active_manifest, require_critic_backend=True)

    no_cache = output_dir / "no_cache"
    runs: List[Dict[str, Any]] = []
    gated_runs: List[Dict[str, Any]] = []
    status_rows: List[Dict[str, Any]] = []

    for idx, case in enumerate(cases, start=1):
        case_id = str(case["case_id"])
        started = time.perf_counter()
        methods_completed: List[str] = []
        try:
            backbone = find_cached_run(output_dir, source_dirs, case_id, BACKBONE_METHOD)
            if backbone is None:
                print(f"[{idx}/{len(cases)}] {case_id} {BACKBONE_METHOD}", flush=True)
                append_method_progress(output_dir, case=case, method_name=BACKBONE_METHOD, status="started", runtime_seconds=0.0)
                m_started = time.perf_counter()
                backbone = build_backbone_run(
                    case=case,
                    output_dir=output_dir,
                    old_ckpt=args.old_ckpt,
                    search_mutation_steps=int(args.search_mutation_steps),
                    activation_cache_dir=no_cache,
                )
                append_method_progress(output_dir, case=case, method_name=BACKBONE_METHOD, status="completed", runtime_seconds=time.perf_counter() - m_started)
                save_run(output_dir, backbone)
            else:
                append_method_progress(output_dir, case=case, method_name=BACKBONE_METHOD, status="cached", runtime_seconds=0.0, error_message=str(backbone.get("_cache_source", "")))
                save_run(output_dir, backbone)
            backbone["feeder_group"] = case["feeder_group"]
            backbone["feeder_group_category"] = case["feeder_group_category"]
            methods_completed.append(BACKBONE_METHOD)

            sidecar = find_cached_run(output_dir, source_dirs, case_id, SOFTSHIELD_METHOD)
            if sidecar is None:
                print(f"[{idx}/{len(cases)}] {case_id} {SOFTSHIELD_METHOD}", flush=True)
                append_method_progress(output_dir, case=case, method_name=SOFTSHIELD_METHOD, status="started", runtime_seconds=0.0)
                m_started = time.perf_counter()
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
                append_method_progress(output_dir, case=case, method_name=SOFTSHIELD_METHOD, status="completed", runtime_seconds=time.perf_counter() - m_started)
                save_run(output_dir, sidecar)
            else:
                append_method_progress(output_dir, case=case, method_name=SOFTSHIELD_METHOD, status="cached", runtime_seconds=0.0, error_message=str(sidecar.get("_cache_source", "")))
                save_run(output_dir, sidecar)
            sidecar["feeder_group"] = case["feeder_group"]
            sidecar["feeder_group_category"] = case["feeder_group_category"]
            methods_completed.append(SOFTSHIELD_METHOD)

            gate = gate_decision(
                backbone,
                sidecar,
                min_safety_gain_for_conditional=args.min_safety_gain_for_conditional,
                min_rerank_success_for_tight=args.min_rerank_success_for_tight,
            )
            gated = build_gated_run(backbone, sidecar, gate)
            save_run(output_dir, gated)
            methods_completed.append(GATED_METHOD)
            runs.extend([backbone, sidecar, gated])
            gated_runs.append(gated)
            status_rows.append(status_row(case, "completed", methods_completed, runtime=time.perf_counter() - started))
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
                status_row(
                    case,
                    "failed",
                    methods_completed,
                    runtime=time.perf_counter() - started,
                    error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=8)}",
                )
            )
            continue

    manifest = write_runtime(output_dir, args, len(selected), cases, status_rows, smoke_cap, formal_validation)

    planner_rows = [planner_row(run) for run in runs]
    summary_rows = summarize_by_method_and_feeder(planner_rows)
    paired = paired_rows(planner_rows)
    no_gate_decisions = feeder_decisions(summary_rows, SOFTSHIELD_METHOD)
    gated_decisions = feeder_decisions(summary_rows, GATED_METHOD)
    conditional = conditional_summary(gated_runs)

    write_csv(output_dir / "planner" / "planner_level_results.csv", planner_rows)
    write_csv(output_dir / "planner" / "feeder_group_results.csv", summary_rows)
    write_csv(output_dir / "planner" / "paired_seed_results.csv", paired)
    write_csv(output_dir / "planner" / "no_gate_feeder_decisions.csv", no_gate_decisions)
    write_csv(output_dir / "planner" / "fixed_gate_feeder_decisions.csv", gated_decisions)
    write_csv(output_dir / "planner" / "no_gate_feeder_type_summary.csv", type_summary(no_gate_decisions))
    write_csv(output_dir / "planner" / "fixed_gate_feeder_type_summary.csv", type_summary(gated_decisions))
    write_csv(output_dir / "conditional" / "sidecar_interventions_after_gate.csv", conditional["interventions"])
    write_csv(output_dir / "conditional" / "conditional_gain_by_feeder_type.csv", conditional["by_type"])
    write_csv(output_dir / "conditional" / "conditional_gain_by_bucket.csv", conditional["by_bucket"])
    write_csv(output_dir / "conditional" / "conditional_gain_by_applicability.csv", conditional["by_applicability"])
    write_reports(output_dir, manifest, summary_rows, no_gate_decisions, gated_decisions, conditional)
    write_hard_traces(output_dir, gated_runs, paired)
    print(output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
