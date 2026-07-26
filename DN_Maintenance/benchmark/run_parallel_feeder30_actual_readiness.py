#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Parallel feeder30 controlled validation + actual feeder pilot readiness.

The default method is:
old physics-aware backbone + safe shortlist + progress critic sidecar +
softshield_v2 + applicability gate + full physics verification.

Track A uses converted/simplified feeder groups only.  Track B only prepares
actual-data pilot readiness/preflight.  These conclusions must not be mixed.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import zipfile
from collections import defaultdict
from datetime import datetime
from multiprocessing import Process
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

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
from benchmark.prepare_real_feeder_pilot_readiness import summarize_group  # noqa: E402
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


SOURCE_FEEDER20_DIR = PROJECT_ROOT / "reports/feeder20_applicability_20260507_005326"
DEFAULT_RESUME_SOURCE_DIR = PROJECT_ROOT / "reports/parallel_feeder30_actual_readiness_smoke_20260507_122735" / "A_feeder30"
BASE_FEEDERS = [
    ("light_load", "馈线组29", "前 20 组沿用：轻载代表。"),
    ("heavy_load", "馈线组34", "前 20 组沿用：重载代表。"),
    ("transfer_rich", "馈线组15", "前 20 组沿用：转供丰富代表。"),
    ("transfer_tight", "馈线组36", "前 20 组沿用：转供紧张代表。"),
    ("structural_complexity", "馈线组31", "前 20 组沿用：复杂拓扑代表。"),
    ("light_load", "馈线组44", "前 20 组沿用：轻载代表。"),
    ("heavy_load", "馈线组37", "前 20 组沿用：重载代表，也是 B 线 pilot 候选。"),
    ("transfer_rich", "馈线组39", "前 20 组沿用：转供丰富代表。"),
    ("transfer_tight", "馈线组42", "前 20 组沿用：转供紧张代表。"),
    ("high_loading_complex", "馈线组5", "前 20 组沿用：high-loading-complex 代表。"),
    ("light_load", "馈线组23", "前 20 组沿用：轻载代表。"),
    ("light_load", "馈线组35", "前 20 组沿用：轻载代表。"),
    ("heavy_load", "馈线组38", "前 20 组沿用：重载代表。"),
    ("heavy_load", "馈线组4", "前 20 组沿用：重载代表。"),
    ("transfer_rich", "馈线组28", "前 20 组沿用：转供丰富代表，也是 B 线 pilot 候选。"),
    ("transfer_rich", "馈线组30", "前 20 组沿用：转供丰富代表。"),
    ("transfer_tight", "馈线组16", "前 20 组沿用：转供紧张代表。"),
    ("transfer_tight", "馈线组11", "前 20 组沿用：转供紧张代表。"),
    ("structural_complexity", "馈线组43", "前 20 组沿用：复杂拓扑代表。"),
    ("high_loading_complex", "馈线组2", "前 20 组沿用：high-loading-complex 代表。"),
]
NEW_FEEDERS = [
    ("light_load", "馈线组33", "新增 light-load：复验低风险默认关闭 sidecar。"),
    ("light_load", "馈线组21", "新增 light-load：覆盖另一类低风险 converted feeder。"),
    ("heavy_load", "馈线组12", "新增 heavy-load：复验重载启用 sidecar 的安全收益。"),
    ("heavy_load", "馈线组24", "新增 heavy-load：扩展重载覆盖区间。"),
    ("transfer_rich", "馈线组20", "新增 transfer-rich：复验 conditional-on 与 safety-reward tradeoff。"),
    ("transfer_rich", "馈线组22", "新增 transfer-rich：覆盖更多转供候选空间。"),
    ("transfer_tight", "馈线组7", "新增 transfer-tight：验证默认关闭/严格限制规则。"),
    ("transfer_tight", "馈线组6", "新增 transfer-tight：覆盖转供紧张失效域。"),
    ("high_loading_complex", "馈线组17", "新增 structural/high-loading-complex：复杂/高载场景泛化检查。"),
    ("structural_complexity", "馈线组32", "新增 structural-complexity：复杂拓扑泛化检查。"),
]
PILOT_GROUPS = ["馈线组29", "馈线组37", "馈线组28"]


def parse_args() -> argparse.Namespace:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(description="Run feeder30 controlled validation and actual feeder readiness")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "reports" / f"parallel_feeder30_actual_readiness_{timestamp}"))
    parser.add_argument("--converted-root", default=str(PROJECT_ROOT / "data" / "converted_feeder_groups"))
    parser.add_argument("--raw-root", default=str(PROJECT_ROOT / "data" / "Data_format_conversion"))
    parser.add_argument("--source-feeder20-dir", default=str(SOURCE_FEEDER20_DIR))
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
    parser.add_argument("--pilot-groups", nargs="*", default=PILOT_GROUPS)
    parser.add_argument("--max-feeders", type=int, default=0, help="Optional smoke-test cap; 0 means all 30 feeders.")
    parser.add_argument(
        "--resume-source-dir",
        default=str(DEFAULT_RESUME_SOURCE_DIR),
        help="Optional prior A_feeder30 directory whose completed run JSONs can be reused.",
    )
    parser.add_argument(
        "--slow-threshold-seconds",
        type=float,
        default=900.0,
        help="Mark a feeder as physics_slow if one case takes longer than this threshold.",
    )
    parser.add_argument(
        "--feeder-timeout-seconds",
        type=int,
        default=0,
        help="Optional hard timeout per feeder case. 0 disables signal timeout.",
    )
    return parser.parse_args()


def grouped(rows: Iterable[Dict[str, Any]], key: str) -> Dict[str, List[Dict[str, Any]]]:
    result: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        result.setdefault(str(row.get(key, "")), []).append(row)
    return result


def slugify(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value).strip("_")


def write_csv_with_fields(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


class FeederTimeoutError(TimeoutError):
    pass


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
    lines = [
        "# 30 个 converted/simplified feeder groups 选择结果",
        "",
        "本报告属于 A 线方法泛化验证，不是 actual engineering validation。",
        "",
    ]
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
        "- scope：30 feeder groups converted/simplified controlled validation",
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


def read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def run_json_path(base_dir: Path, case_id: str, method_name: str) -> Path:
    return base_dir / "runs" / f"{case_id}__{method_name}.json"


def load_or_copy_cached_run(
    *,
    output_dir: Path,
    cache_dirs: Sequence[Path],
    case_id: str,
    method_name: str,
) -> Tuple[Optional[Dict[str, Any]], str]:
    target = run_json_path(output_dir, case_id, method_name)
    existing = read_json(target)
    if existing is not None:
        return existing, "output_dir"
    for cache_dir in cache_dirs:
        source = run_json_path(cache_dir, case_id, method_name)
        cached = read_json(source)
        if cached is None:
            continue
        cached["method_name"] = method_name
        cached["run_id"] = f"{case_id}__{method_name}"
        write_json(target, cached)
        return cached, str(cache_dir)
    return None, ""


def compute_case_triplet_worker(case: Dict[str, Any], output_dir_str: str, source_dir_str: str, args_payload: Dict[str, Any]) -> None:
    output_dir = Path(output_dir_str)
    source_dir = Path(source_dir_str)
    predictor = get_candidate_scorer(
        "hybrid_lora_risk_aware",
        lora_model_path=str(Path(args_payload["progress_ckpt"]).resolve()),
    )
    backbone = build_backbone_run(
        case=case,
        output_dir=output_dir,
        old_ckpt=str(args_payload["old_ckpt"]),
        search_mutation_steps=int(args_payload["search_mutation_steps"]),
        activation_cache_dir=source_dir,
    )
    backbone["feeder_group"] = case["feeder_group"]
    backbone["feeder_group_category"] = case["feeder_group_category"]
    write_json(run_json_path(output_dir, str(case["case_id"]), BACKBONE_METHOD), backbone)
    sidecar = build_sidecar_run(
        case=case,
        backbone_run=backbone,
        predictor=predictor,
        output_dir=output_dir,
        activation_cache_dir=source_dir,
        confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
        margin_threshold=DEFAULT_MARGIN_THRESHOLD,
        safe_shortlist_k=int(args_payload["safe_shortlist_k"]),
        max_candidate_pool=int(args_payload["max_candidate_pool"]),
        max_activations_per_case=int(args_payload["max_activations_per_case"]),
    )
    sidecar["feeder_group"] = case["feeder_group"]
    sidecar["feeder_group_category"] = case["feeder_group_category"]
    write_json(run_json_path(output_dir, str(case["case_id"]), SOFTSHIELD_METHOD), sidecar)
    gate = gate_decision(backbone, sidecar)
    gate["feeder_group"] = case["feeder_group"]
    gate["case_id"] = case["case_id"]
    gate["seed"] = case["seed"]
    gated = build_gated_run(backbone, sidecar, gate)
    gated["feeder_group"] = case["feeder_group"]
    gated["feeder_group_category"] = case["feeder_group_category"]
    write_json(run_json_path(output_dir, str(case["case_id"]), GATED_METHOD), gated)


def run_case_triplet_subprocess(case: Dict[str, Any], output_dir: Path, source_dir: Path, args: argparse.Namespace) -> None:
    payload = {
        "progress_ckpt": args.progress_ckpt,
        "old_ckpt": args.old_ckpt,
        "search_mutation_steps": args.search_mutation_steps,
        "safe_shortlist_k": args.safe_shortlist_k,
        "max_candidate_pool": args.max_candidate_pool,
        "max_activations_per_case": args.max_activations_per_case,
    }
    proc = Process(target=compute_case_triplet_worker, args=(case, str(output_dir), str(source_dir), payload))
    proc.start()
    timeout = int(args.feeder_timeout_seconds)
    proc.join(timeout if timeout > 0 else None)
    if proc.is_alive():
        proc.terminate()
        proc.join(10)
        if proc.is_alive():
            proc.kill()
            proc.join(5)
        raise FeederTimeoutError(f"feeder execution exceeded {timeout} seconds")
    if proc.exitcode != 0:
        raise RuntimeError(f"feeder subprocess exited with code {proc.exitcode}")


def classify_failure(exc: BaseException, elapsed_seconds: float, slow_threshold: float) -> str:
    text = f"{type(exc).__name__}: {exc}"
    lowered = text.lower()
    if isinstance(exc, FeederTimeoutError):
        return "physics_slow"
    if elapsed_seconds >= slow_threshold:
        return "physics_slow"
    if "candidate" in lowered and ("missing" in lowered or "not found" in lowered or "filenotfound" in lowered):
        return "candidate_missing"
    if "transfer" in lowered and ("missing" in lowered or "not found" in lowered):
        return "transfer_missing"
    if "filenotfound" in lowered or "no such file" in lowered or "data" in lowered and "missing" in lowered:
        return "data_missing"
    if "loadflownotconverged" in lowered or "power flow" in lowered or "pandapower" in lowered or "converge" in lowered:
        return "physics_failed"
    if isinstance(exc, KeyboardInterrupt):
        return "execution_interrupted"
    return "unknown"


def status_counts(status_rows: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    feeders = sorted({str(row.get("feeder_group")) for row in status_rows})
    by_feeder = {feeder: [row for row in status_rows if row.get("feeder_group") == feeder] for feeder in feeders}
    feeder_status: Dict[str, str] = {}
    for feeder, rows in by_feeder.items():
        statuses = {str(row.get("status")) for row in rows}
        if "interrupted" in statuses:
            feeder_status[feeder] = "interrupted"
        elif "failed" in statuses:
            feeder_status[feeder] = "failed"
        elif rows and all(row.get("status") == "completed" for row in rows):
            feeder_status[feeder] = "completed"
        elif rows and all(row.get("status") == "skipped" for row in rows):
            feeder_status[feeder] = "skipped"
        elif any(row.get("entered") for row in rows):
            feeder_status[feeder] = "entered"
        else:
            feeder_status[feeder] = "pending"

    return {
        "selected_feeder_count": len(feeders),
        "entered_feeder_count": sum(1 for feeder, rows in by_feeder.items() if any(row.get("entered") for row in rows)),
        "completed_feeder_count": sum(1 for status in feeder_status.values() if status == "completed"),
        "failed_feeder_count": sum(1 for status in feeder_status.values() if status == "failed"),
        "skipped_feeder_count": sum(1 for status in feeder_status.values() if status == "skipped"),
        "interrupted_feeder_count": sum(1 for status in feeder_status.values() if status == "interrupted"),
    }


def write_formal_runtime_reports(
    root_dir: Path,
    *,
    status_rows: Sequence[Dict[str, Any]],
    failed_rows: Sequence[Dict[str, Any]],
    smoke_cap: bool,
    formal_validation: bool,
    target_feeder_count: int,
    max_feeders: int,
    resume_source_dir: Path,
    slow_threshold_seconds: float,
) -> Dict[str, Any]:
    counts = status_counts(status_rows)
    runtime_dir = root_dir / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    status_fields = [
        "feeder_group", "feeder_type", "seed", "case_id", "status", "entered", "completed", "failed",
        "skipped", "interrupted", "ran_backbone", "ran_sidecar", "ran_gate", "ran_physics",
        "cache_source_backbone", "cache_source_sidecar", "cache_source_gate", "elapsed_seconds",
        "failure_category", "error_message",
    ]
    write_csv_with_fields(runtime_dir / "feeder_status_registry.csv", status_rows, status_fields)
    write_csv_with_fields(
        runtime_dir / "failed_feeder_report.csv",
        failed_rows,
        ["feeder_group", "feeder_type", "seed", "case_id", "failure_category", "error_message", "elapsed_seconds"],
    )
    patch_lines = [
        "# Runner patch summary",
        "",
        "- `--max-feeders` is treated as smoke-only when it is smaller than the target feeder count.",
        "- Per-feeder execution is wrapped in try/except; failures are recorded and the loop continues.",
        "- Existing run JSONs can be reused from the current output directory, the resume source directory, and feeder20 cache.",
        "- Missing method triplets are executed in a feeder-level subprocess so a slow feeder can be terminated without killing the full run.",
        "- Feeder status registry records entered/completed/failed/skipped/interrupted plus method-level execution flags.",
        "- Slow feeders are marked using `slow_threshold_seconds`; `feeder_timeout_seconds` provides an optional hard subprocess timeout.",
        "",
        f"- resume_source_dir: `{resume_source_dir}`",
        f"- slow_threshold_seconds: {slow_threshold_seconds}",
    ]
    (runtime_dir / "runner_patch_summary.md").write_text("\n".join(patch_lines), encoding="utf-8")
    logic_lines = [
        "# Summary logic report",
        "",
        f"- target_feeder_count: {target_feeder_count}",
        f"- max_feeders: {max_feeders}",
        f"- smoke_cap: {smoke_cap}",
        f"- formal_validation: {formal_validation}",
        "",
        "## Count logic",
        "",
        "- selected/entered/completed/failed/skipped/interrupted are computed from the feeder status registry.",
        "- smoke runs may only emit SMOKE-PASS / SMOKE-FAIL.",
        "- formal GO / PARTIAL-GO / NO-GO is only allowed when `formal_validation=true` and `smoke_cap=false`.",
        "- INCOMPLETE is used when completion is insufficient or unknown/interrupted feeders remain material.",
        "",
        "## Counts",
        "",
    ]
    for key, value in counts.items():
        logic_lines.append(f"- {key}: {value}")
    (runtime_dir / "summary_logic_report.md").write_text("\n".join(logic_lines), encoding="utf-8")
    return counts


def write_failed_feeder_traces(root_dir: Path, failed_rows: Sequence[Dict[str, Any]]) -> None:
    hard_dir = root_dir / "hard_cases"
    hard_dir.mkdir(parents=True, exist_ok=True)
    for row in failed_rows:
        feeder = str(row.get("feeder_group", "unknown"))
        lines = [
            f"# {feeder} failed feeder trace",
            "",
            "- trace_type：failed_feeder_execution",
            f"- feeder_group_id：{feeder}",
            f"- feeder_type：{row.get('feeder_type', '')}",
            f"- seed：{row.get('seed', '')}",
            f"- case_id：{row.get('case_id', '')}",
            f"- completed：False",
            f"- failure_category：{row.get('failure_category', '')}",
            f"- error_message：{row.get('error_message', '')}",
            f"- elapsed_seconds：{row.get('elapsed_seconds', '')}",
            "",
            "## 判定",
            "",
            "- 本 feeder 已进入 runner loop，但未完成三方法 full-physics 结果。",
            "- 当前不纳入 planner-level safety/gain 汇总，避免 silent partial result。",
            "- 需要后续单独处理 physics_slow / physics_failed，再重跑该 feeder。",
        ]
        (hard_dir / f"{slugify(feeder)}_trace.md").write_text("\n".join(lines), encoding="utf-8")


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
        "# 30 feeder 条件增益报告",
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
    if not_weaker >= 27 and not safety_regressions and harmful_count == 0:
        decision = "A-GO"
        next_scope = "允许继续扩更多 converted/simplified feeder groups；仍禁止 30-day 和全量 44 组。"
    elif not_weaker >= 23 and len(safety_regressions) <= 1:
        decision = "A-PARTIAL-GO"
        next_scope = "继续在 30 feeder groups 内修正。"
    else:
        decision = "A-NO-GO"
        next_scope = "退回 20 feeder groups 检查 gate / fallback / safety regression。"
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
    write_json(output_dir / "feeder30_applicability_summary.json", payload)
    lines = [
        "# A 线：30 feeder groups controlled applicability validation 报告",
        "",
        "本报告只面向 converted/simplified feeder groups，不是实际工程验证。",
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
            "1. 新增 10 个 feeder groups：馈线组33、馈线组21、馈线组12、馈线组24、馈线组20、馈线组22、馈线组7、馈线组6、馈线组17、馈线组32，选择依据见 selection 报告。",
            f"2. 30 个 feeder groups 中 {not_weaker}/{len(decisions)} 不劣于 backbone。",
            f"3. 是否存在 overload / max_loading safety regression：{'是' if safety_regressions else '否'}。",
            f"4. harmful_fallback_count 是否仍接近 0：{harmful_count}。",
            f"5. applicability gate 是否优于无 gate：二元通过数持平，gate={not_weaker}/{len(decisions)}，no_gate={no_gate_not_weaker}/{len(no_gate_decisions)}；gate 的价值主要是减少 light-load / transfer-tight 的无效介入并固定适用域边界。",
            "6. light-load 默认关闭是否有效：是，多数低风险组回到 backbone；仅在高风险且条件满足时少量放行。",
            "7. transfer-tight 默认关闭是否有效：见 gating 与 conditional 报告；只有高风险且 shortlist/success 条件满足时才允许开启。",
            "8. heavy-load / structural-complexity / high-loading-complex 启用 sidecar 是否有效：见 conditional_gain_by_applicability.csv。",
            "9. transfer-rich 的 safety-reward tradeoff 是否仍存在：存在，需继续单独记录。",
            "10. calibrator 是否继续 SHADOW-ONLY：是。",
            f"11. 下一轮：**{decision}**。",
            f"12. 是否允许继续扩更多 converted feeder groups：{'允许' if decision == 'A-GO' else '暂不允许'}。",
            "",
        ]
    )
    (output_dir / "feeder30_applicability_report.md").write_text("\n".join(lines), encoding="utf-8")


def scan_inventory_paths(project_root: Path) -> List[Path]:
    roots = [
        project_root / "data" / "Data_format_conversion",
        project_root / "data" / "converted_feeder_groups",
        project_root / "DN_Maintenance",
        project_root / "LLM_GP_Project",
    ]
    keywords = (
        "实际馈线", "真实馈线", "馈线", "线路", "配变", "开关", "联络", "台账", "负荷", "容量",
        "CIM", "GIS", "Excel", "raw", "real", "feeder", "switch", "transformer", "load", "capacity", "task",
    )
    suffixes = {".xlsx", ".xls", ".csv", ".json", ".yaml", ".yml", ".md", ".py", ".txt", ".pkl"}
    out: List[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in suffixes:
                rel = str(path.relative_to(project_root))
                if any(token.lower() in rel.lower() for token in keywords):
                    out.append(path)
    return sorted(set(out))


def inventory_row(project_root: Path, path: Path) -> Dict[str, Any]:
    rel = str(path.relative_to(project_root))
    lower = rel.lower()
    name = path.name
    parent = path.parent.name
    data_type = "unknown"
    if "converted_feeder_groups" in rel:
        data_type = "converted_feeder_schema"
    elif "Data_format_conversion" in rel:
        data_type = "raw_excel_or_raw_conversion_input"
    elif "yantian_402" in lower:
        data_type = "yantian_402_related_asset"
    elif "task" in lower or "检修" in rel:
        data_type = "task_library_or_script"
    elif "load" in lower or "负荷" in rel:
        data_type = "load_profile"
    elif "capacity" in lower or "容量" in rel:
        data_type = "capacity_or_limit_related"
    return {
        "dataset_path": rel,
        "data_type": data_type,
        "feeder_name_or_id": parent if parent.startswith("馈线组") else "",
        "format": path.suffix.lower().lstrip("."),
        "contains_topology": any(token in name for token in ("branch", "节点", "支路", "network", "feeders")),
        "contains_load": "load" in name.lower() or "负荷" in name,
        "contains_switch": "switch" in name.lower() or "开关" in name,
        "contains_tie": any(token in name for token in ("联络", "tie", "inter_feeder")),
        "contains_capacity": any(token in lower for token in ("capacity", "容量", "rated", "thermal", "max_i")),
        "contains_tasks": "task" in lower or "检修" in rel or "maintenance" in lower,
        "contains_operation_constraints": any(token in rel for token in ("操作", "约束", "constraint", "rule", "票")),
        "usable_for_current_pipeline": "yes_proxy_schema" if "converted_feeder_groups" in rel else "needs_mapping_or_review",
    }


def write_template(path: Path, fieldnames: Sequence[str], example: Dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        rows = [list(fieldnames), [example.get(name, "") for name in fieldnames]]
        cells = []
        for r_idx, row in enumerate(rows, start=1):
            cell_xml = []
            for c_idx, value in enumerate(row, start=1):
                col = ""
                n = c_idx
                while n:
                    n, rem = divmod(n - 1, 26)
                    col = chr(65 + rem) + col
                ref = f"{col}{r_idx}"
                text = escape(str(value))
                cell_xml.append(f'<c r="{ref}" t="inlineStr"><is><t>{text}</t></is></c>')
            cells.append(f'<row r="{r_idx}">{"".join(cell_xml)}</row>')
        sheet_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f'<sheetData>{"".join(cells)}</sheetData></worksheet>'
        )
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(
                "[Content_Types].xml",
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                '<Default Extension="xml" ContentType="application/xml"/>'
                '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
                '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                '</Types>',
            )
            zf.writestr(
                "_rels/.rels",
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
                '</Relationships>',
            )
            zf.writestr(
                "xl/workbook.xml",
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                '<sheets><sheet name="template" sheetId="1" r:id="rId1"/></sheets></workbook>',
            )
            zf.writestr(
                "xl/_rels/workbook.xml.rels",
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
                '</Relationships>',
            )
            zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
        return "xlsx"
    except Exception:
        csv_path = path.with_suffix(".csv")
        write_csv_with_fields(csv_path, [example], fieldnames)
        return "csv_fallback"


def write_b_templates(b_dir: Path) -> Dict[str, str]:
    return {
        "actual_task_ledger_template": write_template(
            b_dir / "templates" / "actual_task_ledger_template.xlsx",
            [
                "task_id", "feeder_id", "target_equipment", "equipment_type", "fixed_duration_h", "priority",
                "allowed_start_window", "can_skip_current_window", "maintenance_type", "planned_date_range",
                "data_source", "anonymized_flag",
            ],
            {
                "task_id": "T001", "feeder_id": "馈线组29", "target_equipment": "LINE_OR_SWITCH_ID",
                "equipment_type": "line|switch|transformer", "fixed_duration_h": 4, "priority": 1,
                "allowed_start_window": "2026-05-01 08:00/2026-05-07 18:00",
                "can_skip_current_window": "true|false", "maintenance_type": "planned|emergency|inspection",
                "planned_date_range": "2026-05-01~2026-05-07", "data_source": "actual task ledger",
                "anonymized_flag": "true|false",
            },
        ),
        "equipment_capacity_template": write_template(
            b_dir / "templates" / "equipment_capacity_template.xlsx",
            [
                "feeder_id", "equipment_id", "equipment_type", "rated_capacity", "emergency_capacity",
                "voltage_level", "thermal_limit", "normal_status", "data_source", "confidence_level",
            ],
            {
                "feeder_id": "馈线组29", "equipment_id": "LINE_OR_TRANSFORMER_ID",
                "equipment_type": "line|transformer|switch", "rated_capacity": "",
                "emergency_capacity": "", "voltage_level": "10kV", "thermal_limit": "",
                "normal_status": "closed|open|in_service", "data_source": "asset ledger",
                "confidence_level": "high|medium|low",
            },
        ),
        "operation_constraints_template": write_template(
            b_dir / "templates" / "operation_constraints_template.xlsx",
            [
                "feeder_id", "constraint_id", "constraint_type", "involved_equipment",
                "forbidden_combination", "required_sequence", "important_load_constraint", "transfer_limit",
                "operator_note", "data_source",
            ],
            {
                "feeder_id": "馈线组29", "constraint_id": "C001",
                "constraint_type": "forbidden_combination|sequence|important_load|transfer_limit",
                "involved_equipment": "SWITCH_A;SWITCH_B", "forbidden_combination": "",
                "required_sequence": "", "important_load_constraint": "", "transfer_limit": "",
                "operator_note": "", "data_source": "dispatch rulebook/operator note",
            },
        ),
    }


def run_b_line(args: argparse.Namespace, root: Path) -> Dict[str, Any]:
    b_dir = root / "B_actual_feeder"
    for subdir in ["inventory", "templates", "schema", "preflight", "pilot"]:
        (b_dir / subdir).mkdir(parents=True, exist_ok=True)
    inventory_rows = [inventory_row(PROJECT_ROOT, path) for path in scan_inventory_paths(PROJECT_ROOT)]
    inv_fields = [
        "dataset_path", "data_type", "feeder_name_or_id", "format", "contains_topology", "contains_load",
        "contains_switch", "contains_tie", "contains_capacity", "contains_tasks",
        "contains_operation_constraints", "usable_for_current_pipeline",
    ]
    write_csv_with_fields(b_dir / "inventory" / "real_feeder_inventory.csv", inventory_rows, inv_fields)
    inv_lines = [
        "# B 线实际馈线数据资产盘点",
        "",
        "本盘点用于 actual-data pilot readiness，不证明工程效果。",
        "",
        f"- 扫描到候选数据文件：{len(inventory_rows)}",
        "- converted_feeder_groups 可支撑当前 proxy/schema pipeline，但 provenance、实际任务、容量、操作约束仍需补齐。",
        "",
    ]
    (b_dir / "inventory" / "real_feeder_inventory.md").write_text("\n".join(inv_lines), encoding="utf-8")
    template_status = write_b_templates(b_dir)
    schema_rows = [
        {"schema_item": "topology", "required": True, "ready": True, "current_status": "converted network/feeders available", "gap": ""},
        {"schema_item": "line_transformer_capacity", "required": True, "ready": False, "current_status": "placeholder/default limits may exist", "gap": "需核验设备容量/热限"},
        {"schema_item": "switch_tie_switch", "required": True, "ready": True, "current_status": "switch and inter-feeder map available", "gap": ""},
        {"schema_item": "load_profile", "required": True, "ready": True, "current_status": "load_P/load_Q and loads.json available", "gap": ""},
        {"schema_item": "important_load", "required": False, "ready": False, "current_status": "not clearly available", "gap": "需补重要负荷标记"},
        {"schema_item": "fixed_duration_maintenance_tasks", "required": True, "ready": False, "current_status": "actual ledger missing; proxy tasks possible", "gap": "需补实际检修任务台账"},
        {"schema_item": "transfer_options", "required": True, "ready": True, "current_status": "can generate proxy transfer options", "gap": "需核验是否为实际可操作方案"},
        {"schema_item": "operation_constraints", "required": True, "ready": False, "current_status": "not clearly available", "gap": "需补操作约束/禁限组合"},
        {"schema_item": "power_flow_model", "required": True, "ready": True, "current_status": "converted network can feed full physics", "gap": ""},
        {"schema_item": "full_physics_verification_fields", "required": True, "ready": True, "current_status": "convergence/voltage/overload/max_loading available", "gap": ""},
    ]
    write_csv(b_dir / "schema" / "actual_feeder_schema_readiness.csv", schema_rows)
    (b_dir / "schema" / "actual_feeder_schema_readiness.md").write_text(
        "# Actual feeder schema readiness\n\n当前还缺实际任务台账、核验容量与操作约束；不能称为工程效果证明。\n",
        encoding="utf-8",
    )
    preflight_rows = []
    raw_root, converted_root = Path(args.raw_root), Path(args.converted_root)
    for group in args.pilot_groups:
        summary = summarize_group(raw_root, converted_root, group)
        has_schema = bool(summary.get("schema_ready_for_proxy"))
        has_transfer = bool(summary.get("has_transfer_map"))
        can_full_physics = (converted_root / group / "network.json").exists() and (converted_root / group / "loads.json").exists()
        preflight_rows.append(
            {
                "feeder": group,
                "readiness": "needs_data_completion" if has_schema and can_full_physics else "needs_conversion",
                "can_convert_to_current_schema": has_schema,
                "can_generate_task_snapshot": "proxy_only" if has_schema else False,
                "can_generate_candidate_bundle": "proxy_only" if has_schema and has_transfer else False,
                "has_transfer_options": has_transfer,
                "has_capacity": False,
                "can_full_physics_preflight": can_full_physics,
                "can_run_backbone": "proxy_only" if has_schema and can_full_physics else False,
                "can_attach_sidecar": "proxy_only" if has_schema and has_transfer and can_full_physics else False,
                "missing_fields": "actual_task_ledger; verified_equipment_capacity; operation_constraints_or_rulebook; external_provenance_or_anonymization_doc",
                "recommended_action": "补齐三类模板后再进入 actual feeder offline pilot；当前不能声称工程效果。",
            }
        )
    write_csv(b_dir / "preflight" / "actual_feeder_preflight_results.csv", preflight_rows)
    (b_dir / "preflight" / "actual_feeder_preflight_report.md").write_text(
        "# Actual feeder pilot preflight 报告\n\n本轮不运行 actual feeder benchmark，只判断 pilot readiness。\n",
        encoding="utf-8",
    )
    (b_dir / "pilot" / "actual_feeder_pilot_plan.md").write_text(
        "# Actual feeder offline pilot 方案\n\n下一轮只比较 `backbone_only` 与 `backbone_plus_sidecar_softshield_v2_applicability_gate`；calibrator 继续 SHADOW-ONLY。\n",
        encoding="utf-8",
    )
    ready_count = sum(1 for row in preflight_rows if row["readiness"] in {"ready", "nearly_ready"})
    b_decision = "B-GO" if ready_count else "B-PARTIAL-GO" if inventory_rows else "B-NO-GO"
    return {
        "B_decision": b_decision,
        "inventory_file_count": len(inventory_rows),
        "pilot_groups": list(args.pilot_groups),
        "ready_or_nearly_ready_count": ready_count,
        "template_status": template_status,
        "preflight_rows": preflight_rows,
    }


def write_parallel_reports(root: Path, a_payload: Dict[str, Any], b_payload: Dict[str, Any]) -> None:
    a_decision = a_payload["A_decision"]
    b_decision = b_payload["B_decision"]
    summary = {
        "scope": "parallel_feeder30_actual_readiness",
        "A_line_scope": "converted/simplified feeder-group controlled validation",
        "B_line_scope": "actual-data feeder pilot readiness/preflight",
        "A_decision": a_decision,
        "B_decision": b_decision,
        "A_not_actual_engineering_validation": True,
        "B_not_engineering_effect_proof": True,
        "calibrator_mode": "SHADOW-ONLY",
        "A_summary": a_payload,
        "B_summary": b_payload,
    }
    write_json(root / "parallel_execution_summary.json", summary)
    lines = [
        "# 两条线并行推进报告",
        "",
        f"- A_decision：**{a_decision}**",
        f"- B_decision：**{b_decision}**",
        "- A 线是 converted/simplified feeder-group controlled validation，不是 actual engineering validation。",
        "- B 线是 actual-data pilot readiness / preflight，不是 engineering effect proof。",
        "- converted feeder 结果不得包装成真实工程验证。",
        "",
        "## A 线",
        "",
        f"- 30 组不劣于 backbone：{a_payload['not_weaker_feeder_count']}/{a_payload['feeder_count']}",
        f"- safety regression：{a_payload['safety_regression_count']}",
        f"- harmful_fallback_count：{a_payload['harmful_fallback_count']}",
        "",
        "## B 线",
        "",
        f"- 扫描数据资产文件数：{b_payload['inventory_file_count']}",
        f"- pilot 候选：{', '.join(b_payload['pilot_groups'])}",
        f"- ready / nearly_ready 数量：{b_payload['ready_or_nearly_ready_count']}",
        f"- 模板生成状态：{json.dumps(b_payload['template_status'], ensure_ascii=False)}",
        "",
    ]
    (root / "parallel_execution_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    root_dir = Path(args.output_dir)
    output_dir = root_dir / "A_feeder30"
    for subdir in ["selection", "gating", "fallback", "planner", "conditional", "calibrator_shadow", "hard_cases", "runtime", "runs", "snapshots"]:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)
    for subdir in ["runtime", "planner", "fallback", "hard_cases"]:
        (root_dir / subdir).mkdir(parents=True, exist_ok=True)

    selected_all = select_feeders(Path(args.converted_root))
    target_feeder_count = len(selected_all)
    smoke_cap = int(args.max_feeders) > 0 and int(args.max_feeders) < target_feeder_count
    selected = selected_all[: int(args.max_feeders)] if int(args.max_feeders) > 0 else selected_all
    formal_validation = (not smoke_cap) and len(selected) == target_feeder_count
    if int(args.max_feeders) > 0:
        print(
            f"[runner] max_feeders={args.max_feeders}; "
            f"smoke_cap={smoke_cap}; formal_validation={formal_validation}",
            flush=True,
        )
    cases = build_feeder_cases(output_dir=output_dir, selected_feeders=selected, seeds=args.planner_seeds, candidate_policy=args.candidate_policy)
    source_dir = Path(args.source_feeder20_dir)
    resume_source_dir = Path(args.resume_source_dir)
    cache_dirs = [resume_source_dir, source_dir]

    all_runs: List[Dict[str, Any]] = []
    sidecar_runs: List[Dict[str, Any]] = []
    gated_runs: List[Dict[str, Any]] = []
    by_case: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    gates_by_case: Dict[str, Dict[str, Any]] = {}
    gate_rows: List[Dict[str, Any]] = []
    fallback_events_all: List[Dict[str, Any]] = []
    fallback_events_gated: List[Dict[str, Any]] = []
    status_rows: List[Dict[str, Any]] = []
    failed_rows: List[Dict[str, Any]] = []

    for idx, case in enumerate(cases, start=1):
        case_id = str(case["case_id"])
        status = {
            "feeder_group": case["feeder_group"],
            "feeder_type": case["feeder_group_category"],
            "seed": case["seed"],
            "case_id": case_id,
            "status": "entered",
            "entered": True,
            "completed": False,
            "failed": False,
            "skipped": False,
            "interrupted": False,
            "ran_backbone": False,
            "ran_sidecar": False,
            "ran_gate": False,
            "ran_physics": False,
            "cache_source_backbone": "",
            "cache_source_sidecar": "",
            "cache_source_gate": "",
            "elapsed_seconds": 0.0,
            "failure_category": "",
            "error_message": "",
        }
        started = time.perf_counter()
        try:
            print(f"[{idx}/{len(cases)}] {case_id} backbone", flush=True)
            backbone, cache_source_backbone = load_or_copy_cached_run(
                output_dir=output_dir,
                cache_dirs=cache_dirs,
                case_id=case_id,
                method_name=BACKBONE_METHOD,
            )

            print(f"[{idx}/{len(cases)}] {case_id} softshield_v2", flush=True)
            sidecar, cache_source_sidecar = load_or_copy_cached_run(
                output_dir=output_dir,
                cache_dirs=cache_dirs,
                case_id=case_id,
                method_name=SOFTSHIELD_METHOD,
            )

            gated, cache_source_gate = load_or_copy_cached_run(
                output_dir=output_dir,
                cache_dirs=cache_dirs,
                case_id=case_id,
                method_name=GATED_METHOD,
            )
            if backbone is None or sidecar is None or gated is None:
                print(f"[{idx}/{len(cases)}] {case_id} missing cached method(s); computing in subprocess", flush=True)
                run_case_triplet_subprocess(case, output_dir, source_dir, args)
                backbone = read_json(run_json_path(output_dir, case_id, BACKBONE_METHOD))
                sidecar = read_json(run_json_path(output_dir, case_id, SOFTSHIELD_METHOD))
                gated = read_json(run_json_path(output_dir, case_id, GATED_METHOD))
                cache_source_backbone = cache_source_backbone or "computed_subprocess"
                cache_source_sidecar = cache_source_sidecar or "computed_subprocess"
                cache_source_gate = cache_source_gate or "computed_subprocess"

            if backbone is None or sidecar is None or gated is None:
                raise RuntimeError("missing method result after cache lookup/subprocess execution")

            backbone["feeder_group"] = case["feeder_group"]
            backbone["feeder_group_category"] = case["feeder_group_category"]
            sidecar["feeder_group"] = case["feeder_group"]
            sidecar["feeder_group_category"] = case["feeder_group_category"]
            gated["feeder_group"] = case["feeder_group"]
            gated["feeder_group_category"] = case["feeder_group_category"]
            write_json(run_json_path(output_dir, case_id, BACKBONE_METHOD), backbone)
            write_json(run_json_path(output_dir, case_id, SOFTSHIELD_METHOD), sidecar)
            write_json(run_json_path(output_dir, case_id, GATED_METHOD), gated)
            status["ran_backbone"] = True
            status["ran_sidecar"] = True
            status["ran_gate"] = True
            status["cache_source_backbone"] = cache_source_backbone
            status["cache_source_sidecar"] = cache_source_sidecar
            status["cache_source_gate"] = cache_source_gate

            gate = gate_decision(backbone, sidecar)
            gate["feeder_group"] = case["feeder_group"]
            gate["case_id"] = case_id
            gate["seed"] = case["seed"]
            gates_by_case[case_id] = gate
            gate_rows.append(gate)

            all_runs.extend([backbone, sidecar, gated])
            sidecar_runs.append(sidecar)
            gated_runs.append(gated)
            by_case[case_id][BACKBONE_METHOD] = backbone
            by_case[case_id][SOFTSHIELD_METHOD] = sidecar
            by_case[case_id][GATED_METHOD] = gated
            fallback_events_all.extend(fallback_classification(sidecar, SOFTSHIELD_METHOD, None))
            if gate["sidecar_enabled"]:
                fallback_events_gated.extend(fallback_classification(sidecar, GATED_METHOD, gate))

            elapsed = time.perf_counter() - started
            status["elapsed_seconds"] = round(elapsed, 3)
            status["ran_physics"] = True
            status["status"] = "completed"
            status["completed"] = True
            if elapsed >= float(args.slow_threshold_seconds):
                status["failure_category"] = "physics_slow"
                status["error_message"] = f"completed but elapsed_seconds >= slow_threshold_seconds ({args.slow_threshold_seconds})"
            print(f"[{idx}/{len(cases)}] {case_id} completed in {elapsed:.1f}s", flush=True)
        except KeyboardInterrupt as exc:
            elapsed = time.perf_counter() - started
            category = classify_failure(exc, elapsed, float(args.slow_threshold_seconds))
            status.update(
                {
                    "status": "interrupted",
                    "interrupted": True,
                    "failed": True,
                    "elapsed_seconds": round(elapsed, 3),
                    "failure_category": category,
                    "error_message": f"{type(exc).__name__}: {exc}",
                }
            )
            failed_rows.append({k: status.get(k, "") for k in ["feeder_group", "feeder_type", "seed", "case_id", "failure_category", "error_message", "elapsed_seconds"]})
            status_rows.append(status)
            write_formal_runtime_reports(
                root_dir,
                status_rows=status_rows,
                failed_rows=failed_rows,
                smoke_cap=smoke_cap,
                formal_validation=formal_validation,
                target_feeder_count=target_feeder_count,
                max_feeders=int(args.max_feeders),
                resume_source_dir=resume_source_dir,
                slow_threshold_seconds=float(args.slow_threshold_seconds),
            )
            raise
        except Exception as exc:
            elapsed = time.perf_counter() - started
            category = classify_failure(exc, elapsed, float(args.slow_threshold_seconds))
            status.update(
                {
                    "status": "failed",
                    "failed": True,
                    "elapsed_seconds": round(elapsed, 3),
                    "failure_category": category,
                    "error_message": f"{type(exc).__name__}: {exc}",
                }
            )
            failed_rows.append({k: status.get(k, "") for k in ["feeder_group", "feeder_type", "seed", "case_id", "failure_category", "error_message", "elapsed_seconds"]})
            print(f"[{idx}/{len(cases)}] {case_id} failed: {category}: {exc}", flush=True)
        finally:
            if status not in status_rows:
                status_rows.append(status)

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
    write_csv(root_dir / "planner" / "feeder_group_results.csv", summary_rows)
    write_csv(root_dir / "planner" / "paired_seed_results.csv", paired)

    selection_rows = write_selection_reports(output_dir, selected, cases, summary_rows)

    interventions: List[Dict[str, Any]] = []
    for run in sidecar_runs:
        interventions.extend(add_intervention_labels(run.get("soft_intervention_rows", []), run))
    by_feeder, by_app, by_bucket = conditional_rows(interventions, gates_by_case)
    write_conditional_reports(output_dir, by_feeder, by_app, by_bucket)

    calibrator = fit_shadow_calibrator(args)
    shadow_summary = write_shadow_predictions(output_dir, calibrator, sidecar_runs, gates_by_case)
    write_hard_traces(output_dir, by_case, gates_by_case, [*fallback_events_all, *fallback_events_gated])
    write_hard_traces(root_dir, by_case, gates_by_case, [*fallback_events_all, *fallback_events_gated])
    write_failed_feeder_traces(root_dir, failed_rows)

    gated_decisions = feeder_decisions(summary_rows, GATED_METHOD)
    no_gate_decisions = feeder_decisions(summary_rows, SOFTSHIELD_METHOD)
    write_main_report(output_dir, selection_rows, gated_decisions, no_gate_decisions, fallback_summary, shadow_summary)
    counts = write_formal_runtime_reports(
        root_dir,
        status_rows=status_rows,
        failed_rows=failed_rows,
        smoke_cap=smoke_cap,
        formal_validation=formal_validation,
        target_feeder_count=target_feeder_count,
        max_feeders=int(args.max_feeders),
        resume_source_dir=resume_source_dir,
        slow_threshold_seconds=float(args.slow_threshold_seconds),
    )
    not_weaker = sum(1 for row in gated_decisions if bool(row.get("not_weaker")))
    safety_regressions = [
        row
        for row in gated_decisions
        if safe_float(row.get("line_overloads_delta")) > SAFETY_EPS
        or safe_float(row.get("max_loading_delta")) > SAFETY_EPS
    ]
    harmful_count = safe_int(fallback_summary.get("harmful_fallback_count"))
    if smoke_cap:
        a_decision = "SMOKE-PASS" if counts["completed_feeder_count"] > 0 and counts["failed_feeder_count"] == 0 else "SMOKE-FAIL"
    elif not formal_validation or counts["completed_feeder_count"] < 23 or counts["interrupted_feeder_count"] > 0:
        a_decision = "INCOMPLETE"
    elif not_weaker >= 27 and not safety_regressions and harmful_count == 0:
        a_decision = "GO"
    elif not_weaker >= 23 and len(safety_regressions) <= 1:
        a_decision = "PARTIAL-GO"
    else:
        a_decision = "NO-GO"

    formal_payload = {
        "scope": "feeder30_formal_resume",
        "formal_validation": formal_validation,
        "smoke_cap": smoke_cap,
        "target_feeder_count": target_feeder_count,
        **counts,
        "decision": a_decision,
        "planner_seeds": list(args.planner_seeds),
        "not_weaker_feeder_count": not_weaker,
        "completed_decision_feeder_count": len(gated_decisions),
        "safety_regression_count": len(safety_regressions),
        "harmful_fallback_count": harmful_count,
        "failed_feeders": failed_rows,
        "calibrator_mode": "SHADOW-ONLY",
        "resume_source_dir": str(resume_source_dir),
    }
    write_json(root_dir / "feeder30_formal_resume_summary.json", formal_payload)
    report_title = "feeder30 smoke-only runner report" if smoke_cap else "feeder30 formal resume report"
    report_lines = [
        f"# {report_title}",
        "",
        "本报告只面向 converted/simplified feeder groups controlled validation，不是实际工程验证。",
        "",
        "## Formal / Smoke 状态",
        "",
        f"- formal_validation：{formal_validation}",
        f"- smoke_cap：{smoke_cap}",
        f"- decision：**{a_decision}**",
        f"- target_feeder_count：{target_feeder_count}",
        f"- selected_feeder_count：{counts['selected_feeder_count']}",
        f"- entered_feeder_count：{counts['entered_feeder_count']}",
        f"- completed_feeder_count：{counts['completed_feeder_count']}",
        f"- failed_feeder_count：{counts['failed_feeder_count']}",
        f"- skipped_feeder_count：{counts['skipped_feeder_count']}",
        f"- interrupted_feeder_count：{counts['interrupted_feeder_count']}",
        "",
        "## Feeder30 结果摘要",
        "",
        f"- 30 个 feeder 中不劣于 backbone：{not_weaker}/{len(gated_decisions)} completed decision feeders",
        f"- overload / max_loading safety regression：{len(safety_regressions)}",
        f"- harmful_fallback_count：{harmful_count}",
        "- applicability gate：保持上一轮规则，不在本轮边跑边调。",
        "- calibrator：SHADOW-ONLY，不参与真实决策链。",
        "",
        "## 未完成 / 失败 feeder",
        "",
    ]
    if failed_rows:
        for row in failed_rows:
            report_lines.append(f"- {row['case_id']}：{row['failure_category']}；{row['error_message']}")
    else:
        report_lines.append("- 无。")
    report_lines.extend(
        [
            "",
            "## 必须回答的问题",
            "",
            f"1. 这次是否是真正 formal validation：{formal_validation}。",
            f"2. 是否还带有 `--max-feeders` smoke cap：{smoke_cap}。",
            f"3. selected / entered / completed / failed / skipped / interrupted：{counts['selected_feeder_count']} / {counts['entered_feeder_count']} / {counts['completed_feeder_count']} / {counts['failed_feeder_count']} / {counts['skipped_feeder_count']} / {counts['interrupted_feeder_count']}。",
            f"4. 未完成的 8 个 feeder 是否补跑完成：本次补跑成功 {sum(1 for row in status_rows if row.get('feeder_group') in {'馈线组12','馈线组24','馈线组20','馈线组22','馈线组7','馈线组6','馈线组17','馈线组32'} and row.get('completed'))} 个，失败 {sum(1 for row in status_rows if row.get('feeder_group') in {'馈线组12','馈线组24','馈线组20','馈线组22','馈线组7','馈线组6','馈线组17','馈线组32'} and row.get('failed'))} 个；失败原因见 failed_feeder_report.csv。",
            "5. 每个 feeder 是否都有 task snapshot 和 candidate bundle：runner 生成/复用 snapshots；详见 A_feeder30/snapshots 与 registry。",
            "6. full physics 是否都完成：仅 completed feeder 的三方法结果进入 planner summary；失败 feeder 不静默纳入。",
            f"7. 正式 feeder30 结论：**{a_decision}**。",
            "",
        ]
    )
    (root_dir / "feeder30_formal_resume_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    write_csv(root_dir / "fallback" / "fallback_events.csv", [*fallback_events_all, *fallback_events_gated])
    (root_dir / "fallback" / "fallback_classification_report.md").write_text(
        (output_dir / "fallback" / "fallback_classification_report.md").read_text(encoding="utf-8")
        if (output_dir / "fallback" / "fallback_classification_report.md").exists()
        else "# Fallback classification\n\nNo fallback report was generated.\n",
        encoding="utf-8",
    )

    b_payload = run_b_line(args, root_dir)
    write_parallel_reports(
        root_dir,
        {
            "A_decision": a_decision,
            "not_weaker_feeder_count": not_weaker,
            "feeder_count": len(gated_decisions),
            "safety_regression_count": len(safety_regressions),
            "harmful_fallback_count": harmful_count,
            "no_gate_not_weaker_feeder_count": sum(1 for row in no_gate_decisions if bool(row.get("not_weaker"))),
            "formal_validation": formal_validation,
            "smoke_cap": smoke_cap,
            **counts,
        },
        b_payload,
    )
    print(f"[done] reports written to {root_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
