#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Packaged smoke entry for maintenance way-orchestration.

This is a thin packaging layer around the existing validated planner chain:

    feeder data + fixed-duration task snapshot + structured candidates
      -> old physics-aware safety backbone
      -> safe shortlist + progress-critic sidecar + softshield_v2
      -> full-physics verification

It is intentionally a smoke/packaging entry, not a new algorithm and not a
formal multi-feeder benchmark.  The output schema is designed to make the
current method callable by a later API/service wrapper.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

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
    safe_float,
    write_csv,
    write_json,
)
from benchmark.run_feeder5_sidecar_validation import build_feeder_cases, slugify  # noqa: E402
from benchmark.run_method_effectiveness_benchmark import (  # noqa: E402
    FeederSelection,
    get_candidate_scorer,
    load_group_stats,
)
from benchmark.run_rolling_feeder44_validation import classify_feeder  # noqa: E402
from benchmark.run_sidecar_stability_402 import (  # noqa: E402
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MARGIN_THRESHOLD,
    DEFAULT_OLD_CKPT,
    DEFAULT_PROGRESS_CKPT,
    build_backbone_run,
    build_sidecar_run,
)


BACKBONE_METHOD = "backbone_only"
SIDECAR_METHOD = "backbone_plus_sidecar_softshield_v2"


def parse_args() -> argparse.Namespace:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(description="Run packaged maintenance way-orchestration smoke")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "reports" / f"way_orchestration_packaged_smoke_{timestamp}"))
    parser.add_argument("--converted-root", default=str(PROJECT_ROOT / "data" / "converted_feeder_groups"))
    parser.add_argument("--feeder-group", default="馈线组15")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--old-ckpt", default=str(DEFAULT_OLD_CKPT))
    parser.add_argument("--progress-ckpt", default=str(DEFAULT_PROGRESS_CKPT))
    parser.add_argument(
        "--progress-ckpt-template",
        default="",
        help="Optional template, e.g. '.../{feeder}/model/.../best_model'. Overrides --progress-ckpt.",
    )
    parser.add_argument("--candidate-policy", default="expanded")
    parser.add_argument("--search-mutation-steps", type=int, default=2)
    parser.add_argument("--safe-shortlist-k", type=int, default=5)
    parser.add_argument("--max-candidate-pool", type=int, default=16)
    parser.add_argument("--max-activations-per-case", type=int, default=5)
    return parser.parse_args()


def _resolve_progress_ckpt(args: argparse.Namespace) -> Path:
    if args.progress_ckpt_template:
        return (PROJECT_ROOT / args.progress_ckpt_template.format(feeder=args.feeder_group)).resolve()
    return Path(args.progress_ckpt).resolve()


def _safety_not_worse(candidate: Dict[str, Any], baseline: Dict[str, Any]) -> bool:
    cand = candidate.get("metrics") or {}
    base = baseline.get("metrics") or {}
    return (
        safe_float(cand.get("line_overloads")) <= safe_float(base.get("line_overloads")) + SAFETY_EPS
        and safe_float(cand.get("max_line_loading")) <= safe_float(base.get("max_line_loading")) + SAFETY_EPS
        and safe_float(cand.get("voltage_violations")) <= safe_float(base.get("voltage_violations")) + SAFETY_EPS
        and safe_float(cand.get("convergence_ratio")) >= safe_float(base.get("convergence_ratio")) - SAFETY_EPS
        and safe_float(cand.get("task_completion_ratio")) >= safe_float(base.get("task_completion_ratio")) - SAFETY_EPS
    )


def _metrics_for_export(run: Dict[str, Any]) -> Dict[str, Any]:
    metrics = run.get("metrics") or {}
    keys = [
        "total_reward",
        "convergence_ratio",
        "line_overloads",
        "max_line_loading",
        "voltage_violations",
        "task_completion_ratio",
        "runtime_seconds",
        "sidecar_activation_count",
        "sidecar_activation_rate",
        "rerank_success_rate",
        "fallback_rate",
        "llm_backend_available",
        "llm_call_count",
    ]
    return {key: metrics.get(key) for key in keys}


def _write_interface_doc(output_dir: Path) -> None:
    text = """# 方式编排封装接口说明

## 定位

本入口封装的是当前固定工期检修任务的方式编排链路：输入馈线数据与任务库，生成结构化候选方案，通过安全骨干形成可行下限，再让 LLM/progress critic 仅在安全候选短名单内做局部择优，最后用 full physics verification 给出最终物理校核结果。

## 输入

| 输入 | 含义 | 当前 smoke 中的来源 |
|---|---|---|
| feeder_group | 需要编排的馈线组 | `data/converted_feeder_groups/<feeder_group>` |
| task_snapshot | 固定工期检修任务快照 | 由 402 标准 `build_proxy_task_snapshot` 生成 |
| candidate_bundle | 每个任务的候选开始时刻与转供方式 | 由 `build_candidate_bundle` 生成 |
| duration_h | 固定工期 | 任务快照字段，非优化变量 |
| transfer_idx / mode_idx | 预定义运行方式/转供方案编号 | candidate bundle 字段 |
| old_ckpt | 安全骨干评分模型 | `old_physics_aware_baseline` |
| progress_ckpt | GLM/Qwen progress critic LoRA | 只作为 safe shortlist sidecar |

## 输出

| 输出 | 含义 |
|---|---|
| selected_plan.csv | 最终选中的检修任务开始时刻、转供方式、是否跳过 |
| orchestration_result.json | 编排结果、指标、任务/候选快照 SHA、是否采用 sidecar |
| planner_metrics.csv | backbone 与 sidecar 的 full-physics 指标对比 |
| sidecar_interventions.csv | sidecar 介入记录与 softshield 结果 |
| task_snapshot.json | 本次编排使用的任务快照 |
| candidate_bundle.json | 本次编排使用的候选方案包 |

## 安全边界

LLM 不直接生成计划，不做全局 veto，也不替代 full physics。若 sidecar 结果相对 backbone 出现硬安全退化，本封装会选择 backbone 作为最终方案。
"""
    (output_dir / "interface_definition.md").write_text(text, encoding="utf-8")


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    for sub in ["input", "output", "runs", "snapshots", "trace"]:
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    group_dir = Path(args.converted_root).resolve() / args.feeder_group
    if not group_dir.exists():
        raise FileNotFoundError(f"feeder group not found: {group_dir}")
    stats = load_group_stats(group_dir)
    feeder_type = classify_feeder(args.feeder_group, stats)
    feeder = FeederSelection(
        category=feeder_type,
        name=args.feeder_group,
        data_dir=str(group_dir),
        reason="packaged_smoke_single_feeder",
        stats=stats,
    )

    progress_ckpt = _resolve_progress_ckpt(args)
    if not progress_ckpt.exists():
        raise FileNotFoundError(f"progress checkpoint not found: {progress_ckpt}")

    started = time.perf_counter()
    cases = build_feeder_cases(
        output_dir=output_dir,
        selected_feeders=[feeder],
        seeds=[int(args.seed)],
        candidate_policy=args.candidate_policy,
    )
    case = cases[0]
    case_id = str(case["case_id"])
    predictor = get_candidate_scorer("hybrid_lora_risk_aware", lora_model_path=str(progress_ckpt))
    no_cache = output_dir / "no_cache"

    backbone = build_backbone_run(
        case=case,
        output_dir=output_dir,
        old_ckpt=str(Path(args.old_ckpt).resolve()),
        search_mutation_steps=args.search_mutation_steps,
        activation_cache_dir=no_cache,
    )
    sidecar = build_sidecar_run(
        case=case,
        backbone_run=backbone,
        predictor=predictor,
        output_dir=output_dir,
        activation_cache_dir=no_cache,
        confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
        margin_threshold=DEFAULT_MARGIN_THRESHOLD,
        safe_shortlist_k=args.safe_shortlist_k,
        max_candidate_pool=args.max_candidate_pool,
        max_activations_per_case=args.max_activations_per_case,
    )

    use_sidecar = _safety_not_worse(sidecar, backbone)
    final_run = sidecar if use_sidecar else backbone
    final_method = str(final_run.get("method_name"))
    selected_plan: List[Dict[str, Any]] = list(final_run.get("selected_plan") or [])

    write_csv(
        output_dir / "output" / "selected_plan.csv",
        selected_plan,
    )
    planner_rows = [
        {"method_name": BACKBONE_METHOD, **_metrics_for_export(backbone)},
        {"method_name": SIDECAR_METHOD, **_metrics_for_export(sidecar)},
    ]
    write_csv(output_dir / "output" / "planner_metrics.csv", planner_rows)
    write_csv(output_dir / "output" / "sidecar_interventions.csv", sidecar.get("soft_intervention_rows") or [])

    request = {
        "schema": "maintenance_way_orchestration_request_v1",
        "feeder_group": args.feeder_group,
        "feeder_type": feeder_type,
        "seed": int(args.seed),
        "converted_data_dir": str(group_dir),
        "problem_definition": "fixed-duration maintenance start-slot selection + predefined transfer/mode selection",
        "duration_h_is_decision_variable": False,
        "candidate_policy": args.candidate_policy,
        "old_ckpt": str(Path(args.old_ckpt).resolve()),
        "progress_ckpt": str(progress_ckpt),
        "task_snapshot_sha": case["task_snapshot_sha"],
        "candidate_snapshot_sha": case["candidate_snapshot_sha"],
    }
    result = {
        "schema": "maintenance_way_orchestration_result_v1",
        "case_id": case_id,
        "feeder_group": args.feeder_group,
        "feeder_type": feeder_type,
        "final_method": final_method,
        "sidecar_used_as_final": bool(use_sidecar),
        "sidecar_safety_not_worse_than_backbone": bool(use_sidecar),
        "paired_outcome_vs_backbone": compare_safety_first_rows(sidecar.get("metrics") or {}, backbone.get("metrics") or {}),
        "full_physics_enabled": True,
        "runtime_seconds": time.perf_counter() - started,
        "task_snapshot_sha": case["task_snapshot_sha"],
        "candidate_snapshot_sha": case["candidate_snapshot_sha"],
        "final_metrics": _metrics_for_export(final_run),
        "backbone_metrics": _metrics_for_export(backbone),
        "sidecar_metrics": _metrics_for_export(sidecar),
        "selected_plan_path": str(output_dir / "output" / "selected_plan.csv"),
        "planner_metrics_path": str(output_dir / "output" / "planner_metrics.csv"),
        "sidecar_interventions_path": str(output_dir / "output" / "sidecar_interventions.csv"),
        "claim_boundary": "converted/simplified feeder smoke packaging test only; not actual engineering validation",
    }
    write_json(output_dir / "input" / "orchestration_request.json", request)
    write_json(output_dir / "output" / "orchestration_result.json", result)
    write_json(output_dir / "input" / "task_snapshot.json", case["task_snapshot"])
    write_json(output_dir / "input" / "candidate_bundle.json", case["candidate_bundle"])
    _write_interface_doc(output_dir)

    report = [
        "# 方式编排封装 Smoke 测试报告",
        "",
        f"- feeder_group: {args.feeder_group}",
        f"- feeder_type: {feeder_type}",
        f"- seed: {args.seed}",
        f"- final_method: {final_method}",
        f"- sidecar_used_as_final: {use_sidecar}",
        f"- full_physics_enabled: True",
        f"- task_snapshot_sha: {case['task_snapshot_sha']}",
        f"- candidate_snapshot_sha: {case['candidate_snapshot_sha']}",
        "",
        "## Final Metrics",
        "",
    ]
    for key, value in result["final_metrics"].items():
        report.append(f"- {key}: {value}")
    report.extend(
        [
            "",
            "## Boundary",
            "",
            "本报告只证明封装入口能够在 converted/simplified feeder 上跑通任务快照、候选包、backbone、sidecar 和 full physics 校核；不是实际工程验证。",
        ]
    )
    (output_dir / "packaged_smoke_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
