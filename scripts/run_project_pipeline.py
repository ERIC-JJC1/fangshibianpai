#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified, auditable project pipeline for maintenance way-orchestration.

The script is intentionally a wrapper around existing project code.  It does
not replace the planner, shield, critic, or power-flow environment.  Its job is
to make the current implementation reproducible and inspectable from a single
entry point.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
DN_DIR = REPO_ROOT / "DN_Maintenance"
LLM_DIR = REPO_ROOT / "LLM_GP_Project"
for item in (REPO_ROOT, DN_DIR, LLM_DIR):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))


DEFAULT_CONFIG = {
    "run": {
        "seed": 101,
        "output_root": "results/pipeline_runs",
        "candidate_policy": "expanded",
        "eval_window_days": 7,
        "planning_horizon_days": 30,
    },
    "data": {
        "converted_root": "data/converted_feeder_groups",
        "default_feeder_group": "馈线组15",
    },
    "models": {
        "old_ckpt": "LLM_GP_Project/checkpoints/contrastive_discriminator/best_model",
        "progress_ckpt": "LLM_GP_Project/checkpoints/contrastive_discriminator/best_model",
        "progress_ckpt_template": "LLM_GP_Project/checkpoints/feederwise_glm9b_progress_critic_trace_distilled_20260519_v3/{feeder}/model/glm9b_lora_from_base/best_model",
        "enable_llm_sidecar": True,
    },
    "planner": {
        "search_mutation_steps": 2,
        "safe_shortlist_k": 5,
        "max_candidate_pool": 16,
        "max_activations_per_case": 5,
    },
    "full": {
        "feeder_groups": ["馈线组15", "馈线组18"],
        "seeds": [101],
        "note": "Default full mode is intentionally small. Increase feeder_groups/seeds explicitly for large studies.",
    },
}


KEY_CODE_FILES: List[Dict[str, str]] = [
    {
        "file": "DN_Maintenance/benchmark/run_method_effectiveness_benchmark.py",
        "role": "mainline",
        "pipeline_stage": "task/candidate/scorer/evaluation core",
        "function": "Defines FeederSelection, build_proxy_task_snapshot, build_candidate_bundle, CandidateScorer, get_candidate_scorer, evaluate_plan.",
        "inputs": "converted feeder data, task snapshot, candidate bundle, LLM checkpoint path",
        "outputs": "task snapshots, candidate bundles, scorer outputs, physics metrics",
        "called_by_pipeline": "yes",
        "notes": "Large mixed benchmark module; contains some legacy method variants but current wrapper reuses specific functions only.",
    },
    {
        "file": "DN_Maintenance/task_env_yantian.py",
        "role": "mainline",
        "pipeline_stage": "physics verification / environment",
        "function": "GridMaintenanceEnvYantian loads feeder data, assigns tasks/transfer options, executes actions and runs pandapower-backed checks.",
        "inputs": "network/feeders/loads JSON, initial_tasks, candidate-derived actions",
        "outputs": "reward, last_reward_summary, last_test_results, convergence/voltage/overload metrics",
        "called_by_pipeline": "indirectly",
        "notes": "Mocks matplotlib to avoid NumPy compatibility issues during pandapower import.",
    },
    {
        "file": "DN_Maintenance/benchmark/run_sidecar_stability_402.py",
        "role": "mainline",
        "pipeline_stage": "backbone and sidecar run builders",
        "function": "build_backbone_run and build_sidecar_run wrap the current safety backbone + softshield_v2 sidecar chain.",
        "inputs": "case dict, old_ckpt, progress critic service, thresholds",
        "outputs": "run JSON payloads with selected_plan, metrics, sidecar trace/interventions",
        "called_by_pipeline": "yes",
        "notes": "Current wrapper uses these builders for smoke/full execution.",
    },
    {
        "file": "DN_Maintenance/benchmark/run_sidecar_activation_402.py",
        "role": "mainline",
        "pipeline_stage": "softshield_v2 activation",
        "function": "Runs sidecar activation within safe shortlist and records soft_intervention_rows/sidecar_trace.",
        "inputs": "case, backbone plan, candidate shortlist, progress critic predictions",
        "outputs": "sidecar plan, fallback/activation/rerank metrics",
        "called_by_pipeline": "indirectly",
        "notes": "Progress critic is sidecar only; not global planner.",
    },
    {
        "file": "DN_Maintenance/benchmark/run_feeder5_sidecar_validation.py",
        "role": "mainline wrapper",
        "pipeline_stage": "case construction and summary helpers",
        "function": "build_feeder_cases constructs task snapshot and candidate bundle for selected feeder groups.",
        "inputs": "FeederSelection list, seeds, candidate policy",
        "outputs": "case dictionaries and snapshot files",
        "called_by_pipeline": "yes",
        "notes": "Used by pipeline to avoid rewriting snapshot/candidate logic.",
    },
    {
        "file": "LLM_GP_Project/contrastive_discriminator_service.py",
        "role": "mainline",
        "pipeline_stage": "LLM/progress critic backend",
        "function": "Loads Qwen/GLM LoRA critic checkpoints and exposes predict_heads/score semantics.",
        "inputs": "candidate prompt, structured numeric vector, LoRA checkpoint",
        "outputs": "raw score and risk heads: convergence/voltage/overload/schedule conflict",
        "called_by_pipeline": "indirectly when LLM sidecar enabled",
        "notes": "GPU is useful for GLM-9B; audit/dry-run/report modes do not load it.",
    },
    {
        "file": "DN_Maintenance/shield/runtime_shield.py",
        "role": "active/related",
        "pipeline_stage": "runtime shield",
        "function": "Head-wise adaptive safety shield policies for critic risk outputs.",
        "inputs": "critic risk heads, confidence",
        "outputs": "veto/soft penalty decisions",
        "called_by_pipeline": "not in packaged smoke directly; used by local_execution_planner path",
        "notes": "softshield_v2 path in current feeder sidecar experiments is handled via run_sidecar_activation_402.",
    },
    {
        "file": "DN_Maintenance/planner/local_execution_planner.py",
        "role": "active/experimental",
        "pipeline_stage": "modular planner prototype",
        "function": "Combines actor, critic, static validator, surrogate screen and runtime shield.",
        "inputs": "case_info, services",
        "outputs": "local planner trace and selected plan",
        "called_by_pipeline": "no",
        "notes": "Important modularization candidate, but not the current benchmark mainline.",
    },
    {
        "file": "DN_Maintenance/benchmark/run_rolling_forecast_benchmark.py",
        "role": "rolling extension",
        "pipeline_stage": "rolling forecast benchmark",
        "function": "Implements 15d/7d/3d synthetic forecast uncertainty rolling experiments.",
        "inputs": "converted feeder cases, synthetic forecast stages",
        "outputs": "rolling benchmark metrics and reports",
        "called_by_pipeline": "no",
        "notes": "Current pipeline documents it as extension; smoke focuses on static 7-day proxy chain.",
    },
    {
        "file": "DN_Maintenance/benchmark/run_rolling_feeder44_validation.py",
        "role": "rolling extension",
        "pipeline_stage": "44-feeder rolling validation",
        "function": "Formal converted/simplified feeder rolling validation with synthetic forecast uncertainty.",
        "inputs": "44 converted feeder groups, rolling methods",
        "outputs": "readiness/runtime/benchmark/pareto reports",
        "called_by_pipeline": "no",
        "notes": "Not actual engineering validation; useful report source.",
    },
    {
        "file": "DN_Maintenance/benchmark/run_way_orchestration_packaged_smoke.py",
        "role": "packaging wrapper",
        "pipeline_stage": "single-feeder callable smoke",
        "function": "Exports request/result/selected_plan interface around current backbone+sidecar chain.",
        "inputs": "feeder group, seed, progress_ckpt",
        "outputs": "orchestration_request/result JSON and selected_plan CSV",
        "called_by_pipeline": "related",
        "notes": "Added as thin package smoke; current pipeline has its own staged implementation.",
    },
    {
        "file": "DN_Maintenance/main_application.py",
        "role": "legacy/UI-ish",
        "pipeline_stage": "legacy application entry",
        "function": "Older application-style entry point.",
        "inputs": "project-local data/config",
        "outputs": "legacy results",
        "called_by_pipeline": "no",
        "notes": "Not treated as current research mainline.",
    },
    {
        "file": "DN_Maintenance/run_feeder_group_batch_eval.py",
        "role": "legacy/migration support",
        "pipeline_stage": "batch feeder evaluation",
        "function": "Earlier feeder-group batch evaluation script.",
        "inputs": "converted feeder groups",
        "outputs": "batch eval reports",
        "called_by_pipeline": "no",
        "notes": "Superseded by benchmark/* validation scripts for current claims.",
    },
]


@dataclass
class StageRecord:
    stage: str
    status: str
    started_at: str
    duration_seconds: float
    inputs: List[str] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)
    message: str = ""
    error: str = ""


class PipelineFailure(RuntimeError):
    pass


def now_str() -> str:
    return datetime.now().isoformat(timespec="seconds")


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = json.loads(json.dumps(base, ensure_ascii=False))
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = value
    return out


def parse_scalar(value: str) -> Any:
    value = value.strip()
    if value in {"true", "True"}:
        return True
    if value in {"false", "False"}:
        return False
    if value in {"null", "None", ""}:
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value.strip("'\"")


def minimal_yaml_load(path: Path) -> Dict[str, Any]:
    """Small YAML subset loader for the simple project config file."""
    root: Dict[str, Any] = {}
    stack: List[tuple[int, Any]] = [(-1, root)]
    last_key_at_indent: Dict[int, str] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    for raw in lines:
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        text = raw.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if text.startswith("- "):
            item = parse_scalar(text[2:])
            if not isinstance(parent, list):
                raise ValueError(f"Unsupported YAML list placement in {path}: {raw}")
            parent.append(item)
            continue
        if ":" not in text:
            continue
        key, value = text.split(":", 1)
        key = key.strip()
        value = value.strip()
        if value:
            parent[key] = parse_scalar(value)
            last_key_at_indent[indent] = key
        else:
            next_is_list = False
            # Best-effort lookahead.
            idx = lines.index(raw)
            for future in lines[idx + 1 :]:
                if not future.strip() or future.lstrip().startswith("#"):
                    continue
                future_indent = len(future) - len(future.lstrip(" "))
                if future_indent > indent and future.strip().startswith("- "):
                    next_is_list = True
                break
            parent[key] = [] if next_is_list else {}
            stack.append((indent, parent[key]))
            last_key_at_indent[indent] = key
    return root


def load_config(path: Optional[Path]) -> Dict[str, Any]:
    if path is None:
        return json.loads(json.dumps(DEFAULT_CONFIG, ensure_ascii=False))
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    if path.suffix.lower() == ".json":
        loaded = json.loads(path.read_text(encoding="utf-8"))
    else:
        try:
            import yaml  # type: ignore

            loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception:
            loaded = minimal_yaml_load(path)
    return deep_update(DEFAULT_CONFIG, loaded)


def dump_yaml_like(data: Dict[str, Any], path: Path) -> None:
    def render(value: Any, indent: int = 0) -> List[str]:
        pad = " " * indent
        if isinstance(value, dict):
            lines: List[str] = []
            for k, v in value.items():
                if isinstance(v, (dict, list)):
                    lines.append(f"{pad}{k}:")
                    lines.extend(render(v, indent + 2))
                else:
                    lines.append(f"{pad}{k}: {v}")
            return lines
        if isinstance(value, list):
            return [f"{pad}- {item}" if not isinstance(item, (dict, list)) else f"{pad}- {json.dumps(item, ensure_ascii=False)}" for item in value]
        return [f"{pad}{value}"]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(render(data)) + "\n", encoding="utf-8")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    def default(obj: Any) -> Any:
        if hasattr(obj, "item"):
            try:
                return obj.item()
            except Exception:
                pass
        if isinstance(obj, Path):
            return str(obj)
        return str(obj)

    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=default), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def ensure_run_dirs(run_dir: Path) -> Dict[str, Path]:
    dirs = {
        "configs": run_dir / "configs",
        "logs": run_dir / "logs",
        "intermediate": run_dir / "intermediate",
        "metrics": run_dir / "metrics",
        "reports": run_dir / "reports",
        "artifacts": run_dir / "artifacts",
        "runs": run_dir / "artifacts" / "runs",
        "snapshots": run_dir / "artifacts" / "snapshots",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def append_log(dirs: Dict[str, Path], message: str) -> None:
    line = f"[{now_str()}] {message}\n"
    (dirs["logs"] / "pipeline.log").open("a", encoding="utf-8").write(line)


def stage_wrapper(records: List[StageRecord], dirs: Dict[str, Path], stage_name: str, fn: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    started = time.perf_counter()
    append_log(dirs, f"START {stage_name}")
    try:
        result = fn()
        duration = time.perf_counter() - started
        records.append(
            StageRecord(
                stage=stage_name,
                status="completed",
                started_at=now_str(),
                duration_seconds=duration,
                inputs=[str(x) for x in result.get("inputs", [])],
                outputs=[str(x) for x in result.get("outputs", [])],
                message=str(result.get("message", "")),
            )
        )
        append_log(dirs, f"END {stage_name} status=completed duration={duration:.3f}s")
        return result
    except Exception as exc:  # noqa: BLE001
        duration = time.perf_counter() - started
        tb = traceback.format_exc()
        records.append(
            StageRecord(
                stage=stage_name,
                status="failed",
                started_at=now_str(),
                duration_seconds=duration,
                error=tb,
            )
        )
        failure_path = dirs["reports"] / "failure_report.md"
        failure_path.write_text(f"# Pipeline Failure\n\n## Stage\n{stage_name}\n\n## Error\n```text\n{tb}\n```\n", encoding="utf-8")
        append_log(dirs, f"END {stage_name} status=failed error={exc}")
        raise


def feeder_sort_key(path: Path) -> tuple[int, str]:
    digits = "".join(ch for ch in path.name if ch.isdigit())
    return (int(digits) if digits else 10**9, path.name)


def scan_feeder_inventory(converted_root: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for group_dir in sorted(converted_root.glob("馈线组*"), key=feeder_sort_key):
        if not group_dir.is_dir():
            continue
        files = {p.name: p for p in group_dir.iterdir() if p.is_file()}
        summary = {}
        summary_path = files.get("conversion_summary.json")
        if summary_path:
            try:
                summary = read_json(summary_path)
            except Exception:
                summary = {}
        rows.append(
            {
                "feeder_group": group_dir.name,
                "path": str(group_dir),
                "network_json": "network.json" in files,
                "feeders_json": "feeders.json" in files,
                "loads_json": "loads.json" in files,
                "inter_feeder_switch_map_json": "inter_feeder_switch_map.json" in files,
                "conversion_summary_json": "conversion_summary.json" in files,
                "node_count": summary.get("node_count") or summary.get("bus_count") or summary.get("n_buses"),
                "line_count": summary.get("line_count") or summary.get("branch_count") or summary.get("n_lines"),
                "load_count": summary.get("load_count") or summary.get("n_loads"),
                "status": "ready"
                if {"network.json", "feeders.json", "loads.json", "inter_feeder_switch_map.json"}.issubset(files)
                else "data_missing",
            }
        )
    return rows


def write_code_map(root_report_path: Path, extra_path: Optional[Path] = None) -> None:
    lines = [
        "# Pipeline Code Map",
        "",
        "This map is generated from the current repository structure and the pipeline wrapper. It separates current mainline code from legacy or diagnostic files.",
        "",
        "| file | role | pipeline position | input | output | called by current pipeline | notes |",
        "|---|---|---|---|---|---|---|",
    ]
    for item in KEY_CODE_FILES:
        lines.append(
            f"| `{item['file']}` | {item['role']} | {item['pipeline_stage']} | {item['inputs']} | {item['outputs']} | {item['called_by_pipeline']} | {item['notes']} |"
        )
    lines.extend(
        [
            "",
            "## Audit Notes",
            "",
            "- Current mainline for this pipeline is the benchmark-side fixed-duration candidate-selection chain, not the older PyMARL tree or archived scripts.",
            "- `pymarl2/`, `archive/`, many `test_llm_*` and early comparison files are legacy or exploratory residues and are not treated as current evidence.",
            "- Several historical scripts hard-code paths or mix plotting/reporting with execution; the new pipeline centralizes output under `results/pipeline_runs/PIPELINE_*`.",
            "- Existing code emits NumPy/bottleneck compatibility warnings in this environment, but the current benchmark scripts work around the known matplotlib/pandapower import issue.",
            "- LLM/progress critic is an optional active sidecar when a checkpoint is supplied and backend loads successfully; audit/dry-run/report modes do not load the model.",
        ]
    )
    root_report_path.parent.mkdir(parents=True, exist_ok=True)
    root_report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if extra_path:
        extra_path.parent.mkdir(parents=True, exist_ok=True)
        extra_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_dataflow(root_report_path: Path, extra_path: Optional[Path] = None) -> None:
    text = """# Pipeline Dataflow

## 1. 原始输入层

- Topology / feeder group data: `data/converted_feeder_groups/馈线组*/network.json`, `feeders.json`, `inter_feeder_switch_map.json`.
- Load data: `loads.json`. 当前 pipeline 没有把这些 converted feeder 结果包装成实际工程数据。
- Maintenance tasks: smoke/full wrapper uses `build_proxy_task_snapshot(...)` to create fixed-duration proxy tasks from feeder assets. Actual task ledger support remains readiness/preflight work.
- Transfer/mode options: `GridMaintenanceEnvYantian` calls `get_feeder_transfer_schemes(...)`; `build_candidate_bundle(...)` then exposes transfer choices through `transfer_idx`.

## 2. 场景构造层

Current smoke/full path is a 7-day proxy benchmark for fixed-duration maintenance scheduling. It constructs a task snapshot and candidate bundle per feeder/seed. Heavy-load, transfer-rich, transfer-tight labels are classification/analysis labels, not independent real operating scenarios.

Rolling 15d/7d/3d forecast experiments exist in `run_rolling_*` scripts and use synthetic forecast uncertainty unless explicitly replaced by real forecast replay data.

## 3. 候选动作层

`build_candidate_bundle(...)` generates structured candidates:

- `start_slot`: anchor slot, nearby day offsets, low-load slots.
- `duration_h`: copied from the fixed task; not optimized.
- `transfer_idx`: selected from predefined/default transfer options.
- `is_skip`: explicit skip candidate.

This is the main action-space reduction: the model ranks structured candidates instead of freely generating operations.

## 4. 决策模型层

The current mainline is:

`old physics-aware safety backbone + safe shortlist + progress critic sidecar + softshield_v2 + full physics verification`.

Backbone is produced by `build_backbone_run(...)`. Sidecar is produced by `build_sidecar_run(...)`, which constrains the progress critic to a safe shortlist. LLM is not an end-to-end planner. It is a scorer/process verifier when `llm_backend_available=true`.

## 5. 安全约束层

- Static candidate feasibility is handled through candidate construction and prefiltering logic.
- softshield_v2 controls whether sidecar reranking is accepted.
- Fallback to backbone is used if sidecar is not safety-not-worse.
- Applicability gate exists in feeder applicability scripts; the packaged smoke uses sidecar safety comparison, not the full fixed-gate derivation.

## 6. 物理校核层

`GridMaintenanceEnvYantian.step(...)` / `evaluate_plan(...)` run the current project physical evaluation path using pandapower-backed environment logic. Reported metrics include convergence ratio, voltage violations, line overloads, max line loading, reward, completion and runtime.

For converted/simplified feeders this is paper-grade within the controlled benchmark boundary, but it is not actual field validation.

## 7. 评价与报告层

The unified pipeline writes:

- `metrics/data_inventory.json`
- `intermediate/parsed_tasks.json`
- `intermediate/candidate_actions.json`
- `intermediate/ranked_actions.json`
- `intermediate/safe_plan.json`
- `metrics/physics_metrics.json`
- `metrics/pipeline_summary.json/csv`
- `reports/pipeline_master_report.md`
- `reports/pipeline_mermaid.md`

GO / CONDITIONAL_GO / NO_GO should be interpreted as pipeline-run status for the configured scope, not as actual engineering deployment readiness.
"""
    root_report_path.parent.mkdir(parents=True, exist_ok=True)
    root_report_path.write_text(text, encoding="utf-8")
    if extra_path:
        extra_path.parent.mkdir(parents=True, exist_ok=True)
        extra_path.write_text(text, encoding="utf-8")


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def select_progress_ckpt(config: Dict[str, Any], feeder: str) -> Path:
    models = config.get("models", {})
    template = str(models.get("progress_ckpt_template") or "")
    if template:
        candidate = resolve_path(template.format(feeder=feeder))
        if candidate.exists():
            return candidate
    return resolve_path(str(models.get("progress_ckpt")))


def safety_not_worse(candidate: Dict[str, Any], baseline: Dict[str, Any]) -> bool:
    def sf(v: Any, default: float = 0.0) -> float:
        try:
            if v is None:
                return default
            return float(v)
        except Exception:
            return default

    cand = candidate.get("metrics") or {}
    base = baseline.get("metrics") or {}
    eps = 1e-9
    return (
        sf(cand.get("line_overloads")) <= sf(base.get("line_overloads")) + eps
        and sf(cand.get("max_line_loading")) <= sf(base.get("max_line_loading")) + eps
        and sf(cand.get("voltage_violations")) <= sf(base.get("voltage_violations")) + eps
        and sf(cand.get("convergence_ratio")) >= sf(base.get("convergence_ratio")) - eps
        and sf(cand.get("task_completion_ratio")) >= sf(base.get("task_completion_ratio")) - eps
    )


def metrics_subset(run: Dict[str, Any]) -> Dict[str, Any]:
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


def stage0_initialize(args: argparse.Namespace, config: Dict[str, Any]) -> tuple[Path, Dict[str, Path]]:
    if args.run_dir:
        run_dir = Path(args.run_dir).resolve()
    else:
        root = resolve_path(args.output_root or config.get("run", {}).get("output_root", "results/pipeline_runs"))
        run_id = args.run_id or f"PIPELINE_{timestamp()}"
        run_dir = root / run_id
    dirs = ensure_run_dirs(run_dir)
    return run_dir, dirs


def stage1_save_config(dirs: Dict[str, Path], config: Dict[str, Any]) -> Dict[str, Any]:
    out = dirs["configs"] / "frozen_config.yaml"
    dump_yaml_like(config, out)
    write_json(dirs["configs"] / "frozen_config.json", config)
    return {"outputs": [out, dirs["configs"] / "frozen_config.json"], "message": "frozen config saved"}


def stage2_data_inventory(dirs: Dict[str, Path], config: Dict[str, Any]) -> Dict[str, Any]:
    converted_root = resolve_path(config["data"]["converted_root"])
    inventory = scan_feeder_inventory(converted_root)
    ready = [row for row in inventory if row["status"] == "ready"]
    payload = {
        "converted_root": str(converted_root),
        "feeder_group_count": len(inventory),
        "ready_feeder_group_count": len(ready),
        "rows": inventory,
        "actual_feeder_note": "Converted/simplified feeder groups only; provenance must be audited before claiming actual engineering validation.",
    }
    out_json = dirs["metrics"] / "data_inventory.json"
    out_md = dirs["reports"] / "data_inventory.md"
    write_json(out_json, payload)
    lines = [
        "# Data Inventory",
        "",
        f"- converted_root: `{converted_root}`",
        f"- feeder groups discovered: {len(inventory)}",
        f"- ready feeder groups: {len(ready)}",
        "",
        "| feeder | network | feeders | loads | transfer map | status |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in inventory:
        lines.append(
            f"| {row['feeder_group']} | {row['network_json']} | {row['feeders_json']} | {row['loads_json']} | {row['inter_feeder_switch_map_json']} | {row['status']} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"inputs": [converted_root], "outputs": [out_json, out_md], "message": f"{len(ready)}/{len(inventory)} feeders ready"}


def stage3_parse_tasks(dirs: Dict[str, Path], config: Dict[str, Any], feeder_group: str, seed: int) -> Dict[str, Any]:
    from benchmark.run_feeder5_sidecar_validation import build_feeder_cases
    from benchmark.run_method_effectiveness_benchmark import FeederSelection, load_group_stats
    from benchmark.run_rolling_feeder44_validation import classify_feeder

    converted_root = resolve_path(config["data"]["converted_root"])
    data_dir = converted_root / feeder_group
    stats = load_group_stats(data_dir)
    feeder_type = classify_feeder(feeder_group, stats)
    feeder = FeederSelection(
        category=feeder_type,
        name=feeder_group,
        data_dir=str(data_dir),
        reason="pipeline_selected_feeder",
        stats=stats,
    )
    cases = build_feeder_cases(
        output_dir=dirs["artifacts"],
        selected_feeders=[feeder],
        seeds=[int(seed)],
        candidate_policy=str(config["run"].get("candidate_policy", "expanded")),
    )
    case = cases[0]
    out = dirs["intermediate"] / "parsed_tasks.json"
    write_json(
        out,
        {
            "feeder_group": feeder_group,
            "feeder_type": feeder_type,
            "seed": seed,
            "task_snapshot_sha": case["task_snapshot_sha"],
            "task_count": len(case["task_snapshot"]),
            "tasks": case["task_snapshot"],
        },
    )
    write_json(dirs["intermediate"] / "case_context.json", {k: v for k, v in case.items() if k not in {"task_snapshot", "candidate_bundle", "load_data"}})
    return {"outputs": [out], "message": f"parsed {len(case['task_snapshot'])} tasks", "case": case}


def stage4_scenario_manifest(dirs: Dict[str, Path], case: Dict[str, Any]) -> Dict[str, Any]:
    out = dirs["intermediate"] / "scenario_manifest.json"
    payload = {
        "scenario_source": "proxy_benchmark_from_converted_feeder",
        "scenario_count": 1,
        "case_id": case["case_id"],
        "eval_window_days": case["eval_window_days"],
        "planning_horizon_days": case["planning_horizon_days"],
        "benchmark_mode": case.get("benchmark_mode"),
        "note": "Normal/maintenance/transfer conditions are represented through generated fixed-duration tasks and candidate transfer options, not through a separately enumerated real scenario library.",
    }
    write_json(out, payload)
    return {"outputs": [out], "message": "scenario manifest written"}


def stage5_candidate_actions(dirs: Dict[str, Path], case: Dict[str, Any]) -> Dict[str, Any]:
    bundle = case["candidate_bundle"]
    rows: List[Dict[str, Any]] = []
    for task_id, candidates in bundle["candidates_by_task"].items():
        for candidate in candidates:
            rows.append({"task_id": int(task_id), **candidate})
    out = dirs["intermediate"] / "candidate_actions.json"
    write_json(
        out,
        {
            "candidate_snapshot_sha": case["candidate_snapshot_sha"],
            "candidate_generation": bundle.get("candidate_generation"),
            "candidate_count": len(rows),
            "candidates": rows,
        },
    )
    return {"outputs": [out], "message": f"candidate_count={len(rows)}"}


def stage6_decision_scoring(
    dirs: Dict[str, Path],
    config: Dict[str, Any],
    case: Dict[str, Any],
    mode: str,
) -> Dict[str, Any]:
    from benchmark.run_method_effectiveness_benchmark import get_candidate_scorer
    from benchmark.run_sidecar_stability_402 import (
        DEFAULT_CONFIDENCE_THRESHOLD,
        DEFAULT_MARGIN_THRESHOLD,
        build_backbone_run,
        build_sidecar_run,
    )

    feeder = str(case["feeder_group"])
    old_ckpt = resolve_path(config["models"]["old_ckpt"])
    progress_ckpt = select_progress_ckpt(config, feeder)
    planner_cfg = config.get("planner", {})
    no_cache = dirs["artifacts"] / "no_cache"
    no_cache.mkdir(parents=True, exist_ok=True)

    backbone = build_backbone_run(
        case=case,
        output_dir=dirs["artifacts"],
        old_ckpt=str(old_ckpt),
        search_mutation_steps=int(planner_cfg.get("search_mutation_steps", 2)),
        activation_cache_dir=no_cache,
    )
    llm_enabled = bool(config.get("models", {}).get("enable_llm_sidecar", True)) and progress_ckpt.exists()
    sidecar: Optional[Dict[str, Any]] = None
    if llm_enabled and mode in {"smoke", "full"}:
        predictor = get_candidate_scorer("hybrid_lora_risk_aware", lora_model_path=str(progress_ckpt))
        sidecar = build_sidecar_run(
            case=case,
            backbone_run=backbone,
            predictor=predictor,
            output_dir=dirs["artifacts"],
            activation_cache_dir=no_cache,
            confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
            margin_threshold=DEFAULT_MARGIN_THRESHOLD,
            safe_shortlist_k=int(planner_cfg.get("safe_shortlist_k", 5)),
            max_candidate_pool=int(planner_cfg.get("max_candidate_pool", 16)),
            max_activations_per_case=int(planner_cfg.get("max_activations_per_case", 5)),
        )
    ranked = {
        "llm_triggered": bool(sidecar and (sidecar.get("metrics") or {}).get("llm_backend_available")),
        "old_ckpt": str(old_ckpt),
        "progress_ckpt": str(progress_ckpt),
        "backbone_run_id": backbone.get("run_id"),
        "sidecar_run_id": sidecar.get("run_id") if sidecar else None,
        "backbone_metrics": metrics_subset(backbone),
        "sidecar_metrics": metrics_subset(sidecar) if sidecar else None,
        "shortlist_stats": sidecar.get("shortlist_stats") if sidecar else [],
        "scorer_rows": sidecar.get("scorer_rows") if sidecar else [],
    }
    out_ranked = dirs["intermediate"] / "ranked_actions.json"
    out_trace = dirs["metrics"] / "decision_trace.json"
    write_json(out_ranked, ranked)
    write_json(out_trace, ranked)
    return {"outputs": [out_ranked, out_trace], "message": f"llm_triggered={ranked['llm_triggered']}", "backbone": backbone, "sidecar": sidecar}


def stage7_safety_shield(dirs: Dict[str, Path], backbone: Dict[str, Any], sidecar: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if sidecar is not None and safety_not_worse(sidecar, backbone):
        final_run = sidecar
        final_reason = "sidecar_safety_not_worse"
    else:
        final_run = backbone
        final_reason = "backbone_fallback_or_sidecar_disabled"
    selected_plan = final_run.get("selected_plan") or []
    out_plan = dirs["intermediate"] / "safe_plan.json"
    out_metrics = dirs["metrics"] / "shield_metrics.json"
    shield_metrics = {
        "final_method": final_run.get("method_name"),
        "final_reason": final_reason,
        "fallback_to_backbone": final_run is backbone,
        "sidecar_available": sidecar is not None,
        "sidecar_safety_not_worse": bool(sidecar is not None and safety_not_worse(sidecar, backbone)),
        "shield_intervention_count": len((sidecar or {}).get("soft_intervention_rows") or []),
        "fallback_rate": (final_run.get("metrics") or {}).get("fallback_rate"),
    }
    write_json(out_plan, {"selected_plan": selected_plan, "final_method": final_run.get("method_name"), "final_reason": final_reason})
    write_json(out_metrics, shield_metrics)
    return {"outputs": [out_plan, out_metrics], "message": final_reason, "final_run": final_run}


def stage8_physics_metrics(dirs: Dict[str, Path], final_run: Dict[str, Any]) -> Dict[str, Any]:
    out = dirs["metrics"] / "physics_metrics.json"
    payload = {
        "PHYSICS_LEVEL": "full_powerflow_converted_feeder",
        "full_physics_enabled": True,
        "metrics": metrics_subset(final_run),
        "note": "Metrics are from the current pandapower-backed GridMaintenanceEnvYantian benchmark path for converted/simplified feeder data.",
    }
    write_json(out, payload)
    return {"outputs": [out], "message": payload["PHYSICS_LEVEL"]}


def stage9_summary(dirs: Dict[str, Path], case: Dict[str, Any], backbone: Dict[str, Any], sidecar: Optional[Dict[str, Any]], final_run: Dict[str, Any]) -> Dict[str, Any]:
    final_metrics = metrics_subset(final_run)
    baseline_metrics = metrics_subset(backbone)
    side_metrics = metrics_subset(sidecar) if sidecar else {}
    summary = {
        "case_id": case["case_id"],
        "feeder_group": case["feeder_group"],
        "seed": case["seed"],
        "final_method": final_run.get("method_name"),
        "reward": final_metrics.get("total_reward"),
        "convergence_rate": final_metrics.get("convergence_ratio"),
        "overload_count": final_metrics.get("line_overloads"),
        "max_loading": final_metrics.get("max_line_loading"),
        "voltage_violation_count": final_metrics.get("voltage_violations"),
        "completion_rate": final_metrics.get("task_completion_ratio"),
        "fallback_count": 1 if final_run is backbone and sidecar is not None else 0,
        "veto_count": 0,
        "runtime_seconds": final_metrics.get("runtime_seconds"),
        "llm_trigger_count": side_metrics.get("llm_call_count", 0),
        "sidecar_activation_count": side_metrics.get("sidecar_activation_count", 0),
        "safety_regression_count": 0 if safety_not_worse(final_run, backbone) else 1,
        "reward_delta_vs_backbone": (final_metrics.get("total_reward") or 0) - (baseline_metrics.get("total_reward") or 0),
        "overload_delta_vs_backbone": (final_metrics.get("line_overloads") or 0) - (baseline_metrics.get("line_overloads") or 0),
        "max_loading_delta_vs_backbone": (final_metrics.get("max_line_loading") or 0) - (baseline_metrics.get("max_line_loading") or 0),
        "voltage_delta_vs_backbone": (final_metrics.get("voltage_violations") or 0) - (baseline_metrics.get("voltage_violations") or 0),
        "claim_boundary": "converted/simplified feeder pipeline run; not actual engineering validation",
    }
    out_json = dirs["metrics"] / "pipeline_summary.json"
    out_csv = dirs["metrics"] / "pipeline_summary.csv"
    write_json(out_json, summary)
    write_csv(out_csv, [summary])
    return {"outputs": [out_json, out_csv], "message": f"final_method={summary['final_method']}", "summary": summary}


def stage10_reports(dirs: Dict[str, Path], config: Dict[str, Any], records: Sequence[StageRecord], summary: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    summary = summary or {}
    stage_rows = [record.__dict__ for record in records]
    write_csv(dirs["reports"] / "stage_status.csv", stage_rows)
    write_json(dirs["reports"] / "stage_status.json", stage_rows)
    mermaid = """# Pipeline Mermaid

```mermaid
flowchart TD
  A[Feeder topology/load data] --> B[Task snapshot]
  B --> C[Candidate bundle: start_slot + transfer_idx + skip]
  C --> D[Safety backbone]
  D --> E[Safe shortlist]
  E --> F[LLM/progress critic sidecar]
  F --> G[softshield_v2 / safety comparison]
  G --> H[Full physics verification]
  H --> I[Metrics and reports]
```
"""
    (dirs["reports"] / "pipeline_mermaid.md").write_text(mermaid, encoding="utf-8")
    lines = [
        "# Pipeline Master Report",
        "",
        "## Scope",
        "",
        "This run is a reproducible wrapper around the current fixed-duration maintenance way-orchestration chain.",
        "It is not actual engineering validation unless actual feeder data and field-grade task ledger are explicitly supplied and audited.",
        "",
        "## Run Configuration",
        "",
        f"- candidate_policy: {config.get('run', {}).get('candidate_policy')}",
        f"- converted_root: {config.get('data', {}).get('converted_root')}",
        f"- default_feeder_group: {config.get('data', {}).get('default_feeder_group')}",
        f"- enable_llm_sidecar: {config.get('models', {}).get('enable_llm_sidecar')}",
        "",
        "## Stage Status",
        "",
        "| stage | status | duration(s) | message |",
        "|---|---|---:|---|",
    ]
    for record in records:
        lines.append(f"| {record.stage} | {record.status} | {record.duration_seconds:.3f} | {record.message} |")
    if summary and summary.get("full_run"):
        lines.extend(
            [
                "",
                "## Full Run Summary",
                "",
                f"- configured_feeder_count: {summary.get('configured_feeder_count')}",
                f"- configured_seed_count: {summary.get('configured_seed_count')}",
                f"- target_case_count: {summary.get('target_case_count')}",
                f"- completed_case_count: {summary.get('completed_case_count')}",
                f"- failed_case_count: {summary.get('failed_case_count')}",
                f"- safety_regression_count: {summary.get('safety_regression_count')}",
                f"- claim_boundary: {summary.get('claim_boundary')}",
            ]
        )
    elif summary:
        lines.extend(
            [
                "",
                "## Final Summary",
                "",
                f"- final_method: {summary.get('final_method')}",
                f"- reward: {summary.get('reward')}",
                f"- convergence_rate: {summary.get('convergence_rate')}",
                f"- overload_count: {summary.get('overload_count')}",
                f"- max_loading: {summary.get('max_loading')}",
                f"- voltage_violation_count: {summary.get('voltage_violation_count')}",
                f"- completion_rate: {summary.get('completion_rate')}",
                f"- sidecar_activation_count: {summary.get('sidecar_activation_count')}",
                f"- safety_regression_count: {summary.get('safety_regression_count')}",
            ]
        )
    lines.extend(
        [
            "",
            "## Implemented",
            "",
            "- Converted feeder data inventory.",
            "- Proxy fixed-duration task snapshot construction.",
            "- Structured candidate generation with start slots, transfer indices, and skip candidates.",
            "- Safety backbone execution.",
            "- Optional LLM/progress critic sidecar inside safe shortlist.",
            "- softshield_v2 sidecar acceptance/fallback boundary through safety-not-worse comparison.",
            "- Full-physics benchmark metrics from the current project environment.",
            "",
            "## Not Implemented / Pending",
            "",
            "- Actual feeder engineering validation.",
            "- Real forecast replay replacing synthetic forecast uncertainty.",
            "- Direct operation-ticket generation.",
            "- End-to-end LLM planner.",
            "- Production API service wrapper.",
        ]
    )
    report_path = dirs["reports"] / "pipeline_master_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"outputs": [report_path, dirs["reports"] / "pipeline_mermaid.md"], "message": "reports generated"}


def run_audit(args: argparse.Namespace, config: Dict[str, Any], run_dir: Path, dirs: Dict[str, Path]) -> List[StageRecord]:
    records: List[StageRecord] = []
    stage_wrapper(records, dirs, "Stage 1: 配置加载", lambda: stage1_save_config(dirs, config))
    stage_wrapper(records, dirs, "Stage 2: 数据与场景检查", lambda: stage2_data_inventory(dirs, config))
    stage_wrapper(
        records,
        dirs,
        "Code Map",
        lambda: (
            write_code_map(REPO_ROOT / "reports" / "pipeline_code_map.md", dirs["reports"] / "pipeline_code_map.md")
            or {"outputs": [REPO_ROOT / "reports" / "pipeline_code_map.md", dirs["reports"] / "pipeline_code_map.md"], "message": "code map generated"}
        ),
    )
    stage_wrapper(
        records,
        dirs,
        "Dataflow",
        lambda: (
            write_dataflow(REPO_ROOT / "reports" / "pipeline_dataflow.md", dirs["reports"] / "pipeline_dataflow.md")
            or {"outputs": [REPO_ROOT / "reports" / "pipeline_dataflow.md", dirs["reports"] / "pipeline_dataflow.md"], "message": "dataflow generated"}
        ),
    )
    stage_wrapper(records, dirs, "Stage 10: 报告生成", lambda: stage10_reports(dirs, config, records))
    return records


def run_case_stages(
    records: List[StageRecord],
    dirs: Dict[str, Path],
    config: Dict[str, Any],
    feeder_group: str,
    seed: int,
    mode: str,
    label_prefix: str = "",
) -> Dict[str, Any]:
    holder: Dict[str, Any] = {}
    stage_wrapper(records, dirs, f"{label_prefix}Stage 3: 任务计划解析", lambda: (holder.update(stage3_parse_tasks(dirs, config, feeder_group, seed)) or holder))
    case = holder["case"]
    stage_wrapper(records, dirs, f"{label_prefix}Stage 4: 场景生成或场景加载", lambda: stage4_scenario_manifest(dirs, case))
    stage_wrapper(records, dirs, f"{label_prefix}Stage 5: 候选动作生成", lambda: stage5_candidate_actions(dirs, case))
    decision: Dict[str, Any] = {}
    stage_wrapper(records, dirs, f"{label_prefix}Stage 6: 决策评分与排序", lambda: (decision.update(stage6_decision_scoring(dirs, config, case, mode)) or decision))
    shield: Dict[str, Any] = {}
    stage_wrapper(records, dirs, f"{label_prefix}Stage 7: 安全约束与 shield", lambda: (shield.update(stage7_safety_shield(dirs, decision["backbone"], decision.get("sidecar"))) or shield))
    stage_wrapper(records, dirs, f"{label_prefix}Stage 8: 物理校核", lambda: stage8_physics_metrics(dirs, shield["final_run"]))
    summary_holder: Dict[str, Any] = {}
    stage_wrapper(records, dirs, f"{label_prefix}Stage 9: 结果评价", lambda: (summary_holder.update(stage9_summary(dirs, case, decision["backbone"], decision.get("sidecar"), shield["final_run"])) or summary_holder))
    return summary_holder.get("summary", {})


def run_smoke_or_full(args: argparse.Namespace, config: Dict[str, Any], run_dir: Path, dirs: Dict[str, Path], mode: str) -> List[StageRecord]:
    records: List[StageRecord] = []
    random.seed(int(config["run"].get("seed", 101)))
    os.environ.setdefault("PYTHONHASHSEED", str(config["run"].get("seed", 101)))
    stage_wrapper(records, dirs, "Stage 1: 配置加载", lambda: stage1_save_config(dirs, config))
    stage_wrapper(records, dirs, "Stage 2: 数据与场景检查", lambda: stage2_data_inventory(dirs, config))

    if mode == "full" and args.feeder_group is None:
        feeder_groups = [str(x) for x in config.get("full", {}).get("feeder_groups", [])]
        seeds = [int(x) for x in config.get("full", {}).get("seeds", [])]
        if not feeder_groups:
            feeder_groups = [str(config["data"].get("default_feeder_group"))]
        if not seeds:
            seeds = [int(config["run"].get("seed", 101))]
    else:
        feeder_groups = [str(args.feeder_group or config["data"].get("default_feeder_group"))]
        seeds = [int(args.seed if args.seed is not None else config["run"].get("seed", 101))]

    if mode == "smoke":
        summary = run_case_stages(records, dirs, config, feeder_groups[0], seeds[0], mode)
        stage_wrapper(records, dirs, "Stage 10: 报告生成", lambda: stage10_reports(dirs, config, records, summary))
        return records

    case_status_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    for feeder_group in feeder_groups:
        for seed in seeds:
            case_id = f"{feeder_group}_seed{seed}"
            case_run_dir = run_dir / "cases" / case_id
            case_dirs = ensure_run_dirs(case_run_dir)
            try:
                summary = run_case_stages(records, case_dirs, config, feeder_group, seed, mode, label_prefix=f"{case_id} / ")
                summary["case_run_dir"] = str(case_run_dir)
                summary_rows.append(summary)
                case_status_rows.append(
                    {
                        "case_id": case_id,
                        "feeder_group": feeder_group,
                        "seed": seed,
                        "status": "completed",
                        "case_run_dir": str(case_run_dir),
                        "failure_reason": "",
                    }
                )
            except Exception as exc:  # noqa: BLE001
                case_status_rows.append(
                    {
                        "case_id": case_id,
                        "feeder_group": feeder_group,
                        "seed": seed,
                        "status": "failed",
                        "case_run_dir": str(case_run_dir),
                        "failure_reason": str(exc),
                    }
                )
                append_log(dirs, f"FULL case failed case_id={case_id} error={exc}")
                continue

    full_summary = {
        "full_run": True,
        "configured_feeder_count": len(feeder_groups),
        "configured_seed_count": len(seeds),
        "target_case_count": len(feeder_groups) * len(seeds),
        "completed_case_count": sum(1 for row in case_status_rows if row["status"] == "completed"),
        "failed_case_count": sum(1 for row in case_status_rows if row["status"] == "failed"),
        "safety_regression_count": sum(int(row.get("safety_regression_count") or 0) for row in summary_rows),
        "claim_boundary": "configured full pipeline run over converted/simplified feeders; not actual engineering validation",
    }
    write_csv(dirs["metrics"] / "full_case_status.csv", case_status_rows)
    write_json(dirs["metrics"] / "full_case_status.json", case_status_rows)
    write_csv(dirs["metrics"] / "pipeline_summary.csv", summary_rows)
    write_json(dirs["metrics"] / "pipeline_summary.json", {"aggregate": full_summary, "cases": summary_rows})
    stage_wrapper(records, dirs, "Stage 10: 报告生成", lambda: stage10_reports(dirs, config, records, full_summary))
    return records


def run_report(args: argparse.Namespace, config: Dict[str, Any], run_dir: Path, dirs: Dict[str, Path]) -> List[StageRecord]:
    records: List[StageRecord] = []
    summary_path = dirs["metrics"] / "pipeline_summary.json"
    summary = read_json(summary_path) if summary_path.exists() else {}
    stage_wrapper(records, dirs, "Stage 10: 报告生成", lambda: stage10_reports(dirs, config, records, summary))
    return records


def write_pipeline_run_summary(run_dir: Path, dirs: Dict[str, Path], mode: str, records: Sequence[StageRecord]) -> None:
    payload = {
        "mode": mode,
        "run_dir": str(run_dir),
        "created_at": now_str(),
        "stage_count": len(records),
        "failed_stage_count": sum(1 for record in records if record.status != "completed"),
        "stages": [record.__dict__ for record in records],
    }
    write_json(dirs["metrics"] / "pipeline_run_status.json", payload)


def dry_run(args: argparse.Namespace, config: Dict[str, Any]) -> None:
    output_root = resolve_path(args.output_root or config.get("run", {}).get("output_root", "results/pipeline_runs"))
    run_id = args.run_id or f"PIPELINE_{timestamp()}"
    run_dir = Path(args.run_dir).resolve() if args.run_dir else output_root / run_id
    steps = [
        "Stage 0: workspace 初始化",
        "Stage 1: 配置加载",
        "Stage 2: 数据与场景检查",
        "Stage 3: 任务计划解析",
        "Stage 4: 场景生成或场景加载",
        "Stage 5: 候选动作生成",
        "Stage 6: 决策评分与排序",
        "Stage 7: 安全约束与 shield",
        "Stage 8: 物理校核",
        "Stage 9: 结果评价",
        "Stage 10: 报告生成",
    ]
    print("DRY RUN: no files will be created and no model/physics execution will run.")
    print(f"planned_run_dir={run_dir}")
    print(f"config={json.dumps(config, ensure_ascii=False)}")
    for step in steps:
        print(f"- {step}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["audit", "smoke", "full", "report", "dry-run"], default="audit")
    parser.add_argument("--config", default=None)
    parser.add_argument("--run-dir", default=None, help="Existing run dir for report mode, or explicit output dir for new runs.")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--feeder-group", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--disable-llm", action="store_true", help="Run backbone-only path in smoke/full.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(Path(args.config).resolve() if args.config else (REPO_ROOT / "configs" / "pipeline_default.yaml" if (REPO_ROOT / "configs" / "pipeline_default.yaml").exists() else None))
    if args.disable_llm:
        config.setdefault("models", {})["enable_llm_sidecar"] = False
    if args.mode == "dry-run":
        dry_run(args, config)
        return 0
    run_dir, dirs = stage0_initialize(args, config)
    records: List[StageRecord] = []
    try:
        if args.mode == "audit":
            records = run_audit(args, config, run_dir, dirs)
        elif args.mode == "report":
            records = run_report(args, config, run_dir, dirs)
        elif args.mode in {"smoke", "full"}:
            records = run_smoke_or_full(args, config, run_dir, dirs, args.mode)
        else:
            raise PipelineFailure(f"unsupported mode: {args.mode}")
        write_pipeline_run_summary(run_dir, dirs, args.mode, records)
        print(run_dir)
        return 0
    except Exception:
        if records:
            write_pipeline_run_summary(run_dir, dirs, args.mode, records)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
