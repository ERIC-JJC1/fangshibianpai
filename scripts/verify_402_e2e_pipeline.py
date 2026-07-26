#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit and smoke-verify the 402 end-to-end maintenance orchestration pipeline.

This script is intentionally an audit wrapper.  It does not rewrite planner,
shield, backend, or physics logic.  It gathers code/file evidence, constructs a
minimal 402 task/candidate case through existing project entry points, and then
tries a one-seed planner smoke run through the existing 402 sidecar runner.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DN_DIR = PROJECT_ROOT / "DN_Maintenance"
LLM_DIR = PROJECT_ROOT / "LLM_GP_Project"
PREV_AUDIT_DIR = PROJECT_ROOT / "reports" / "402_qwen_glm_replacement_audit_20260520_110545"
DEFAULT_GLM_BEST_MODEL = PROJECT_ROOT / "reports" / "glm4_9b_lora_20260513_194806" / "training" / "glm_lora_formal" / "best_model"
DEFAULT_SOURCE_REPORT = PROJECT_ROOT / "reports" / "402_closure_vNext_20260429_170152"

KEYWORDS = [
    "402",
    "yantian",
    "yantian_402",
    "feeder",
    "task",
    "maintenance",
    "task_library",
    "task_definition",
    "candidate",
    "candidate_actions",
    "transfer",
    "transfer_options",
    "transfer_idx",
    "start_slot",
    "duration",
    "planner",
    "replay",
    "scheduler",
    "local_execution_planner",
    "run_method_effectiveness_benchmark",
    "run_backbone_sidecar_402",
    "softshield",
    "softshield_v2",
    "shield",
    "gate",
    "fallback",
    "veto",
    "full_physics",
    "physics",
    "powerflow",
    "voltage",
    "overload",
    "max_loading",
    "sample_bank",
    "llm_sample_bank",
    "critic_v2",
    "progress_critic",
    "scorer",
    "risk",
    "AUC",
    "Qwen",
    "qwen",
    "GLM",
    "glm",
    "glm4",
    "glm-4",
    "zai-org/glm-4-9b-chat-hf",
    "LoRA",
    "lora",
    "best_model",
    "activation_rate",
    "selected_non_backbone_count",
]

STAGES = [
    "stage0_402_data_origin",
    "stage1_sample_preparation",
    "stage2_task_library",
    "stage3_candidate_generation",
    "stage4_full_physics_label",
    "stage5_qwen_framework",
    "stage6_glm_replacement",
    "stage7_planner_replay",
    "stage8_planner_physics_validation",
    "stage9_e2e_usage",
]


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    try:
        import numpy as np  # type: ignore

        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.bool_):
            return bool(value)
    except Exception:
        pass
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Optional[Sequence[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: List[str] = []
        seen = set()
        for row in rows:
            for key in row.keys():
                if key not in seen:
                    seen.add(key)
                    keys.append(key)
        fieldnames = keys
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows([{k: _json_safe(v) for k, v in row.items()} for row in rows])


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        out = float(value)
        if out != out or out in (float("inf"), float("-inf")):
            return default
        return out
    except Exception:
        return default


def run_cmd(cmd: Sequence[str], cwd: Path = PROJECT_ROOT, timeout: int = 600) -> Tuple[int, str]:
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(cwd),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout
    except subprocess.TimeoutExpired as exc:
        return 124, (exc.stdout or "") + f"\nTIMEOUT after {timeout}s\n"
    except Exception as exc:
        return 1, f"{type(exc).__name__}: {exc}"


def infer_stage(path: str, line: str) -> str:
    low = f"{path} {line}".lower()
    if "yantian_402" in low or "network" in low or "load_network_data" in low:
        return "stage0_402_data_origin"
    if "sample_bank" in low or "critic_v2" in low or "dataset" in low or "train" in low:
        return "stage1_sample_preparation"
    if "task_library" in low or "generate_yantian_maintenance_tasks" in low or "duration_h" in low:
        return "stage2_task_library"
    if "candidate" in low or "transfer_idx" in low or "start_slot" in low:
        return "stage3_candidate_generation"
    if "full_physics" in low or "evaluate_plan" in low or "gridmaintenanceenv" in low or "power_flow" in low:
        return "stage4_full_physics_label"
    if "qwen" in low:
        return "stage5_qwen_framework"
    if "glm" in low or "zai-org" in low:
        return "stage6_glm_replacement"
    if "planner" in low or "replay" in low or "softshield" in low:
        return "stage7_planner_replay"
    if "voltage" in low or "overload" in low or "max_loading" in low:
        return "stage8_planner_physics_validation"
    return "stage9_e2e_usage"


def evidence_strength(path: str, line: str) -> str:
    low = f"{path} {line}".lower()
    strong_markers = [
        "def build_cases",
        "def build_candidate_bundle",
        "def evaluate_plan",
        "def run_sidecar_case",
        "class glm4progresscriticbackend",
        "class contrastivediscriminatorservice",
        "generate_yantian_maintenance_tasks",
        "gridmaintenanceenvyantian",
    ]
    if any(marker in low for marker in strong_markers):
        return "strong"
    if path.endswith(".py") or path.endswith(".json") or path.endswith(".csv"):
        return "medium"
    return "weak"


def search_inventory(out_dir: Path, max_hits_per_keyword: int = 80) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    rg_base = [
        "rg",
        "-n",
        "--no-heading",
        "--glob",
        "!DN_Maintenance/venv/**",
        "--glob",
        "!**/__pycache__/**",
        "--glob",
        "!reports/**/runs/**",
        "--glob",
        "!reports/**/snapshots/**",
        "--glob",
        "!reports/**/trace/**",
        "--glob",
        "!reports/**/plots/**",
        "--max-filesize",
        "2M",
    ]
    for keyword in KEYWORDS:
        code, output = run_cmd([*rg_base, keyword, "."], timeout=60)
        lines = [line for line in output.splitlines() if line.strip()][:max_hits_per_keyword]
        if not lines:
            rows.append(
                {
                    "keyword": keyword,
                    "file_path": "NOT_FOUND",
                    "line_number_or_count": 0,
                    "representative_lines": "",
                    "inferred_role": "not_found",
                    "related_stage": "unknown",
                    "is_mainline_candidate": "uncertain",
                    "evidence_strength": "weak",
                    "reason": "rg returned no hits in searched scope",
                }
            )
            continue
        for item in lines:
            parts = item.split(":", 2)
            if len(parts) == 3:
                file_path, line_no, line = parts
            else:
                file_path, line_no, line = parts[0], "", item
            stage = infer_stage(file_path, line)
            strength = evidence_strength(file_path, line)
            mainline = "yes" if strength == "strong" and "benchmark/" in file_path else ("uncertain" if strength != "weak" else "no")
            rows.append(
                {
                    "keyword": keyword,
                    "file_path": file_path,
                    "line_number_or_count": line_no,
                    "representative_lines": line[:400],
                    "inferred_role": stage.replace("stage", "stage "),
                    "related_stage": stage,
                    "is_mainline_candidate": mainline,
                    "evidence_strength": strength,
                    "reason": "matched keyword through rg; role inferred from path and line content",
                }
            )
    write_csv(out_dir / "tables" / "search_hit_inventory.csv", rows)
    return rows


def path_exists_rows(paths: Iterable[Path]) -> List[Dict[str, Any]]:
    rows = []
    for path in paths:
        rows.append(
            {
                "path": str(path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path),
                "exists": path.exists(),
                "is_file": path.is_file(),
                "is_dir": path.is_dir(),
                "size_bytes": path.stat().st_size if path.exists() and path.is_file() else "",
                "sha256": sha256_text(path.read_text(encoding="utf-8", errors="ignore"))[:16] if path.exists() and path.is_file() and path.stat().st_size < 2_000_000 else "",
            }
        )
    return rows


def audit_stage0(out_dir: Path) -> Dict[str, Any]:
    files = [
        DN_DIR / "yantian_402_net_with_impedance_and_loads.json",
        DN_DIR / "yantian_402_net.json",
        DN_DIR / "yantian_402_feeders.json",
        DN_DIR / "yantian_402_inter_feeder_switch_map.json",
        DN_DIR / "yantian_402_loads.json",
        DN_DIR / "task_library.json",
        DN_DIR / "backup" / "yantian_402_net.json",
        DN_DIR / "backup" / "yantian_402_loads.json",
    ]
    rows = path_exists_rows(files)
    network_counts: Dict[str, Any] = {}
    try:
        sys.path.insert(0, str(DN_DIR))
        sys.path.insert(0, str(PROJECT_ROOT))
        from utils.data_utils import load_network_data  # type: ignore

        net, feeders, feeder_map, root_nodes, load_data = load_network_data(str(DN_DIR))
        network_counts = {
            "bus_count": int(len(net.bus)) if net is not None else None,
            "line_count": int(len(net.line)) if net is not None else None,
            "switch_count": int(len(net.switch)) if net is not None else None,
            "feeder_count": int(len(feeders or [])),
            "feeder_map_count": int(len(feeder_map or {})),
            "root_node_count": int(len(root_nodes or [])),
            "load_record_count": int(len(load_data or {})) if isinstance(load_data, dict) else int(len(load_data or [])),
            "loader": "DN_Maintenance/utils/data_utils.py::load_network_data",
            "status": "loaded",
        }
    except Exception as exc:
        network_counts = {"status": "load_failed", "error": f"{type(exc).__name__}: {exc}"}
    rows.append({"path": "DN_Maintenance/load_network_data_runtime", **network_counts})
    write_csv(out_dir / "tables" / "stage0_402_data_inventory.csv", rows)
    text = [
        "# Stage 0: 402 network / feeder 数据来源审计",
        "",
        "## 结论边界",
        "",
        "- 402 主流程默认从 `DN_Maintenance/` 读取 `yantian_402_*` bundle；`load_network_data` 会优先查找 `network.json`，否则查找 `yantian_402_net_with_impedance_and_loads.json` / `yantian_402_net.json`。",
        "- 这些文件是项目内的 402/yantian 转换 bundle；本审计不能单独证明其为现场原始馈线，只能证明它们是当前 402 planner 的真实输入。",
        "",
        "## Runtime load evidence",
        "",
        f"```json\n{json.dumps(network_counts, ensure_ascii=False, indent=2)}\n```",
    ]
    (out_dir / "reports" / "stage0_402_data_origin_audit.md").write_text("\n".join(text), encoding="utf-8")
    return network_counts


def _count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def audit_stage1(out_dir: Path) -> Dict[str, Any]:
    candidates = [
        PROJECT_ROOT / "reports" / "llm_sample_bank_402_xlarge_20260421",
        PROJECT_ROOT / "reports" / "glm4_9b_lora_20260513_194806" / "dataset",
        PROJECT_ROOT / "reports" / "glm4_9b_lora_20260513_194806" / "scorer",
        PROJECT_ROOT / "reports" / "402_glm9b_finetune_audit_20260520_103204",
    ]
    rows: List[Dict[str, Any]] = []
    for path in candidates:
        if path.exists():
            files = list(path.rglob("*"))
            rows.append(
                {
                    "artifact": str(path.relative_to(PROJECT_ROOT)),
                    "exists": True,
                    "file_count": sum(1 for p in files if p.is_file()),
                    "jsonl_rows_train": _count_jsonl(path / "glm_pair_samples_train.jsonl"),
                    "jsonl_rows_val": _count_jsonl(path / "glm_pair_samples_val.jsonl"),
                    "jsonl_rows_test": _count_jsonl(path / "glm_pair_samples_test.jsonl"),
                    "main_role": "sample_bank_or_glm_dataset",
                }
            )
        else:
            rows.append({"artifact": str(path.relative_to(PROJECT_ROOT)), "exists": False, "main_role": "not_found"})
    summary = read_json(PROJECT_ROOT / "reports" / "glm4_9b_lora_20260513_194806" / "dataset" / "glm_train_val_test_summary.json", {})
    if summary:
        rows.append({"artifact": "glm_train_val_test_summary.json", "exists": True, **summary})
    write_csv(out_dir / "tables" / "stage1_sample_inventory.csv", rows)

    label_rows: List[Dict[str, Any]] = []
    for split in ["train", "val", "test"]:
        path = PROJECT_ROOT / "reports" / "glm4_9b_lora_20260513_194806" / "dataset" / f"glm_pair_samples_{split}.jsonl"
        labels = Counter()
        seeds = Counter()
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    labels[str(item.get("hard_negative_type", item.get("label", "unknown")))] += 1
                    seeds[str(item.get("seed", "unknown"))] += 1
        label_rows.append({"split": split, "row_count": sum(labels.values()), "label_distribution": json.dumps(labels, ensure_ascii=False), "seed_distribution": json.dumps(seeds, ensure_ascii=False)})
    write_csv(out_dir / "tables" / "stage1_label_distribution.csv", label_rows)

    leakage_rows = []
    split_seeds: Dict[str, set] = {}
    for row in label_rows:
        dist = json.loads(row.get("seed_distribution", "{}"))
        split_seeds[row["split"]] = set(dist.keys())
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = sorted(split_seeds.get(a, set()) & split_seeds.get(b, set()))
        leakage_rows.append({"split_a": a, "split_b": b, "seed_overlap": ",".join(overlap), "leakage_flag": bool(overlap)})
    write_csv(out_dir / "tables" / "stage1_leakage_audit.csv", leakage_rows)
    text = [
        "# Stage 1: 场景与样本制备审计",
        "",
        "- 402 GLM 数据集的直接证据位于 `reports/glm4_9b_lora_20260513_194806/dataset/`。",
        "- 当前可审计到 train/val/test JSONL；其标签由历史 sidecar intervention/full-physics 后果转成 critic_v2 pair 样本。",
        "- 是否存在更早 Qwen 样本库：见 `reports/llm_sample_bank_402_xlarge_20260421`，但本脚本只确认文件/目录存在和行数，不把它自动等同于当前 GLM 训练数据。",
        "",
        "## Leakage audit",
        "",
        "以 seed 交集做快速泄漏审计；更严格的 case_id/candidate_id 泄漏需要下一轮重建完整样本 manifest。",
    ]
    (out_dir / "reports" / "stage1_sample_preparation_audit.md").write_text("\n".join(text), encoding="utf-8")
    return {"sample_rows": rows, "label_rows": label_rows, "leakage_rows": leakage_rows}


def build_minimal_case(out_dir: Path, seed: int = 11) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    try:
        sys.path.insert(0, str(DN_DIR))
        sys.path.insert(0, str(PROJECT_ROOT))
        sys.path.insert(0, str(LLM_DIR))
        from benchmark.evaluate_framework_upgrade import build_cases  # type: ignore

        cases = build_cases(str(DN_DIR), [seed], "expanded")
        if not cases:
            return None, "build_cases returned no case"
        case = cases[0]
        (out_dir / "intermediate").mkdir(exist_ok=True, parents=True)
        write_json(out_dir / "intermediate" / "seed11_task_snapshot.json", case.get("task_snapshot", []))
        write_json(out_dir / "intermediate" / "seed11_candidate_bundle.json", case.get("candidate_bundle", {}))
        manifest = {
            "case_id": case.get("case_id"),
            "system_name": case.get("system_name"),
            "seed": case.get("seed"),
            "task_count": len(case.get("task_snapshot", [])),
            "candidate_task_count": len((case.get("candidate_bundle") or {}).get("candidates_by_task", {})),
            "candidate_count": sum(len(v) for v in (case.get("candidate_bundle") or {}).get("candidates_by_task", {}).values()),
            "task_snapshot_sha": case.get("task_snapshot_sha"),
            "candidate_snapshot_sha": case.get("candidate_snapshot_sha"),
            "eval_total_slots": case.get("eval_total_slots"),
            "planning_horizon_days": case.get("planning_horizon_days"),
            "eval_window_days": case.get("eval_window_days"),
        }
        write_json(out_dir / "intermediate" / "seed11_case_manifest.json", manifest)
        return case, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def audit_stage2_3(out_dir: Path, case: Optional[Dict[str, Any]], build_error: Optional[str]) -> None:
    task_rows: List[Dict[str, Any]] = []
    field_rows: List[Dict[str, Any]] = []
    task_candidate_rows: List[Dict[str, Any]] = []
    candidate_rows: List[Dict[str, Any]] = []
    filter_rows: List[Dict[str, Any]] = []
    coverage_rows: List[Dict[str, Any]] = []

    if case is not None:
        candidate_bundle = case.get("candidate_bundle") or {}
        candidates_by_task = candidate_bundle.get("candidates_by_task") or {}
        for task in case.get("task_snapshot", []):
            task_id = str(task.get("task_id"))
            task_rows.append(
                {
                    "case_id": case.get("case_id"),
                    "task_id": task_id,
                    "task_type": task.get("task_type"),
                    "feeder_id": task.get("feeder_id"),
                    "duration_h": task.get("duration_h"),
                    "priority": task.get("priority"),
                    "start_time": task.get("start_time"),
                    "needs_transfer": task.get("needs_transfer"),
                    "source": "build_proxy_task_snapshot -> generate_yantian_maintenance_tasks",
                }
            )
            for field in sorted(task.keys()):
                field_rows.append(
                    {
                        "task_id": task_id,
                        "field": field,
                        "example_value": str(task.get(field))[:200],
                        "usage": "decision_variable" if field in {"start_slot", "transfer_idx", "is_skip", "candidate_id"} else ("input_non_decision" if field in {"duration_h", "priority", "start_time", "needs_transfer", "task_type"} else "metadata_or_context"),
                    }
                )
            candidates = candidates_by_task.get(task_id, [])
            starts = sorted({int(c.get("start_slot", -1)) for c in candidates if not c.get("is_skip", False)})
            transfers = sorted({int(c.get("transfer_idx", -1)) for c in candidates if not c.get("is_skip", False)})
            task_candidate_rows.append(
                {
                    "task_id": task_id,
                    "task_type": task.get("task_type"),
                    "candidate_count": len(candidates),
                    "non_skip_count": sum(1 for c in candidates if not c.get("is_skip", False)),
                    "skip_count": sum(1 for c in candidates if c.get("is_skip", False)),
                    "start_slot_count": len(starts),
                    "start_slot_min": min(starts) if starts else "",
                    "start_slot_max": max(starts) if starts else "",
                    "transfer_idx_count": len(transfers),
                    "transfer_indices": ",".join(map(str, transfers[:20])),
                }
            )
            for cand in candidates:
                candidate_rows.append(
                    {
                        "task_id": task_id,
                        "candidate_id": cand.get("candidate_id"),
                        "start_slot": cand.get("start_slot"),
                        "duration_h": cand.get("duration_h"),
                        "transfer_idx": cand.get("transfer_idx"),
                        "is_skip": cand.get("is_skip"),
                        "anchor_slot": cand.get("anchor_slot"),
                        "slot_load_score": cand.get("slot_load_score"),
                        "generation_policy": (candidate_bundle.get("candidate_generation") or {}).get("start_slot_policy"),
                    }
                )
        coverage_rows.append(
            {
                "case_id": case.get("case_id"),
                "task_count": len(case.get("task_snapshot", [])),
                "candidate_count": len(candidate_rows),
                "avg_candidates_per_task": len(candidate_rows) / max(len(case.get("task_snapshot", [])), 1),
                "candidate_generation_source": (candidate_bundle.get("candidate_generation") or {}).get("source"),
                "candidate_policy": (candidate_bundle.get("candidate_generation") or {}).get("candidate_policy"),
                "transfer_policy": (candidate_bundle.get("candidate_generation") or {}).get("transfer_policy"),
            }
        )
        filter_rows.append(
            {
                "stage": "candidate_generation",
                "filter_or_rule": "static rule check is applied downstream in sidecar runner via StaticRuleValidator; generation itself enumerates structured slots/transfers plus skip",
                "source_code": "run_method_effectiveness_benchmark.py::build_candidate_bundle and run_backbone_sidecar_402.py::run_sidecar_case",
                "dropped_count_observed_in_generation": 0,
                "notes": "Dropped/rejected candidates are visible during sidecar hard safety layer, not during bundle creation.",
            }
        )
    else:
        task_rows.append({"status": "build_failed", "error": build_error})
        candidate_rows.append({"status": "build_failed", "error": build_error})
        task_candidate_rows.append({"status": "build_failed", "error": build_error})
        field_rows.append({"status": "build_failed", "error": build_error})
        filter_rows.append({"status": "build_failed", "error": build_error})
        coverage_rows.append({"status": "build_failed", "error": build_error})

    write_csv(out_dir / "tables" / "stage2_task_library_inventory.csv", task_rows)
    write_csv(out_dir / "tables" / "stage2_task_field_usage.csv", field_rows)
    write_csv(out_dir / "tables" / "stage2_task_to_candidate_trace.csv", task_candidate_rows)
    write_csv(out_dir / "tables" / "stage3_candidate_inventory.csv", candidate_rows)
    write_csv(out_dir / "tables" / "stage3_candidate_filter_trace.csv", filter_rows)
    write_csv(out_dir / "tables" / "stage3_action_space_coverage.csv", coverage_rows)

    (out_dir / "reports" / "stage2_task_library_audit.md").write_text(
        "\n".join(
            [
                "# Stage 2: 检修任务库生成审计",
                "",
                "- 402 benchmark 的任务快照由 `evaluate_framework_upgrade.py::build_cases` 调用 `build_proxy_task_snapshot` 构造。",
                "- 下游实际使用字段包括 `task_id`, `task_type`, `feeder_id`, `start_time`, `duration_h`, `priority`, `needs_transfer` 等。",
                "- `duration_h` 在候选生成和计划执行中作为固定输入；真正被 planner 选择的是 candidate 的 `start_slot`、`transfer_idx` 和 `is_skip`。",
                f"- 本次最小 case 构建状态：{'OK' if case is not None else 'FAILED: ' + str(build_error)}。",
            ]
        ),
        encoding="utf-8",
    )
    (out_dir / "reports" / "stage3_candidate_generation_audit.md").write_text(
        "\n".join(
            [
                "# Stage 3: 候选动作生成审计",
                "",
                "- `build_candidate_bundle` 枚举 anchor slot 附近时间、全局低负荷 slot、预定义 transfer index，并追加 skip candidate。",
                "- 候选动作不是由 LLM 自由生成；LLM/critic 只消费这些结构化候选。",
                "- safe shortlist 在 `run_backbone_sidecar_402.py::run_sidecar_case` 中由 backbone candidate、static validator、proxy risk 和 shortlist_k 形成。",
                f"- 本次最小 case 候选构建状态：{'OK' if case is not None else 'FAILED: ' + str(build_error)}。",
            ]
        ),
        encoding="utf-8",
    )


def audit_stage4(out_dir: Path, smoke_dir: Optional[Path] = None) -> None:
    rows: List[Dict[str, Any]] = []
    source_runs = sorted((DEFAULT_SOURCE_REPORT / "runs").glob("yantian_402_seed*__old_physics_aware_baseline.json"))
    for path in source_runs[:20]:
        payload = read_json(path, {})
        metrics = payload.get("metrics") or {}
        rows.append(
            {
                "source_file": str(path.relative_to(PROJECT_ROOT)),
                "method_name": payload.get("method_name"),
                "case_id": payload.get("case_id"),
                "reward": metrics.get("total_reward"),
                "convergence_ratio": metrics.get("convergence_ratio"),
                "voltage_violations": metrics.get("voltage_violations"),
                "line_overloads": metrics.get("line_overloads"),
                "max_line_loading": metrics.get("max_line_loading"),
                "label_source": "planner-level GridMaintenanceEnvYantian/evaluate_plan output",
                "full_physics_claim": "full physics in project terminology; audit notes env.step/GridMaintenanceEnvYantian is final project physics evaluator",
            }
        )
    if smoke_dir is not None:
        for path in sorted((smoke_dir / "runs").glob("*.json")):
            payload = read_json(path, {})
            metrics = payload.get("metrics") or {}
            rows.append(
                {
                    "source_file": str(path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path),
                    "method_name": payload.get("method_name"),
                    "case_id": payload.get("case_id"),
                    "reward": metrics.get("total_reward"),
                    "convergence_ratio": metrics.get("convergence_ratio"),
                    "voltage_violations": metrics.get("voltage_violations"),
                    "line_overloads": metrics.get("line_overloads"),
                    "max_line_loading": metrics.get("max_line_loading"),
                    "label_source": "this audit smoke run",
                    "full_physics_claim": "full physics in project terminology; smoke command used run_backbone_sidecar_402.py",
                }
            )
    write_csv(out_dir / "tables" / "stage4_physics_label_inventory.csv", rows)
    failure_rows = [
        {
            "failure_case_source": "not_exhaustively_replayed",
            "known_failure_files": "",
            "note": "This audit collected existing run metrics and smoke errors. Exhaustive per-candidate physics failure tracing requires a full-run.",
        }
    ]
    write_csv(out_dir / "tables" / "stage4_physics_failure_cases.csv", failure_rows)
    trace_rows = [
        {
            "from": "GridMaintenanceEnvYantian.step/evaluate_plan",
            "to": "planner run JSON metrics",
            "used_by": "softshield fallback comparison, scorer dataset conversion from intervention summaries",
            "status": "REAL for planner-level metrics; per-candidate exhaustive label use is PARTIAL/trace-dependent",
        }
    ]
    write_csv(out_dir / "tables" / "stage4_label_to_sample_trace.csv", trace_rows)
    (out_dir / "reports" / "stage4_full_physics_label_audit.md").write_text(
        "\n".join(
            [
                "# Stage 4: full-physics 标签生成审计",
                "",
                "- planner-level 的最终指标由 `run_method_effectiveness_benchmark.py::evaluate_plan` 调用 `GridMaintenanceEnvYantian.step` 生成。",
                "- 指标包括 reward、convergence_ratio、voltage_violations、line_overloads、max_line_loading、completion 等。",
                "- 当前代码不是把每个 generated candidate 都全量跑 full physics 后再训练；GLM 训练样本主要来自历史 sidecar intervention/full-physics 后果转换，不能夸大为全候选 exhaustive physics labeling。",
            ]
        ),
        encoding="utf-8",
    )


def inventory_files(patterns: Sequence[str], role: str, max_files: int = 200) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for pattern in patterns:
        for path in sorted(PROJECT_ROOT.glob(pattern))[:max_files]:
            if not path.exists() or path.is_dir():
                continue
            rel = str(path.relative_to(PROJECT_ROOT))
            text = ""
            if path.stat().st_size < 250_000:
                text = path.read_text(encoding="utf-8", errors="ignore")
            funcs = re.findall(r"^(?:def|class)\s+([A-Za-z0-9_]+)", text, re.M)[:20]
            rows.append(
                {
                    "file_path": rel,
                    "file_type": path.suffix,
                    "role": role,
                    "key_functions_or_classes": ",".join(funcs),
                    "input": "see code; audited by keyword search",
                    "output": "see code/report files",
                    "called_by": "mainline/diagnostic inferred from report usage",
                    "calls": "",
                    "config_flags": "",
                    "evidence_lines": "\n".join(text.splitlines()[:3])[:500] if text else "",
                    "status": "mainline" if any(x in rel for x in ["run_backbone_sidecar_402", "run_method_effectiveness_benchmark", "contrastive_discriminator_service", "glm4_backend"]) else "diagnostic_or_legacy",
                }
            )
    return rows


def audit_stage5_6(out_dir: Path) -> None:
    qwen_rows = inventory_files(
        [
            "LLM_GP_Project/*qwen*",
            "LLM_GP_Project/contrastive_discriminator_service.py",
            "LLM_GP_Project/train_contrastive_discriminator.py",
            "DN_Maintenance/**/*qwen*.py",
            "DN_Maintenance/benchmark/run_backbone_sidecar_402.py",
            "DN_Maintenance/benchmark/run_method_effectiveness_benchmark.py",
            "DN_Maintenance/utils/llm_context.py",
            "DN_Maintenance/main_application.py",
        ],
        "qwen_or_default_critic_framework",
    )
    glm_rows = inventory_files(
        [
            "DN_Maintenance/llm_backends/glm4_backend.py",
            "DN_Maintenance/benchmark/*glm9b*.py",
            "DN_Maintenance/benchmark/evaluate_feederwise_lora_effect.py",
            "DN_Maintenance/benchmark/run_feederwise_glm9b_training.py",
            "LLM_GP_Project/train_contrastive_discriminator.py",
        ],
        "glm4_9b_lora_framework",
    )
    write_csv(out_dir / "tables" / "stage5_qwen_code_inventory.csv", qwen_rows)
    write_csv(out_dir / "tables" / "stage6_glm_code_inventory.csv", glm_rows)

    qwen_results = []
    for path in [
        DEFAULT_SOURCE_REPORT / "planner" / "planner_level_results.csv",
        PROJECT_ROOT / "reports" / "softshield_consolidation_402_20260506_150335" / "softshield_consolidation_summary.json",
        PROJECT_ROOT / "reports" / "softshield_consolidation_402_20260506_150335" / "planner" / "planner_level_results.csv",
    ]:
        qwen_results.append({"path": str(path.relative_to(PROJECT_ROOT)), "exists": path.exists(), "role": "qwen/default critic or softshield baseline evidence"})
    write_csv(out_dir / "tables" / "stage5_qwen_result_inventory.csv", qwen_results)
    write_csv(
        out_dir / "tables" / "stage5_qwen_planner_trace.csv",
        [
            {
                "pipeline_step": "safe shortlist scorer",
                "code": "run_backbone_sidecar_402.py::run_sidecar_case",
                "evidence": "predictor.score_candidates and predictor.score_candidate are called only on safe_items",
                "planner_effect": "can rerank safe shortlist; final full-physics fallback may revert to backbone",
            }
        ],
    )

    training_summary = read_json(PROJECT_ROOT / "reports" / "glm4_9b_lora_20260513_194806" / "training" / "glm_lora_formal" / "training_summary.json", {})
    write_csv(
        out_dir / "tables" / "stage6_glm_training_inventory.csv",
        [
            {
                "artifact": "reports/glm4_9b_lora_20260513_194806/training/glm_lora_formal/best_model",
                "exists": DEFAULT_GLM_BEST_MODEL.exists(),
                "formal_model_name": "zai-org/glm-4-9b-chat-hf + LoRA adapter",
                "training_summary_present": bool(training_summary),
                "training_summary_keys": ",".join(sorted(training_summary.keys())[:30]) if isinstance(training_summary, dict) else "",
            }
        ],
    )
    interface_rows = [
        {"item": "input_schema", "qwen": "critic_v2 structured prompt + numeric vector", "glm": "same service-compatible critic_v2 payload", "compatible": "yes_with_validation"},
        {"item": "backend_interface", "qwen": "ContrastiveDiscriminatorService", "glm": "GLM4ProgressCriticBackend subclasses ContrastiveDiscriminatorService", "compatible": "yes"},
        {"item": "tokenizer_chat_template", "qwen": "Qwen tokenizer/template", "glm": "GLM tokenizer/template", "compatible": "needs_family_specific_handling"},
        {"item": "planner_position", "qwen": "safe shortlist scorer/sidecar", "glm": "can occupy same progress_ckpt/scorer slot", "compatible": "interface_yes_planner_gain_unproven"},
        {"item": "claim", "qwen": "historical/default critic", "glm": "scorer-level improved, planner activation 0 in replay", "compatible": "do_not_overclaim"},
    ]
    write_csv(out_dir / "tables" / "stage6_qwen_glm_interface_comparison.csv", interface_rows)
    diag_rows = read_csv(PREV_AUDIT_DIR / "tables" / "glm9b_backend_activation_diagnosis.csv")
    if not diag_rows:
        diag_rows = [
            {
                "diagnosis_item": "activation_rate_zero",
                "evidence": "previous audit table not found; rerun planner controlled activation",
                "most_likely_layer": "UNCERTAIN",
            }
        ]
    write_csv(out_dir / "tables" / "stage6_glm_activation_diagnosis.csv", diag_rows)
    (out_dir / "reports" / "stage5_qwen_402_framework_audit.md").write_text(
        "\n".join(
            [
                "# Stage 5: Qwen/default critic 原框架复现审计",
                "",
                "- Qwen/default critic 不是端到端 planner，也不是直接生成运行方式。",
                "- 真实位置是 `CandidateScorer` / `ContrastiveDiscriminatorService` 风险评分器，被 `run_backbone_sidecar_402.py` 限制在 safe shortlist 内。",
                "- 其输出可以影响局部排序，但最终由 softshield/fallback/full physics 保护。",
            ]
        ),
        encoding="utf-8",
    )
    (out_dir / "reports" / "stage6_glm_replacement_audit.md").write_text(
        "\n".join(
            [
                "# Stage 6: GLM 替换链路审计",
                "",
                "- 正式模型名应写作 `GLM-4-9B-Chat-HF LoRA`，base model 为 `zai-org/glm-4-9b-chat-hf`。",
                "- `DN_Maintenance/llm_backends/glm4_backend.py` 通过继承 `ContrastiveDiscriminatorService` 提供接口兼容性。",
                "- 目前证据支持 scorer-level 替换可行；planner-level 增益尚未证明，因为历史 402 replay 中 `selected_non_backbone_count=0` / activation 为 0。",
            ]
        ),
        encoding="utf-8",
    )


def audit_stage7_8(out_dir: Path, smoke_dir: Optional[Path]) -> None:
    entry_rows = [
        {
            "entrypoint": "DN_Maintenance/benchmark/run_backbone_sidecar_402.py",
            "role": "402 backbone + sidecar planner replay",
            "inputs": "data_dir, source_report_dir, progress_ckpt, planner_seeds, candidate_policy",
            "outputs": "runs/*.json, planner/planner_level_results.csv, critic/sidecar_dataset_summary.json",
            "status": "mainline_for_402_sidecar",
        },
        {
            "entrypoint": "DN_Maintenance/benchmark/run_method_effectiveness_benchmark.py",
            "role": "candidate bundle/evaluate_plan/CandidateScorer utilities",
            "inputs": "task_snapshot, data_dir, lora_model_path",
            "outputs": "candidate bundles, planner metrics",
            "status": "shared_mainline_utility",
        },
        {
            "entrypoint": "DN_Maintenance/planner/local_execution_planner.py",
            "role": "local service-style planner; uses critic if backend available",
            "inputs": "services, task/candidate context",
            "outputs": "local execution plan",
            "status": "service_path_not_primary_402_benchmark",
        },
    ]
    write_csv(out_dir / "tables" / "stage7_planner_entrypoints.csv", entry_rows)

    trace_inventory = []
    for base in [DEFAULT_SOURCE_REPORT, PROJECT_ROOT / "reports" / "glm4_9b_lora_20260513_194806" / "planner402" / "glm_lora_run", smoke_dir]:
        if base and base.exists():
            trace_inventory.append(
                {
                    "dir": str(base.relative_to(PROJECT_ROOT) if base.is_relative_to(PROJECT_ROOT) else base),
                    "run_json_count": len(list((base / "runs").glob("*.json"))) if (base / "runs").exists() else 0,
                    "planner_csv": str((base / "planner" / "planner_level_results.csv").exists()),
                    "sidecar_summary": str((base / "critic" / "sidecar_dataset_summary.json").exists()),
                }
            )
    write_csv(out_dir / "tables" / "stage7_decision_trace_inventory.csv", trace_inventory)

    selected_rows: List[Dict[str, Any]] = []
    rejected_rows: List[Dict[str, Any]] = []
    if smoke_dir and smoke_dir.exists():
        for path in sorted((smoke_dir / "runs").glob("*.json")):
            payload = read_json(path, {})
            for item in (payload.get("selected_plan") or [])[:100]:
                selected_rows.append({"source_file": str(path.name), "method": payload.get("method_name"), **item})
            for item in (payload.get("sidecar_trace") or [])[:300]:
                if not item.get("selected_by_sidecar"):
                    rejected_rows.append({"source_file": str(path.name), "method": payload.get("method_name"), **item})
    if not selected_rows:
        selected_rows = [{"status": "not_available", "reason": "no smoke selected_plan or smoke not run"}]
    if not rejected_rows:
        rejected_rows = [{"status": "not_available", "reason": "no rejected/sidecar_trace rows available"}]
    write_csv(out_dir / "tables" / "stage7_selected_action_trace.csv", selected_rows)
    write_csv(out_dir / "tables" / "stage7_rejected_action_trace.csv", rejected_rows)

    metrics_by_method: List[Dict[str, Any]] = []
    metrics_by_seed: List[Dict[str, Any]] = []
    decision_change_rows: List[Dict[str, Any]] = []
    for csv_path in [
        DEFAULT_SOURCE_REPORT / "planner" / "planner_level_results.csv",
        PROJECT_ROOT / "reports" / "glm4_9b_lora_20260513_194806" / "planner402" / "planner_402_results.csv",
        (smoke_dir / "planner" / "planner_level_results.csv") if smoke_dir else Path(""),
    ]:
        if not csv_path or not csv_path.is_file():
            continue
        for row in read_csv(csv_path):
            row2 = dict(row)
            row2["source_csv"] = str(csv_path.relative_to(PROJECT_ROOT) if csv_path.exists() and csv_path.is_relative_to(PROJECT_ROOT) else csv_path)
            metrics_by_seed.append(row2)
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in metrics_by_seed:
        grouped[str(row.get("method_name", ""))].append(row)
    for method, rows in grouped.items():
        metrics_by_method.append(
            {
                "method_name": method,
                "row_count": len(rows),
                "mean_reward": sum(safe_float(r.get("total_reward")) for r in rows) / max(len(rows), 1),
                "mean_convergence": sum(safe_float(r.get("convergence_ratio")) for r in rows) / max(len(rows), 1),
                "mean_voltage_violations": sum(safe_float(r.get("voltage_violations")) for r in rows) / max(len(rows), 1),
                "mean_line_overloads": sum(safe_float(r.get("line_overloads")) for r in rows) / max(len(rows), 1),
                "mean_max_line_loading": sum(safe_float(r.get("max_line_loading")) for r in rows) / max(len(rows), 1),
                "mean_activation_rate": sum(safe_float(r.get("sidecar_activation_rate", r.get("sidecar_rerank_rate"))) for r in rows) / max(len(rows), 1),
            }
        )
    sidecar_summary = read_json(PROJECT_ROOT / "reports" / "glm4_9b_lora_20260513_194806" / "planner402" / "glm_lora_run" / "critic" / "sidecar_dataset_summary.json", {})
    decision_change_rows.append(
        {
            "source": "glm_lora_run/critic/sidecar_dataset_summary.json",
            "selected_non_backbone_count": sidecar_summary.get("selected_non_backbone_count", "NOT_FOUND"),
            "interpretation": "If 0, GLM scorer did not produce accepted non-backbone planner decisions in that replay.",
        }
    )
    write_csv(out_dir / "tables" / "stage8_physics_metrics_by_method.csv", metrics_by_method)
    write_csv(out_dir / "tables" / "stage8_physics_metrics_by_seed.csv", metrics_by_seed)
    write_csv(out_dir / "tables" / "stage8_decision_change_analysis.csv", decision_change_rows)
    (out_dir / "reports" / "stage7_planner_replay_audit.md").write_text(
        "\n".join(
            [
                "# Stage 7: planner 编排回放审计",
                "",
                "- 402 planner 主入口是 `run_backbone_sidecar_402.py`。",
                "- softshield/gate/fallback 的核心证据在 `run_sidecar_case`：先生成 safe shortlist，再调用 scorer，最后用 `evaluate_plan` 与 backbone safety 比较，必要时 fallback。",
                "- `selected_action_trace` / `rejected_action_trace` 优先来自本轮 smoke-run；若 smoke 未跑通，则只保留历史 trace inventory。",
            ]
        ),
        encoding="utf-8",
    )
    (out_dir / "reports" / "stage8_planner_physics_validation_audit.md").write_text(
        "\n".join(
            [
                "# Stage 8: planner-level full physics 校核审计",
                "",
                "- 最终 planner 输出由 `evaluate_plan` 送入 `GridMaintenanceEnvYantian.step`，然后抽取 convergence、voltage、overload、max_loading、reward、completion 等指标。",
                "- 当前可区分 softshield 机制收益与 GLM scorer-level 能力；不能把 softshield 的收益直接归因给 GLM。",
                "- GLM planner replay 如 activation=0，只能说明接入安全且未改变最终决策，不能说明 planner-level 提升。",
            ]
        ),
        encoding="utf-8",
    )


def audit_stage9(out_dir: Path) -> None:
    rows = [
        {
            "artifact": "DN_Maintenance/yantian_402_*.json",
            "generated": "pre-existing",
            "generated_by": "conversion scripts / project data preparation (exact raw provenance separate audit required)",
            "consumed_by": "utils.data_utils.load_network_data",
            "affects_downstream": "yes",
            "classification": "mainline",
            "removal_effect": "402 cases cannot load network/load/feeders",
        },
        {
            "artifact": "task_snapshot",
            "generated": "yes",
            "generated_by": "evaluate_framework_upgrade.build_cases/build_proxy_task_snapshot",
            "consumed_by": "build_candidate_bundle, evaluate_plan, run_sidecar_case",
            "affects_downstream": "yes",
            "classification": "mainline",
            "removal_effect": "candidate generation and planner replay fail",
        },
        {
            "artifact": "candidate_bundle",
            "generated": "yes",
            "generated_by": "run_method_effectiveness_benchmark.build_candidate_bundle",
            "consumed_by": "backbone plan, sidecar safe shortlist, planner trace",
            "affects_downstream": "yes",
            "classification": "mainline",
            "removal_effect": "planner has no structured actions",
        },
        {
            "artifact": "Qwen/default critic checkpoint",
            "generated": "pre-existing",
            "generated_by": "LLM_GP_Project/train_contrastive_discriminator.py or legacy training scripts",
            "consumed_by": "CandidateScorer/LLMForecastService",
            "affects_downstream": "yes if backend available and sidecar enabled",
            "classification": "mainline_or_baseline",
            "removal_effect": "critic falls back or runner fails if backend required",
        },
        {
            "artifact": "GLM-4-9B LoRA best_model",
            "generated": "yes",
            "generated_by": "GLM LoRA training chain",
            "consumed_by": "glm4 backend / progress_ckpt in planner replay",
            "affects_downstream": "currently scorer-level yes; planner change not proven",
            "classification": "replacement_candidate",
            "removal_effect": "GLM replacement smoke cannot load adapter",
        },
        {
            "artifact": "reports/*/runs/*.json",
            "generated": "yes",
            "generated_by": "benchmark runners",
            "consumed_by": "summary/report scripts and audits",
            "affects_downstream": "yes for reporting; not an input to fresh planner except cached resume paths",
            "classification": "result_artifact",
            "removal_effect": "reports cannot be regenerated without rerun",
        },
    ]
    write_csv(out_dir / "tables" / "stage9_artifact_usage_matrix.csv", rows)
    write_csv(out_dir / "tables" / "stage9_mainline_artifacts.csv", [r for r in rows if r["classification"] in {"mainline", "mainline_or_baseline"}])
    write_csv(
        out_dir / "tables" / "stage9_unused_or_legacy_artifacts.csv",
        [
            {
                "artifact": "DN_Maintenance/test_*.py / legacy finetune scripts",
                "reason": "multiple exploratory scripts exist; not all are called by 402 benchmark mainline",
                "classification": "legacy_or_diagnostic",
            }
        ],
    )
    (out_dir / "reports" / "stage9_e2e_usage_audit.md").write_text(
        "\n".join(
            [
                "# Stage 9: end-to-end usage audit",
                "",
                "本阶段按“是否生成、谁生成、谁读取、移除是否影响结果”来区分 mainline / diagnostic / legacy。",
                "",
                "关键判断：task_snapshot、candidate_bundle、progress checkpoint、planner run JSON 都是实际消费链路的一部分；但许多 `test_*.py`、早期 finetune 脚本和历史报告只应作为诊断或历史证据。",
            ]
        ),
        encoding="utf-8",
    )


def run_e2e_smoke(out_dir: Path, seed: int, progress_ckpt: Path, timeout: int) -> Dict[str, Any]:
    log_path = out_dir / "logs" / "e2e_smoke_run.log"
    smoke_dir = out_dir / "smoke_run"
    cmd = [
        sys.executable,
        "DN_Maintenance/benchmark/run_backbone_sidecar_402.py",
        "--output-dir",
        str(smoke_dir),
        "--progress-ckpt",
        str(progress_ckpt),
        "--planner-seeds",
        str(seed),
        "--candidate-policy",
        "expanded",
    ]
    started = time.time()
    code, output = run_cmd(cmd, timeout=timeout)
    elapsed = time.time() - started
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("$ " + " ".join(shlex.quote(x) for x in cmd) + "\n\n" + output, encoding="utf-8")
    summary: Dict[str, Any] = {
        "command": cmd,
        "return_code": code,
        "elapsed_seconds": elapsed,
        "log_path": str(log_path),
        "smoke_dir": str(smoke_dir),
        "success": code == 0,
    }
    if code == 0:
        planner_csv = smoke_dir / "planner" / "planner_level_results.csv"
        rows = read_csv(planner_csv)
        summary.update(
            {
                "planner_csv": str(planner_csv),
                "planner_rows": len(rows),
                "methods": sorted({r.get("method_name", "") for r in rows}),
                "run_json_count": len(list((smoke_dir / "runs").glob("*.json"))),
            }
        )
        write_json(out_dir / "metrics" / "e2e_smoke_summary.json", summary)
        (out_dir / "reports" / "e2e_smoke_run_report.md").write_text(
            "\n".join(
                [
                    "# 402 E2E smoke-run report",
                    "",
                    "状态：SUCCESS",
                    "",
                    f"- command: `{' '.join(shlex.quote(x) for x in cmd)}`",
                    f"- elapsed_seconds: {elapsed:.2f}",
                    f"- planner_rows: {len(rows)}",
                    f"- methods: {', '.join(summary['methods'])}",
                    "",
                    "该 smoke-run 使用 1 个 seed，只用于验证链路贯通，不作为多 seed 稳定性结论。",
                ]
            ),
            encoding="utf-8",
        )
    else:
        summary["failure_category"] = "script_error_or_dependency_or_model_load"
        write_json(out_dir / "metrics" / "e2e_smoke_summary.json", summary)
        (out_dir / "reports" / "e2e_smoke_failure_report.md").write_text(
            "\n".join(
                [
                    "# 402 E2E smoke-run failure report",
                    "",
                    "状态：FAILED",
                    "",
                    f"- command: `{' '.join(shlex.quote(x) for x in cmd)}`",
                    f"- return_code: {code}",
                    f"- elapsed_seconds: {elapsed:.2f}",
                    f"- log: `{log_path}`",
                    "",
                    "阻断点需从日志最后错误定位；常见原因包括缺模型/GPU、依赖、路径硬编码或 source report 不完整。",
                ]
            ),
            encoding="utf-8",
        )
    return summary


def write_full_run_plan(out_dir: Path) -> None:
    cfg = {
        "scope": "402_only",
        "problem_definition": "fixed-duration maintenance start-slot selection + predefined transfer/mode selection",
        "data_dir": str(DN_DIR),
        "source_report_dir": str(DEFAULT_SOURCE_REPORT),
        "base_model": "zai-org/glm-4-9b-chat-hf",
        "current_glm_adapter": str(DEFAULT_GLM_BEST_MODEL),
        "seeds": [11, 23, 37, 59, 83],
        "candidate_policy": "expanded",
        "stages": [
            "rebuild_sample_bank",
            "build_task_snapshots",
            "build_candidate_bundles",
            "build_full_physics_labels",
            "build_qwen_glm_scorer_dataset",
            "train_glm_lora",
            "scorer_level_eval",
            "planner_shadow_replay",
            "planner_controlled_activation",
            "planner_normal_gate",
            "full_physics_validation",
            "claim_boundary",
        ],
    }
    (out_dir / "configs").mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "configs" / "402_e2e_full_run.yaml", cfg)
    script = f"""#!/usr/bin/env bash
set -euo pipefail

ROOT={shlex.quote(str(PROJECT_ROOT))}
OUT=${{OUT:-$ROOT/reports/402_e2e_full_run_$(date +%Y%m%d_%H%M%S)}}
GLM_CKPT=${{GLM_CKPT:-{shlex.quote(str(DEFAULT_GLM_BEST_MODEL))}}}

mkdir -p "$OUT"

echo "[1/4] Rebuild/inspect 402 task and candidate snapshots"
python "$ROOT/scripts/verify_402_e2e_pipeline.py" --skip-smoke --output-dir "$OUT/audit_preflight"

echo "[2/4] Optional: train GLM LoRA after dataset rebuild"
echo "TODO: set DATASET_CSV to audited critic_v2 CSV, then run LLM_GP_Project/train_contrastive_discriminator.py"

echo "[3/4] Planner-level GLM replay"
python "$ROOT/DN_Maintenance/benchmark/run_backbone_sidecar_402.py" \\
  --output-dir "$OUT/planner402_glm_replay" \\
  --progress-ckpt "$GLM_CKPT" \\
  --planner-seeds 11 23 37 59 83 \\
  --candidate-policy expanded

echo "[4/4] Claim boundary"
echo "Do not claim GLM planner-level gain unless activation/change analysis is non-zero and full-physics safe."
"""
    script_path = out_dir / "scripts" / "run_402_e2e_full_pipeline.sh"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(script, encoding="utf-8")
    script_path.chmod(0o755)
    matrix = [
        {"stage": "sample_bank_rebuild", "command": "dataset/build_llm_sample_bank.py or intervention trace builder", "status": "PENDING exact source confirmation"},
        {"stage": "task_candidate_generation", "command": "verify_402_e2e_pipeline.py preflight / build_cases", "status": "READY"},
        {"stage": "glm_lora_training", "command": "LLM_GP_Project/train_contrastive_discriminator.py --model_name_or_path zai-org/glm-4-9b-chat-hf ...", "status": "READY after dataset card"},
        {"stage": "scorer_eval", "command": "evaluate_llm_risk_critic_upgrade.py / evaluate_feederwise_lora_effect.py", "status": "PARTIAL existing"},
        {"stage": "planner_replay", "command": "run_backbone_sidecar_402.py --progress-ckpt <glm_best_model>", "status": "READY"},
        {"stage": "controlled_activation", "command": "needs small runner patch to force/diagnose non-backbone acceptance", "status": "PENDING"},
    ]
    write_csv(out_dir / "tables" / "stage_next_full_run_experiment_matrix.csv", matrix)
    criteria = [
        {"level": "data_go", "criterion": "402 network/task/load/candidate source clear and manifest exists"},
        {"level": "sample_go", "criterion": "labels trace to full-physics outcomes; split leakage audit clean"},
        {"level": "candidate_go", "criterion": "task -> candidate coverage and rejected reasons available"},
        {"level": "glm_replacement_go", "criterion": "backend loads, schema parses, controlled activation changes candidate"},
        {"level": "planner_go", "criterion": "multi-seed full physics not worse, beneficial changes exist, harmful changes shielded"},
    ]
    write_csv(out_dir / "tables" / "stage_next_go_nogo_criteria.csv", criteria)
    (out_dir / "reports" / "stage_next_402_full_run_plan.md").write_text(
        "\n".join(
            [
                "# 下一轮 402 full-run 方案",
                "",
                "本方案分为样本重建、GLM LoRA 完整训练、scorer-level 评估、planner-level shadow/controlled/normal gate 回放和 full physics 多 seed 校核。",
                "",
                f"可执行入口：`{script_path}`",
                "",
                "关键边界：若只有 scorer-level AUC 提升，不能声称 planner-level 编排收益；若 activation_rate=0，必须定位是哪一层阻断。",
            ]
        ),
        encoding="utf-8",
    )


def write_master_report(out_dir: Path, network_counts: Dict[str, Any], smoke_summary: Dict[str, Any]) -> None:
    smoke_success = bool(smoke_summary.get("success"))
    activation_diag = read_csv(out_dir / "tables" / "stage6_glm_activation_diagnosis.csv")
    selected_non_backbone = "UNKNOWN"
    for row in activation_diag:
        if row.get("selected_non_backbone_count") not in (None, ""):
            selected_non_backbone = str(row.get("selected_non_backbone_count"))
            break
    report = [
        "# 402 E2E Pipeline Verification Master Report",
        "",
        "## 1. Executive Verdict",
        "",
        f"- 402 full pipeline smoke-run: {'SUCCESS' if smoke_success else 'FAILED'}。",
        "- 样本制备：存在 402 GLM train/val/test JSONL 和历史 sidecar intervention 转换脚本；但全候选 exhaustive full-physics label 仍需下一轮 full-run 重建验证。",
        "- 检修任务库：402 benchmark 通过 `build_proxy_task_snapshot` / `generate_yantian_maintenance_tasks` 生成固定工期任务快照；不是由 LLM 生成。",
        "- candidate generation：`build_candidate_bundle` 真实枚举 start_slot、transfer_idx 和 skip candidate；LLM 不自由生成动作。",
        "- full physics：planner-level final plan 通过 `GridMaintenanceEnvYantian.step` / `evaluate_plan` 产出指标；本报告按项目术语称为 full physics，但仍建议在论文中说明为项目内潮流/物理校核实现。",
        "- Qwen/default critic：真实位置是 safe shortlist 内 scorer/reranker，不是全局 planner。",
        "- GLM replacement：接口层面可替换；planner-level 增益尚未证明。",
        f"- GLM activation diagnosis: selected_non_backbone_count={selected_non_backbone}；若为 0，则不能说 GLM 已有效改变编排。",
        "",
        "## 2. End-to-End Pipeline Diagram",
        "",
        "```mermaid",
        "flowchart TD",
        "  A[402 yantian data bundle\\nREAL/PARTIAL provenance] --> B[task snapshot\\nREAL]",
        "  B --> C[candidate bundle: start_slot/transfer_idx/skip\\nREAL]",
        "  C --> D[safety backbone\\nREAL]",
        "  D --> E[safe shortlist\\nREAL]",
        "  E --> F[Qwen/GLM progress critic scorer\\nREAL scorer, planner gain conditional]",
        "  F --> G[softshield/gate/fallback\\nREAL]",
        "  G --> H[GridMaintenanceEnvYantian full-physics metrics\\nREAL project evaluator]",
        "  H --> I[reports/metrics/claim boundary\\nREAL]",
        "```",
        "",
        "## 3. Stage 状态总览",
        "",
        "| stage | status | main evidence | caveat |",
        "|---|---|---|---|",
        "| data origin | REAL input bundle | `stage0_402_data_inventory.csv` | raw provenance 仍需实际数据审计支撑 |",
        "| sample prep | PARTIAL/REAL files | `stage1_sample_inventory.csv` | 全候选标签需 full-run 重建 |",
        "| task library | REAL generated snapshot | `stage2_task_library_inventory.csv` | 是 proxy/generated task snapshot |",
        "| candidate generation | REAL | `stage3_candidate_inventory.csv` | rule rejection 在下游 shortlist 阶段 |",
        "| full physics label | REAL planner-level | `stage4_physics_label_inventory.csv` | per-candidate exhaustive labeling 未证明 |",
        "| Qwen framework | REAL scorer sidecar | `stage5_qwen_code_inventory.csv` | 非端到端 planner |",
        "| GLM replacement | PARTIAL | `stage6_qwen_glm_interface_comparison.csv` | planner gain 未证明 |",
        "| planner replay | REAL | `stage7_planner_entrypoints.csv` | activation 需要进一步诊断 |",
        "| final physics validation | REAL planner-level | `stage8_physics_metrics_by_method.csv` | 不可归因到 GLM unless nonzero changes |",
        "| usage audit | REAL | `stage9_artifact_usage_matrix.csv` | legacy scripts 多，需要继续清理 |",
        "",
        "## 4. Paper / Report Claim Boundary",
        "",
        "可以写：402 链路能从结构化任务与候选生成进入安全骨干、safe shortlist、critic sidecar、softshield/fallback 和项目 full-physics 校核；GLM-4-9B-Chat-HF LoRA 在 scorer-level 替换上具备接口可行性。",
        "",
        "不能写：GLM 已经完成对 Qwen 的 planner-level 有效替换；GLM 已经带来稳定编排收益；softshield_v2 的收益由 GLM 单独贡献；converted/proxy 结果等同实际工程验证。",
        "",
        "## 5. Required Next Actions",
        "",
        "1. 重建 402 full physics 标注样本，并输出 dataset card / leakage audit。",
        "2. GLM-4-9B-Chat-HF LoRA 至少 30 epoch 或按早停策略完整训练。",
        "3. 做 scorer-level：numeric/current critic/Qwen/GLM zero-shot/GLM LoRA 对比。",
        "4. 做 planner-level：shadow、controlled activation、normal gate 三阶段回放。",
        "5. 只有 nonzero beneficial decision changes + full physics 不退化后，才能声明 GLM planner-level gain。",
    ]
    (out_dir / "402_e2e_pipeline_verification_master_report.md").write_text("\n".join(report), encoding="utf-8")
    summary = {
        "audit_dir": str(out_dir),
        "network_counts": network_counts,
        "smoke_success": smoke_success,
        "smoke_summary": smoke_summary,
        "glm_replacement_verdict": "interface_feasible_but_planner_gain_unproven",
        "recommended_next": "full_glm_finetune_plus_shadow_controlled_normal_planner_replay",
        "claim_boundary": "scorer-level evidence cannot be stated as planner-level gain",
    }
    write_json(out_dir / "402_e2e_pipeline_verification_summary.json", summary)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify 402 E2E maintenance pipeline with evidence artifacts.")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--progress-ckpt", default=str(DEFAULT_GLM_BEST_MODEL))
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--smoke-timeout", type=int, default=900)
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir).resolve() if args.output_dir else PROJECT_ROOT / "reports" / f"402_e2e_pipeline_verification_{timestamp}"
    for sub in ["reports", "tables", "figures", "logs", "metrics", "configs", "scripts", "intermediate"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    search_inventory(out_dir)
    network_counts = audit_stage0(out_dir)
    audit_stage1(out_dir)
    case, build_error = build_minimal_case(out_dir, args.seed)
    audit_stage2_3(out_dir, case, build_error)
    audit_stage5_6(out_dir)
    smoke_summary: Dict[str, Any]
    smoke_dir: Optional[Path] = None
    if args.skip_smoke:
        smoke_summary = {"success": False, "skipped": True, "reason": "--skip-smoke was set"}
        write_json(out_dir / "metrics" / "e2e_smoke_summary.json", smoke_summary)
        (out_dir / "reports" / "e2e_smoke_failure_report.md").write_text("# Smoke skipped\n\n`--skip-smoke` was set.\n", encoding="utf-8")
    else:
        smoke_summary = run_e2e_smoke(out_dir, args.seed, Path(args.progress_ckpt).resolve(), int(args.smoke_timeout))
        smoke_dir = Path(smoke_summary.get("smoke_dir", "")) if smoke_summary.get("smoke_dir") else None
        if smoke_dir and not smoke_dir.exists():
            smoke_dir = None
    audit_stage4(out_dir, smoke_dir)
    audit_stage7_8(out_dir, smoke_dir)
    audit_stage9(out_dir)
    write_full_run_plan(out_dir)
    write_master_report(out_dir, network_counts, smoke_summary)
    print(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
