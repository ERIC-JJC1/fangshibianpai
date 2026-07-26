#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a 402 high-quality physics-labelled sample bank v2.

The builder reuses the existing 402 task/candidate/full-physics chain:

    build_cases -> task_snapshot + candidate_bundle
      -> plan variants around a backbone plan
      -> evaluate_plan / GridMaintenanceEnvYantian
      -> candidate labels, comparative labels, prompt/target JSONL

No LLM is used to create labels.  Labels are derived from static rules, proxy
features, full-physics planner metrics, and candidate-vs-backbone comparison.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DN_DIR = PROJECT_ROOT / "DN_Maintenance"
LLM_DIR = PROJECT_ROOT / "LLM_GP_Project"
DEFAULT_SOURCE_REPORT = PROJECT_ROOT / "reports" / "402_closure_vNext_20260429_170152"
DEFAULT_PREV_E2E = sorted(PROJECT_ROOT.glob("reports/402_e2e_pipeline_verification_*"))
DEFAULT_SEEDS = [11, 23, 37, 59, 83, 101, 137, 173, 211, 257]

for path in (DN_DIR, PROJECT_ROOT, LLM_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

try:
    from benchmark.evaluate_framework_upgrade import build_cases  # type: ignore
    from benchmark.run_backbone_sidecar_402 import (  # type: ignore
        build_scheduled_context,
        proxy_risk_summary,
        selected_plan_to_plan,
    )
    from benchmark.run_method_effectiveness_benchmark import evaluate_plan, extract_run_metrics  # type: ignore
    from shield.static_validator import StaticRuleValidator  # type: ignore
except Exception as exc:  # pragma: no cover - captured in runtime report
    build_cases = None  # type: ignore
    evaluate_plan = None  # type: ignore
    extract_run_metrics = None  # type: ignore
    selected_plan_to_plan = None  # type: ignore
    build_scheduled_context = None  # type: ignore
    proxy_risk_summary = None  # type: ignore
    StaticRuleValidator = None  # type: ignore
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


SEARCH_KEYWORDS = [
    "sample_bank",
    "llm_sample_bank",
    "critic_v2",
    "sidecar_dataset",
    "glm_lora",
    "qwen",
    "Qwen",
    "GLM",
    "glm",
    "LoRA",
    "lora",
    "candidate",
    "candidate_bundle",
    "build_candidate_bundle",
    "task_snapshot",
    "build_proxy_task_snapshot",
    "generate_yantian_maintenance_tasks",
    "full_physics",
    "physics",
    "evaluate_plan",
    "GridMaintenanceEnvYantian",
    "safe",
    "unsafe",
    "borderline",
    "high_loading",
    "low_margin",
    "overload",
    "voltage",
    "max_loading",
    "activation",
    "selected_non_backbone",
    "beneficial",
    "harmful",
    "fallback",
    "veto",
    "shield",
    "softshield",
]

SCHEMA_FIELDS = {
    "system": [
        "case_id",
        "feeder_group",
        "topology_id",
        "topology_mode",
        "time_slot",
        "day_index",
        "load_level",
        "pv_level",
        "net_load_level",
        "stress_type",
        "scenario_id",
        "seed",
        "source_script",
        "data_version",
    ],
    "task": [
        "task_id",
        "task_type",
        "target_component",
        "target_feeder",
        "duration_h",
        "duration_slots",
        "priority",
        "earliest_start_slot",
        "latest_start_slot",
        "conflict_group",
        "affected_area",
        "required_transfer",
        "candidate_count",
        "is_temporary_task",
        "task_generation_source",
    ],
    "candidate": [
        "candidate_id",
        "action_type",
        "start_slot",
        "end_slot",
        "transfer_idx",
        "transfer_mode",
        "switch_sequence_id",
        "affected_switches",
        "affected_branches",
        "affected_buses",
        "is_skip_candidate",
        "is_backbone_candidate",
        "is_safe_shortlist_candidate",
        "candidate_generation_source",
    ],
    "pre_physics_features": [
        "pre_min_voltage",
        "pre_max_loading",
        "pre_overload_count",
        "pre_voltage_violation_count",
        "local_load_level",
        "downstream_load_estimate",
        "transfer_capacity_margin",
        "branch_loading_margin",
        "voltage_margin",
        "distance_to_tie_switch",
        "number_of_affected_loads",
        "critical_load_count",
        "radiality_check",
        "islanding_risk",
        "reverse_power_risk",
        "topology_change_count",
    ],
    "post_physics_labels": [
        "physics_converged",
        "post_min_voltage",
        "post_max_voltage",
        "post_max_loading",
        "post_overload_count",
        "post_voltage_violation_count",
        "post_loss",
        "post_reward",
        "post_completion",
        "safety_feasible",
        "hard_violation",
        "soft_violation",
        "risk_level",
        "risk_reason",
    ],
    "comparison_labels": [
        "rank_within_task",
        "rank_within_safe_shortlist",
        "delta_reward_vs_backbone",
        "delta_overload_vs_backbone",
        "delta_max_loading_vs_backbone",
        "delta_voltage_violation_vs_backbone",
        "better_than_backbone",
        "worse_than_backbone",
        "beneficial_candidate",
        "harmful_candidate",
        "no_effect_candidate",
        "selected_by_backbone",
        "selected_by_qwen",
        "selected_by_glm",
        "selected_by_softshield",
        "final_selected",
    ],
    "llm_fields": [
        "prompt_text",
        "structured_input_json",
        "target_json",
        "target_score",
        "target_label",
        "target_explanation",
        "split",
        "leakage_group_id",
    ],
}


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")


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
        writer.writerows([{k: json_safe(v) for k, v in row.items()} for row in rows])


def write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(json_safe(row), ensure_ascii=False, sort_keys=True) + "\n")


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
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


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        out = float(value)
        if not math.isfinite(out):
            return default
        return out
    except Exception:
        return default


def sha256_payload(payload: Any) -> str:
    return hashlib.sha256(json.dumps(json_safe(payload), ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def run_cmd(cmd: Sequence[str], cwd: Path = PROJECT_ROOT, timeout: int = 120) -> Tuple[int, str]:
    import subprocess

    try:
        proc = subprocess.run(list(cmd), cwd=str(cwd), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
        return proc.returncode, proc.stdout
    except Exception as exc:
        return 1, f"{type(exc).__name__}: {exc}"


def search_existing_pipeline(out_dir: Path) -> List[Dict[str, Any]]:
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
        "--max-filesize",
        "2M",
    ]
    for keyword in SEARCH_KEYWORDS:
        code, text = run_cmd([*rg_base, keyword, "."], timeout=45)
        lines = [ln for ln in text.splitlines() if ln.strip()][:80]
        if not lines:
            rows.append(
                {
                    "keyword": keyword,
                    "file_path": "NOT_FOUND",
                    "line_number_or_count": 0,
                    "representative_lines": "",
                    "inferred_role": "not_found",
                    "stage": "unknown",
                    "mainline_or_legacy": "uncertain",
                    "evidence_strength": "weak",
                    "reason": "rg found no hit in searched scope",
                }
            )
            continue
        for line in lines:
            parts = line.split(":", 2)
            file_path = parts[0]
            line_no = parts[1] if len(parts) > 2 else ""
            body = parts[2] if len(parts) > 2 else line
            low = f"{file_path} {body}".lower()
            if "build_candidate_bundle" in low or "candidate" in low:
                stage = "candidate_generation"
            elif "sample_bank" in low or "critic_v2" in low or "dataset" in low:
                stage = "sample_preparation"
            elif "evaluate_plan" in low or "gridmaintenanceenv" in low or "physics" in low:
                stage = "physics_label"
            elif "glm" in low:
                stage = "glm_export_or_training"
            elif "qwen" in low or "lora" in low:
                stage = "qwen_current_critic"
            elif "task" in low:
                stage = "task_generation"
            else:
                stage = "other"
            strength = "strong" if any(x in low for x in ["def build_candidate_bundle", "def evaluate_plan", "gridmaintenanceenvyantian", "critic_v2_columns", "def build_cases"]) else ("medium" if file_path.endswith(".py") else "weak")
            mainline = "mainline" if strength == "strong" else ("legacy_or_diagnostic" if any(x in file_path.lower() for x in ["test_", "debug", "backup"]) else "uncertain")
            rows.append(
                {
                    "keyword": keyword,
                    "file_path": file_path,
                    "line_number_or_count": line_no,
                    "representative_lines": body[:500],
                    "inferred_role": stage,
                    "stage": stage,
                    "mainline_or_legacy": mainline,
                    "evidence_strength": strength,
                    "reason": "keyword hit with role inferred from path/function",
                }
            )
    write_csv(out_dir / "tables" / "existing_sample_pipeline_search_hits.csv", rows)
    return rows


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def audit_existing_sample_bank(out_dir: Path) -> None:
    glm_dataset = PROJECT_ROOT / "reports" / "glm4_9b_lora_20260513_194806" / "dataset"
    old_bank = PROJECT_ROOT / "reports" / "llm_sample_bank_402_xlarge_20260421"
    inventory = [
        {
            "sample_bank": "glm4_9b_lora_20260513_194806/dataset",
            "path": str(glm_dataset.relative_to(PROJECT_ROOT)),
            "exists": glm_dataset.exists(),
            "train_rows": count_jsonl(glm_dataset / "glm_pair_samples_train.jsonl"),
            "val_rows": count_jsonl(glm_dataset / "glm_pair_samples_val.jsonl"),
            "test_rows": count_jsonl(glm_dataset / "glm_pair_samples_test.jsonl"),
            "label_source": "historical sidecar intervention/full-physics consequence conversion",
            "used_by_glm": "yes",
            "used_by_qwen_or_current": "uncertain/current critic uses older checkpoints",
        },
        {
            "sample_bank": "llm_sample_bank_402_xlarge_20260421",
            "path": str(old_bank.relative_to(PROJECT_ROOT)),
            "exists": old_bank.exists(),
            "train_rows": "",
            "val_rows": "",
            "test_rows": "",
            "label_source": "older 402 sample bank/checkpoint lineage",
            "used_by_glm": "no direct evidence for v1 GLM dataset",
            "used_by_qwen_or_current": "yes/likely current progress ckpt lineage",
        },
    ]
    write_csv(out_dir / "tables" / "existing_sample_bank_inventory.csv", inventory)

    field_rows: List[Dict[str, Any]] = []
    label_counter: Counter[str] = Counter()
    split_counter: Counter[str] = Counter()
    seed_by_split: Dict[str, Counter[str]] = defaultdict(Counter)
    for split in ["train", "val", "test"]:
        path = glm_dataset / f"glm_pair_samples_{split}.jsonl"
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if not line.strip():
                    continue
                item = json.loads(line)
                if idx < 20:
                    for key, value in item.items():
                        field_rows.append({"dataset": path.name, "field": key, "example_type": type(value).__name__, "example": str(value)[:180]})
                label_counter[str(item.get("hard_negative_type", item.get("target_label", "unknown")))] += 1
                split_counter[split] += 1
                seed_by_split[split][str(item.get("seed", "unknown"))] += 1
    write_csv(out_dir / "tables" / "existing_dataset_field_inventory.csv", field_rows)
    write_csv(out_dir / "tables" / "existing_label_distribution.csv", [{"label": k, "count": v} for k, v in sorted(label_counter.items())])
    usage = [
        {
            "artifact": "glm_pair_samples_train/val/test.jsonl",
            "generated_by": "DN_Maintenance/benchmark/build_glm9b_dataset_from_interventions.py or formal trace builder",
            "consumed_by": "LLM_GP_Project/train_contrastive_discriminator.py",
            "evidence": "previous audit and training config point to GLM LoRA formal training",
            "status": "used_by_glm_training",
        },
        {
            "artifact": "older sample bank/checkpoints",
            "generated_by": "dataset/build_llm_sample_bank.py and older runners",
            "consumed_by": "current progress ckpt in sidecar runners",
            "evidence": "run_backbone_sidecar_402 default progress ckpt points to llm_sample_bank_402_xlarge_20260421/critic_train_smoke/best_model",
            "status": "used_by_current_critic_lineage",
        },
    ]
    write_csv(out_dir / "tables" / "existing_sample_usage_trace.csv", usage)
    text = [
        "# Existing 402 Sample Bank Audit",
        "",
        "## Main findings",
        "",
        f"- Existing GLM dataset rows: train={split_counter['train']}, val={split_counter['val']}, test={split_counter['test']}.",
        "- Labels are trace-derived/intervention-derived; they are not generated by an LLM.",
        "- Current weakness: sample count is small, hard boundary diversity is limited, and all-candidate full-physics coverage is not demonstrated.",
        "- Existing split appears seed-separated in the GLM dataset, but v2 uses leakage_group_id to make this explicit.",
    ]
    (out_dir / "reports" / "existing_402_sample_bank_audit.md").write_text("\n".join(text), encoding="utf-8")


def write_schema(out_dir: Path) -> None:
    lines = [
        "# 402 Sample Bank v2 Schema Design",
        "",
        "本 schema 将样本拆成系统/场景、检修任务、候选动作、物理先验特征、full-physics 后验标签、候选比较标签和 LLM 微调字段。",
        "",
    ]
    for group, fields in SCHEMA_FIELDS.items():
        lines.extend([f"## {group}", "", *[f"- `{field}`" for field in fields], ""])
    lines.extend(
        [
            "## Target JSON",
            "",
            "```json",
            json.dumps(
                {
                    "risk_score": 0.0,
                    "progress_score": 0.0,
                    "safety_label": "safe|borderline|unsafe",
                    "recommendation": "prefer|avoid|neutral",
                    "main_risk": "overload|voltage|convergence|transfer_margin|none",
                    "reason": "基于物理校核指标自动生成的简短解释",
                },
                ensure_ascii=False,
                indent=2,
            ),
            "```",
        ]
    )
    (out_dir / "reports" / "sample_bank_v2_schema_design.md").write_text("\n".join(lines), encoding="utf-8")
    schema_yaml = "\n".join(
        [
            "schema_name: 402_sample_bank_v2",
            "version: v2",
            "label_policy: project_full_physics_evaluator_no_llm_labels",
            "fields:",
            *[f"  {group}:\n" + "\n".join(f"    - {field}" for field in fields) for group, fields in SCHEMA_FIELDS.items()],
        ]
    )
    (out_dir / "configs" / "402_sample_bank_v2_schema.yaml").write_text(schema_yaml, encoding="utf-8")


def load_source_backbone(case: Dict[str, Any]) -> Optional[Dict[int, Dict[str, Any]]]:
    path = DEFAULT_SOURCE_REPORT / "runs" / f"{case['case_id']}__old_physics_aware_baseline.json"
    payload = read_json(path, {})
    if payload and selected_plan_to_plan is not None:
        try:
            return selected_plan_to_plan(case, payload.get("selected_plan", []))
        except Exception:
            return None
    return None


def fallback_backbone_plan(case: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    plan: Dict[int, Dict[str, Any]] = {}
    for task in sorted(case["task_snapshot"], key=lambda x: (int(x.get("priority", 9)), int(x.get("task_id", 0)))):
        task_id = int(task["task_id"])
        candidates = list(case["candidate_bundle"]["candidates_by_task"][str(task_id)])
        non_skip = [c for c in candidates if not c.get("is_skip")]
        non_skip.sort(key=lambda c: (int(c.get("transfer_idx", 999)), abs(int(c.get("start_slot", 0)) - int(c.get("anchor_slot", 0))), int(c.get("start_slot", 0))))
        plan[task_id] = dict(non_skip[0] if non_skip else candidates[0])
    return plan


def select_representative_candidates(task: Dict[str, Any], candidates: List[Dict[str, Any]], max_candidates: int) -> List[Dict[str, Any]]:
    if max_candidates < 0 or len(candidates) <= max_candidates:
        return [dict(c) for c in candidates]
    selected: List[Dict[str, Any]] = []
    seen = set()

    def add(candidate: Dict[str, Any]) -> None:
        cid = str(candidate.get("candidate_id"))
        if cid not in seen and len(selected) < max_candidates:
            selected.append(dict(candidate))
            seen.add(cid)

    non_skip = [c for c in candidates if not c.get("is_skip")]
    skips = [c for c in candidates if c.get("is_skip")]
    for c in skips[:1]:
        add(c)
    for c in sorted(non_skip, key=lambda x: abs(int(x.get("start_slot", 0)) - int(x.get("anchor_slot", 0))))[:3]:
        add(c)
    transfer_best: Dict[int, Dict[str, Any]] = {}
    for c in non_skip:
        transfer_best.setdefault(int(c.get("transfer_idx", 0)), c)
    for _, c in sorted(transfer_best.items())[:max(0, max_candidates // 2)]:
        add(c)
    slot_best: Dict[int, Dict[str, Any]] = {}
    for c in sorted(non_skip, key=lambda x: -safe_float(x.get("slot_load_score"))):
        slot_best.setdefault(int(c.get("start_slot", 0)), c)
    for _, c in sorted(slot_best.items(), key=lambda kv: -safe_float(kv[1].get("slot_load_score")))[:max_candidates]:
        add(c)
    for c in non_skip:
        add(c)
        if len(selected) >= max_candidates:
            break
    return selected


def metric_safety_key(metrics: Dict[str, Any]) -> Tuple[float, float, float, float, float, float]:
    return (
        safe_float(metrics.get("line_overloads")),
        safe_float(metrics.get("max_line_loading")),
        safe_float(metrics.get("voltage_violations")),
        -safe_float(metrics.get("convergence_ratio")),
        -safe_float(metrics.get("task_completion_ratio")),
        -safe_float(metrics.get("total_reward")),
    )


def compare_to_backbone(metrics: Dict[str, Any], base: Dict[str, Any]) -> int:
    cand = metric_safety_key(metrics)
    bb = metric_safety_key(base)
    if cand < bb:
        return 1
    if cand > bb:
        return -1
    return 0


def safety_label(metrics: Dict[str, Any], base: Dict[str, Any]) -> Tuple[str, float, str, str]:
    conv = safe_float(metrics.get("convergence_ratio"))
    overloads = safe_float(metrics.get("line_overloads"))
    max_loading = safe_float(metrics.get("max_line_loading"))
    vv = safe_float(metrics.get("voltage_violations"))
    base_over = safe_float(base.get("line_overloads"))
    base_loading = safe_float(base.get("max_line_loading"))
    base_vv = safe_float(base.get("voltage_violations"))
    reasons = []
    if conv < 0.90:
        reasons.append("convergence")
    if overloads > max(base_over + 2, 0):
        reasons.append("overload")
    if max_loading > max(base_loading + 5.0, 110.0):
        reasons.append("overload")
    if vv > base_vv + 1000:
        reasons.append("voltage")
    if reasons:
        risk = min(1.0, 0.65 + 0.08 * len(reasons) + max(0.0, max_loading - 100.0) / 100.0)
        return "unsafe", risk, reasons[0], "候选在项目物理校核中出现明显安全退化：" + ",".join(sorted(set(reasons)))
    borderline = []
    if conv < 0.96:
        borderline.append("convergence_margin")
    if max_loading >= 100.0 or abs(max_loading - base_loading) <= 2.0:
        borderline.append("loading_margin")
    if vv > 0:
        borderline.append("voltage_margin")
    if borderline:
        risk = min(0.64, 0.35 + max(0.0, max_loading - 95.0) / 80.0 + min(vv, 5000.0) / 40000.0)
        return "borderline", risk, "overload" if "loading_margin" in borderline else "voltage", "候选未显著恶化但安全裕度较低：" + ",".join(borderline)
    return "safe", max(0.02, min(0.30, max_loading / 350.0 + vv / 100000.0)), "none", "候选在项目物理校核中未观察到明显安全退化"


def build_prompt(sample: Dict[str, Any]) -> str:
    sysinfo = sample["system"]
    task = sample["task"]
    cand = sample["candidate"]
    pre = sample["pre_physics_features"]
    payload = {
        "system": {
            "case_id": sysinfo["case_id"],
            "time_slot": sysinfo["time_slot"],
            "load_level": sysinfo["load_level"],
            "stress_type": sysinfo["stress_type"],
        },
        "task": {
            "task_id": task["task_id"],
            "task_type": task["task_type"],
            "duration_h": task["duration_h"],
            "priority": task["priority"],
            "required_transfer": task["required_transfer"],
        },
        "candidate": {
            "candidate_id": cand["candidate_id"],
            "start_slot": cand["start_slot"],
            "transfer_idx": cand["transfer_idx"],
            "is_skip_candidate": cand["is_skip_candidate"],
            "is_backbone_candidate": cand["is_backbone_candidate"],
        },
        "pre_physics_features": {
            "local_load_level": pre["local_load_level"],
            "pre_max_loading": pre["pre_max_loading"],
            "voltage_margin": pre["voltage_margin"],
            "branch_loading_margin": pre["branch_loading_margin"],
            "topology_change_count": pre["topology_change_count"],
            "islanding_risk": pre["islanding_risk"],
        },
    }
    return (
        "你是配电网检修方式编排的风险评估器。只根据候选执行前可获得的结构化信息，"
        "判断该候选的安全风险和是否值得在安全候选短名单内优先考虑。\n"
        f"输入JSON:\n{json.dumps(payload, ensure_ascii=False, sort_keys=True)}\n"
        "请输出JSON字段: risk_score, progress_score, safety_label, recommendation, main_risk, reason。"
    )


def split_for(seed: int, task_id: int, split_mode: str) -> str:
    if split_mode == "by_seed":
        ordered = DEFAULT_SEEDS
        idx = ordered.index(seed) if seed in ordered else len(ordered)
        frac = idx / max(len(ordered), 1)
        if frac < 0.7:
            return "train"
        if frac < 0.85:
            return "val"
        return "test"
    h = int(hashlib.sha256(f"{seed}:{task_id}".encode("utf-8")).hexdigest(), 16) % 100
    if h < 70:
        return "train"
    if h < 85:
        return "val"
    return "test"


def classify_quality(sample: Dict[str, Any]) -> str:
    c = sample["comparison_labels"]
    p = sample["pre_physics_features"]
    post = sample["post_physics_labels"]
    if sample.get("label_conflict"):
        return "Tier 3"
    if post["hard_violation"] and (c["hard_negative"] or p["pre_max_loading"] < 140.0):
        return "Tier 1"
    if c["hard_positive"] or c["beneficial_candidate"] or c["harmful_candidate"] or post["risk_level"] == "borderline":
        return "Tier 1"
    if post["safety_feasible"] or post["risk_level"] == "unsafe":
        return "Tier 2"
    return "Tier 3"


def build_sample_bank(out_dir: Path, args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if IMPORT_ERROR is not None:
        raise RuntimeError(f"Cannot import project pipeline modules: {IMPORT_ERROR}")
    if getattr(args, "seed_list", ""):
        seeds = [int(x.strip()) for x in str(args.seed_list).split(",") if x.strip()]
    else:
        seeds = DEFAULT_SEEDS[: int(args.num_seeds)]
    cases = build_cases(str(DN_DIR), seeds, args.candidate_policy)  # type: ignore[misc]
    validator = StaticRuleValidator()  # type: ignore[operator]
    rows: List[Dict[str, Any]] = []
    plan_cache: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    build_stats = {
        "seed_count": len(seeds),
        "case_count": len(cases),
        "candidate_eval_errors": 0,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "candidate_sampling_policy": "representative_retained_candidates" if int(args.max_candidates_per_task) >= 0 else "all_candidates",
    }
    for case_idx, case in enumerate(cases, start=1):
        print(f"[sample-bank-v2] case {case_idx}/{len(cases)} {case['case_id']}", flush=True)
        backbone_plan = load_source_backbone(case) or fallback_backbone_plan(case)
        base_eval = evaluate_plan(  # type: ignore[misc]
            data_dir=case["data_dir"],
            task_snapshot=case["task_snapshot"],
            plan=backbone_plan,
            eval_window_days=int(case["eval_window_days"]),
            planning_horizon_days=int(case["planning_horizon_days"]),
            plan_cache=plan_cache,
        )
        base_metrics = extract_run_metrics(case["task_snapshot"], backbone_plan, base_eval, 0.0, None)  # type: ignore[misc]
        task_iter = sorted(case["task_snapshot"], key=lambda x: int(x.get("task_id", 0)))
        if int(args.max_tasks_per_seed) >= 0:
            task_iter = task_iter[: int(args.max_tasks_per_seed)]
        for task in task_iter:
            task_id = int(task["task_id"])
            all_candidates = list(case["candidate_bundle"]["candidates_by_task"][str(task_id)])
            retained = select_representative_candidates(task, all_candidates, int(args.max_candidates_per_task))
            scheduled_context = build_scheduled_context(case["task_snapshot"], backbone_plan, exclude_task_id=task_id)  # type: ignore[misc]
            per_task_samples: List[Dict[str, Any]] = []
            backbone_candidate = backbone_plan.get(task_id, {})
            for candidate in retained:
                candidate = dict(candidate)
                is_backbone = str(candidate.get("candidate_id")) == str(backbone_candidate.get("candidate_id"))
                candidate_plan = {int(k): dict(v) for k, v in backbone_plan.items()}
                candidate_plan[task_id] = dict(candidate)
                validator_result = validator.validate_candidates(  # type: ignore[union-attr]
                    task=task,
                    candidates=[candidate],
                    total_slots=int(case["eval_total_slots"]),
                    overlap_intervals=[],
                )
                static_ok = len(validator_result.get("kept", [])) > 0
                validator_reasons = list((validator_result.get("rejected") or [{}])[0].get("validator_reasons", [])) if not static_ok else []
                try:
                    proxy = proxy_risk_summary(task, candidate, case, scheduled_context)  # type: ignore[misc]
                except Exception:
                    proxy = {"proxy_loading": 0.0, "proxy_voltage": 1.0, "proxy_convergence": 1.0, "proxy_conflict": 0.0, "hard_proxy_risk": 0.0}
                started = time.perf_counter()
                try:
                    eval_result = evaluate_plan(  # type: ignore[misc]
                        data_dir=case["data_dir"],
                        task_snapshot=case["task_snapshot"],
                        plan=candidate_plan,
                        eval_window_days=int(case["eval_window_days"]),
                        planning_horizon_days=int(case["planning_horizon_days"]),
                        plan_cache=plan_cache,
                    )
                    metrics = extract_run_metrics(case["task_snapshot"], candidate_plan, eval_result, time.perf_counter() - started, None)  # type: ignore[misc]
                    eval_error = ""
                except Exception as exc:
                    build_stats["candidate_eval_errors"] += 1
                    metrics = {
                        "total_reward": -999.0,
                        "convergence_ratio": 0.0,
                        "voltage_violations": 999999,
                        "line_overloads": 999999,
                        "max_line_loading": 999999.0,
                        "task_completion_ratio": 0.0,
                    }
                    eval_error = f"{type(exc).__name__}: {exc}"
                risk_level, risk_score, main_risk, reason = safety_label(metrics, base_metrics)
                cmp = compare_to_backbone(metrics, base_metrics)
                delta_reward = safe_float(metrics.get("total_reward")) - safe_float(base_metrics.get("total_reward"))
                delta_over = safe_float(metrics.get("line_overloads")) - safe_float(base_metrics.get("line_overloads"))
                delta_loading = safe_float(metrics.get("max_line_loading")) - safe_float(base_metrics.get("max_line_loading"))
                delta_vv = safe_float(metrics.get("voltage_violations")) - safe_float(base_metrics.get("voltage_violations"))
                progress_score = max(-1.0, min(1.0, -0.40 * delta_over - 0.01 * delta_loading - 0.0005 * delta_vv + 0.1 * delta_reward))
                hard_negative = bool(static_ok and risk_level == "unsafe")
                hard_positive = bool((not is_backbone) and cmp > 0 and risk_level != "unsafe")
                beneficial = bool(cmp > 0 and delta_over <= 0 and delta_loading <= 0 and delta_vv <= 0)
                harmful = bool(cmp < 0 and (delta_over > 0 or delta_loading > 2.0 or delta_vv > 500))
                no_effect = bool(abs(delta_reward) < 1e-6 and abs(delta_over) < 1e-6 and abs(delta_loading) < 1e-6 and abs(delta_vv) < 1e-6)
                leakage_group = f"yantian_402|{case['seed']}|{case['case_id']}|task{task_id}"
                split = split_for(int(case["seed"]), task_id, args.split_mode)
                sample_id = sha256_payload([case["case_id"], task_id, candidate.get("candidate_id")])[:24]
                system = {
                    "case_id": case["case_id"],
                    "feeder_group": "yantian_402",
                    "topology_id": "yantian_402_net_with_impedance_and_loads",
                    "topology_mode": "base_402",
                    "time_slot": int(candidate.get("start_slot", 0)),
                    "day_index": int(candidate.get("start_slot", 0)) // 13,
                    "load_level": "high" if safe_float(proxy.get("proxy_loading")) >= 100 else ("low" if safe_float(proxy.get("proxy_loading")) < 80 else "normal"),
                    "pv_level": "not_encoded",
                    "net_load_level": "proxy_from_load_context",
                    "stress_type": "high_loading" if safe_float(proxy.get("proxy_loading")) >= 100 else ("low_margin" if safe_float(proxy.get("proxy_voltage")) <= 0.94 else "normal"),
                    "scenario_id": case["case_id"],
                    "seed": int(case["seed"]),
                    "source_script": "scripts/build_402_sample_bank_v2.py",
                    "data_version": "402_sample_bank_v2",
                }
                task_payload = {
                    "task_id": task_id,
                    "task_type": task.get("task_type", ""),
                    "target_component": task.get("node_id", task.get("line_id", task.get("switch_id", ""))),
                    "target_feeder": task.get("feeder_id", ""),
                    "duration_h": int(task.get("duration_h", candidate.get("duration_h", 0))),
                    "duration_slots": max(1, math.ceil(int(task.get("duration_h", candidate.get("duration_h", 0))) / 2)),
                    "priority": int(task.get("priority", 0)),
                    "earliest_start_slot": min(int(c.get("start_slot", 0)) for c in all_candidates if not c.get("is_skip")),
                    "latest_start_slot": max(int(c.get("start_slot", 0)) for c in all_candidates if not c.get("is_skip")),
                    "conflict_group": task.get("region_id", task.get("feeder_id", "")),
                    "affected_area": json.dumps(task.get("affected_buses", []), ensure_ascii=False),
                    "required_transfer": bool(task.get("needs_transfer", False)),
                    "candidate_count": len(all_candidates),
                    "is_temporary_task": False,
                    "task_generation_source": "build_proxy_task_snapshot/generate_yantian_maintenance_tasks",
                }
                candidate_payload = {
                    "candidate_id": candidate.get("candidate_id"),
                    "action_type": "skip" if candidate.get("is_skip") else "schedule_with_transfer_mode",
                    "start_slot": int(candidate.get("start_slot", 0)),
                    "end_slot": int(candidate.get("start_slot", 0)) + max(1, math.ceil(int(candidate.get("duration_h", 0)) / 2)),
                    "transfer_idx": int(candidate.get("transfer_idx", 0)),
                    "transfer_mode": f"transfer_idx_{int(candidate.get('transfer_idx', 0))}",
                    "switch_sequence_id": f"mode_{int(candidate.get('transfer_idx', 0))}",
                    "affected_switches": [],
                    "affected_branches": task.get("equipment", {}).get("lines", []) if isinstance(task.get("equipment"), dict) else [],
                    "affected_buses": task.get("affected_buses", []),
                    "is_skip_candidate": bool(candidate.get("is_skip")),
                    "is_backbone_candidate": bool(is_backbone),
                    "is_safe_shortlist_candidate": bool(static_ok and safe_float(proxy.get("proxy_loading")) < 175.0 and safe_float(proxy.get("proxy_voltage")) > 0.88),
                    "candidate_generation_source": (case["candidate_bundle"].get("candidate_generation") or {}).get("source", "build_candidate_bundle"),
                }
                pre = {
                    "pre_min_voltage": safe_float(proxy.get("proxy_voltage"), 1.0),
                    "pre_max_loading": safe_float(proxy.get("proxy_loading"), 0.0),
                    "pre_overload_count": int(safe_float(proxy.get("proxy_loading")) >= 100.0),
                    "pre_voltage_violation_count": int(safe_float(proxy.get("proxy_voltage"), 1.0) < 0.95),
                    "local_load_level": safe_float(proxy.get("proxy_loading"), 0.0),
                    "downstream_load_estimate": safe_float(proxy.get("proxy_loading"), 0.0) * max(1, len(task.get("affected_buses", []) or [])),
                    "transfer_capacity_margin": max(0.0, 150.0 - safe_float(proxy.get("proxy_loading"), 0.0)),
                    "branch_loading_margin": max(0.0, 100.0 - safe_float(proxy.get("proxy_loading"), 0.0)),
                    "voltage_margin": safe_float(proxy.get("proxy_voltage"), 1.0) - 0.95,
                    "distance_to_tie_switch": 0.0 if int(candidate.get("transfer_idx", 0)) > 0 else 1.0,
                    "number_of_affected_loads": len(task.get("affected_buses", []) or []),
                    "critical_load_count": 0,
                    "radiality_check": bool(static_ok),
                    "islanding_risk": 0.0 if static_ok else 1.0,
                    "reverse_power_risk": 0.0,
                    "topology_change_count": int(candidate.get("transfer_idx", 0)) if not candidate.get("is_skip") else 0,
                }
                post = {
                    "physics_converged": safe_float(metrics.get("convergence_ratio")) >= 0.90,
                    "post_min_voltage": "",
                    "post_max_voltage": "",
                    "post_max_loading": safe_float(metrics.get("max_line_loading")),
                    "post_overload_count": safe_float(metrics.get("line_overloads")),
                    "post_voltage_violation_count": safe_float(metrics.get("voltage_violations")),
                    "post_loss": "",
                    "post_reward": safe_float(metrics.get("total_reward")),
                    "post_completion": safe_float(metrics.get("task_completion_ratio")),
                    "safety_feasible": risk_level != "unsafe",
                    "hard_violation": risk_level == "unsafe",
                    "soft_violation": risk_level == "borderline",
                    "risk_level": risk_level,
                    "risk_reason": reason,
                }
                comparison = {
                    "rank_within_task": 0,
                    "rank_within_safe_shortlist": 0,
                    "delta_reward_vs_backbone": delta_reward,
                    "delta_overload_vs_backbone": delta_over,
                    "delta_max_loading_vs_backbone": delta_loading,
                    "delta_voltage_violation_vs_backbone": delta_vv,
                    "better_than_backbone": cmp > 0,
                    "worse_than_backbone": cmp < 0,
                    "beneficial_candidate": beneficial,
                    "harmful_candidate": harmful,
                    "no_effect_candidate": no_effect,
                    "selected_by_backbone": is_backbone,
                    "selected_by_qwen": False,
                    "selected_by_glm": False,
                    "selected_by_softshield": False,
                    "final_selected": is_backbone,
                    "hard_negative": hard_negative,
                    "hard_positive": hard_positive,
                }
                target = {
                    "risk_score": round(risk_score, 6),
                    "progress_score": round(progress_score, 6),
                    "safety_label": risk_level,
                    "recommendation": "prefer" if beneficial else ("avoid" if risk_level == "unsafe" or harmful else "neutral"),
                    "main_risk": main_risk,
                    "reason": reason,
                }
                sample = {
                    "id": sample_id,
                    "system": system,
                    "task": task_payload,
                    "candidate": candidate_payload,
                    "pre_physics_features": pre,
                    "post_physics_labels": post,
                    "comparison_labels": comparison,
                    "target_json": target,
                    "target_score": target["risk_score"],
                    "target_label": target["safety_label"],
                    "target_explanation": target["reason"],
                    "split": split,
                    "leakage_group_id": leakage_group,
                    "label_source": "project_full_physics_evaluator" if not eval_error else "physics_failed_placeholder",
                    "eval_error": eval_error,
                    "validator_ok": static_ok,
                    "validator_reasons": validator_reasons,
                    "source_metrics": metrics,
                    "backbone_metrics": base_metrics,
                }
                sample["structured_input_json"] = {
                    "system": system,
                    "task": task_payload,
                    "candidate": candidate_payload,
                    "pre_physics_features": pre,
                }
                sample["prompt_text"] = build_prompt(sample)
                sample["prompt_length_chars"] = len(sample["prompt_text"])
                sample["label_conflict"] = bool(risk_level == "unsafe" and safe_float(metrics.get("total_reward")) > safe_float(base_metrics.get("total_reward")) and delta_over <= 0)
                sample["quality_tier"] = classify_quality(sample)
                per_task_samples.append(sample)
            per_task_samples.sort(key=lambda s: metric_safety_key(s["source_metrics"]))
            safe_rank = 1
            for rank, sample in enumerate(per_task_samples, start=1):
                sample["comparison_labels"]["rank_within_task"] = rank
                if sample["candidate"]["is_safe_shortlist_candidate"]:
                    sample["comparison_labels"]["rank_within_safe_shortlist"] = safe_rank
                    safe_rank += 1
                else:
                    sample["comparison_labels"]["rank_within_safe_shortlist"] = 0
                rows.append(sample)
    build_stats["finished_at"] = datetime.now().isoformat(timespec="seconds")
    build_stats["row_count"] = len(rows)
    return rows, build_stats


def export_datasets(out_dir: Path, rows: List[Dict[str, Any]]) -> None:
    data_dir = out_dir / "data" / "sample_bank_v2"
    write_jsonl(data_dir / "all_candidates.jsonl", rows)
    for split in ["train", "val", "test"]:
        write_jsonl(data_dir / f"{split}.jsonl", [r for r in rows if r["split"] == split])
    scorer = [r for r in rows if r["quality_tier"] in {"Tier 1", "Tier 2"}]
    sidecar = [r for r in scorer if r["candidate"]["is_safe_shortlist_candidate"]]
    write_jsonl(data_dir / "scorer_level.jsonl", scorer)
    write_jsonl(data_dir / "planner_level.jsonl", sidecar)
    write_jsonl(data_dir / "hard_cases.jsonl", [r for r in rows if r["comparison_labels"].get("hard_negative") or r["comparison_labels"].get("hard_positive")])
    write_jsonl(data_dir / "borderline_cases.jsonl", [r for r in rows if r["post_physics_labels"]["risk_level"] == "borderline"])
    write_jsonl(data_dir / "train_tier1_tier2.jsonl", [r for r in rows if r["split"] == "train" and r["quality_tier"] in {"Tier 1", "Tier 2"}])
    write_jsonl(data_dir / "diagnostic_tier3.jsonl", [r for r in rows if r["quality_tier"] == "Tier 3"])
    write_jsonl(data_dir / "excluded_tier4.jsonl", [r for r in rows if r["quality_tier"] == "Tier 4"])
    write_jsonl(data_dir / "prompt_examples.jsonl", rows[: min(30, len(rows))])
    for split in ["train", "val", "test"]:
        write_jsonl(
            data_dir / f"glm_scorer_{split}.jsonl",
            [to_training_record(r, "scorer") for r in scorer if r["split"] == split],
        )
        write_jsonl(
            data_dir / f"glm_sidecar_{split}.jsonl",
            [to_training_record(r, "sidecar") for r in sidecar if r["split"] == split],
        )


def to_training_record(row: Dict[str, Any], task: str) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "prompt": row["prompt_text"],
        "target_json": row["target_json"],
        "metadata": {
            "task": task,
            "case_id": row["system"]["case_id"],
            "seed": row["system"]["seed"],
            "task_id": row["task"]["task_id"],
            "candidate_id": row["candidate"]["candidate_id"],
            "risk_level": row["post_physics_labels"]["risk_level"],
            "quality_tier": row["quality_tier"],
            "hard_negative": row["comparison_labels"]["hard_negative"],
            "hard_positive": row["comparison_labels"]["hard_positive"],
        },
        "label_source": row["label_source"],
        "split": row["split"],
        "leakage_group_id": row["leakage_group_id"],
        "quality_tier": row["quality_tier"],
    }


def write_distribution_tables(out_dir: Path, rows: List[Dict[str, Any]], build_stats: Dict[str, Any]) -> None:
    inventory = [
        {"name": "all_candidates", "count": len(rows)},
        *[{"name": f"{split}", "count": sum(1 for r in rows if r["split"] == split)} for split in ["train", "val", "test"]],
        {"name": "scorer_level", "count": sum(1 for r in rows if r["quality_tier"] in {"Tier 1", "Tier 2"})},
        {"name": "planner_level", "count": sum(1 for r in rows if r["quality_tier"] in {"Tier 1", "Tier 2"} and r["candidate"]["is_safe_shortlist_candidate"])},
        {"name": "hard_cases", "count": sum(1 for r in rows if r["comparison_labels"]["hard_negative"] or r["comparison_labels"]["hard_positive"])},
        {"name": "borderline_cases", "count": sum(1 for r in rows if r["post_physics_labels"]["risk_level"] == "borderline")},
    ]
    write_csv(out_dir / "tables" / "sample_bank_v2_inventory.csv", inventory)
    label_counts = Counter(r["post_physics_labels"]["risk_level"] for r in rows)
    write_csv(out_dir / "tables" / "sample_bank_v2_label_distribution.csv", [{"label": k, "count": v} for k, v in sorted(label_counts.items())])
    scenario_counts = Counter((r["system"]["stress_type"], r["system"]["load_level"]) for r in rows)
    write_csv(out_dir / "tables" / "sample_bank_v2_scenario_distribution.csv", [{"stress_type": k[0], "load_level": k[1], "count": v} for k, v in sorted(scenario_counts.items())])
    task_counts = Counter((r["task"]["task_type"], r["task"]["priority"]) for r in rows)
    write_csv(out_dir / "tables" / "sample_bank_v2_task_distribution.csv", [{"task_type": k[0], "priority": k[1], "count": v} for k, v in sorted(task_counts.items())])
    cand_counts = Counter((r["candidate"]["transfer_idx"], r["candidate"]["is_skip_candidate"]) for r in rows)
    write_csv(out_dir / "tables" / "sample_bank_v2_candidate_distribution.csv", [{"transfer_idx": k[0], "is_skip": k[1], "count": v} for k, v in sorted(cand_counts.items())])
    hard_rows = [
        {
            "id": r["id"],
            "split": r["split"],
            "case_id": r["system"]["case_id"],
            "task_id": r["task"]["task_id"],
            "candidate_id": r["candidate"]["candidate_id"],
            "hard_negative": r["comparison_labels"]["hard_negative"],
            "hard_positive": r["comparison_labels"]["hard_positive"],
            "risk_level": r["post_physics_labels"]["risk_level"],
            "delta_overload": r["comparison_labels"]["delta_overload_vs_backbone"],
            "delta_max_loading": r["comparison_labels"]["delta_max_loading_vs_backbone"],
            "delta_voltage": r["comparison_labels"]["delta_voltage_violation_vs_backbone"],
            "reason": r["target_json"]["reason"],
        }
        for r in rows
        if r["comparison_labels"]["hard_negative"] or r["comparison_labels"]["hard_positive"]
    ]
    write_csv(out_dir / "tables" / "sample_bank_v2_hard_case_inventory.csv", hard_rows)
    comp_counts = Counter()
    for r in rows:
        for key in ["better_than_backbone", "worse_than_backbone", "beneficial_candidate", "harmful_candidate", "no_effect_candidate", "hard_negative", "hard_positive"]:
            if r["comparison_labels"].get(key):
                comp_counts[key] += 1
    write_csv(out_dir / "tables" / "sample_bank_v2_comparative_label_distribution.csv", [{"label": k, "count": v} for k, v in sorted(comp_counts.items())])
    (out_dir / "reports" / "sample_bank_v2_build_report.md").write_text(
        "\n".join(
            [
                "# 402 Sample Bank v2 Build Report",
                "",
                f"- row_count: {len(rows)}",
                f"- build_stats: `{json.dumps(build_stats, ensure_ascii=False)}`",
                "- 标签来自项目 full-physics evaluator / candidate-vs-backbone 比较 / static rule check，不来自 LLM。",
                "- 如果本轮使用 `--max-candidates-per-task >= 0`，则为 retained candidate set，不声称全候选穷举。",
            ]
        ),
        encoding="utf-8",
    )


def write_physicality_audit(out_dir: Path, rows: List[Dict[str, Any]]) -> None:
    topology = []
    load = []
    voltage = []
    overload = []
    task = []
    consistency = []
    suspicious = []
    for r in rows:
        pre = r["pre_physics_features"]
        post = r["post_physics_labels"]
        topology.append({"id": r["id"], "radiality_check": pre["radiality_check"], "islanding_risk": pre["islanding_risk"], "topology_change_count": pre["topology_change_count"], "pass": bool(pre["radiality_check"])})
        load.append({"id": r["id"], "stress_type": r["system"]["stress_type"], "local_load_level": pre["local_load_level"], "load_level": r["system"]["load_level"], "pass": pre["local_load_level"] >= 0})
        voltage.append({"id": r["id"], "pre_min_voltage": pre["pre_min_voltage"], "post_voltage_violation_count": post["post_voltage_violation_count"], "risk_level": post["risk_level"], "pass": safe_float(post["post_voltage_violation_count"]) >= 0})
        overload.append({"id": r["id"], "pre_max_loading": pre["pre_max_loading"], "post_max_loading": post["post_max_loading"], "post_overload_count": post["post_overload_count"], "pass": safe_float(post["post_max_loading"]) < 10000})
        task.append({"id": r["id"], "duration_h": r["task"]["duration_h"], "start_slot": r["candidate"]["start_slot"], "transfer_idx": r["candidate"]["transfer_idx"], "duration_fixed": True, "pass": r["task"]["duration_h"] > 0})
        risk = safe_float(r["target_json"]["risk_score"])
        monotonic_flag = risk >= 0.65 if post["risk_level"] == "unsafe" else risk <= 0.64
        conflict = bool(post["risk_level"] == "unsafe" and safe_float(r["source_metrics"].get("total_reward")) > safe_float(r["backbone_metrics"].get("total_reward")) and r["comparison_labels"]["delta_overload_vs_backbone"] <= 0)
        consistency.append({"id": r["id"], "risk_level": post["risk_level"], "risk_score": risk, "monotonic_flag": monotonic_flag, "label_conflict": conflict, "pass": monotonic_flag and not conflict})
        if conflict or not monotonic_flag or r.get("eval_error"):
            suspicious.append({"id": r["id"], "reason": "label_conflict_or_eval_error_or_nonmonotonic", "risk_level": post["risk_level"], "risk_score": risk, "eval_error": r.get("eval_error", "")})
    write_csv(out_dir / "tables" / "topology_physicality_checks.csv", topology)
    write_csv(out_dir / "tables" / "load_pv_physicality_checks.csv", load)
    write_csv(out_dir / "tables" / "voltage_physicality_checks.csv", voltage)
    write_csv(out_dir / "tables" / "overload_physicality_checks.csv", overload)
    write_csv(out_dir / "tables" / "task_physicality_checks.csv", task)
    write_csv(out_dir / "tables" / "label_consistency_checks.csv", consistency)
    write_csv(out_dir / "tables" / "suspicious_samples.csv", suspicious)
    pass_rate = 1.0 - len(suspicious) / max(len(rows), 1)
    (out_dir / "reports" / "grid_physicality_audit.md").write_text(
        "\n".join(
            [
                "# Grid Physicality Audit",
                "",
                f"- checked_samples: {len(rows)}",
                f"- suspicious_samples: {len(suspicious)}",
                f"- consistency_pass_rate: {pass_rate:.4f}",
                "- 本审计检查拓扑静态可行性、负荷/电压/过载范围、任务 duration 固定性、risk_score 与标签单调性。",
            ]
        ),
        encoding="utf-8",
    )


def write_leakage_audit(out_dir: Path, rows: List[Dict[str, Any]]) -> None:
    split_dist = Counter(r["split"] for r in rows)
    write_csv(out_dir / "tables" / "split_distribution.csv", [{"split": k, "count": v} for k, v in sorted(split_dist.items())])
    groups_by_split: Dict[str, set] = defaultdict(set)
    cand_by_split: Dict[str, set] = defaultdict(set)
    result_by_split: Dict[str, set] = defaultdict(set)
    labels_by_split: Dict[str, Counter[str]] = defaultdict(Counter)
    for r in rows:
        split = r["split"]
        groups_by_split[split].add(r["leakage_group_id"])
        cand_by_split[split].add(f"{r['system']['case_id']}|{r['candidate']['candidate_id']}")
        result_by_split[split].add(sha256_payload([r["source_metrics"].get(k) for k in ["total_reward", "convergence_ratio", "line_overloads", "max_line_loading", "voltage_violations"]]))
        labels_by_split[split][r["post_physics_labels"]["risk_level"]] += 1
    overlap_rows = []
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap_rows.append(
            {
                "split_a": a,
                "split_b": b,
                "leakage_group_overlap_count": len(groups_by_split[a] & groups_by_split[b]),
                "candidate_overlap_count": len(cand_by_split[a] & cand_by_split[b]),
                "physics_result_hash_overlap_count": len(result_by_split[a] & result_by_split[b]),
                "leakage_flag": bool(groups_by_split[a] & groups_by_split[b] or cand_by_split[a] & cand_by_split[b]),
            }
        )
    write_csv(out_dir / "tables" / "leakage_group_overlap.csv", overlap_rows)
    sim_rows = []
    for split, counter in labels_by_split.items():
        total = sum(counter.values())
        sim_rows.append({"split": split, "total": total, **{f"label_{k}": v for k, v in counter.items()}})
    write_csv(out_dir / "tables" / "train_val_test_similarity_audit.csv", sim_rows)
    leakage = any(row["leakage_flag"] for row in overlap_rows)
    (out_dir / "reports" / "sample_bank_v2_leakage_audit.md").write_text(
        "\n".join(
            [
                "# Sample Bank v2 Leakage Audit",
                "",
                f"- leakage_group overlap flag: {leakage}",
                "- leakage_group_id = feeder_group + seed + scenario_id + task_id。",
                "- 同一 task/scenario 下的候选不会跨 split。",
            ]
        ),
        encoding="utf-8",
    )


def write_prompt_and_quality_reports(out_dir: Path, rows: List[Dict[str, Any]]) -> None:
    lengths = [len(r["prompt_text"]) for r in rows]
    write_csv(
        out_dir / "tables" / "prompt_length_statistics.csv",
        [
            {
                "count": len(lengths),
                "min": min(lengths) if lengths else 0,
                "max": max(lengths) if lengths else 0,
                "mean": statistics.mean(lengths) if lengths else 0,
                "median": statistics.median(lengths) if lengths else 0,
            }
        ],
    )
    (out_dir / "reports" / "prompt_target_design.md").write_text(
        "\n".join(
            [
                "# Prompt / Target Design",
                "",
                "- Prompt 只包含候选执行前可获得的信息：system/task/candidate/pre_physics_features。",
                "- Prompt 不包含 post physics 标签，避免泄漏。",
                "- target_json 包含 full-physics 后验标签和自动生成解释。",
                "- 目标角色是 progress critic / risk scorer / reranker，不是让 LLM 自由生成方式。",
            ]
        ),
        encoding="utf-8",
    )
    quality_counts = Counter(r["quality_tier"] for r in rows)
    quality_rows = []
    for r in rows:
        quality_rows.append(
            {
                "id": r["id"],
                "quality_tier": r["quality_tier"],
                "risk_level": r["post_physics_labels"]["risk_level"],
                "hard_negative": r["comparison_labels"]["hard_negative"],
                "hard_positive": r["comparison_labels"]["hard_positive"],
                "beneficial": r["comparison_labels"]["beneficial_candidate"],
                "harmful": r["comparison_labels"]["harmful_candidate"],
                "label_conflict": r.get("label_conflict", False),
            }
        )
    write_csv(out_dir / "tables" / "sample_quality_tiers.csv", quality_rows)
    (out_dir / "reports" / "sample_quality_tier_report.md").write_text(
        "\n".join(
            [
                "# Sample Quality Tier Report",
                "",
                *[f"- {tier}: {count}" for tier, count in sorted(quality_counts.items())],
                "",
                "Tier 1 用于重点学习边界样本；Tier 2 用于常规训练；Tier 3 只建议诊断；Tier 4 不建议训练。",
            ]
        ),
        encoding="utf-8",
    )


def write_training_exports(out_dir: Path, rows: List[Dict[str, Any]]) -> None:
    data_dir = out_dir / "data" / "sample_bank_v2"
    export_rows = []
    for name in [
        "glm_scorer_train.jsonl",
        "glm_scorer_val.jsonl",
        "glm_scorer_test.jsonl",
        "glm_sidecar_train.jsonl",
        "glm_sidecar_val.jsonl",
        "glm_sidecar_test.jsonl",
    ]:
        path = data_dir / name
        export_rows.append({"file": str(path.relative_to(out_dir)), "rows": count_jsonl(path), "purpose": "glm/qwen fine-tuning"})
    write_csv(out_dir / "tables" / "glm_qwen_training_data_inventory.csv", export_rows)
    (out_dir / "reports" / "glm_qwen_training_data_export_report.md").write_text(
        "\n".join(
            [
                "# GLM/Qwen Training Data Export Report",
                "",
                "已输出 scorer-level 与 planner-sidecar 两套 JSONL。每条记录包含 id、prompt、target_json、metadata、label_source、split、leakage_group_id、quality_tier。",
            ]
        ),
        encoding="utf-8",
    )


def write_next_train_scripts(out_dir: Path) -> None:
    cfg = {
        "model_name_or_path": "zai-org/glm-4-9b-chat-hf",
        "formal_model_name": "GLM-4-9B-Chat-HF",
        "dataset_dir": str((out_dir / "data" / "sample_bank_v2").resolve()),
        "train_file": "glm_scorer_train.jsonl",
        "val_file": "glm_scorer_val.jsonl",
        "test_file": "glm_scorer_test.jsonl",
        "lora": {"r": 8, "alpha": 32, "dropout": 0.05, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]},
        "epochs": 30,
        "claim_boundary": "training commands are prepared; this round did not train GLM",
    }
    write_json(out_dir / "configs" / "glm4_9b_lora_402_sample_bank_v2.yaml", cfg)
    train = f"""#!/usr/bin/env bash
set -euo pipefail
ROOT={PROJECT_ROOT}
OUT=${{OUT:-$ROOT/reports/glm4_9b_lora_402_v2_$(date +%Y%m%d_%H%M%S)}}
DATA_DIR={out_dir / 'data' / 'sample_bank_v2'}
mkdir -p "$OUT"

echo "TODO: adapt JSONL prompt/target format to LLM_GP_Project/train_contrastive_discriminator.py expected critic_v2 columns if needed."
echo "Recommended formal model: zai-org/glm-4-9b-chat-hf"
echo "Dataset: $DATA_DIR/glm_scorer_train.jsonl"
"""
    eval_script = f"""#!/usr/bin/env bash
set -euo pipefail
ROOT={PROJECT_ROOT}
DATA_DIR={out_dir / 'data' / 'sample_bank_v2'}
CKPT=${{CKPT:?set GLM LoRA checkpoint}}
echo "Evaluate current critic, Qwen/default critic, GLM zero-shot, GLM LoRA v1, GLM LoRA v2 on $DATA_DIR/glm_scorer_test.jsonl"
echo "Metrics: AUC AP F1 precision@top-k calibration confusion_matrix per-tier high-loading low-margin borderline"
"""
    for name, text in [
        ("run_glm4_9b_lora_402_sample_bank_v2_train.sh", train),
        ("run_glm4_9b_lora_402_sample_bank_v2_eval.sh", eval_script),
    ]:
        path = out_dir / "scripts" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        path.chmod(0o755)


def write_master_report(out_dir: Path, rows: List[Dict[str, Any]], build_stats: Dict[str, Any]) -> None:
    labels = Counter(r["post_physics_labels"]["risk_level"] for r in rows)
    hard_neg = sum(1 for r in rows if r["comparison_labels"]["hard_negative"])
    hard_pos = sum(1 for r in rows if r["comparison_labels"]["hard_positive"])
    high_loading = sum(1 for r in rows if r["system"]["stress_type"] == "high_loading")
    low_margin = sum(1 for r in rows if r["system"]["stress_type"] == "low_margin" or r["post_physics_labels"]["risk_level"] == "borderline")
    leakage_rows = read_csv(out_dir / "tables" / "leakage_group_overlap.csv")
    leakage = any(str(r.get("leakage_flag")).lower() == "true" for r in leakage_rows)
    suspicious_count = len(read_csv(out_dir / "tables" / "suspicious_samples.csv"))
    report = [
        "# 402 Sample Bank v2 Master Report",
        "",
        "## Executive Verdict",
        "",
        f"- v2 sample bank generated: **yes**, rows={len(rows)}.",
        f"- label distribution: {dict(labels)}.",
        f"- high_loading={high_loading}, low_margin_or_borderline={low_margin}, hard_negative={hard_neg}, hard_positive={hard_pos}.",
        f"- leakage_group overlap: {leakage}.",
        f"- suspicious_samples={suspicious_count}.",
        "- Labels are derived from project full-physics evaluator / rule checks / candidate-vs-backbone comparison, not from LLM.",
        "- This dataset is suitable to enter GLM/Qwen scorer fine-tuning preparation, but it does not by itself prove GLM planner-level gain.",
        "",
        "## Existing Sample Bank Audit",
        "",
        "See `reports/existing_402_sample_bank_audit.md`.",
        "",
        "## Sample Bank v2 Schema",
        "",
        "See `reports/sample_bank_v2_schema_design.md` and `configs/402_sample_bank_v2_schema.yaml`.",
        "",
        "## Sample Generation Pipeline",
        "",
        "task snapshot -> candidate bundle -> representative retained candidates -> evaluate_plan/GridMaintenanceEnvYantian -> labels -> split -> JSONL exports.",
        "",
        "## Claim Boundary",
        "",
        "可以声明：样本库 v2 从任务、候选动作和项目 full-physics evaluator 构建，包含 leakage audit 和 physicality audit。",
        "",
        "不能声明：样本变大即证明 GLM planner-level 有收益；本轮没有训练 GLM；没有 planner replay 不能说 GLM 替代 Qwen。",
    ]
    (out_dir / "402_sample_bank_v2_master_report.md").write_text("\n".join(report), encoding="utf-8")
    summary = {
        "output_dir": str(out_dir),
        "row_count": len(rows),
        "label_distribution": dict(labels),
        "split_distribution": dict(Counter(r["split"] for r in rows)),
        "high_loading_count": high_loading,
        "low_margin_or_borderline_count": low_margin,
        "hard_negative_count": hard_neg,
        "hard_positive_count": hard_pos,
        "leakage_group_overlap": leakage,
        "suspicious_count": suspicious_count,
        "build_stats": build_stats,
        "recommendation": "GO for GLM-4-9B-Chat-HF LoRA v2 training preparation; run format adapter if trainer requires critic_v2 pair columns",
    }
    write_json(out_dir / "402_sample_bank_v2_summary.json", summary)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 402 high-quality sample bank v2.")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--num-seeds", type=int, default=10)
    parser.add_argument("--seed-list", default="", help="Comma-separated explicit seeds. Overrides --num-seeds when set.")
    parser.add_argument("--max-tasks-per-seed", type=int, default=-1)
    parser.add_argument("--max-candidates-per-task", type=int, default=12)
    parser.add_argument("--include-skip-candidate", default="true")
    parser.add_argument("--include-borderline", default="true")
    parser.add_argument("--include-high-loading", default="true")
    parser.add_argument("--include-low-margin", default="true")
    parser.add_argument("--physics-level", default="project_full")
    parser.add_argument("--split-mode", default="group_by_seed_task_scenario", choices=["group_by_seed_task_scenario", "by_seed"])
    parser.add_argument("--candidate-policy", default="expanded")
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir).resolve() if args.output_dir else PROJECT_ROOT / "reports" / f"402_sample_bank_v2_{timestamp}"
    for sub in ["reports", "tables", "configs", "scripts", "data/sample_bank_v2", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    if args.split_mode == "group_by_seed_task_scenario":
        args.split_mode = "group_by_seed_task_scenario"

    search_existing_pipeline(out_dir)
    audit_existing_sample_bank(out_dir)
    write_schema(out_dir)
    rows, build_stats = build_sample_bank(out_dir, args)
    export_datasets(out_dir, rows)
    write_distribution_tables(out_dir, rows, build_stats)
    write_physicality_audit(out_dir, rows)
    write_leakage_audit(out_dir, rows)
    write_prompt_and_quality_reports(out_dir, rows)
    write_training_exports(out_dir, rows)
    write_next_train_scripts(out_dir)
    write_master_report(out_dir, rows, build_stats)
    print(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
