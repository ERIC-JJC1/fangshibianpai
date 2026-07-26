#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit the 402 Qwen progress-critic chain and GLM-4-9B LoRA replacement path.

This script is intentionally read-only with respect to project algorithms.  It
collects evidence from source files, configs, reports, and model metadata, then
writes an audit bundle under reports/402_qwen_glm_replacement_audit_<timestamp>/.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import stat
import subprocess
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


KEYWORDS = [
    "Qwen",
    "qwen",
    "QWEN",
    "glm",
    "GLM",
    "glm-4",
    "glm4",
    "9b",
    "LoRA",
    "lora",
    "zai-org",
    "zai-org/glm-4-9b-chat-hf",
    "402",
    "yantian",
    "yantian_402",
    "feeder",
    "planner",
    "replay",
    "critic",
    "progress_critic",
    "risk",
    "risk_adjustment",
    "llm_risk",
    "llm_risk_adjustment",
    "scorer",
    "softshield",
    "softshield_v2",
    "shield",
    "gate",
    "applicability",
    "activation",
    "activation_rate",
    "fallback",
    "veto",
    "candidate",
    "candidate_actions",
    "action_library",
    "action_ranking",
    "transfer",
    "transfer_idx",
    "full_physics",
    "physics",
    "powerflow",
    "voltage",
    "overload",
    "max_loading",
    "AUC",
    "zero-shot",
    "zeroshot",
    "current critic",
    "current_critic",
    "backend",
    "adapter",
    "best_model",
]

TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".json",
    ".yaml",
    ".yml",
    ".csv",
    ".txt",
    ".sh",
    ".ini",
    ".toml",
    ".jinja",
}

SCAN_ROOTS = [
    "DN_Maintenance",
    "LLM_GP_Project",
    "scripts",
    "configs",
    "docs",
    "reports",
]

SKIP_DIR_PARTS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "node_modules",
    "venv",
    ".venv",
}

MAX_SCAN_BYTES = 3_000_000
MAX_REPRESENTATIVE_LINES = 3


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def read_csv_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            return [dict(row) for row in csv.DictReader(f)]
    except Exception:
        return []


def write_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Optional[Sequence[str]] = None) -> None:
    ensure_dir(path.parent)
    if fieldnames is None:
        keys: List[str] = []
        seen = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    keys.append(key)
        fieldnames = keys
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def to_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except Exception:
        return default


def to_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or value == "":
            return default
        return int(float(value))
    except Exception:
        return default


def repo_rel(root: Path, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except Exception:
        return str(path)


def is_text_file(path: Path) -> bool:
    if path.suffix.lower() not in TEXT_SUFFIXES:
        return False
    try:
        if path.stat().st_size > MAX_SCAN_BYTES:
            return False
    except OSError:
        return False
    return True


def iter_scan_files(root: Path) -> Iterable[Path]:
    for scan_root in SCAN_ROOTS:
        base = root / scan_root
        if not base.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIR_PARTS]
            if any(part in SKIP_DIR_PARTS for part in Path(dirpath).parts):
                continue
            for filename in filenames:
                path = Path(dirpath) / filename
                if is_text_file(path):
                    yield path


def infer_role(file_path: str, line_samples: Sequence[str]) -> str:
    text = f"{file_path}\n" + "\n".join(line_samples)
    lower = text.lower()
    if "glm4_backend" in lower or "glm4progresscriticbackend" in lower:
        return "GLM backend adapter"
    if "contrastive_discriminator_service" in lower:
        return "Qwen/default LoRA critic inference service"
    if "train_contrastive_discriminator" in lower:
        return "LoRA critic training entry"
    if "build_glm9b_dataset" in lower or "sample_bank" in lower or "dataset" in lower:
        return "critic dataset/sample preparation"
    if "run_backbone_sidecar_402" in lower or "run_sidecar" in lower or "softshield" in lower:
        return "402 sidecar/planner benchmark"
    if "local_execution_planner" in lower:
        return "planner integration"
    if "llm_context" in lower:
        return "structured prompt/context and risk proxy features"
    if "report" in lower or "summary" in lower:
        return "historical result/report"
    return "related evidence"


def keep_or_ignore(file_path: str, keyword: str, line_count: int) -> Tuple[str, str]:
    lower = file_path.lower()
    if line_count <= 0:
        return "ignore", "no hit"
    if any(token in lower for token in ["__pycache__", ".pytest_cache"]):
        return "ignore", "cache"
    if "plot_" in lower:
        return "keep", "visualization/result evidence, not planner mainline"
    if "reports/" in lower and line_count > 0:
        return "keep", "historical result evidence"
    return "keep", "source/config evidence"


def build_search_inventory(root: Path) -> List[Dict[str, Any]]:
    keyword_patterns = [(kw, re.compile(re.escape(kw), re.I)) for kw in KEYWORDS]
    combined = "|".join(re.escape(kw) for kw in sorted(KEYWORDS, key=len, reverse=True))
    cmd = [
        "rg",
        "-n",
        "-m",
        "20",
        "--max-filesize",
        "2M",
        "--no-heading",
        "--color=never",
        "--ignore-case",
        "--glob",
        "*.py",
        "--glob",
        "*.md",
        "--glob",
        "*.json",
        "--glob",
        "*.yaml",
        "--glob",
        "*.yml",
        "--glob",
        "*.csv",
        "--glob",
        "*.txt",
        "--glob",
        "*.sh",
        "--glob",
        "*.jinja",
        "--glob",
        "!**/tokenizer.json",
        "--glob",
        "!**/tokenizer_config.json",
        "--glob",
        "!**/chat_template.jinja",
        "--glob",
        "!**/logs/**",
        "--glob",
        "!**/runs/**",
        "--glob",
        "!**/snapshots/**",
        "--glob",
        "!reports/*/runs/**",
        "--glob",
        "!reports/*/snapshots/**",
        "--glob",
        "!**/__pycache__/**",
        "--glob",
        "!**/.git/**",
        "--glob",
        "!**/*.safetensors",
        "--glob",
        "!**/*.pth",
        combined,
        *[
            str(root / item)
            for item in ["DN_Maintenance", "LLM_GP_Project", "scripts", "configs", "docs"]
            if (root / item).exists()
        ],
        *[
            str(root / item)
            for item in [
                "reports/402_glm9b_finetune_audit_20260520_103204",
                "reports/glm4_9b_lora_20260513_194806",
                "reports/llm_sample_bank_402_xlarge_20260421",
                "reports/softshield_consolidation_402_20260506_150335",
                "reports/sidecar_activation_402_20260429_225732",
                "reports/sidecar_stability_402_20260430_145004",
                "reports/sidecar_robustness_402_20260430_160426",
            ]
            if (root / item).exists()
        ],
    ]
    hits: Dict[Tuple[str, str], Dict[str, Any]] = {}
    try:
        proc = subprocess.run(cmd, cwd=str(root), text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
        output = proc.stdout.splitlines()
    except Exception:
        output = []
    for raw in output:
        try:
            file_part, line_no, text = raw.split(":", 2)
        except ValueError:
            continue
        rel = repo_rel(root, Path(file_part))
        for keyword, pattern in keyword_patterns:
            if not pattern.search(text):
                continue
            key = (keyword, rel)
            row = hits.setdefault(
                key,
                {
                    "keyword": keyword,
                    "file_path": rel,
                    "line_count": 0,
                    "representative": [],
                },
            )
            row["line_count"] += 1
            if len(row["representative"]) < MAX_REPRESENTATIVE_LINES:
                row["representative"].append(f"L{line_no}: {text.strip()[:240]}")

    rows: List[Dict[str, Any]] = []
    for (keyword, rel), row in hits.items():
        representative = list(row["representative"])
        keep, reason = keep_or_ignore(rel, keyword, int(row["line_count"]))
        rows.append(
            {
                "keyword": keyword,
                "file_path": rel,
                "line_count": int(row["line_count"]),
                "representative_lines": " || ".join(representative),
                "inferred_role": infer_role(rel, representative),
                "related_to_qwen": bool(re.search(r"qwen|contrastive_discriminator|current_llm", rel + " " + " ".join(representative), re.I)),
                "related_to_glm": bool(re.search(r"glm|zai-org|9b", rel + " " + " ".join(representative), re.I)),
                "related_to_402": bool(re.search(r"402|yantian", rel + " " + " ".join(representative), re.I)),
                "related_to_planner": bool(re.search(r"planner|sidecar|candidate|activation|shield", rel + " " + " ".join(representative), re.I)),
                "keep_or_ignore": keep,
                "reason": reason,
            }
        )
    rows.sort(key=lambda r: (str(r["keyword"]).lower(), str(r["file_path"])))
    return rows


def extract_evidence_lines(root: Path, rel_path: str, patterns: Sequence[str], max_lines: int = 8) -> str:
    path = root / rel_path
    if not path.exists() or not is_text_file(path):
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return ""
    reps: List[str] = []
    compiled = [re.compile(p, re.I) for p in patterns]
    for idx, line in enumerate(lines, start=1):
        if any(p.search(line) for p in compiled):
            reps.append(f"L{idx}: {line.strip()[:220]}")
            if len(reps) >= max_lines:
                break
    return " || ".join(reps)


def file_status(path: Path) -> str:
    return "exists" if path.exists() else "missing"


def build_related_files(root: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    qwen_files = [
        ("LLM_GP_Project/contrastive_discriminator_service.py", "inference_service", "default Qwen/metadata-driven LoRA progress critic service"),
        ("LLM_GP_Project/train_contrastive_discriminator.py", "training_entry", "LoRA critic training entry; Qwen default and GLM training both use it"),
        ("LLM_GP_Project/checkpoints/contrastive_discriminator/best_model/model_metadata.json", "model_metadata", "current critic checkpoint metadata"),
        ("reports/llm_sample_bank_402_xlarge_20260421/raw_critic_dataset/dataset/critic_v2_dataset.csv", "dataset", "402 critic_v2 training rows"),
        ("reports/llm_sample_bank_402_xlarge_20260421/sample_bank/sample_bank_summary.json", "sample_bank_summary", "402 candidate/pair sample summary"),
        ("DN_Maintenance/benchmark/run_method_effectiveness_benchmark.py", "planner_scorer", "CandidateScorer and candidate generation"),
        ("DN_Maintenance/benchmark/run_backbone_sidecar_402.py", "402_runner", "safe shortlist + sidecar + fallback 402 runner"),
        ("DN_Maintenance/benchmark/run_sidecar_activation_402.py", "402_runner", "activation-oriented sidecar runner"),
        ("DN_Maintenance/benchmark/run_softshield_consolidation_402.py", "402_report_runner", "softshield_v2 consolidation"),
        ("DN_Maintenance/utils/llm_context.py", "prompt_context", "structured prompt/context and numeric risk features"),
        ("DN_Maintenance/planner/local_execution_planner.py", "planner", "local planner critic integration"),
        ("scripts/llm_bridge_infer.py", "legacy_bridge", "older LLM bridge for synthetic demos"),
        ("DN_Maintenance/test_llm_planner.py", "test_or_demo", "LLM planner test/demo"),
        ("DN_Maintenance/finetune_qwen.py", "legacy_training", "legacy Qwen fine-tune helper"),
    ]
    glm_files = [
        ("DN_Maintenance/llm_backends/glm4_backend.py", "backend_adapter", "GLM-4-9B drop-in progress critic backend"),
        ("DN_Maintenance/benchmark/build_glm9b_dataset_from_interventions.py", "dataset_builder", "builds critic_v2 rows from sidecar intervention supervision"),
        ("DN_Maintenance/benchmark/build_glm9b_dataset_from_formal_trace.py", "dataset_builder", "builds feeder-wise GLM datasets from formal traces"),
        ("DN_Maintenance/benchmark/run_feederwise_glm9b_training.py", "training_orchestrator", "feeder-wise GLM-9B training orchestrator"),
        ("DN_Maintenance/benchmark/evaluate_feederwise_lora_effect.py", "eval", "feeder-wise LoRA effect evaluation"),
        ("reports/glm4_9b_lora_20260513_194806/training/glm_lora_formal/training_config.json", "training_config", "402 GLM formal training config"),
        ("reports/glm4_9b_lora_20260513_194806/training/glm_lora_formal/best_model/model_metadata.json", "model_metadata", "GLM LoRA best_model metadata"),
        ("reports/glm4_9b_lora_20260513_194806/backend/glm_backend_smoke.json", "backend_smoke", "GLM adapter load/inference smoke"),
        ("reports/glm4_9b_lora_20260513_194806/scorer/scorer_level_results.json", "scorer_results", "GLM scorer-level comparison"),
        ("reports/glm4_9b_lora_20260513_194806/planner402/planner_402_results.csv", "planner_results", "402 planner replay results"),
        ("reports/glm4_9b_lora_20260513_194806/planner402/glm_lora_run/critic/sidecar_dataset_summary.json", "activation_diagnosis", "GLM 402 shortlist activation summary"),
        ("reports/glm4_9b_lora_20260513_194806/feeder5/glm_feeder5_report.md", "feeder5_report", "converted feeder5 GLM comparison"),
    ]

    def rows(items: Sequence[Tuple[str, str, str]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for rel, ftype, role in items:
            evidence = extract_evidence_lines(
                root,
                rel,
                [
                    "Qwen",
                    "qwen",
                    "GLM",
                    "glm",
                    "zai-org",
                    "LoRA",
                    "lora",
                    "CandidateScorer",
                    "predict_heads",
                    "build_sidecar_run",
                    "safe shortlist",
                    "activation_rate",
                    "critic_v2",
                    "base_model",
                    "teacher",
                    "sidecar",
                    "fallback",
                ],
            )
            out.append(
                {
                    "file_path": rel,
                    "file_type": ftype,
                    "role": role,
                    "key_functions_or_classes": infer_key_functions(root / rel),
                    "input": infer_file_input(rel),
                    "output": infer_file_output(rel),
                    "called_by": infer_called_by(rel),
                    "calls": infer_calls(rel),
                    "config_flags": infer_config_flags(rel),
                    "evidence_lines": evidence,
                    "status": infer_status(rel, root / rel),
                    "exists": file_status(root / rel),
                }
            )
        return out

    return rows(qwen_files), rows(glm_files)


def infer_key_functions(path: Path) -> str:
    if not path.exists() or not is_text_file(path):
        return ""
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""
    found: List[str] = []
    for pattern in [r"^class\s+([A-Za-z_][\w]*)", r"^def\s+([A-Za-z_][\w]*)"]:
        for match in re.finditer(pattern, text, re.M):
            name = match.group(1)
            if name not in found:
                found.append(name)
            if len(found) >= 12:
                break
        if len(found) >= 12:
            break
    return "; ".join(found[:12])


def infer_file_input(rel: str) -> str:
    if "contrastive_discriminator_service" in rel:
        return "prompt(s), optional structured_features, LoRA checkpoint, base model"
    if "train_contrastive_discriminator" in rel:
        return "critic dataset CSV, base model, optional teacher checkpoint"
    if "run_backbone_sidecar_402" in rel or "run_sidecar" in rel:
        return "402 data_dir, seeds, candidate bundle, progress critic checkpoint"
    if "llm_context" in rel:
        return "task, candidate, load data, transfer option, schedule context, risk summary"
    if "glm4_backend" in rel:
        return "GLM LoRA adapter path and GLM base model path/id"
    if "dataset" in rel or rel.endswith(".csv"):
        return "serialized dataset/report rows"
    return "see source/report"


def infer_file_output(rel: str) -> str:
    if "contrastive_discriminator_service" in rel:
        return "raw_total_score, convergence/voltage/overload/schedule-conflict risk heads"
    if "train_contrastive_discriminator" in rel:
        return "LoRA adapter, heads.pth, model_metadata.json, training summaries"
    if "run_backbone_sidecar_402" in rel or "run_sidecar" in rel:
        return "run JSON, planner CSV, sidecar trace, metrics, fallback status"
    if "llm_context" in rel:
        return "prompt context JSON and 29-dim structured numeric vector"
    if "glm4_backend" in rel:
        return "backend with same predict/assess interface as ContrastiveDiscriminatorService"
    return "see source/report"


def infer_called_by(rel: str) -> str:
    if "contrastive_discriminator_service" in rel:
        return "LLMForecastService / GLM4ProgressCriticBackend / evaluator scripts"
    if "train_contrastive_discriminator" in rel:
        return "training commands and feederwise GLM orchestrator"
    if "run_method_effectiveness_benchmark" in rel:
        return "402/feeder validation runners"
    if "run_backbone_sidecar_402" in rel:
        return "402 sidecar/stability/consolidation runners and pipeline wrapper"
    if "glm4_backend" in rel:
        return "explicit GLM backend smoke/evaluation path"
    return ""


def infer_calls(rel: str) -> str:
    if "run_method_effectiveness_benchmark" in rel:
        return "LLMForecastService, build_risk_context, evaluate_plan"
    if "run_backbone_sidecar_402" in rel:
        return "get_candidate_scorer, build_risk_context, StaticRuleValidator, evaluate_plan"
    if "contrastive_discriminator_service" in rel:
        return "AutoTokenizer, AutoModelForCausalLM, PeftModel, CriticV2MultiHead"
    if "glm4_backend" in rel:
        return "ContrastiveDiscriminatorService"
    return ""


def infer_config_flags(rel: str) -> str:
    if "run_backbone_sidecar_402" in rel:
        return "--progress-ckpt, --safe-shortlist-k, --max-sidecar-candidates-per-task"
    if "train_contrastive_discriminator" in rel:
        return "--dataset-format, --model-path, --teacher-ckpt, --use-multihead-risk, --epochs, --lora-target-modules"
    if "glm4_backend" in rel:
        return "DN_GLM4_BASE_MODEL_PATH, DN_GLM4_BASE_MODEL_ID"
    return ""


def infer_status(rel: str, path: Path) -> str:
    if not path.exists():
        return "missing"
    lower = rel.lower()
    if "run_backbone_sidecar_402" in lower or "run_softshield_consolidation_402" in lower:
        return "mainline"
    if "run_sidecar_activation" in lower or "run_sidecar_stability" in lower:
        return "ablation"
    if "contrastive_discriminator_service" in lower or "run_method_effectiveness_benchmark" in lower or "llm_context" in lower:
        return "mainline"
    if "glm4_backend" in lower or "build_glm9b" in lower:
        return "replacement_path"
    if "scripts/llm_bridge" in lower or "finetune_qwen" in lower or "test_llm_planner" in lower:
        return "legacy_or_demo"
    if "reports/" in lower:
        return "historical_result"
    return "uncertain"


def load_key_metrics(root: Path) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    prior_dir = root / "reports/402_glm9b_finetune_audit_20260520_103204"
    metrics["prior_audit"] = read_json(prior_dir / "402_glm9b_finetune_audit_summary.json")
    metrics["prior_key_metrics"] = read_csv_rows(prior_dir / "tables/key_metrics_for_display.csv")
    metrics["prior_claims"] = read_csv_rows(prior_dir / "tables/claim_boundary.csv")
    metrics["glm_summary"] = read_json(root / "reports/glm4_9b_lora_20260513_194806/glm4_9b_lora_summary.json")
    metrics["glm_scorer"] = read_json(root / "reports/glm4_9b_lora_20260513_194806/scorer/scorer_level_results.json")
    metrics["glm_backend_smoke"] = read_json(root / "reports/glm4_9b_lora_20260513_194806/backend/glm_backend_smoke.json")
    metrics["glm_training_config"] = read_json(root / "reports/glm4_9b_lora_20260513_194806/training/glm_lora_formal/training_config.json")
    metrics["glm_model_metadata"] = read_json(root / "reports/glm4_9b_lora_20260513_194806/training/glm_lora_formal/best_model/model_metadata.json")
    metrics["glm_dataset_summary"] = read_json(root / "reports/glm4_9b_lora_20260513_194806/dataset/glm_train_val_test_summary.json")
    metrics["glm_sidecar_dataset_summary"] = read_json(root / "reports/glm4_9b_lora_20260513_194806/planner402/glm_lora_run/critic/sidecar_dataset_summary.json")
    metrics["glm_planner_rows"] = read_csv_rows(root / "reports/glm4_9b_lora_20260513_194806/planner402/planner_402_results.csv")
    metrics["glm_feeder5_summary"] = read_json(root / "reports/glm4_9b_lora_20260513_194806/feeder5/glm_feeder5_comparison_summary.json")
    metrics["sample_bank_summary"] = read_json(root / "reports/llm_sample_bank_402_xlarge_20260421/sample_bank/sample_bank_summary.json")
    metrics["critic_v2_summary"] = read_json(root / "reports/llm_sample_bank_402_xlarge_20260421/raw_critic_dataset/dataset/critic_v2_dataset_summary.json")
    metrics["current_critic_metadata"] = read_json(root / "LLM_GP_Project/checkpoints/contrastive_discriminator/best_model/model_metadata.json")
    metrics["softshield_summary"] = read_json(root / "reports/softshield_consolidation_402_20260506_150335/softshield_consolidation_summary.json")
    metrics["softshield_planner_rows"] = read_csv_rows(root / "reports/softshield_consolidation_402_20260506_150335/planner/planner_level_results.csv")
    return metrics


def build_qwen_result_inventory(root: Path, metrics: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    sample = metrics.get("sample_bank_summary") or {}
    if sample:
        candidate_count = sample.get("candidate_row_count", sample.get("candidate_rows"))
        pair_count = sample.get("pair_row_count", sample.get("pair_rows"))
        rows.append(
            {
                "artifact": "402 xlarge sample bank",
                "path": "reports/llm_sample_bank_402_xlarge_20260421/sample_bank/sample_bank_summary.json",
                "scope": "402",
                "metric": "candidate_rows / pair_rows",
                "value": f"{candidate_count if candidate_count is not None else 'NA'} / {pair_count if pair_count is not None else 'NA'}",
                "interpretation": "Qwen/current critic training/evaluation sample bank; labels from physics-backed candidate comparisons.",
                "caveat": "sample size is modest; not a planner-level improvement result",
            }
        )
    current_meta = metrics.get("current_critic_metadata") or {}
    if current_meta:
        rows.append(
            {
                "artifact": "current Qwen/default progress critic checkpoint",
                "path": "LLM_GP_Project/checkpoints/contrastive_discriminator/best_model/model_metadata.json",
                "scope": "progress critic",
                "metric": "base_model / dataset_format",
                "value": f"{current_meta.get('base_model_id') or current_meta.get('base_model_path', 'Qwen default if missing')} / {current_meta.get('dataset_format')}",
                "interpretation": "Current critic is loaded through ContrastiveDiscriminatorService and defaults to Qwen2.5-1.5B if metadata has no base model.",
                "caveat": "Some historical checkpoints are smoke/fine-tune artifacts; verify metadata per checkpoint.",
            }
        )
    soft = metrics.get("softshield_summary") or {}
    if soft:
        rows.append(
            {
                "artifact": "402 softshield_v2 consolidation",
                "path": "reports/softshield_consolidation_402_20260506_150335/softshield_consolidation_summary.json",
                "scope": "402 planner-level framework",
                "metric": "safety_not_worse / wins-losses-ties / fallback",
                "value": f"{soft.get('safety_not_worse_count', soft.get('safety_not_worse'))}; {soft.get('paired_seed_summary', soft.get('main_vs_backbone', {}))}; fallback={soft.get('fallback_rate', 'see planner csv')}",
                "interpretation": "Evidence for safety-backbone + sidecar + softshield_v2 framework, not GLM-specific.",
                "caveat": "Do not attribute this gain to GLM; the checkpoint was the current progress critic path.",
            }
        )
    for report_path in [
        "reports/sidecar_activation_402_20260429_225732/backbone_sidecar_summary.json",
        "reports/sidecar_stability_402_20260430_145004/sidecar_stability_summary.json",
        "reports/sidecar_robustness_402_20260430_160426/sidecar_robustness_summary.json",
    ]:
        payload = read_json(root / report_path)
        if payload:
            rows.append(
                {
                    "artifact": Path(report_path).parts[1],
                    "path": report_path,
                    "scope": "402 diagnostic",
                    "metric": "diagnostic summary",
                    "value": json.dumps(payload, ensure_ascii=False)[:500],
                    "interpretation": "Historical 402 sidecar diagnostic evidence.",
                    "caveat": "Use latest formal/non-smoke report for formal claims.",
                }
            )
    return rows


def build_glm_inventories(root: Path, metrics: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    dataset_rows: List[Dict[str, Any]] = []
    train_rows: List[Dict[str, Any]] = []
    eval_rows: List[Dict[str, Any]] = []
    activation_rows: List[Dict[str, Any]] = []

    ds = metrics.get("glm_dataset_summary") or {}
    if ds:
        splits = ds.get("splits") or {}
        overall = ds.get("overall") or {}
        split_digest = {
            name: {
                "row_count": payload.get("row_count"),
                "seeds": payload.get("seeds"),
            }
            for name, payload in splits.items()
            if isinstance(payload, dict)
        }
        dataset_rows.append(
            {
                "dataset": "glm train/val/test conversion",
                "path": "reports/glm4_9b_lora_20260513_194806/dataset/glm_train_val_test_summary.json",
                "row_count": overall.get("row_count") or ds.get("row_count") or ds.get("total_rows"),
                "train_rows": (splits.get("train") or {}).get("row_count"),
                "val_rows": (splits.get("val") or {}).get("row_count"),
                "test_rows": (splits.get("test") or {}).get("row_count"),
                "split": json.dumps(split_digest, ensure_ascii=False)[:500],
                "fields": "prompt/context/structured numeric vector/preferred-rejected labels",
                "evidence": "Converted from 402 physics-backed critic_v2 rows.",
                "caveat": "Conversion does not create new full-physics labels.",
            }
        )
    sample = metrics.get("sample_bank_summary") or {}
    if sample:
        split_summary = sample.get("split_summary") or {}
        dataset_rows.append(
            {
                "dataset": "source 402 sample bank",
                "path": "reports/llm_sample_bank_402_xlarge_20260421/sample_bank/sample_bank_summary.json",
                "row_count": sample.get("pair_row_count", sample.get("pair_rows")),
                "train_rows": "",
                "val_rows": "",
                "test_rows": "",
                "split": json.dumps(split_summary.get("seed_split_map", {}), ensure_ascii=False)[:300],
                "fields": "candidate_rows/pair_rows/candidate_bucket/pair_bucket",
                "evidence": f"candidate_rows={sample.get('candidate_row_count')}, pair_rows={sample.get('pair_row_count')}",
                "caveat": "402-only; hard seeds concentrated in test in prior audit.",
            }
        )

    cfg = metrics.get("glm_training_config") or {}
    meta = metrics.get("glm_model_metadata") or {}
    if cfg or meta:
        train_rows.append(
            {
                "training_artifact": "GLM formal LoRA",
                "config_path": "reports/glm4_9b_lora_20260513_194806/training/glm_lora_formal/training_config.json",
                "best_model_path": "reports/glm4_9b_lora_20260513_194806/training/glm_lora_formal/best_model",
                "base_model": cfg.get("base_model_id") or meta.get("base_model_id"),
                "revision": cfg.get("base_model_revision") or meta.get("base_model_revision"),
                "dataset_format": cfg.get("dataset_format") or meta.get("dataset_format"),
                "row_count": cfg.get("row_count"),
                "batch_size": cfg.get("batch_size"),
                "epochs": cfg.get("epochs"),
                "learning_rate": cfg.get("learning_rate"),
                "lora_rank": cfg.get("lora_rank"),
                "lora_alpha": cfg.get("lora_alpha"),
                "lora_dropout": cfg.get("lora_dropout"),
                "target_modules": cfg.get("lora_target_modules") or meta.get("lora_target_modules"),
                "structured_dim": cfg.get("structured_dim") or meta.get("structured_dim"),
                "teacher_ckpt": cfg.get("teacher_ckpt"),
                "teacher_base_model_path": cfg.get("teacher_base_model_path"),
                "device": cfg.get("device"),
            }
        )

    scorer = metrics.get("glm_scorer")
    if isinstance(scorer, list):
        for item in scorer:
            eval_rows.append(
                {
                    "eval_type": "scorer_level",
                    "path": "reports/glm4_9b_lora_20260513_194806/scorer/scorer_level_results.json",
                    "model_name": item.get("model_name"),
                    "pair_acc": item.get("pair_accuracy", item.get("pair_acc")),
                    "auc": item.get("auc", item.get("AUC")),
                    "ap": item.get("ap", item.get("average_precision")),
                    "f1": item.get("f1"),
                    "precision": item.get("precision"),
                    "recall": item.get("recall"),
                    "latency_ms": item.get("latency_ms", item.get("inference_latency_ms_per_prompt")),
                    "memory_gb": item.get("memory_gb", item.get("memory_peak_gb")),
                    "caveat": "scorer-level only; not planner-level gain",
                }
            )
    elif isinstance(scorer, dict):
        for name, item in scorer.items():
            if isinstance(item, dict):
                eval_rows.append(
                    {
                        "eval_type": "scorer_level",
                        "path": "reports/glm4_9b_lora_20260513_194806/scorer/scorer_level_results.json",
                        "model_name": item.get("model_name", name),
                        "pair_acc": item.get("pair_accuracy", item.get("pair_acc")),
                        "auc": item.get("auc", item.get("AUC")),
                        "ap": item.get("ap", item.get("average_precision")),
                        "f1": item.get("f1"),
                        "precision": item.get("precision"),
                        "recall": item.get("recall"),
                        "latency_ms": item.get("latency_ms", item.get("inference_latency_ms_per_prompt")),
                        "memory_gb": item.get("memory_gb", item.get("memory_peak_gb")),
                        "caveat": "scorer-level only; not planner-level gain",
                    }
                )

    planner_rows = metrics.get("glm_planner_rows") or []
    for row in planner_rows:
        eval_rows.append(
            {
                "eval_type": "planner402",
                "path": "reports/glm4_9b_lora_20260513_194806/planner402/planner_402_results.csv",
                "model_name": row.get("method_name"),
                "pair_acc": "",
                "auc": "",
                "ap": "",
                "f1": "",
                "precision": "",
                "recall": "",
                "reward": row.get("reward") or row.get("total_reward"),
                "line_overloads": row.get("line_overloads"),
                "max_line_loading": row.get("max_line_loading"),
                "voltage_violations": row.get("voltage_violations"),
                "completion": row.get("completion") or row.get("task_completion_ratio"),
                "activation_rate": row.get("sidecar_activation_rate"),
                "fallback_rate": row.get("fallback_rate"),
                "caveat": "activation_rate=0 rows do not prove GLM planner-level gain",
            }
        )

    sidecar_ds = metrics.get("glm_sidecar_dataset_summary") or {}
    if sidecar_ds:
        activation_rows.append(
            {
                "diagnosis_item": "planner402 GLM shortlist trace",
                "path": "reports/glm4_9b_lora_20260513_194806/planner402/glm_lora_run/critic/sidecar_dataset_summary.json",
                "observed_value": json.dumps(sidecar_ds, ensure_ascii=False),
                "implication": "selected_non_backbone_count=0 indicates no accepted non-backbone sidecar change in this replay.",
                "possible_cause": "safe shortlist/backbone bias/activation rules left no planner decision for GLM to change; backend load was not the main blocker if smoke is OK.",
                "status": "planner-level gain NOT demonstrated",
            }
        )
    backend = metrics.get("glm_backend_smoke") or {}
    if backend:
        activation_rows.append(
            {
                "diagnosis_item": "GLM backend smoke",
                "path": "reports/glm4_9b_lora_20260513_194806/backend/glm_backend_smoke.json",
                "observed_value": json.dumps(backend, ensure_ascii=False)[:500],
                "implication": "adapter can load and run inference in the recorded environment.",
                "possible_cause": "activation=0 is more likely planner/gate/candidate-selection behavior than raw load failure.",
                "status": "backend smoke OK if status field is ok",
            }
        )
    return dataset_rows, train_rows, eval_rows, activation_rows


def build_replacement_tables(root: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    comparison = [
        {
            "dimension": "backend API",
            "qwen_current": "ContrastiveDiscriminatorService exposes predict/predict_heads/predict_single; CandidateScorer uses LLMForecastService.assess_candidates around this service.",
            "glm_current": "GLM4ProgressCriticBackend subclasses ContrastiveDiscriminatorService.",
            "compatible": "mostly_yes",
            "evidence": "DN_Maintenance/llm_backends/glm4_backend.py imports and extends ContrastiveDiscriminatorService.",
            "remaining_gap": "Planner config must point to GLM adapter and ensure service wrapper selects GLM backend, not only default Qwen service.",
        },
        {
            "dimension": "input schema",
            "qwen_current": "task/candidate/scheduled context -> build_risk_context -> prompt + structured features.",
            "glm_current": "critic_v2 dataset and GLM model metadata use structured_dim=29 and same critic_v2 rows.",
            "compatible": "mostly_yes",
            "evidence": "DN_Maintenance/utils/llm_context.py and GLM best_model/model_metadata.json.",
            "remaining_gap": "Need one canonical schema contract and leakage audit for rebuilt 402 dataset.",
        },
        {
            "dimension": "prompt/template",
            "qwen_current": "Tokenizer/template comes from adapter checkpoint; prompt built by llm_context/LLMForecastService.",
            "glm_current": "GLM adapter has its own tokenizer/chat template from GLM LoRA checkpoint.",
            "compatible": "partly",
            "evidence": "ContrastiveDiscriminatorService loads tokenizer from model_path and base model from metadata.",
            "remaining_gap": "Chat template/tokenizer compatibility must be smoke-tested on batch planner prompts.",
        },
        {
            "dimension": "output schema",
            "qwen_current": "raw score, convergence risk/prob, voltage risk, overload risk, schedule conflict risk, confidence and progress heads.",
            "glm_current": "best_model metadata says critic_v2_multitask, use_multihead_risk=true, same risk head names.",
            "compatible": "mostly_yes",
            "evidence": "model_metadata.json and CandidateScorer._normalize_assessment.",
            "remaining_gap": "Score normalization and thresholds may not transfer; calibrate on held-out 402 intervention rows.",
        },
        {
            "dimension": "planner position",
            "qwen_current": "safe shortlist sidecar / process verifier; can change candidate only inside shielded local rerank.",
            "glm_current": "402 replay loaded GLM path but activation_rate=0; no non-backbone decision change shown.",
            "compatible": "not_yet_proven",
            "evidence": "planner402 results and sidecar_dataset_summary selected_non_backbone_count=0.",
            "remaining_gap": "Need controlled activation/shadow/planner replay before claiming replacement.",
        },
        {
            "dimension": "safety boundary",
            "qwen_current": "hard static validator, safe shortlist, softshield_v2, full physics fallback.",
            "glm_current": "Can use same boundary if routed through same CandidateScorer/sidecar chain.",
            "compatible": "yes_with_same_wrapper",
            "evidence": "run_backbone_sidecar_402.py safety_not_worse and fallback logic.",
            "remaining_gap": "Do not let GLM become global veto or fallback center.",
        },
        {
            "dimension": "runtime/memory",
            "qwen_current": "current critic reported lower latency/memory in prior audit.",
            "glm_current": "backend smoke reports ~18GB class memory in prior 402 GLM audit.",
            "compatible": "resource_risk",
            "evidence": "backend/glm_backend_smoke.json and prior audit key metrics.",
            "remaining_gap": "Need batch inference and GPU placement plan for formal multi-seed replay.",
        },
    ]

    required_changes = [
        {
            "priority": "P0",
            "file_path": "DN_Maintenance/benchmark/run_method_effectiveness_benchmark.py",
            "function_or_class": "CandidateScorer / LLMForecastService creation",
            "current_behavior": "Uses lora_model_path through LLMForecastService; model family selection is implicit and may default to Qwen service semantics.",
            "required_change": "Add explicit model_family/backend_type config path for qwen_current vs glm4_9b_chat_hf, or guarantee metadata-driven GLM backend is selected.",
            "why_needed": "GLM replacement must be an explicit planner-level configuration, not just an adapter path convention.",
            "risk": "Wrong backend can silently evaluate with fallback/default semantics.",
            "test_needed": "backend smoke + one-task batch assess_candidates + planner shadow trace.",
            "estimated_effort": "medium",
            "can_patch_now": "no",
            "patch_recommendation": "Create a small LLMBackendFactory and keep existing API unchanged.",
        },
        {
            "priority": "P0",
            "file_path": "DN_Maintenance/benchmark/run_backbone_sidecar_402.py / run_sidecar_activation_402.py",
            "function_or_class": "run_sidecar_case/build_sidecar_run",
            "current_behavior": "Sidecar can be run with arbitrary progress checkpoint but activation may remain zero.",
            "required_change": "Add explicit shadow/controlled_activation/normal_gate modes and record changed_decision_count.",
            "why_needed": "Need diagnose GLM signal separately from gate strictness.",
            "risk": "Scorer quality cannot be translated to planner-level evidence.",
            "test_needed": "5 seeds 402 replay with per-task trace.",
            "estimated_effort": "medium",
            "can_patch_now": "no",
            "patch_recommendation": "Add diagnostic mode only; do not relax safety fallback.",
        },
        {
            "priority": "P1",
            "file_path": "DN_Maintenance/utils/llm_context.py",
            "function_or_class": "build_risk_context / structured features",
            "current_behavior": "Structured risk proxy features are computed locally and mixed with prompt context.",
            "required_change": "Freeze schema version and export dataset card with feature definitions.",
            "why_needed": "Qwen/GLM training and inference must share exactly the same feature contract.",
            "risk": "Train/inference skew.",
            "test_needed": "schema hash check on train and replay samples.",
            "estimated_effort": "low",
            "can_patch_now": "yes",
            "patch_recommendation": "Add schema hash metadata to dataset and backend trace.",
        },
        {
            "priority": "P1",
            "file_path": "LLM_GP_Project/train_contrastive_discriminator.py",
            "function_or_class": "train_critic_v2 / write_training_config",
            "current_behavior": "Supports GLM LoRA critic_v2 training; formal prior run used 1 epoch/128 rows.",
            "required_change": "Run full 402 dataset reconstruction and >=30 epoch/runs only after leakage audit; save loss curves and calibration curves.",
            "why_needed": "User-requested full micro-tuning needs enough samples and auditable training dynamics.",
            "risk": "Overfit small 402 sample bank.",
            "test_needed": "held-out hard seed test and seed split audit.",
            "estimated_effort": "medium-high",
            "can_patch_now": "no",
            "patch_recommendation": "Add reproducible shell/YAML rather than modify trainer.",
        },
        {
            "priority": "P2",
            "file_path": "configs/pipeline_default.yaml / scripts/run_project_pipeline.py",
            "function_or_class": "models.progress_ckpt_template",
            "current_behavior": "Contains feederwise GLM path template in pipeline config/defaults.",
            "required_change": "Separate 402 GLM adapter path, feederwise adapter path, and current Qwen/current critic path.",
            "why_needed": "Avoid accidental use of wrong feeder adapter during 402 audit/replay.",
            "risk": "Path confusion and irreproducible claims.",
            "test_needed": "audit mode path resolution report.",
            "estimated_effort": "low",
            "can_patch_now": "yes",
            "patch_recommendation": "Add explicit model_profile field.",
        },
    ]

    hardcoded: List[Dict[str, Any]] = []
    patterns = [
        ("Qwen base path", r"Qwen2|Qwen|qwen"),
        ("GLM model id/path", r"zai-org/glm-4-9b-chat-hf|glm4|GLM4|glm4_9b_lora_20260513_194806"),
        ("absolute local path", r"/home/wzseu"),
    ]
    rg_globs = [
        "--glob", "*.py",
        "--glob", "*.md",
        "--glob", "*.json",
        "--glob", "*.yaml",
        "--glob", "*.yml",
        "--glob", "*.csv",
        "--glob", "*.sh",
        "--glob", "!**/logs/**",
        "--glob", "!**/tokenizer.json",
        "--glob", "!**/tokenizer_config.json",
        "--glob", "!**/runs/**",
        "--glob", "!**/snapshots/**",
        "--glob", "!**/*.safetensors",
        "--glob", "!**/*.pth",
    ]
    for label, pattern in patterns:
        cmd = [
            "rg",
            "-n",
            "-m",
            "4",
            "--max-filesize",
            "2M",
            "--no-heading",
            "--color=never",
            "--ignore-case",
            *rg_globs,
            pattern,
            str(root / "DN_Maintenance"),
            str(root / "LLM_GP_Project"),
            str(root / "scripts"),
            str(root / "configs"),
            str(root / "reports/402_glm9b_finetune_audit_20260520_103204"),
            str(root / "reports/glm4_9b_lora_20260513_194806"),
            str(root / "reports/llm_sample_bank_402_xlarge_20260421"),
            str(root / "reports/softshield_consolidation_402_20260506_150335"),
        ]
        try:
            proc = subprocess.run(cmd, cwd=str(root), text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
            grouped_hits: Dict[str, List[str]] = defaultdict(list)
            for raw in proc.stdout.splitlines():
                try:
                    file_part, line_no, text = raw.split(":", 2)
                except ValueError:
                    continue
                rel = repo_rel(root, Path(file_part))
                if len(grouped_hits[rel]) < 4:
                    grouped_hits[rel].append(f"L{line_no}: {text.strip()[:220]}")
            for rel, reps in grouped_hits.items():
                hardcoded.append(
                    {
                        "dependency_type": label,
                        "file_path": rel,
                        "representative_lines": " || ".join(reps),
                        "risk": "path/model-family coupling" if "home/wzseu" in " ".join(reps) or "Qwen" in " ".join(reps) else "model-specific config",
                        "recommendation": "move to explicit config/env and record in manifest",
                    }
                )
        except Exception:
            continue
    hardcoded.sort(key=lambda r: (r["dependency_type"], r["file_path"]))
    return comparison, required_changes, hardcoded


def build_next_plan_tables() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    matrix = [
        {
            "stage": "A_data_expansion_audit",
            "purpose": "Count 402 samples by high-loading/low-margin/safe-unsafe/borderline and detect leakage",
            "script_or_command": "python scripts/audit_402_qwen_glm_replacement.py --mode data-audit --output-dir <run_dir>  # PENDING extension",
            "inputs": "reports/llm_sample_bank_402_xlarge_20260421 and sidecar trace rows",
            "outputs": "dataset_card, label_distribution, leakage_audit",
            "metrics": "row counts, split independence, imbalance ratio",
            "status": "PENDING",
        },
        {
            "stage": "B_dataset_rebuild",
            "purpose": "Rebuild 402 GLM critic_v2 dataset from full-physics labels",
            "script_or_command": "python DN_Maintenance/benchmark/build_glm9b_dataset_from_interventions.py --help  # adapt to 402 intervention CSV",
            "inputs": "402 sidecar interventions/full-physics labels",
            "outputs": "critic_v2_dataset.csv train/val/test split, prompt examples",
            "metrics": "label distribution, pair strength, hard negative count",
            "status": "NEEDS EXACT SOURCE CSV CONFIRMATION",
        },
        {
            "stage": "C_glm_lora_full_train",
            "purpose": "Fine-tune GLM-4-9B-Chat-HF LoRA critic",
            "script_or_command": "bash reports/.../scripts/run_stage_next_glm9b_402_full_pipeline.sh train",
            "inputs": "rebuilt critic_v2_dataset.csv",
            "outputs": "best_model, training log, loss curve",
            "metrics": "val loss, train/val gap, calibration",
            "status": "READY AFTER DATASET REBUILD",
        },
        {
            "stage": "D_scorer_level_test",
            "purpose": "Compare GLM LoRA against GLM zero-shot, current Qwen critic, numeric-only, old physics score",
            "script_or_command": "python DN_Maintenance/benchmark/evaluate_llm_risk_critic_upgrade.py --dataset-path <test.csv> --old-ckpt <current> --new-ckpt <glm>",
            "inputs": "held-out test split",
            "outputs": "scorer_level_results.csv/json, confusion matrix",
            "metrics": "AUC, AP, F1, precision@top-k, calibration",
            "status": "PARTLY IMPLEMENTED",
        },
        {
            "stage": "E_backend_smoke",
            "purpose": "Load GLM adapter in planner-compatible backend",
            "script_or_command": "python - <<'PY' ... GLM4ProgressCriticBackend(model_path='<best_model>') ... PY",
            "inputs": "best_model and one planner prompt/context",
            "outputs": "backend_smoke.json",
            "metrics": "parse success, latency, memory",
            "status": "IMPLEMENTED IN PRIOR RUN; REPEAT FOR NEW MODEL",
        },
        {
            "stage": "F_planner402_replay",
            "purpose": "Test shadow, controlled activation, normal gate activation",
            "script_or_command": "python DN_Maintenance/benchmark/run_backbone_sidecar_402.py --output-dir <run> --progress-ckpt <best_model> --planner-seeds 11 23 37 59 83",
            "inputs": "402 task/candidate snapshots and GLM checkpoint",
            "outputs": "planner results, sidecar trace, activation diagnosis",
            "metrics": "activation_rate, changed_decision_count, beneficial/harmful change",
            "status": "NORMAL REPLAY IMPLEMENTED; controlled activation needs patch",
        },
        {
            "stage": "G_full_physics_validation",
            "purpose": "Validate selected plans under full physics",
            "script_or_command": "same runner uses evaluate_plan/full physics in current project context",
            "inputs": "planner selected plans",
            "outputs": "metrics CSV/JSON",
            "metrics": "convergence, voltage, overload, max_loading, reward, completion, fallback, veto",
            "status": "IMPLEMENTED FOR CURRENT 402 runners",
        },
        {
            "stage": "H_claim_boundary",
            "purpose": "Separate scorer-level improvement from planner-level gain",
            "script_or_command": "report generation",
            "inputs": "all result tables",
            "outputs": "claim boundary table",
            "metrics": "GO/NO-GO criteria",
            "status": "READY",
        },
    ]
    go_nogo = [
        {"stage": "dataset", "go": ">=1000 diverse pair rows or justified smaller full-physics dataset; no seed leakage", "no_go": "unbalanced tiny sample bank or train/test leakage"},
        {"stage": "scorer", "go": "GLM LoRA beats current critic on AUC/AP and does not collapse on low-margin/high-loading groups", "no_go": "AUC not above current or low-margin remains unusable"},
        {"stage": "backend", "go": "adapter load, parse, batch inference pass; latency/memory recorded", "no_go": "load failure, parse failure, hidden fallback"},
        {"stage": "planner_shadow", "go": "GLM score correlates with beneficial interventions without changing decisions", "no_go": "no signal or harmful high-confidence suggestions"},
        {"stage": "planner_activation", "go": "nonzero activation with safety_not_worse and beneficial_change_count > harmful_change_count", "no_go": "activation=0 or harmful changes/fallback rise"},
        {"stage": "full_physics", "go": "multi-seed safety not worse, no overload/max_loading regression, fallback controlled", "no_go": "safety regression or proxy-only evidence"},
    ]
    artifacts = [
        {"artifact": "dataset_card.md", "required": "yes", "owner_stage": "B", "notes": "Must include split and leakage audit"},
        {"artifact": "label_distribution.csv", "required": "yes", "owner_stage": "B", "notes": "safe/unsafe/borderline/high-loading/low-margin"},
        {"artifact": "training_config.json", "required": "yes", "owner_stage": "C", "notes": "base model, revision, LoRA params"},
        {"artifact": "loss_curve.csv/png", "required": "yes", "owner_stage": "C", "notes": "No more untraceable fast training"},
        {"artifact": "scorer_level_results.csv", "required": "yes", "owner_stage": "D", "notes": "AUC/AP/F1/calibration"},
        {"artifact": "backend_smoke.json", "required": "yes", "owner_stage": "E", "notes": "latency and memory"},
        {"artifact": "planner_402_results.csv", "required": "yes", "owner_stage": "F/G", "notes": "multi-seed full physics"},
        {"artifact": "activation_diagnosis.csv", "required": "yes", "owner_stage": "F", "notes": "changed/beneficial/harmful decisions"},
        {"artifact": "claim_boundary.csv", "required": "yes", "owner_stage": "H", "notes": "paper-safe claims"},
    ]
    return matrix, go_nogo, artifacts


def write_mermaid_files(out_dir: Path) -> None:
    qwen = """flowchart LR
  A[402 feeder data: yantian_402_*.json] --> B[proxy task snapshot]
  B --> C[structured candidate bundle: start_slot + transfer_idx + skip]
  C --> D[old physics-aware safety backbone]
  D --> E[backbone-safe shortlist]
  E --> F[Qwen/current progress critic via ContrastiveDiscriminatorService]
  F --> G[sidecar score: risk heads + progress heads]
  G --> H[softshield_v2 / safety fallback]
  H --> I[full physics verification]
  I --> J[planner metrics and sidecar trace]
"""
    glm = """flowchart LR
  A[402 full-physics candidate/pair labels] --> B[critic_v2 dataset]
  B --> C[train/val/test split]
  C --> D[GLM-4-9B-Chat-HF LoRA training]
  D --> E[best_model adapter + heads.pth + metadata]
  E --> F[GLM4ProgressCriticBackend]
  F --> G[scorer-level evaluation]
  F --> H[402 planner replay]
  H --> I{activation_rate?}
  I -->|0 in current evidence| J[safety not worse, no planner gain proven]
  I -->|future controlled activation| K[full physics gain/loss diagnosis]
"""
    repl = """flowchart LR
  A[Qwen/current critic interface] --> C[Canonical LLMBackend contract]
  B[GLM-4-9B LoRA backend] --> C
  C --> D[prompt/context builder]
  D --> E[score parser + normalization]
  E --> F[safe shortlist sidecar]
  F --> G[softshield_v2 + applicability gate]
  G --> H[full physics validation]
  H --> I[claim boundary: scorer vs planner gain]
"""
    write_text(out_dir / "figures/qwen_402_pipeline.mmd", qwen)
    write_text(out_dir / "figures/glm9b_finetune_pipeline.mmd", glm)
    write_text(out_dir / "figures/qwen_to_glm_replacement_pipeline.mmd", repl)


def build_markdown_reports(out_dir: Path, root: Path, metrics: Dict[str, Any]) -> Dict[str, Any]:
    glm_summary = metrics.get("glm_summary") or {}
    soft = metrics.get("softshield_summary") or {}
    sample = metrics.get("sample_bank_summary") or {}
    ds = metrics.get("glm_dataset_summary") or {}
    sidecar_ds = metrics.get("glm_sidecar_dataset_summary") or {}
    training_cfg = metrics.get("glm_training_config") or {}
    metadata = metrics.get("glm_model_metadata") or {}
    backend = metrics.get("glm_backend_smoke") or {}

    executive = {
        "qwen_402_framework_exists": True,
        "qwen_role": "Qwen/default LoRA progress critic/scorer inside safe shortlist, not direct planner",
        "glm_chain_complete_to_scorer": bool(training_cfg and metadata),
        "glm_planner_gain_proven": False,
        "glm_replacement_feasible": "technically feasible but not planner-level proven",
        "most_likely_activation_zero_reason": "safe-shortlist/softshield/gate replay selected no non-backbone sidecar decisions; sidecar_dataset_summary selected_non_backbone_count=0",
        "recommend_next": "GO for full GLM fine-tune + scorer test + planner replay, but with explicit activation diagnostics",
    }
    sample_candidate_count = sample.get("candidate_row_count", sample.get("candidate_rows", "NA"))
    sample_pair_count = sample.get("pair_row_count", sample.get("pair_rows", "NA"))
    splits = ds.get("splits") or {}
    train_count = (splits.get("train") or {}).get("row_count", "NA")
    val_count = (splits.get("val") or {}).get("row_count", "NA")
    test_count = (splits.get("test") or {}).get("row_count", "NA")

    qwen_report = f"""# 402-Qwen 原始框架审计

## 结论

原 402 主线中，Qwen 不是直接生成运行方式的 planner。代码证据显示，主链路是 `CandidateScorer` / `LLMForecastService` / `ContrastiveDiscriminatorService` 组成的 progress critic / risk scorer，它只在候选动作已经被结构化生成后，对候选进行风险和进度评分。正式的安全边界仍由 old physics-aware backbone、safe shortlist、softshield_v2/fallback 和 full physics verification 负责。

## 代码证据

- `LLM_GP_Project/contrastive_discriminator_service.py`：默认底座在缺少 metadata 时回退到 `/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct`；输出 `raw_total_score`、`convergence_risk`、`voltage_risk`、`overload_risk` 等。
- `DN_Maintenance/benchmark/run_method_effectiveness_benchmark.py`：`CandidateScorer` 在 `hybrid_lora_risk_aware` 模式下调用 LLM 服务评分候选。
- `DN_Maintenance/benchmark/run_backbone_sidecar_402.py`：明确写明 sidecar 只能 rerank backbone-safe shortlist，若 full physics 指标劣于 backbone 则 fallback。
- `DN_Maintenance/utils/llm_context.py`：构造 task、transfer、schedule、last_risk 与 structured numeric features。

## 真实数据流

`402 数据 -> proxy task snapshot -> candidate bundle(start_slot/transfer_idx/skip) -> safety backbone -> safe shortlist -> Qwen/current progress critic score -> sidecar rerank -> softshield/fallback -> full physics -> metrics`

## Qwen 输入与输出

输入包括任务信息、候选 start_slot/transfer_idx、负荷/PV 概况、转供方案摘要、局部计划冲突、上一轮风险摘要和结构化数值特征。输出不是动作，而是风险/进度评分、置信度、风险头和解释性字段。

## 历史结果边界

402 softshield_v2 consolidation 证明的是框架收益，不是 Qwen 单独收益。样本库证据：`reports/llm_sample_bank_402_xlarge_20260421`，candidate/pair 样本量为 `{sample_candidate_count}` / `{sample_pair_count}`。
"""

    glm_report = f"""# GLM-4-9B-Chat-HF LoRA 微调链路审计

## 模型命名

正式名称应写为 **GLM-4-9B-Chat-HF LoRA**，base model id 为 `{training_cfg.get('base_model_id') or metadata.get('base_model_id') or 'NOT_FOUND'}`，revision 为 `{training_cfg.get('base_model_revision') or metadata.get('base_model_revision') or 'NOT_FOUND'}`。口头可简称 GLM-9B，但论文/报告首次出现必须给出正式名称。

## 已实现链路

仓库中已经存在 402 样本库、GLM 数据转换、LoRA 训练、backend smoke、scorer-level 测试和 402 planner replay 结果。best_model 路径为：

`reports/glm4_9b_lora_20260513_194806/training/glm_lora_formal/best_model`

训练配置显示 dataset_format=`{training_cfg.get('dataset_format')}`，row_count=`{training_cfg.get('row_count')}`，batch_size=`{training_cfg.get('batch_size')}`，epochs=`{training_cfg.get('epochs')}`，LoRA rank=`{training_cfg.get('lora_rank')}`，alpha=`{training_cfg.get('lora_alpha')}`。

GLM 转换数据集的 train/val/test 行数为 `{train_count}` / `{val_count}` / `{test_count}`，总行数为 `{(ds.get('overall') or {}).get('row_count', 'NA')}`。

## 已证明

- backend smoke 文件存在：`reports/glm4_9b_lora_20260513_194806/backend/glm_backend_smoke.json`。
- scorer-level 上 GLM LoRA 相对 zero-shot/current critic 有提升，但这只能说明 scorer 层面的排序/风险识别信号改善。
- 402 planner replay 中 activation_rate=0，且 `sidecar_dataset_summary` 记录 `selected_non_backbone_count={sidecar_ds.get('selected_non_backbone_count', 'NA')}`。因此目前不能声明 GLM planner-level gain。

## 缺口

1. 训练样本仍偏少，且低 margin / high-loading /真实激活样本不足。
2. GLM 接入 planner 后没有真实改变决策。
3. 需要 shadow -> controlled activation -> normal gate 三阶段回放，才能把 scorer 信号转化为 planner 证据。
"""

    feasibility = """# Qwen -> GLM 替换可行性审计

## 总体结论

GLM 替换 Qwen/current critic 在**接口层面基本可行**：`GLM4ProgressCriticBackend` 继承 `ContrastiveDiscriminatorService`，理论上可以复用同一组 progress critic risk heads、structured_dim 和 CandidateScorer 调用方式。

但在**planner-level 效果层面尚未证明**：当前 402 planner replay 的 GLM activation_rate=0，不能把 scorer-level AUC 提升写成方式编排效果提升。

## 最小替换条件

1. 明确 `model_family=glm4_9b_chat_hf`，避免仅靠路径判断 backend。
2. 固定 prompt/context/structured feature schema。
3. 复用 safe shortlist + softshield_v2 + full physics fallback，不让 GLM 成为全局 planner/veto。
4. 做 backend smoke、scorer-level、planner shadow、controlled activation、normal gate 五级测试。
5. 记录 changed_decision_count、beneficial_change_count、harmful_change_count。

## 不能直接替换的原因

- tokenizer/chat template 不应假定兼容，必须 smoke。
- score normalization/threshold 不能从 Qwen 直接搬到 GLM。
- GLM 显存和延迟更高，需要 batch inference 和资源规划。
- 402 已有 GLM replay 没有触发真实 planner 改变。
"""

    plan = """# 下一轮完整 GLM-4-9B LoRA 微调与测试路线

## Stage A 数据扩充审计

统计当前 402 样本中 high-loading、low-margin、unsafe、borderline、safe、planner success/failure 的分布，并做 seed leakage audit。

## Stage B 数据重建

从 402 full-physics label 重新构造 critic_v2 dataset，输出 dataset card、label distribution、prompt examples 和 split manifest。

## Stage C GLM LoRA 完整微调

使用 `LLM_GP_Project/train_contrastive_discriminator.py`，base model 固定为 `zai-org/glm-4-9b-chat-hf`，保存 best_model、loss curve、training_config、model_metadata。

## Stage D scorer-level 测试

对比 GLM LoRA、GLM zero-shot、Qwen/current critic、numeric-only 和 old physics score；指标包括 AUC、AP、F1、precision@top-k、calibration、confusion matrix。

## Stage E backend smoke

验证 adapter 可加载、batch inference 可运行、输出 schema 可解析，并记录显存/时延。

## Stage F planner-level 402 replay

按 shadow、controlled activation、normal gate 三层运行。只有 normal gate 下出现非零 activation 且 full physics 不退化，才可讨论 planner-level gain。

## Stage G full physics validation

多 seed 输出 convergence、voltage violations、overload、max_loading、reward、completion、fallback、veto。

## Stage H claim boundary

严格区分 scorer-level gain、planner-level safety-not-worse 和 planner-level gain。
"""

    master = f"""# 402 Qwen -> GLM 替换深度审计总报告

## 1. Executive Verdict

- Qwen-402 原框架是否真实存在：**存在，但它不是端到端 planner**。它是 Qwen/default LoRA progress critic / scorer，通过 safe shortlist sidecar 参与局部候选排序。
- Qwen 在 planner 中的角色：**风险评估器 / progress critic / reranker**，不是直接生成运行方式。
- GLM-9B 链路是否完整：**scorer-level 链路基本完整**，已有 GLM-4-9B-Chat-HF LoRA checkpoint、backend smoke、scorer-level 测试和 402 planner replay。
- GLM 是否已经替换 Qwen：**接口上可以替换，planner 结果上尚未证明有效替换**。
- GLM 是否已经带来 planner-level 增益：**没有证据**。当前 402 planner replay activation_rate=0。
- 是否建议进入完整 GLM 微调测试：**建议进入，但必须带 activation 诊断和 full physics 多 seed 回放**。

## 2. Evidence Map

- 当前 Qwen/default critic 服务：`LLM_GP_Project/contrastive_discriminator_service.py`
- GLM backend：`DN_Maintenance/llm_backends/glm4_backend.py`
- GLM best model：`reports/glm4_9b_lora_20260513_194806/training/glm_lora_formal/best_model`
- 402 candidate/scorer/planner 主链路：`DN_Maintenance/benchmark/run_method_effectiveness_benchmark.py`
- 402 safe shortlist sidecar：`DN_Maintenance/benchmark/run_backbone_sidecar_402.py`
- 402 sample bank：`reports/llm_sample_bank_402_xlarge_20260421`
- GLM scorer/planner 结果：`reports/glm4_9b_lora_20260513_194806`
- softshield 框架结果：`reports/softshield_consolidation_402_20260506_150335`

## 3. Qwen-402 Framework Reconstruction

Qwen/current critic 的真实技术路线是：结构化候选先由规则和物理骨干生成，然后 Qwen/default LoRA critic 对 safe shortlist 内的候选给出风险/进度评分，sidecar 只做局部排序，最终由 shield 与 full physics 决定是否接受。

## 4. GLM-9B Fine-tune Chain Reconstruction

GLM 当前链路使用 `zai-org/glm-4-9b-chat-hf` 作为底座，以 LoRA 方式微调 critic_v2 多头风险/进度判别器。它已经完成 scorer-level 与 planner replay 的技术闭环，但 planner replay 没有发生有效激活。

## 5. Qwen vs GLM Interface Comparison

详见 `tables/qwen_glm_interface_comparison.csv`。核心结论：输入/输出 schema 大体可复用，backend API 可复用，但 tokenizer/template、score normalization、threshold 和 planner activation 不能默认兼容。

## 6. Planner-level Activation Diagnosis

最关键证据是 `reports/glm4_9b_lora_20260513_194806/planner402/glm_lora_run/critic/sidecar_dataset_summary.json`：`selected_non_backbone_count={sidecar_ds.get('selected_non_backbone_count', 'NA')}`。这说明当前 replay 中 GLM 没有改变最终候选。最可能原因不是 backend 完全不可用，而是 safe shortlist/backbone bias/softshield/gate 使得没有非 backbone 候选被接受。

## 7. Full Experiment Roadmap

下一轮应执行：数据扩充审计 -> 402 critic_v2 dataset 重建 -> GLM LoRA 完整训练 -> scorer-level 对比 -> backend smoke -> planner shadow -> controlled activation -> normal gate -> full physics 多 seed 验证。

## 8. Claim Boundary

可以说：

1. GLM-4-9B-Chat-HF LoRA 在 402 scorer-level 上已有可运行证据。
2. GLM LoRA scorer 指标相对 zero-shot/current critic 有改善。
3. GLM planner replay 安全不退化。
4. softshield_v2 框架在 402 有独立安全收益证据。

不能说：

1. GLM 已经带来 planner-level 增益。
2. GLM 已经完全替代 Qwen 并改善调度。
3. softshield_v2 的收益来自 GLM。
4. activation_rate=0 的结果能说明 GLM 已经有效参与方式编排。

## 9. Required Next Actions

1. 扩充和审计 402 样本，特别是 high-loading、low-margin、真实激活成败样本。
2. 统一 Qwen/GLM backend 配置，显式设置 model_family。
3. 增加 planner shadow / controlled activation 诊断。
4. 重新训练 GLM-4-9B-Chat-HF LoRA 并保存 loss/calibration 曲线。
5. 做多 seed full physics 402 replay，记录 beneficial/harmful decision changes。
"""

    write_text(out_dir / "reports/qwen_402_framework_audit.md", qwen_report)
    write_text(out_dir / "reports/glm9b_402_finetune_lineage_audit.md", glm_report)
    write_text(out_dir / "reports/qwen_to_glm_replacement_feasibility.md", feasibility)
    write_text(out_dir / "reports/glm9b_full_finetune_and_test_plan.md", plan)
    write_text(out_dir / "402_qwen_glm_replacement_master_report.md", master)
    return executive


def write_config_and_shell(out_dir: Path) -> None:
    cfg = {
        "project": "402_glm4_9b_full_pipeline",
        "model": {
            "formal_name": "zai-org/glm-4-9b-chat-hf",
            "short_name": "GLM-9B",
            "base_model_revision": "8599336fc6c125203efb2360bfaf4c80eef1d1bf",
            "teacher_ckpt": "LLM_GP_Project/checkpoints/contrastive_discriminator/best_model",
            "teacher_base_model_path": "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct",
        },
        "data": {
            "source_sample_bank": "reports/llm_sample_bank_402_xlarge_20260421",
            "dataset_format": "critic_v2_multitask",
            "requires_rebuild": True,
            "split_policy": "seed/scenario independent; no train-test seed leakage",
        },
        "training": {
            "batch_size": 8,
            "epochs_minimum_for_formal": 30,
            "learning_rate": 0.0002,
            "max_seq_len": 128,
            "gradient_accumulation_steps": 4,
            "lora_target_modules": "auto",
            "gradient_checkpointing": True,
            "use_multihead_risk": True,
        },
        "planner_replay": {
            "seeds": [11, 23, 37, 59, 83],
            "modes": ["shadow", "controlled_activation", "normal_gate"],
            "must_record": ["activation_rate", "changed_decision_count", "beneficial_change_count", "harmful_change_count"],
            "full_physics_required": True,
        },
        "claim_boundary": {
            "no_planner_gain_claim_until": "normal_gate activation > 0 and full physics safety-not-worse with beneficial changes",
        },
    }
    write_text(out_dir / "configs/glm9b_402_full_pipeline.yaml", yaml_dump(cfg))
    shell = """#!/usr/bin/env bash
set -euo pipefail

# Template runner for the next 402 GLM-4-9B-Chat-HF LoRA full pipeline.
# It is intentionally conservative: dataset rebuild source paths must be
# confirmed before running formal training.

MODE="${1:-help}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT_DIR="${ROOT}/reports/glm9b_402_full_pipeline_$(date +%Y%m%d_%H%M%S)"
GLM_BASE="/home/wzseu/.cache/huggingface/hub/models--zai-org--glm-4-9b-chat-hf/snapshots/8599336fc6c125203efb2360bfaf4c80eef1d1bf"
CURRENT_CRITIC="${ROOT}/LLM_GP_Project/checkpoints/contrastive_discriminator/best_model"
QWEN_BASE="/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"

case "${MODE}" in
  audit)
    python "${ROOT}/scripts/audit_402_qwen_glm_replacement.py" --output-dir "${OUT_DIR}/audit"
    ;;
  train)
    echo "Before training, rebuild and set DATASET_CSV to the audited 402 critic_v2 dataset."
    DATASET_CSV="${DATASET_CSV:-${ROOT}/reports/llm_sample_bank_402_xlarge_20260421/raw_critic_dataset/dataset/critic_v2_dataset.csv}"
    python "${ROOT}/LLM_GP_Project/train_contrastive_discriminator.py" \
      --data-path "${DATASET_CSV}" \
      --output-dir "${OUT_DIR}/training/glm_lora_formal" \
      --model-path "${GLM_BASE}" \
      --dataset-format critic_v2_multitask \
      --teacher-ckpt "${CURRENT_CRITIC}" \
      --teacher-base-model-path "${QWEN_BASE}" \
      --teacher-device cuda:1 \
      --use-multihead-risk \
      --batch-size 8 \
      --epochs "${EPOCHS:-30}" \
      --learning-rate 0.0002 \
      --max-seq-len 128 \
      --gradient-accumulation-steps 4 \
      --lora-target-modules auto \
      --gradient-checkpointing \
      --base-model-id zai-org/glm-4-9b-chat-hf \
      --base-model-revision 8599336fc6c125203efb2360bfaf4c80eef1d1bf \
      --backend-type glm4_9b_chat_hf_progress_critic \
      --seed 42 \
      --lora-init true
    ;;
  planner402)
    BEST_MODEL="${BEST_MODEL:-${OUT_DIR}/training/glm_lora_formal/best_model}"
    python "${ROOT}/DN_Maintenance/benchmark/run_backbone_sidecar_402.py" \
      --output-dir "${OUT_DIR}/planner402/normal_gate" \
      --progress-ckpt "${BEST_MODEL}" \
      --planner-seeds 11 23 37 59 83 \
      --candidate-policy expanded
    ;;
  help|*)
    echo "Usage: $0 audit|train|planner402"
    echo "Set DATASET_CSV/BEST_MODEL/EPOCHS as needed."
    ;;
esac
"""
    shell_path = out_dir / "scripts/run_stage_next_glm9b_402_full_pipeline.sh"
    write_text(shell_path, shell)
    shell_path.chmod(shell_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def yaml_dump(payload: Any, indent: int = 0) -> str:
    # Minimal YAML writer sufficient for the simple config above.
    lines: List[str] = []
    prefix = " " * indent
    if isinstance(payload, dict):
        for key, value in payload.items():
            if isinstance(value, (dict, list)):
                lines.append(f"{prefix}{key}:")
                lines.append(yaml_dump(value, indent + 2))
            else:
                lines.append(f"{prefix}{key}: {json.dumps(value, ensure_ascii=False)}")
    elif isinstance(payload, list):
        for item in payload:
            if isinstance(item, (dict, list)):
                lines.append(f"{prefix}-")
                lines.append(yaml_dump(item, indent + 2))
            else:
                lines.append(f"{prefix}- {json.dumps(item, ensure_ascii=False)}")
    else:
        lines.append(f"{prefix}{json.dumps(payload, ensure_ascii=False)}")
    return "\n".join(lines) + ("\n" if indent == 0 else "")


def write_summary(out_dir: Path, executive: Dict[str, Any], metrics: Dict[str, Any]) -> None:
    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "audit_dir": str(out_dir),
        "executive_verdict": executive,
        "key_paths": {
            "prior_audit": "reports/402_glm9b_finetune_audit_20260520_103204/402_glm9b_finetune_audit_report.md",
            "glm_best_model": "reports/glm4_9b_lora_20260513_194806/training/glm_lora_formal/best_model",
            "qwen_current_service": "LLM_GP_Project/contrastive_discriminator_service.py",
            "glm_backend": "DN_Maintenance/llm_backends/glm4_backend.py",
            "402_sidecar_runner": "DN_Maintenance/benchmark/run_backbone_sidecar_402.py",
        },
        "evidence_caveats": [
            "scorer-level AUC is not planner-level gain",
            "activation_rate=0 means GLM did not effectively alter planner decisions in current 402 replay",
            "softshield_v2 evidence must not be attributed to GLM-specific gain",
            "formal model name is GLM-4-9B-Chat-HF LoRA; GLM-9B is shorthand only",
        ],
    }
    write_json(out_dir / "402_qwen_glm_replacement_audit_summary.json", summary)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit 402 Qwen/current critic and GLM replacement feasibility")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(args.repo_root).resolve()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir).resolve() if args.output_dir else root / "reports" / f"402_qwen_glm_replacement_audit_{timestamp}"
    for sub in ["reports", "tables", "figures", "scripts", "configs"]:
        ensure_dir(out_dir / sub)

    search_rows = build_search_inventory(root)
    write_csv(
        out_dir / "tables/search_hit_inventory.csv",
        search_rows,
        [
            "keyword",
            "file_path",
            "line_count",
            "representative_lines",
            "inferred_role",
            "related_to_qwen",
            "related_to_glm",
            "related_to_402",
            "related_to_planner",
            "keep_or_ignore",
            "reason",
        ],
    )

    metrics = load_key_metrics(root)
    qwen_files, glm_files = build_related_files(root)
    write_csv(out_dir / "tables/qwen_402_related_files.csv", qwen_files)
    write_csv(out_dir / "tables/glm9b_related_files.csv", glm_files)

    qwen_results = build_qwen_result_inventory(root, metrics)
    write_csv(out_dir / "tables/qwen_402_result_inventory.csv", qwen_results)

    glm_dataset, glm_train, glm_eval, glm_activation = build_glm_inventories(root, metrics)
    write_csv(out_dir / "tables/glm9b_dataset_inventory.csv", glm_dataset)
    write_csv(out_dir / "tables/glm9b_training_config_inventory.csv", glm_train)
    write_csv(out_dir / "tables/glm9b_eval_result_inventory.csv", glm_eval)
    write_csv(out_dir / "tables/glm9b_backend_activation_diagnosis.csv", glm_activation)

    comparison, required_changes, hardcoded = build_replacement_tables(root)
    write_csv(out_dir / "tables/qwen_glm_interface_comparison.csv", comparison)
    write_csv(out_dir / "tables/replacement_required_code_changes.csv", required_changes)
    write_csv(out_dir / "tables/hardcoded_model_dependency_inventory.csv", hardcoded)

    matrix, go_nogo, artifacts = build_next_plan_tables()
    write_csv(out_dir / "tables/stage_next_experiment_matrix.csv", matrix)
    write_csv(out_dir / "tables/stage_next_go_nogo_criteria.csv", go_nogo)
    write_csv(out_dir / "tables/stage_next_required_artifacts.csv", artifacts)

    write_mermaid_files(out_dir)
    executive = build_markdown_reports(out_dir, root, metrics)
    write_config_and_shell(out_dir)
    write_summary(out_dir, executive, metrics)

    print(str(out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
