#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""402 rolling benchmark with an unfine-tuned GLM-4-9B sidecar.

Scope
-----
This runner is intentionally narrow: it does not train or load any LoRA
adapter.  It uses the base GLM-4-9B-Chat-HF model as a zero-shot risk/progress
critic inside the existing safe-shortlist sidecar path, then keeps the usual
softshield/full-physics fallback.

The forecast inputs are synthetic 15d/7d/3d perturbations of the 402 actual
load replay.  All reported safety metrics are evaluated on the original 402
case with the project evaluator.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

CURRENT_DIR = Path(__file__).resolve().parent
DN_DIR = CURRENT_DIR.parent
PROJECT_ROOT = DN_DIR.parent
LLM_DIR = PROJECT_ROOT / "LLM_GP_Project"

for path in (DN_DIR, PROJECT_ROOT, LLM_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from benchmark.evaluate_framework_upgrade import build_cases  # noqa: E402
from benchmark.run_backbone_sidecar_402 import (  # noqa: E402
    load_json,
    safe_float,
    safe_int,
    write_json,
)
from benchmark.run_rolling_forecast_benchmark import (  # noqa: E402
    FORECAST_STAGES,
    derive_rolling_stats,
    enrich_metrics,
    evaluate_custom_plan,
    make_stage_case,
    merge_with_freeze,
    metrics_row,
    plan_from_run,
    write_config_reports,
)
from benchmark.run_sidecar_stability_402 import (  # noqa: E402
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MARGIN_THRESHOLD,
    DEFAULT_OLD_CKPT,
    build_backbone_run,
    build_sidecar_run,
)


METHOD_STATIC_15D = "static_15d_backbone"
METHOD_ROLLING_BACKBONE = "rolling_15_7_3_backbone"
METHOD_ZEROSHOT_GLM_NO_FREEZE = "rolling_15_7_3_zeroshot_glm_sidecar_no_freeze"
METHOD_ZEROSHOT_GLM_FREEZE = "rolling_15_7_3_zeroshot_glm_sidecar_freeze"


def parse_args() -> argparse.Namespace:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(description="Run 402 rolling zero-shot GLM sidecar benchmark")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "reports" / f"rolling_402_zeroshot_glm_{timestamp}"))
    parser.add_argument("--data-dir", default=str(DN_DIR))
    parser.add_argument("--glm-base-model", default=str(Path.home() / ".cache/huggingface/hub/models--zai-org--glm-4-9b-chat-hf/snapshots/8599336fc6c125203efb2360bfaf4c80eef1d1bf"))
    parser.add_argument("--old-ckpt", default=str(DEFAULT_OLD_CKPT))
    parser.add_argument("--planner-seeds", nargs="*", type=int, default=[11])
    parser.add_argument("--candidate-policy", default="expanded")
    parser.add_argument("--search-mutation-steps", type=int, default=1)
    parser.add_argument("--safe-shortlist-k", type=int, default=4)
    parser.add_argument("--max-candidate-pool", type=int, default=10)
    parser.add_argument("--max-activations-per-case", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--generation-batch-size", type=int, default=1)
    parser.add_argument("--confidence-threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD)
    parser.add_argument("--margin-threshold", type=float, default=DEFAULT_MARGIN_THRESHOLD)
    return parser.parse_args()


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
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _json_object_from_text(text: str) -> Dict[str, Any]:
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        return {}
    try:
        payload = json.loads(match.group(0))
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _clip01(value: Any, default: float = 0.5) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    if not math.isfinite(out):
        return default
    return max(0.0, min(1.0, out))


class _ServiceMeta:
    backend_name = "glm4_9b_chat_hf_zero_shot_json"
    backend_error = ""
    lora_service = None


class ZeroShotGLMSidecarScorer:
    """Minimal scorer interface consumed by the existing sidecar runner."""

    def __init__(self, model_path: str, *, max_new_tokens: int = 96, batch_size: int = 1) -> None:
        self.model_path = str(model_path)
        self.max_new_tokens = int(max_new_tokens)
        self.batch_size = max(1, int(batch_size))
        self.llm_enabled = True
        self.prefilter_enabled = False
        self.risk_aware_enabled = True
        self.supports_physics_heads = False
        self.score_semantics = "glm4_9b_chat_hf_zero_shot_json_risk_progress_v1"
        self.llm_backend_available = False
        self.llm_call_count = 0
        self.llm_fallback_count = 0
        self.llm_cache_hits = 0
        self.llm_batch_calls = 0
        self.static_candidate_evaluations = 0
        self.static_candidate_rejections = 0
        self.prefilter_candidate_evaluations = 0
        self.prefilter_candidate_rejections = 0
        self.critic_interventions = 0
        self.critic_vetoes = 0
        self.critic_decisions = 0
        self.critic_confidence_sum = 0.0
        self.critic_reason_counts: Counter[str] = Counter()
        self.critic_head_sums: Counter[str] = Counter()
        self.critic_intervention_events: List[Dict[str, Any]] = []
        self.raw_response_examples: List[Dict[str, str]] = []
        self.cache: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
        self.load_data: Dict[str, Any] = {}
        self.service = _ServiceMeta()
        self._load_model()

    def _load_model(self) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.torch = torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
            )
            self.model.eval()
            self.llm_backend_available = True
        except Exception as exc:
            self.service.backend_error = str(exc)
            self.llm_backend_available = False

    def reset_for_case(self, load_data: Optional[Dict[str, Any]]) -> None:
        self.load_data = load_data or {}
        self.cache.clear()
        self.llm_call_count = 0
        self.llm_fallback_count = 0
        self.llm_cache_hits = 0
        self.llm_batch_calls = 0
        self.critic_decisions = 0
        self.critic_confidence_sum = 0.0
        self.critic_reason_counts = Counter()
        self.critic_head_sums = Counter()
        self.raw_response_examples = []

    def _prompt(self, task: Dict[str, Any], candidate: Dict[str, Any], scheduled_tasks: Sequence[Dict[str, Any]]) -> str:
        return "\n".join(
            [
                "你是配电网检修方式编排的风险评估 sidecar。只评估候选，不生成新动作。",
                "请基于执行前可见信息，输出严格 JSON，不要输出多余文字。",
                "JSON字段: risk_score, progress_score, overload_risk, voltage_risk, convergence_risk, confidence, main_risk, reason。",
                "数值均在0到1之间；risk越高越危险，progress越高越值得优先。",
                f"任务: task_id={task.get('task_id')}, priority={task.get('priority')}, duration_h={task.get('duration_h')}, "
                f"region_id={task.get('region_id')}, feeder_id={task.get('feeder_id')}",
                f"候选: candidate_id={candidate.get('candidate_id')}, start_slot={candidate.get('start_slot')}, "
                f"transfer_idx={candidate.get('transfer_idx')}, is_skip={candidate.get('is_skip')}, "
                f"slot_load_score={candidate.get('slot_load_score')}, anchor_slot={candidate.get('anchor_slot')}",
                f"已排任务数: {len(scheduled_tasks)}",
                '只返回例如: {"risk_score":0.32,"progress_score":0.61,"overload_risk":0.28,"voltage_risk":0.22,"convergence_risk":0.18,"confidence":0.56,"main_risk":"overload","reason":"..."}',
            ]
        )

    def _generate_one(self, prompt: str) -> Dict[str, Any]:
        try:
            import torch

            messages = [{"role": "user", "content": prompt}]
            if hasattr(self.tokenizer, "apply_chat_template"):
                text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            else:
                text = prompt
            inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(self.model.device)
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            generated = outputs[0][inputs["input_ids"].shape[-1]:]
            response = self.tokenizer.decode(generated, skip_special_tokens=True)
            payload = _json_object_from_text(response)
            if not payload:
                if len(self.raw_response_examples) < 8:
                    self.raw_response_examples.append(
                        {
                            "status": "no_json",
                            "response": response[:500],
                            "prompt": prompt[:500],
                        }
                    )
                raise ValueError(f"no JSON in response: {response[:120]}")
            return payload
        except Exception as exc:
            if len(self.raw_response_examples) < 8:
                self.raw_response_examples.append(
                    {
                        "status": "exception",
                        "error": str(exc)[:500],
                        "prompt": prompt[:500],
                    }
                )
            self.llm_fallback_count += 1
            return {
                "risk_score": 0.5,
                "progress_score": 0.5,
                "overload_risk": 0.4,
                "voltage_risk": 0.3,
                "convergence_risk": 0.35,
                "confidence": 0.0,
                "main_risk": "parse_fallback",
                "reason": "zero-shot GLM parse/generation fallback",
            }

    def _normalize(self, payload: Dict[str, Any], prompt: str) -> Dict[str, Any]:
        risk = _clip01(payload.get("risk_score"), 0.5)
        progress = _clip01(payload.get("progress_score"), 0.5)
        overload = _clip01(payload.get("overload_risk"), risk)
        voltage = _clip01(payload.get("voltage_risk"), risk * 0.8)
        convergence = _clip01(payload.get("convergence_risk"), risk * 0.7)
        confidence = _clip01(payload.get("confidence"), abs(progress - risk))
        main_risk = str(payload.get("main_risk") or "zero_shot")
        self.critic_decisions += 1
        self.critic_confidence_sum += confidence
        self.critic_reason_counts[main_risk] += 1
        for key, value in {
            "overload_risk": overload,
            "voltage_risk": voltage,
            "convergence_risk": convergence,
        }.items():
            self.critic_head_sums[key] += float(value)
        return {
            "raw_score": float(progress - risk),
            "converge_prob": float(1.0 - convergence),
            "predicted_voltage": float(1.0 - 0.08 * voltage),
            "predicted_voltage_risk": float(voltage),
            "overload_risk": float(overload),
            "safety_score": float(1.0 - risk),
            "severe_risk": bool(max(overload, voltage, convergence) >= 0.85),
            "supports_physics_heads": False,
            "critic_confidence": float(confidence),
            "calibrated_confidence": float(confidence),
            "critic_uncertainty": float(1.0 - confidence),
            "critic_reason_top1": main_risk,
            "critic_head_scores": {
                "overload_risk": float(overload),
                "voltage_risk": float(voltage),
                "convergence_risk": float(convergence),
            },
            "progress_head_scores": {
                "overload_progress": float(1.0 - overload),
                "voltage_progress": float(1.0 - voltage),
                "convergence_progress": float(1.0 - convergence),
                "schedule_conflict_progress": float(progress),
            },
            "critic_role": "zero_shot_glm_sidecar",
            "progress_score_semantics": "zero_shot_json_progress",
            "score_semantics": self.score_semantics,
            "physical_risk_max": float(max(overload, voltage, convergence)),
            "prompt": prompt,
            "context": {},
        }

    def score_candidates(
        self,
        task: Dict[str, Any],
        candidates: Sequence[Dict[str, Any]],
        total_slots: Optional[int] = None,
        scheduled_tasks: Optional[Sequence[Dict[str, Any]]] = None,
        overlap_intervals: Optional[Sequence[Tuple[int, int]]] = None,
        planning_start_date: Optional[str] = None,
        last_risk_summary: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        results: Dict[str, Dict[str, Any]] = {}
        scheduled = list(scheduled_tasks or [])
        for candidate in candidates:
            key = (int(task["task_id"]), int(candidate.get("start_slot", 0)), int(candidate.get("transfer_idx", 0)))
            candidate_id = str(candidate.get("candidate_id"))
            if key in self.cache:
                self.llm_cache_hits += 1
                results[candidate_id] = self.cache[key]
                continue
            prompt = self._prompt(task, candidate, scheduled)
            self.llm_call_count += 1
            self.llm_batch_calls += 1
            payload = self._generate_one(prompt)
            normalized = self._normalize(payload, prompt)
            self.cache[key] = normalized
            results[candidate_id] = normalized
        return results

    def score_candidate(
        self,
        task: Dict[str, Any],
        start_slot: int,
        transfer_idx: int,
        duration_h: int = 0,
        total_slots: Optional[int] = None,
        scheduled_tasks: Optional[Sequence[Dict[str, Any]]] = None,
        overlap_intervals: Optional[Sequence[Tuple[int, int]]] = None,
        last_risk_summary: Optional[Dict[str, Any]] = None,
        planning_start_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        key = (int(task["task_id"]), int(start_slot), int(transfer_idx))
        if key in self.cache:
            self.llm_cache_hits += 1
            return self.cache[key]
        candidate = {
            "candidate_id": f"task{task.get('task_id')}_slot{start_slot}_transfer{transfer_idx}",
            "start_slot": int(start_slot),
            "transfer_idx": int(transfer_idx),
            "duration_h": int(duration_h),
            "is_skip": False,
            "slot_load_score": 0.0,
            "anchor_slot": int(start_slot),
        }
        self.score_candidates(task, [candidate], total_slots=total_slots, scheduled_tasks=scheduled_tasks)
        return self.cache[key]


def paired_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_case: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for row in rows:
        by_case.setdefault(str(row.get("case_id")), {})[str(row.get("method_name"))] = row
    out: List[Dict[str, Any]] = []
    for case_id, methods in sorted(by_case.items()):
        static = methods.get(METHOD_STATIC_15D, {})
        rolling = methods.get(METHOD_ROLLING_BACKBONE, {})
        glm = methods.get(METHOD_ZEROSHOT_GLM_FREEZE, methods.get(METHOD_ZEROSHOT_GLM_NO_FREEZE, {}))
        if not static or not glm:
            continue
        out.append(
            {
                "case_id": case_id,
                "seed": glm.get("seed", static.get("seed")),
                "glm_vs_static_reward_delta": safe_float(glm.get("reward")) - safe_float(static.get("reward")),
                "glm_vs_static_overload_delta": safe_float(glm.get("line_overloads")) - safe_float(static.get("line_overloads")),
                "glm_vs_static_max_loading_delta": safe_float(glm.get("max_line_loading")) - safe_float(static.get("max_line_loading")),
                "glm_vs_static_voltage_delta": safe_float(glm.get("voltage_violations")) - safe_float(static.get("voltage_violations")),
                "glm_vs_rolling_reward_delta": safe_float(glm.get("reward")) - safe_float(rolling.get("reward")),
                "glm_vs_rolling_overload_delta": safe_float(glm.get("line_overloads")) - safe_float(rolling.get("line_overloads")),
                "glm_vs_rolling_max_loading_delta": safe_float(glm.get("max_line_loading")) - safe_float(rolling.get("max_line_loading")),
                "glm_vs_rolling_voltage_delta": safe_float(glm.get("voltage_violations")) - safe_float(rolling.get("voltage_violations")),
                "sidecar_activation_rate": safe_float(glm.get("sidecar_activation_rate")),
                "rerank_success_rate": safe_float(glm.get("rerank_success_rate")),
            }
        )
    return out


def write_report(output_dir: Path, rows: Sequence[Dict[str, Any]], paired: Sequence[Dict[str, Any]], args: argparse.Namespace) -> None:
    summary: Dict[str, Dict[str, float]] = {}
    for method in sorted({str(row.get("method_name")) for row in rows}):
        items = [row for row in rows if row.get("method_name") == method]
        summary[method] = {
            "case_count": float(len(items)),
            "reward": statistics.mean([safe_float(row.get("reward")) for row in items]) if items else 0.0,
            "line_overloads": statistics.mean([safe_float(row.get("line_overloads")) for row in items]) if items else 0.0,
            "max_line_loading": statistics.mean([safe_float(row.get("max_line_loading")) for row in items]) if items else 0.0,
            "voltage_violations": statistics.mean([safe_float(row.get("voltage_violations")) for row in items]) if items else 0.0,
            "plan_churn_rate": statistics.mean([safe_float(row.get("plan_churn_rate")) for row in items]) if items else 0.0,
            "sidecar_activation_rate": statistics.mean([safe_float(row.get("sidecar_activation_rate")) for row in items]) if items else 0.0,
            "rerank_success_rate": statistics.mean([safe_float(row.get("rerank_success_rate")) for row in items]) if items else 0.0,
        }
    glm_freeze = summary.get(METHOD_ZEROSHOT_GLM_FREEZE, {})
    rolling = summary.get(METHOD_ROLLING_BACKBONE, {})
    static = summary.get(METHOD_STATIC_15D, {})
    safety_not_worse_static = bool(
        glm_freeze
        and safe_float(glm_freeze.get("line_overloads")) <= safe_float(static.get("line_overloads"))
        and safe_float(glm_freeze.get("max_line_loading")) <= safe_float(static.get("max_line_loading"))
        and safe_float(glm_freeze.get("voltage_violations")) <= safe_float(static.get("voltage_violations"))
    )
    safety_not_worse_rolling = bool(
        glm_freeze
        and rolling
        and safe_float(glm_freeze.get("line_overloads")) <= safe_float(rolling.get("line_overloads"))
        and safe_float(glm_freeze.get("max_line_loading")) <= safe_float(rolling.get("max_line_loading"))
        and safe_float(glm_freeze.get("voltage_violations")) <= safe_float(rolling.get("voltage_violations"))
    )
    payload = {
        "scope": "402 rolling zero-shot GLM sidecar smoke/controlled test",
        "formal_model_name": "zai-org/glm-4-9b-chat-hf",
        "finetuned": False,
        "lora_loaded": False,
        "glm_base_model_path": str(args.glm_base_model),
        "planner_seeds": list(args.planner_seeds),
        "synthetic_forecast_uncertainty": True,
        "full_physics_actual_load_replay": True,
        "summary_by_method": summary,
        "paired_rows": list(paired),
        "safety_not_worse_than_static_15d": safety_not_worse_static,
        "safety_not_worse_than_rolling_backbone": safety_not_worse_rolling,
    }
    # The zero-shot scorer stores examples on the class instance; attach them
    # later in main when available.  Keep a stable key for audit readers.
    payload.setdefault("zero_shot_raw_response_examples", [])
    write_json(output_dir / "rolling_402_zeroshot_glm_summary.json", payload)
    lines = [
        "# 402 Rolling Zero-shot GLM Sidecar Test",
        "",
        "本轮测试未加载 LoRA，GLM-4-9B-Chat-HF 只作为 zero-shot risk/progress sidecar，在 safe shortlist 内参与候选重排。",
        "",
        "边界：这不是微调 GLM 效果，也不是 actual engineering validation；forecast 为 synthetic forecast uncertainty，最终安全指标来自项目 evaluator 的 actual-load replay 校核。",
        "",
        "## Method Summary",
        "",
        "| method | reward | overload | max_loading | voltage | churn | activation | success |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, item in summary.items():
        lines.append(
            f"| {method} | {item['reward']:.4f} | {item['line_overloads']:.4f} | {item['max_line_loading']:.4f} | "
            f"{item['voltage_violations']:.4f} | {item['plan_churn_rate']:.4f} | {item['sidecar_activation_rate']:.4f} | {item['rerank_success_rate']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Verdict",
            "",
            f"- zero-shot GLM freeze sidecar 不劣于 static_15d：{safety_not_worse_static}",
            f"- zero-shot GLM freeze sidecar 不劣于 rolling backbone：{safety_not_worse_rolling}",
            "",
            "如果 activation_rate 为 0，说明 zero-shot GLM 在当前 gate/softshield 下没有真实改变最终编排；此时只能说明 backend 被调用，不能说明 planner-level 有收益。",
        ]
    )
    (output_dir / "rolling_402_zeroshot_glm_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    for sub in ["forecast/forecast_loads", "rolling", "benchmark", "runs", "snapshots", "logs"]:
        (output_dir / sub).mkdir(parents=True, exist_ok=True)
    write_config_reports(output_dir)
    scorer = ZeroShotGLMSidecarScorer(
        str(args.glm_base_model),
        max_new_tokens=int(args.max_new_tokens),
        batch_size=int(args.generation_batch_size),
    )
    if not scorer.llm_backend_available:
        failure = {
            "glm_backend_available": False,
            "backend_error": scorer.service.backend_error,
            "glm_base_model_path": str(args.glm_base_model),
        }
        write_json(output_dir / "rolling_402_zeroshot_glm_summary.json", failure)
        raise SystemExit(f"GLM backend unavailable: {scorer.service.backend_error}")

    base_cases = build_cases(data_dir=str(args.data_dir), seeds=args.planner_seeds, candidate_policy=args.candidate_policy)
    benchmark_runs: List[Dict[str, Any]] = []
    for base_case in base_cases:
        base_case["feeder_group"] = "yantian_402"
        base_case["feeder_group_category"] = "yantian_402"
        base_case["case_slug"] = str(base_case["case_id"])
        stage_cases: Dict[str, Dict[str, Any]] = {}
        raw_backbone: Dict[str, Dict[str, Any]] = {}
        raw_sidecar: Dict[str, Dict[str, Any]] = {}
        for stage_cfg in FORECAST_STAGES:
            stage_case, _ = make_stage_case(base_case, stage_cfg, output_dir)
            stage_case["feeder_group"] = "yantian_402"
            stage_case["feeder_group_category"] = "yantian_402"
            stage_cases[stage_cfg["stage"]] = stage_case
            raw_backbone[stage_cfg["stage"]] = build_backbone_run(
                case=stage_case,
                output_dir=output_dir,
                old_ckpt=str(args.old_ckpt),
                search_mutation_steps=int(args.search_mutation_steps),
                activation_cache_dir=output_dir,
            )
            raw_sidecar[stage_cfg["stage"]] = build_sidecar_run(
                case=stage_case,
                backbone_run=raw_backbone[stage_cfg["stage"]],
                predictor=scorer,
                output_dir=output_dir,
                activation_cache_dir=output_dir,
                confidence_threshold=float(args.confidence_threshold),
                margin_threshold=float(args.margin_threshold),
                safe_shortlist_k=int(args.safe_shortlist_k),
                max_candidate_pool=int(args.max_candidate_pool),
                max_activations_per_case=int(args.max_activations_per_case),
            )

        static_plan = plan_from_run(stage_cases["forecast_15d"], raw_backbone["forecast_15d"])
        static_run = evaluate_custom_plan(
            base_case=base_case,
            plan=static_plan,
            method_name=METHOD_STATIC_15D,
            predictor=None,
            output_dir=output_dir,
            extra_metrics={"forecast_source_stage": "forecast_15d", "rolling_enabled": False},
            selected_from=raw_backbone["forecast_15d"]["run_id"],
        )
        enrich_metrics(static_run, static_15d=static_run)
        benchmark_runs.append(static_run)

        b15_plan = plan_from_run(stage_cases["forecast_15d"], raw_backbone["forecast_15d"])
        b7_plan = plan_from_run(stage_cases["forecast_7d"], raw_backbone["forecast_7d"])
        b3_plan = plan_from_run(stage_cases["forecast_3d"], raw_backbone["forecast_3d"])
        rolling_stats = derive_rolling_stats(base_case, b15_plan, b7_plan, b3_plan)
        rolling_run = evaluate_custom_plan(
            base_case=base_case,
            plan=b3_plan,
            method_name=METHOD_ROLLING_BACKBONE,
            predictor=None,
            output_dir=output_dir,
            extra_metrics={"forecast_source_stage": "forecast_15_7_3", "rolling_enabled": True, **rolling_stats},
            selected_from=raw_backbone["forecast_3d"]["run_id"],
        )
        enrich_metrics(rolling_run, static_15d=static_run, rolling_stats=rolling_stats)
        benchmark_runs.append(rolling_run)

        s15_plan = plan_from_run(stage_cases["forecast_15d"], raw_sidecar["forecast_15d"])
        s7_plan = plan_from_run(stage_cases["forecast_7d"], raw_sidecar["forecast_7d"])
        s3_plan = plan_from_run(stage_cases["forecast_3d"], raw_sidecar["forecast_3d"])
        sidecar_stats = derive_rolling_stats(base_case, s15_plan, s7_plan, s3_plan)
        sidecar_no_freeze = evaluate_custom_plan(
            base_case=base_case,
            plan=s3_plan,
            method_name=METHOD_ZEROSHOT_GLM_NO_FREEZE,
            predictor=scorer,
            output_dir=output_dir,
            extra_metrics={
                "forecast_source_stage": "forecast_15_7_3",
                "rolling_enabled": True,
                "freeze_window_enabled": False,
                "glm_zero_shot_sidecar": True,
                "finetuned": False,
                "lora_loaded": False,
                "sidecar_activation_rate": safe_float((raw_sidecar["forecast_3d"].get("metrics") or {}).get("sidecar_activation_rate")),
                "rerank_success_rate": safe_float((raw_sidecar["forecast_3d"].get("metrics") or {}).get("rerank_success_rate")),
                **sidecar_stats,
            },
            selected_from=raw_sidecar["forecast_3d"]["run_id"],
        )
        enrich_metrics(sidecar_no_freeze, static_15d=static_run, rolling_stats=sidecar_stats)
        benchmark_runs.append(sidecar_no_freeze)

        freeze_plan, _ = merge_with_freeze(base_case, s15_plan, s7_plan, s3_plan, uncertainty_aware=False)
        freeze_stats = derive_rolling_stats(base_case, s15_plan, s7_plan, freeze_plan)
        sidecar_freeze = evaluate_custom_plan(
            base_case=base_case,
            plan=freeze_plan,
            method_name=METHOD_ZEROSHOT_GLM_FREEZE,
            predictor=scorer,
            output_dir=output_dir,
            extra_metrics={
                "forecast_source_stage": "forecast_15_7_3",
                "rolling_enabled": True,
                "freeze_window_enabled": True,
                "glm_zero_shot_sidecar": True,
                "finetuned": False,
                "lora_loaded": False,
                "sidecar_activation_rate": safe_float((raw_sidecar["forecast_3d"].get("metrics") or {}).get("sidecar_activation_rate")),
                "rerank_success_rate": safe_float((raw_sidecar["forecast_3d"].get("metrics") or {}).get("rerank_success_rate")),
                **freeze_stats,
            },
            selected_from=raw_sidecar["forecast_3d"]["run_id"],
        )
        enrich_metrics(sidecar_freeze, static_15d=static_run, rolling_stats=freeze_stats)
        benchmark_runs.append(sidecar_freeze)

    metric_rows = [metrics_row(run) for run in benchmark_runs]
    paired = paired_rows(metric_rows)
    write_csv(output_dir / "benchmark" / "rolling_402_results.csv", metric_rows)
    write_csv(output_dir / "benchmark" / "paired_results_by_seed.csv", paired)
    write_report(output_dir, metric_rows, paired, args)
    summary_path = output_dir / "rolling_402_zeroshot_glm_summary.json"
    summary_payload = load_json(summary_path) or {}
    summary_payload["zero_shot_raw_response_examples"] = scorer.raw_response_examples
    write_json(summary_path, summary_payload)
    print(output_dir)


if __name__ == "__main__":
    main()
