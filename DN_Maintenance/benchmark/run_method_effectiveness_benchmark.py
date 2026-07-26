#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run a real paired benchmark for maintenance-scheduling method effectiveness."""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import hashlib
import io
import json
import math
import os
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

CURRENT_DIR = Path(__file__).resolve().parent
DN_DIR = CURRENT_DIR.parent
PROJECT_ROOT = DN_DIR.parent
REPORTS_ROOT = PROJECT_ROOT / "reports"

if str(DN_DIR) not in sys.path:
    sys.path.insert(0, str(DN_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from main_application import LLMForecastService
from task_definition import (
    BENCHMARK_MODE,
    DEFAULT_EVAL_WINDOW_DAYS,
    DEFAULT_PLANNING_START_DATE,
    SEARCH_STEP_SEMANTICS,
    TARGET_HORIZON_DAYS,
    build_task_definition_metadata,
    datetime_to_calendar_slot,
)
from task_env_yantian import GridMaintenanceEnvYantian, generate_yantian_maintenance_tasks
from utils.data_utils import filter_candidate_records, load_network_data, validate_candidate_action


METHODS = [
    "random_feasible",
    "priority_earliest_feasible",
    "rl_only_local_search",
    "hybrid_base",
    "hybrid_lora",
    "hybrid_lora_risk_aware",
    "hybrid_lora_prefilter",
]
LLM_METHODS = {"hybrid_base", "hybrid_lora", "hybrid_lora_risk_aware", "hybrid_lora_prefilter"}
PREFILTER_METHODS = {"hybrid_lora_prefilter"}
RISK_AWARE_METHODS = {"hybrid_lora_risk_aware"}
METRIC_DEFINITION_VERSION = "real_env_metrics_v1"
LOW_TASK_COVERAGE_THRESHOLD = 0.8
RUNTIME_TOO_LONG_SECONDS = 30.0
DEFAULT_402_SEEDS = [11, 23, 37, 59, 83]
DEFAULT_FEEDER_SEEDS = [101, 203, 307]
PROXY_TASK_BASE_COUNTS = {"n_nodes": 4, "n_lines": 8, "n_switches": 4}
PROXY_TASK_MAX_COUNTS = {"n_nodes": 12, "n_lines": 24, "n_switches": 12}
RAW_TASK_OVERSAMPLE = math.ceil(TARGET_HORIZON_DAYS / DEFAULT_EVAL_WINDOW_DAYS)
SEARCH_MUTATION_STEPS = 2
EVAL_PRIORITY_WEIGHT = {1: 1.0, 2: 0.6, 3: 0.25}
PREFILTER_KEEP_TOP_K = 4
PREFILTER_MIN_NON_SKIP = 2
PREFILTER_RESERVE_REJECTED = 1
PREFILTER_SAFE_VOLTAGE_MIN = 0.93
PREFILTER_SAFE_VOLTAGE_MAX = 1.05
RISK_AWARE_CLOSE_GAP = 0.12
RISK_AWARE_NON_CONVERGED_PENALTY = 0.12
RISK_AWARE_VOLTAGE_PENALTY_SCALE = 0.9
RISK_AWARE_SAFE_BONUS = 0.015
RISK_AWARE_SAFE_VOLTAGE_MIN = 0.97
RISK_AWARE_SAFE_VOLTAGE_MAX = 1.03
CRITIC_TOP_K = 3
LEGACY_CRITIC_CONFIDENCE_THRESHOLD = 0.62
LEGACY_CRITIC_VETO_CONFIDENCE_THRESHOLD = 0.78
CRITIC_V2_CONFIDENCE_THRESHOLD = 0.108
CRITIC_V2_VETO_CONFIDENCE_THRESHOLD = 0.88
CRITIC_PHYSICAL_RISK_THRESHOLD = 0.489
CRITIC_CONFLICT_ONLY_THRESHOLD = 0.70
CRITIC_V2_RISK_SPAN_THRESHOLD = 0.0006
CRITIC_V2_TOP_GAP_THRESHOLD = 0.065

_SCORER_POOL: Dict[str, "CandidateScorer"] = {}


@dataclass
class FeederSelection:
    category: str
    name: str
    data_dir: str
    reason: str
    stats: Dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run real paired benchmark for method effectiveness")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Benchmark output directory. Defaults to reports/method_effectiveness_benchmark_<timestamp>",
    )
    parser.add_argument(
        "--converted-root",
        default=str(PROJECT_ROOT / "data" / "converted_feeder_groups"),
        help="Root directory of converted feeder group bundles",
    )
    parser.add_argument(
        "--only-402",
        action="store_true",
        help="Restrict the benchmark to the fixed 402 system and skip feeder-group cases",
    )
    parser.add_argument(
        "--feeder-groups",
        nargs="*",
        default=None,
        help="Optional explicit feeder groups to benchmark instead of auto-selection",
    )
    parser.add_argument(
        "--search-mutation-steps",
        type=int,
        default=SEARCH_MUTATION_STEPS,
        help="Number of real local-search mutation evaluations for rl/hybrid methods",
    )
    parser.add_argument(
        "--seeds-402",
        nargs="*",
        type=int,
        default=DEFAULT_402_SEEDS,
        help="Optional override for 402 paired benchmark seeds",
    )
    parser.add_argument(
        "--seeds-feeders",
        nargs="*",
        type=int,
        default=DEFAULT_FEEDER_SEEDS,
        help="Optional override for feeder-group paired benchmark seeds",
    )
    parser.add_argument(
        "--methods",
        nargs="*",
        default=None,
        help="Optional explicit method list. Defaults to all built-in benchmark methods.",
    )
    parser.add_argument(
        "--lora-model-path",
        default="../LLM_GP_Project/checkpoints/contrastive_discriminator/best_model",
        help="Checkpoint path for LoRA-based critic methods.",
    )
    return parser.parse_args()


def canonical_json(data: Any) -> str:
    return json.dumps(_json_safe(data), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_of(data: Any) -> str:
    return hashlib.sha256(canonical_json(data).encode("utf-8")).hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(_json_safe(payload), f, ensure_ascii=False, indent=2)


def slugify(value: str) -> str:
    allowed = []
    for ch in value:
        if ch.isalnum() or ch in ("-", "_"):
            allowed.append(ch)
        elif ch in (" ", "/", "\\"):
            allowed.append("_")
    slug = "".join(allowed).strip("_")
    return slug or hashlib.sha1(value.encode("utf-8")).hexdigest()[:12]


def interval_overlap(start_a: int, dur_a: int, start_b: int, dur_b: int) -> bool:
    return start_a < start_b + dur_b and start_a + dur_a > start_b


@contextlib.contextmanager
def noisy_section():
    stdout_buffer = io.StringIO()
    stderr_buffer = io.StringIO()
    with contextlib.redirect_stdout(stdout_buffer), contextlib.redirect_stderr(stderr_buffer):
        yield


def infer_network_scale(net: Any, feeders: Sequence[Any]) -> Dict[str, int]:
    return {
        "bus_count": int(len(net.bus)),
        "line_count": int(len(net.line)),
        "switch_count": int(len(net.switch)),
        "feeder_count": int(len(feeders)),
    }


def estimate_proxy_task_counts(net: Any, feeders: Sequence[Any]) -> Dict[str, int]:
    bus_scale = max(len(net.bus) / 402.0, 0.25)
    line_scale = max(len(net.line) / 403.0, 0.25)
    feeder_scale = max(len(feeders) / 4.0, 0.25)
    return {
        "n_nodes": min(
            PROXY_TASK_MAX_COUNTS["n_nodes"],
            max(2, int(round(PROXY_TASK_BASE_COUNTS["n_nodes"] * math.sqrt(bus_scale)))),
        ),
        "n_lines": min(
            PROXY_TASK_MAX_COUNTS["n_lines"],
            max(4, int(round(PROXY_TASK_BASE_COUNTS["n_lines"] * math.sqrt(line_scale)))),
        ),
        "n_switches": min(
            PROXY_TASK_MAX_COUNTS["n_switches"],
            max(2, int(round(PROXY_TASK_BASE_COUNTS["n_switches"] * math.sqrt(feeder_scale)))),
        ),
    }


def normalize_task(task: Dict[str, Any]) -> Dict[str, Any]:
    normalized = copy.deepcopy(task)
    normalized.pop("created_at", None)
    return _json_safe(normalized)


def load_group_stats(group_dir: Path) -> Dict[str, Any]:
    summary_path = group_dir / "conversion_summary.json"
    loads_path = group_dir / "loads.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    loads = json.loads(loads_path.read_text(encoding="utf-8")) if loads_path.exists() else {}
    if isinstance(loads, list):
        total_mean_kw = float(sum(item.get("p_active_mean", 0.0) for item in loads if isinstance(item, dict)))
        total_peak_kw = float(sum(item.get("p_active_peak", 0.0) for item in loads if isinstance(item, dict)))
    elif isinstance(loads, dict):
        total_mean_kw = float(sum(float(value) for value in (loads.get("p_active_mean") or [])))
        total_peak_kw = float(sum(float(value) for value in (loads.get("p_active_peak") or [])))
    else:
        total_mean_kw = 0.0
        total_peak_kw = 0.0
    bus_count = int(summary.get("bus_count", 0))
    line_count = int(summary.get("line_count", 0))
    switch_count = int(summary.get("switch_count", 0))
    tie_link_count = int(summary.get("tie_link_count", 0))
    complexity = bus_count + line_count + switch_count + tie_link_count * 10
    return {
        "bus_count": bus_count,
        "line_count": line_count,
        "switch_count": switch_count,
        "feeder_count": int(summary.get("feeder_count", 0)),
        "tie_link_count": tie_link_count,
        "total_mean_kw": total_mean_kw,
        "total_peak_kw": total_peak_kw,
        "complexity": complexity,
    }


def auto_select_feeder_groups(converted_root: Path) -> List[FeederSelection]:
    groups = [path for path in converted_root.iterdir() if path.is_dir() and (path / "conversion_summary.json").exists()]
    stats_map = {group.name: load_group_stats(group) for group in groups}
    moderate_names = [name for name, stats in stats_map.items() if stats["bus_count"] <= 1000]
    moderate_names = moderate_names or list(stats_map.keys())
    chosen: Dict[str, FeederSelection] = {}

    def pick(category: str, candidates: Iterable[str], key_fn, reason_builder) -> None:
        available = [name for name in candidates if name not in {item.name for item in chosen.values()}]
        if not available:
            return
        best_name = sorted(available, key=lambda name: (key_fn(name), name))[0]
        chosen[category] = FeederSelection(
            category=category,
            name=best_name,
            data_dir=str(converted_root / best_name),
            reason=reason_builder(best_name, stats_map[best_name]),
            stats=stats_map[best_name],
        )

    pick(
        "light_load",
        stats_map.keys(),
        key_fn=lambda name: (stats_map[name]["total_mean_kw"], stats_map[name]["complexity"]),
        reason_builder=lambda name, stats: (
            f"{name} 在已转换馈线组中总平均有功负荷最低，适合作为轻载 proxy benchmark 代表。"
        ),
    )
    pick(
        "heavy_load",
        moderate_names,
        key_fn=lambda name: (-stats_map[name]["total_mean_kw"], -stats_map[name]["complexity"]),
        reason_builder=lambda name, stats: (
            f"{name} 在中大型但仍可控的馈线组里总平均有功负荷最高，用于重载代表。"
        ),
    )
    pick(
        "transfer_rich",
        moderate_names,
        key_fn=lambda name: (-stats_map[name]["tie_link_count"], -stats_map[name]["total_mean_kw"]),
        reason_builder=lambda name, stats: (
            f"{name} 的联络/转供关系最丰富之一（tie_link_count={stats['tie_link_count']}），用于转供丰富代表。"
        ),
    )
    pick(
        "transfer_tight",
        moderate_names,
        key_fn=lambda name: (stats_map[name]["tie_link_count"], stats_map[name]["total_mean_kw"]),
        reason_builder=lambda name, stats: (
            f"{name} 的联络关系较紧（tie_link_count={stats['tie_link_count']}），用于转供紧张代表。"
        ),
    )
    pick(
        "structural_complexity",
        moderate_names,
        key_fn=lambda name: (-stats_map[name]["complexity"], -stats_map[name]["line_count"]),
        reason_builder=lambda name, stats: (
            f"{name} 的结构复杂度较高（complexity={stats['complexity']}），用于复杂拓扑代表。"
        ),
    )

    ordered_categories = [
        "light_load",
        "heavy_load",
        "transfer_rich",
        "transfer_tight",
        "structural_complexity",
    ]
    return [chosen[category] for category in ordered_categories if category in chosen]


def explicit_select_feeder_groups(converted_root: Path, names: Sequence[str]) -> List[FeederSelection]:
    default_categories = [
        "light_load",
        "heavy_load",
        "transfer_rich",
        "transfer_tight",
        "structural_complexity",
    ]
    selected = []
    for index, name in enumerate(names, start=1):
        group_dir = converted_root / name
        stats = load_group_stats(group_dir)
        category = default_categories[index - 1] if index - 1 < len(default_categories) else f"custom_{index}"
        selected.append(
            FeederSelection(
                category=category,
                name=name,
                data_dir=str(group_dir),
                reason=f"显式指定的代表性馈线组: {name}，类别={category}",
                stats=stats,
            )
        )
    return selected


def select_feeder_groups(converted_root: Path, names: Optional[Sequence[str]]) -> List[FeederSelection]:
    return explicit_select_feeder_groups(converted_root, names) if names else auto_select_feeder_groups(converted_root)


def build_proxy_task_snapshot(
    data_dir: str,
    system_name: str,
    seed: int,
    eval_window_days: int,
    planning_horizon_days: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    with noisy_section():
        net, feeders, feeder_map, _, load_data = load_network_data(data_dir)
    if net is None:
        raise RuntimeError(f"{system_name} 网络数据加载失败: {data_dir}")

    proxy_counts = estimate_proxy_task_counts(net, feeders)
    target_proxy_tasks = sum(proxy_counts.values())
    raw_counts = {
        "n_nodes": proxy_counts["n_nodes"] * RAW_TASK_OVERSAMPLE,
        "n_lines": proxy_counts["n_lines"] * RAW_TASK_OVERSAMPLE,
        "n_switches": proxy_counts["n_switches"] * RAW_TASK_OVERSAMPLE,
    }

    filtered_tasks: List[Dict[str, Any]] = []
    attempt = 0
    while len(filtered_tasks) < target_proxy_tasks and attempt < 5:
        attempt_seed = seed * 100 + attempt
        random.seed(attempt_seed)
        np.random.seed(attempt_seed)
        with noisy_section():
            generated = generate_yantian_maintenance_tasks(
                net,
                feeders,
                feeder_map,
                n_nodes=raw_counts["n_nodes"],
                n_single_lines=raw_counts["n_lines"],
                n_single_switches=raw_counts["n_switches"],
                n_single_trafos=0,
                start_date=DEFAULT_PLANNING_START_DATE,
                planning_horizon_days=planning_horizon_days,
            )

        for task in generated:
            source_slot = datetime_to_calendar_slot(
                task.get("start_time"),
                planning_start_date=DEFAULT_PLANNING_START_DATE,
                eval_window_days=eval_window_days,
                clamp_to_window=False,
            )
            if source_slot < eval_window_days * 13:
                task_copy = copy.deepcopy(task)
                task_copy["proxy_source_slot"] = int(source_slot)
                filtered_tasks.append(task_copy)
        attempt += 1

    filtered_tasks = sorted(
        filtered_tasks,
        key=lambda task: (
            int(task.get("priority", 99)),
            int(task.get("proxy_source_slot", 0)),
            str(task.get("task_type")),
            int(task.get("task_id", 0)),
        ),
    )[:target_proxy_tasks]

    for new_id, task in enumerate(filtered_tasks, start=1):
        task["task_id"] = new_id
        task["status"] = "pending"

    random.seed(seed)
    np.random.seed(seed)
    with noisy_section():
        env = GridMaintenanceEnvYantian(
            data_dir=data_dir,
            initial_tasks=filtered_tasks,
            eval_window_days=eval_window_days,
            planning_horizon_days=planning_horizon_days,
            target_horizon_days=TARGET_HORIZON_DAYS,
        )
    snapshot = [normalize_task(task) for task in env.tasks_all]
    metadata = {
        "system_name": system_name,
        "data_dir": data_dir,
        "seed": seed,
        "proxy_task_counts": proxy_counts,
        "raw_generation_counts": raw_counts,
        "planned_task_count": len(snapshot),
        "network_scale": infer_network_scale(net, feeders),
        "planning_start_date": env.planning_start_date,
        "load_data": load_data,
    }
    return snapshot, metadata


def compute_global_low_load_slots(
    load_data: Dict[str, Any],
    eval_total_slots: int,
    top_k: int = 2,
) -> List[int]:
    profiles = load_data.get("p_active_profiles") or []
    totals: List[Tuple[int, float]] = []
    if profiles:
        for slot in range(eval_total_slots):
            total_load = 0.0
            for profile in profiles:
                if slot < len(profile):
                    total_load += float(profile[slot])
            totals.append((slot, total_load))
    else:
        totals = [(slot, float(slot)) for slot in range(eval_total_slots)]
    totals.sort(key=lambda item: (item[1], item[0]))
    return [slot for slot, _ in totals[:top_k]]


def select_transfer_indices(
    task: Dict[str, Any],
    max_options: int = 5,
    candidate_policy: str = "expanded",
) -> List[int]:
    total = len(task.get("transfer_options") or [])
    if total <= 0:
        return [0]
    if candidate_policy == "legacy":
        indices = [0]
        for idx in range(1, total):
            if idx not in indices:
                indices.append(idx)
            if len(indices) >= max_options:
                break
        return indices[:max_options]
    options = task.get("transfer_options") or []
    indices = [0]

    for idx in range(1, min(total, 3)):
        if idx not in indices:
            indices.append(idx)

    def _rank_best_index(field_name: str) -> Optional[int]:
        best_idx = None
        best_value = float("-inf")
        for idx, option in enumerate(options):
            if idx == 0:
                continue
            value = option.get(field_name)
            if value is None:
                if field_name == "transfer_feeder_count":
                    value = len(option.get("transfer_feeders") or [])
                elif field_name == "switch_op_count":
                    value = len(option.get("switch_ops") or [])
                else:
                    value = 0
            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                numeric_value = 0.0
            if numeric_value > best_value:
                best_value = numeric_value
                best_idx = idx
        return best_idx

    for preferred_idx in (
        _rank_best_index("transfer_feeder_count"),
        _rank_best_index("switch_op_count"),
    ):
        if preferred_idx is not None and preferred_idx not in indices:
            indices.append(preferred_idx)

    for idx in range(1, total):
        if idx not in indices:
            indices.append(idx)
        if len(indices) >= max_options:
            break
    return indices[:max_options]


def build_candidate_bundle(
    task_snapshot: List[Dict[str, Any]],
    data_dir: str,
    eval_window_days: int,
    planning_horizon_days: int,
    planning_start_date: str,
    candidate_policy: str = "expanded",
) -> Dict[str, Any]:
    with noisy_section():
        net, feeders, _, _, load_data = load_network_data(data_dir)
    if net is None:
        raise RuntimeError(f"候选集构建失败，无法加载网络数据: {data_dir}")
    eval_total_slots = eval_window_days * 13
    low_load_top_k = 4 if candidate_policy == "expanded" else 2
    low_load_slots = compute_global_low_load_slots(load_data or {}, eval_total_slots, top_k=low_load_top_k)

    candidates_by_task: Dict[str, List[Dict[str, Any]]] = {}
    slot_scores = {slot: float(len(low_load_slots) - rank) for rank, slot in enumerate(low_load_slots)}
    for task in task_snapshot:
        task_id = str(task["task_id"])
        anchor_slot = datetime_to_calendar_slot(
            task.get("start_time"),
            planning_start_date=planning_start_date,
            eval_window_days=eval_window_days,
            clamp_to_window=False,
        )
        anchor_clamped = max(0, min(anchor_slot, eval_total_slots - 1))
        if candidate_policy == "expanded":
            raw_start_slots = {
                anchor_clamped,
                max(0, anchor_clamped - 13),
                min(eval_total_slots - 1, anchor_clamped + 13),
                max(0, anchor_clamped - 26),
                min(eval_total_slots - 1, anchor_clamped + 26),
            }
            raw_start_slots.update(low_load_slots)
            start_slots = sorted(
                raw_start_slots,
                key=lambda slot: (
                    abs(int(slot) - anchor_clamped),
                    -float(slot_scores.get(int(slot), 0.0)),
                    int(slot),
                ),
            )[:8]
            transfer_indices = select_transfer_indices(task, max_options=5, candidate_policy="expanded")
        else:
            raw_start_slots = {
                anchor_clamped,
                max(0, anchor_clamped - 13),
                min(eval_total_slots - 1, anchor_clamped + 13),
            }
            raw_start_slots.update(low_load_slots)
            start_slots = sorted(raw_start_slots)
            transfer_indices = select_transfer_indices(task, max_options=3, candidate_policy="legacy")
        candidates: List[Dict[str, Any]] = []
        candidate_id = 0
        duration_h = int(task.get("duration_h", task.get("duration", 4)))
        for start_slot in start_slots:
            for transfer_idx in transfer_indices:
                candidate_id += 1
                candidates.append(
                    {
                        "candidate_id": f"T{task_id}_C{candidate_id}",
                        "task_id": int(task["task_id"]),
                        "start_slot": int(start_slot),
                        "duration_h": duration_h,
                        "transfer_idx": int(transfer_idx),
                        "is_skip": False,
                        "anchor_slot": int(anchor_slot),
                        "proxy_window_aligned": bool(anchor_slot < eval_total_slots),
                        "slot_load_score": float(slot_scores.get(start_slot, 0.0)),
                    }
                )
        candidate_id += 1
        candidates.append(
            {
                "candidate_id": f"T{task_id}_SKIP",
                "task_id": int(task["task_id"]),
                "start_slot": int(eval_total_slots + 13),
                "duration_h": duration_h,
                "transfer_idx": 0,
                "is_skip": True,
                "anchor_slot": int(anchor_slot),
                "proxy_window_aligned": bool(anchor_slot < eval_total_slots),
                "slot_load_score": 0.0,
            }
        )
        candidates_by_task[task_id] = candidates

    return {
        **build_task_definition_metadata(
            eval_window_days=eval_window_days,
            planning_horizon_days=planning_horizon_days,
        ),
        "planning_start_date": planning_start_date,
        "candidate_generation": {
            "source": "frozen_proxy_candidate_bundle",
            "candidate_policy": candidate_policy,
            "start_slot_policy": (
                "anchor_slot +/- 1 and 2 day plus four global low-load slots and skip candidate"
                if candidate_policy == "expanded"
                else "anchor_slot +/- 1 day plus two global low-load slots and skip candidate"
            ),
            "transfer_policy": (
                "default plus first two non-default options plus max-transfer-feeder and max-switch-op options"
                if candidate_policy == "expanded"
                else "default transfer plus first non-default transfer options"
            ),
        },
        "candidates_by_task": candidates_by_task,
    }


class CandidateScorer:
    def __init__(
        self,
        mode: str,
        load_data: Optional[Dict[str, Any]] = None,
        lora_model_path: str = "../LLM_GP_Project/checkpoints/contrastive_discriminator/best_model",
    ):
        self.mode = mode
        self.lora_model_path = lora_model_path
        self.llm_enabled = mode in LLM_METHODS
        self.prefilter_enabled = mode in PREFILTER_METHODS
        self.risk_aware_enabled = mode in RISK_AWARE_METHODS
        self.supports_physics_heads = False
        self.score_semantics = "disabled"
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
        self.service = None
        self.cache: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
        if mode == "hybrid_base":
            with noisy_section():
                self.service = LLMForecastService(use_lora_finetuned=False)
            if self.service is not None and hasattr(self.service, "set_load_data"):
                self.service.set_load_data(load_data)
            self.llm_backend_available = bool(getattr(self.service, "backend_available", False))
            self.supports_physics_heads = self.llm_backend_available
            self.score_semantics = "convergence_voltage_quality"
        elif mode in {"hybrid_lora", "hybrid_lora_risk_aware"}:
            with noisy_section():
                self.service = LLMForecastService(
                    use_lora_finetuned=True,
                    lora_model_path=lora_model_path,
                )
            if self.service is not None and hasattr(self.service, "set_load_data"):
                self.service.set_load_data(load_data)
            self.llm_backend_available = bool(getattr(self.service, "backend_available", False))
            if self.llm_backend_available and getattr(self.service, "lora_service", None) is not None:
                self.supports_physics_heads = bool(getattr(self.service.lora_service, "supports_physics_heads", True))
                self.score_semantics = getattr(
                    self.service.lora_service,
                    "model_metadata",
                    {},
                ).get("score_semantics", "convergence_voltage_quality")
        elif mode == "hybrid_lora_prefilter":
            with noisy_section():
                self.service = LLMForecastService(
                    use_lora_finetuned=True,
                    lora_model_path=lora_model_path,
                )
            if self.service is not None and hasattr(self.service, "set_load_data"):
                self.service.set_load_data(load_data)
            self.llm_backend_available = bool(getattr(self.service, "backend_available", False))
            if self.llm_backend_available and getattr(self.service, "lora_service", None) is not None:
                self.supports_physics_heads = bool(getattr(self.service.lora_service, "supports_physics_heads", True))
                self.score_semantics = getattr(
                    self.service.lora_service,
                    "model_metadata",
                    {},
                ).get("score_semantics", "convergence_voltage_quality")

    def _normalize_assessment(self, batch_result: Dict[str, Any]) -> Dict[str, Any]:
        converge_prob = float(batch_result.get("converge_prob", 0.5))
        voltage_risk = float(batch_result.get("predicted_voltage_risk", 0.3))
        overload_risk = float(batch_result.get("overload_risk", 0.4))
        context = batch_result.get("context") or {}
        structured = context.get("structured") or {}
        return {
            "raw_score": float(batch_result.get("raw_score", 0.0)),
            "converge_prob": converge_prob,
            "predicted_voltage": float(batch_result.get("predicted_voltage", 1.0)),
            "predicted_voltage_risk": voltage_risk,
            "overload_risk": overload_risk,
            "safety_score": float(batch_result.get("safety_score", 0.5)),
            "severe_risk": bool(batch_result.get("severe_risk", False)),
            "supports_physics_heads": bool(batch_result.get("supports_physics_heads", self.supports_physics_heads)),
            "critic_confidence": float(batch_result.get("critic_confidence", abs(float(batch_result.get("safety_score", 0.5)) - 0.5) * 2.0)),
            "calibrated_confidence": float(batch_result.get("calibrated_confidence", batch_result.get("critic_confidence", abs(float(batch_result.get("safety_score", 0.5)) - 0.5) * 2.0))),
            "critic_uncertainty": float(batch_result.get("critic_uncertainty", 1.0 - float(batch_result.get("critic_confidence", 0.0)))),
            "critic_reason_top1": str(batch_result.get("critic_reason_top1", "safety_score")),
            "critic_head_scores": dict(batch_result.get("critic_head_scores", {})),
            "progress_head_scores": dict(batch_result.get("progress_head_scores", {})),
            "critic_role": str(batch_result.get("critic_role", "calibrated_multihead_progress_critic")),
            "progress_score_semantics": str(batch_result.get("progress_score_semantics", "progress_critic_compatibility_v1")),
            "score_semantics": str(batch_result.get("score_semantics", self.score_semantics)),
            "physical_risk_max": float(batch_result.get("physical_risk_max", max(1.0 - converge_prob, voltage_risk, overload_risk))),
            "weighted_risk_contrib": dict(batch_result.get("weighted_risk_contrib", {})),
            "structured_summary": {
                "calendar_slot": int(structured.get("calendar_slot", context.get("calendar_slot", 0) or 0)),
                "affected_task_count": int(structured.get("affected_task_count", 0) or 0),
                "affected_important_load_count": int(structured.get("affected_important_load_count", 0) or 0),
                "local_min_voltage_proxy": float(structured.get("local_min_voltage_proxy", 1.0) or 1.0),
                "local_max_loading_proxy": float(structured.get("local_max_loading_proxy", 0.0) or 0.0),
                "partial_schedule_conflict_count": int(structured.get("partial_schedule_conflict_count", 0) or 0),
                "precheck_convergence_proxy": float(structured.get("precheck_convergence_proxy", 0.0) or 0.0),
                "validator_reject_reason": list(structured.get("validator_reject_reason") or []),
            },
        }

    def reset_counters(self) -> None:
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
        self.critic_reason_counts = Counter()
        self.critic_head_sums = Counter()
        self.critic_intervention_events = []

    def reset_for_case(self, load_data: Optional[Dict[str, Any]]) -> None:
        self.reset_counters()
        self.cache = {}
        if self.service is not None and hasattr(self.service, "set_load_data"):
            self.service.set_load_data(load_data)

    def score_candidates(
        self,
        task: Dict[str, Any],
        candidates: Sequence[Dict[str, Any]],
        total_slots: Optional[int] = None,
        scheduled_tasks: Optional[Sequence[Dict[str, Any]]] = None,
        overlap_intervals: Optional[Sequence[Tuple[int, int]]] = None,
        last_risk_summary: Optional[Dict[str, Any]] = None,
        planning_start_date: Optional[str] = None,
    ) -> Dict[str, Dict[str, Any]]:
        results: Dict[str, Dict[str, Any]] = {}
        missing_requests: List[Dict[str, Any]] = []
        missing_keys: List[Tuple[int, int, int]] = []
        missing_candidate_ids: List[str] = []

        for candidate in candidates:
            if candidate.get("is_skip", False):
                continue
            cache_key = (
                int(task["task_id"]),
                int(candidate.get("start_slot", 0)),
                int(candidate.get("transfer_idx", 0)),
            )
            if cache_key in self.cache:
                self.llm_cache_hits += 1
                results[candidate["candidate_id"]] = self.cache[cache_key]
                continue
            validator_ok, validator_reasons = validate_candidate_action(
                task=task,
                start_slot=int(candidate.get("start_slot", 0)),
                duration_h=int(candidate.get("duration_h", 0)),
                transfer_idx=int(candidate.get("transfer_idx", 0)),
                total_slots=total_slots,
                overlap_intervals=overlap_intervals,
            )
            missing_requests.append(
                {
                    "task": task,
                    "time_slot": int(candidate.get("start_slot", 0)),
                    "transfer_option": int(candidate.get("transfer_idx", 0)),
                    "scheduled_tasks": list(scheduled_tasks or []),
                    "overlap_intervals": list(overlap_intervals or []),
                    "last_risk_summary": last_risk_summary or {},
                    "planning_start_date": planning_start_date,
                    "validator_ok": validator_ok,
                    "validator_reasons": validator_reasons,
                }
            )
            missing_keys.append(cache_key)
            missing_candidate_ids.append(candidate["candidate_id"])

        if not missing_requests:
            return results

        if not self.service or not self.llm_backend_available:
            fallback = self._normalize_assessment({
                "converge_prob": 0.5,
                "predicted_voltage": 1.0,
                "predicted_voltage_risk": 0.3,
                "overload_risk": 0.4,
                "safety_score": 0.5,
                "severe_risk": False,
                "supports_physics_heads": False,
                "critic_confidence": 0.0,
                "critic_reason_top1": "fallback",
                "critic_head_scores": {},
                "score_semantics": self.score_semantics,
            })
            for cache_key, candidate_id in zip(missing_keys, missing_candidate_ids):
                self.cache[cache_key] = fallback
                results[candidate_id] = fallback
            return results

        self.llm_call_count += len(missing_requests)
        try:
            batch_results = self.service.assess_candidates(missing_requests)
            self.llm_batch_calls += 1
        except Exception:
            self.llm_fallback_count += len(missing_requests)
            batch_results = [
                self._normalize_assessment({
                    "converge_prob": 0.5,
                    "predicted_voltage": 1.0,
                    "predicted_voltage_risk": 0.3,
                    "overload_risk": 0.4,
                    "safety_score": 0.5,
                    "severe_risk": False,
                    "supports_physics_heads": False,
                    "critic_confidence": 0.0,
                    "critic_reason_top1": "fallback",
                    "critic_head_scores": {},
                    "score_semantics": self.score_semantics,
                })
                for _ in missing_requests
            ]

        for cache_key, candidate_id, batch_result in zip(missing_keys, missing_candidate_ids, batch_results):
            normalized = self._normalize_assessment(batch_result)
            self.cache[cache_key] = normalized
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
        cache_key = (int(task["task_id"]), int(start_slot), int(transfer_idx))
        if cache_key in self.cache:
            self.llm_cache_hits += 1
            return self.cache[cache_key]

        if not self.service or not self.llm_backend_available:
            result = self._normalize_assessment({
                "converge_prob": 0.5,
                "predicted_voltage": 1.0,
                "predicted_voltage_risk": 0.3,
                "overload_risk": 0.4,
                "safety_score": 0.5,
                "severe_risk": False,
                "supports_physics_heads": False,
                "critic_confidence": 0.0,
                "critic_reason_top1": "fallback",
                "critic_head_scores": {},
                "score_semantics": self.score_semantics,
            })
            self.cache[cache_key] = result
            return result

        self.llm_call_count += 1
        validator_ok, validator_reasons = validate_candidate_action(
            task=task,
            start_slot=int(start_slot),
            duration_h=int(duration_h),
            transfer_idx=int(transfer_idx),
            total_slots=total_slots,
            overlap_intervals=overlap_intervals,
        )
        try:
            result = self.service.assess_candidates(
                [{
                    "task": task,
                    "time_slot": int(start_slot),
                    "transfer_option": int(transfer_idx),
                    "scheduled_tasks": list(scheduled_tasks or []),
                    "overlap_intervals": list(overlap_intervals or []),
                    "last_risk_summary": last_risk_summary or {},
                    "planning_start_date": planning_start_date,
                    "validator_ok": validator_ok,
                    "validator_reasons": validator_reasons,
                }]
            )[0]
        except Exception:
            self.llm_fallback_count += 1
            result = self._normalize_assessment({
                "converge_prob": 0.5,
                "predicted_voltage": 1.0,
                "predicted_voltage_risk": 0.3,
                "overload_risk": 0.4,
                "safety_score": 0.5,
                "severe_risk": False,
                "supports_physics_heads": False,
                "critic_confidence": 0.0,
                "critic_reason_top1": "fallback",
                "critic_head_scores": {},
                "score_semantics": self.score_semantics,
            })
        else:
            result = self._normalize_assessment(result)
        self.cache[cache_key] = result
        return result


def score_task_candidates(
    task: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    eval_total_slots: int,
    selected_intervals: List[Tuple[int, int]],
    scheduled_tasks: Optional[List[Dict[str, Any]]],
    q_values: Dict[str, float],
    predictor: Optional[CandidateScorer],
    planning_start_date: Optional[str] = None,
    last_risk_summary: Optional[Dict[str, Any]] = None,
) -> List[Tuple[float, Dict[str, Any]]]:
    if predictor is not None and predictor.llm_enabled and predictor.llm_backend_available:
        predictor.score_candidates(
            task,
            candidates,
            total_slots=eval_total_slots,
            scheduled_tasks=scheduled_tasks,
            overlap_intervals=selected_intervals,
            last_risk_summary=last_risk_summary,
            planning_start_date=planning_start_date,
        )

    llm_in_base_score = predictor if predictor and not predictor.risk_aware_enabled else None
    scored_items = [
        {
            "score": local_candidate_score(
                task=task,
                candidate=candidate,
                eval_total_slots=eval_total_slots,
                selected_intervals=selected_intervals,
                scheduled_tasks=scheduled_tasks,
                q_values=q_values,
                predictor=llm_in_base_score,
                planning_start_date=planning_start_date,
                last_risk_summary=last_risk_summary,
            ),
            "candidate": candidate,
        }
        for candidate in candidates
    ]

    if predictor is not None and predictor.risk_aware_enabled and predictor.llm_backend_available:
        regular_items = [
            item for item in scored_items
            if not item["candidate"].get("is_skip", False)
        ]
        if regular_items:
            ranked_regular = sorted(
                regular_items,
                key=lambda item: (item["score"], item["candidate"]["candidate_id"]),
                reverse=True,
            )
            top_items = ranked_regular[:CRITIC_TOP_K]
            top_base_score = top_items[0]["score"]
            assessments_by_candidate: Dict[str, Dict[str, Any]] = {}
            v2_risk_scores: Dict[str, float] = {}
            v2_risk_span = 0.0
            v2_min_risk = 0.0
            v2_max_risk = 0.0
            v2_top_close_ids: set[str] = set()
            if predictor.score_semantics == "critic_v2_multitask":
                for item in top_items:
                    candidate = item["candidate"]
                    assessment = predictor.score_candidate(
                        task,
                        int(candidate.get("start_slot", 0)),
                        int(candidate.get("transfer_idx", 0)),
                        duration_h=int(candidate.get("duration_h", 0)),
                        total_slots=eval_total_slots,
                        scheduled_tasks=scheduled_tasks,
                        overlap_intervals=selected_intervals,
                        last_risk_summary=last_risk_summary,
                        planning_start_date=planning_start_date,
                    )
                    assessments_by_candidate[candidate["candidate_id"]] = assessment
                    contrib = assessment.get("weighted_risk_contrib") or {}
                    if contrib:
                        risk_score = float(sum(float(v) for v in contrib.values()))
                    else:
                        risk_score = (
                            0.44 * max(0.0, 1.0 - float(assessment.get("converge_prob", 0.5)))
                            + 0.24 * float(assessment.get("predicted_voltage_risk", 0.0))
                            + 0.24 * float(assessment.get("overload_risk", 0.0))
                            + 0.08 * float(assessment.get("schedule_conflict_risk", 0.0))
                        )
                    v2_risk_scores[candidate["candidate_id"]] = risk_score
                if v2_risk_scores:
                    v2_min_risk = min(v2_risk_scores.values())
                    v2_max_risk = max(v2_risk_scores.values())
                    v2_risk_span = float(v2_max_risk - v2_min_risk)
                    v2_top_close_ids = {
                        item["candidate"]["candidate_id"]
                        for item in top_items
                        if top_base_score - item["score"] <= CRITIC_V2_TOP_GAP_THRESHOLD
                    }
            for item in top_items:
                candidate = item["candidate"]
                predictor.critic_decisions += 1
                if top_base_score - item["score"] > RISK_AWARE_CLOSE_GAP:
                    continue
                assessment = assessments_by_candidate.get(candidate["candidate_id"])
                if assessment is None:
                    assessment = predictor.score_candidate(
                        task,
                        int(candidate.get("start_slot", 0)),
                        int(candidate.get("transfer_idx", 0)),
                        duration_h=int(candidate.get("duration_h", 0)),
                        total_slots=eval_total_slots,
                        scheduled_tasks=scheduled_tasks,
                        overlap_intervals=selected_intervals,
                        last_risk_summary=last_risk_summary,
                        planning_start_date=planning_start_date,
                    )
                confidence = float(assessment.get("critic_confidence", abs(float(assessment.get("safety_score", 0.5)) - 0.5) * 2.0))
                predictor.critic_confidence_sum += confidence
                reason = str(assessment.get("critic_reason_top1", "safety_score"))
                for head_key, value in dict(assessment.get("critic_head_scores", {})).items():
                    predictor.critic_head_sums[head_key] += float(value)
                predictor.critic_reason_counts[reason] += 1
                llm_adjustment = 0.0
                intervened = False
                if predictor.supports_physics_heads or assessment.get("supports_physics_heads", False):
                    if str(assessment.get("score_semantics", predictor.score_semantics)) == "critic_v2_multitask":
                        converge_prob = float(assessment.get("converge_prob", 0.5))
                        voltage_risk = float(assessment.get("predicted_voltage_risk", 0.0))
                        overload_risk = float(assessment.get("overload_risk", 0.0))
                        schedule_conflict_risk = float(assessment.get("schedule_conflict_risk", 0.0))
                        head_scores = dict(assessment.get("critic_head_scores", {}))
                        structured_summary = dict(assessment.get("structured_summary", {}))
                        local_max_loading_proxy = float(structured_summary.get("local_max_loading_proxy", 0.0))
                        overload_proxy_pressure = max(0.0, (local_max_loading_proxy - 105.0) / 35.0)
                        overload_head = float(head_scores.get("overload_risk", overload_risk))
                        physical_risk_max = float(
                            assessment.get(
                                "physical_risk_max",
                                max(1.0 - converge_prob, voltage_risk, overload_risk),
                            )
                        )
                        non_convergence_pressure = max(0.0, 0.515 - converge_prob)
                        voltage_pressure = max(0.0, voltage_risk - 0.475)
                        overload_pressure = max(0.0, overload_risk - 0.46)
                        schedule_pressure = max(0.0, schedule_conflict_risk - CRITIC_CONFLICT_ONLY_THRESHOLD)
                        candidate_risk = v2_risk_scores.get(candidate["candidate_id"], 0.0)
                        relative_risk_gap = max(0.0, candidate_risk - v2_min_risk)
                        safer_than_top = max(0.0, v2_max_risk - candidate_risk)
                        normalized_risk_gap = relative_risk_gap / max(v2_risk_span, 1e-6)
                        normalized_safety_gap = safer_than_top / max(v2_risk_span, 1e-6)
                        risk_pressure = (
                            1.10 * non_convergence_pressure
                            + 0.95 * voltage_pressure
                            + 1.00 * overload_pressure
                            + 0.10 * schedule_pressure
                        )
                        if (
                            confidence >= CRITIC_V2_CONFIDENCE_THRESHOLD
                            and candidate["candidate_id"] in v2_top_close_ids
                            and v2_risk_span >= CRITIC_V2_RISK_SPAN_THRESHOLD
                        ):
                            if (
                                relative_risk_gap >= CRITIC_V2_RISK_SPAN_THRESHOLD
                                and (
                                    physical_risk_max >= CRITIC_PHYSICAL_RISK_THRESHOLD
                                    or risk_pressure > 0.010
                                    or assessment.get("severe_risk", False)
                                )
                            ):
                                intervened = True
                                llm_adjustment -= confidence * (
                                    0.045
                                    + 0.025 * normalized_risk_gap
                                    + 0.14 * non_convergence_pressure
                                    + 0.10 * voltage_pressure
                                    + 0.12 * overload_pressure
                                    + 0.030 * overload_proxy_pressure
                                    + 0.020 * max(0.0, overload_head - 0.445)
                                    + 0.02 * schedule_pressure
                                )
                                if (
                                    assessment.get("severe_risk", False)
                                    and confidence >= CRITIC_V2_VETO_CONFIDENCE_THRESHOLD
                                    and physical_risk_max >= 0.78
                                ):
                                    llm_adjustment -= RISK_AWARE_NON_CONVERGED_PENALTY * (1.5 + 0.5 * confidence)
                                    predictor.critic_vetoes += 1
                            elif safer_than_top >= CRITIC_V2_RISK_SPAN_THRESHOLD:
                                intervened = True
                                llm_adjustment += confidence * (
                                    0.035
                                    + 0.020 * normalized_safety_gap
                                    + 0.010 * max(0.0, overload_proxy_pressure)
                                )
                    elif confidence >= LEGACY_CRITIC_CONFIDENCE_THRESHOLD:
                        intervened = True
                        llm_adjustment += 0.12 * float(assessment.get("safety_score", 0.5) - 0.5)
                        llm_adjustment -= float(assessment.get("predicted_voltage_risk", 0.0)) * 0.14
                        llm_adjustment -= float(assessment.get("overload_risk", 0.0)) * 0.16
                        llm_adjustment -= float(assessment.get("schedule_conflict_risk", 0.0)) * 0.06
                        if float(assessment.get("converge_prob", 0.5)) < 0.5:
                            llm_adjustment -= RISK_AWARE_NON_CONVERGED_PENALTY
                        if assessment.get("severe_risk", False) and confidence >= LEGACY_CRITIC_VETO_CONFIDENCE_THRESHOLD:
                            llm_adjustment -= RISK_AWARE_NON_CONVERGED_PENALTY * 2.2
                            predictor.critic_vetoes += 1
                else:
                    if confidence >= LEGACY_CRITIC_CONFIDENCE_THRESHOLD:
                        intervened = True
                        llm_adjustment += 0.08 * math.tanh(float(assessment.get("safety_score", 0.5)))
                if intervened:
                    predictor.critic_interventions += 1
                    predictor.critic_intervention_events.append(
                        {
                            "task_id": int(task.get("task_id", -1)),
                            "candidate_id": str(candidate.get("candidate_id", "")),
                            "candidate_start_slot": int(candidate.get("start_slot", -1)),
                            "candidate_transfer_idx": int(candidate.get("transfer_idx", 0)),
                            "base_score": float(item["score"]),
                            "llm_adjustment": float(llm_adjustment),
                            "final_score": float(item["score"] + llm_adjustment),
                            "confidence": float(confidence),
                            "reason": reason,
                            "score_semantics": str(assessment.get("score_semantics", predictor.score_semantics)),
                            "physical_risk_max": float(assessment.get("physical_risk_max", 0.0)),
                            "head_scores": dict(assessment.get("critic_head_scores", {})),
                            "weighted_risk_contrib": dict(assessment.get("weighted_risk_contrib", {})),
                            "structured_summary": dict(assessment.get("structured_summary", {})),
                            "risk_span": float(v2_risk_span),
                            "candidate_risk": float(v2_risk_scores.get(candidate["candidate_id"], 0.0)),
                            "top_base_gap": float(top_base_score - item["score"]),
                        }
                    )
                item["score"] += llm_adjustment

    scored = [(float(item["score"]), item["candidate"]) for item in scored_items]
    scored.sort(key=lambda item: (item[0], item[1]["candidate_id"]), reverse=True)
    return scored


def get_candidate_scorer(
    mode: str,
    load_data: Optional[Dict[str, Any]] = None,
    lora_model_path: str = "../LLM_GP_Project/checkpoints/contrastive_discriminator/best_model",
) -> Optional[CandidateScorer]:
    if mode not in LLM_METHODS:
        return None
    scorer_key = f"{mode}::{lora_model_path}"
    scorer = _SCORER_POOL.get(scorer_key)
    if scorer is None:
        scorer = CandidateScorer(mode, load_data=load_data, lora_model_path=lora_model_path)
        _SCORER_POOL[scorer_key] = scorer
    scorer.reset_for_case(load_data)
    return scorer


def prefilter_candidates(
    task: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    predictor: Optional[CandidateScorer],
    total_slots: Optional[int] = None,
    overlap_intervals: Optional[Sequence[Tuple[int, int]]] = None,
    planning_start_date: Optional[str] = None,
    last_risk_summary: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    overlap_intervals = list(overlap_intervals or [])
    static_kept, static_rejected = filter_candidate_records(
        task=task,
        candidates=candidates,
        total_slots=total_slots,
        overlap_intervals=overlap_intervals,
    )
    if predictor:
        predictor.static_candidate_evaluations += len(candidates)
        predictor.static_candidate_rejections += len(static_rejected)
    candidates = static_kept
    if not candidates:
        return []
    if not predictor or not predictor.prefilter_enabled or not predictor.llm_backend_available:
        return candidates

    skip_candidates = [candidate for candidate in candidates if candidate.get("is_skip", False)]
    regular_candidates = [candidate for candidate in candidates if not candidate.get("is_skip", False)]
    if len(regular_candidates) <= PREFILTER_MIN_NON_SKIP:
        return candidates
    predictor.score_candidates(
        task,
        regular_candidates,
        scheduled_tasks=[],
        overlap_intervals=overlap_intervals,
        last_risk_summary=last_risk_summary,
        planning_start_date=planning_start_date,
    )

    scored_candidates = []
    for candidate in regular_candidates:
        assessment = predictor.score_candidate(
            task,
            int(candidate.get("start_slot", 0)),
            int(candidate.get("transfer_idx", 0)),
            scheduled_tasks=[],
            overlap_intervals=overlap_intervals,
            last_risk_summary=last_risk_summary,
            planning_start_date=planning_start_date,
        )
        predictor.prefilter_candidate_evaluations += 1
        scored_candidates.append(
            {
                "candidate": candidate,
                "converged": bool(float(assessment.get("converge_prob", 0.5)) >= 0.5),
                "predicted_voltage": float(assessment.get("predicted_voltage", 1.0)),
                "combined_score": float(assessment.get("safety_score", 0.5)),
                "overload_risk": float(assessment.get("overload_risk", 0.0)),
                "severe_risk": bool(assessment.get("severe_risk", False)),
            }
        )

    safe_candidates = [
        item
        for item in scored_candidates
        if item["converged"]
        and not item["severe_risk"]
        and item["overload_risk"] < 0.85
        and PREFILTER_SAFE_VOLTAGE_MIN <= item["predicted_voltage"] <= PREFILTER_SAFE_VOLTAGE_MAX
    ]
    ranked_all = sorted(
        scored_candidates,
        key=lambda item: (
            item["converged"],
            item["combined_score"],
            -abs(item["predicted_voltage"] - 1.0),
            item["candidate"]["candidate_id"],
        ),
        reverse=True,
    )

    if len(safe_candidates) >= PREFILTER_MIN_NON_SKIP:
        ranked_safe = sorted(
            safe_candidates,
            key=lambda item: (
                item["combined_score"],
                -abs(item["predicted_voltage"] - 1.0),
                item["candidate"]["candidate_id"],
            ),
            reverse=True,
        )
        retained = list(ranked_safe)
        kept_safe_ids = {item["candidate"]["candidate_id"] for item in ranked_safe}
        rejected_ids = {
            item["candidate"]["candidate_id"]
            for item in scored_candidates
            if item["candidate"]["candidate_id"] not in kept_safe_ids
        }
        reserve = [
            item for item in ranked_all
            if item["candidate"]["candidate_id"] in rejected_ids
        ][:PREFILTER_RESERVE_REJECTED]
        retained.extend(reserve)
    else:
        retained = ranked_all[:PREFILTER_KEEP_TOP_K]

    kept_candidates = [item["candidate"] for item in retained]
    predictor.prefilter_candidate_rejections += max(len(regular_candidates) - len(kept_candidates), 0)
    return kept_candidates + skip_candidates


def task_sort_key(task: Dict[str, Any]) -> Tuple[int, int, int]:
    return (
        int(task.get("priority", 99)),
        int(task.get("proxy_source_slot", 0)),
        int(task.get("task_id", 0)),
    )


def summarize_candidate(
    task: Dict[str, Any],
    candidate: Dict[str, Any],
    eval_total_slots: int,
) -> Dict[str, Any]:
    scheduled = not candidate.get("is_skip", False) and candidate.get("start_slot", 0) < eval_total_slots
    return {
        "task_id": int(task["task_id"]),
        "task_type": task.get("task_type"),
        "priority": int(task.get("priority", 0)),
        "region_id": int(task.get("region_id", -1)),
        "candidate_id": candidate["candidate_id"],
        "start_slot": int(candidate["start_slot"]),
        "duration_h": int(candidate["duration_h"]),
        "transfer_idx": int(candidate["transfer_idx"]),
        "is_skip": bool(candidate.get("is_skip", False)),
        "scheduled": bool(scheduled),
    }


def conflict_count(
    selected_intervals: List[Tuple[int, int]],
    candidate: Dict[str, Any],
) -> int:
    if candidate.get("is_skip"):
        return 0
    start = int(candidate["start_slot"])
    duration = int(candidate["duration_h"])
    return sum(1 for other_start, other_duration in selected_intervals if interval_overlap(start, duration, other_start, other_duration))


def local_candidate_score(
    task: Dict[str, Any],
    candidate: Dict[str, Any],
    eval_total_slots: int,
    selected_intervals: List[Tuple[int, int]],
    scheduled_tasks: Optional[List[Dict[str, Any]]],
    q_values: Dict[str, float],
    predictor: Optional[CandidateScorer],
    planning_start_date: Optional[str] = None,
    last_risk_summary: Optional[Dict[str, Any]] = None,
) -> float:
    priority = int(task.get("priority", 3))
    if candidate.get("is_skip", False):
        return -0.8 - EVAL_PRIORITY_WEIGHT.get(priority, 0.0)
    start_slot = int(candidate["start_slot"])
    anchor_slot = int(candidate.get("anchor_slot", start_slot))
    distance_days = abs(start_slot - min(anchor_slot, eval_total_slots - 1)) / 13.0
    earliness = 1.0 - (start_slot / max(eval_total_slots - 1, 1))
    overlap_penalty = float(conflict_count(selected_intervals, candidate))
    transfer_bonus = 0.08 if int(candidate.get("transfer_idx", 0)) > 0 else 0.0
    load_score = float(candidate.get("slot_load_score", 0.0)) * 0.12
    q_bonus = float(q_values.get(candidate["candidate_id"], 0.0))
    score = (
        EVAL_PRIORITY_WEIGHT.get(priority, 0.0)
        + 0.35 * earliness
        - 0.18 * distance_days
        - 0.6 * overlap_penalty
        + transfer_bonus
        + load_score
        + q_bonus
    )
    if predictor is not None and predictor.llm_enabled and predictor.llm_backend_available:
        assessment = predictor.score_candidate(
            task,
            start_slot,
            int(candidate.get("transfer_idx", 0)),
            duration_h=int(candidate.get("duration_h", 0)),
            total_slots=eval_total_slots,
            scheduled_tasks=scheduled_tasks,
            overlap_intervals=selected_intervals,
            last_risk_summary=last_risk_summary,
            planning_start_date=planning_start_date,
        )
        if predictor.supports_physics_heads or assessment.get("supports_physics_heads", False):
            score += 0.18 * float(assessment.get("safety_score", 0.5) - 0.5)
            score += 0.06 if float(assessment.get("converge_prob", 0.5)) >= 0.5 else -0.16
            score -= 0.10 * float(assessment.get("predicted_voltage_risk", 0.0))
            score -= 0.14 * float(assessment.get("overload_risk", 0.0))
            if assessment.get("severe_risk", False):
                score -= 0.25
        else:
            score += 0.08 * math.tanh(float(assessment.get("safety_score", 0.5)))
    return score


def construct_priority_plan(
    task_snapshot: List[Dict[str, Any]],
    candidate_bundle: Dict[str, Any],
    eval_total_slots: int,
) -> Dict[int, Dict[str, Any]]:
    selected_intervals: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    plan: Dict[int, Dict[str, Any]] = {}
    for task in sorted(task_snapshot, key=task_sort_key):
        region_id = int(task.get("region_id", -1))
        candidates = sorted(
            candidate_bundle["candidates_by_task"][str(task["task_id"])],
            key=lambda candidate: (
                bool(candidate.get("is_skip", False)),
                int(candidate.get("start_slot", eval_total_slots + 1)),
                int(candidate.get("transfer_idx", 0)),
                str(candidate["candidate_id"]),
            ),
        )
        chosen = None
        for candidate in candidates:
            if candidate.get("is_skip", False):
                if chosen is None:
                    chosen = candidate
                continue
            if conflict_count(selected_intervals[region_id], candidate) == 0:
                chosen = candidate
                break
        chosen = chosen or candidates[-1]
        plan[int(task["task_id"])] = chosen
        if not chosen.get("is_skip", False) and chosen.get("start_slot", 0) < eval_total_slots:
            selected_intervals[region_id].append((int(chosen["start_slot"]), int(chosen["duration_h"])))
    return plan


def construct_random_plan(
    task_snapshot: List[Dict[str, Any]],
    candidate_bundle: Dict[str, Any],
    eval_total_slots: int,
    rng: random.Random,
) -> Dict[int, Dict[str, Any]]:
    selected_intervals: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    plan: Dict[int, Dict[str, Any]] = {}
    for task in sorted(task_snapshot, key=task_sort_key):
        region_id = int(task.get("region_id", -1))
        candidates = list(candidate_bundle["candidates_by_task"][str(task["task_id"])])
        feasible = [candidate for candidate in candidates if candidate.get("is_skip", False) or conflict_count(selected_intervals[region_id], candidate) == 0]
        chosen = rng.choice(feasible if feasible else candidates)
        plan[int(task["task_id"])] = chosen
        if not chosen.get("is_skip", False) and chosen.get("start_slot", 0) < eval_total_slots:
            selected_intervals[region_id].append((int(chosen["start_slot"]), int(chosen["duration_h"])))
    return plan


def choose_anchor_candidate(candidates: List[Dict[str, Any]], eval_total_slots: int) -> Dict[str, Any]:
    anchor = int(candidates[0].get("anchor_slot", 0)) if candidates else 0
    anchor_clamped = max(0, min(anchor, eval_total_slots - 1))
    non_skip = [candidate for candidate in candidates if not candidate.get("is_skip", False)]
    return sorted(
        non_skip or candidates,
        key=lambda candidate: (
            abs(int(candidate.get("start_slot", eval_total_slots + 13)) - anchor_clamped),
            int(candidate.get("transfer_idx", 999)),
            int(candidate.get("start_slot", eval_total_slots + 13)),
            str(candidate.get("candidate_id", "")),
        ),
    )[0]


def construct_anchor_plan(
    task_snapshot: List[Dict[str, Any]],
    candidate_bundle: Dict[str, Any],
    eval_total_slots: int,
) -> Dict[int, Dict[str, Any]]:
    plan: Dict[int, Dict[str, Any]] = {}
    for task in sorted(task_snapshot, key=task_sort_key):
        task_id = int(task["task_id"])
        plan[task_id] = choose_anchor_candidate(
            list(candidate_bundle["candidates_by_task"][str(task_id)]),
            eval_total_slots,
        )
    return plan


def build_scheduled_task_context(
    task_snapshot: List[Dict[str, Any]],
    plan: Dict[int, Dict[str, Any]],
    eval_total_slots: int,
    exclude_task_id: Optional[int] = None,
) -> List[Dict[str, Any]]:
    task_by_id = {int(task["task_id"]): task for task in task_snapshot}
    scheduled: List[Dict[str, Any]] = []
    for task_id, selected in plan.items():
        task_id = int(task_id)
        if exclude_task_id is not None and task_id == int(exclude_task_id):
            continue
        if selected.get("is_skip", False) or int(selected.get("start_slot", 0)) >= eval_total_slots:
            continue
        task = task_by_id.get(task_id, {})
        scheduled.append(
            {
                "task_id": task_id,
                "start_slot": int(selected.get("start_slot", -1)),
                "duration_h": int(selected.get("duration_h", task.get("duration_h", task.get("duration", 0)))),
                "feeder_id": task.get("feeder_id"),
                "region_id": task.get("region_id"),
                "priority": task.get("priority"),
            }
        )
    return scheduled


def construct_scored_plan(
    task_snapshot: List[Dict[str, Any]],
    candidate_bundle: Dict[str, Any],
    eval_total_slots: int,
    q_table: Dict[int, Dict[str, float]],
    predictor: Optional[CandidateScorer],
    rng: random.Random,
    exploration_rate: float = 0.18,
) -> Dict[int, Dict[str, Any]]:
    selected_intervals: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    plan: Dict[int, Dict[str, Any]] = {}
    for task in sorted(task_snapshot, key=task_sort_key):
        task_id = int(task["task_id"])
        region_id = int(task.get("region_id", -1))
        q_values = q_table.setdefault(task_id, {})
        candidates = prefilter_candidates(
            task=task,
            candidates=list(candidate_bundle["candidates_by_task"][str(task_id)]),
            predictor=predictor,
            total_slots=eval_total_slots,
            overlap_intervals=selected_intervals[region_id],
            planning_start_date=candidate_bundle.get("planning_start_date"),
        )
        if not candidates:
            candidates = [candidate for candidate in candidate_bundle["candidates_by_task"][str(task_id)] if candidate.get("is_skip", False)]
        scored = score_task_candidates(
            task=task,
            candidates=candidates,
            eval_total_slots=eval_total_slots,
            selected_intervals=selected_intervals[region_id],
            scheduled_tasks=build_scheduled_task_context(task_snapshot, plan, eval_total_slots, exclude_task_id=task_id),
            q_values=q_values,
            predictor=predictor,
            planning_start_date=candidate_bundle.get("planning_start_date"),
        )
        if rng.random() < exploration_rate and len(scored) > 1:
            top_count = min(3, len(scored))
            chosen = rng.choice([candidate for _, candidate in scored[:top_count]])
        else:
            chosen = scored[0][1]
        plan[task_id] = chosen
        if not chosen.get("is_skip", False) and chosen.get("start_slot", 0) < eval_total_slots:
            selected_intervals[region_id].append((int(chosen["start_slot"]), int(chosen["duration_h"])))
    return plan


def plan_signature(task_snapshot: List[Dict[str, Any]], plan: Dict[int, Dict[str, Any]]) -> Tuple[str, ...]:
    ordered_task_ids = [int(task["task_id"]) for task in sorted(task_snapshot, key=lambda task: int(task["task_id"]))]
    return tuple(plan[task_id]["candidate_id"] for task_id in ordered_task_ids)


def build_actions_from_plan(env: GridMaintenanceEnvYantian, plan: Dict[int, Dict[str, Any]]) -> List[List[Tuple[int, int, int]]]:
    actions: List[List[Tuple[int, int, int]]] = []
    for agent_id in range(env.agent_num):
        region_tasks = [task for task in env.tasks if task.get("region_id") == agent_id]
        agent_actions: List[Tuple[int, int, int]] = []
        for task in region_tasks:
            selected = plan[int(task["task_id"])]
            agent_actions.append(
                (
                    int(selected["start_slot"]),
                    int(selected["duration_h"]),
                    int(selected["transfer_idx"]),
                )
            )
        actions.append(agent_actions)
    return actions


def evaluate_plan(
    data_dir: str,
    task_snapshot: List[Dict[str, Any]],
    plan: Dict[int, Dict[str, Any]],
    eval_window_days: int,
    planning_horizon_days: int,
    plan_cache: Dict[Tuple[str, ...], Dict[str, Any]],
) -> Dict[str, Any]:
    signature = plan_signature(task_snapshot, plan)
    if signature in plan_cache:
        return copy.deepcopy(plan_cache[signature])

    with noisy_section():
        env = GridMaintenanceEnvYantian(
            data_dir=data_dir,
            initial_tasks=copy.deepcopy(task_snapshot),
            eval_window_days=eval_window_days,
            planning_horizon_days=planning_horizon_days,
            target_horizon_days=TARGET_HORIZON_DAYS,
        )
        actions = build_actions_from_plan(env, plan)
        reward, _, info = env.step(actions)

    result = {
        "reward": float(reward),
        "info": _json_safe(info),
        "reward_summary": _json_safe(env.last_reward_summary),
        "test_results": _json_safe(env.last_test_results),
        "env_tasks": [normalize_task(task) for task in env.tasks],
    }
    plan_cache[signature] = copy.deepcopy(result)
    return result


def update_q_table(
    q_table: Dict[int, Dict[str, float]],
    plan: Dict[int, Dict[str, Any]],
    reward: float,
    learning_rate: float = 0.1,
) -> None:
    normalized_reward = reward / 10.0
    for task_id, candidate in plan.items():
        state = q_table.setdefault(int(task_id), {})
        old_value = float(state.get(candidate["candidate_id"], 0.0))
        state[candidate["candidate_id"]] = old_value + learning_rate * (normalized_reward - old_value)


def mutate_plan(
    current_plan: Dict[int, Dict[str, Any]],
    task_snapshot: List[Dict[str, Any]],
    candidate_bundle: Dict[str, Any],
    eval_total_slots: int,
    q_table: Dict[int, Dict[str, float]],
    predictor: Optional[CandidateScorer],
    rng: random.Random,
) -> Dict[int, Dict[str, Any]]:
    mutated = copy.deepcopy(current_plan)
    target_task = rng.choice(sorted(task_snapshot, key=task_sort_key))
    task_id = int(target_task["task_id"])
    current_candidate_id = mutated[task_id]["candidate_id"]
    alternatives = [
        candidate
        for candidate in prefilter_candidates(
            task=target_task,
            candidates=list(candidate_bundle["candidates_by_task"][str(task_id)]),
            predictor=predictor,
            total_slots=eval_total_slots,
            planning_start_date=candidate_bundle.get("planning_start_date"),
        )
        if candidate["candidate_id"] != current_candidate_id
    ]
    if not alternatives:
        return mutated
    region_intervals: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for task in task_snapshot:
        other_task_id = int(task["task_id"])
        if other_task_id == task_id:
            continue
        selected = mutated[other_task_id]
        if not selected.get("is_skip", False) and selected.get("start_slot", 0) < eval_total_slots:
            region_intervals[int(task.get("region_id", -1))].append(
                (int(selected["start_slot"]), int(selected["duration_h"]))
            )
    scored = [
        item
        for item in score_task_candidates(
            task=target_task,
            candidates=alternatives,
            eval_total_slots=eval_total_slots,
            selected_intervals=region_intervals[int(target_task.get("region_id", -1))],
            scheduled_tasks=build_scheduled_task_context(task_snapshot, mutated, eval_total_slots, exclude_task_id=task_id),
            q_values=q_table.setdefault(task_id, {}),
            predictor=predictor,
            planning_start_date=candidate_bundle.get("planning_start_date"),
        )
    ]
    top_count = min(3, len(scored))
    mutated[task_id] = rng.choice([candidate for _, candidate in scored[:top_count]])
    return mutated


def extract_run_metrics(
    task_snapshot: List[Dict[str, Any]],
    plan: Dict[int, Dict[str, Any]],
    eval_result: Dict[str, Any],
    runtime_seconds: float,
    predictor: Optional[CandidateScorer],
) -> Dict[str, Any]:
    reward_summary = eval_result.get("reward_summary", {})
    test_results = eval_result.get("test_results", [])
    successful = int(reward_summary.get("successful_slots", 0))
    total_slots = int(reward_summary.get("total_slots", len(test_results) or 1))
    valid_results = [item for item in test_results if item.get("power_flow_success")]
    avg_loading_values = []
    for item in valid_results:
        try:
            avg_loading_value = float(item.get("avg_loading", 0.0))
        except (TypeError, ValueError):
            continue
        if math.isfinite(avg_loading_value):
            avg_loading_values.append(avg_loading_value)
    avg_loading = float(statistics.mean(avg_loading_values)) if avg_loading_values else 0.0
    planned_task_count = len(task_snapshot)
    scheduled_assignments = [
        candidate
        for candidate in plan.values()
        if not candidate.get("is_skip", False) and int(candidate.get("start_slot", 0)) < total_slots
    ]
    scheduled_task_count = len(scheduled_assignments)
    transfer_nondefault_ratio = (
        float(sum(1 for candidate in scheduled_assignments if int(candidate.get("transfer_idx", 0)) > 0)) / scheduled_task_count
        if scheduled_task_count
        else 0.0
    )
    llm_enabled = bool(predictor and predictor.llm_enabled)
    llm_call_count = int(predictor.llm_call_count) if predictor else 0
    llm_fallback_count = int(predictor.llm_fallback_count) if predictor else 0
    llm_cache_hits = int(predictor.llm_cache_hits) if predictor else 0
    llm_batch_calls = int(predictor.llm_batch_calls) if predictor else 0
    llm_backend_available = bool(predictor.llm_backend_available) if predictor else False
    static_candidate_evaluations = int(predictor.static_candidate_evaluations) if predictor else 0
    static_candidate_rejections = int(predictor.static_candidate_rejections) if predictor else 0
    prefilter_candidate_evaluations = int(predictor.prefilter_candidate_evaluations) if predictor else 0
    prefilter_candidate_rejections = int(predictor.prefilter_candidate_rejections) if predictor else 0
    critic_decisions = int(predictor.critic_decisions) if predictor else 0
    critic_interventions = int(predictor.critic_interventions) if predictor else 0
    critic_vetoes = int(predictor.critic_vetoes) if predictor else 0
    critic_reason_top1 = predictor.critic_reason_counts.most_common(1)[0][0] if predictor and predictor.critic_reason_counts else ""
    critic_head_scores = (
        {
            key: float(value / max(critic_decisions, 1))
            for key, value in predictor.critic_head_sums.items()
        }
        if predictor and predictor.critic_head_sums
        else {}
    )
    critic_reason_histogram = (
        {key: int(value) for key, value in predictor.critic_reason_counts.items()}
        if predictor and predictor.critic_reason_counts
        else {}
    )
    critic_intervention_examples = (
        sorted(
            predictor.critic_intervention_events,
            key=lambda item: abs(float(item.get("llm_adjustment", 0.0))),
            reverse=True,
        )[:8]
        if predictor and predictor.critic_intervention_events
        else []
    )
    task_completion_ratio = float(scheduled_task_count / planned_task_count) if planned_task_count else 0.0
    metrics = {
        "total_reward": float(eval_result.get("reward", reward_summary.get("total_reward", 0.0))),
        "legacy_total_reward": float(
            reward_summary.get("legacy_total_reward", eval_result.get("reward", reward_summary.get("total_reward", 0.0)))
        ),
        "safety_v2_reward": float(
            reward_summary.get("safety_v2_reward", eval_result.get("reward", reward_summary.get("total_reward", 0.0)))
        ),
        "reward_mode": str(reward_summary.get("reward_mode", os.getenv("DN_REWARD_MODE", "legacy"))),
        "power_flow_success_rate": float(successful / total_slots) if total_slots else 0.0,
        "convergence_flag": bool(successful == total_slots and total_slots > 0),
        "convergence_ratio": float(successful / total_slots) if total_slots else 0.0,
        "avg_voltage_deviation": float(reward_summary.get("avg_voltage_deviation", 0.0)),
        "important_voltage_deviation": float(reward_summary.get("avg_important_voltage_deviation", 0.0)),
        "voltage_violations": int(reward_summary.get("total_voltage_violations", 0)),
        "voltage_observation_count": int(reward_summary.get("voltage_observation_count", 0)),
        "voltage_violation_rate": float(reward_summary.get("voltage_violation_rate", 0.0)),
        "voltage_severity": float(reward_summary.get("voltage_severity", 0.0)),
        "line_overloads": int(reward_summary.get("total_line_overloads", 0)),
        "line_observation_count": int(reward_summary.get("line_observation_count", 0)),
        "line_overload_rate": float(reward_summary.get("line_overload_rate", 0.0)),
        "overload_severity": float(reward_summary.get("overload_severity", 0.0)),
        "max_loading_excess": float(reward_summary.get("max_loading_excess", 0.0)),
        "max_line_loading": float(reward_summary.get("max_line_loading", 0.0)),
        "avg_loading": avg_loading,
        "planned_task_count": int(planned_task_count),
        "scheduled_task_count": int(scheduled_task_count),
        "task_completion_ratio": task_completion_ratio,
        "reward_task_completion_ratio": float(reward_summary.get("task_completion_ratio", task_completion_ratio)),
        "priority_completion_ratio": float(reward_summary.get("priority_completion_ratio", task_completion_ratio)),
        "transfer_cost": float(reward_summary.get("transfer_cost", transfer_nondefault_ratio)),
        "runtime_seconds": float(runtime_seconds),
        "llm_enabled": llm_enabled,
        "llm_call_count": llm_call_count,
        "llm_fallback_count": llm_fallback_count,
        "llm_cache_hits": llm_cache_hits,
        "llm_batch_calls": llm_batch_calls,
        "llm_backend_available": llm_backend_available,
        "llm_supports_physics_heads": bool(predictor.supports_physics_heads) if predictor else False,
        "llm_score_semantics": predictor.score_semantics if predictor else "disabled",
        "risk_aware_enabled": bool(predictor.risk_aware_enabled) if predictor else False,
        "static_candidate_evaluations": static_candidate_evaluations,
        "static_candidate_rejections": static_candidate_rejections,
        "prefilter_enabled": bool(predictor.prefilter_enabled) if predictor else False,
        "prefilter_candidate_evaluations": prefilter_candidate_evaluations,
        "prefilter_candidate_rejections": prefilter_candidate_rejections,
        "critic_decisions": critic_decisions,
        "critic_interventions": critic_interventions,
        "critic_vetoes": critic_vetoes,
        "critic_intervention_rate": float(critic_interventions / critic_decisions) if critic_decisions else 0.0,
        "critic_veto_rate": float(critic_vetoes / critic_decisions) if critic_decisions else 0.0,
        "critic_confidence": float(predictor.critic_confidence_sum / critic_decisions) if predictor and critic_decisions else 0.0,
        "critic_reason_top1": critic_reason_top1,
        "critic_head_scores": critic_head_scores,
        "critic_reason_histogram": critic_reason_histogram,
        "critic_intervention_examples": critic_intervention_examples,
        "transfer_nondefault_ratio": transfer_nondefault_ratio,
        "successful_slots": successful,
        "total_slots": total_slots,
    }
    metrics["failure_buckets"] = {
        "non_convergence": not metrics["convergence_flag"],
        "voltage_violation": metrics["voltage_violations"] > 0,
        "line_overload": metrics["line_overloads"] > 0,
        "low_task_coverage": metrics["task_completion_ratio"] < LOW_TASK_COVERAGE_THRESHOLD,
        "runtime_too_long": metrics["runtime_seconds"] > RUNTIME_TOO_LONG_SECONDS,
        "llm_unavailable_or_fallback": bool(
            metrics["llm_enabled"] and (not metrics["llm_backend_available"] or metrics["llm_fallback_count"] > 0)
        ),
    }
    return metrics


def compare_metric_rows(left: Dict[str, Any], right: Dict[str, Any]) -> int:
    acceptance_mode = os.getenv("DN_ACCEPTANCE_MODE", "convergence_first").strip().lower()
    if acceptance_mode in {"legacy", "legacy_reward_first", "reward_first"}:
        keys = [
            ("total_reward", "higher"),
            ("task_completion_ratio", "higher"),
            ("power_flow_success_rate", "higher"),
            ("voltage_violations", "lower"),
            ("line_overloads", "lower"),
            ("max_line_loading", "lower"),
        ]
    elif acceptance_mode in {"overload_first", "loading_first", "safety_first_v1"}:
        keys = [
            ("line_overloads", "lower"),
            ("max_line_loading", "lower"),
            ("power_flow_success_rate", "higher"),
            ("voltage_violations", "lower"),
            ("task_completion_ratio", "higher"),
            ("total_reward", "higher"),
        ]
    else:
        keys = [
            ("power_flow_success_rate", "higher"),
            ("line_overloads", "lower"),
            ("max_line_loading", "lower"),
            ("voltage_violations", "lower"),
            ("task_completion_ratio", "higher"),
            ("total_reward", "higher"),
        ]
    for key, direction in keys:
        left_value = float(left.get(key, 0.0))
        right_value = float(right.get(key, 0.0))
        if abs(left_value - right_value) < 1e-9:
            continue
        if direction == "higher":
            return 1 if left_value > right_value else -1
        return 1 if left_value < right_value else -1
    return 0


def acceptance_row_from_eval(eval_result: Dict[str, Any]) -> Dict[str, Any]:
    reward_summary = eval_result.get("reward_summary", {})
    return {
        "total_reward": eval_result.get("reward", reward_summary.get("total_reward", 0.0)),
        "task_completion_ratio": reward_summary.get("task_completion_ratio", 0.0),
        "power_flow_success_rate": reward_summary.get("successful_slots", 0)
        / max(reward_summary.get("total_slots", 1), 1),
        "voltage_violations": reward_summary.get("total_voltage_violations", 0),
        "line_overloads": reward_summary.get("total_line_overloads", 0),
        "max_line_loading": reward_summary.get("max_line_loading", 0.0),
    }


def run_case_method(
    case_info: Dict[str, Any],
    method_name: str,
    search_mutation_steps: int,
    lora_model_path: str,
) -> Dict[str, Any]:
    data_dir = case_info["data_dir"]
    task_snapshot = case_info["task_snapshot"]
    candidate_bundle = case_info["candidate_bundle"]
    eval_window_days = int(case_info["eval_window_days"])
    planning_horizon_days = int(case_info["planning_horizon_days"])
    eval_total_slots = int(case_info["eval_total_slots"])
    rng = random.Random(case_info["seed"])
    plan_cache: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    predictor = get_candidate_scorer(
        method_name,
        load_data=case_info.get("load_data"),
        lora_model_path=lora_model_path,
    )
    search_trace: List[Dict[str, Any]] = []

    started_at = time.perf_counter()
    if method_name == "random_feasible":
        plan = construct_random_plan(task_snapshot, candidate_bundle, eval_total_slots, rng)
        eval_result = evaluate_plan(data_dir, task_snapshot, plan, eval_window_days, planning_horizon_days, plan_cache)
        search_trace.append(
            {
                "search_iter": 0,
                "candidate_reward": float(eval_result["reward"]),
                "best_reward_so_far": float(eval_result["reward"]),
                "accepted_as_best": True,
                "plan_signature": list(plan_signature(task_snapshot, plan)),
            }
        )
    elif method_name == "priority_earliest_feasible":
        plan = construct_priority_plan(task_snapshot, candidate_bundle, eval_total_slots)
        eval_result = evaluate_plan(data_dir, task_snapshot, plan, eval_window_days, planning_horizon_days, plan_cache)
        search_trace.append(
            {
                "search_iter": 0,
                "candidate_reward": float(eval_result["reward"]),
                "best_reward_so_far": float(eval_result["reward"]),
                "accepted_as_best": True,
                "plan_signature": list(plan_signature(task_snapshot, plan)),
            }
        )
    else:
        q_table: Dict[int, Dict[str, float]] = defaultdict(dict)
        use_hybrid_signal = bool(predictor and predictor.llm_backend_available)
        anchor_plan = construct_anchor_plan(task_snapshot, candidate_bundle, eval_total_slots)
        anchor_result = evaluate_plan(data_dir, task_snapshot, anchor_plan, eval_window_days, planning_horizon_days, plan_cache)
        plan = construct_scored_plan(
            task_snapshot=task_snapshot,
            candidate_bundle=candidate_bundle,
            eval_total_slots=eval_total_slots,
            q_table=q_table,
            predictor=predictor,
            rng=rng,
            exploration_rate=0.18 if use_hybrid_signal else 0.22,
        )
        eval_result = evaluate_plan(data_dir, task_snapshot, plan, eval_window_days, planning_horizon_days, plan_cache)
        accepted_initial = compare_metric_rows(acceptance_row_from_eval(eval_result), acceptance_row_from_eval(anchor_result)) > 0
        if accepted_initial:
            best_plan = copy.deepcopy(plan)
            best_result = copy.deepcopy(eval_result)
        else:
            best_plan = copy.deepcopy(anchor_plan)
            best_result = copy.deepcopy(anchor_result)
        update_q_table(q_table, best_plan, best_result["reward"])
        search_trace.append(
            {
                "search_iter": 0,
                "candidate_reward": float(eval_result["reward"]),
                "best_reward_so_far": float(best_result["reward"]),
                "accepted_as_best": bool(accepted_initial),
                "anchor_reward": float(anchor_result["reward"]),
                "anchor_plan_signature": list(plan_signature(task_snapshot, anchor_plan)),
                "plan_signature": list(plan_signature(task_snapshot, best_plan)),
            }
        )
        for _ in range(search_mutation_steps):
            candidate_plan = mutate_plan(
                current_plan=best_plan,
                task_snapshot=task_snapshot,
                candidate_bundle=candidate_bundle,
                eval_total_slots=eval_total_slots,
                q_table=q_table,
                predictor=predictor,
                rng=rng,
            )
            candidate_result = evaluate_plan(
                data_dir,
                task_snapshot,
                candidate_plan,
                eval_window_days,
                planning_horizon_days,
                plan_cache,
            )
            update_q_table(q_table, candidate_plan, candidate_result["reward"])
            accepted_as_best = compare_metric_rows(
                acceptance_row_from_eval(candidate_result),
                acceptance_row_from_eval(best_result),
            ) > 0
            if accepted_as_best:
                best_plan = candidate_plan
                best_result = candidate_result
            search_trace.append(
                {
                    "search_iter": len(search_trace),
                    "candidate_reward": float(candidate_result["reward"]),
                    "best_reward_so_far": float(best_result["reward"]),
                    "accepted_as_best": bool(accepted_as_best),
                    "plan_signature": list(plan_signature(task_snapshot, candidate_plan)),
                }
            )
        plan = best_plan
        eval_result = best_result

    runtime_seconds = time.perf_counter() - started_at
    metrics = extract_run_metrics(task_snapshot, plan, eval_result, runtime_seconds, predictor)
    run_payload = {
        "run_id": f"{case_info['case_id']}__{method_name}",
        "case_id": case_info["case_id"],
        "system_name": case_info["system_name"],
        "system_type": case_info["system_type"],
        "feeder_group": case_info.get("feeder_group"),
        "seed": case_info["seed"],
        "method_name": method_name,
        "lora_model_path": lora_model_path if method_name in LLM_METHODS else None,
        "task_snapshot_sha": case_info["task_snapshot_sha"],
        "candidate_snapshot_sha": case_info["candidate_snapshot_sha"],
        "task_definition": case_info["task_definition"],
        "benchmark_mode": case_info["benchmark_mode"],
        "metric_definition_version": METRIC_DEFINITION_VERSION,
        "search_step_semantics": SEARCH_STEP_SEMANTICS,
        "task_definition_metadata": build_task_definition_metadata(
            eval_window_days=eval_window_days,
            planning_horizon_days=planning_horizon_days,
        ),
        "metrics": metrics,
        "selected_plan": [
            summarize_candidate(task, plan[int(task["task_id"])], eval_total_slots)
            for task in sorted(task_snapshot, key=task_sort_key)
        ],
        "search_trace": search_trace,
    }
    return run_payload


def aggregate_results(run_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    df = pd.DataFrame(
        [
            {
                "run_id": run["run_id"],
                "case_id": run["case_id"],
                "system_name": run["system_name"],
                "system_type": run["system_type"],
                "seed": run["seed"],
                "method_name": run["method_name"],
                **run["metrics"],
            }
            for run in run_results
        ]
    )
    average_rows = []
    for (system_scope, method_name), group_df in df.groupby(["system_type", "method_name"]):
        average_rows.append(
            {
                "system_scope": system_scope,
                "method_name": method_name,
                "runs": int(len(group_df)),
                "avg_total_reward": float(group_df["total_reward"].mean()),
                "avg_power_flow_success_rate": float(group_df["power_flow_success_rate"].mean()),
                "avg_task_completion_ratio": float(group_df["task_completion_ratio"].mean()),
                "avg_voltage_violations": float(group_df["voltage_violations"].mean()),
                "avg_line_overloads": float(group_df["line_overloads"].mean()),
                "avg_runtime_seconds": float(group_df["runtime_seconds"].mean()),
            }
        )

    available_methods = set(df["method_name"].unique())
    pairings = [
        ("hybrid_lora", "rl_only_local_search"),
        ("hybrid_lora_risk_aware", "rl_only_local_search"),
        ("hybrid_lora_risk_aware", "hybrid_lora"),
        ("hybrid_lora_prefilter", "rl_only_local_search"),
        ("hybrid_lora_prefilter", "hybrid_lora"),
        ("hybrid_base", "rl_only_local_search"),
        ("rl_only_local_search", "priority_earliest_feasible"),
        ("priority_earliest_feasible", "rl_only_local_search"),
        ("hybrid_lora", "hybrid_base"),
        ("hybrid_lora", "priority_earliest_feasible"),
        ("rl_only_local_search", "random_feasible"),
        ("priority_earliest_feasible", "random_feasible"),
    ]
    win_rates = []
    for left_method, right_method in pairings:
        if left_method not in available_methods or right_method not in available_methods:
            continue
        paired_cases = sorted(set(df.loc[df["method_name"] == left_method, "case_id"]) & set(df.loc[df["method_name"] == right_method, "case_id"]))
        left_wins = right_wins = ties = 0
        per_case_results = []
        for case_id in paired_cases:
            left_row = df[(df["case_id"] == case_id) & (df["method_name"] == left_method)].iloc[0].to_dict()
            right_row = df[(df["case_id"] == case_id) & (df["method_name"] == right_method)].iloc[0].to_dict()
            compare_result = compare_metric_rows(left_row, right_row)
            if compare_result > 0:
                left_wins += 1
                outcome = left_method
            elif compare_result < 0:
                right_wins += 1
                outcome = right_method
            else:
                ties += 1
                outcome = "tie"
            per_case_results.append({"case_id": case_id, "winner": outcome})
        total = max(len(paired_cases), 1)
        win_rates.append(
            {
                "left_method": left_method,
                "right_method": right_method,
                "paired_cases": int(len(paired_cases)),
                "left_win_rate": float(left_wins / total),
                "right_win_rate": float(right_wins / total),
                "tie_rate": float(ties / total),
                "left_wins": int(left_wins),
                "right_wins": int(right_wins),
                "ties": int(ties),
                "per_case_results": per_case_results,
            }
        )

    failure_counter: Dict[str, Counter] = defaultdict(Counter)
    for run in run_results:
        method_name = run["method_name"]
        for bucket, active in run["metrics"]["failure_buckets"].items():
            if active:
                failure_counter[method_name][bucket] += 1

    failure_buckets = {
        method_name: dict(counter)
        for method_name, counter in failure_counter.items()
    }
    return {
        "average_rows": average_rows,
        "win_rates": win_rates,
        "failure_buckets": failure_buckets,
        "run_table": df.to_dict(orient="records"),
    }


def determine_go_no_go(aggregated: Dict[str, Any], run_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    win_lookup = {
        (item["left_method"], item["right_method"]): item
        for item in aggregated["win_rates"]
    }
    hybrid_vs_rl = win_lookup.get(("hybrid_lora", "rl_only_local_search"))
    rl_vs_random = win_lookup.get(("rl_only_local_search", "random_feasible"))
    priority_vs_random = win_lookup.get(("priority_earliest_feasible", "random_feasible"))
    llm_failures = [
        run for run in run_results
        if run["metrics"]["llm_enabled"] and run["metrics"]["failure_buckets"]["llm_unavailable_or_fallback"]
    ]
    has_stable_baseline_advantage = bool(
        rl_vs_random and priority_vs_random and rl_vs_random["left_win_rate"] >= 0.6 and priority_vs_random["left_win_rate"] >= 0.6
    )
    has_real_hybrid_gain = bool(hybrid_vs_rl and hybrid_vs_rl["left_win_rate"] >= 0.55)
    llm_path_stable = len(llm_failures) == 0

    if has_stable_baseline_advantage and has_real_hybrid_gain and llm_path_stable:
        decision = "GO"
        rationale = "基线搜索与 Hybrid 都在 paired benchmark 中取得稳定胜率，且 LLM 链路可用。"
    else:
        decision = "NO-GO"
        rationale = "paired benchmark 尚未证明当前方法在真实基线上稳定获胜，或 LLM 链路不可用/大量 fallback。"
    return {
        "decision": decision,
        "criteria": {
            "rl_or_priority_beats_random": has_stable_baseline_advantage,
            "hybrid_lora_beats_rl_only": has_real_hybrid_gain,
            "llm_path_stable": llm_path_stable,
        },
        "rationale": rationale,
    }


def answer_question(run_results: List[Dict[str, Any]], aggregated: Dict[str, Any], left: str, right: str) -> str:
    lookup = {
        (item["left_method"], item["right_method"]): item
        for item in aggregated["win_rates"]
    }
    item = lookup.get((left, right))
    reverse = False
    if not item:
        item = lookup.get((right, left))
        reverse = item is not None
    if not item:
        return f"{left} vs {right} 的 paired 结果缺失。"
    left_win_rate = item["left_win_rate"]
    right_win_rate = item["right_win_rate"]
    left_wins = item["left_wins"]
    right_wins = item["right_wins"]
    if reverse:
        left_win_rate, right_win_rate = right_win_rate, left_win_rate
        left_wins, right_wins = right_wins, left_wins
    return (
        f"{left} 对 {right} 的 paired 胜率为 {left_win_rate:.1%}"
        f"（{left_wins}/{item['paired_cases']}），负率 {right_win_rate:.1%}，平局 {item['tie_rate']:.1%}。"
    )


def top_failure_modes(aggregated: Dict[str, Any]) -> List[Tuple[str, str, int]]:
    items: List[Tuple[str, str, int]] = []
    for method_name, buckets in aggregated["failure_buckets"].items():
        for bucket, count in buckets.items():
            items.append((method_name, bucket, int(count)))
    items.sort(key=lambda item: (-item[2], item[0], item[1]))
    return items[:10]


def report_supported_scope(run_results: List[Dict[str, Any]], aggregated: Dict[str, Any]) -> Dict[str, List[str]]:
    llm_failures = [
        run for run in run_results
        if run["metrics"]["llm_enabled"] and run["metrics"]["failure_buckets"]["llm_unavailable_or_fallback"]
    ]
    supported = [
        "固定任务快照 + 固定候选快照下的 7-day proxy benchmark paired 对照。",
        "真实潮流后校验驱动的检修编排方案打分与物理指标回传。",
        "在轻载到中大型馈线组上复用同一 candidate bundle 和同一评测口径。",
    ]
    unsupported = [
        "30 天完整长周期压力实验尚未跑通，也没有 30 天真实 paired benchmark 证据。",
        "班组/工器具/前后依赖/不可同时停运等工程约束仍未建模进 benchmark。",
        "临时插单、事件驱动重排、月计划 + 日内调整的分层协同仍未覆盖。",
        "跨馈线稳定泛化和 LLM 真正增益来源仍需更大样本 paired benchmark 继续验证。",
    ]
    if llm_failures:
        unsupported.append("当前样本里仍存在 LLM 不可用或 fallback，Hybrid 的真实贡献会被混入退化路径。")
    else:
        supported.append("当前这批样本中 LLM 路径稳定可用，没有把 Hybrid 结果混入 fallback 退化分支。")
    return {"supported": supported, "unsupported": unsupported}


def render_markdown_report(
    output_dir: Path,
    manifest: Dict[str, Any],
    aggregated: Dict[str, Any],
    run_results: List[Dict[str, Any]],
    go_no_go: Dict[str, Any],
    supported_scope: Dict[str, List[str]],
) -> str:
    average_rows = aggregated["average_rows"]
    run_table = aggregated["run_table"]
    top_failures = top_failure_modes(aggregated)

    lines = [
        "# Method Effectiveness Benchmark Report",
        "",
        "## 1. Benchmark Scope",
        "",
        f"- task_definition: `{manifest['task_definition']}`",
        f"- benchmark_mode: `{manifest['benchmark_mode']}`",
        f"- metric_definition_version: `{manifest['metric_definition_version']}`",
        f"- 402 seeds: `{manifest['seeds']['yantian_402']}`",
        f"- feeder group seeds: `{manifest['seeds']['feeder_groups']}`",
        f"- methods: `{', '.join(manifest['methods'])}`",
        "",
        "## 2. Representative Feeder Groups",
        "",
    ]
    for item in manifest["selected_feeder_groups"]:
        lines.append(
            f"- {item['category']}: `{item['name']}` | reason: {item['reason']} | stats: {json.dumps(item['stats'], ensure_ascii=False)}"
        )

    lines.extend(
        [
            "",
            "## 3. Average Results",
            "",
            "| system_scope | method | runs | avg_reward | avg_pf_success | avg_task_completion | avg_voltage_violations | avg_line_overloads | avg_runtime_s |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in average_rows:
        lines.append(
            "| {system_scope} | {method_name} | {runs} | {avg_total_reward:.4f} | {avg_power_flow_success_rate:.4f} | "
            "{avg_task_completion_ratio:.4f} | {avg_voltage_violations:.2f} | {avg_line_overloads:.2f} | {avg_runtime_seconds:.2f} |".format(**row)
        )

    lines.extend(
        [
            "",
            "## 4. Per-Seed Run Table",
            "",
            "| case_id | system | seed | method | total_reward | pf_success | task_completion | voltage_violations | line_overloads | runtime_s | llm_enabled | llm_calls |",
            "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
        ]
    )
    for row in run_table:
        lines.append(
            f"| {row['case_id']} | {row['system_name']} | {row['seed']} | {row['method_name']} | "
            f"{row['total_reward']:.4f} | {row['power_flow_success_rate']:.4f} | {row['task_completion_ratio']:.4f} | "
            f"{int(row['voltage_violations'])} | {int(row['line_overloads'])} | {row['runtime_seconds']:.2f} | "
            f"{bool(row['llm_enabled'])} | {int(row['llm_call_count'])} |"
        )

    lines.extend(
        [
            "",
            "## 5. Paired Win Rates",
            "",
            "| left_method | right_method | paired_cases | left_win_rate | right_win_rate | tie_rate |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for item in aggregated["win_rates"]:
        lines.append(
            f"| {item['left_method']} | {item['right_method']} | {item['paired_cases']} | "
            f"{item['left_win_rate']:.2%} | {item['right_win_rate']:.2%} | {item['tie_rate']:.2%} |"
        )

    lines.extend(
        [
            "",
            "## 6. Failure Buckets",
            "",
            "| method | bucket | count |",
            "| --- | --- | ---: |",
        ]
    )
    for method_name, bucket, count in top_failures:
        lines.append(f"| {method_name} | {bucket} | {count} |")

    lines.extend(
        [
            "",
            "## 7. Questions Answered",
            "",
            f"1. 当前方法是否稳定优于 random_feasible？{answer_question(run_results, aggregated, 'rl_only_local_search', 'random_feasible')}",
            f"2. 当前方法是否稳定优于 priority_earliest_feasible？{answer_question(run_results, aggregated, 'rl_only_local_search', 'priority_earliest_feasible')}",
            f"3. Hybrid-base 是否真的优于 RL-only？{answer_question(run_results, aggregated, 'hybrid_base', 'rl_only_local_search')}",
            f"4. Hybrid-LoRA 是否真的优于 Hybrid-base？{answer_question(run_results, aggregated, 'hybrid_lora', 'hybrid_base')}",
            f"4b. Risk-aware LoRA 是否优于原始 Hybrid-LoRA？{answer_question(run_results, aggregated, 'hybrid_lora_risk_aware', 'hybrid_lora')}",
            "5. 优势主要来自 reward，还是来自更少的电压/过载/不收敛？",
            "当前报告同时给出 reward、潮流成功率、电压越限、线路过载与任务覆盖率；是否是“真实物理优势”以 paired 胜率与 failure bucket 为准，而不是只看平均 reward。",
            "6. 这种优势在 feeder groups 上是否还能保持？",
            "请结合 `system_scope=feeder_group` 的平均表和 paired win-rate 共同判断；如果 402 有提升而 feeder groups 无稳定提升，则不能宣称跨馈线稳定泛化。",
            "7. 当前方法最常见的失败模式是什么？",
            f"Top failure buckets: {', '.join([f'{method}/{bucket}:{count}' for method, bucket, count in top_failures[:5]])}",
            f"8. 结论是 GO 还是 NO-GO？`{go_no_go['decision']}`。依据: {go_no_go['rationale']}",
            "",
            "## 8. Current Method Boundary",
            "",
            "### 已有证据支持的范围",
            "",
        ]
    )
    for item in supported_scope["supported"]:
        lines.append(f"- {item}")
    lines.extend(["", "### 还不能宣称已支持的范围", ""])
    for item in supported_scope["unsupported"]:
        lines.append(f"- {item}")

    lines.extend(
        [
            "",
            "## 9. Go / No-Go",
            "",
            f"- decision: `{go_no_go['decision']}`",
            f"- rationale: {go_no_go['rationale']}",
            f"- criteria: `{json.dumps(go_no_go['criteria'], ensure_ascii=False)}`",
            "",
            "## 10. Next Step",
            "",
            "- 如果结论是 NO-GO，优先修 benchmark 已暴露的问题：LLM backend 可用性、任务覆盖率、以及能否稳定赢简单启发式。",
            "- 如果结论是 GO，也只能进入“30 天扩展 + 工程约束补强”，不能跳过真实 30 天 paired benchmark。",
            "",
            "## Artifact Paths",
            "",
            f"- manifest: `{manifest['manifest_path']}`",
            f"- paired_results_csv: `{manifest['paired_results_csv']}`",
            f"- runs_dir: `{manifest['runs_dir']}`",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    seeds_402 = list(args.seeds_402)
    seeds_feeders = list(args.seeds_feeders)
    methods = list(args.methods) if args.methods else list(METHODS)
    unknown_methods = [method for method in methods if method not in METHODS]
    if unknown_methods:
        raise ValueError(f"Unknown benchmark methods: {unknown_methods}")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) if args.output_dir else REPORTS_ROOT / f"method_effectiveness_benchmark_{timestamp}"
    runs_dir = output_dir / "runs"
    snapshots_dir = output_dir / "snapshots"
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    snapshots_dir.mkdir(parents=True, exist_ok=True)

    converted_root = Path(args.converted_root)
    selected_feeders = [] if args.only_402 else select_feeder_groups(converted_root, args.feeder_groups)

    cases: List[Dict[str, Any]] = []
    case_manifests: List[Dict[str, Any]] = []
    task_metadata_payloads: List[Dict[str, Any]] = []

    benchmark_systems = [
        {
            "system_name": "yantian_402",
            "system_type": "402",
            "data_dir": str(DN_DIR),
            "seed_list": seeds_402,
            "feeder_group": None,
            "selection_reason": "固定 402 基准系统",
        }
    ]
    for feeder in selected_feeders:
        benchmark_systems.append(
            {
                "system_name": feeder.name,
                "system_type": "feeder_group",
                "data_dir": feeder.data_dir,
                "seed_list": seeds_feeders,
                "feeder_group": feeder.name,
                "selection_reason": feeder.reason,
            }
        )

    for system in benchmark_systems:
        for seed in system["seed_list"]:
            case_id = f"{system['system_name']}_seed{seed}"
            task_snapshot, task_metadata = build_proxy_task_snapshot(
                data_dir=system["data_dir"],
                system_name=system["system_name"],
                seed=seed,
                eval_window_days=DEFAULT_EVAL_WINDOW_DAYS,
                planning_horizon_days=TARGET_HORIZON_DAYS,
            )
            case_load_data = task_metadata.pop("load_data", None)
            candidate_bundle = build_candidate_bundle(
                task_snapshot=task_snapshot,
                data_dir=system["data_dir"],
                eval_window_days=DEFAULT_EVAL_WINDOW_DAYS,
                planning_horizon_days=TARGET_HORIZON_DAYS,
                planning_start_date=task_metadata["planning_start_date"],
            )
            task_snapshot_sha = sha256_of(task_snapshot)
            candidate_snapshot_sha = sha256_of(candidate_bundle)
            case_slug = slugify(case_id)
            task_snapshot_path = snapshots_dir / f"{case_slug}_task_snapshot.json"
            candidate_bundle_path = snapshots_dir / f"{case_slug}_candidate_bundle.json"
            write_json(task_snapshot_path, task_snapshot)
            write_json(candidate_bundle_path, candidate_bundle)

            case_info = {
                **build_task_definition_metadata(
                    eval_window_days=DEFAULT_EVAL_WINDOW_DAYS,
                    planning_horizon_days=TARGET_HORIZON_DAYS,
                ),
                "case_id": case_id,
                "case_slug": case_slug,
                "system_name": system["system_name"],
                "system_type": system["system_type"],
                "data_dir": system["data_dir"],
                "seed": seed,
                "feeder_group": system["feeder_group"],
                "selection_reason": system["selection_reason"],
                "task_snapshot": task_snapshot,
                "candidate_bundle": candidate_bundle,
                "load_data": case_load_data,
                "task_snapshot_sha": task_snapshot_sha,
                "candidate_snapshot_sha": candidate_snapshot_sha,
                "task_snapshot_path": str(task_snapshot_path),
                "candidate_bundle_path": str(candidate_bundle_path),
                "metric_definition_version": METRIC_DEFINITION_VERSION,
                "task_snapshot_size": len(task_snapshot),
                "candidate_count": int(
                    sum(len(candidates) for candidates in candidate_bundle["candidates_by_task"].values())
                ),
            }
            cases.append(case_info)
            case_manifests.append(
                {
                    "case_id": case_id,
                    "system_name": system["system_name"],
                    "system_type": system["system_type"],
                    "feeder_group": system["feeder_group"],
                    "seed": seed,
                    "selection_reason": system["selection_reason"],
                    "data_dir": system["data_dir"],
                    "task_snapshot_path": str(task_snapshot_path),
                    "candidate_bundle_path": str(candidate_bundle_path),
                    "task_snapshot_sha": task_snapshot_sha,
                    "candidate_snapshot_sha": candidate_snapshot_sha,
                    "planned_task_count": len(task_snapshot),
                    "candidate_count": case_info["candidate_count"],
                    "task_metadata": task_metadata,
                }
            )
            task_metadata_payloads.append(task_metadata)

    run_results: List[Dict[str, Any]] = []
    for case_info in cases:
        for method_name in methods:
            run_payload = run_case_method(
                case_info=case_info,
                method_name=method_name,
                search_mutation_steps=args.search_mutation_steps,
                lora_model_path=args.lora_model_path,
            )
            run_results.append(run_payload)
            run_path = runs_dir / f"{slugify(run_payload['run_id'])}.json"
            write_json(run_path, run_payload)

    paired_results_path = output_dir / "paired_results.csv"
    paired_rows = []
    for run in run_results:
        paired_rows.append(
            {
                "run_id": run["run_id"],
                "case_id": run["case_id"],
                "system_name": run["system_name"],
                "system_type": run["system_type"],
                "seed": run["seed"],
                "method_name": run["method_name"],
                "task_snapshot_sha": run["task_snapshot_sha"],
                "candidate_snapshot_sha": run["candidate_snapshot_sha"],
                **run["metrics"],
            }
        )
    pd.DataFrame(paired_rows).to_csv(paired_results_path, index=False, encoding="utf-8-sig")

    search_trace_rows = []
    for run in run_results:
        for trace_row in run.get("search_trace", []):
            search_trace_rows.append(
                {
                    "run_id": run["run_id"],
                    "case_id": run["case_id"],
                    "system_name": run["system_name"],
                    "system_type": run["system_type"],
                    "seed": run["seed"],
                    "method_name": run["method_name"],
                    **trace_row,
                }
            )
    search_trace_path = output_dir / "search_traces.csv"
    pd.DataFrame(search_trace_rows).to_csv(search_trace_path, index=False, encoding="utf-8-sig")

    manifest = {
        **build_task_definition_metadata(
            eval_window_days=DEFAULT_EVAL_WINDOW_DAYS,
            planning_horizon_days=TARGET_HORIZON_DAYS,
        ),
        "created_at": datetime.now().isoformat(),
        "metric_definition_version": METRIC_DEFINITION_VERSION,
        "methods": methods,
        "only_402": bool(args.only_402),
        "seeds": {
            "yantian_402": seeds_402,
            "feeder_groups": seeds_feeders,
        },
        "search_mutation_steps": int(args.search_mutation_steps),
        "thresholds": {
            "low_task_coverage_ratio": LOW_TASK_COVERAGE_THRESHOLD,
            "runtime_too_long_seconds": RUNTIME_TOO_LONG_SECONDS,
        },
        "selected_feeder_groups": [
            {
                "category": feeder.category,
                "name": feeder.name,
                "data_dir": feeder.data_dir,
                "reason": feeder.reason,
                "stats": feeder.stats,
            }
            for feeder in selected_feeders
        ],
        "cases": case_manifests,
        "manifest_path": str(output_dir / "benchmark_manifest.json"),
        "paired_results_csv": str(paired_results_path),
        "search_traces_csv": str(search_trace_path),
        "runs_dir": str(runs_dir),
    }
    benchmark_manifest_path = output_dir / "benchmark_manifest.json"
    write_json(benchmark_manifest_path, manifest)

    aggregated = aggregate_results(run_results)
    go_no_go = determine_go_no_go(aggregated, run_results)
    supported_scope = report_supported_scope(run_results, aggregated)
    summary_payload = {
        **build_task_definition_metadata(
            eval_window_days=DEFAULT_EVAL_WINDOW_DAYS,
            planning_horizon_days=TARGET_HORIZON_DAYS,
        ),
        "metric_definition_version": METRIC_DEFINITION_VERSION,
        "run_count": len(run_results),
        "case_count": len(cases),
        "average_rows": aggregated["average_rows"],
        "win_rates": aggregated["win_rates"],
        "failure_buckets": aggregated["failure_buckets"],
        "go_no_go": go_no_go,
        "supported_scope": supported_scope,
        "selected_feeder_groups": manifest["selected_feeder_groups"],
        "only_402": bool(args.only_402),
        "output_dir": str(output_dir),
    }
    summary_path = output_dir / "method_effectiveness_summary.json"
    write_json(summary_path, summary_payload)

    report_text = render_markdown_report(output_dir, manifest, aggregated, run_results, go_no_go, supported_scope)
    report_path = output_dir / "method_effectiveness_report.md"
    report_path.write_text(report_text, encoding="utf-8")

    print(f"benchmark_manifest: {benchmark_manifest_path}")
    print(f"summary_json: {summary_path}")
    print(f"report_markdown: {report_path}")
    print(f"paired_results_csv: {paired_results_path}")
    print(f"runs_dir: {runs_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
