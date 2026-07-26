#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Tuple


ORACLE_SOURCE = "physics_backed_local_counterfactual"
SINGLE_SCHEMA_VERSION = "llm_single_candidate_bank_v1"
PAIR_SCHEMA_VERSION = "llm_pair_bank_v1"

PAIR_BUCKET_WEIGHTS = {
    "failure_seed": 1.9,
    "teacher_disagreement": 1.7,
    "boundary": 1.45,
    "strong_pair": 1.0,
    "weak_pair": 0.6,
}

CANDIDATE_BUCKET_WEIGHTS = {
    "strong_negative": 1.6,
    "boundary": 1.35,
    "strong_positive": 1.15,
    "ordinary": 1.0,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build unified LLM sample bank from critic_v2 raw dataset")
    parser.add_argument("--critic-dataset", required=True, help="Path to raw critic_v2_dataset.csv")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def _load_rows(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _to_float(row: Dict[str, str], key: str, default: float = 0.0) -> float:
    value = row.get(key, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _to_int(row: Dict[str, str], key: str, default: int = 0) -> int:
    value = row.get(key, default)
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return int(default)


def _parse_json(value: str, fallback: Any) -> Any:
    if not value:
        return fallback
    try:
        return json.loads(value)
    except Exception:
        return fallback


def _candidate_failure_flags(candidate: Dict[str, Any]) -> Dict[str, bool]:
    return {
        "non_convergence": float(candidate["power_flow_success_rate"]) < 0.999,
        "high_voltage_risk": float(candidate["voltage_risk_target"]) >= 0.55,
        "high_overload_risk": float(candidate["overload_risk_target"]) >= 0.45,
        "conflict_stress": float(candidate["schedule_conflict_target"]) >= 0.35,
    }


def _infer_candidate_bucket(candidate: Dict[str, Any]) -> str:
    flags = _candidate_failure_flags(candidate)
    preferred_count = int(candidate["appeared_as_preferred_count"])
    rejected_count = int(candidate["appeared_as_rejected_count"])
    total_safety = float(candidate["total_safety_target"])
    overload_risk = float(candidate["overload_risk_target"])
    voltage_risk = float(candidate["voltage_risk_target"])
    conflict_risk = float(candidate["schedule_conflict_target"])

    if (
        not flags["non_convergence"]
        and overload_risk <= 0.20
        and total_safety >= 0.74
        and preferred_count > rejected_count
    ):
        return "strong_positive"
    if (
        flags["non_convergence"]
        or overload_risk >= 0.45
        or (voltage_risk >= 0.82 and rejected_count >= preferred_count)
        or (conflict_risk >= 0.85 and rejected_count > 0)
    ):
        return "strong_negative"
    if candidate["hard_negative_support_count"] > 0 or candidate["appeared_in_boundary_pair"]:
        return "boundary"
    return "ordinary"


def _pair_bucket(pair_type: str, pair_strength: float) -> str:
    if str(pair_type).startswith("failure_seed_"):
        return "failure_seed"
    if pair_type == "teacher_misrank":
        return "teacher_disagreement"
    if pair_type in {"convergence_boundary", "voltage_boundary", "overload_boundary"}:
        return "boundary"
    if pair_strength < 0.35:
        return "weak_pair"
    return "strong_pair"


def _pair_weight(pair_bucket: str, pair_strength: float) -> float:
    weight = PAIR_BUCKET_WEIGHTS.get(pair_bucket, 1.0)
    if pair_strength >= 0.8:
        weight += 0.15
    elif pair_strength < 0.35:
        weight *= 0.85
    return round(weight, 4)


def _candidate_weight(bucket: str, hard_support_count: int) -> float:
    weight = CANDIDATE_BUCKET_WEIGHTS.get(bucket, 1.0)
    if hard_support_count >= 2:
        weight += 0.1
    return round(weight, 4)


def _single_from_pair(row: Dict[str, str], prefix: str) -> Dict[str, Any]:
    structured_json = row[f"{prefix}_structured_json"]
    context_json = row[f"{prefix}_context_json"]
    prompt = row[f"{prefix}_prompt"]
    return {
        "case_id": row["case_id"],
        "seed": _to_int(row, "seed"),
        "task_id": _to_int(row, "task_id"),
        "task_priority": _to_int(row, "task_priority"),
        "candidate_id": row[f"{prefix}_candidate_id"],
        "prompt": prompt,
        "context_json": context_json,
        "structured_json": structured_json,
        "numeric_vector_json": row[f"{prefix}_numeric_vector_json"],
        "total_reward": _to_float(row, f"{prefix}_reward"),
        "power_flow_success_rate": _to_float(row, f"{prefix}_power_flow_success_rate"),
        "avg_voltage_deviation": _to_float(row, f"{prefix}_avg_voltage_deviation"),
        "voltage_violations": _to_int(row, f"{prefix}_voltage_violations"),
        "line_overloads": _to_int(row, f"{prefix}_line_overloads"),
        "max_line_loading": _to_float(row, f"{prefix}_max_line_loading"),
        "convergence_risk_target": _to_float(row, f"{prefix}_convergence_risk_target"),
        "voltage_risk_target": _to_float(row, f"{prefix}_voltage_risk_target"),
        "overload_risk_target": _to_float(row, f"{prefix}_overload_risk_target"),
        "schedule_conflict_target": _to_float(row, f"{prefix}_schedule_conflict_target"),
        "total_safety_target": _to_float(row, f"{prefix}_total_safety_target"),
        "teacher_safety_score": _to_float(row, f"{prefix}_teacher_safety"),
        "teacher_converge_prob": _to_float(row, f"{prefix}_teacher_converge_prob"),
        "teacher_voltage_risk": _to_float(row, f"{prefix}_teacher_voltage_risk"),
        "teacher_overload_risk": _to_float(row, f"{prefix}_teacher_overload_risk"),
        "task_snapshot_sha": row["task_snapshot_sha"],
        "candidate_bundle_sha": row["candidate_bundle_sha"],
        "base_plan_sha": row["base_plan_sha"],
        "oracle_source": ORACLE_SOURCE,
        "structured": _parse_json(structured_json, {}),
    }


def _candidate_key(candidate: Dict[str, Any]) -> Tuple[str, int, int, str]:
    return (
        str(candidate["case_id"]),
        int(candidate["seed"]),
        int(candidate["task_id"]),
        str(candidate["candidate_id"]),
    )


def build_candidate_rows(raw_rows: List[Dict[str, str]]) -> Tuple[List[Dict[str, Any]], Dict[str, Counter]]:
    candidate_map: Dict[Tuple[str, int, int, str], Dict[str, Any]] = {}
    hard_type_by_candidate: Dict[Tuple[str, int, int, str], Counter] = defaultdict(Counter)
    pair_bucket_by_candidate: Dict[Tuple[str, int, int, str], Counter] = defaultdict(Counter)

    for row in raw_rows:
        pair_type = str(row.get("hard_negative_type", "strong_pair"))
        pair_strength = _to_float(row, "pair_strength")
        bucket = _pair_bucket(pair_type, pair_strength)
        for prefix, is_preferred in (("preferred", True), ("rejected", False)):
            candidate = _single_from_pair(row, prefix)
            key = _candidate_key(candidate)
            stored = candidate_map.get(key)
            if stored is None:
                stored = {
                    **candidate,
                    "pair_occurrence_count": 0,
                    "appeared_as_preferred_count": 0,
                    "appeared_as_rejected_count": 0,
                    "hard_negative_support_count": 0,
                    "appeared_in_boundary_pair": False,
                    "hard_negative_types_json": "[]",
                    "pair_bucket_histogram_json": "{}",
                    "failure_flags_json": "{}",
                }
                candidate_map[key] = stored

            stored["pair_occurrence_count"] += 1
            if is_preferred:
                stored["appeared_as_preferred_count"] += 1
            else:
                stored["appeared_as_rejected_count"] += 1
            if pair_type != "strong_pair":
                stored["hard_negative_support_count"] += 1
            if bucket == "boundary":
                stored["appeared_in_boundary_pair"] = True
            hard_type_by_candidate[key][pair_type] += 1
            pair_bucket_by_candidate[key][bucket] += 1

    bucket_counter: Counter[str] = Counter()
    hard_counter: Counter[str] = Counter()
    candidate_rows: List[Dict[str, Any]] = []
    for key, candidate in sorted(candidate_map.items()):
        candidate["candidate_bucket"] = _infer_candidate_bucket(candidate)
        candidate["sample_weight"] = _candidate_weight(
            candidate["candidate_bucket"],
            int(candidate["hard_negative_support_count"]),
        )
        candidate["label_quality"] = (
            "high" if candidate["candidate_bucket"] in {"strong_negative", "strong_positive"} else
            "medium" if candidate["candidate_bucket"] == "boundary" else
            "low"
        )
        candidate["hard_negative_types_json"] = json.dumps(
            dict(hard_type_by_candidate[key]),
            ensure_ascii=False,
            sort_keys=True,
        )
        candidate["pair_bucket_histogram_json"] = json.dumps(
            dict(pair_bucket_by_candidate[key]),
            ensure_ascii=False,
            sort_keys=True,
        )
        candidate["failure_flags_json"] = json.dumps(
            _candidate_failure_flags(candidate),
            ensure_ascii=False,
            sort_keys=True,
        )
        candidate.pop("structured", None)
        bucket_counter[candidate["candidate_bucket"]] += 1
        for hard_type, count in hard_type_by_candidate[key].items():
            if hard_type != "strong_pair":
                hard_counter[hard_type] += int(count)
        candidate_rows.append(candidate)
    return candidate_rows, {"candidate_bucket": bucket_counter, "candidate_hard_negative": hard_counter}


def build_pair_rows(raw_rows: List[Dict[str, str]], candidate_rows: Iterable[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Counter]:
    candidate_bucket_map = {
        _candidate_key(row): row["candidate_bucket"]
        for row in candidate_rows
    }
    bucket_counter: Counter[str] = Counter()
    pair_rows: List[Dict[str, Any]] = []
    for index, row in enumerate(raw_rows, start=1):
        pair_type = str(row.get("hard_negative_type", "strong_pair"))
        pair_strength = _to_float(row, "pair_strength")
        bucket = _pair_bucket(pair_type, pair_strength)
        preferred_key = (
            row["case_id"],
            _to_int(row, "seed"),
            _to_int(row, "task_id"),
            row["preferred_candidate_id"],
        )
        rejected_key = (
            row["case_id"],
            _to_int(row, "seed"),
            _to_int(row, "task_id"),
            row["rejected_candidate_id"],
        )
        pair_row = dict(row)
        pair_row["pair_id"] = f"PAIR_{index}"
        pair_row["oracle_source"] = ORACLE_SOURCE
        pair_row["pair_schema_version"] = PAIR_SCHEMA_VERSION
        pair_row["pair_bucket"] = bucket
        pair_row["sample_weight"] = _pair_weight(bucket, pair_strength)
        pair_row["label_quality"] = (
            "high" if bucket in {"failure_seed", "teacher_disagreement", "boundary"} else
            "medium" if bucket == "strong_pair" else
            "low"
        )
        pair_row["preferred_candidate_bucket"] = candidate_bucket_map.get(preferred_key, "unknown")
        pair_row["rejected_candidate_bucket"] = candidate_bucket_map.get(rejected_key, "unknown")
        pair_rows.append(pair_row)
        bucket_counter[bucket] += 1
    return pair_rows, bucket_counter


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        if not rows:
            f.write("")
            return
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def assign_seed_splits(candidate_rows: List[Dict[str, Any]], pair_rows: List[Dict[str, Any]]) -> Dict[int, str]:
    seeds = sorted({int(row["seed"]) for row in candidate_rows} | {int(row["seed"]) for row in pair_rows})
    hard_seeds = {
        int(row["seed"])
        for row in pair_rows
        if str(row.get("hard_negative_type", "")).startswith("failure_seed_") or str(row.get("pair_bucket")) == "failure_seed"
    }
    regular_seeds = [seed for seed in seeds if seed not in hard_seeds]
    split_map: Dict[int, str] = {}
    for seed in hard_seeds:
        split_map[int(seed)] = "test"
    if len(regular_seeds) <= 1:
        for seed in regular_seeds:
            split_map[int(seed)] = "train"
        return split_map
    if len(regular_seeds) == 2:
        split_map[int(regular_seeds[0])] = "train"
        split_map[int(regular_seeds[1])] = "val"
        return split_map
    val_count = max(1, int(round(len(regular_seeds) * 0.2)))
    val_count = min(val_count, len(regular_seeds) - 1)
    val_seeds = set(regular_seeds[-val_count:])
    for seed in regular_seeds:
        split_map[int(seed)] = "val" if seed in val_seeds else "train"
    return split_map


def annotate_splits(
    candidate_rows: List[Dict[str, Any]],
    pair_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    split_map = assign_seed_splits(candidate_rows, pair_rows)
    candidate_split_counter: Counter[str] = Counter()
    pair_split_counter: Counter[str] = Counter()
    for row in candidate_rows:
        split = split_map.get(int(row["seed"]), "train")
        row["data_split"] = split
        candidate_split_counter[split] += 1
    for row in pair_rows:
        split = split_map.get(int(row["seed"]), "train")
        row["data_split"] = split
        pair_split_counter[split] += 1
    return {
        "seed_split_map": {str(seed): split for seed, split in sorted(split_map.items())},
        "candidate_split_breakdown": dict(candidate_split_counter),
        "pair_split_breakdown": dict(pair_split_counter),
    }


def _json_parse_ok(value: str) -> bool:
    try:
        json.loads(value)
        return True
    except Exception:
        return False


def compute_quality_summary(candidate_rows: List[Dict[str, Any]], pair_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    candidate_prompt_nonempty = sum(1 for row in candidate_rows if str(row.get("prompt", "")).strip())
    candidate_context_ok = sum(1 for row in candidate_rows if _json_parse_ok(str(row.get("context_json", ""))))
    candidate_structured_ok = sum(1 for row in candidate_rows if _json_parse_ok(str(row.get("structured_json", ""))))
    candidate_numeric_ok = sum(1 for row in candidate_rows if _json_parse_ok(str(row.get("numeric_vector_json", ""))))
    pair_prompt_nonempty = sum(
        1
        for row in pair_rows
        if str(row.get("preferred_prompt", "")).strip() and str(row.get("rejected_prompt", "")).strip()
    )
    pair_context_ok = sum(
        1
        for row in pair_rows
        if _json_parse_ok(str(row.get("preferred_context_json", ""))) and _json_parse_ok(str(row.get("rejected_context_json", "")))
    )
    pair_numeric_ok = sum(
        1
        for row in pair_rows
        if _json_parse_ok(str(row.get("preferred_numeric_vector_json", ""))) and _json_parse_ok(str(row.get("rejected_numeric_vector_json", "")))
    )
    return {
        "candidate_prompt_nonempty_rate": float(candidate_prompt_nonempty / max(len(candidate_rows), 1)),
        "candidate_context_json_parse_rate": float(candidate_context_ok / max(len(candidate_rows), 1)),
        "candidate_structured_json_parse_rate": float(candidate_structured_ok / max(len(candidate_rows), 1)),
        "candidate_numeric_vector_parse_rate": float(candidate_numeric_ok / max(len(candidate_rows), 1)),
        "pair_prompt_nonempty_rate": float(pair_prompt_nonempty / max(len(pair_rows), 1)),
        "pair_context_json_parse_rate": float(pair_context_ok / max(len(pair_rows), 1)),
        "pair_numeric_vector_parse_rate": float(pair_numeric_ok / max(len(pair_rows), 1)),
        "candidate_duplicate_count": int(max(len(candidate_rows) - len({
            (str(row["case_id"]), int(row["seed"]), int(row["task_id"]), str(row["candidate_id"]))
            for row in candidate_rows
        }), 0)),
        "pair_duplicate_count": int(max(len(pair_rows) - len({
            (str(row["case_id"]), int(row["seed"]), int(row["task_id"]), str(row["preferred_candidate_id"]), str(row["rejected_candidate_id"]))
            for row in pair_rows
        }), 0)),
    }


def write_split_csvs(output_dir: Path, candidate_rows: List[Dict[str, Any]], pair_rows: List[Dict[str, Any]]) -> Dict[str, str]:
    split_paths: Dict[str, str] = {}
    for split in ("train", "val", "test"):
        candidate_subset = [row for row in candidate_rows if row.get("data_split") == split]
        pair_subset = [row for row in pair_rows if row.get("data_split") == split]
        candidate_path = output_dir / f"candidate_samples_{split}.csv"
        pair_path = output_dir / f"pair_samples_{split}.csv"
        write_csv(candidate_path, candidate_subset)
        write_csv(pair_path, pair_subset)
        split_paths[f"candidate_{split}_csv"] = str(candidate_path)
        split_paths[f"pair_{split}_csv"] = str(pair_path)
    return split_paths


def build_sampling_policy() -> Dict[str, Any]:
    return {
        "oracle_source": ORACLE_SOURCE,
        "single_candidate_schema_version": SINGLE_SCHEMA_VERSION,
        "pair_schema_version": PAIR_SCHEMA_VERSION,
        "single_candidate_buckets": {
            "strong_negative": {
                "intent": "force critic to recognize clearly unsafe candidates",
                "weight": CANDIDATE_BUCKET_WEIGHTS["strong_negative"],
            },
            "boundary": {
                "intent": "teach critic near-decision boundary behavior",
                "weight": CANDIDATE_BUCKET_WEIGHTS["boundary"],
            },
            "strong_positive": {
                "intent": "preserve signal for clearly safe and preferred candidates",
                "weight": CANDIDATE_BUCKET_WEIGHTS["strong_positive"],
            },
            "ordinary": {
                "intent": "retain bulk distribution coverage without dominating training",
                "weight": CANDIDATE_BUCKET_WEIGHTS["ordinary"],
            },
        },
        "pair_buckets": {
            "failure_seed": {"weight": PAIR_BUCKET_WEIGHTS["failure_seed"]},
            "teacher_disagreement": {"weight": PAIR_BUCKET_WEIGHTS["teacher_disagreement"]},
            "boundary": {"weight": PAIR_BUCKET_WEIGHTS["boundary"]},
            "strong_pair": {"weight": PAIR_BUCKET_WEIGHTS["strong_pair"]},
            "weak_pair": {"weight": PAIR_BUCKET_WEIGHTS["weak_pair"]},
        },
        "recommended_training_mix": {
            "pair_level": {
                "strong_negative_or_failure_seed": 0.30,
                "boundary": 0.30,
                "teacher_disagreement": 0.20,
                "ordinary_strong_pair": 0.20,
            },
            "single_candidate_level": {
                "strong_negative": 0.35,
                "boundary": 0.30,
                "strong_positive": 0.20,
                "ordinary": 0.15,
            },
        },
        "notes": [
            "Weak pairs are retained for coverage but should be down-weighted.",
            "Single-candidate rows are deduplicated by case/task/candidate identity.",
            "All labels remain physics-backed; no synthetic metric is introduced in this bank.",
        ],
    }


def render_report(
    output_dir: Path,
    critic_dataset: str,
    candidate_rows: List[Dict[str, Any]],
    pair_rows: List[Dict[str, Any]],
    counters: Dict[str, Counter],
    pair_bucket_counter: Counter[str],
    policy: Dict[str, Any],
    split_summary: Dict[str, Any],
    quality_summary: Dict[str, Any],
) -> None:
    candidate_bucket_counter = counters["candidate_bucket"]
    hard_counter = counters["candidate_hard_negative"]
    seeds = sorted({int(row["seed"]) for row in candidate_rows})
    case_ids = sorted({str(row["case_id"]) for row in candidate_rows})
    candidate_weights = [float(row["sample_weight"]) for row in candidate_rows]
    pair_weights = [float(row["sample_weight"]) for row in pair_rows]

    lines = [
        "# LLM Sample Bank Report",
        "",
        "## Input",
        f"- Raw critic dataset: `{critic_dataset}`",
        f"- Unique cases: `{len(case_ids)}`",
        f"- Seeds: `{seeds}`",
        "",
        "## Output",
        f"- Candidate table: `{(output_dir / 'candidate_samples.csv').as_posix()}`",
        f"- Pair table: `{(output_dir / 'pair_samples.csv').as_posix()}`",
        f"- Sampling policy: `{(output_dir / 'sampling_policy.json').as_posix()}`",
        f"- Split manifest: `{(output_dir / 'split_manifest.json').as_posix()}`",
        "",
        "## Candidate Summary",
        f"- Unique candidate rows: `{len(candidate_rows)}`",
        f"- Mean candidate weight: `{mean(candidate_weights) if candidate_weights else 0.0:.4f}`",
    ]
    for bucket, count in sorted(candidate_bucket_counter.items()):
        lines.append(f"- Candidate bucket `{bucket}`: `{count}`")
    lines.extend([
        "",
        "## Pair Summary",
        f"- Pair rows: `{len(pair_rows)}`",
        f"- Mean pair weight: `{mean(pair_weights) if pair_weights else 0.0:.4f}`",
    ])
    for bucket, count in sorted(pair_bucket_counter.items()):
        lines.append(f"- Pair bucket `{bucket}`: `{count}`")
    lines.extend([
        "",
        "## Split Summary",
        f"- Seed split map: `{json.dumps(split_summary['seed_split_map'], ensure_ascii=False)}`",
        f"- Candidate split breakdown: `{json.dumps(split_summary['candidate_split_breakdown'], ensure_ascii=False)}`",
        f"- Pair split breakdown: `{json.dumps(split_summary['pair_split_breakdown'], ensure_ascii=False)}`",
        "",
        "## Quality Checks",
        f"- candidate_prompt_nonempty_rate: `{quality_summary['candidate_prompt_nonempty_rate']:.4f}`",
        f"- candidate_context_json_parse_rate: `{quality_summary['candidate_context_json_parse_rate']:.4f}`",
        f"- candidate_structured_json_parse_rate: `{quality_summary['candidate_structured_json_parse_rate']:.4f}`",
        f"- candidate_numeric_vector_parse_rate: `{quality_summary['candidate_numeric_vector_parse_rate']:.4f}`",
        f"- pair_prompt_nonempty_rate: `{quality_summary['pair_prompt_nonempty_rate']:.4f}`",
        f"- pair_context_json_parse_rate: `{quality_summary['pair_context_json_parse_rate']:.4f}`",
        f"- pair_numeric_vector_parse_rate: `{quality_summary['pair_numeric_vector_parse_rate']:.4f}`",
        f"- candidate_duplicate_count: `{quality_summary['candidate_duplicate_count']}`",
        f"- pair_duplicate_count: `{quality_summary['pair_duplicate_count']}`",
        "",
        "## Hard-Negative Support",
    ])
    for hard_type, count in sorted(hard_counter.items()):
        lines.append(f"- `{hard_type}` support count: `{count}`")
    lines.extend([
        "",
        "## Recommended Training Mix",
        f"- Pair-level mix: `{json.dumps(policy['recommended_training_mix']['pair_level'], ensure_ascii=False)}`",
        f"- Single-candidate mix: `{json.dumps(policy['recommended_training_mix']['single_candidate_level'], ensure_ascii=False)}`",
        "",
        "## Interpretation",
        "- This bank is suitable for critic fine-tuning and shield/surrogate supervision.",
        "- It is not a global-optimal plan imitation dataset; labels remain local counterfactual and physics-backed.",
    ])
    (output_dir / "sample_bank_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = _load_rows(args.critic_dataset)
    candidate_rows, counters = build_candidate_rows(raw_rows)
    pair_rows, pair_bucket_counter = build_pair_rows(raw_rows, candidate_rows)
    policy = build_sampling_policy()
    split_summary = annotate_splits(candidate_rows, pair_rows)
    quality_summary = compute_quality_summary(candidate_rows, pair_rows)

    candidate_csv = output_dir / "candidate_samples.csv"
    pair_csv = output_dir / "pair_samples.csv"
    write_csv(candidate_csv, candidate_rows)
    write_csv(pair_csv, pair_rows)
    write_json(output_dir / "sampling_policy.json", policy)
    split_paths = write_split_csvs(output_dir, candidate_rows, pair_rows)
    write_json(output_dir / "split_manifest.json", split_summary)

    summary = {
        "input_raw_dataset": str(args.critic_dataset),
        "oracle_source": ORACLE_SOURCE,
        "single_candidate_schema_version": SINGLE_SCHEMA_VERSION,
        "pair_schema_version": PAIR_SCHEMA_VERSION,
        "candidate_row_count": len(candidate_rows),
        "pair_row_count": len(pair_rows),
        "candidate_bucket_breakdown": dict(counters["candidate_bucket"]),
        "pair_bucket_breakdown": dict(pair_bucket_counter),
        "candidate_hard_negative_support": dict(counters["candidate_hard_negative"]),
        "split_summary": split_summary,
        "quality_summary": quality_summary,
        "fine_tuning_readiness": {
            "candidate_prompt_nonempty_ok": bool(quality_summary["candidate_prompt_nonempty_rate"] >= 0.999),
            "candidate_context_json_ok": bool(quality_summary["candidate_context_json_parse_rate"] >= 0.999),
            "candidate_numeric_vector_ok": bool(quality_summary["candidate_numeric_vector_parse_rate"] >= 0.999),
            "pair_prompt_nonempty_ok": bool(quality_summary["pair_prompt_nonempty_rate"] >= 0.999),
            "pair_context_json_ok": bool(quality_summary["pair_context_json_parse_rate"] >= 0.999),
            "pair_numeric_vector_ok": bool(quality_summary["pair_numeric_vector_parse_rate"] >= 0.999),
            "candidate_duplicates_ok": bool(quality_summary["candidate_duplicate_count"] == 0),
            "pair_duplicates_ok": bool(quality_summary["pair_duplicate_count"] == 0),
            "has_train_split": bool(split_summary["candidate_split_breakdown"].get("train", 0) > 0 and split_summary["pair_split_breakdown"].get("train", 0) > 0),
            "has_val_or_test_split": bool(
                split_summary["candidate_split_breakdown"].get("val", 0) > 0
                or split_summary["candidate_split_breakdown"].get("test", 0) > 0
            ),
        },
        "paths": {
            "candidate_samples_csv": str(candidate_csv),
            "pair_samples_csv": str(pair_csv),
            "sampling_policy_json": str(output_dir / "sampling_policy.json"),
            "split_manifest_json": str(output_dir / "split_manifest.json"),
            "sample_bank_report_md": str(output_dir / "sample_bank_report.md"),
            **split_paths,
        },
    }
    write_json(output_dir / "sample_bank_summary.json", summary)
    render_report(
        output_dir,
        args.critic_dataset,
        candidate_rows,
        pair_rows,
        counters,
        pair_bucket_counter,
        policy,
        split_summary,
        quality_summary,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
