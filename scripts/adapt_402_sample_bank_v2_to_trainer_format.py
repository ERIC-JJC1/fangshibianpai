#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Adapt 402 sample_bank_v2 JSONL into scorer and critic_v2 trainer formats.

The source format is the prompt/target_json export from the v2 sample-bank
builder.  The pairwise critic_v2 format follows
``LLM_GP_Project/train_contrastive_discriminator.py::CriticV2Dataset``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: List[str] = []
        seen = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    keys.append(key)
                    seen.add(key)
        fieldnames = keys
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in (None, ""):
            return default
        x = float(value)
        if math.isfinite(x):
            return x
        return default
    except Exception:
        return default


def risk_score(row: Dict[str, Any]) -> float:
    target = row.get("target_json") or {}
    return safe_float(target.get("risk_score"), 0.5)


def safety_order_key(row: Dict[str, Any]) -> Tuple[float, float, float, float, float]:
    post = row.get("post_physics_labels") or {}
    comp = row.get("comparison_labels") or {}
    # Lower tuple is safer/better.  Safety dominates reward.
    return (
        0.0 if post.get("physics_converged") else 1.0,
        safe_float(post.get("post_overload_count")),
        safe_float(post.get("post_max_loading")),
        safe_float(post.get("post_voltage_violation_count")),
        -safe_float(post.get("post_reward")),
    )


def make_numeric_vector(row: Dict[str, Any]) -> List[float]:
    pre = row.get("pre_physics_features") or {}
    cand = row.get("candidate") or {}
    task = row.get("task") or {}
    post = row.get("post_physics_labels") or {}
    vec = [
        safe_float(cand.get("start_slot")) / 390.0,
        safe_float(cand.get("transfer_idx")) / 10.0,
        1.0 if cand.get("is_skip_candidate") else 0.0,
        1.0 if cand.get("is_backbone_candidate") else 0.0,
        1.0 if cand.get("is_safe_shortlist_candidate") else 0.0,
        safe_float(task.get("duration_h")) / 48.0,
        safe_float(task.get("priority")) / 5.0,
        safe_float(task.get("candidate_count")) / 100.0,
        safe_float(pre.get("pre_min_voltage"), 1.0),
        safe_float(pre.get("pre_max_loading")) / 200.0,
        safe_float(pre.get("pre_overload_count")) / 10.0,
        safe_float(pre.get("pre_voltage_violation_count")) / 10000.0,
        safe_float(pre.get("local_load_level")) / 200.0,
        safe_float(pre.get("transfer_capacity_margin")) / 200.0,
        safe_float(pre.get("branch_loading_margin")) / 100.0,
        safe_float(pre.get("voltage_margin")),
        safe_float(pre.get("distance_to_tie_switch")),
        safe_float(pre.get("number_of_affected_loads")) / 100.0,
        safe_float(pre.get("critical_load_count")) / 20.0,
        1.0 if pre.get("radiality_check") else 0.0,
        safe_float(pre.get("islanding_risk")),
        safe_float(pre.get("reverse_power_risk")),
        safe_float(pre.get("topology_change_count")) / 10.0,
        1.0 if post.get("risk_level") == "unsafe" else 0.0,
        1.0 if post.get("risk_level") == "borderline" else 0.0,
    ]
    while len(vec) < 29:
        vec.append(0.0)
    return [max(-5.0, min(float(x), 5.0)) for x in vec[:29]]


def target_heads(row: Dict[str, Any]) -> Dict[str, float]:
    post = row.get("post_physics_labels") or {}
    pre = row.get("pre_physics_features") or {}
    r = risk_score(row)
    convergence_risk = 0.0 if post.get("physics_converged") else 1.0
    voltage_risk = min(1.0, safe_float(post.get("post_voltage_violation_count")) / 10000.0 + max(0.0, 0.95 - safe_float(pre.get("pre_min_voltage"), 1.0)))
    overload_risk = min(1.0, safe_float(post.get("post_overload_count")) / 10.0 + max(0.0, safe_float(post.get("post_max_loading")) - 100.0) / 100.0)
    schedule_conflict = min(1.0, safe_float(pre.get("islanding_risk")) + (0.0 if pre.get("radiality_check") else 0.5))
    # Trainer names this "total_safety_target"; historically it is used as a
    # score head.  We encode safety progress (higher is better), not risk.
    total_safety = max(0.0, min(1.0, 1.0 - r))
    return {
        "convergence": convergence_risk,
        "voltage": voltage_risk,
        "overload": overload_risk,
        "schedule": schedule_conflict,
        "total_safety": total_safety,
    }


def scorer_record(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": row.get("id"),
        "prompt": row.get("prompt_text"),
        "target_json": json.dumps(row.get("target_json", {}), ensure_ascii=False, sort_keys=True),
        "risk_score": risk_score(row),
        "progress_score": safe_float((row.get("target_json") or {}).get("progress_score")),
        "safety_label": (row.get("post_physics_labels") or {}).get("risk_level"),
        "split": row.get("split"),
        "leakage_group_id": row.get("leakage_group_id"),
        "quality_tier": row.get("quality_tier"),
        "label_source": row.get("label_source"),
    }


def pair_record(chosen: Dict[str, Any], rejected: Dict[str, Any]) -> Dict[str, Any]:
    c_heads = target_heads(chosen)
    r_heads = target_heads(rejected)
    pair_strength = min(1.5, max(0.05, abs(risk_score(rejected) - risk_score(chosen)) + abs(safe_float((chosen.get("post_physics_labels") or {}).get("post_reward")) - safe_float((rejected.get("post_physics_labels") or {}).get("post_reward"))) * 0.05))
    hard_type = "hard_negative" if (rejected.get("comparison_labels") or {}).get("hard_negative") else ("hard_positive" if (chosen.get("comparison_labels") or {}).get("hard_positive") else "")
    return {
        "preferred_prompt": chosen.get("prompt_text", ""),
        "rejected_prompt": rejected.get("prompt_text", ""),
        "preferred_context_json": json.dumps(chosen.get("structured_input_json", {}), ensure_ascii=False, sort_keys=True),
        "rejected_context_json": json.dumps(rejected.get("structured_input_json", {}), ensure_ascii=False, sort_keys=True),
        "preferred_numeric_vector_json": json.dumps(make_numeric_vector(chosen), ensure_ascii=False),
        "rejected_numeric_vector_json": json.dumps(make_numeric_vector(rejected), ensure_ascii=False),
        "pair_strength": pair_strength,
        "preferred_convergence_risk_target": c_heads["convergence"],
        "preferred_voltage_risk_target": c_heads["voltage"],
        "preferred_overload_risk_target": c_heads["overload"],
        "preferred_schedule_conflict_target": c_heads["schedule"],
        "preferred_total_safety_target": c_heads["total_safety"],
        "rejected_convergence_risk_target": r_heads["convergence"],
        "rejected_voltage_risk_target": r_heads["voltage"],
        "rejected_overload_risk_target": r_heads["overload"],
        "rejected_schedule_conflict_target": r_heads["schedule"],
        "rejected_total_safety_target": r_heads["total_safety"],
        "preferred_reward": safe_float((chosen.get("post_physics_labels") or {}).get("post_reward")),
        "rejected_reward": safe_float((rejected.get("post_physics_labels") or {}).get("post_reward")),
        "preferred_risk_score": risk_score(chosen),
        "rejected_risk_score": risk_score(rejected),
        "hard_negative_type": hard_type,
        "split": chosen.get("split"),
        "leakage_group_id": chosen.get("leakage_group_id"),
        "preferred_id": chosen.get("id"),
        "rejected_id": rejected.get("id"),
    }


def build_pairs(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(str(row.get("split")), str(row.get("leakage_group_id")))].append(row)
    pairs: List[Dict[str, Any]] = []
    for _, items in groups.items():
        if len(items) < 2:
            continue
        ordered = sorted(items, key=safety_order_key)
        best = ordered[0]
        worst = ordered[-1]
        if best.get("id") != worst.get("id") and safety_order_key(best) < safety_order_key(worst):
            pairs.append(pair_record(best, worst))
        # Add a second stronger sidecar pair when a hard positive exists.
        hard_pos = [x for x in ordered if (x.get("comparison_labels") or {}).get("hard_positive")]
        hard_neg = [x for x in ordered if (x.get("comparison_labels") or {}).get("hard_negative") or (x.get("post_physics_labels") or {}).get("risk_level") == "unsafe"]
        if hard_pos and hard_neg and hard_pos[0].get("id") != hard_neg[-1].get("id"):
            pairs.append(pair_record(hard_pos[0], hard_neg[-1]))
    unique: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for pair in pairs:
        unique[(str(pair["preferred_id"]), str(pair["rejected_id"]))] = pair
    return list(unique.values())


def main() -> int:
    parser = argparse.ArgumentParser(description="Adapt 402 sample bank v2 to trainer-ready formats.")
    parser.add_argument("--source-dir", required=True, help="Directory containing data/sample_bank_v2_parallel or data/sample_bank_v2.")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--run-smoke", default="true")
    args = parser.parse_args()

    source_dir = Path(args.source_dir).resolve()
    out_dir = Path(args.output_dir).resolve() if args.output_dir else source_dir / "trainer_adapter"
    for sub in ["data/trainer_ready", "reports", "tables", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    data_root = source_dir / "data" / "sample_bank_v2_parallel"
    if not data_root.exists():
        data_root = source_dir / "data" / "sample_bank_v2"
    rows = read_jsonl(data_root / "all_candidates.jsonl")
    scorer_rows = [scorer_record(r) for r in rows if r.get("quality_tier") in {"Tier 1", "Tier 2"}]
    pairs = build_pairs([r for r in rows if r.get("quality_tier") in {"Tier 1", "Tier 2"}])

    for split in ["train", "val", "test"]:
        split_scorer = [r for r in scorer_rows if r.get("split") == split]
        split_pairs = [p for p in pairs if p.get("split") == split]
        write_jsonl(out_dir / "data" / "trainer_ready" / f"glm_scorer_{split}.jsonl", split_scorer)
        write_csv(out_dir / "data" / "trainer_ready" / f"glm_scorer_{split}.csv", split_scorer)
        write_jsonl(out_dir / "data" / "trainer_ready" / f"critic_v2_pair_{split}.jsonl", split_pairs)
        write_csv(out_dir / "data" / "trainer_ready" / f"critic_v2_pair_{split}.csv", split_pairs)

    inventory = []
    for name in ["glm_scorer", "critic_v2_pair"]:
        for split in ["train", "val", "test"]:
            path = out_dir / "data" / "trainer_ready" / f"{name}_{split}.jsonl"
            inventory.append({"dataset": f"{name}_{split}", "path": str(path), "rows": len(read_jsonl(path))})
    write_csv(out_dir / "tables" / "trainer_ready_dataset_inventory.csv", inventory)
    pair_stats = Counter(p.get("hard_negative_type", "") or "regular_pair" for p in pairs)
    write_csv(out_dir / "tables" / "pairwise_dataset_statistics.csv", [{"bucket": k, "count": v} for k, v in sorted(pair_stats.items())])
    schema = [
        {"format": "critic_v2_multitask", "required_field": field}
        for field in [
            "preferred_prompt",
            "rejected_prompt",
            "preferred_numeric_vector_json",
            "rejected_numeric_vector_json",
            "preferred_convergence_risk_target",
            "rejected_convergence_risk_target",
            "preferred_total_safety_target",
            "rejected_total_safety_target",
        ]
    ]
    write_csv(out_dir / "tables" / "trainer_input_schema_inventory.csv", schema)

    smoke_ok = True
    smoke_msg = []
    if args.run_smoke:
        try:
            train_pairs = [p for p in pairs if p.get("split") == "train"]
            sample = train_pairs[:2] or pairs[:2]
            required = set(schema_item["required_field"] for schema_item in schema)
            for item in sample:
                missing = required - set(item)
                if missing:
                    raise ValueError(f"missing fields {sorted(missing)}")
                json.loads(item["preferred_numeric_vector_json"])
                json.loads(item["rejected_numeric_vector_json"])
                smoke_msg.append(f"pair {item['preferred_id']} > {item['rejected_id']} parsed")
        except Exception as exc:
            smoke_ok = False
            smoke_msg.append(f"SMOKE_FAIL: {type(exc).__name__}: {exc}")
    (out_dir / "logs" / "trainer_data_smoke.log").write_text("\n".join(smoke_msg), encoding="utf-8")
    (out_dir / "reports" / "trainer_data_smoke_report.md").write_text(
        "\n".join(["# Trainer Data Smoke Report", "", f"- smoke_ok: {smoke_ok}", f"- checked_messages: {len(smoke_msg)}"]),
        encoding="utf-8",
    )
    (out_dir / "reports" / "trainer_input_format_audit.md").write_text(
        "\n".join([
            "# Trainer Input Format Audit",
            "",
            "`LLM_GP_Project/train_contrastive_discriminator.py` auto-detects `critic_v2_multitask` when numeric vectors and multi-head risk target columns are present.  This adapter exports that CSV/JSONL schema.",
        ]),
        encoding="utf-8",
    )
    (out_dir / "reports" / "trainer_adapter_report.md").write_text(
        "\n".join([
            "# Trainer Adapter Report",
            "",
            f"- source rows: {len(rows)}",
            f"- scorer rows: {len(scorer_rows)}",
            f"- pairwise rows: {len(pairs)}",
            f"- smoke_ok: {smoke_ok}",
        ]),
        encoding="utf-8",
    )
    print(out_dir)
    return 0 if smoke_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
