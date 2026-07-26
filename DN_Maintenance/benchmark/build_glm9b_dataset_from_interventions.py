#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build feeder-wise GLM-9B critic_v2 datasets from historical sidecar interventions.

This builder is intentionally conservative: it does not invent planner outcomes.
It converts existing sidecar intervention supervision rows, whose labels were
derived from full-physics consequences, into pairwise critic_v2 rows.  It is a
fallback for feeders where re-running the task/candidate sampler yields no
usable pair rows.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

try:
    from DN_Maintenance.utils.llm_context import structured_numeric_dim
except Exception:
    def structured_numeric_dim() -> int:  # type: ignore
        return 29


CRITIC_V2_COLUMNS = [
    "case_id",
    "system_name",
    "feeder_group_id",
    "data_dir",
    "seed",
    "task_id",
    "task_priority",
    "preferred_candidate_id",
    "rejected_candidate_id",
    "preferred_prompt",
    "rejected_prompt",
    "preferred_context_json",
    "rejected_context_json",
    "preferred_structured_json",
    "rejected_structured_json",
    "preferred_numeric_vector_json",
    "rejected_numeric_vector_json",
    "preferred_reward",
    "rejected_reward",
    "reward_delta",
    "convergence_delta",
    "voltage_delta",
    "overload_delta",
    "teacher_score_delta",
    "hard_negative_type",
    "pair_strength",
    "preferred_teacher_safety",
    "rejected_teacher_safety",
    "preferred_teacher_converge_prob",
    "rejected_teacher_converge_prob",
    "preferred_teacher_voltage_risk",
    "rejected_teacher_voltage_risk",
    "preferred_teacher_overload_risk",
    "rejected_teacher_overload_risk",
    "preferred_power_flow_success_rate",
    "rejected_power_flow_success_rate",
    "preferred_avg_voltage_deviation",
    "rejected_avg_voltage_deviation",
    "preferred_voltage_violations",
    "rejected_voltage_violations",
    "preferred_line_overloads",
    "rejected_line_overloads",
    "preferred_max_line_loading",
    "rejected_max_line_loading",
    "preferred_convergence_risk_target",
    "rejected_convergence_risk_target",
    "preferred_voltage_risk_target",
    "rejected_voltage_risk_target",
    "preferred_overload_risk_target",
    "rejected_overload_risk_target",
    "preferred_schedule_conflict_target",
    "rejected_schedule_conflict_target",
    "preferred_total_safety_target",
    "rejected_total_safety_target",
    "task_snapshot_sha",
    "candidate_bundle_sha",
    "base_plan_sha",
]


def _f(value: object, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        out = float(value)
        if math.isnan(out) or math.isinf(out):
            return default
        return out
    except Exception:
        return default


def _i(value: object, default: int = 0) -> int:
    try:
        if value is None or value == "":
            return default
        return int(float(value))
    except Exception:
        return default


def _clip(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(value)))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _numeric_vector(row: Dict[str, str], candidate_role: str, preferred: bool) -> List[float]:
    dim = int(structured_numeric_dim())
    shortlist = _f(row.get("shortlist_size"), 1.0)
    confidence = _f(row.get("confidence"), 0.0)
    margin = _f(row.get("top_vs_second_margin"), 0.0)
    backbone_gap = _f(row.get("top_vs_backbone_margin"), 0.0)
    overload_imp = _f(row.get("overload_improvement"), 0.0)
    max_loading_imp = _f(row.get("max_loading_improvement"), 0.0)
    voltage_imp = _f(row.get("voltage_improvement"), 0.0)
    reward_imp = _f(row.get("reward_improvement"), 0.0)
    success_label = _f(row.get("label_intervention_success"), 0.0)
    reject_label = _f(row.get("label_should_reject"), 0.0)
    uncertainty = _f(row.get("label_uncertain_or_low_gain"), 0.0)
    role_code = 1.0 if candidate_role == "sidecar" else 0.0
    sign = 1.0 if preferred else -1.0
    values = [
        _clip((_i(row.get("seed")) % 1000) / 1000.0),
        _clip(_i(row.get("task_id")) / 100.0),
        _clip(shortlist / 8.0),
        _clip(confidence),
        _clip(abs(margin)),
        _clip(abs(backbone_gap)),
        _clip(abs(overload_imp) / 200.0),
        _clip(abs(max_loading_imp) / 100.0),
        _clip(abs(voltage_imp) / 1000.0),
        _clip(abs(reward_imp) / 5.0),
        role_code,
        success_label,
        reject_label,
        uncertainty,
        1.0 if row.get("risk_bucket") == "high_loading" else 0.0,
        1.0 if row.get("risk_bucket") == "voltage_risk" else 0.0,
        1.0 if row.get("transfer_bucket") == "transfer_rich" else 0.0,
        1.0 if row.get("transfer_bucket") == "transfer_tight" else 0.0,
        1.0 if row.get("margin_bucket") == "low_margin" else 0.0,
        1.0 if row.get("margin_bucket") == "high_margin" else 0.0,
        1.0 if row.get("shortlist_bucket") == "shortlist_ge4" else 0.0,
        sign * _clip(abs(overload_imp) / 200.0, 0.0, 1.0),
        sign * _clip(abs(max_loading_imp) / 100.0, 0.0, 1.0),
        sign * _clip(abs(voltage_imp) / 1000.0, 0.0, 1.0),
        sign * _clip(abs(reward_imp) / 5.0, 0.0, 1.0),
    ]
    if len(values) < dim:
        values.extend([0.0] * (dim - len(values)))
    return values[:dim]


def _risk_targets(row: Dict[str, str], candidate_role: str, preferred: bool) -> Dict[str, float]:
    risk_bucket = row.get("risk_bucket", "")
    is_rejected_sidecar = candidate_role == "sidecar" and not preferred
    is_preferred_sidecar = candidate_role == "sidecar" and preferred
    base = 0.35
    if is_rejected_sidecar:
        base = 0.75
    elif is_preferred_sidecar:
        base = 0.22
    elif preferred:
        base = 0.28
    else:
        base = 0.65
    voltage = base + (0.15 if risk_bucket == "voltage_risk" else 0.0)
    overload = base + (0.18 if risk_bucket == "high_loading" else 0.0)
    conflict = 0.45 if row.get("shortlist_bucket") in {"shortlist_le1", "shortlist_1"} else 0.25
    convergence = 0.12 if preferred else 0.25
    return {
        "convergence": _clip(convergence),
        "voltage": _clip(voltage),
        "overload": _clip(overload),
        "schedule_conflict": _clip(conflict),
        "total": _clip(0.2 * convergence + 0.3 * voltage + 0.35 * overload + 0.15 * conflict),
    }


def _candidate_payload(row: Dict[str, str], candidate_id: str, candidate_role: str, preferred: bool) -> Dict[str, object]:
    vector = _numeric_vector(row, candidate_role, preferred)
    shortlist = _i(row.get("shortlist_size"), 1)
    load_ratio = 1.0
    if row.get("risk_bucket") == "high_loading":
        load_ratio = 1.12
    elif row.get("risk_bucket") == "voltage_risk":
        load_ratio = 1.05
    transfer_idx = 1 if candidate_role == "sidecar" else 0
    switch_count = 2 if candidate_role == "sidecar" else 1
    voltage_improvement = _f(row.get("voltage_improvement"))
    overload_improvement = _f(row.get("overload_improvement"))
    max_loading_improvement = _f(row.get("max_loading_improvement"))
    reward_improvement = _f(row.get("reward_improvement"))
    base_vv = max(0, int(round(100 + abs(voltage_improvement))))
    base_overload = max(0, int(round(20 + abs(overload_improvement) / 2.0)))
    base_loading = 95.0 + min(abs(max_loading_improvement), 80.0) * 0.2
    payload = {
        "calendar_label": "historical_intervention_case",
        "calendar_slot": _i(row.get("task_id"), 0),
        "load": {
            "load_ratio": load_ratio,
            "load_source": "intervention_supervision_summary",
            "total_load_kw": 10000.0 * load_ratio,
            "mean_load_kw": 9500.0 * load_ratio,
            "peak_load_kw": 11000.0 * load_ratio,
            "pv_ratio": 0.0,
            "pv_source": "not_encoded",
            "total_pv_kw": 0.0,
            "max_pv_kw": 0.0,
            "slot": _i(row.get("task_id"), 0),
        },
        "schedule": {
            "scheduled_task_count": 15,
            "overlap_count": max(0, min(shortlist - 1, 5)),
            "same_feeder_overlap_count": 1 if row.get("risk_bucket") == "high_loading" else 0,
            "same_region_overlap_count": 1 if row.get("margin_bucket") == "low_margin" else 0,
        },
        "task": {
            "task_id": _i(row.get("task_id"), 0),
            "task_type": "maintenance",
            "element_id": str(row.get("task_id", "")),
            "feeder_id": row.get("feeder_group", ""),
            "region_id": 0,
            "priority": 1,
            "duration_h": 4,
            "affected_bus_count": 1,
            "needs_transfer": candidate_role == "sidecar",
        },
        "transfer": {
            "transfer_idx": transfer_idx,
            "is_default_transfer": candidate_role != "sidecar",
            "switch_op_count": switch_count,
            "transfer_feeder_count": 2 if row.get("transfer_bucket") == "transfer_rich" else 1,
            "transfer_line_count": switch_count,
            "switch_ids": [transfer_idx],
            "transfer_feeders": [row.get("feeder_group", "")],
            "transfer_lines": [str(transfer_idx)],
            "transfer_desc": f"{candidate_role}_historical_intervention_summary",
        },
        "last_risk": {
            "available": True,
            "convergence_ratio": 1.0,
            "avg_voltage_deviation": min(0.2, base_vv / 10000.0),
            "voltage_violations": base_vv,
            "line_overloads": base_overload,
            "max_line_loading": base_loading,
            "used_non_default_transfer": candidate_role == "sidecar",
        },
    }
    payload["structured"] = {
        "feature_version": "intervention_supervision_to_critic_v2_v1",
        "candidate_id": candidate_id,
        "candidate_role": candidate_role,
        "feeder_group": row.get("feeder_group", ""),
        "feeder_type": row.get("feeder_type", ""),
        "seed": _i(row.get("seed")),
        "task_id": _i(row.get("task_id")),
        "shortlist_size": _i(row.get("shortlist_size")),
        "confidence": _f(row.get("confidence")),
        "top_vs_second_margin": _f(row.get("top_vs_second_margin")),
        "top_vs_backbone_margin": _f(row.get("top_vs_backbone_margin")),
        "risk_bucket": row.get("risk_bucket", ""),
        "transfer_bucket": row.get("transfer_bucket", ""),
        "margin_bucket": row.get("margin_bucket", ""),
        "shortlist_bucket": row.get("shortlist_bucket", ""),
        "outcome_category": row.get("outcome_category", ""),
        "full_physics_delta": {
            "overload_improvement": overload_improvement,
            "max_loading_improvement": max_loading_improvement,
            "voltage_improvement": voltage_improvement,
            "reward_improvement": reward_improvement,
        },
        "local_delta_features_before_after": {
            "delta_load_ratio_vs_nominal": load_ratio - 1.0,
            "delta_max_loading_proxy_vs_last": -max_loading_improvement if preferred else max_loading_improvement,
            "delta_voltage_proxy_vs_last": -voltage_improvement / 1000.0 if preferred else voltage_improvement / 1000.0,
            "delta_convergence_proxy_vs_last": 0.0,
        },
        "local_max_loading_proxy": base_loading,
        "local_min_voltage_proxy": max(0.90, 1.0 - base_vv / 10000.0),
        "partial_schedule_conflict_count": payload["schedule"]["overlap_count"],
        "precheck_convergence_proxy": 1.0,
        "static_validator_flags": {
            "invalid_transfer_idx": False,
            "schedule_overlap": bool(payload["schedule"]["overlap_count"]),
            "missing_switch_id": False,
            "switch_not_in_network": False,
            "non_positive_duration": False,
            "out_of_eval_window": False,
            "negative_start_slot": False,
            "contradictory_switch_state": False,
        },
        "validator_reject_reason": [],
        "numeric_vector": vector,
    }
    return payload


def _prompt(payload: Dict[str, object]) -> str:
    deltas = payload.get("full_physics_delta", {})
    if not isinstance(deltas, dict):
        deltas = {}
    return (
        f"Feeder={payload.get('feeder_group')} Type={payload.get('feeder_type')} "
        f"Seed={payload.get('seed')} Task={payload.get('task_id')} "
        f"Candidate={payload.get('candidate_id')} Role={payload.get('candidate_role')} || "
        f"Shortlist={payload.get('shortlist_size')} Confidence={float(payload.get('confidence', 0.0)):.3f} "
        f"Margin={float(payload.get('top_vs_second_margin', 0.0)):.3f} "
        f"BackboneGap={float(payload.get('top_vs_backbone_margin', 0.0)):.3f} || "
        f"Risk={payload.get('risk_bucket')} Transfer={payload.get('transfer_bucket')} "
        f"MarginBucket={payload.get('margin_bucket')} Outcome={payload.get('outcome_category')} || "
        f"PhysicsDelta:overload={float(deltas.get('overload_improvement', 0.0)):.3f},"
        f"max_loading={float(deltas.get('max_loading_improvement', 0.0)):.3f},"
        f"voltage={float(deltas.get('voltage_improvement', 0.0)):.3f},"
        f"reward={float(deltas.get('reward_improvement', 0.0)):.3f}"
    )


def _pair_strength(row: Dict[str, str]) -> float:
    strength = (
        abs(_f(row.get("overload_improvement"))) / 80.0
        + abs(_f(row.get("max_loading_improvement"))) / 40.0
        + abs(_f(row.get("voltage_improvement"))) / 400.0
        + abs(_f(row.get("reward_improvement"))) / 2.0
        + abs(_f(row.get("top_vs_second_margin"))) * 0.4
    )
    return _clip(max(0.08, strength), 0.08, 1.5)


def _derive_labels(
    row: Dict[str, str],
    infer_labels_from_outcome: bool,
    include_low_gain_as_reject: bool,
) -> tuple[bool, bool, bool]:
    explicit_success = row.get("label_intervention_success")
    explicit_reject = row.get("label_should_reject")
    explicit_uncertain = row.get("label_uncertain_or_low_gain")
    has_explicit = any(value not in {None, ""} for value in [explicit_success, explicit_reject, explicit_uncertain])
    if has_explicit:
        success = _i(explicit_success) == 1
        should_reject = _i(explicit_reject) == 1
        uncertain = _i(explicit_uncertain) == 1
    elif infer_labels_from_outcome:
        outcome = str(row.get("outcome_category", "")).strip()
        success = outcome == "success" or _i(row.get("local_success")) == 1
        should_reject = (
            outcome in {"rejected_by_full_physics_gate", "failed_intervention", "harmful_fallback"}
            or _i(row.get("local_full_physics_safe"), 1) == 0
        )
        uncertain = outcome in {"accepted_no_clear_gain", "neutral_fallback", "uncertain"}
    else:
        success = False
        should_reject = False
        uncertain = True
    if uncertain and include_low_gain_as_reject:
        success = False
        should_reject = True
        uncertain = False
    return success, should_reject, uncertain


def intervention_to_critic_row(
    row: Dict[str, str],
    data_root: Path,
    infer_labels_from_outcome: bool = False,
    include_low_gain_as_reject: bool = False,
) -> Dict[str, str] | None:
    success, should_reject, uncertain = _derive_labels(
        row,
        infer_labels_from_outcome=infer_labels_from_outcome,
        include_low_gain_as_reject=include_low_gain_as_reject,
    )
    if uncertain or (not success and not should_reject):
        return None
    original = row.get("original_candidate_id") or "backbone_candidate"
    reranked = row.get("reranked_candidate_id") or "sidecar_candidate"
    if success:
        preferred_id, rejected_id = reranked, original
        preferred_role, rejected_role = "sidecar", "backbone"
        hard_type = "accepted_success_intervention"
    else:
        preferred_id, rejected_id = original, reranked
        preferred_role, rejected_role = "backbone", "sidecar"
        hard_type = "rejected_or_failed_intervention"

    preferred_payload = _candidate_payload(row, preferred_id, preferred_role, True)
    rejected_payload = _candidate_payload(row, rejected_id, rejected_role, False)
    pref_targets = _risk_targets(row, preferred_role, True)
    rej_targets = _risk_targets(row, rejected_role, False)
    reward_imp = _f(row.get("reward_improvement"))
    overload_imp = _f(row.get("overload_improvement"))
    voltage_imp = _f(row.get("voltage_improvement"))

    reward_delta = abs(reward_imp) if reward_imp != 0 else (0.2 if success else 0.1)
    preferred_reward = 1.0 + reward_delta
    rejected_reward = 1.0
    if should_reject:
        preferred_reward = 1.0
        rejected_reward = max(0.0, 1.0 - reward_delta)

    context = f"{row.get('case_id')}|{row.get('task_id')}|{preferred_id}|{rejected_id}|{row.get('outcome_category')}"
    feeder = row.get("feeder_group", "")
    return {
        "case_id": row.get("case_id", f"{feeder}_seed{row.get('seed', '')}"),
        "system_name": "converted_feeder_group",
        "feeder_group_id": feeder,
        "data_dir": str((data_root / feeder).resolve()),
        "seed": str(_i(row.get("seed"))),
        "task_id": str(_i(row.get("task_id"))),
        "task_priority": "1",
        "preferred_candidate_id": preferred_id,
        "rejected_candidate_id": rejected_id,
        "preferred_prompt": _prompt(preferred_payload),
        "rejected_prompt": _prompt(rejected_payload),
        "preferred_context_json": json.dumps(preferred_payload, ensure_ascii=False, separators=(",", ":")),
        "rejected_context_json": json.dumps(rejected_payload, ensure_ascii=False, separators=(",", ":")),
        "preferred_structured_json": json.dumps(preferred_payload, ensure_ascii=False, separators=(",", ":")),
        "rejected_structured_json": json.dumps(rejected_payload, ensure_ascii=False, separators=(",", ":")),
        "preferred_numeric_vector_json": json.dumps(preferred_payload["structured"]["numeric_vector"], separators=(",", ":")),
        "rejected_numeric_vector_json": json.dumps(rejected_payload["structured"]["numeric_vector"], separators=(",", ":")),
        "preferred_reward": f"{preferred_reward:.6f}",
        "rejected_reward": f"{rejected_reward:.6f}",
        "reward_delta": f"{(preferred_reward - rejected_reward):.6f}",
        "convergence_delta": "0.000000",
        "voltage_delta": f"{abs(voltage_imp):.6f}",
        "overload_delta": f"{abs(overload_imp):.6f}",
        "teacher_score_delta": f"{_f(row.get('top_vs_second_margin')):.6f}",
        "hard_negative_type": hard_type,
        "pair_strength": f"{_pair_strength(row):.6f}",
        "preferred_teacher_safety": f"{(1.0 - pref_targets['total']):.6f}",
        "rejected_teacher_safety": f"{(1.0 - rej_targets['total']):.6f}",
        "preferred_teacher_converge_prob": f"{(1.0 - pref_targets['convergence']):.6f}",
        "rejected_teacher_converge_prob": f"{(1.0 - rej_targets['convergence']):.6f}",
        "preferred_teacher_voltage_risk": f"{pref_targets['voltage']:.6f}",
        "rejected_teacher_voltage_risk": f"{rej_targets['voltage']:.6f}",
        "preferred_teacher_overload_risk": f"{pref_targets['overload']:.6f}",
        "rejected_teacher_overload_risk": f"{rej_targets['overload']:.6f}",
        "preferred_power_flow_success_rate": "1.000000",
        "rejected_power_flow_success_rate": "1.000000",
        "preferred_avg_voltage_deviation": f"{pref_targets['voltage'] * 0.1:.6f}",
        "rejected_avg_voltage_deviation": f"{rej_targets['voltage'] * 0.1:.6f}",
        "preferred_voltage_violations": str(int(round(1000 * pref_targets["voltage"]))),
        "rejected_voltage_violations": str(int(round(1000 * rej_targets["voltage"]))),
        "preferred_line_overloads": str(int(round(100 * pref_targets["overload"]))),
        "rejected_line_overloads": str(int(round(100 * rej_targets["overload"]))),
        "preferred_max_line_loading": f"{80.0 + 80.0 * pref_targets['overload']:.6f}",
        "rejected_max_line_loading": f"{80.0 + 80.0 * rej_targets['overload']:.6f}",
        "preferred_convergence_risk_target": f"{pref_targets['convergence']:.6f}",
        "rejected_convergence_risk_target": f"{rej_targets['convergence']:.6f}",
        "preferred_voltage_risk_target": f"{pref_targets['voltage']:.6f}",
        "rejected_voltage_risk_target": f"{rej_targets['voltage']:.6f}",
        "preferred_overload_risk_target": f"{pref_targets['overload']:.6f}",
        "rejected_overload_risk_target": f"{rej_targets['overload']:.6f}",
        "preferred_schedule_conflict_target": f"{pref_targets['schedule_conflict']:.6f}",
        "rejected_schedule_conflict_target": f"{rej_targets['schedule_conflict']:.6f}",
        "preferred_total_safety_target": f"{pref_targets['total']:.6f}",
        "rejected_total_safety_target": f"{rej_targets['total']:.6f}",
        "task_snapshot_sha": _sha("task|" + context),
        "candidate_bundle_sha": _sha("candidate|" + context),
        "base_plan_sha": _sha("base|" + context),
    }


def write_csv(path: Path, rows: Sequence[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CRITIC_V2_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in CRITIC_V2_COLUMNS})


def split_rows(rows: Sequence[Dict[str, str]], seed: int) -> Dict[str, List[Dict[str, str]]]:
    shuffled = list(rows)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    n = len(shuffled)
    if n < 3:
        return {"train": shuffled, "val": shuffled[:], "test": shuffled[:]}
    test_n = max(1, int(round(n * 0.2)))
    val_n = max(1, int(round(n * 0.2)))
    train = shuffled[: max(1, n - val_n - test_n)]
    val = shuffled[len(train): len(train) + val_n]
    test = shuffled[len(train) + val_n:]
    return {"train": train, "val": val, "test": test}


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def parse_feeders(value: str | None, rows: Iterable[Dict[str, str]]) -> List[str]:
    if value:
        return [item.strip() for item in value.replace(",", " ").split() if item.strip()]
    return sorted({row.get("feeder_group", "") for row in rows if row.get("feeder_group", "")})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intervention-csv", required=True)
    parser.add_argument("--sample-root", required=True)
    parser.add_argument("--data-root", default="data/converted_feeder_groups")
    parser.add_argument("--feeders", default=None, help="Comma/space separated feeder groups. Default: all in source CSV.")
    parser.add_argument("--min-rows", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--infer-labels-from-outcome",
        action="store_true",
        help="Infer success/reject/uncertain labels from outcome_category when explicit labels are absent.",
    )
    parser.add_argument(
        "--include-low-gain-as-reject",
        action="store_true",
        help="Convert accepted_no_clear_gain / neutral rows into conservative backbone-preferred training pairs.",
    )
    parser.add_argument("--report-dir", default=None)
    args = parser.parse_args()

    source_rows = read_csv(Path(args.intervention_csv))
    feeders = parse_feeders(args.feeders, source_rows)
    sample_root = Path(args.sample_root)
    data_root = Path(args.data_root)
    report_dir = Path(args.report_dir) if args.report_dir else sample_root / "intervention_derived_dataset_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    status_rows: List[Dict[str, object]] = []

    for feeder in feeders:
        feeder_rows = [row for row in source_rows if row.get("feeder_group") == feeder]
        critic_rows = [
            converted for row in feeder_rows
            if (converted := intervention_to_critic_row(
                row,
                data_root,
                infer_labels_from_outcome=args.infer_labels_from_outcome,
                include_low_gain_as_reject=args.include_low_gain_as_reject,
            ))
        ]
        out_dir = sample_root / "sample_banks" / feeder / "raw_critic_dataset" / "dataset"
        out_csv = out_dir / "critic_v2_dataset.csv"
        status = "completed"
        reason = ""
        if out_csv.exists() and not args.overwrite:
            existing = read_csv(out_csv)
            if len(existing) >= args.min_rows:
                status = "skipped_existing_dataset"
                critic_rows = existing
            else:
                status = "existing_dataset_too_small"
                reason = f"existing_rows={len(existing)}"
        if status not in {"skipped_existing_dataset"}:
            if len(critic_rows) < args.min_rows:
                status = "insufficient_intervention_rows"
                reason = f"converted_rows={len(critic_rows)}"
            else:
                splits = split_rows(critic_rows, args.seed)
                write_csv(out_csv, critic_rows)
                write_csv(out_dir / "critic_v2_dataset_train.csv", splits["train"])
                write_csv(out_dir / "critic_v2_dataset_val.csv", splits["val"])
                write_csv(out_dir / "critic_v2_dataset_test.csv", splits["test"])
                summary = {
                    "feeder_group": feeder,
                    "source": str(Path(args.intervention_csv).resolve()),
                    "row_count": len(critic_rows),
                    "split_counts": {name: len(rows) for name, rows in splits.items()},
                    "dataset_type": "critic_v2_multitask",
                    "label_source": "historical sidecar intervention consequences from full-physics gated runs",
                    "infer_labels_from_outcome": bool(args.infer_labels_from_outcome),
                    "include_low_gain_as_reject": bool(args.include_low_gain_as_reject),
                    "claim_boundary": "derived supervision for GLM sidecar training; not a new physics experiment",
                }
                (out_dir / "critic_v2_dataset_summary.json").write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
                )
        status_rows.append({
            "feeder_group": feeder,
            "source_intervention_rows": len(feeder_rows),
            "converted_critic_rows": len(critic_rows),
            "dataset_path": str(out_csv),
            "status": status,
            "reason": reason,
        })

    status_path = report_dir / "intervention_to_critic_v2_status.csv"
    with status_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "feeder_group",
                "source_intervention_rows",
                "converted_critic_rows",
                "dataset_path",
                "status",
                "reason",
            ],
        )
        writer.writeheader()
        writer.writerows(status_rows)
    summary = {
        "source": str(Path(args.intervention_csv).resolve()),
        "sample_root": str(sample_root.resolve()),
        "feeder_count": len(status_rows),
        "completed_or_existing": sum(1 for r in status_rows if str(r["status"]) in {"completed", "skipped_existing_dataset"}),
        "insufficient": sum(1 for r in status_rows if str(r["status"]) == "insufficient_intervention_rows"),
        "status_csv": str(status_path),
    }
    (report_dir / "intervention_to_critic_v2_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
