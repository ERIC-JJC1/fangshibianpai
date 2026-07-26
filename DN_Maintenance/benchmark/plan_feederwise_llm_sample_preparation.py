#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plan feeder-wise LLM sample preparation from the formal 44-feeder sidecar run.

This script does not train models. It creates the auditable sample-production
ledger needed before feeder-wise LoRA/adapters are trained.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


CURRENT_DIR = Path(__file__).resolve().parent
DN_ROOT = CURRENT_DIR.parent
PROJECT_ROOT = DN_ROOT.parent
REPORTS_ROOT = PROJECT_ROOT / "reports"
CONVERTED_ROOT = PROJECT_ROOT / "data" / "converted_feeder_groups"
LLM_ROOT = PROJECT_ROOT / "LLM_GP_Project"
DEFAULT_BUILDER_PYTHON = DN_ROOT / "venv" / "bin" / "python"
DEFAULT_TRAINER_PYTHON = PROJECT_ROOT / "venv_lora" / "bin" / "python"

DEFAULT_SOURCE_GLOB = "feeder44_402_fullflow_formal_*"
DEFAULT_TRAIN_SEEDS = [101, 103, 107, 109, 113, 127]
DEFAULT_VAL_SEEDS = [131, 137]
DEFAULT_HARD_SEEDS = [11, 83, 203, 307, 409, 503]
DEFAULT_EXPANSION_SEEDS = [601, 701, 809, 907]

METHOD_NAME = "feederwise_progress_critic_lora_preparation"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a feeder-wise LLM sample preparation plan")
    parser.add_argument("--source-run-dir", default=None, help="Formal feeder44 run directory.")
    parser.add_argument("--converted-root", default=str(CONVERTED_ROOT))
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--teacher-ckpt",
        default=str(LLM_ROOT / "checkpoints" / "contrastive_discriminator" / "best_model"),
    )
    parser.add_argument(
        "--builder-python",
        default=str(DEFAULT_BUILDER_PYTHON if DEFAULT_BUILDER_PYTHON.exists() else sys.executable),
    )
    parser.add_argument(
        "--trainer-python",
        default=str(DEFAULT_TRAINER_PYTHON if DEFAULT_TRAINER_PYTHON.exists() else (DEFAULT_BUILDER_PYTHON if DEFAULT_BUILDER_PYTHON.exists() else sys.executable)),
    )
    parser.add_argument("--train-seeds", nargs="*", type=int, default=DEFAULT_TRAIN_SEEDS)
    parser.add_argument("--val-seeds", nargs="*", type=int, default=DEFAULT_VAL_SEEDS)
    parser.add_argument("--hard-seeds", nargs="*", type=int, default=DEFAULT_HARD_SEEDS)
    parser.add_argument("--expansion-seeds", nargs="*", type=int, default=DEFAULT_EXPANSION_SEEDS)
    parser.add_argument("--tasks-per-case", type=int, default=8)
    parser.add_argument("--candidates-per-task", type=int, default=10)
    parser.add_argument("--max-pairs-per-task", type=int, default=12)
    parser.add_argument("--min-scenario-rows", type=int, default=12)
    return parser.parse_args()


def latest_report_dir(pattern: str) -> Path:
    candidates = sorted(
        [path for path in REPORTS_ROOT.glob(pattern) if path.is_dir()],
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No report directory matched reports/{pattern}")
    return candidates[0]


def feeder_sort_key(value: str) -> tuple[int, str]:
    match = re.search(r"(\d+)", str(value))
    if match:
        return int(match.group(1)), str(value)
    return 10**9, str(value)


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_rows(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fields: List[str] = []
        for row in rows:
            for key in row.keys():
                if key not in fields:
                    fields.append(key)
        fieldnames = fields
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def to_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def to_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in (None, ""):
            return default
        return float(value)
    except Exception:
        return default


def type_quota(feeder_type: str) -> Dict[str, Any]:
    if feeder_type in {"heavy_load", "high_loading_complex"}:
        return {
            "target_candidate_rows": 1800,
            "target_pair_rows": 1300,
            "target_intervention_rows": 80,
            "focus": "high_loading, voltage_risk, overload_boundary, hard_negative",
            "adapter_priority": "high",
        }
    if feeder_type in {"structural_complexity"}:
        return {
            "target_candidate_rows": 1700,
            "target_pair_rows": 1200,
            "target_intervention_rows": 70,
            "focus": "topology_complexity, high_loading, transfer_variants",
            "adapter_priority": "high",
        }
    if feeder_type == "transfer_rich":
        return {
            "target_candidate_rows": 1700,
            "target_pair_rows": 1200,
            "target_intervention_rows": 70,
            "focus": "transfer_rich, safety_reward_tradeoff, mode_choice",
            "adapter_priority": "medium_high",
        }
    if feeder_type == "transfer_tight":
        return {
            "target_candidate_rows": 1300,
            "target_pair_rows": 950,
            "target_intervention_rows": 55,
            "focus": "small_shortlist, no_intervention, low_margin, safe_silence",
            "adapter_priority": "medium",
        }
    if feeder_type == "light_load":
        return {
            "target_candidate_rows": 1000,
            "target_pair_rows": 750,
            "target_intervention_rows": 45,
            "focus": "normal_case, no_intervention, low_risk, false_positive_control",
            "adapter_priority": "low_medium",
        }
    return {
        "target_candidate_rows": 1400,
        "target_pair_rows": 1000,
        "target_intervention_rows": 60,
        "focus": "mixed_risk, classification_unknown, broad_coverage",
        "adapter_priority": "medium",
    }


def scenario_counts(rows: Sequence[Dict[str, str]]) -> Dict[str, int]:
    counts = {
        "risk_high_loading": 0,
        "risk_voltage": 0,
        "risk_normal": 0,
        "transfer_rich": 0,
        "transfer_tight": 0,
        "margin_low": 0,
        "margin_medium": 0,
        "margin_high": 0,
        "shortlist_small": 0,
        "shortlist_ge4": 0,
        "hard_seed": 0,
        "accepted_success": 0,
        "accepted_failure": 0,
        "rejected_by_full_physics_gate": 0,
        "accepted_no_clear_gain": 0,
        "not_activated_or_rejected": 0,
    }
    for row in rows:
        risk = str(row.get("risk_bucket", "")).lower()
        transfer = str(row.get("transfer_bucket", "")).lower()
        margin = str(row.get("margin_bucket", "")).lower()
        shortlist_bucket = str(row.get("shortlist_bucket", "")).lower()
        hard = str(row.get("hard_seed_bucket", "")).lower()
        outcome = str(row.get("outcome_category", "")).lower()
        shortlist_size = int(to_float(row.get("shortlist_size"), 0))
        accepted = to_bool(row.get("accepted_by_mode"))
        success = to_bool(row.get("local_success"))

        counts["risk_high_loading"] += int("high_loading" in risk)
        counts["risk_voltage"] += int("voltage" in risk)
        counts["risk_normal"] += int("normal" in risk)
        counts["transfer_rich"] += int("transfer_rich" in transfer)
        counts["transfer_tight"] += int("transfer_tight" in transfer)
        counts["margin_low"] += int("low" in margin)
        counts["margin_medium"] += int("medium" in margin)
        counts["margin_high"] += int("high" in margin)
        counts["shortlist_small"] += int(shortlist_size <= 3 or "small" in shortlist_bucket or "le" in shortlist_bucket)
        counts["shortlist_ge4"] += int(shortlist_size >= 4 or "ge4" in shortlist_bucket)
        counts["hard_seed"] += int("hard" in hard and "non" not in hard)
        counts["accepted_success"] += int(accepted and success)
        counts["accepted_failure"] += int(accepted and not success)
        counts["rejected_by_full_physics_gate"] += int("rejected_by_full_physics_gate" in outcome)
        counts["accepted_no_clear_gain"] += int("no_clear" in outcome and accepted)
        counts["not_activated_or_rejected"] += int(not accepted)
    return counts


def coverage_score(counts: Dict[str, int], min_rows: int) -> float:
    required = [
        "risk_high_loading",
        "risk_voltage",
        "risk_normal",
        "margin_low",
        "margin_medium",
        "margin_high",
        "shortlist_small",
        "shortlist_ge4",
        "accepted_success",
        "accepted_failure",
        "rejected_by_full_physics_gate",
        "not_activated_or_rejected",
    ]
    covered = sum(1 for key in required if counts.get(key, 0) >= min_rows)
    return covered / len(required)


def missing_scenarios(counts: Dict[str, int], min_rows: int) -> str:
    missing = [key for key, value in counts.items() if key not in {"hard_seed"} and value < min_rows]
    return ";".join(missing)


def training_strategy(existing_rows: int, success_rows: int, reject_rows: int, score: float) -> str:
    if existing_rows >= 80 and success_rows >= 15 and reject_rows >= 15 and score >= 0.65:
        return "ready_after_full_pair_dataset_for_feeder_lora_adapter"
    if existing_rows >= 30 and success_rows > 0 and reject_rows > 0:
        return "ready_for_shadow_intervention_classifier_but_needs_pair_dataset"
    if existing_rows == 0:
        return "needs_full_physics_pair_generation_before_training"
    return "needs_more_balanced_success_failure_samples"


def should_reject_intervention(row: Dict[str, str]) -> bool:
    accepted = to_bool(row.get("accepted_by_mode"))
    success = to_bool(row.get("local_success"))
    outcome = str(row.get("outcome_category", "")).lower()
    return (not accepted) or ("rejected_by_full_physics_gate" in outcome) or (accepted and not success)


def command_for_feeder(
    feeder_group: str,
    args: argparse.Namespace,
    output_dir: Path,
) -> str:
    feeder_data_dir = Path(args.converted_root) / feeder_group
    sample_dir = output_dir / "sample_banks" / feeder_group
    return " ".join(
        [
            str(args.builder_python),
            "DN_Maintenance/dataset/run_llm_sample_bank_pipeline.py",
            "--output-dir",
            str(sample_dir),
            "--data-dir",
            str(feeder_data_dir),
            "--system-name",
            "converted_feeder_group",
            "--feeder-group-id",
            feeder_group,
            "--teacher-ckpt",
            str(args.teacher_ckpt),
            "--train-seeds",
            *[str(seed) for seed in args.train_seeds],
            "--hard-seeds",
            *[str(seed) for seed in args.hard_seeds],
            "--tasks-per-case",
            str(args.tasks_per_case),
            "--candidates-per-task",
            str(args.candidates_per_task),
            "--max-pairs-per-task",
            str(args.max_pairs_per_task),
            "--preference-policy",
            "safety_first",
        ]
    )


def train_command_for_feeder(feeder_group: str, args: argparse.Namespace, output_dir: Path) -> str:
    sample_dir = output_dir / "sample_banks" / feeder_group
    raw_dataset = sample_dir / "raw_critic_dataset" / "dataset" / "critic_v2_dataset.csv"
    model_dir = output_dir / "models" / feeder_group / "critic_lora"
    pythonpath = f"{PROJECT_ROOT}:{DN_ROOT}"
    return " ".join(
        [
            f"PYTHONPATH={pythonpath}",
            str(args.trainer_python),
            "LLM_GP_Project/train_contrastive_discriminator.py",
            "--data-path",
            str(raw_dataset),
            "--output-dir",
            str(model_dir),
            "--dataset-format",
            "critic_v2_multitask",
            "--epochs",
            "3",
            "--use-multihead-risk",
            "--gradient-checkpointing",
        ]
    )


def main() -> int:
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    source_run_dir = Path(args.source_run_dir) if args.source_run_dir else latest_report_dir(DEFAULT_SOURCE_GLOB)
    output_dir = Path(args.output_dir) if args.output_dir else REPORTS_ROOT / f"feederwise_llm_sample_preparation_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    decisions = read_csv_rows(source_run_dir / "planner" / "fixed_gate_feeder_decisions.csv")
    interventions = read_csv_rows(source_run_dir / "conditional" / "sidecar_interventions_after_gate.csv")
    planner_rows = read_csv_rows(source_run_dir / "planner" / "planner_level_results.csv")
    converted_root = Path(args.converted_root)
    feeder_dirs = sorted(
        [path.name for path in converted_root.iterdir() if path.is_dir() and path.name.startswith("馈线组")],
        key=feeder_sort_key,
    )

    decision_by_feeder = {row.get("feeder_group", ""): row for row in decisions}
    rows_by_feeder: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in interventions:
        rows_by_feeder[row.get("feeder_group", "")].append(row)
    planner_by_feeder: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in planner_rows:
        planner_by_feeder[row.get("feeder_group", "")].append(row)

    inventory_rows: List[Dict[str, Any]] = []
    coverage_rows: List[Dict[str, Any]] = []
    quota_rows: List[Dict[str, Any]] = []
    job_rows: List[Dict[str, Any]] = []
    training_rows: List[Dict[str, Any]] = []
    starter_rows: List[Dict[str, Any]] = []

    total_success = 0
    total_reject_or_failure = 0
    feeder_type_counter: Counter[str] = Counter()

    for feeder_group in feeder_dirs:
        decision = decision_by_feeder.get(feeder_group, {})
        feeder_type = decision.get("feeder_type") or (
            rows_by_feeder[feeder_group][0].get("feeder_type") if rows_by_feeder[feeder_group] else "unknown"
        )
        feeder_type_counter[feeder_type] += 1
        rows = rows_by_feeder.get(feeder_group, [])
        counts = scenario_counts(rows)
        score = coverage_score(counts, args.min_scenario_rows)
        accepted_rows = sum(1 for row in rows if to_bool(row.get("accepted_by_mode")))
        success_rows = counts["accepted_success"]
        reject_or_failure_rows = sum(1 for row in rows if should_reject_intervention(row))
        total_success += success_rows
        total_reject_or_failure += reject_or_failure_rows

        quota = type_quota(feeder_type)
        candidate_deficit = max(int(quota["target_candidate_rows"]) - len(rows) * 3, 0)
        intervention_deficit = max(int(quota["target_intervention_rows"]) - len(rows), 0)
        pair_deficit = max(int(quota["target_pair_rows"]) - len(rows) * 2, 0)
        strategy = training_strategy(len(rows), success_rows, reject_or_failure_rows, score)

        inventory_rows.append(
            {
                "feeder_group": feeder_group,
                "feeder_type": feeder_type,
                "converted_data_dir": str(converted_root / feeder_group),
                "converted_data_exists": (converted_root / feeder_group).exists(),
                "formal_run_rows": len(planner_by_feeder.get(feeder_group, [])),
                "intervention_rows": len(rows),
                "accepted_rows": accepted_rows,
                "success_rows": success_rows,
                "reject_or_failure_rows": reject_or_failure_rows,
                "safety_not_worse": decision.get("safety_not_worse", ""),
                "reward_delta": decision.get("reward_delta", ""),
                "line_overloads_delta": decision.get("line_overloads_delta", ""),
                "max_loading_delta": decision.get("max_loading_delta", ""),
                "voltage_delta": decision.get("voltage_delta", ""),
                "rerank_success_rate": decision.get("rerank_success_rate", ""),
                "coverage_score": round(score, 4),
                "training_readiness": strategy,
            }
        )
        coverage_row = {
            "feeder_group": feeder_group,
            "feeder_type": feeder_type,
            "coverage_score": round(score, 4),
            "missing_scenarios": missing_scenarios(counts, args.min_scenario_rows),
        }
        coverage_row.update(counts)
        coverage_rows.append(coverage_row)
        quota_rows.append(
            {
                "feeder_group": feeder_group,
                "feeder_type": feeder_type,
                "target_candidate_rows": quota["target_candidate_rows"],
                "target_pair_rows": quota["target_pair_rows"],
                "target_intervention_rows": quota["target_intervention_rows"],
                "current_intervention_rows": len(rows),
                "candidate_row_deficit_proxy": candidate_deficit,
                "pair_row_deficit_proxy": pair_deficit,
                "intervention_row_deficit": intervention_deficit,
                "focus_scenarios": quota["focus"],
                "adapter_priority": quota["adapter_priority"],
                "recommended_train_seeds": " ".join(str(seed) for seed in args.train_seeds),
                "recommended_hard_seeds": " ".join(str(seed) for seed in args.hard_seeds),
                "recommended_expansion_seeds": " ".join(str(seed) for seed in args.expansion_seeds),
            }
        )
        job_rows.append(
            {
                "feeder_group": feeder_group,
                "feeder_type": feeder_type,
                "job_type": "build_sample_bank",
                "status": "planned",
                "command": command_for_feeder(feeder_group, args, output_dir),
                "expected_raw_dataset": str(output_dir / "sample_banks" / feeder_group / "raw_critic_dataset" / "dataset" / "critic_v2_dataset.csv"),
                "expected_sample_bank": str(output_dir / "sample_banks" / feeder_group / "sample_bank"),
            }
        )
        training_rows.append(
            {
                "feeder_group": feeder_group,
                "feeder_type": feeder_type,
                "recommended_training_mode": "shared_base_plus_feeder_lora_adapter",
                "training_readiness": strategy,
                "adapter_priority": quota["adapter_priority"],
                "minimum_gate_before_training": "balanced full-physics pair dataset exists and train/val split is feeder-local",
                "train_command_template": train_command_for_feeder(feeder_group, args, output_dir),
                "recommended_validation": "holdout seeds plus existing fixed-gate feeder decision metrics",
            }
        )

        for row in rows:
            accepted = to_bool(row.get("accepted_by_mode"))
            success = to_bool(row.get("local_success"))
            outcome = str(row.get("outcome_category", ""))
            should_reject = should_reject_intervention(row)
            starter_rows.append(
                {
                    "feeder_group": feeder_group,
                    "feeder_type": feeder_type,
                    "case_id": row.get("case_id", ""),
                    "seed": row.get("seed", ""),
                    "task_id": row.get("task_id", ""),
                    "shortlist_size": row.get("shortlist_size", ""),
                    "confidence": row.get("confidence", ""),
                    "top_vs_second_margin": row.get("top_vs_second_margin", ""),
                    "top_vs_backbone_margin": row.get("top_vs_backbone_margin", ""),
                    "original_candidate_id": row.get("original_candidate_id", ""),
                    "reranked_candidate_id": row.get("reranked_candidate_id", ""),
                    "accepted_by_mode": accepted,
                    "local_success": success,
                    "label_intervention_success": int(accepted and success),
                    "label_should_reject": int(should_reject),
                    "label_uncertain_or_low_gain": int((not success) and not should_reject),
                    "overload_improvement": row.get("overload_improvement", ""),
                    "max_loading_improvement": row.get("max_loading_improvement", ""),
                    "voltage_improvement": row.get("voltage_improvement", ""),
                    "reward_improvement": row.get("reward_improvement", ""),
                    "risk_bucket": row.get("risk_bucket", ""),
                    "transfer_bucket": row.get("transfer_bucket", ""),
                    "margin_bucket": row.get("margin_bucket", ""),
                    "shortlist_bucket": row.get("shortlist_bucket", ""),
                    "outcome_category": outcome,
                    "source_run_dir": str(source_run_dir),
                }
            )

    write_csv_rows(output_dir / "tables" / "feeder_existing_signal_inventory.csv", inventory_rows)
    write_csv_rows(output_dir / "tables" / "scenario_coverage_by_feeder.csv", coverage_rows)
    write_csv_rows(output_dir / "tables" / "feeder_sample_quota.csv", quota_rows)
    write_csv_rows(output_dir / "tables" / "sample_generation_jobs.csv", job_rows)
    write_csv_rows(output_dir / "tables" / "train_strategy_by_feeder.csv", training_rows)
    write_csv_rows(output_dir / "tables" / "intervention_supervision_seed.csv", starter_rows)

    queue_path = output_dir / "run_sample_generation_queue.sh"
    queue_path.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n\n"
        + "\n".join(row["command"] for row in job_rows)
        + "\n",
        encoding="utf-8",
    )
    queue_path.chmod(0o755)

    summary = {
        "method_name": METHOD_NAME,
        "source_run_dir": str(source_run_dir),
        "output_dir": str(output_dir),
        "converted_feeder_count": len(feeder_dirs),
        "feeders_with_existing_intervention_rows": sum(1 for row in inventory_rows if int(row["intervention_rows"]) > 0),
        "existing_intervention_rows": len(starter_rows),
        "existing_success_rows": total_success,
        "existing_reject_or_failure_rows": total_reject_or_failure,
        "feeder_type_breakdown": dict(feeder_type_counter),
        "train_strategy_breakdown": dict(Counter(row["training_readiness"] for row in training_rows)),
        "critical_boundary": [
            "This is a sample-preparation and training-plan ledger, not a claim that all feeder-wise LLMs are already trained.",
            "Converted/simplified feeders are not actual engineering validation data.",
            "Progress critic remains a safe-shortlist sidecar/process verifier, not a global planner.",
        ],
        "generated_files": {
            "inventory": str(output_dir / "tables" / "feeder_existing_signal_inventory.csv"),
            "coverage": str(output_dir / "tables" / "scenario_coverage_by_feeder.csv"),
            "quota": str(output_dir / "tables" / "feeder_sample_quota.csv"),
            "jobs": str(output_dir / "tables" / "sample_generation_jobs.csv"),
            "starter_supervision": str(output_dir / "tables" / "intervention_supervision_seed.csv"),
            "training_strategy": str(output_dir / "tables" / "train_strategy_by_feeder.csv"),
            "queue_script": str(queue_path),
        },
    }
    write_json(output_dir / "feederwise_llm_sample_preparation_summary.json", summary)

    report = f"""# 馈线级 LLM 样本制备计划

## 结论先行

本报告把 44 个 converted/simplified 馈线组拆成逐馈线的样本制备任务。当前阶段的结论不是“44 个馈线 LLM 已训练完成”，而是：

1. 已从正式 44 馈线 full-flow 结果中抽取 sidecar 介入监督种子样本。
2. 已为每个馈线组建立样本配额、场景覆盖缺口和训练策略。
3. 已生成逐馈线样本制备命令队列。
4. 后续应先补齐 full-physics 标注的候选偏好对，再训练共享底座 + 馈线 LoRA/adapter。

## 为什么不能直接训练 44 个完整大模型

每条馈线独立训练一个完整 LLM 会带来三个风险：样本不足、过拟合、不同馈线之间知识无法迁移。更稳妥的工程路线是：

- 先训练一个多馈线共享的 progress critic；
- 再对样本充足或结构特殊的馈线训练 feeder-specific LoRA/adapter；
- 对样本不足的馈线，先继续制备样本，不直接声称模型已足够可靠。

## 当前已有监督信号

- 来源目录：`{source_run_dir}`
- converted feeder 数量：{len(feeder_dirs)}
- 已有 intervention 监督行数：{len(starter_rows)}
- success 行数：{total_success}
- reject/failure 行数：{total_reject_or_failure}
- 有 sidecar intervention 记录的馈线数：{summary['feeders_with_existing_intervention_rows']}

这些样本适合先训练或评估“sidecar 介入是否成功 / 是否应拒绝”的风险识别能力；但还不足以替代完整的候选对偏好数据。

## 样本制备目标

每条馈线至少覆盖以下场景：

- high-loading / voltage-risk / normal cases
- transfer-rich / transfer-tight cases
- low / medium / high margin cases
- shortlist 小、shortlist >= 4 cases
- sidecar 成功介入、失败介入、被 full physics gate 拒绝的 case
- hard seed 与普通 seed

## 训练路线

1. 使用 `run_sample_generation_queue.sh` 逐馈线生成 critic_v2 数据集。
2. 先训练共享多馈线 progress critic。
3. 对样本量和场景覆盖达标的馈线训练 feeder-specific LoRA/adapter。
4. 每个 feeder adapter 必须用独立 holdout seeds 做验证。
5. LLM 仍只作为 safe shortlist 内 sidecar / process verifier，不进入全局 planner 或全局 veto。

## 已生成文件

- `tables/feeder_existing_signal_inventory.csv`
- `tables/scenario_coverage_by_feeder.csv`
- `tables/feeder_sample_quota.csv`
- `tables/sample_generation_jobs.csv`
- `tables/train_strategy_by_feeder.csv`
- `tables/intervention_supervision_seed.csv`
- `run_sample_generation_queue.sh`

## 下一步执行顺序

建议按优先级先做：

1. heavy_load / high_loading_complex / structural_complexity：安全收益最敏感，优先制备。
2. transfer_rich：重点补 safety-reward tradeoff 样本。
3. transfer_tight / light_load：重点补“保持沉默、不介入”的样本，避免 LLM 误介入。

"""
    (output_dir / "feederwise_llm_sample_preparation_report.md").write_text(report, encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
