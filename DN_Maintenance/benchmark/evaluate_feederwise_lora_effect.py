#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate feeder-specific LoRA critics on held-out full-physics pair labels.

This is a sample/candidate-level effect test.  It does not replace planner-level
benchmarking, but it checks whether a feeder-specific critic ranks the
full-physics-preferred candidate above the rejected candidate on held-out pairs.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
LLM_ROOT = REPO_ROOT / "LLM_GP_Project"
for path in (REPO_ROOT, LLM_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from contrastive_discriminator_service import ContrastiveDiscriminatorService  # noqa: E402


DEFAULT_FEEDERS = ["馈线组1", "馈线组2", "馈线组28"]
RISK_HEADS = ("convergence_risk", "voltage_risk", "overload_risk", "schedule_conflict_risk")
RISK_TARGET_SUFFIX = {
    "convergence_risk": "convergence_risk_target",
    "voltage_risk": "voltage_risk_target",
    "overload_risk": "overload_risk_target",
    "schedule_conflict_risk": "schedule_conflict_target",
}


def _json_loads(value: Any, default: Any) -> Any:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return default
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(str(value))
    except Exception:
        return default


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _batched(seq: Sequence[Any], batch_size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(seq), batch_size):
        yield seq[start : start + batch_size]


def _to_float_array(values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    return arr


def _extract_scores(outputs: Dict[str, Any], service: ContrastiveDiscriminatorService) -> Dict[str, np.ndarray]:
    extracted = {"raw_total_score": _to_float_array(outputs["raw_total_score"])}
    if getattr(service, "multihead_enabled", False):
        for key in RISK_HEADS:
            extracted[key] = _to_float_array(outputs[key])
        return extracted

    # Legacy checkpoints do not expose v2 risk heads.  We still expose a coarse
    # convergence proxy so the report can explain why risk-head MAE is omitted.
    if "converged_prob" in outputs:
        extracted["legacy_convergence_risk_proxy"] = 1.0 - _to_float_array(outputs["converged_prob"])
    if "predicted_voltage" in outputs:
        extracted["legacy_voltage_proxy"] = _to_float_array(outputs["predicted_voltage"])
    return extracted


def _predict(
    service: ContrastiveDiscriminatorService,
    prompts: List[str],
    features: List[List[float]],
    batch_size: int,
    max_seq_len: int,
) -> Dict[str, np.ndarray]:
    chunks: Dict[str, List[np.ndarray]] = {}
    for batch_prompts in _batched(prompts, batch_size):
        start = len(next(iter(chunks.values()))[0]) if False and chunks else 0
        # Use positional slicing to keep structured features aligned.
        batch_start = prompts.index(batch_prompts[0])
        batch_end = batch_start + len(batch_prompts)
        batch_features = features[batch_start:batch_end]
        outputs = service.predict_heads(
            list(batch_prompts),
            structured_features=batch_features,
            max_len=max_seq_len,
        )
        extracted = _extract_scores(outputs, service)
        for key, value in extracted.items():
            chunks.setdefault(key, []).append(value)
    return {key: np.concatenate(values, axis=0) for key, values in chunks.items()}


def _predict_ordered(
    service: ContrastiveDiscriminatorService,
    prompts: List[str],
    features: List[List[float]],
    batch_size: int,
    max_seq_len: int,
) -> Dict[str, np.ndarray]:
    chunks: Dict[str, List[np.ndarray]] = {}
    for start in range(0, len(prompts), batch_size):
        end = start + batch_size
        outputs = service.predict_heads(
            prompts[start:end],
            structured_features=features[start:end],
            max_len=max_seq_len,
        )
        extracted = _extract_scores(outputs, service)
        for key, value in extracted.items():
            chunks.setdefault(key, []).append(value)
    return {key: np.concatenate(values, axis=0) for key, values in chunks.items()}


def _load_dataset(sample_root: Path, feeder: str, split: str) -> Tuple[Path, pd.DataFrame]:
    dataset_dir = sample_root / "sample_banks" / feeder / "raw_critic_dataset" / "dataset"
    split_path = dataset_dir / f"critic_v2_dataset_{split}.csv"
    if not split_path.exists():
        split_path = dataset_dir / "critic_v2_dataset.csv"
    if not split_path.exists():
        raise FileNotFoundError(f"dataset not found for {feeder}: {split_path}")
    return split_path, pd.read_csv(split_path)


def _checkpoint_path(sample_root: Path, feeder: str, model_subdir: str, tuned_model_template: str | None = None) -> Path:
    if tuned_model_template:
        return Path(tuned_model_template.format(feeder=feeder)).resolve()
    return sample_root / "models" / feeder / model_subdir / "best_model"


def _evaluate_service_on_feeder(
    service: ContrastiveDiscriminatorService,
    model_label: str,
    feeder: str,
    dataset_path: Path,
    df: pd.DataFrame,
    batch_size: int,
    max_seq_len: int,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    prompts: List[str] = []
    features: List[List[float]] = []
    for _, row in df.iterrows():
        prompts.append(str(row["preferred_prompt"]))
        features.append(_json_loads(row.get("preferred_numeric_vector_json"), []))
        prompts.append(str(row["rejected_prompt"]))
        features.append(_json_loads(row.get("rejected_numeric_vector_json"), []))

    outputs = _predict_ordered(service, prompts, features, batch_size=batch_size, max_seq_len=max_seq_len)

    detail_rows: List[Dict[str, Any]] = []
    risk_abs_errors: Dict[str, List[float]] = {key: [] for key in RISK_HEADS if key in outputs}
    safety_direction_hits: Dict[str, List[float]] = {key: [] for key in RISK_HEADS if key in outputs}

    pair_hits: List[float] = []
    pair_ties: List[float] = []
    margins: List[float] = []
    weighted_hits_num = 0.0
    weighted_hits_den = 0.0

    for idx, row in df.iterrows():
        pref_idx = 2 * idx
        rej_idx = pref_idx + 1
        pref_score = float(outputs["raw_total_score"][pref_idx])
        rej_score = float(outputs["raw_total_score"][rej_idx])
        margin = pref_score - rej_score
        hit = 1.0 if margin > 0 else 0.0
        tie = 1.0 if abs(margin) <= 1e-8 else 0.0
        strength = float(row.get("pair_strength", 1.0) or 1.0)

        pair_hits.append(hit)
        pair_ties.append(tie)
        margins.append(margin)
        weighted_hits_num += hit * strength
        weighted_hits_den += strength

        detail: Dict[str, Any] = {
            "feeder_group_id": feeder,
            "model_label": model_label,
            "dataset_path": str(dataset_path),
            "case_id": row.get("case_id", ""),
            "task_id": row.get("task_id", ""),
            "preferred_candidate_id": row.get("preferred_candidate_id", ""),
            "rejected_candidate_id": row.get("rejected_candidate_id", ""),
            "pair_strength": strength,
            "hard_negative_type": row.get("hard_negative_type", ""),
            "preferred_score": pref_score,
            "rejected_score": rej_score,
            "score_margin": margin,
            "pair_correct": hit,
            "pair_tie": tie,
            "reward_delta": row.get("reward_delta", np.nan),
            "convergence_delta": row.get("convergence_delta", np.nan),
            "voltage_delta": row.get("voltage_delta", np.nan),
            "overload_delta": row.get("overload_delta", np.nan),
        }

        for head in RISK_HEADS:
            if head not in outputs:
                continue
            target_suffix = RISK_TARGET_SUFFIX[head]
            pref_target = float(row.get(f"preferred_{target_suffix}", np.nan))
            rej_target = float(row.get(f"rejected_{target_suffix}", np.nan))
            pref_pred = float(outputs[head][pref_idx])
            rej_pred = float(outputs[head][rej_idx])
            detail[f"preferred_{head}_pred"] = pref_pred
            detail[f"rejected_{head}_pred"] = rej_pred
            detail[f"preferred_{head}_target"] = pref_target
            detail[f"rejected_{head}_target"] = rej_target
            if np.isfinite(pref_target):
                risk_abs_errors[head].append(abs(pref_pred - pref_target))
            if np.isfinite(rej_target):
                risk_abs_errors[head].append(abs(rej_pred - rej_target))
            if np.isfinite(pref_target) and np.isfinite(rej_target) and abs(pref_target - rej_target) > 1e-8:
                # Lower risk is better.
                target_pref_better = pref_target < rej_target
                pred_pref_better = pref_pred < rej_pred
                safety_direction_hits[head].append(1.0 if target_pref_better == pred_pref_better else 0.0)

        detail_rows.append(detail)

    summary: Dict[str, Any] = {
        "feeder_group_id": feeder,
        "model_label": model_label,
        "dataset_path": str(dataset_path),
        "sample_count": int(len(df)),
        "multihead_enabled": bool(getattr(service, "multihead_enabled", False)),
        "pair_accuracy": float(np.mean(pair_hits)) if pair_hits else np.nan,
        "weighted_pair_accuracy": float(weighted_hits_num / weighted_hits_den) if weighted_hits_den else np.nan,
        "tie_rate": float(np.mean(pair_ties)) if pair_ties else np.nan,
        "mean_score_margin": float(np.mean(margins)) if margins else np.nan,
        "median_score_margin": float(np.median(margins)) if margins else np.nan,
        "positive_margin_count": int(np.sum(np.asarray(margins) > 0)),
        "negative_margin_count": int(np.sum(np.asarray(margins) < 0)),
    }
    for head, errors in risk_abs_errors.items():
        summary[f"{head}_mae"] = float(np.mean(errors)) if errors else np.nan
    for head, hits in safety_direction_hits.items():
        summary[f"{head}_direction_accuracy"] = float(np.mean(hits)) if hits else np.nan
    if any(f"{head}_mae" in summary for head in RISK_HEADS):
        values = [summary.get(f"{head}_mae") for head in RISK_HEADS]
        values = [v for v in values if v is not None and np.isfinite(v)]
        summary["risk_head_mae_mean"] = float(np.mean(values)) if values else np.nan
    else:
        summary["risk_head_mae_mean"] = np.nan

    return pd.DataFrame(detail_rows), summary


def _release_service(service: Optional[ContrastiveDiscriminatorService]) -> None:
    if service is not None:
        del service
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _delta_summary(summary_df: pd.DataFrame, baseline_label: str, tuned_label: str) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for feeder, group in summary_df.groupby("feeder_group_id"):
        baseline = group[group["model_label"] == baseline_label]
        tuned = group[group["model_label"] == tuned_label]
        if baseline.empty or tuned.empty:
            continue
        base = baseline.iloc[0]
        ft = tuned.iloc[0]
        row = {
            "feeder_group_id": feeder,
            "sample_count": int(ft["sample_count"]),
            "base_pair_accuracy": float(base["pair_accuracy"]),
            "finetuned_pair_accuracy": float(ft["pair_accuracy"]),
            "pair_accuracy_delta": float(ft["pair_accuracy"] - base["pair_accuracy"]),
            "base_weighted_pair_accuracy": float(base["weighted_pair_accuracy"]),
            "finetuned_weighted_pair_accuracy": float(ft["weighted_pair_accuracy"]),
            "weighted_pair_accuracy_delta": float(ft["weighted_pair_accuracy"] - base["weighted_pair_accuracy"]),
            "base_mean_score_margin": float(base["mean_score_margin"]),
            "finetuned_mean_score_margin": float(ft["mean_score_margin"]),
            "mean_score_margin_delta": float(ft["mean_score_margin"] - base["mean_score_margin"]),
            "base_multihead_enabled": bool(base["multihead_enabled"]),
            "finetuned_multihead_enabled": bool(ft["multihead_enabled"]),
            "finetuned_risk_head_mae_mean": float(ft["risk_head_mae_mean"])
            if np.isfinite(ft.get("risk_head_mae_mean", np.nan))
            else np.nan,
        }
        if row["pair_accuracy_delta"] > 0.0:
            row["sample_level_effect"] = "improved_ranking"
        elif row["pair_accuracy_delta"] == 0.0 and row["finetuned_pair_accuracy"] >= row["base_pair_accuracy"]:
            row["sample_level_effect"] = "ranking_not_worse"
        else:
            row["sample_level_effect"] = "ranking_worse"
        rows.append(row)
    return pd.DataFrame(rows)


def _write_report(
    output_dir: Path,
    sample_root: Path,
    baseline_ckpt: Path,
    summary_df: pd.DataFrame,
    delta_df: pd.DataFrame,
    split: str,
    skip_baseline: bool = False,
) -> None:
    report_path = output_dir / "feederwise_lora_effect_report.md"
    if skip_baseline:
        total = int(len(summary_df))
        tuned_acc = summary_df["pair_accuracy"].astype(float) if total else pd.Series(dtype=float)
        tuned_weighted = summary_df["weighted_pair_accuracy"].astype(float) if total else pd.Series(dtype=float)
        mean_tuned_acc = float(tuned_acc.mean()) if total else float("nan")
        median_tuned_acc = float(tuned_acc.median()) if total else float("nan")
        mean_weighted = float(tuned_weighted.mean()) if total else float("nan")
        good_055 = int((tuned_acc >= 0.55).sum()) if total else 0
        good_060 = int((tuned_acc >= 0.60).sum()) if total else 0
    else:
        improved = int((delta_df["pair_accuracy_delta"] > 0).sum()) if not delta_df.empty else 0
        not_worse = int((delta_df["pair_accuracy_delta"] >= 0).sum()) if not delta_df.empty else 0
        total = int(len(delta_df))
        mean_delta = float(delta_df["pair_accuracy_delta"].mean()) if total else float("nan")
        mean_weighted_delta = float(delta_df["weighted_pair_accuracy_delta"].mean()) if total else float("nan")

    lines = [
        "# Feeder-wise LoRA Effect Evaluation",
        "",
        "## Scope",
        "",
        "- Evaluation type: held-out sample/candidate-level effect test.",
        "- This is not a full planner-level or actual engineering validation.",
        "- Preferred/rejected labels come from safety-first full-physics sample construction.",
        f"- Dataset split: `{split}`.",
        f"- Sample root: `{sample_root}`.",
        f"- Baseline checkpoint: `{baseline_ckpt}`.",
        "",
        "## Overall Result",
        "",
    ]
    if skip_baseline:
        lines.extend(
            [
                "- Evaluation mode: tuned-only GLM feeder-specific critic validation.",
                f"- Feeders evaluated: {total}.",
                f"- Mean tuned pair accuracy: {mean_tuned_acc:.4f}.",
                f"- Median tuned pair accuracy: {median_tuned_acc:.4f}.",
                f"- Mean tuned weighted pair accuracy: {mean_weighted:.4f}.",
                f"- Feeders with pair accuracy >= 0.55: {good_055}/{total}.",
                f"- Feeders with pair accuracy >= 0.60: {good_060}/{total}.",
                "",
                "## Feeder Summary",
                "",
                "| feeder | tuned acc | tuned weighted | mean margin | median margin | risk MAE | samples |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for _, row in summary_df.iterrows():
            lines.append(
                "| {feeder} | {acc:.3f} | {weighted:.3f} | {mean_margin:.3f} | {median_margin:.3f} | {mae:.3f} | {samples} |".format(
                    feeder=row["feeder_group_id"],
                    acc=row["pair_accuracy"],
                    weighted=row["weighted_pair_accuracy"],
                    mean_margin=row["mean_score_margin"],
                    median_margin=row["median_score_margin"],
                    mae=row["risk_head_mae_mean"] if np.isfinite(row["risk_head_mae_mean"]) else float("nan"),
                    samples=int(row["sample_count"]),
                )
            )
    else:
        lines.extend(
            [
                f"- Feeders evaluated: {total}.",
                f"- Feeders with improved pair ranking accuracy: {improved}/{total}.",
                f"- Feeders with non-worse pair ranking accuracy: {not_worse}/{total}.",
                f"- Mean pair accuracy delta: {mean_delta:.4f}.",
                f"- Mean weighted pair accuracy delta: {mean_weighted_delta:.4f}.",
                "",
                "## Feeder Summary",
                "",
                "| feeder | base acc | tuned acc | delta | base weighted | tuned weighted | weighted delta | tuned risk MAE | effect |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for _, row in delta_df.iterrows():
            lines.append(
                "| {feeder} | {base:.3f} | {tuned:.3f} | {delta:+.3f} | {wbase:.3f} | {wtuned:.3f} | {wdelta:+.3f} | {mae:.3f} | {effect} |".format(
                    feeder=row["feeder_group_id"],
                    base=row["base_pair_accuracy"],
                    tuned=row["finetuned_pair_accuracy"],
                    delta=row["pair_accuracy_delta"],
                    wbase=row["base_weighted_pair_accuracy"],
                    wtuned=row["finetuned_weighted_pair_accuracy"],
                    wdelta=row["weighted_pair_accuracy_delta"],
                    mae=row["finetuned_risk_head_mae_mean"]
                    if np.isfinite(row["finetuned_risk_head_mae_mean"])
                    else float("nan"),
                    effect=row["sample_level_effect"],
                )
            )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- If tuned pair accuracy is higher, the feeder-specific critic is more often ranking the full-physics-preferred candidate above the rejected candidate on held-out pairs.",
            "- Weighted accuracy gives larger influence to stronger safety/reward gaps.",
            "- Risk-head MAE is only reported for the feeder-specific v2 multi-head critic; the legacy 402 checkpoint does not expose the same risk heads, so risk-head MAE is not directly comparable for the baseline.",
            "- A positive held-out pair result is necessary evidence that fine-tuning is useful, but the next step is still planner-level A/B testing inside safe shortlist + softshield/applicability gate.",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "evaluation_type": "heldout_candidate_pair_effect",
        "evaluation_mode": "tuned_only" if skip_baseline else "baseline_vs_tuned",
        "split": split,
        "sample_root": str(sample_root),
        "baseline_checkpoint": str(baseline_ckpt),
        "feeders_evaluated": total,
        "caveat": "candidate-level held-out evaluation, not full planner-level engineering validation",
        "model_summaries": summary_df.to_dict(orient="records"),
    }
    if skip_baseline:
        payload.update(
            {
                "mean_tuned_pair_accuracy": mean_tuned_acc,
                "median_tuned_pair_accuracy": median_tuned_acc,
                "mean_tuned_weighted_pair_accuracy": mean_weighted,
                "feeders_pair_accuracy_ge_055": good_055,
                "feeders_pair_accuracy_ge_060": good_060,
            }
        )
    else:
        payload.update(
            {
                "improved_pair_accuracy_feeders": improved,
                "not_worse_pair_accuracy_feeders": not_worse,
                "mean_pair_accuracy_delta": mean_delta,
                "mean_weighted_pair_accuracy_delta": mean_weighted_delta,
                "per_feeder": delta_df.to_dict(orient="records"),
            }
        )
    (output_dir / "feederwise_lora_effect_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-root",
        default="reports/feederwise_llm_sample_preparation_20260517_160803",
        help="Root directory produced by feeder-wise sample preparation.",
    )
    parser.add_argument("--feeders", nargs="*", default=DEFAULT_FEEDERS)
    parser.add_argument(
        "--baseline-ckpt",
        default="LLM_GP_Project/checkpoints/contrastive_discriminator/best_model",
    )
    parser.add_argument(
        "--model-subdir",
        default="critic_lora_safety_first_e1_init402",
        help="Subdirectory under models/<feeder>/ containing best_model.",
    )
    parser.add_argument(
        "--tuned-model-template",
        default=None,
        help="Optional Python format string for tuned checkpoint, e.g. '.../{feeder}/model/.../best_model'.",
    )
    parser.add_argument("--baseline-label", default="base_402_critic")
    parser.add_argument("--tuned-label", default="feeder_lora_safety_first")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--skip-baseline",
        action="store_true",
        help="Evaluate only tuned checkpoints. Use this when baseline and tuned heads/schemas differ.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

    sample_root = (REPO_ROOT / args.sample_root).resolve()
    baseline_ckpt = (REPO_ROOT / args.baseline_ckpt).resolve()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else REPO_ROOT / "reports" / f"feederwise_lora_effect_eval_{timestamp}"
    )
    _ensure_dir(output_dir)

    all_detail_frames: List[pd.DataFrame] = []
    all_summaries: List[Dict[str, Any]] = []

    for feeder in args.feeders:
        dataset_path, df = _load_dataset(sample_root, feeder, args.split)
        tuned_ckpt = _checkpoint_path(sample_root, feeder, args.model_subdir, args.tuned_model_template)
        if not tuned_ckpt.exists():
            raise FileNotFoundError(f"tuned checkpoint not found for {feeder}: {tuned_ckpt}")

        if not args.skip_baseline:
            print(f"[{feeder}] evaluating baseline: {baseline_ckpt}")
            baseline_service: Optional[ContrastiveDiscriminatorService] = ContrastiveDiscriminatorService(
                str(baseline_ckpt)
            )
            detail, summary = _evaluate_service_on_feeder(
                baseline_service,
                args.baseline_label,
                feeder,
                dataset_path,
                df,
                batch_size=args.batch_size,
                max_seq_len=args.max_seq_len,
            )
            all_detail_frames.append(detail)
            all_summaries.append(summary)
            _release_service(baseline_service)

        print(f"[{feeder}] evaluating tuned: {tuned_ckpt}")
        tuned_service: Optional[ContrastiveDiscriminatorService] = ContrastiveDiscriminatorService(str(tuned_ckpt))
        detail, summary = _evaluate_service_on_feeder(
            tuned_service,
            args.tuned_label,
            feeder,
            dataset_path,
            df,
            batch_size=args.batch_size,
            max_seq_len=args.max_seq_len,
        )
        all_detail_frames.append(detail)
        all_summaries.append(summary)
        _release_service(tuned_service)

    detail_df = pd.concat(all_detail_frames, ignore_index=True) if all_detail_frames else pd.DataFrame()
    summary_df = pd.DataFrame(all_summaries)
    delta_df = pd.DataFrame() if args.skip_baseline else _delta_summary(summary_df, args.baseline_label, args.tuned_label)

    detail_df.to_csv(output_dir / "pair_eval_results.csv", index=False, encoding="utf-8-sig")
    summary_df.to_csv(output_dir / "model_effect_summary.csv", index=False, encoding="utf-8-sig")
    delta_df.to_csv(output_dir / "feederwise_lora_effect_summary.csv", index=False, encoding="utf-8-sig")
    _write_report(output_dir, sample_root, baseline_ckpt, summary_df, delta_df, args.split, args.skip_baseline)

    print(f"wrote: {output_dir}")


if __name__ == "__main__":
    main()
