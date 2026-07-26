#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量运行已转换馈线组的检修编排测验，并输出统一汇总。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from migrate_402_strategy_to_feeder_groups import _run_simulation_for_bundle, _summarize_bundle_outputs
from task_definition import build_task_definition_metadata
from utils.feeder_group_bundle import natural_sort_key


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="批量测验馈线组检修编排")
    parser.add_argument(
        "--bundle-root",
        default=str(PROJECT_ROOT / "data" / "converted_feeder_groups"),
        help="已转换馈线组 bundle 根目录",
    )
    parser.add_argument(
        "--groups",
        nargs="*",
        default=None,
        help="只运行指定馈线组，例如 馈线组1 馈线组13",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=10,
        help="每个馈线组的调度搜索步数，默认 10",
    )
    parser.add_argument(
        "--base-nodes",
        type=int,
        default=15,
        help="402 基线的节点检修任务数",
    )
    parser.add_argument(
        "--base-lines",
        type=int,
        default=30,
        help="402 基线的线路检修任务数",
    )
    parser.add_argument(
        "--base-switches",
        type=int,
        default=20,
        help="402 基线的开关检修任务数",
    )
    parser.add_argument(
        "--max-nodes",
        type=int,
        default=60,
        help="节点任务数上限",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=120,
        help="线路任务数上限",
    )
    parser.add_argument(
        "--max-switches",
        type=int,
        default=60,
        help="开关任务数上限",
    )
    parser.add_argument(
        "--enable-llm",
        action="store_true",
        help="启用基础 LLM 预测服务；默认关闭以便批量测验",
    )
    parser.add_argument(
        "--use-lora-finetuned",
        action="store_true",
        help="启用 LoRA 判别器",
    )
    parser.add_argument(
        "--lora-model-path",
        default="../LLM_GP_Project/checkpoints/contrastive_discriminator/best_model",
        help="LoRA 判别器路径",
    )
    parser.add_argument(
        "--only-missing",
        action="store_true",
        help="只运行尚未产生 maintenance_plan.csv 的馈线组",
    )
    parser.add_argument(
        "--summary-name",
        default="batch_eval_summary",
        help="汇总文件名前缀，不含扩展名",
    )
    return parser.parse_args()


def discover_bundle_dirs(bundle_root: Path) -> List[Path]:
    bundle_dirs = [
        path
        for path in bundle_root.iterdir()
        if path.is_dir() and (path / "conversion_summary.json").exists()
    ]
    bundle_dirs.sort(key=lambda path: natural_sort_key(path.name))
    return bundle_dirs


def load_conversion_summary(bundle_dir: Path) -> Dict[str, object]:
    summary_path = bundle_dir / "conversion_summary.json"
    return json.loads(summary_path.read_text(encoding="utf-8"))


def main() -> int:
    args = parse_args()
    bundle_root = Path(args.bundle_root)
    if not bundle_root.exists():
        print(f"bundle 根目录不存在: {bundle_root}")
        return 1

    bundle_dirs = discover_bundle_dirs(bundle_root)
    if args.groups:
        selected = set(args.groups)
        bundle_dirs = [path for path in bundle_dirs if path.name in selected]

    if not bundle_dirs:
        print("没有找到可测验的馈线组 bundle。")
        return 1

    if args.use_lora_finetuned:
        print("调度模式: LoRA 判别器增强")
    elif args.enable_llm:
        print("调度模式: 基础 LLM 预测")
    else:
        print("调度模式: 纯规则/潮流批量测验（默认，不加载大模型）")

    summary_rows: List[Dict[str, object]] = []
    simulated_count = 0

    for bundle_dir in bundle_dirs:
        print(f"\n=== 批量测验 {bundle_dir.name} ===")
        conversion_summary = load_conversion_summary(bundle_dir)
        row: Dict[str, object] = {
            "group_name": bundle_dir.name,
            "converted": True,
            "simulated": False,
            "skipped": False,
            **build_task_definition_metadata(eval_window_days=7, planning_horizon_days=30),
            **conversion_summary,
        }

        plan_exists = (bundle_dir / "maintenance_plan.csv").exists()
        if args.only_missing and plan_exists:
            row.update(_summarize_bundle_outputs(bundle_dir))
            row["simulated"] = True
            row["skipped"] = True
            summary_rows.append(row)
            print("已跳过: 已存在测验输出")
            continue

        try:
            simulation_summary = _run_simulation_for_bundle(bundle_dir, args)
            row.update(simulation_summary)
            row["simulated"] = True
            simulated_count += 1
            print(
                f"已完成: tasks={simulation_summary.get('generated_task_count', 0)}, "
                f"best_reward={simulation_summary.get('best_reward')}, "
                f"plan_rows={simulation_summary.get('planned_task_count', 0)}"
            )
        except Exception as exc:
            row["error"] = str(exc)
            print(f"{bundle_dir.name} 测验失败: {exc}")

        summary_rows.append(row)

    summary_json = bundle_root / f"{args.summary_name}.json"
    summary_csv = bundle_root / f"{args.summary_name}.csv"
    summary_json.write_text(
        json.dumps(summary_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    fieldnames = sorted({key for row in summary_rows for key in row.keys()})
    with summary_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    success_rows = [row for row in summary_rows if row.get("simulated") and not row.get("error")]
    print("\n=== 批量测验完成 ===")
    print(f"馈线组总数: {len(summary_rows)}")
    print(f"本轮实际运行: {simulated_count}")
    print(f"成功完成: {len(success_rows)}")
    print(f"汇总 JSON: {summary_json}")
    print(f"汇总 CSV: {summary_csv}")

    return 0 if len(success_rows) == len(summary_rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
