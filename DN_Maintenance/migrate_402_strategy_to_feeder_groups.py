#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把 402 节点上使用的检修编排流程迁移到 `data/Data_format_conversion/馈线组*`。

默认行为：
1. 把每个馈线组原始 Excel 转成当前环境可读的统一 bundle。
2. 如指定 `--simulate`，再对 bundle 运行同一套 `MaintenanceTaskSystem` 调度流程。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.feeder_group_bundle import convert_feeder_group_to_bundle, discover_feeder_groups, natural_sort_key
from task_definition import build_task_definition_metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="迁移 402 检修编排方法到所有馈线组")
    parser.add_argument(
        "--source-root",
        default=str(PROJECT_ROOT / "data" / "Data_format_conversion"),
        help="原始馈线组 Excel 根目录",
    )
    parser.add_argument(
        "--output-root",
        default=str(PROJECT_ROOT / "data" / "converted_feeder_groups"),
        help="转换后 bundle 输出目录",
    )
    parser.add_argument(
        "--groups",
        nargs="*",
        default=None,
        help="只处理指定馈线组，例如 馈线组1 馈线组13",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="覆盖已存在的 bundle 目录",
    )
    parser.add_argument(
        "--skip-conversion",
        action="store_true",
        help="跳过 Excel 转换，直接使用 output-root 下现有 bundle",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="转换完成后直接运行当前 402 的检修编排流程",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=30,
        help="每个馈线组的调度搜索步数，默认 30",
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
        "--use-lora-finetuned",
        action="store_true",
        help="调度时启用 LoRA 判别器",
    )
    parser.add_argument(
        "--enable-llm",
        action="store_true",
        help="调度时启用基础 LLM 预测服务；默认关闭以便批量测验",
    )
    parser.add_argument(
        "--lora-model-path",
        default="../LLM_GP_Project/checkpoints/contrastive_discriminator/best_model",
        help="LoRA 判别器路径",
    )
    return parser.parse_args()


def _cleanup_previous_run(bundle_dir: Path) -> None:
    for filename in [
        "task_library.json",
        "maintenance_plan.csv",
        "reward_history.csv",
        "detailed_reward_records.csv",
    ]:
        path = bundle_dir / filename
        if path.exists():
            path.unlink()


def _count_csv_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return sum(1 for _ in csv.DictReader(f))


def _summarize_bundle_outputs(bundle_dir: Path) -> Dict[str, object]:
    maintenance_plan = bundle_dir / "maintenance_plan.csv"
    reward_history = bundle_dir / "reward_history.csv"
    detailed_records = bundle_dir / "detailed_reward_records.csv"
    return {
        "maintenance_plan_exists": maintenance_plan.exists(),
        "planned_task_count": _count_csv_rows(maintenance_plan),
        "reward_history_rows": _count_csv_rows(reward_history),
        "detailed_record_rows": _count_csv_rows(detailed_records),
        "planning_run_summary_exists": (bundle_dir / "planning_run_summary.json").exists(),
    }


def _estimate_task_counts(
    bundle_dir: Path,
    base_nodes: int,
    base_lines: int,
    base_switches: int,
    max_nodes: int,
    max_lines: int,
    max_switches: int,
) -> Dict[str, int]:
    from utils.data_utils import load_network_data

    net, feeders, _, _, _ = load_network_data(str(bundle_dir))
    if net is None:
        raise RuntimeError(f"{bundle_dir} 的 bundle 数据加载失败")

    bus_scale = max(len(net.bus) / 402.0, 0.25)
    line_scale = max(len(net.line) / 403.0, 0.25)
    feeder_scale = max(len(feeders) / 4.0, 0.25)

    n_nodes = min(max_nodes, max(2, int(round(base_nodes * math.sqrt(bus_scale)))))
    n_lines = min(max_lines, max(4, int(round(base_lines * math.sqrt(line_scale)))))
    n_switches = min(max_switches, max(2, int(round(base_switches * math.sqrt(feeder_scale)))))
    return {
        "n_nodes": n_nodes,
        "n_lines": n_lines,
        "n_switches": n_switches,
        "bus_count": len(net.bus),
        "line_count": len(net.line),
        "switch_count": len(net.switch),
        "feeder_count": len(feeders),
    }


def _run_simulation_for_bundle(bundle_dir: Path, args: argparse.Namespace) -> Dict[str, object]:
    from main_application import MaintenanceTaskSystem

    _cleanup_previous_run(bundle_dir)
    task_counts = _estimate_task_counts(
        bundle_dir=bundle_dir,
        base_nodes=args.base_nodes,
        base_lines=args.base_lines,
        base_switches=args.base_switches,
        max_nodes=args.max_nodes,
        max_lines=args.max_lines,
        max_switches=args.max_switches,
    )

    llm_enabled = bool(args.enable_llm or args.use_lora_finetuned)
    system = MaintenanceTaskSystem(
        str(bundle_dir),
        use_lora_finetuned=args.use_lora_finetuned,
        lora_model_path=args.lora_model_path,
        enable_llm=llm_enabled,
    )
    tasks = system.generate_tasks(
        n_nodes=task_counts["n_nodes"],
        n_lines=task_counts["n_lines"],
        n_switches=task_counts["n_switches"],
        start_date="2025-05-01",
        planning_horizon_days=30,
    )
    result = system.run_simulation(
        tasks=tasks,
        search_steps=args.steps,
        eval_window_days=7,
        planning_horizon_days=30,
    )
    task_counts["generated_task_count"] = len(tasks)
    task_counts["llm_enabled"] = llm_enabled
    task_counts.update(build_task_definition_metadata(eval_window_days=7, planning_horizon_days=30))
    if result:
        task_counts["best_reward"] = result.get("best_reward")
        task_counts["total_reward"] = result.get("total_reward")
        task_counts["summary_json_path"] = result.get("summary_json_path")
        task_counts["summary_markdown_path"] = result.get("summary_markdown_path")
    task_counts.update(_summarize_bundle_outputs(bundle_dir))
    return task_counts


def main() -> int:
    args = parse_args()
    source_root = Path(args.source_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    if args.groups:
        selected = set(args.groups)
        feeder_dirs = [path for path in discover_feeder_groups(source_root) if path.name in selected]
        feeder_dirs.sort(key=lambda path: natural_sort_key(path.name))
    else:
        feeder_dirs = discover_feeder_groups(source_root)

    if not feeder_dirs:
        print("没有找到需要处理的馈线组目录。")
        return 1

    if args.simulate:
        if args.use_lora_finetuned:
            print("调度模式: LoRA 判别器增强")
        elif args.enable_llm:
            print("调度模式: 基础 LLM 预测")
        else:
            print("调度模式: 纯规则/潮流批量测验（默认，不加载大模型）")

    summary_rows: List[Dict[str, object]] = []

    for feeder_dir in feeder_dirs:
        bundle_dir = output_root / feeder_dir.name
        print(f"\n=== 处理 {feeder_dir.name} ===")

        if bundle_dir.exists() and args.force and not args.skip_conversion:
            shutil.rmtree(bundle_dir)

        try:
            if args.skip_conversion:
                summary_path = bundle_dir / "conversion_summary.json"
                if not summary_path.exists():
                    raise FileNotFoundError(f"{bundle_dir} 缺少 conversion_summary.json，无法跳过转换")
                conversion_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            else:
                conversion_summary = convert_feeder_group_to_bundle(feeder_dir, bundle_dir)
            row: Dict[str, object] = {
                "group_name": feeder_dir.name,
                "converted": True,
                **build_task_definition_metadata(eval_window_days=7, planning_horizon_days=30),
                **conversion_summary,
            }
            if args.skip_conversion:
                print(
                    f"已复用 bundle: buses={conversion_summary['bus_count']}, "
                    f"lines={conversion_summary['line_count']}, "
                    f"feeders={conversion_summary['feeder_count']}"
                )
            else:
                print(
                    f"已转换: buses={conversion_summary['bus_count']}, "
                    f"lines={conversion_summary['line_count']}, "
                    f"feeders={conversion_summary['feeder_count']}"
                )

            if args.simulate:
                simulation_summary = _run_simulation_for_bundle(bundle_dir, args)
                row.update(simulation_summary)
                row["simulated"] = True
                print(
                    f"已完成调度: tasks={simulation_summary['generated_task_count']}, "
                    f"best_reward={simulation_summary.get('best_reward')}"
                )
            else:
                row["simulated"] = False

            summary_rows.append(row)
        except Exception as exc:
            print(f"{feeder_dir.name} 处理失败: {exc}")
            summary_rows.append(
                {
                    "group_name": feeder_dir.name,
                    "converted": False,
                    "simulated": False,
                    **build_task_definition_metadata(eval_window_days=7, planning_horizon_days=30),
                    "error": str(exc),
                }
            )

    summary_json = output_root / "migration_summary.json"
    summary_json.write_text(
        json.dumps(summary_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if summary_rows:
        fieldnames = sorted({key for row in summary_rows for key in row.keys()})
        summary_csv = output_root / "migration_summary.csv"
        with summary_csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)

    success_count = sum(1 for row in summary_rows if row.get("converted"))
    print(f"\n完成: {success_count}/{len(summary_rows)} 个馈线组转换成功")
    print(f"汇总已写入: {summary_json}")
    return 0 if success_count == len(summary_rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
