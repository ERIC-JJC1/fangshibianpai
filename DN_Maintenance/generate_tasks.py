#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
独立的任务生成脚本
"""

import os
import sys
import json
import logging
from datetime import datetime

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.task_library import TaskLibrary
from utils.data_utils import load_network_data
from task_definition import (
    BENCHMARK_MODE,
    DEFAULT_EVAL_WINDOW_DAYS,
    TARGET_HORIZON_DAYS,
)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/generate_tasks.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def generate_maintenance_tasks(
    data_dir,
    n_nodes=3,
    n_lines=6,
    n_switches=1,
    start_date="2025-05-01",
    planning_horizon_days=TARGET_HORIZON_DAYS,
):
    """
    生成检修任务
    
    Args:
        data_dir: 数据目录路径
        n_nodes: 节点检修任务数量
        n_lines: 线路检修任务数量
        n_switches: 开关检修任务数量
        start_date: 开始日期
        planning_horizon_days: 正式计划时间范围（天）
    """
    print("=== 生成30天检修计划任务台账 ===")
    logger.info(f"开始生成检修任务: {n_nodes}个节点, {n_lines}个线路, {n_switches}个开关")
    
    # 确保日志目录存在
    os.makedirs(os.path.join(data_dir, 'logs'), exist_ok=True)
    
    try:
        # 加载网络数据
        net, feeders, feeder_map, inter_feeder_switch_map, load_data = load_network_data(data_dir)
        if net is None:
            logger.error("网络数据加载失败，无法生成任务")
            return False
        
        print(f"  - 网络数据加载成功: {len(net.bus)} 个节点, {len(net.line)} 条线路")
        print(f"  - 馈线信息: {len(feeders)} 个馈线")
        
        # 初始化任务库
        task_library = TaskLibrary(data_dir)
        
        # 生成任务
        tasks = task_library.generate_tasks(
            n_nodes=n_nodes,
            n_lines=n_lines,
            n_switches=n_switches,
            start_date=start_date,
            planning_horizon_days=planning_horizon_days,
        )
        
        if not tasks:
            logger.error("任务生成失败")
            return False
        
        # 显示生成的任务
        print(f"\n=== 生成的30天检修任务台账 ===")
        print(f"共生成 {len(tasks)} 个检修任务")
        print(
            f"当前主任务=30天检修计划编排，当前评测窗口={DEFAULT_EVAL_WINDOW_DAYS}天，benchmark_mode={BENCHMARK_MODE}"
        )
        print("\n详细任务信息:")
        
        for task in tasks:
            task_type = task.get('task_type')
            task_id = task.get('task_id')
            start_time = task.get('start_time')
            duration = task.get('duration_h')
            priority = task.get('priority')
            needs_transfer = task.get('needs_transfer')
            
            if task_type == 'node':
                node_id = task.get('node_id')
                node_name = task.get('node_name')
                print(f"任务ID: {task_id} | 类型: 节点 | 节点: {node_name}({node_id}) | 开始时间: {start_time} | 持续时间: {duration}小时 | 优先级: {priority} | 需要转供: {needs_transfer}")
            elif task_type == 'line':
                line_id = task.get('line_id')
                from_bus = task.get('from_bus')
                to_bus = task.get('to_bus')
                print(f"任务ID: {task_id} | 类型: 线路 | 线路: {line_id}({from_bus}→{to_bus}) | 开始时间: {start_time} | 持续时间: {duration}小时 | 优先级: {priority} | 需要转供: {needs_transfer}")
            elif task_type == 'switch':
                switch_id = task.get('switch_id')
                bus = task.get('bus')
                print(f"任务ID: {task_id} | 类型: 开关 | 开关: {switch_id}(母线{bus}) | 开始时间: {start_time} | 持续时间: {duration}小时 | 优先级: {priority} | 需要转供: {needs_transfer}")
        
        # 导出任务到CSV
        output_path = os.path.join(data_dir, 'task_library.csv')
        success = task_library.export_to_csv(output_path)
        if success:
            print(f"\n任务库已导出至: {output_path}")
            logger.info(f"任务库导出成功: {output_path}")
        else:
            logger.error("任务库导出失败")
        
        # 保存任务库到JSON
        json_path = os.path.join(data_dir, 'task_library.json')
        
        # 处理数据类型转换，将uint32转换为int
        def convert_uint32(obj):
            if isinstance(obj, list):
                return [convert_uint32(item) for item in obj]
            elif isinstance(obj, dict):
                return {k: convert_uint32(v) for k, v in obj.items()}
            elif hasattr(obj, '__class__') and obj.__class__.__name__ == 'uint32':
                return int(obj)
            else:
                return obj
        
        converted_tasks = convert_uint32(task_library.tasks)
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(converted_tasks, f, ensure_ascii=False, indent=2)
        print(f"任务库已保存至: {json_path}")
        logger.info(f"任务库保存成功: {json_path}")
        
        # 显示统计信息
        stats = task_library.get_statistics()
        print("\n=== 任务统计信息 ===")
        print(f"总任务数: {stats.get('total_tasks', 0)}")
        print(f"按类型统计: {stats.get('tasks_by_type', {})}")
        print(f"按优先级统计: {stats.get('tasks_by_priority', {})}")
        print(f"按馈线统计: {stats.get('tasks_by_feeder', {})}")
        
        logger.info(f"任务生成完成，共生成 {len(tasks)} 个任务")
        return True
        
    except Exception as e:
        logger.error(f"任务生成失败: {str(e)}")
        print(f"任务生成失败: {str(e)}")
        return False

def main():
    """主函数"""
    data_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 默认参数
    n_nodes = 3
    n_lines = 6
    n_switches = 1
    start_date = "2025-05-01"
    planning_horizon_days = TARGET_HORIZON_DAYS
    
    # 解析命令行参数
    if len(sys.argv) > 1:
        n_nodes = int(sys.argv[1])
    if len(sys.argv) > 2:
        n_lines = int(sys.argv[2])
    if len(sys.argv) > 3:
        n_switches = int(sys.argv[3])
    if len(sys.argv) > 4:
        start_date = sys.argv[4]
    if len(sys.argv) > 5:
        planning_horizon_days = int(sys.argv[5])
    
    print(
        f"使用参数: 节点任务={n_nodes}, 线路任务={n_lines}, 开关任务={n_switches}, 开始日期={start_date}, "
        f"正式计划范围={planning_horizon_days}天, 当前评测窗口={DEFAULT_EVAL_WINDOW_DAYS}天"
    )
    
    success = generate_maintenance_tasks(
        data_dir,
        n_nodes,
        n_lines,
        n_switches,
        start_date,
        planning_horizon_days,
    )
    
    if success:
        print("\n任务生成成功！")
        return 0
    else:
        print("\n任务生成失败！")
        return 1

if __name__ == "__main__":
    sys.exit(main())
