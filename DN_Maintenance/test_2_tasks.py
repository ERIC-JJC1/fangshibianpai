#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试2个任务的简单脚本
"""

import os
import sys
import logging

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from task_env_yantian import GridMaintenanceEnvYantian, generate_yantian_maintenance_tasks
from utils.data_utils import load_network_data
import random
import numpy as np
import copy

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    """主函数"""
    data_dir = os.path.dirname(os.path.abspath(__file__))
    
    try:
        # 加载网络数据
        print("=== 加载网络数据 ===")
        net, feeders, feeder_map, inter_feeder_switch_map, load_data = load_network_data(data_dir)
        print(f"网络数据加载成功: {len(feeders)} 个馈线, {len(net.bus)} 个节点")
        
        # 只生成2个任务：1个节点任务 + 1个线路任务
        print("\n=== 生成2个检修任务 ===")
        tasks = generate_yantian_maintenance_tasks(
            net, feeders, feeder_map,
            n_nodes=1,
            n_single_lines=1,
            n_single_switches=0,
            start_date="2025-05-01",
            planning_horizon_days=30
        )
        print(f"生成了 {len(tasks)} 个检修任务")
        
        # 打印任务详情
        print("\n=== 任务详情 ===")
        for task in tasks:
            print(f"任务ID: {task.get('task_id')}")
            print(f"  类型: {task.get('task_type')}")
            print(f"  设备ID: {task.get('node_id') or task.get('line_id') or task.get('switch_id')}")
            print(f"  馈线ID: {task.get('feeder_id')}")
            print(f"  区域ID: {task.get('region_id')}")
            print(f"  优先级: {task.get('priority')}")
            print(f"  开始时间: {task.get('start_time')}")
            print(f"  持续时间: {task.get('duration_h')}小时")
            print(f"  转供方案数量: {len(task.get('transfer_options', []))}")
            print()
        
        # 创建环境
        print("\n=== 创建环境 ===")
        env = GridMaintenanceEnvYantian(
            data_dir=data_dir,
            initial_tasks=tasks
        )
        print(f"环境创建成功: {env.agent_num} 个智能体, {env.time_slots} 个时间槽")
        
        # 重置环境
        print("\n=== 重置环境 ===")
        obs, state = env.reset()
        
        # 进行简单的测试 - 只运行5步
        print("\n=== 开始测试 (5步) ===")
        total_reward = 0
        best_reward = float('-inf')
        
        for step in range(5):
            # 生成简单的动作：随机分配时间槽和转供方案
            actions = []
            
            for agent_id in range(env.agent_num):
                region_tasks = [t for t in env.tasks if t.get('region_id') == agent_id]
                agent_actions = []
                
                for task in region_tasks:
                    # 随机选择时间槽、持续时间和转供方案
                    start = random.randint(0, env.time_slots - 1)
                    duration = task.get('duration_h', 4)
                    transfer_options = task.get('transfer_options', [])
                    transfer = random.randint(0, max(0, len(transfer_options) - 1))
                    
                    agent_actions.append((start, duration, transfer))
                
                actions.append(agent_actions)
            
            print(f"\n=== 步骤 {step+1}/5 ===")
            print(f"执行动作: 为 {len(actions)} 个智能体分配任务")
            
            try:
                reward, done, info = env.step(actions)
                total_reward += reward
                
                # 记录最佳结果
                if reward > best_reward:
                    best_reward = reward
                    best_tasks = [dict(t) for t in env.tasks]
                    print(f"🎉 发现更好的方案！奖励: {reward:.2f}")
                
                print(f"步骤 {step+1} 完成，奖励: {reward:.2f}, 累计奖励: {total_reward:.2f}")
                
            except Exception as e:
                print(f"步骤 {step+1} 执行失败: {str(e)}")
                import traceback
                traceback.print_exc()
                continue
        
        print("\n=== 测试完成 ===")
        print(f"总奖励: {total_reward:.2f}")
        
    except Exception as e:
        print(f"测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
