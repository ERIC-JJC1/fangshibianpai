#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
调试脚本：直接测试环境和奖励计算
"""

import os
import sys
import random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from task_env_yantian import GridMaintenanceEnvYantian
from utils.data_utils import load_network_data

def main():
    data_dir = os.path.dirname(os.path.abspath(__file__))
    
    print("=" * 80)
    print("调试环境和奖励计算")
    print("=" * 80)
    
    # 1. 加载网络数据
    print("\n1. 加载网络数据...")
    net, feeders, feeder_map, inter_feeder_switch_map, load_data = load_network_data(data_dir)
    print(f"   网络数据加载成功: {len(feeders)} 个馈线, {len(net.bus)} 个节点")
    
    # 2. 创建测试任务
    print("\n2. 创建测试任务...")
    tasks = []
    task_id = 1
    
    for feeder_idx in range(min(2, len(feeders))):
        feeder = feeders[feeder_idx] if feeder_idx < len(feeders) else []
        if feeder:
            node_id = random.choice(feeder)
            tasks.append({
                "task_id": task_id,
                "task_type": "node",
                "feeder_id": feeder_idx + 1,
                "node_id": node_id,
                "start_time": f"2025-05-01 08:00",
                "duration_h": 4,
                "priority": 2,
                "equipment": {"nodes": [node_id]},
                "equipment_counts": {"nodes": 1},
                "affected_buses": [node_id],
                "needs_transfer": True,
                "desc": f"馈线{feeder_idx+1}节点{node_id}检修"
            })
            task_id += 1
    
    print(f"   创建了 {len(tasks)} 个测试任务")
    
    # 3. 创建环境
    print("\n3. 创建环境...")
    env = GridMaintenanceEnvYantian(
        data_dir=data_dir,
        initial_tasks=tasks
    )
    print(f"   环境创建成功: {env.agent_num} 个智能体, {env.time_slots} 个时间槽")
    
    # 4. 尝试几种不同的动作
    print("\n4. 测试几种不同的动作...")
    
    for test_idx in range(3):
        print(f"\n--- 测试 {test_idx + 1} ---")
        
        obs, state = env.reset()
        
        actions = []
        for agent_id in range(env.agent_num):
            region_tasks = [t for t in env.tasks if t.get('region_id') == agent_id]
            agent_actions = []
            
            for task in region_tasks:
                start = random.randint(0, env.time_slots - 5)
                duration = task.get('duration_h', 4)
                transfer_options = task.get('transfer_options', [])
                transfer = random.randint(0, max(0, len(transfer_options) - 1))
                
                agent_actions.append((start, duration, transfer))
            
            actions.append(agent_actions)
        
        print(f"   动作: {actions}")
        
        reward, done, info = env.step(actions)
        print(f"   奖励: {reward}")
        
        # 检查 calc_total_reward 内部的变量
        print("\n   检查内部计算:")
        try:
            # 直接调用 _calculate_time_slot_reward 看是否正常
            print("   测试单个时间槽计算:")
            t = random.randint(0, env.time_slots - 1)
            result = env._calculate_time_slot_reward(t)
            print(f"     时间槽 {t}:")
            print(f"       power_flow_success: {result['power_flow_success']}")
            if result['power_flow_success']:
                print(f"       avg_voltage_deviation: {result['avg_voltage_deviation']}")
                print(f"       voltage_violations: {result['voltage_violations']}")
                print(f"       line_overloads: {result['line_overloads']}")
                print(f"       max_line_loading: {result['max_line_loading']}")
        except Exception as e:
            print(f"   错误: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()
