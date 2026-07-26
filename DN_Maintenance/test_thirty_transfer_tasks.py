#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试30个需要转供任务的脚本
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
import csv

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def generate_thirty_transfer_tasks(net, feeders, feeder_map):
    """生成30个需要转供的任务"""
    print("\n=== 生成30个需要转供的任务 ===")
    
    tasks = []
    task_id = 1
    
    # 从所有馈线中生成任务
    for _ in range(30):
        feeder_idx = random.randint(0, len(feeders)-1) if feeders else 0
        feeder = feeders[feeder_idx] if feeder_idx < len(feeders) else (feeders[0] if feeders else [])
        
        # 随机选择任务类型
        task_type = random.choice(['node', 'line', 'switch'])
        
        if task_type == 'node' and feeder:
            # 选择节点任务
            node_id = random.choice(feeder)
            tasks.append({
                "task_id": task_id,
                "task_type": "node",
                "feeder_id": feeder_idx + 1,
                "node_id": node_id,
                "start_time": f"2025-05-{random.randint(1,7):02d} {random.randint(7,17):02d}:00",
                "duration_h": random.choice([4, 6, 8]),
                "priority": random.randint(1, 3),
                "equipment": {"nodes": [node_id]},
                "equipment_counts": {"nodes": 1},
                "affected_buses": [node_id],
                "needs_transfer": True,
                "desc": f"馈线{feeder_idx+1}节点{node_id}检修（需要转供）"
            })
            print(f"✅ 任务{task_id}: 节点{node_id}检修，需要转供")
        
        elif task_type == 'line':
            # 选择线路任务
            feeder_lines = []
            for idx, line in net.line.iterrows():
                from_bus = line['from_bus']
                to_bus = line['to_bus']
                if feeder_map.get(from_bus, -1) == feeder_idx or feeder_map.get(to_bus, -1) == feeder_idx:
                    feeder_lines.append(idx)
            
            if feeder_lines:
                line_id = random.choice(feeder_lines)
                tasks.append({
                    "task_id": task_id,
                    "task_type": "line",
                    "feeder_id": feeder_idx + 1,
                    "line_id": line_id,
                    "start_time": f"2025-05-{random.randint(1,7):02d} {random.randint(7,17):02d}:00",
                    "duration_h": random.choice([4, 6, 8]),
                    "priority": random.randint(1, 3),
                    "equipment": {"lines": [line_id]},
                    "equipment_counts": {"lines": 1},
                    "affected_lines": [line_id],
                    "needs_transfer": True,
                    "desc": f"馈线{feeder_idx+1}线路{line_id}检修（需要转供）"
                })
                print(f"✅ 任务{task_id}: 线路{line_id}检修，需要转供")
            else:
                # 如果找不到线路，降级为节点任务
                if feeder:
                    node_id = random.choice(feeder)
                    tasks.append({
                        "task_id": task_id,
                        "task_type": "node",
                        "feeder_id": feeder_idx + 1,
                        "node_id": node_id,
                        "start_time": f"2025-05-{random.randint(1,7):02d} {random.randint(7,17):02d}:00",
                        "duration_h": random.choice([4, 6, 8]),
                        "priority": random.randint(1, 3),
                        "equipment": {"nodes": [node_id]},
                        "equipment_counts": {"nodes": 1},
                        "affected_buses": [node_id],
                        "needs_transfer": True,
                        "desc": f"馈线{feeder_idx+1}节点{node_id}检修（备用），需要转供"
                    })
                    print(f"✅ 任务{task_id}: 节点{node_id}检修（备用），需要转供")
        
        else:
            # 选择开关任务
            feeder_switches = []
            for idx, switch in net.switch.iterrows():
                if feeder_map.get(switch['bus'], -1) == feeder_idx:
                    feeder_switches.append(idx)
            
            if feeder_switches:
                switch_id = random.choice(feeder_switches)
                tasks.append({
                    "task_id": task_id,
                    "task_type": "switch",
                    "feeder_id": feeder_idx + 1,
                    "switch_id": switch_id,
                    "start_time": f"2025-05-{random.randint(1,7):02d} {random.randint(7,17):02d}:00",
                    "duration_h": random.choice([2, 4, 6]),
                    "priority": random.randint(1, 3),
                    "equipment": {"switches": [switch_id]},
                    "equipment_counts": {"switches": 1},
                    "affected_buses": [switch['bus']],
                    "needs_transfer": True,
                    "desc": f"馈线{feeder_idx+1}开关{switch_id}检修（需要转供）"
                })
                print(f"✅ 任务{task_id}: 开关{switch_id}检修，需要转供")
            else:
                # 如果找不到开关，降级为节点任务
                if feeder:
                    node_id = random.choice(feeder)
                    tasks.append({
                        "task_id": task_id,
                        "task_type": "node",
                        "feeder_id": feeder_idx + 1,
                        "node_id": node_id,
                        "start_time": f"2025-05-{random.randint(1,7):02d} {random.randint(7,17):02d}:00",
                        "duration_h": random.choice([4, 6, 8]),
                        "priority": random.randint(1, 3),
                        "equipment": {"nodes": [node_id]},
                        "equipment_counts": {"nodes": 1},
                        "affected_buses": [node_id],
                        "needs_transfer": True,
                        "desc": f"馈线{feeder_idx+1}节点{node_id}检修（备用），需要转供"
                    })
                    print(f"✅ 任务{task_id}: 节点{node_id}检修（备用），需要转供")
        
        task_id += 1
    
    return tasks[:30]

def main():
    """主函数"""
    data_dir = os.path.dirname(os.path.abspath(__file__))
    
    try:
        # 加载网络数据
        print("=== 加载网络数据 ===")
        net, feeders, feeder_map, inter_feeder_switch_map, load_data = load_network_data(data_dir)
        print(f"网络数据加载成功: {len(feeders)} 个馈线, {len(net.bus)} 个节点")
        
        # 生成30个需要转供的任务
        tasks = generate_thirty_transfer_tasks(net, feeders, feeder_map)
        
        # 打印任务详情（摘要）
        print(f"\n=== 任务详情摘要 (共{len(tasks)}个任务) ===")
        for task in tasks[:10]:  # 只显示前10个
            print(f"任务{task.get('task_id')}: {task.get('task_type')} - {task.get('desc')}")
        if len(tasks) > 10:
            print(f"... 还有 {len(tasks) - 10} 个任务")
        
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
        
        # 记录奖励历史
        reward_history = []
        best_reward = float('-inf')
        best_tasks = None
        
        # 测试1000步
        num_steps = 1000
        print(f"\n=== 开始测试 ({num_steps}步, {len(tasks)}个任务) ===")
        
        for step in range(num_steps):
            # 生成动作：为任务分配时间槽和转供方案
            actions = []
            
            for agent_id in range(env.agent_num):
                region_tasks = [t for t in env.tasks if t.get('region_id') == agent_id]
                agent_actions = []
                
                for task in region_tasks:
                    # 随机选择时间槽、持续时间和转供方案
                    start = random.randint(0, env.time_slots - 1)
                    duration = task.get('duration_h', 4)
                    transfer_options = task.get('transfer_options', [])
                    
                    if transfer_options:
                        transfer = random.randint(0, len(transfer_options) - 1)
                    else:
                        transfer = 0
                    
                    agent_actions.append((start, duration, transfer))
                
                actions.append(agent_actions)
            
            print(f"\n=== 步骤 {step+1}/{num_steps} ===")
            
            try:
                reward, done, info = env.step(actions)
                reward_history.append(reward)
                
                # 记录最佳结果
                if reward > best_reward:
                    best_reward = reward
                    best_tasks = [dict(t) for t in env.tasks]
                    print(f"🎉 发现更好的方案！奖励: {reward:.2f}")
                
                print(f"步骤 {step+1} 完成，奖励: {reward:.2f}")
                
            except Exception as e:
                print(f"步骤 {step+1} 执行失败: {str(e)}")
                import traceback
                traceback.print_exc()
                reward_history.append(-10.0)
                continue
        
        # 保存奖励历史
        history_path = os.path.join(data_dir, 'reward_history_30_tasks.csv')
        with open(history_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['step', 'reward'])
            for i, reward in enumerate(reward_history):
                writer.writerow([i+1, reward])
        
        # 打印测试结果总结
        print(f"\n{'='*60}")
        print(f"📊 测试结果总结 ({num_steps}步, {len(tasks)}个任务)")
        print(f"{'='*60}")
        print(f"  总奖励: {sum(reward_history):.2f}")
        print(f"  平均奖励: {np.mean(reward_history):.2f}")
        print(f"  最佳奖励: {best_reward:.2f}")
        print(f"  最差奖励: {min(reward_history):.2f}")
        print(f"  奖励标准差: {np.std(reward_history):.2f}")
        print(f"\n  奖励历史已保存到: {history_path}")
        
        if best_tasks:
            print(f"\n🏆 最佳方案详情 (前10个任务):")
            task_count = 0
            for task in best_tasks:
                if task.get('status') == 'assigned' and task_count < 10:
                    start_idx = task.get('assigned_time_idx', 0)
                    duration = task.get('duration', 0)
                    transfer_idx = task.get('transfer_idx', 0)
                    
                    day_idx = start_idx // len(env.hours)
                    hour_idx = start_idx % len(env.hours)
                    hour = env.hours[hour_idx]
                    
                    print(f"  • 任务{task.get('task_id')} ({task.get('task_type')}): "
                          f"第{day_idx+1}天 {hour:02d}:00 - {hour + duration:02d}:00, "
                          f"转供方案{transfer_idx+1}")
                    task_count += 1
            assigned_count = len([t for t in best_tasks if t.get('status') == 'assigned'])
            if assigned_count > 10:
                print(f"  ... 还有 {assigned_count - 10} 个任务")
        
    except Exception as e:
        print(f"测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
