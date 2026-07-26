#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试两个需要转供任务的脚本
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

def generate_two_transfer_tasks(net, feeders, feeder_map):
    """
    生成两个需要转供的任务
    """
    print("\n=== 生成两个需要转供的任务 ===")
    
    tasks = []
    
    # 选择有联络开关的馈线中的节点/线路
    # 从馈线0和馈线3中选择任务（根据之前的映射，这两个馈线有转供方案）
    
    # 任务1: 馈线0的线路任务
    feeder_0_lines = []
    for idx, line in net.line.iterrows():
        from_bus = line['from_bus']
        to_bus = line['to_bus']
        if feeder_map.get(from_bus, -1) == 0 or feeder_map.get(to_bus, -1) == 0:
            feeder_0_lines.append(idx)
    
    if feeder_0_lines:
        line_id = random.choice(feeder_0_lines)
        line = net.line.loc[line_id]
        tasks.append({
            "task_id": 1,
            "task_type": "line",
            "feeder_id": 1,
            "line_id": line_id,
            "start_time": "2025-05-01 09:00",
            "duration_h": 6,
            "priority": 2,
            "equipment": {"lines": [line_id]},
            "equipment_counts": {"lines": 1},
            "affected_lines": [line_id],
            "needs_transfer": True,
            "desc": f"馈线0线路{line_id}检修（需要转供）"
        })
        print(f"✅ 任务1: 线路{line_id}检修，需要转供")
    
    # 任务2: 馈线3的节点任务
    feeder_3_buses = [bus for bus in feeders[3]] if len(feeders) > 3 else []
    if feeder_3_buses:
        node_id = random.choice(feeder_3_buses)
        tasks.append({
            "task_id": 2,
            "task_type": "node",
            "feeder_id": 4,
            "node_id": node_id,
            "start_time": "2025-05-02 10:00",
            "duration_h": 4,
            "priority": 1,
            "equipment": {"nodes": [node_id]},
            "equipment_counts": {"nodes": 1},
            "affected_buses": [node_id],
            "needs_transfer": True,
            "desc": f"馈线3节点{node_id}检修（需要转供）"
        })
        print(f"✅ 任务2: 节点{node_id}检修，需要转供")
    
    # 如果上面的方法失败，使用默认方法生成
    if len(tasks) < 2:
        print("⚠️  使用备用方法生成任务...")
        tasks = generate_yantian_maintenance_tasks(
            net, feeders, feeder_map,
            n_nodes=1,
            n_single_lines=1,
            n_single_switches=0,
            start_date="2025-05-01",
            planning_horizon_days=30
        )
    
    return tasks

def main():
    """主函数"""
    data_dir = os.path.dirname(os.path.abspath(__file__))
    
    try:
        # 加载网络数据
        print("=== 加载网络数据 ===")
        net, feeders, feeder_map, inter_feeder_switch_map, load_data = load_network_data(data_dir)
        print(f"网络数据加载成功: {len(feeders)} 个馈线, {len(net.bus)} 个节点")
        
        # 生成两个需要转供的任务
        tasks = generate_two_transfer_tasks(net, feeders, feeder_map)
        
        # 打印任务详情
        print("\n=== 任务详情 ===")
        for task in tasks:
            print(f"任务ID: {task.get('task_id')}")
            print(f"  类型: {task.get('task_type')}")
            print(f"  设备ID: {task.get('node_id') or task.get('line_id') or task.get('switch_id')}")
            print(f"  馈线ID: {task.get('feeder_id')}")
            print(f"  优先级: {task.get('priority')}")
            print(f"  开始时间: {task.get('start_time')}")
            print(f"  持续时间: {task.get('duration_h')}小时")
            print(f"  需要转供: {task.get('needs_transfer', False)}")
            print()
        
        # 创建环境
        print("\n=== 创建环境 ===")
        env = GridMaintenanceEnvYantian(
            data_dir=data_dir,
            initial_tasks=tasks
        )
        print(f"环境创建成功: {env.agent_num} 个智能体, {env.time_slots} 个时间槽")
        
        # 打印转供方案
        print("\n=== 转供方案 ===")
        for task in env.tasks:
            print(f"任务 {task.get('task_id')} 的转供方案: {len(task.get('transfer_options', []))} 个")
            for i, scheme in enumerate(task.get('transfer_options', [])):
                print(f"  方案{i+1}: {scheme.get('desc', '')}")
        
        # 重置环境
        print("\n=== 重置环境 ===")
        obs, state = env.reset()
        
        # 记录奖励历史
        reward_history = []
        best_reward = float('-inf')
        best_tasks = None
        
        # 测试20步
        num_steps = 20
        print(f"\n=== 开始测试 ({num_steps}步) ===")
        
        for step in range(num_steps):
            # 生成动作：为任务分配时间槽和转供方案
            actions = []
            
            for agent_id in range(env.agent_num):
                region_tasks = [t for t in env.tasks if t.get('region_id') == agent_id]
                agent_actions = []
                
                for task in region_tasks:
                    # 随机选择时间槽、持续时间和转供方案
                    # 倾向于选择有转供方案的时间
                    start = random.randint(0, env.time_slots - 1)
                    duration = task.get('duration_h', 4)
                    transfer_options = task.get('transfer_options', [])
                    
                    if transfer_options:
                        # 优先选择非零的转供方案（如果有的话）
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
                    
                    # 打印最佳方案的任务分配
                    print(f"\n📋 最佳任务分配:")
                    for task in best_tasks:
                        if task.get('status') == 'assigned':
                            start_idx = task.get('assigned_time_idx', 0)
                            duration = task.get('duration', 0)
                            transfer_idx = task.get('transfer_idx', 0)
                            transfer_options = task.get('transfer_options', [])
                            
                            day_idx = start_idx // len(env.hours)
                            hour_idx = start_idx % len(env.hours)
                            hour = env.hours[hour_idx]
                            
                            print(f"  任务{task.get('task_id')}: "
                                  f"第{day_idx+1}天 {hour:02d}:00 开始, "
                                  f"持续{duration}小时, "
                                  f"转供方案{transfer_idx+1}")
                
                print(f"步骤 {step+1} 完成，奖励: {reward:.2f}")
                
            except Exception as e:
                print(f"步骤 {step+1} 执行失败: {str(e)}")
                import traceback
                traceback.print_exc()
                reward_history.append(-10000)
                continue
        
        # 保存奖励历史
        history_path = os.path.join(data_dir, 'reward_history_2_tasks.csv')
        with open(history_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['step', 'reward'])
            for i, reward in enumerate(reward_history):
                writer.writerow([i+1, reward])
        
        # 打印测试结果总结
        print(f"\n{'='*60}")
        print(f"📊 测试结果总结 ({num_steps}步)")
        print(f"{'='*60}")
        print(f"  总奖励: {sum(reward_history):.2f}")
        print(f"  平均奖励: {np.mean(reward_history):.2f}")
        print(f"  最佳奖励: {best_reward:.2f}")
        print(f"  最差奖励: {min(reward_history):.2f}")
        print(f"  奖励标准差: {np.std(reward_history):.2f}")
        print(f"\n  奖励历史已保存到: {history_path}")
        
        if best_tasks:
            print(f"\n🏆 最佳方案详情:")
            for task in best_tasks:
                if task.get('status') == 'assigned':
                    start_idx = task.get('assigned_time_idx', 0)
                    duration = task.get('duration', 0)
                    transfer_idx = task.get('transfer_idx', 0)
                    
                    day_idx = start_idx // len(env.hours)
                    hour_idx = start_idx % len(env.hours)
                    hour = env.hours[hour_idx]
                    
                    print(f"  • 任务{task.get('task_id')} ({task.get('task_type')}): "
                          f"第{day_idx+1}天 {hour:02d}:00 - {hour + duration:02d}:00, "
                          f"转供方案{transfer_idx+1}")
        
    except Exception as e:
        print(f"测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
