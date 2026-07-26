#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试时间冲突避免机制
"""

import os
import sys
import json
import random
import numpy as np
from datetime import datetime, timedelta

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.task_library import TaskLibrary
from task_env_yantian import GridMaintenanceEnvYantian
from utils.data_utils import load_network_data

class TimeConflictAvoidanceTest:
    """测试时间冲突避免机制"""
    
    def __init__(self, data_dir):
        """
        初始化测试
        
        Args:
            data_dir: 数据目录路径
        """
        self.data_dir = data_dir
        self.net = None
        self.feeders = None
        self.feeder_map = None
        self.inter_feeder_switch_map = None
        self.load_data = None
        
        # 加载网络数据
        self._load_network_data()
    
    def _load_network_data(self):
        """加载网络数据"""
        from utils.data_utils import load_network_data
        self.net, self.feeders, self.feeder_map, self.inter_feeder_switch_map, self.load_data = load_network_data(self.data_dir)
        if self.net is None:
            raise Exception("网络数据加载失败")
        print(f"网络数据加载成功: {len(self.feeders)} 个馈线, {len(self.net.bus)} 个母线, {len(self.net.line)} 个线路, {len(self.net.switch)} 个开关")
    
    def create_test_tasks(self):
        """创建测试任务"""
        tasks = []
        task_id = 1
        
        # 创建多个需要安排的线路检修任务
        feeder_ids = list(range(len(self.feeders)))
        if not feeder_ids:
            feeder_ids = [0]
        
        # 为每个馈线创建一个任务
        for feeder_id in feeder_ids[:3]:  # 最多创建3个任务
            feeder_buses = self.feeders[feeder_id]
            feeder_lines = []
            for idx, line in self.net.line.iterrows():
                if line['from_bus'] in feeder_buses and line['to_bus'] in feeder_buses:
                    feeder_lines.append(idx)
            
            if feeder_lines:
                line_id = random.choice(feeder_lines)
                line = self.net.line.loc[line_id]
                tasks.append({
                    "task_id": task_id,
                    "task_type": "line",
                    "feeder_id": feeder_id,
                    "line_id": line_id,
                    "action": "检修",
                    "start_time": "2025-05-01 09:00",
                    "duration_h": 8,
                    "priority": 1,
                    "affected_buses": [line['from_bus'], line['to_bus']],
                    "needs_transfer": True,
                    "desc": f"线路{line_id}检修计划"
                })
                task_id += 1
        
        print(f"创建了 {len(tasks)} 个检修任务")
        for task in tasks:
            print(f"任务{task['task_id']}: 线路{task['line_id']} (馈线{task['feeder_id']})")
        
        return tasks
    
    def run_q_learning_test(self, tasks, steps=20):
        """使用改进后的Q-learning算法运行测试"""
        try:
            # 创建环境
            print("\n创建检修任务环境...")
            env = GridMaintenanceEnvYantian(
                data_dir=self.data_dir,
                initial_tasks=tasks
            )
            print(f"环境创建成功: {env.agent_num} 个智能体")
            
            # 重置环境
            print("\n重置环境...")
            obs, state = env.reset()
            
            # 初始化Q-table用于Q-learning
            q_table = {}
            learning_rate = 0.1
            discount_factor = 0.9
            exploration_rate = 1.0
            max_exploration_rate = 1.0
            min_exploration_rate = 0.01
            exploration_decay_rate = 0.01
            
            best_reward = float('-inf')
            best_tasks = None
            
            for step in range(steps):
                # 生成动作（使用改进后的Q-learning算法）
                actions = []
                # 记录已分配的时间槽，用于冲突检测
                assigned_time_slots = {}
                
                for agent_id in range(env.agent_num):
                    region_tasks = [t for t in env.tasks if t.get('region_id') == agent_id]
                    agent_actions = []
                    
                    for task in region_tasks:
                        # 获取当前状态，包括其他任务的时间安排
                        other_tasks_times = []
                        for other_task in env.tasks:
                            if other_task.get('task_id') != task.get('task_id'):
                                assigned_time = other_task.get('assigned_time_idx')
                                assigned_duration = other_task.get('duration')
                                if assigned_time is not None and assigned_duration is not None:
                                    other_tasks_times.append((assigned_time, assigned_duration))
                        
                        # 构建状态表示
                        task_state = (task.get('task_id'), task.get('priority'), task.get('region_id'), tuple(sorted(other_tasks_times)))
                        
                        # 获取可用的转供方案数量
                        transfer_options = task.get('transfer_options', [])
                        num_transfer_options = len(transfer_options)
                        
                        # 探索与利用
                        if random.uniform(0, 1) < exploration_rate:
                            # 探索：随机选择动作，但尝试避免时间冲突
                            max_attempts = 10
                            for _ in range(max_attempts):
                                start = random.randint(0, env.time_slots - 1)
                                duration = task.get('duration_h', 4)
                                transfer = random.randint(0, max(0, num_transfer_options - 1))
                                
                                # 检查时间冲突
                                has_conflict = False
                                for other_start, other_duration in other_tasks_times:
                                    if start < other_start + other_duration and start + duration > other_start:
                                        has_conflict = True
                                        break
                                
                                # 检查与已分配任务的冲突
                                for existing_start, existing_duration in assigned_time_slots.values():
                                    if start < existing_start + existing_duration and start + duration > existing_start:
                                        has_conflict = True
                                        break
                                
                                if not has_conflict:
                                    break
                            else:
                                # 如果多次尝试后仍有冲突，使用随机时间
                                start = random.randint(0, env.time_slots - 1)
                                duration = task.get('duration_h', 4)
                                transfer = random.randint(0, max(0, num_transfer_options - 1))
                        else:
                            # 利用：选择Q值最高的动作，优先选择无冲突的
                            if task_state not in q_table:
                                q_table[task_state] = {}
                            
                            best_action = None
                            best_q = float('-inf')
                            best_conflict_free_action = None
                            best_conflict_free_q = float('-inf')
                            
                            # 尝试多个可能的动作
                            for _ in range(10):
                                start = random.randint(0, env.time_slots - 1)
                                duration = task.get('duration_h', 4)
                                transfer = random.randint(0, max(0, num_transfer_options - 1))
                                action_key = (start, duration, transfer)
                                
                                if action_key not in q_table[task_state]:
                                    q_table[task_state][action_key] = 0
                                
                                q_value = q_table[task_state][action_key]
                                
                                # 检查时间冲突
                                has_conflict = False
                                for other_start, other_duration in other_tasks_times:
                                    if start < other_start + other_duration and start + duration > other_start:
                                        has_conflict = True
                                        break
                                
                                # 检查与已分配任务的冲突
                                for existing_start, existing_duration in assigned_time_slots.values():
                                    if start < existing_start + existing_duration and start + duration > existing_start:
                                        has_conflict = True
                                        break
                                
                                if q_value > best_q:
                                    best_q = q_value
                                    best_action = (start, duration, transfer)
                                
                                if not has_conflict and q_value > best_conflict_free_q:
                                    best_conflict_free_q = q_value
                                    best_conflict_free_action = (start, duration, transfer)
                            
                            # 优先选择无冲突的动作
                            if best_conflict_free_action:
                                start, duration, transfer = best_conflict_free_action
                            elif best_action:
                                start, duration, transfer = best_action
                            else:
                                # 如果没有最佳动作，随机选择
                                start = random.randint(0, env.time_slots - 1)
                                duration = task.get('duration_h', 4)
                                transfer = random.randint(0, max(0, num_transfer_options - 1))
                        
                        # 记录已分配的时间槽
                        assigned_time_slots[task.get('task_id')] = (start, duration)
                        agent_actions.append((start, duration, transfer))
                    actions.append(agent_actions)
                
                print(f"\n=== 模拟步骤 {step+1}/{steps} ===")
                print(f"执行动作: 为 {len(actions)} 个智能体分配任务")
                print(f"探索率: {exploration_rate:.4f}")
                
                try:
                    reward, done, info = env.step(actions)
                    
                    # 更新Q-table
                    for agent_id in range(env.agent_num):
                        region_tasks = [t for t in env.tasks if t.get('region_id') == agent_id]
                        if len(region_tasks) > 0 and len(actions) > agent_id:
                            agent_actions = actions[agent_id]
                            for i, task in enumerate(region_tasks):
                                if i < len(agent_actions):
                                    start, duration, transfer = agent_actions[i]
                                    
                                    # 构建与动作生成时相同的状态表示
                                    other_tasks_times = []
                                    for other_task in env.tasks:
                                        if other_task.get('task_id') != task.get('task_id'):
                                            assigned_time = other_task.get('assigned_time_idx')
                                            assigned_duration = other_task.get('duration')
                                            if assigned_time is not None and assigned_duration is not None:
                                                other_tasks_times.append((assigned_time, assigned_duration))
                                    
                                    task_state = (task.get('task_id'), task.get('priority'), task.get('region_id'), tuple(sorted(other_tasks_times)))
                                    action_key = (start, duration, transfer)
                                    
                                    if task_state not in q_table:
                                        q_table[task_state] = {}
                                    if action_key not in q_table[task_state]:
                                        q_table[task_state][action_key] = 0
                                    
                                    # 更新Q值
                                    old_q = q_table[task_state][action_key]
                                    new_q = old_q + learning_rate * (reward - old_q)
                                    q_table[task_state][action_key] = new_q
                    
                    # 记录最佳结果
                    if reward > best_reward:
                        best_reward = reward
                        best_tasks = [dict(t) for t in env.tasks]
                        print(f"🎉 发现更好的方案！奖励: {reward:.2f}")
                    
                    # 衰减探索率
                    exploration_rate = min_exploration_rate + (max_exploration_rate - min_exploration_rate) * np.exp(-exploration_decay_rate * step)
                    
                except Exception as e:
                    print(f"步骤 {step+1} 执行失败: {str(e)}")
                    continue
            
            # 检查任务时间安排
            print("\n=== 任务时间安排 ===")
            if best_tasks:
                for task in best_tasks:
                    start_time = task.get('assigned_time_idx')
                    duration = task.get('duration')
                    print(f"任务 {task['task_id']}: 开始时间槽={start_time}, 持续时间={duration}")
                
                # 检查是否有时间冲突
                time_slots = []
                for task in best_tasks:
                    start = task.get('assigned_time_idx')
                    dur = task.get('duration')
                    if start is not None and dur is not None:
                        time_slots.append((start, start + dur))
                
                # 检查冲突
                has_conflict = False
                for i in range(len(time_slots)):
                    start1, end1 = time_slots[i]
                    for j in range(i+1, len(time_slots)):
                        start2, end2 = time_slots[j]
                        if start1 < end2 and start2 < end1:
                            print(f"⚠️  任务 {best_tasks[i]['task_id']} 和任务 {best_tasks[j]['task_id']} 存在时间冲突！")
                            has_conflict = True
                
                if not has_conflict:
                    print("✅ 所有任务时间安排无冲突！")
            else:
                print("没有找到最佳任务安排")
            
            print("\n测试完成！")
            
        except Exception as e:
            print(f"测试失败: {str(e)}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    data_dir = os.path.dirname(os.path.abspath(__file__))
    test = TimeConflictAvoidanceTest(data_dir)
    tasks = test.create_test_tasks()
    test.run_q_learning_test(tasks, steps=20)
