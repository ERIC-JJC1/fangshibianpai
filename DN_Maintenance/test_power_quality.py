#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试不同时间安排方案的电力质量指标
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

class PowerQualityTest:
    """测试不同时间安排方案的电力质量指标"""
    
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
        print(f"网络数据加载成功: {len(self.feeders)} 个馈线, {len(self.net.bus)} 个母线, {len(self.net.line)} 个线路, {len(self.net.switch)} 个开关, {len(self.net.ext_grid)} 个外部电源")
    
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
    
    def calculate_power_quality(self, env, time_slot):
        """计算指定时间槽的电力质量指标"""
        try:
            # 创建网络副本
            import copy
            net_copy = copy.deepcopy(env.net)
            
            # 记录当前执行的任务
            active_tasks = []
            for task in env.tasks:
                if task.get('status') == 'assigned' and \
                task.get('assigned_time_idx', 0) <= time_slot < task.get('assigned_time_idx', 0) + task.get('duration', 0):
                    active_tasks.append(task)
                    
                    # 停用要检修的设备
                    if task.get('task_type') == 'node' and 'node_id' in task:
                        # 停用节点相关的线路和开关
                        node_id = task['node_id']
                        for idx, line in net_copy.line.iterrows():
                            if line['from_bus'] == node_id or line['to_bus'] == node_id:
                                net_copy.line.loc[idx, 'in_service'] = False
                        for idx, switch in net_copy.switch.iterrows():
                            if switch['bus'] == node_id:
                                net_copy.switch.loc[idx, 'closed'] = False
                    elif task.get('task_type') == 'line' and 'line_id' in task:
                        # 停用线路
                        line_id = task['line_id']
                        if line_id in net_copy.line.index:
                            net_copy.line.loc[line_id, 'in_service'] = False
                    elif task.get('task_type') == 'switch' and 'switch_id' in task:
                        # 停用开关
                        switch_id = task['switch_id']
                        if switch_id in net_copy.switch.index:
                            net_copy.switch.loc[switch_id, 'closed'] = False
                    
                    # 应用转供方案
                    transfer_list = task.get('transfer_options', [])
                    transfer_idx = task.get('transfer_idx', 0)
                    if transfer_idx < len(transfer_list):
                        switch_ops = transfer_list[transfer_idx]['switch_ops']
                        for op in switch_ops:
                            if op['switch_id'] in net_copy.switch.index:
                                net_copy.switch.loc[op['switch_id'], "closed"] = op['closed']
            
            # 检查网络连通性
            from utils.data_utils import check_network_connectivity
            is_connected, isolated_nodes, connectivity_info = check_network_connectivity(net_copy)
            if not is_connected:
                return {
                    'time_slot': time_slot,
                    'active_tasks': len(active_tasks),
                    'is_connected': False,
                    'isolated_nodes': len(isolated_nodes),
                    'connectivity_info': connectivity_info,
                    'voltage_deviation': 9999,
                    'line_loss': 9999,
                    'power_loss': 9999,
                    'max_line_loading': 9999,
                    'error': f'网络连通性失败，发现{len(isolated_nodes)}个孤立节点'
                }
            
            # 检查外部电源
            if len(net_copy.ext_grid) == 0:
                return {
                    'time_slot': time_slot,
                    'active_tasks': len(active_tasks),
                    'is_connected': False,
                    'isolated_nodes': 0,
                    'voltage_deviation': 9999,
                    'line_loss': 9999,
                    'power_loss': 9999,
                    'max_line_loading': 9999,
                    'error': '网络没有外部电源'
                }
            
            # 运行潮流计算
            import pandapower as pp
            pp.runpp(net_copy, numba=False)
            
            # 计算电压偏差
            voltages = net_copy.res_bus.vm_pu.values
            voltage_deviation = np.abs(voltages - 1.0).sum()
            
            # 计算线路损耗
            line_loss = 0
            if hasattr(net_copy, 'res_line'):
                line_loss = net_copy.res_line.pl_mw.sum()
            
            # 计算系统功率损耗
            power_loss = 0
            if hasattr(net_copy, 'res_ext_grid'):
                power_loss = net_copy.res_ext_grid.p_mw.sum()
            
            # 计算最大线路负载率
            max_line_loading = 0
            if hasattr(net_copy, 'res_line'):
                max_line_loading = net_copy.res_line.loading_percent.max() if len(net_copy.res_line) > 0 else 0
            
            return {
                'time_slot': time_slot,
                'active_tasks': len(active_tasks),
                'is_connected': True,
                'isolated_nodes': 0,
                'voltage_deviation': voltage_deviation,
                'line_loss': line_loss,
                'power_loss': power_loss,
                'max_line_loading': max_line_loading
            }
        except Exception as e:
            # 详细记录错误信息
            error_msg = str(e)
            print(f"  - 潮流计算失败: {error_msg}")
            print(f"  - 活跃任务数: {len(active_tasks)}")
            
            # 检查网络拓扑
            if len(active_tasks) > 0:
                task = active_tasks[0]
                print(f"  - 任务ID: {task.get('task_id')}, 类型: {task.get('task_type')}")
                print(f"  - 转供方案: {task.get('transfer_idx')}")
                
            # 检查开关状态
            closed_switches = len(net_copy.switch[net_copy.switch.closed == True])
            open_switches = len(net_copy.switch[net_copy.switch.closed == False])
            print(f"  - 开关状态: 闭合 {closed_switches}, 打开 {open_switches}")
            
            # 检查线路状态
            if hasattr(net_copy, 'line'):
                in_service_lines = len(net_copy.line[net_copy.line.in_service == True])
                out_service_lines = len(net_copy.line[net_copy.line.in_service == False])
                print(f"  - 线路状态: 运行中 {in_service_lines}, 停运 {out_service_lines}")
            
            # 检查网络连通性
            try:
                from utils.data_utils import check_network_connectivity
                is_connected, isolated_nodes, connectivity_info = check_network_connectivity(net_copy)
                if not is_connected:
                    print(f"  - 网络连通性检查失败: 发现 {len(isolated_nodes)} 个孤立节点")
                    print(f"  - 孤立节点: {list(isolated_nodes)}")
                    print(f"  - 连通性详情: {connectivity_info}")
                    error_msg += f" (网络连通性失败，发现{len(isolated_nodes)}个孤立节点)"
            except Exception as conn_error:
                print(f"  - 连通性检查失败: {conn_error}")
            
            return {
                'time_slot': time_slot,
                'active_tasks': len(active_tasks),
                'is_connected': False,
                'isolated_nodes': 0,
                'voltage_deviation': 9999,
                'line_loss': 9999,
                'power_loss': 9999,
                'max_line_loading': 9999,
                'error': error_msg
            }
    
    def evaluate_schedule(self, env):
        """评估当前调度方案的电力质量指标"""
        results = []
        for time_slot in range(env.time_slots):
            result = self.calculate_power_quality(env, time_slot)
            results.append(result)
        
        # 计算统计指标
        valid_results = [r for r in results if r['is_connected']]
        
        if not valid_results:
            return {
                'total_voltage_deviation': 9999,
                'total_line_loss': 9999,
                'total_power_loss': 9999,
                'max_line_loading': 9999,
                'connected_ratio': 0,
                'valid_time_slots': 0
            }
        
        total_voltage_deviation = sum(r['voltage_deviation'] for r in valid_results)
        total_line_loss = sum(r['line_loss'] for r in valid_results)
        total_power_loss = sum(r['power_loss'] for r in valid_results)
        max_line_loading = max(r['max_line_loading'] for r in valid_results)
        connected_ratio = len(valid_results) / len(results)
        
        return {
            'total_voltage_deviation': total_voltage_deviation,
            'total_line_loss': total_line_loss,
            'total_power_loss': total_power_loss,
            'max_line_loading': max_line_loading,
            'connected_ratio': connected_ratio,
            'valid_time_slots': len(valid_results)
        }
    
    def run_comparison_test(self, tasks, steps=30):
        """运行不同调度方案的比较测试"""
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
            best_power_quality = None
            best_schedule = None
            
            all_schedules = []
            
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
                    
                    # 评估电力质量
                    power_quality = self.evaluate_schedule(env)
                    
                    # 记录调度方案
                    schedule = []
                    for task in env.tasks:
                        schedule.append({
                            'task_id': task.get('task_id'),
                            'start_time': task.get('assigned_time_idx'),
                            'duration': task.get('duration'),
                            'transfer_idx': task.get('transfer_idx')
                        })
                    
                    all_schedules.append({
                        'schedule': schedule,
                        'reward': reward,
                        'power_quality': power_quality
                    })
                    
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
                                    
                                    # 更新Q值，考虑电力质量指标
                                    old_q = q_table[task_state][action_key]
                                    # 结合电力质量指标改进奖励
                                    power_quality_reward = -power_quality['total_voltage_deviation'] - power_quality['total_line_loss']
                                    combined_reward = reward + 0.1 * power_quality_reward
                                    new_q = old_q + learning_rate * (combined_reward - old_q)
                                    q_table[task_state][action_key] = new_q
                    
                    # 记录最佳结果
                    if reward > best_reward:
                        best_reward = reward
                        best_tasks = [dict(t) for t in env.tasks]
                        best_power_quality = power_quality
                        best_schedule = schedule
                        print(f"🎉 发现更好的方案！奖励: {reward:.2f}")
                        print(f"   电力质量: 电压偏差={power_quality['total_voltage_deviation']:.2f}, 线损={power_quality['total_line_loss']:.2f}, 网损={power_quality['total_power_loss']:.2f}")
                    
                    # 衰减探索率
                    exploration_rate = min_exploration_rate + (max_exploration_rate - min_exploration_rate) * np.exp(-exploration_decay_rate * step)
                    
                except Exception as e:
                    print(f"步骤 {step+1} 执行失败: {str(e)}")
                    import traceback
                    traceback.print_exc()
                    continue
            
            # 分析所有调度方案
            print("\n=== 调度方案分析 ===")
            if all_schedules:
                # 按奖励排序
                sorted_schedules = sorted(all_schedules, key=lambda x: x['reward'], reverse=True)
                
                print("\n前5个最佳调度方案:")
                for i, item in enumerate(sorted_schedules[:5]):
                    print(f"\n方案 {i+1}:")
                    print(f"  奖励: {item['reward']:.2f}")
                    print(f"  电压偏差: {item['power_quality']['total_voltage_deviation']:.2f}")
                    print(f"  线损: {item['power_quality']['total_line_loss']:.2f}")
                    print(f"  网损: {item['power_quality']['total_power_loss']:.2f}")
                    print(f"  最大线路负载率: {item['power_quality']['max_line_loading']:.2f}%")
                    print(f"  连通率: {item['power_quality']['connected_ratio']:.2f}")
                    print("  任务安排:")
                    for task in item['schedule']:
                        print(f"    任务 {task['task_id']}: 开始时间槽={task['start_time']}, 持续时间={task['duration']}")
            
            # 检查最佳方案
            print("\n=== 最佳调度方案 ===")
            if best_tasks:
                print("任务安排:")
                for task in best_tasks:
                    print(f"  任务 {task['task_id']}: 开始时间槽={task.get('assigned_time_idx')}, 持续时间={task.get('duration')}, 转供方案={task.get('transfer_idx')}")
                
                print("\n电力质量指标:")
                print(f"  总电压偏差: {best_power_quality['total_voltage_deviation']:.2f}")
                print(f"  总线损: {best_power_quality['total_line_loss']:.2f} MW")
                print(f"  总网损: {best_power_quality['total_power_loss']:.2f} MW")
                print(f"  最大线路负载率: {best_power_quality['max_line_loading']:.2f}%")
                print(f"  连通率: {best_power_quality['connected_ratio']:.2f}")
                print(f"  有效时间槽数: {best_power_quality['valid_time_slots']}")
            else:
                print("没有找到最佳调度方案")
            
            print("\n测试完成！")
            
        except Exception as e:
            print(f"测试失败: {str(e)}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    data_dir = os.path.dirname(os.path.abspath(__file__))
    test = PowerQualityTest(data_dir)
    tasks = test.create_test_tasks()
    test.run_comparison_test(tasks, steps=30)
