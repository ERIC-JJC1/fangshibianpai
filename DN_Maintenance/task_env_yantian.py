#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于盐田区402数据的检修任务环境
"""

# 禁用matplotlib导入以避免numpy 2.x兼容性问题
import os
os.environ['MPLBACKEND'] = 'Agg'

# 阻止pandapower导入plotting模块
import sys
from unittest.mock import Mock

# 创建假的matplotlib和相关模块
sys.modules['matplotlib'] = Mock()
sys.modules['matplotlib.pyplot'] = Mock()
sys.modules['matplotlib.rcsetup'] = Mock()
sys.modules['matplotlib.colors'] = Mock()
sys.modules['matplotlib.scale'] = Mock()
sys.modules['matplotlib.ticker'] = Mock()
sys.modules['matplotlib.transforms'] = Mock()
sys.modules['matplotlib._path'] = Mock()
sys.modules['matplotlib.backend_bases'] = Mock()
sys.modules['seaborn'] = Mock()

import numpy as np
from datetime import datetime, timedelta
try:
    from .multiagentenv import MultiAgentEnv
except ImportError:
    from multiagentenv import MultiAgentEnv
import random
import pandas as pd
import copy
import pandapower as pp
import networkx as nx
import json
import os
from joblib import Parallel, delayed

# 导入模块化工具函数
try:
    from .utils.data_utils import load_network_data, get_feeder_transfer_schemes, build_region_assets
    from .utils.llm_context import build_risk_context, summarize_slot_load_pv
except ImportError:
    from utils.data_utils import load_network_data, get_feeder_transfer_schemes, build_region_assets
    from utils.llm_context import build_risk_context, summarize_slot_load_pv
try:
    from .task_definition import (
        BENCHMARK_MODE,
        CALENDAR_TIME_SEMANTICS,
        DEFAULT_EVAL_WINDOW_DAYS,
        PLANNING_HOURS,
        SEARCH_STEP_SEMANTICS,
        TARGET_HORIZON_DAYS,
        build_task_definition_metadata,
        datetime_to_calendar_slot,
        resolve_eval_window_days,
        resolve_planning_horizon_days,
        total_slots_for_days,
    )
except ImportError:
    from task_definition import (
        BENCHMARK_MODE,
        CALENDAR_TIME_SEMANTICS,
        DEFAULT_EVAL_WINDOW_DAYS,
        PLANNING_HOURS,
        SEARCH_STEP_SEMANTICS,
        TARGET_HORIZON_DAYS,
        build_task_definition_metadata,
        datetime_to_calendar_slot,
        resolve_eval_window_days,
        resolve_planning_horizon_days,
        total_slots_for_days,
    )


class GridMaintenanceEnvYantian(MultiAgentEnv):
    """基于盐田区402数据的电网检修环境"""
    
    def __init__(
        self,
        data_dir='/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance',
        initial_tasks=None,
        forecast_loads=None,
        eval_window_days=None,
        target_horizon_days=TARGET_HORIZON_DAYS,
        planning_horizon_days=None,
        horizon_days=None,
        window_size=3,
    ):
        super().__init__()
        
        try:
            # 加载盐田区402数据
            self.net, self.feeders, self.feeder_map, self.inter_feeder_switch_map, self.load_data = load_network_data(data_dir)
            
            if self.net is None:
                raise ValueError("无法加载盐田区402网络数据")
            
            # 标记重要母线（可以根据实际需求修改）
            important_buses = []
            if len(self.feeders) > 0:
                for feeder in self.feeders:
                    if feeder:
                        important_buses.append(feeder[0])
            
            try:
                self.net.bus["important"] = False
                for bus_idx in important_buses:
                    if bus_idx in self.net.bus.index:
                        self.net.bus.loc[bus_idx, "important"] = True
            except Exception as e:
                print(f"  - 警告: 标记重要母线失败 {e}")
            
            # 构建区域资产
            self.region_assets = build_region_assets(self.net, self.feeders)
            if not self.region_assets:
                raise ValueError("无法构建区域资产")
            
            self.agent_num = len(self.feeders)
            self.reward_parallel_jobs = max(int(os.getenv("DN_MAINTENANCE_REWARD_PARALLEL_JOBS", "-1")), 1)
            self.reward_parallel_backend = os.getenv("DN_MAINTENANCE_REWARD_PARALLEL_BACKEND", "multiprocessing")
            self.agents = list(range(self.agent_num))
            
            # 任务相关
            self.tasks_all = [dict(t) for t in initial_tasks] if initial_tasks else []
            self.forecast_loads = forecast_loads
            self.target_horizon_days = int(target_horizon_days)
            self.planning_horizon_days = resolve_planning_horizon_days(
                planning_horizon_days=planning_horizon_days
            )
            self.eval_window_days = resolve_eval_window_days(
                eval_window_days=eval_window_days,
                horizon_days=horizon_days,
            )
            self.horizon = self.eval_window_days  # backward-compatible alias
            self.window_size = window_size
            self.day_num = self.eval_window_days  # backward-compatible alias
            self.hours = list(PLANNING_HOURS)
            self.slots_per_day = len(self.hours)
            self.target_total_slots = total_slots_for_days(self.target_horizon_days)
            self.planning_total_slots = total_slots_for_days(self.planning_horizon_days)
            self.eval_total_slots = total_slots_for_days(self.eval_window_days)
            self.time_slots = self.eval_total_slots  # backward-compatible alias
            self.task_definition_metadata = build_task_definition_metadata(
                eval_window_days=self.eval_window_days,
                planning_horizon_days=self.planning_horizon_days,
            )
            self.planning_start_date = self._resolve_planning_start_date()
            self.last_test_results = []
            self.last_reward_summary = {}
            
            # 为任务分配区域和转供方案
            for task in self.tasks_all:
                try:
                    assigned = False
                    for agent_id in range(self.agent_num):
                        if 'affected_buses' in task and set(task['affected_buses']) & set(self.region_assets[agent_id]['buses']):
                            task['region_id'] = agent_id
                            assigned = True
                            break
                        elif 'affected_lines' in task and set(task['affected_lines']) & set(self.region_assets[agent_id]['lines']):
                            task['region_id'] = agent_id
                            assigned = True
                            break
                        elif 'affected_switches' in task and set(task['affected_switches']) & set(self.region_assets[agent_id]['switches']):
                            task['region_id'] = agent_id
                            assigned = True
                            break
                    if not assigned:
                        task['region_id'] = -1
                        print(f"警告: 任务 {task.get('task_id')} 无法分配到区域")
                    
                    # 添加转供方案
                    if task['region_id'] != -1:
                        print(f"\n=== 为任务 {task.get('task_id')} 生成转供方案 ===")
                        task['transfer_options'] = get_feeder_transfer_schemes(task['region_id'], self.inter_feeder_switch_map, self.net, task)
                        print(f"  - 找到 {len(task['transfer_options'])} 个转供方案")
                        
                        # 检查转供方案是否有效
                        if not task['transfer_options']:
                            print(f"警告: 任务 {task.get('task_id')} 没有有效的转供方案")
                            # 为了确保系统能运行，添加一个默认转供方案
                            task['transfer_options'] = [{'id': 0, 'desc': '默认转供', 'switch_ops': []}]
                    else:
                        task['transfer_options'] = [{'id': 0, 'desc': '默认转供', 'switch_ops': []}]
                except Exception as e:
                    print(f"  - 警告: 任务区域分配失败 {e}")
                    import traceback
                    traceback.print_exc()
                    task['region_id'] = -1
                    task['transfer_options'] = [{'id': 0, 'desc': '默认转供', 'switch_ops': []}]
            
            self.episode_limit = 24 * self.eval_window_days
            self.n_agents = self.agent_num
            self.reset()
        except Exception as e:
            print(f"  - 错误: 环境初始化失败 {e}")
            raise

    def _resolve_planning_start_date(self):
        """Resolve the anchor date for calendar-slot semantics."""
        start_times = []
        for task in self.tasks_all:
            start_time = task.get("start_time")
            if isinstance(start_time, str):
                try:
                    start_times.append(datetime.strptime(start_time, "%Y-%m-%d %H:%M"))
                except ValueError:
                    try:
                        start_times.append(datetime.strptime(start_time, "%Y-%m-%d"))
                    except ValueError:
                        continue
        if not start_times:
            return datetime.now().strftime("%Y-%m-%d")
        return min(start_times).strftime("%Y-%m-%d")
    
    def reset(self):
        if self.tasks_all:
            self.current_time = datetime.strptime(min([t["start_time"] for t in self.tasks_all]), "%Y-%m-%d %H:%M")
        else:
            self.current_time = datetime.now()
        self.tasks = [dict(t) for t in self.tasks_all]
        self.steps = 0
        self.last_reset_metadata = {
            **self.task_definition_metadata,
            "planning_start_date": self.planning_start_date,
        }
        return self.get_obs(), self.get_state()

    def summarize_slot_context(self, slot: int):
        """Expose real load/PV slot context for prompt construction and audits."""
        return summarize_slot_load_pv(self.load_data, int(slot))

    def build_candidate_risk_context(
        self,
        task,
        start_slot,
        transfer_idx,
        scheduled_tasks=None,
        overlap_intervals=None,
        last_risk_summary=None,
    ):
        return build_risk_context(
            task=task,
            time_slot=int(start_slot),
            transfer_option=int(transfer_idx),
            load_data=self.load_data,
            planning_start_date=self.planning_start_date,
            scheduled_tasks=scheduled_tasks or [],
            overlap_intervals=overlap_intervals or [],
            last_risk_summary=last_risk_summary if last_risk_summary is not None else self.last_reward_summary,
        )
    
    def apply_transfer_scheme(self, task):
        transfer_list = task.get('transfer_options', [])
        transfer_idx = task.get('transfer_idx', 0)
        if transfer_idx < len(transfer_list):
            switch_ops = transfer_list[transfer_idx]['switch_ops']
            for op in switch_ops:
                if op['switch_id'] in self.net.switch.index:
                    self.net.switch.loc[op['switch_id'], "closed"] = op['closed']
    
    def step(self, actions, metric_callback=None):
        """执行一步模拟。

        LEGACY ENV INTERFACE:
        The action tuple is still (start, duration, transfer) for backward
        compatibility with old scripts. In the frozen current problem,
        duration is a fixed task parameter copied from ``duration_h`` by the
        canonical planner, not an optimized decision variable.
        
        Args:
            actions: 动作列表
            metric_callback: 可选的回调函数，用于导出指标
        """
        for agent_id in range(self.agent_num):
            region_tasks = [t for t in self.tasks if t.get('region_id') == agent_id]
            if len(region_tasks) > 0 and len(actions) > agent_id:
                agent_actions = actions[agent_id]
                for i, task in enumerate(region_tasks):
                    if i < len(agent_actions):
                        start, duration, transfer = agent_actions[i]
                        
                        # 确保转供方案索引有效
                        transfer_options = task.get('transfer_options', [])
                        if transfer >= len(transfer_options):
                            # 如果转供方案索引无效，使用默认方案
                            transfer = 0
                            print(f"警告: 任务 {task.get('task_id')} 的转供方案索引无效，使用默认方案")
                        
                        # 检查时间槽重叠和转供方案冲突
                        conflict_detected = False
                        for other_task in self.tasks:
                            if other_task.get('task_id') != task.get('task_id') and other_task.get('status') == 'assigned':
                                other_start = other_task.get('assigned_time_idx', 0)
                                other_duration = other_task.get('duration', 0)
                                # 检查时间槽是否重叠
                                if start < other_start + other_duration and start + duration > other_start:
                                    # 检查转供方案是否冲突
                                    if transfer_options and other_task.get('transfer_options'):
                                        task_transfer = transfer_options[transfer]
                                        other_transfer = other_task.get('transfer_options')[other_task.get('transfer_idx', 0)]
                                        
                                        # 检查是否存在互相转供的情况
                                        task_feeder = task.get('feeder_id')
                                        other_feeder = other_task.get('feeder_id')
                                        
                                        if task_feeder in other_transfer.get('transfer_feeders', []) and \
                                           other_feeder in task_transfer.get('transfer_feeders', []):
                                            conflict_detected = True
                                            print(f"警告: 任务 {task.get('task_id')} 与任务 {other_task.get('task_id')} 存在转供方案冲突")
                                            # 尝试选择下一个转供方案
                                            transfer = (transfer + 1) % len(transfer_options)
                                            print(f"  - 自动调整转供方案为: {transfer}")
                                            break
                        
                        task['assigned_time_idx'] = start
                        task['duration'] = duration
                        task['transfer_idx'] = transfer
                        task['status'] = 'assigned'
        
        # 注意：metric_callback 在 calc_total_reward 中被调用，这里显式传递搜索迭代编号
        import inspect
        frame = inspect.currentframe()
        try:
            # 兼容旧变量名 step，同时优先使用 search_step_idx/search_step
            caller_locals = frame.f_back.f_locals if frame.f_back else {}
            step_num = caller_locals.get(
                'search_step_idx',
                caller_locals.get('search_step', caller_locals.get('step', 0)),
            )
        except:
            step_num = 0
        
        # 创建包装回调
        if metric_callback is not None:
            original_callback = metric_callback
            def wrapped_callback(step, total_reward, test_results):
                return original_callback(step_num, total_reward, test_results)
            metric_callback = wrapped_callback
        
        total_reward = self.calc_total_reward(metric_callback=metric_callback)
        # 不要在所有任务分配后就结束，让模拟继续执行
        done = False
        info = {
            **self.task_definition_metadata,
            "planning_start_date": self.planning_start_date,
            "search_step_semantics": SEARCH_STEP_SEMANTICS,
            "calendar_time_semantics": CALENDAR_TIME_SEMANTICS,
            "benchmark_mode": BENCHMARK_MODE,
            "reward_summary": self.last_reward_summary,
        }
        return total_reward, done, info
    
    def _update_loads_for_time_slot(self, net, t):
        """根据时间槽更新负荷值 - 使用完整的负荷曲线"""
        if not self.load_data:
            return
        
        try:
            # 检查是否有完整的负荷曲线数据
            p_active_profiles = self.load_data.get('p_active_profiles', [])
            q_reactive_profiles = self.load_data.get('q_reactive_profiles', [])
            
            if hasattr(net, 'load') and len(net.load) > 0:
                for idx, load in net.load.iterrows():
                    bus = load['bus']
                    
                    if p_active_profiles and q_reactive_profiles and \
                       bus < len(p_active_profiles) and t < len(p_active_profiles[0]):
                        # 使用完整的负荷曲线数据
                        base_p = p_active_profiles[bus][t]
                        base_q = q_reactive_profiles[bus][t]
                    else:
                        # 回退到使用峰值+权重的方式
                        hours_per_day = len(self.hours)
                        day_idx = t // hours_per_day
                        hour_idx = t % hours_per_day
                        hour = self.hours[hour_idx]
                        
                        time_of_day_weights = {
                            6: 0.7, 7: 0.85, 8: 0.95, 9: 1.0, 10: 1.0, 11: 1.0, 12: 0.95,
                            13: 0.9, 14: 0.95, 15: 1.0, 16: 1.05, 17: 1.1, 18: 1.0
                        }
                        
                        day_of_week = day_idx % 7
                        day_weights = [1.0, 1.0, 1.0, 1.0, 1.0, 0.8, 0.7]
                        time_weight = time_of_day_weights.get(hour, 1.0)
                        day_weight = day_weights[day_of_week]
                        total_weight = time_weight * day_weight
                        
                        p_active = self.load_data.get('p_active_peak', [])
                        q_reactive = self.load_data.get('q_reactive_peak', [])
                        
                        if bus < len(p_active) and bus < len(q_reactive):
                            base_p = p_active[bus]
                            base_q = q_reactive[bus]
                            
                            if base_p == 0:
                                p_active_mean = self.load_data.get('p_active_mean', [])
                                if bus < len(p_active_mean):
                                    base_p = p_active_mean[bus]
                            
                            if base_q == 0:
                                q_reactive_mean = self.load_data.get('q_reactive_mean', [])
                                if bus < len(q_reactive_mean):
                                    base_q = q_reactive_mean[bus]
                            
                            base_p *= total_weight
                            base_q *= total_weight
                        else:
                            base_p = 0
                            base_q = 0
                    
                    # 更新负荷值（kW -> MW, kVar -> MVar）
                    net.load.loc[idx, 'p_mw'] = base_p / 1000.0
                    net.load.loc[idx, 'q_mvar'] = base_q / 1000.0
        except Exception as e:
            print(f"  - 警告: 更新负荷失败 {e}")
            import traceback
            traceback.print_exc()
    
    def _calculate_time_slot_reward(self, t):
        """计算单个时间槽的奖励组件（新奖励机制）"""
        net_copy = copy.deepcopy(self.net)
        
        # 根据时间槽更新负荷值
        self._update_loads_for_time_slot(net_copy, t)
        
        # 记录当前执行的任务
        active_tasks = []
        used_transfer_schemes = []
        
        for task in self.tasks:
            if task.get('status') == 'assigned' and \
            task.get('assigned_time_idx', 0) <= t < task.get('assigned_time_idx', 0) + task.get('duration', 0):
                active_tasks.append(task)
                
                # 停用要检修的设备
                if task.get('task_type') == 'node' and 'node_id' in task:
                    node_id = task['node_id']
                    
                    # 停用节点相关的线路和开关
                    for idx, line in net_copy.line.iterrows():
                        if line['from_bus'] == node_id or line['to_bus'] == node_id:
                            net_copy.line.loc[idx, 'in_service'] = False
                    for idx, switch in net_copy.switch.iterrows():
                        if switch['bus'] == node_id:
                            net_copy.switch.loc[idx, 'closed'] = False
                elif task.get('task_type') == 'line' and 'line_id' in task:
                    line_id = task['line_id']
                    
                    if line_id in net_copy.line.index:
                        net_copy.line.loc[line_id, 'in_service'] = False
                elif task.get('task_type') == 'switch' and 'switch_id' in task:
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
                else:
                    print(f"  - 警告: 任务 {task.get('task_id')} 转供方案索引无效，使用默认方案")
                    if transfer_list:
                        switch_ops = transfer_list[0]['switch_ops']
                        for op in switch_ops:
                            if op['switch_id'] in net_copy.switch.index:
                                net_copy.switch.loc[op['switch_id'], "closed"] = op['closed']
        
        try:
            # 关键逻辑：构建两个网络进行对比
            # 1. 原始网络（不应用任何检修任务，但应用转供方案）- 用于找出哪些是真正的计划检修区域
            net_planned = copy.deepcopy(self.net)
            
            # 在计划网络中只应用转供方案，不执行检修
            for task in self.tasks:
                if task.get('status') == 'assigned' and \
                task.get('assigned_time_idx', 0) <= t < task.get('assigned_time_idx', 0) + task.get('duration', 0):
                    transfer_list = task.get('transfer_options', [])
                    transfer_idx = task.get('transfer_idx', 0)
                    if transfer_idx < len(transfer_list):
                        switch_ops = transfer_list[transfer_idx]['switch_ops']
                        for op in switch_ops:
                            if op['switch_id'] in net_planned.switch.index:
                                net_planned.switch.loc[op['switch_id'], "closed"] = op['closed']
            
            # 检查计划网络的连通性（这应该是全连通的）
            from utils.data_utils import check_network_connectivity
            planned_connected, planned_isolated, planned_info = check_network_connectivity(net_planned)
            
            # 检查实际网络的连通性（有检修任务）
            is_connected, isolated_nodes, connectivity_info = check_network_connectivity(net_copy)
            
            # 关键逻辑：找出计划检修导致的孤立区域
            # 在计划网络中连通的节点，在实际网络中变成孤立的，就是计划检修导致的
            planned_connected_nodes = set(net_planned.bus.index) - planned_isolated if not planned_connected else set(net_planned.bus.index)
            
            # 过滤掉计划检修的孤立节点
            planned_isolated_nodes = []
            if not is_connected:
                # 计划检修的孤立节点：在计划网络中连通，但在实际网络中孤立的
                planned_isolated_nodes = [n for n in isolated_nodes if n in planned_connected_nodes]
                
                # 非计划孤立节点：在计划网络中就已经孤立的（真正的问题）
                unplanned_isolated = [n for n in isolated_nodes if n not in planned_connected_nodes]
                
                if unplanned_isolated:
                    print(f"  - ⚠️  发现 {len(unplanned_isolated)} 个非计划孤立节点: {unplanned_isolated}")
                    print(f"  - 计划检修导致的孤立节点: {planned_isolated_nodes}")
                else:
                    print(f"  - ℹ️  所有孤立节点都是计划检修导致的: {list(isolated_nodes)}")
                    # 全部都是计划内的，认为连通性是正常的
                    is_connected = True
            
            # 关键改进：如果所有孤立节点都是计划检修导致的，
            # 从网络中移除这些计划检修的节点和相关设备，只在正常连通部分运行潮流
            if is_connected and planned_isolated_nodes:
                # 创建一个新的网络副本，移除计划检修的孤立节点
                net_for_power_flow = copy.deepcopy(net_copy)
                
                # 移除计划检修的孤立节点
                nodes_to_remove = set(planned_isolated_nodes)
                
                # 移除与这些节点相关的线路
                lines_to_remove = []
                for idx, line in net_for_power_flow.line.iterrows():
                    if line['from_bus'] in nodes_to_remove or line['to_bus'] in nodes_to_remove:
                        lines_to_remove.append(idx)
                
                if lines_to_remove:
                    net_for_power_flow.line.drop(lines_to_remove, inplace=True)
                
                # 移除与这些节点相关的开关
                switches_to_remove = []
                for idx, switch in net_for_power_flow.switch.iterrows():
                    if switch['bus'] in nodes_to_remove or switch['element'] in nodes_to_remove:
                        switches_to_remove.append(idx)
                
                if switches_to_remove:
                    net_for_power_flow.switch.drop(switches_to_remove, inplace=True)
                
                # 移除与这些节点相关的负荷
                loads_to_remove = []
                for idx, load in net_for_power_flow.load.iterrows():
                    if load['bus'] in nodes_to_remove:
                        loads_to_remove.append(idx)
                
                if loads_to_remove:
                    net_for_power_flow.load.drop(loads_to_remove, inplace=True)
                
                # 最后移除节点
                net_for_power_flow.bus.drop([n for n in nodes_to_remove if n in net_for_power_flow.bus.index], inplace=True)
                
                print(f"  - 🔧 已从潮流计算网络中移除 {len(nodes_to_remove)} 个计划检修节点")
                net_copy = net_for_power_flow
            
            # 运行潮流计算，使用更稳定的算法
            try:
                pp.runpp(net_copy, numba=False, algorithm='nr', max_iteration=50, tolerance_mva=1e-3)
            except:
                # 如果牛顿-拉夫逊法失败，尝试使用高斯-赛德尔法
                pp.runpp(net_copy, numba=False, algorithm='gs', max_iteration=100)
            
            # 计算电压偏差和奖励
            voltages = net_copy.res_bus.vm_pu.values
            voltage_rewards = []
            total_voltage_deviation = 0.0
            
            for v in voltages:
                deviation = abs(v - 1.0)
                total_voltage_deviation += deviation
                
                if 0 <= deviation <= 0.05:  # 电压在±5%范围内
                    # 奖励：偏差越小，奖励越高，接近1.0时奖励最高
                    reward = 100 * np.exp(-20 * deviation)  # 指数奖励函数
                else:  # 电压超出±5%范围
                    # 惩罚：偏差越大，惩罚越高，指数增长
                    penalty = 100 * np.exp(10 * (deviation - 0.05))  # 指数惩罚函数
                    reward = -penalty
                
                voltage_rewards.append(reward)
            
            v_deviation = -sum(voltage_rewards)  # 转换为偏差值（正值表示偏差）
            
            # 计算重要节点电压偏差
            important_dev = 0.0
            important_rewards = []
            if 'important' in net_copy.bus:
                for bus_idx, bus in net_copy.bus.iterrows():
                    if bus['important']:
                        v = net_copy.res_bus.at[bus_idx, "vm_pu"]
                        deviation = abs(v - 1.0)
                        important_dev += deviation
                        
                        if 0 <= deviation <= 0.05:
                            reward = 200 * np.exp(-30 * deviation)  # 重要节点奖励更高
                        else:
                            penalty = 200 * np.exp(15 * (deviation - 0.05))  # 重要节点惩罚更重
                            reward = -penalty
                        
                        important_rewards.append(reward)
            else:
                # 如果没有标记重要节点，使用所有节点的50%权重
                important_dev = total_voltage_deviation * 0.5
                important_rewards = [r * 0.5 for r in voltage_rewards]
            
            # 检查电压越限
            voltage_violations = sum(1 for v in voltages if v < 0.95 or v > 1.05)
            
            # 检查潮流越限
            line_loading = []
            if hasattr(net_copy, 'line') and len(net_copy.line) > 0:
                for idx, line in net_copy.line.iterrows():
                    loading = net_copy.res_line.at[idx, 'loading_percent']
                    line_loading.append(loading)
            line_overloads = sum(1 for loading in line_loading if loading > 100)
            
            # 计算最大线路负载率
            max_loading = max(line_loading) if line_loading else 0
            
            # 计算平均电压偏差
            avg_voltage_dev = np.mean([abs(v - 1.0) for v in voltages]) if voltages.size > 0 else 0.0
            
            # 计算重要节点平均电压偏差
            avg_important_voltage_dev = 0.0
            if 'important' in net_copy.bus:
                important_voltages = []
                for bus_idx, bus in net_copy.bus.iterrows():
                    if bus['important']:
                        v = net_copy.res_bus.at[bus_idx, "vm_pu"]
                        important_voltages.append(abs(v - 1.0))
                avg_important_voltage_dev = np.mean(important_voltages) if important_voltages else avg_voltage_dev
            else:
                avg_important_voltage_dev = avg_voltage_dev
            
            # 记录测试结果 - 新奖励机制所需的组件
            test_result = {
                'time_slot': t,
                'active_tasks': len(active_tasks),
                'power_flow_success': True,
                'avg_voltage_deviation': avg_voltage_dev,
                'important_voltage_deviation': avg_important_voltage_dev,
                'voltage_violations': voltage_violations,
                'line_overloads': line_overloads,
                'max_line_loading': max_loading,
                'used_non_default_transfer': any(task.get('transfer_idx', 0) > 0 for task in active_tasks),
                # 添加完整数据用于指标导出
                'voltages': voltages.tolist() if hasattr(voltages, 'tolist') else list(voltages),
                'line_loading': line_loading,
                'avg_loading': avg_loading if (avg_loading := (sum(line_loading) / len(line_loading) if line_loading else 0.0)) is not None else 0.0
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
            
            test_result = {
                'time_slot': t,
                'active_tasks': len(active_tasks),
                'power_flow_success': False,
                'avg_voltage_deviation': 9999,
                'important_voltage_deviation': 9999,
                'voltage_violations': 999,
                'line_overloads': 999,
                'max_line_loading': 999,
                'error': error_msg
            }
        
        return test_result
    
    def calc_total_reward(self, metric_callback=None):
        """计算总奖励（新奖励机制，数值范围：[-10, 10]）
        
        Args:
            metric_callback: 可选的回调函数，用于导出指标，签名：callback(search_step, total_reward, test_results)
        """
        try:
            # 使用并行计算处理每个时间槽
            results = Parallel(n_jobs=self.reward_parallel_jobs, backend=self.reward_parallel_backend)(
                delayed(self._calculate_time_slot_reward)(t) for t in range(self.time_slots)
            )
            
            test_results = results
            
            # 统计指标
            successful_slots = sum(1 for r in test_results if r['power_flow_success'])
            total_slots = self.time_slots
            
            # 汇总所有成功时间槽的指标
            valid_results = [r for r in test_results if r['power_flow_success']]
            
            # 过滤掉 nan 值
            voltage_devs = [r['avg_voltage_deviation'] for r in valid_results if not np.isnan(r['avg_voltage_deviation'])]
            important_voltage_devs = [r['important_voltage_deviation'] for r in valid_results if not np.isnan(r['important_voltage_deviation'])]
            
            avg_voltage_dev = np.mean(voltage_devs) if voltage_devs else 0.0
            avg_important_voltage_dev = np.mean(important_voltage_devs) if important_voltage_devs else 0.0
            total_voltage_violations = sum(r['voltage_violations'] for r in valid_results)
            total_line_overloads = sum(r['line_overloads'] for r in valid_results)
            max_line_loading = max([r['max_line_loading'] for r in valid_results]) if valid_results else 0.0
            used_transfer = any(r['used_non_default_transfer'] for r in valid_results if r['active_tasks'] > 0)
            
            # 打印测试结果摘要
            print("\n=== 潮流验证测试结果 ===")
            print(f"成功计算的时间槽: {successful_slots}/{total_slots}")
            print(f"平均电压偏差: {avg_voltage_dev:.4f}")
            print(f"平均重要节点电压偏差: {avg_important_voltage_dev:.4f}")
            print(f"电压越限次数: {total_voltage_violations}")
            print(f"线路过载次数: {total_line_overloads}")
            print(f"最大线路负载率: {max_line_loading:.2f}%")
            
            # ========================================
            # 新奖励机制 - 所有数值除以100
            # ========================================
            
            # 1. 基础奖励 (权重 0.3, 范围 [0, 3])
            success_ratio = successful_slots / total_slots if total_slots > 0 else 0
            base_reward = 3.0 * success_ratio
            
            # 2. 电压质量奖励 (权重 0.3, 范围 [0, 3])
            # 优化：使用更精细的阶梯性设计，越靠近1.0 pu给越多奖励
            def get_voltage_score(dev):
                if dev <= 0.005:  # ±0.5% - 优秀
                    return 1.0
                elif dev <= 0.01:  # ±1%
                    return 0.95
                elif dev <= 0.015:  # ±1.5%
                    return 0.9
                elif dev <= 0.02:  # ±2%
                    return 0.8
                elif dev <= 0.025:  # ±2.5%
                    return 0.7
                elif dev <= 0.03:  # ±3%
                    return 0.6
                elif dev <= 0.035:  # ±3.5%
                    return 0.5
                elif dev <= 0.04:  # ±4%
                    return 0.4
                elif dev <= 0.045:  # ±4.5%
                    return 0.3
                elif dev <= 0.05:  # ±5% - 合格
                    return 0.2
                else:  # >±5% - 不合格
                    return 0.0
            
            voltage_score = get_voltage_score(avg_voltage_dev)
            voltage_reward = 3.0 * voltage_score
            
            # 3. 重要节点电压奖励 (权重 0.2, 范围 [0, 2])
            # 重要节点使用相同的阶梯函数
            important_score = get_voltage_score(avg_important_voltage_dev)
            important_reward = 2.0 * important_score
            
            # 4. 线路负载奖励 (权重 0.1, 范围 [0, 1])
            def get_loading_score(loading):
                if loading <= 50:
                    return 1.0
                elif loading <= 70:
                    return 0.7
                elif loading <= 100:
                    return 0.4
                else:
                    return 0.0
            
            loading_score = get_loading_score(max_line_loading)
            loading_reward = 1.0 * loading_score
            
            # 5. 转供方案奖励 (权重 0.1, 范围 [0.5, 1])
            has_active_tasks = any(r['active_tasks'] > 0 for r in test_results)
            if has_active_tasks:
                transfer_reward = 1.0 if used_transfer else 0.5
            else:
                transfer_reward = 1.0  # 无活跃任务给基准分
            
            # ========================================
            # 惩罚项 (封顶 [-9])
            # ========================================
            
            # 1. 电压越限惩罚 (每个 -0.1, 封顶 -2)
            voltage_penalty = min(total_voltage_violations * 0.1, 2.0)
            
            # 2. 线路过载惩罚 (每条 -0.2, 封顶 -2)
            line_penalty = min(total_line_overloads * 0.2, 2.0)
            
            # 3. 潮流失败惩罚 (每个时间槽 -0.5, 封顶 -5)
            failed_slots = total_slots - successful_slots
            power_flow_penalty = min(failed_slots * 0.5, 5.0)
            
            # ========================================
            # 总奖励计算 (范围 [-10, 10])
            # ========================================
            
            legacy_total_reward = (base_reward + voltage_reward + important_reward + 
                          loading_reward + transfer_reward)
            legacy_total_reward -= (voltage_penalty + line_penalty + power_flow_penalty)
            legacy_total_reward = max(min(legacy_total_reward, 10.0), -10.0)

            # Safety-v2 reward:
            # - keep hard safety and completion visible after violations exceed
            #   the old capped penalty threshold;
            # - normalize risk by evaluated bus/line observations instead of
            #   using raw counts only;
            # - preserve legacy reward by default for historical reproducibility.
            voltage_values = []
            for result in valid_results:
                for value in (result.get('voltages', []) or []):
                    try:
                        numeric_value = float(value)
                    except (TypeError, ValueError):
                        continue
                    if np.isfinite(numeric_value):
                        voltage_values.append(numeric_value)
            line_loading_values = []
            for result in valid_results:
                for value in (result.get('line_loading', []) or []):
                    try:
                        numeric_value = float(value)
                    except (TypeError, ValueError):
                        continue
                    if np.isfinite(numeric_value):
                        line_loading_values.append(numeric_value)
            voltage_observation_count = len(voltage_values)
            line_observation_count = len(line_loading_values)
            voltage_violation_rate = (
                total_voltage_violations / max(voltage_observation_count, 1)
            )
            line_overload_rate = (
                total_line_overloads / max(line_observation_count, 1)
            )
            voltage_severity = 0.0
            if voltage_observation_count:
                voltage_severity = sum(
                    max(abs(float(v) - 1.0) - 0.05, 0.0) / 0.05
                    for v in voltage_values
                ) / max(voltage_observation_count, 1)
            overload_severity = 0.0
            if line_observation_count:
                overload_severity = sum(
                    max(float(loading) - 100.0, 0.0) / 100.0
                    for loading in line_loading_values
                ) / max(line_observation_count, 1)
            max_loading_excess = max(max_line_loading - 100.0, 0.0) / 100.0
            non_convergence_rate = failed_slots / max(total_slots, 1)
            scheduled_tasks = [
                task for task in self.tasks
                if task.get('status') == 'assigned'
                and int(task.get('assigned_time_idx', total_slots)) < total_slots
            ]
            task_completion_ratio = len(scheduled_tasks) / max(len(self.tasks), 1)
            priority_weights = [
                max(1.0, 4.0 - float(task.get('priority', 3))) for task in self.tasks
            ]
            scheduled_ids = {int(task.get('task_id', -1)) for task in scheduled_tasks}
            priority_completion_ratio = (
                sum(
                    weight
                    for task, weight in zip(self.tasks, priority_weights)
                    if int(task.get('task_id', -1)) in scheduled_ids
                ) / max(sum(priority_weights), 1.0)
            )
            transfer_cost = (
                sum(1 for task in scheduled_tasks if int(task.get('transfer_idx', 0)) > 0)
                / max(len(scheduled_tasks), 1)
            )
            voltage_margin_score = max(0.0, 1.0 - avg_voltage_dev / 0.05)
            loading_margin_score = max(0.0, min(1.0, (120.0 - max_line_loading) / 70.0))
            safety_v2_raw = (
                4.0 * success_ratio
                + 2.0 * task_completion_ratio
                + 1.0 * priority_completion_ratio
                + 1.5 * voltage_margin_score
                + 1.5 * loading_margin_score
                - 6.0 * non_convergence_rate
                - 5.0 * (line_overload_rate + overload_severity + max_loading_excess)
                - 3.0 * (voltage_violation_rate + voltage_severity)
                - 0.2 * transfer_cost
            )
            safety_v2_reward = max(min(safety_v2_raw, 10.0), -10.0)

            reward_mode = os.getenv("DN_REWARD_MODE", "legacy").strip().lower()
            total_reward = safety_v2_reward if reward_mode in {"safety_v2", "v2"} else legacy_total_reward
            
            # 打印奖励明细
            print(f"\n=== 奖励明细 (范围: [-10, 10]) ===")
            print(f"  基础奖励: {base_reward:.2f} (成功率: {success_ratio*100:.1f}%)")
            print(f"  电压质量奖励: {voltage_reward:.2f} (得分: {voltage_score*100:.0f}%)")
            print(f"  重要节点奖励: {important_reward:.2f} (得分: {important_score*100:.0f}%)")
            print(f"  线路负载奖励: {loading_reward:.2f} (得分: {loading_score*100:.0f}%)")
            print(f"  转供方案奖励: {transfer_reward:.2f}")
            print(f"  - 电压越限惩罚: -{voltage_penalty:.2f} ({total_voltage_violations}次)")
            print(f"  - 线路过载惩罚: -{line_penalty:.2f} ({total_line_overloads}次)")
            print(f"  - 潮流失败惩罚: -{power_flow_penalty:.2f} ({failed_slots}次)")
            print(f"  总奖励: {total_reward:.2f} (mode={reward_mode})")
            if reward_mode in {"safety_v2", "v2"}:
                print(
                    "  safety_v2: "
                    f"voltage_rate={voltage_violation_rate:.4f}, "
                    f"line_rate={line_overload_rate:.4f}, "
                    f"completion={task_completion_ratio:.4f}, "
                    f"priority_completion={priority_completion_ratio:.4f}"
                )
            
            # 检查是否有严重问题
            if total_voltage_violations > 0:
                print("⚠️  警告：存在电压越限情况")
            if total_line_overloads > 0:
                print("⚠️  警告：存在线路过载情况")
            
            # 调用回调函数导出指标（如果有）
            if metric_callback is not None:
                try:
                    metric_callback(0, total_reward, test_results)
                except Exception as e:
                    print(f"警告：指标回调执行失败：{e}")

            self.last_test_results = test_results
            self.last_reward_summary = {
                "successful_slots": successful_slots,
                "failed_slots": failed_slots,
                "total_slots": total_slots,
                "avg_voltage_deviation": float(avg_voltage_dev),
                "avg_important_voltage_deviation": float(avg_important_voltage_dev),
                "total_voltage_violations": int(total_voltage_violations),
                "total_line_overloads": int(total_line_overloads),
                "max_line_loading": float(max_line_loading),
                "used_non_default_transfer": bool(used_transfer),
                "total_reward": float(total_reward),
                "legacy_total_reward": float(legacy_total_reward),
                "safety_v2_reward": float(safety_v2_reward),
                "reward_mode": reward_mode,
                "voltage_observation_count": int(voltage_observation_count),
                "line_observation_count": int(line_observation_count),
                "voltage_violation_rate": float(voltage_violation_rate),
                "line_overload_rate": float(line_overload_rate),
                "voltage_severity": float(voltage_severity),
                "overload_severity": float(overload_severity),
                "max_loading_excess": float(max_loading_excess),
                "task_completion_ratio": float(task_completion_ratio),
                "priority_completion_ratio": float(priority_completion_ratio),
                "transfer_cost": float(transfer_cost),
            }
            
            return total_reward
            
        except Exception as e:
            print(f"  - 奖励计算失败: {e}")
            import traceback
            traceback.print_exc()
            return -10.0  # 如果计算失败，给最低奖励
    
    def restore_net(self):
        pass
    
    def deactivate_element(self, task):
        pass
    
    def get_obs_agent(self, agent_id):
        region = self.agents[agent_id]
        tasks_window = [t for t in self.tasks if t.get("region_id") == region and t.get("status", "unassigned") != "cancelled"]
        tasks_window = sorted(tasks_window, key=lambda x: x.get("start_time", ""))
        tasks_window = tasks_window[:self.window_size]
        features = []
        for t in tasks_window:
            features.extend([
                t.get("priority", 2) / 3.0,
                1.0 if t.get("task_type") == "node" else 0.0,
                1.0 if t.get("needs_transfer", False) else 0.0
            ])
        while len(features) < self.window_size * 3:
            features.append(0)
        return np.array(features, dtype=np.float32)
    
    def get_obs(self):
        return [self.get_obs_agent(i) for i in range(self.agent_num)]
    
    def get_state(self):
        feat = []
        for v in [1, 2, 3]:
            count = sum(1 for t in self.tasks if t.get("priority", 2) == v and t.get("status", "unassigned") != "cancelled")
            feat.append(count / max(len(self.tasks), 1))
        feat.append(0)
        return np.array(feat, dtype=np.float32)
    
    def get_obs_size(self):
        return self.window_size * 3
    
    def get_state_size(self):
        return 4
    
    def get_total_actions(self):
        return self.time_slots
    
    def get_avail_agent_actions(self, agent_id):
        # 返回一个一维数组，表示每个动作的可用性
        # 对于配电网检修任务，所有时间槽都是可用的
        return [1] * self.time_slots
    
    def get_avail_actions(self):
        # 返回一个二维数组，其中每个智能体对应一个一维数组
        return [self.get_avail_agent_actions(i) for i in range(self.agent_num)]
    
    def get_env_info(self):
        return {
            "state_shape": self.get_state_size(),
            "obs_shape": self.get_obs_size(),
            "n_actions": self.get_total_actions(),
            "n_agents": self.agent_num,
            "episode_limit": self.episode_limit,
            **self.task_definition_metadata,
            "planning_start_date": self.planning_start_date,
        }


def generate_yantian_maintenance_tasks(net, feeders, feeder_map, n_nodes=2, n_single_lines=5, 
                                       n_single_switches=5, n_single_trafos=1, 
                                       start_date="2025-05-01", planning_horizon_days=None, days_span=None):
    """基于盐田区402网络生成30天检修计划任务台账。"""
    print("=== 生成盐田区402检修任务 ===")
    
    tasks = []
    task_id = 1
    planning_days = resolve_planning_horizon_days(
        planning_horizon_days=planning_horizon_days,
        days_span=days_span,
    )
    
    def get_random_datetime():
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        random_day = random.randint(0, planning_days - 1)
        random_hour = random.randint(7, 17)
        dt = start_dt + timedelta(days=random_day)
        return f"{dt.strftime('%Y-%m-%d')} {random_hour:02d}:00"

    def get_feeder_id(bus_id, default=1):
        return feeder_map.get(bus_id, feeder_map.get(str(bus_id), default))
    
    # 生成节点级任务
    if n_nodes > 0:
        all_buses = list(net.bus.index)
        selected_buses = random.sample(all_buses, min(n_nodes, len(all_buses)))
        for bus_id in selected_buses:
            feeder_id = get_feeder_id(bus_id, 1)
            related_equipment = {
                "lines": [],
                "switches": [],
                "trafos": []
            }
            
            for idx, line in net.line.iterrows():
                if line["from_bus"] == bus_id or line["to_bus"] == bus_id:
                    related_equipment["lines"].append(int(idx))
            
            for idx, switch in net.switch.iterrows():
                if switch["bus"] == bus_id:
                    related_equipment["switches"].append(int(idx))
            
            if hasattr(net, 'trafo'):
                for idx, trafo in net.trafo.iterrows():
                    if trafo["hv_bus"] == bus_id or trafo["lv_bus"] == bus_id:
                        related_equipment["trafos"].append(int(idx))
            
            node_name = net.bus.at[bus_id, "name"] if "name" in net.bus.columns else f"bus{bus_id}"
            tasks.append({
                "task_id": task_id,
                "task_type": "node",
                "feeder_id": feeder_id,
                "node_id": bus_id,
                "node_name": node_name,
                "action": "检修",
                "start_time": get_random_datetime(),
                "duration_h": random.choice([4, 6, 8]),
                "priority": random.randint(1, 3),
                "equipment": related_equipment,
                "equipment_counts": {k: len(v) for k, v in related_equipment.items()},
                "affected_buses": [bus_id],
                "needs_transfer": True,
                "desc": f"节点{node_name}({bus_id})检修计划",
                **build_task_definition_metadata(
                    eval_window_days=DEFAULT_EVAL_WINDOW_DAYS,
                    planning_horizon_days=planning_days,
                ),
            })
            task_id += 1
    
    # 生成线路级任务
    if n_single_lines > 0:
        all_lines = list(net.line.index)
        selected_lines = random.sample(all_lines, min(n_single_lines, len(all_lines)))
        for line_id in selected_lines:
            line = net.line.loc[line_id]
            feeder_id = get_feeder_id(line['from_bus'], 1)
            tasks.append({
                "task_id": task_id,
                "task_type": "line",
                "feeder_id": feeder_id,
                "line_id": line_id,
                "action": "检修",
                "start_time": get_random_datetime(),
                "duration_h": random.choice([4, 6, 8]),
                "priority": random.randint(1, 3),
                "affected_buses": [line['from_bus'], line['to_bus']],
                "needs_transfer": True,
                "desc": f"线路{line_id}检修计划",
                **build_task_definition_metadata(
                    eval_window_days=DEFAULT_EVAL_WINDOW_DAYS,
                    planning_horizon_days=planning_days,
                ),
            })
            task_id += 1
    
    # 生成开关级任务
    if n_single_switches > 0:
        all_switches = list(net.switch.index)
        selected_switches = random.sample(all_switches, min(n_single_switches, len(all_switches)))
        for switch_id in selected_switches:
            switch = net.switch.loc[switch_id]
            feeder_id = get_feeder_id(switch['bus'], 1)
            tasks.append({
                "task_id": task_id,
                "task_type": "switch",
                "feeder_id": feeder_id,
                "switch_id": switch_id,
                "action": "检修",
                "start_time": get_random_datetime(),
                "duration_h": random.choice([2, 4, 6]),
                "priority": random.randint(1, 3),
                "affected_buses": [switch['bus']],
                "needs_transfer": True,
                "desc": f"开关{switch_id}检修计划",
                **build_task_definition_metadata(
                    eval_window_days=DEFAULT_EVAL_WINDOW_DAYS,
                    planning_horizon_days=planning_days,
                ),
            })
            task_id += 1
    
    print(f"  - 生成 {len(tasks)} 个检修任务")
    return tasks


if __name__ == "__main__":
    # 测试加载数据
    data_dir = '/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance'
    net, feeders, feeder_map, inter_feeder_switch_map, load_data = load_network_data(data_dir)
    
    if net is not None:
        # 生成测试任务
        tasks = generate_yantian_maintenance_tasks(net, feeders, feeder_map)
        
        # 创建环境
        env = GridMaintenanceEnvYantian(initial_tasks=tasks)
        print(f"\n  - 环境创建成功: {env.agent_num} 个智能体")
        
        # 测试重置
        obs, state = env.reset()
        print(f"  - 观测形状: {len(obs)} agents, 每个 {obs[0].shape if obs else 'N/A'}")
