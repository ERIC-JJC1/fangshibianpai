#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
诊断转供方案后潮流不收敛的原因
"""

import os
import sys
import logging
import copy
import json

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from task_env_yantian import GridMaintenanceEnvYantian, generate_yantian_maintenance_tasks
from utils.data_utils import load_network_data, check_network_connectivity
import random
import numpy as np
import pandapower as pp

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
        
        # 生成两个需要转供的任务
        print("\n=== 生成两个需要转供的任务 ===")
        tasks = generate_yantian_maintenance_tasks(
            net, feeders, feeder_map,
            n_nodes=1,
            n_single_lines=1,
            n_single_switches=0,
            start_date="2025-05-01",
            planning_horizon_days=30
        )
        
        # 创建环境
        print("\n=== 创建环境 ===")
        env = GridMaintenanceEnvYantian(
            data_dir=data_dir,
            initial_tasks=tasks
        )
        print(f"环境创建成功: {env.agent_num} 个智能体, {env.time_slots} 个时间槽")
        
        # 重置环境
        env.reset()
        
        # 进行10步测试
        num_steps = 10
        print(f"\n{'='*80}")
        print(f"开始诊断测试 ({num_steps}步)")
        print(f"{'='*80}")
        
        failed_slots_info = []
        
        for step in range(num_steps):
            print(f"\n{'='*60}")
            print(f"步骤 {step+1}/{num_steps}")
            print(f"{'='*60}")
            
            # 生成动作
            actions = []
            for agent_id in range(env.agent_num):
                region_tasks = [t for t in env.tasks if t.get('region_id') == agent_id]
                agent_actions = []
                
                for task in region_tasks:
                    start = random.randint(0, env.time_slots - 1)
                    duration = task.get('duration_h', 4)
                    transfer_options = task.get('transfer_options', [])
                    transfer = random.randint(0, max(0, len(transfer_options) - 1))
                    agent_actions.append((start, duration, transfer))
                
                actions.append(agent_actions)
            
            # 执行动作
            reward, done, info = env.step(actions)
            
            # 现在分析这个分配方案
            print(f"\n📋 当前任务分配:")
            for task in env.tasks:
                if task.get('status') == 'assigned':
                    start_idx = task.get('assigned_time_idx', 0)
                    duration = task.get('duration', 0)
                    transfer_idx = task.get('transfer_idx', 0)
                    print(f"  任务{task.get('task_id')}: 时间槽{start_idx}开始, 持续{duration}小时, 转供方案{transfer_idx+1}")
            
            # 找出不成功的时间槽并分析
            print(f"\n🔍 分析每个时间槽...")
            step_failed_slots = []
            
            for t in range(env.time_slots):
                # 检查这个时间槽是否有任务在执行
                active_tasks = []
                for task in env.tasks:
                    if task.get('status') == 'assigned' and \
                       task.get('assigned_time_idx', 0) <= t < task.get('assigned_time_idx', 0) + task.get('duration', 0):
                        active_tasks.append(task)
                
                if not active_tasks:
                    continue  # 跳过没有任务的时间槽
                
                # 创建网络副本并应用任务
                net_copy = copy.deepcopy(env.net)
                
                # 应用任务和转供方案
                for task in active_tasks:
                    # 停用设备
                    if task.get('task_type') == 'node' and 'node_id' in task:
                        node_id = task['node_id']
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
                    
                    # 应用转供方案
                    transfer_list = task.get('transfer_options', [])
                    transfer_idx = task.get('transfer_idx', 0)
                    if transfer_idx < len(transfer_list):
                        switch_ops = transfer_list[transfer_idx]['switch_ops']
                        for op in switch_ops:
                            if op['switch_id'] in net_copy.switch.index:
                                net_copy.switch.loc[op['switch_id'], "closed"] = op['closed']
                
                # 更新负荷
                _update_loads_for_time_slot(net_copy, load_data, t, env.hours)
                
                # 检查连通性
                is_connected, isolated_nodes, connectivity_info = check_network_connectivity(net_copy)
                
                # 尝试潮流计算
                power_flow_success = False
                error_msg = ""
                try:
                    pp.runpp(net_copy, numba=False, algorithm='nr', max_iteration=50, tolerance_mva=1e-3)
                    power_flow_success = True
                except Exception as e:
                    error_msg = str(e)
                
                # 记录结果
                if not power_flow_success or not is_connected:
                    print(f"\n⚠️  时间槽 {t} 失败:")
                    print(f"   - 连通性: {'✅' if is_connected else '❌ 失败'}")
                    if not is_connected:
                        print(f"   - 孤立节点: {list(isolated_nodes)}")
                    print(f"   - 潮流计算: {'✅' if power_flow_success else f'❌ 失败 - {error_msg[:100]}'}")
                    print(f"   - 活跃任务数: {len(active_tasks)}")
                    
                    # 记录开关状态
                    closed_switches = len(net_copy.switch[net_copy.switch.closed == True])
                    open_switches = len(net_copy.switch[net_copy.switch.closed == False])
                    print(f"   - 开关状态: 闭合 {closed_switches}, 打开 {open_switches}")
                    
                    # 记录线路状态
                    in_service_lines = len(net_copy.line[net_copy.line.in_service == True])
                    out_service_lines = len(net_copy.line[net_copy.line.in_service == False])
                    print(f"   - 线路状态: 运行中 {in_service_lines}, 停运 {out_service_lines}")
                    
                    # 保存详细信息
                    step_failed_slots.append({
                        'step': step + 1,
                        'time_slot': t,
                        'is_connected': is_connected,
                        'isolated_nodes': list(isolated_nodes) if not is_connected else [],
                        'power_flow_success': power_flow_success,
                        'error_msg': error_msg,
                        'active_tasks': [t.get('task_id') for t in active_tasks],
                        'connectivity_info': connectivity_info
                    })
            
            failed_slots_info.extend(step_failed_slots)
            
            print(f"\n步骤 {step+1} 完成，奖励: {reward:.2f}")
        
        # 保存失败信息到文件
        output_file = os.path.join(data_dir, 'failed_slots_diagnosis.json')
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(failed_slots_info, f, indent=2, ensure_ascii=False)
        
        # 总结分析
        print(f"\n{'='*80}")
        print(f"📊 诊断总结")
        print(f"{'='*80}")
        print(f"总测试步数: {num_steps}")
        print(f"发现失败时间槽总数: {len(failed_slots_info)}")
        
        if failed_slots_info:
            # 统计失败原因
            connectivity_failures = sum(1 for s in failed_slots_info if not s['is_connected'])
            power_flow_failures = sum(1 for s in failed_slots_info if not s['power_flow_success'])
            
            print(f"\n失败原因统计:")
            print(f"  - 网络连通性失败: {connectivity_failures}")
            print(f"  - 潮流计算失败: {power_flow_failures}")
            
            # 统计最常出现的孤立节点
            all_isolated = []
            for s in failed_slots_info:
                all_isolated.extend(s['isolated_nodes'])
            
            if all_isolated:
                from collections import Counter
                node_counts = Counter(all_isolated)
                print(f"\n最常出现的孤立节点:")
                for node, count in node_counts.most_common(10):
                    print(f"  - 节点 {node}: 出现 {count} 次")
        
        print(f"\n详细诊断信息已保存到: {output_file}")
        
    except Exception as e:
        print(f"测试失败: {e}")
        import traceback
        traceback.print_exc()

def _update_loads_for_time_slot(net, load_data, t, hours):
    """根据时间槽更新负荷值"""
    if not load_data:
        return
    
    try:
        p_active_profiles = load_data.get('p_active_profiles', [])
        q_reactive_profiles = load_data.get('q_reactive_profiles', [])
        
        if hasattr(net, 'load') and len(net.load) > 0:
            for idx, load in net.load.iterrows():
                bus = load['bus']
                
                if p_active_profiles and q_reactive_profiles and \
                   bus < len(p_active_profiles) and t < len(p_active_profiles[0]):
                    base_p = p_active_profiles[bus][t]
                    base_q = q_reactive_profiles[bus][t]
                else:
                    hours_per_day = len(hours)
                    day_idx = t // hours_per_day
                    hour_idx = t % hours_per_day
                    hour = hours[hour_idx]
                    
                    time_of_day_weights = {
                        6: 0.7, 7: 0.85, 8: 0.95, 9: 1.0, 10: 1.0, 11: 1.0, 12: 0.95,
                        13: 0.9, 14: 0.95, 15: 1.0, 16: 1.05, 17: 1.1, 18: 1.0
                    }
                    
                    day_of_week = day_idx % 7
                    day_weights = [1.0, 1.0, 1.0, 1.0, 1.0, 0.8, 0.7]
                    time_weight = time_of_day_weights.get(hour, 1.0)
                    day_weight = day_weights[day_of_week]
                    total_weight = time_weight * day_weight
                    
                    p_active = load_data.get('p_active_peak', [])
                    q_reactive = load_data.get('q_reactive_peak', [])
                    
                    if bus < len(p_active) and bus < len(q_reactive):
                        base_p = p_active[bus]
                        base_q = q_reactive[bus]
                        
                        if base_p == 0:
                            p_active_mean = load_data.get('p_active_mean', [])
                            if bus < len(p_active_mean):
                                base_p = p_active_mean[bus]
                        
                        if base_q == 0:
                            q_reactive_mean = load_data.get('q_reactive_mean', [])
                            if bus < len(q_reactive_mean):
                                base_q = q_reactive_mean[bus]
                        
                        base_p *= total_weight
                        base_q *= total_weight
                    else:
                        base_p = 0
                        base_q = 0
                
                net.load.loc[idx, 'p_mw'] = base_p / 1000.0
                net.load.loc[idx, 'q_mvar'] = base_q / 1000.0
    except Exception as e:
        print(f"  - 警告: 更新负荷失败 {e}")

if __name__ == "__main__":
    main()
