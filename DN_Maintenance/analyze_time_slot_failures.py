#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析哪些时间槽计算失败以及原因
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
import json

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def generate_two_transfer_tasks(net, feeders, feeder_map):
    """生成两个需要转供的任务（固定任务，便于分析）"""
    print("\n=== 生成两个需要转供的任务（固定） ===")
    
    tasks = []
    
    # 任务1: 线路任务
    tasks.append({
        "task_id": 1,
        "task_type": "line",
        "feeder_id": 1,
        "line_id": 93,
        "start_time": "2025-05-01 09:00",
        "duration_h": 6,
        "priority": 2,
        "equipment": {"lines": [93]},
        "equipment_counts": {"lines": 1},
        "affected_lines": [93],
        "needs_transfer": True,
        "desc": "线路93检修（需要转供）"
    })
    print(f"✅ 任务1: 线路93检修，需要转供")
    
    # 任务2: 节点任务
    tasks.append({
        "task_id": 2,
        "task_type": "node",
        "feeder_id": 4,
        "node_id": 373,
        "start_time": "2025-05-01 09:00",
        "duration_h": 6,
        "priority": 1,
        "equipment": {"nodes": [373]},
        "equipment_counts": {"nodes": 1},
        "affected_buses": [373],
        "needs_transfer": True,
        "desc": "节点373检修（需要转供）"
    })
    print(f"✅ 任务2: 节点373检修，需要转供")
    
    return tasks

def analyze_time_slot_failures():
    """分析时间槽失败原因"""
    data_dir = os.path.dirname(os.path.abspath(__file__))
    
    try:
        # 加载网络数据
        print("=== 加载网络数据 ===")
        net, feeders, feeder_map, inter_feeder_switch_map, load_data = load_network_data(data_dir)
        print(f"网络数据加载成功: {len(feeders)} 个馈线, {len(net.bus)} 个节点")
        
        # 生成两个固定任务
        tasks = generate_two_transfer_tasks(net, feeders, feeder_map)
        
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
        
        # 手动分配任务（固定分配，便于分析）
        print("\n=== 手动分配任务 ===")
        actions = []
        
        for agent_id in range(env.agent_num):
            region_tasks = [t for t in env.tasks if t.get('region_id') == agent_id]
            agent_actions = []
            
            for task in region_tasks:
                # 固定分配：任务1在第1天09:00开始，任务2在第1天09:00开始，都用转供方案1
                start = 3  # 第1天09:00 (时间槽索引 0-12 是第1天 06:00-18:00)
                duration = 6
                transfer = 0  # 转供方案1
                agent_actions.append((start, duration, transfer))
            
            actions.append(agent_actions)
        
        # 执行动作
        print("\n=== 执行动作 ===")
        reward, done, info = env.step(actions)
        
        # 现在逐个分析每个时间槽
        print(f"\n{'='*80}")
        print(f"🔍 开始逐个分析 {env.time_slots} 个时间槽")
        print(f"{'='*80}")
        
        failed_slots = []
        successful_slots = []
        
        # 复制环境，逐个测试每个时间槽
        for t in range(env.time_slots):
            day_idx = t // len(env.hours)
            hour_idx = t % len(env.hours)
            hour = env.hours[hour_idx]
            
            print(f"\n--- 时间槽 {t:2d} (第{day_idx+1}天 {hour:02d}:00) ---")
            
            try:
                # 调用单个时间槽的计算
                v_dev, imp_dev, test_result = env._calculate_time_slot_reward(t)
                
                if 'error' in test_result:
                    print(f"❌ 失败: {test_result['error']}")
                    failed_slots.append({
                        'time_slot': t,
                        'day': day_idx + 1,
                        'hour': hour,
                        'error': test_result['error']
                    })
                else:
                    print(f"✅ 成功: 电压偏差={v_dev:.2f}, 重要节点偏差={imp_dev:.2f}")
                    successful_slots.append({
                        'time_slot': t,
                        'day': day_idx + 1,
                        'hour': hour,
                        'voltage_deviation': v_dev,
                        'important_deviation': imp_dev
                    })
                    
            except Exception as e:
                print(f"❌ 异常: {str(e)}")
                import traceback
                traceback.print_exc()
                failed_slots.append({
                    'time_slot': t,
                    'day': day_idx + 1,
                    'hour': hour,
                    'error': str(e)
                })
        
        # 总结
        print(f"\n{'='*80}")
        print(f"📊 分析总结")
        print(f"{'='*80}")
        print(f"总时间槽: {env.time_slots}")
        print(f"成功: {len(successful_slots)}")
        print(f"失败: {len(failed_slots)}")
        
        if failed_slots:
            print(f"\n❌ 失败的时间槽详情:")
            for slot in failed_slots:
                print(f"  时间槽 {slot['time_slot']:2d} (第{slot['day']}天 {slot['hour']:02d}:00): {slot['error']}")
        
        # 按天统计
        print(f"\n📅 按天统计:")
        for day in range(1, 8):
            day_success = sum(1 for s in successful_slots if s['day'] == day)
            day_failed = sum(1 for f in failed_slots if f['day'] == day)
            print(f"  第{day}天: 成功 {day_success}, 失败 {day_failed}")
        
        # 保存详细结果
        results = {
            'successful': successful_slots,
            'failed': failed_slots
        }
        
        output_path = os.path.join(data_dir, 'time_slot_analysis.json')
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"\n💾 详细分析结果已保存到: {output_path}")
        
        return results
        
    except Exception as e:
        print(f"分析失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    analyze_time_slot_failures()
