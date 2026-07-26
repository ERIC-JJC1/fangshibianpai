#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
创建真实场景的合成负荷曲线
"""

import numpy as np
import json
import os

def create_synthetic_load_profiles(num_buses=402, num_time_slots=91):
    """
    创建合成的真实场景负荷曲线
    
    参数:
        num_buses: 节点数量
        num_time_slots: 时间槽数量 (7天 * 13小时 = 91个时间槽)
    
    返回:
        包含负荷数据的字典
    """
    print("=== 创建合成的真实场景负荷曲线 ===")
    
    # 负荷类型分布
    load_types = {
        'residential': 0.45,   # 居民负荷
        'commercial': 0.35,    # 商业负荷
        'industrial': 0.20     # 工业负荷
    }
    
    # 初始化负荷数据
    p_active = np.zeros((num_buses, num_time_slots))
    q_reactive = np.zeros((num_buses, num_time_slots))
    
    # 为每个节点分配负荷类型
    np.random.seed(42)
    bus_types = np.random.choice(
        list(load_types.keys()), 
        size=num_buses, 
        p=list(load_types.values())
    )
    
    # 小时索引: 0-12 对应 6点到18点
    hours = list(range(6, 19))
    
    for bus_idx in range(num_buses):
        bus_type = bus_types[bus_idx]
        
        # 基础负荷大小 (kW)
        if bus_type == 'residential':
            base_p = np.random.uniform(5, 50)
            base_q = base_p * 0.3  # 居民负荷功率因数约0.95
        elif bus_type == 'commercial':
            base_p = np.random.uniform(20, 200)
            base_q = base_p * 0.4  # 商业负荷功率因数约0.93
        else:  # industrial
            base_p = np.random.uniform(50, 500)
            base_q = base_p * 0.5  # 工业负荷功率因数约0.90
        
        for t in range(num_time_slots):
            day_idx = t // len(hours)  # 0-6
            hour_idx = t % len(hours)  # 0-12
            hour = hours[hour_idx]
            day_of_week = day_idx % 7
            
            # 时段权重
            if bus_type == 'residential':
                # 居民负荷：早晚高峰
                if 6 <= hour <= 8:  # 早上
                    time_weight = 0.6 + 0.4 * np.sin(np.pi * (hour - 6) / 4)
                elif 17 <= hour <= 18:  # 晚上
                    time_weight = 0.7 + 0.3 * np.sin(np.pi * (hour - 17) / 2)
                elif 9 <= hour <= 16:  # 白天
                    time_weight = 0.4 + 0.2 * np.random.uniform(-0.1, 0.1)
                else:
                    time_weight = 0.3
                
                # 周末居民负荷更高
                if day_of_week >= 5:  # 周六日
                    time_weight *= 1.3
                    
            elif bus_type == 'commercial':
                # 商业负荷：工作日白天高，晚上低，周末低
                if day_of_week < 5:  # 工作日
                    if 9 <= hour <= 17:
                        time_weight = 1.0 + 0.2 * np.sin(np.pi * (hour - 9) / 8)
                    else:
                        time_weight = 0.3
                else:  # 周末
                    if 10 <= hour <= 16:
                        time_weight = 0.6
                    else:
                        time_weight = 0.2
                    
            else:  # industrial
                # 工业负荷：工作日相对稳定，周末低
                if day_of_week < 5:  # 工作日
                    if 7 <= hour <= 18:
                        time_weight = 0.9 + 0.1 * np.sin(np.pi * (hour - 7) / 11)
                    else:
                        time_weight = 0.6
                else:  # 周末
                    time_weight = 0.3
            
            # 添加随机波动
            time_weight *= (1 + np.random.normal(0, 0.05))
            time_weight = max(0.1, time_weight)
            
            # 计算负荷
            p_active[bus_idx, t] = base_p * time_weight
            q_reactive[bus_idx, t] = base_q * time_weight
    
    # 计算统计信息
    print(f"  - 节点数量: {num_buses}")
    print(f"  - 时间槽数量: {num_time_slots}")
    print(f"  - 有功功率范围: {p_active.min():.2f} - {p_active.max():.2f} kW")
    print(f"  - 无功功率范围: {q_reactive.min():.2f} - {q_reactive.max():.2f} kVar")
    
    # 保存为JSON格式
    load_data = {
        'p_active_peak': p_active[:, 0].tolist(),  # 第一个时间槽作为峰值参考
        'q_reactive_peak': q_reactive[:, 0].tolist(),
        'p_active_mean': np.mean(p_active, axis=1).tolist(),
        'q_reactive_mean': np.mean(q_reactive, axis=1).tolist(),
        'p_active_profiles': p_active.tolist(),  # 完整的负荷曲线
        'q_reactive_profiles': q_reactive.tolist(),
        'bus_types': bus_types.tolist(),
        'description': 'Synthetic load profiles with residential, commercial, and industrial patterns'
    }
    
    return load_data

def main():
    data_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 创建合成负荷数据
    load_data = create_synthetic_load_profiles(num_buses=404, num_time_slots=91)
    
    # 保存到文件
    output_path = os.path.join(data_dir, 'yantian_402_synthetic_loads.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(load_data, f, indent=2)
    
    print(f"\n✅ 合成负荷数据已保存到: {output_path}")
    
    # 同时也更新原来的负荷文件
    original_path = os.path.join(data_dir, 'yantian_402_loads.json')
    with open(original_path, 'w', encoding='utf-8') as f:
        json.dump(load_data, f, indent=2)
    
    print(f"✅ 原始负荷文件已更新: {original_path}")

if __name__ == "__main__":
    main()
