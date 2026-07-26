#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
创建真实场景的负荷曲线 + 新能源出力
- 大负荷波动（早高峰、晚高峰）
- 光伏新能源出力
- 更具挑战性的场景
"""

import numpy as np
import json
import os

def create_realistic_scenario(num_buses=402, num_time_slots=91):
    """
    创建真实场景的负荷曲线 + 新能源出力
    
    参数:
        num_buses: 节点数量
        num_time_slots: 时间槽数量 (7天 * 13小时 = 91个时间槽)
    
    返回:
        包含负荷数据和新能源数据的字典
    """
    print("=== 创建真实场景：大负荷波动 + 新能源出力 ===")
    
    # 负荷类型分布
    load_types = {
        'residential': 0.45,   # 居民负荷
        'commercial': 0.35,    # 商业负荷
        'industrial': 0.20     # 工业负荷
    }
    
    # 初始化负荷数据
    p_active = np.zeros((num_buses, num_time_slots))
    q_reactive = np.zeros((num_buses, num_time_slots))
    
    # 初始化新能源数据（光伏）
    pv_output = np.zeros((num_buses, num_time_slots))
    
    # 为每个节点分配负荷类型
    np.random.seed(42)
    bus_types = np.random.choice(
        list(load_types.keys()), 
        size=num_buses, 
        p=list(load_types.values())
    )
    
    # 为部分节点分配光伏（30%的节点有光伏）
    has_pv = np.random.choice([True, False], size=num_buses, p=[0.3, 0.7])
    
    # 小时索引: 0-12 对应 6点到18点
    hours = list(range(6, 19))
    
    for bus_idx in range(num_buses):
        bus_type = bus_types[bus_idx]
        
        # 基础负荷大小 (kW) - 更大的基础负荷
        if bus_type == 'residential':
            base_p = np.random.uniform(10, 80)  # 增大居民负荷
            base_q = base_p * 0.3
        elif bus_type == 'commercial':
            base_p = np.random.uniform(40, 300)  # 增大商业负荷
            base_q = base_p * 0.4
        else:  # industrial
            base_p = np.random.uniform(100, 600)  # 增大工业负荷
            base_q = base_p * 0.5
        
        # 光伏容量（如果有光伏）
        pv_capacity = 0
        if has_pv[bus_idx]:
            if bus_type == 'residential':
                pv_capacity = np.random.uniform(5, 20)  # 居民光伏 5-20kW
            elif bus_type == 'commercial':
                pv_capacity = np.random.uniform(30, 100)  # 商业光伏 30-100kW
            else:
                pv_capacity = np.random.uniform(50, 200)  # 工业光伏 50-200kW
        
        for t in range(num_time_slots):
            day_idx = t // len(hours)  # 0-6
            hour_idx = t % len(hours)  # 0-12
            hour = hours[hour_idx]
            day_of_week = day_idx % 7
            
            # ============================================
            # 1. 大负荷波动 - 更明显的早晚高峰
            # ============================================
            time_weight = 1.0
            
            if bus_type == 'residential':
                # 居民负荷：超大早晚高峰
                if 6 <= hour <= 8:  # 早上高峰 (6-8点)
                    time_weight = 0.8 + 1.2 * np.sin(np.pi * (hour - 6) / 4)  # 0.8-2.0
                elif 17 <= hour <= 18:  # 晚上高峰 (17-18点)
                    time_weight = 0.9 + 1.1 * np.sin(np.pi * (hour - 17) / 2)  # 0.9-2.0
                elif 9 <= hour <= 16:  # 白天
                    time_weight = 0.3 + 0.2 * np.random.uniform(-0.1, 0.1)  # 0.2-0.5
                else:
                    time_weight = 0.2
                
                # 周末居民负荷更高
                if day_of_week >= 5:  # 周六日
                    time_weight *= 1.5
                    
            elif bus_type == 'commercial':
                # 商业负荷：工作日白天超高，晚上超低，周末低
                if day_of_week < 5:  # 工作日
                    if 9 <= hour <= 17:
                        time_weight = 1.2 + 0.8 * np.sin(np.pi * (hour - 9) / 8)  # 1.2-2.0
                    else:
                        time_weight = 0.15
                else:  # 周末
                    if 10 <= hour <= 16:
                        time_weight = 0.4
                    else:
                        time_weight = 0.1
                    
            else:  # industrial
                # 工业负荷：工作日相对稳定，但有波动
                if day_of_week < 5:  # 工作日
                    if 7 <= hour <= 18:
                        time_weight = 0.8 + 0.4 * np.sin(np.pi * (hour - 7) / 11)  # 0.8-1.2
                    else:
                        time_weight = 0.4
                else:  # 周末
                    time_weight = 0.2
            
            # 添加更大的随机波动
            time_weight *= (1 + np.random.normal(0, 0.15))  # 增大波动
            time_weight = max(0.1, time_weight)
            
            # ============================================
            # 2. 计算负荷
            # ============================================
            p_active[bus_idx, t] = base_p * time_weight
            q_reactive[bus_idx, t] = base_q * time_weight
            
            # ============================================
            # 3. 光伏新能源出力
            # ============================================
            if has_pv[bus_idx] and pv_capacity > 0:
                # 光伏出力曲线：中午12点最高，早晚低
                if 7 <= hour <= 17:  # 白天有光照
                    # 高斯曲线：12点最高
                    pv_factor = np.exp(-0.15 * (hour - 12) ** 2)
                    # 添加一些波动（云层遮挡）
                    pv_factor *= (1 + np.random.normal(0, 0.1))
                    # 周末光伏出力略低（假设清洁维护）
                    if day_of_week >= 5:
                        pv_factor *= 0.85
                    
                    pv_output[bus_idx, t] = pv_capacity * pv_factor
                else:
                    pv_output[bus_idx, t] = 0.0
    
    # ============================================
    # 4. 计算统计信息
    # ============================================
    print(f"\n📊 场景统计信息:")
    print(f"  - 节点数量: {num_buses}")
    print(f"  - 时间槽数量: {num_time_slots}")
    print(f"  - 有功功率范围: {p_active.min():.2f} - {p_active.max():.2f} kW")
    print(f"  - 无功功率范围: {q_reactive.min():.2f} - {q_reactive.max():.2f} kVar")
    print(f"  - 光伏节点数量: {np.sum(has_pv)}")
    print(f"  - 光伏出力范围: {pv_output.min():.2f} - {pv_output.max():.2f} kW")
    
    # 计算净负荷（负荷 - 光伏）
    net_load = p_active - pv_output
    print(f"  - 净负荷范围: {net_load.min():.2f} - {net_load.max():.2f} kW")
    
    # ============================================
    # 5. 保存为JSON格式
    # ============================================
    scenario_data = {
        'p_active_peak': p_active[:, 0].tolist(),
        'q_reactive_peak': q_reactive[:, 0].tolist(),
        'p_active_mean': np.mean(p_active, axis=1).tolist(),
        'q_reactive_mean': np.mean(q_reactive, axis=1).tolist(),
        'p_active_profiles': p_active.tolist(),
        'q_reactive_profiles': q_reactive.tolist(),
        'pv_capacity': [pv_capacity if has_pv[i] else 0 for i, pv_capacity in enumerate([np.max(pv_output[i, :]) if has_pv[i] else 0 for i in range(num_buses)])],
        'pv_output_profiles': pv_output.tolist(),
        'has_pv': has_pv.tolist(),
        'bus_types': bus_types.tolist(),
        'description': 'Realistic scenario with large load fluctuations and PV generation'
    }
    
    return scenario_data

def main():
    data_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 创建真实场景
    scenario_data = create_realistic_scenario(num_buses=404, num_time_slots=91)
    
    # 保存到文件
    output_path = os.path.join(data_dir, 'yantian_402_realistic_scenario.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(scenario_data, f, indent=2)
    
    print(f"\n✅ 真实场景数据已保存到: {output_path}")
    
    # 同时也更新原来的负荷文件
    original_path = os.path.join(data_dir, 'yantian_402_synthetic_loads.json')
    with open(original_path, 'w', encoding='utf-8') as f:
        json.dump(scenario_data, f, indent=2)
    
    print(f"✅ 合成负荷文件已更新: {original_path}")
    
    # 也更新主负荷文件
    main_load_path = os.path.join(data_dir, 'yantian_402_loads.json')
    with open(main_load_path, 'w', encoding='utf-8') as f:
        json.dump(scenario_data, f, indent=2)
    
    print(f"✅ 主负荷文件已更新: {main_load_path}")

if __name__ == "__main__":
    main()
