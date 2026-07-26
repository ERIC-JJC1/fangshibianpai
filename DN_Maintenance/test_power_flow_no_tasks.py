#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试不带任务情况下的潮流收敛性
"""

import os
import sys
import logging

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from utils.data_utils import load_network_data
import copy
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
        
        # 时间槽设置
        day_num = 7
        hours = list(range(6, 19))
        time_slots = day_num * len(hours)
        
        print(f"\n=== 测试配置 ===")
        print(f"  - 天数: {day_num}")
        print(f"  - 每天小时数: {len(hours)} ({hours[0]}:00-{hours[-1]}:00)")
        print(f"  - 总时间槽: {time_slots}")
        
        # 测试每个时间槽的潮流收敛性
        print(f"\n=== 开始测试潮流收敛性 ===")
        
        successful_slots = 0
        failed_slots = 0
        voltage_violations_total = 0
        line_overloads_total = 0
        max_line_loading = 0
        total_voltage_deviation = 0
        load_changes = []
        
        for t in range(time_slots):
            net_copy = copy.deepcopy(net)
            
            # 根据时间槽更新负荷
            _update_loads_for_time_slot(net_copy, load_data, t, hours)
            
            # 记录负荷变化
            load_sum = net_copy.load['p_mw'].sum()
            load_changes.append(load_sum)
            
            try:
                # 运行潮流计算
                try:
                    pp.runpp(net_copy, numba=False, algorithm='nr', max_iteration=50, tolerance_mva=1e-3)
                except:
                    pp.runpp(net_copy, numba=False, algorithm='gs', max_iteration=100)
                
                # 检查电压
                voltages = net_copy.res_bus.vm_pu.values
                voltage_violations = sum(1 for v in voltages if v < 0.95 or v > 1.05)
                voltage_deviation = sum(abs(v - 1.0) for v in voltages)
                
                # 检查线路负载
                line_loading = []
                if hasattr(net_copy, 'line') and len(net_copy.line) > 0:
                    for idx, line in net_copy.line.iterrows():
                        loading = net_copy.res_line.at[idx, 'loading_percent']
                        line_loading.append(loading)
                line_overloads = sum(1 for loading in line_loading if loading > 100)
                current_max_loading = max(line_loading) if line_loading else 0
                
                successful_slots += 1
                voltage_violations_total += voltage_violations
                line_overloads_total += line_overloads
                total_voltage_deviation += voltage_deviation
                if current_max_loading > max_line_loading:
                    max_line_loading = current_max_loading
                
                # 每10个时间槽打印一次进度
                if (t + 1) % 10 == 0 or t == 0 or t == time_slots - 1:
                    day_idx = t // len(hours)
                    hour_idx = t % len(hours)
                    hour = hours[hour_idx]
                    print(f"  - 时间槽 {t+1}/{time_slots} (第{day_idx+1}天 {hour:02d}:00): "
                          f"✅ 成功, 负荷={load_sum:.2f}MW, "
                          f"电压越限={voltage_violations}, "
                          f"线路过载={line_overloads}, "
                          f"最大负载={current_max_loading:.2f}%")
                
            except Exception as e:
                failed_slots += 1
                day_idx = t // len(hours)
                hour_idx = t % len(hours)
                hour = hours[hour_idx]
                print(f"  - 时间槽 {t+1}/{time_slots} (第{day_idx+1}天 {hour:02d}:00): ❌ 失败 - {str(e)[:50]}")
        
        # 打印测试结果
        print(f"\n=== 测试结果 ===")
        print(f"✅ 成功计算的时间槽: {successful_slots}/{time_slots}")
        print(f"❌ 失败的时间槽: {failed_slots}/{time_slots}")
        print(f"📊 电压越限总次数: {voltage_violations_total}")
        print(f"📊 线路过载总次数: {line_overloads_total}")
        print(f"📊 最大线路负载率: {max_line_loading:.2f}%")
        print(f"📊 总电压偏差: {total_voltage_deviation:.4f}")
        print(f"📊 平均电压偏差: {total_voltage_deviation/successful_slots:.6f}" if successful_slots > 0 else "")
        
        # 打印负荷变化统计
        print(f"\n=== 负荷变化统计 ===")
        print(f"  - 最小总负荷: {min(load_changes):.2f} MW")
        print(f"  - 最大总负荷: {max(load_changes):.2f} MW")
        print(f"  - 平均总负荷: {sum(load_changes)/len(load_changes):.2f} MW")
        print(f"  - 负荷变化范围: {(max(load_changes) - min(load_changes))/min(load_changes)*100:.1f}%" if min(load_changes) > 0 else "")
        
        if failed_slots == 0 and voltage_violations_total == 0 and line_overloads_total == 0:
            print(f"\n🎉 完美！所有时间槽都成功收敛，且无电压越限和线路过载！")
        elif failed_slots == 0:
            print(f"\n✅ 所有时间槽都成功收敛！")
        else:
            print(f"\n⚠️  存在收敛失败的时间槽")
        
    except Exception as e:
        print(f"测试失败: {e}")
        import traceback
        traceback.print_exc()

def _update_loads_for_time_slot(net, load_data, t, hours):
    """根据时间槽更新负荷值"""
    if not load_data:
        return
    
    try:
        # 检查是否有完整的负荷曲线数据
        p_active_profiles = load_data.get('p_active_profiles', [])
        q_reactive_profiles = load_data.get('q_reactive_profiles', [])
        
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
                
                # 更新负荷值（kW -> MW, kVar -> MVar）
                net.load.loc[idx, 'p_mw'] = base_p / 1000.0
                net.load.loc[idx, 'q_mvar'] = base_q / 1000.0
    except Exception as e:
        print(f"  - 警告: 更新负荷失败 {e}")

if __name__ == "__main__":
    main()
