#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析网络模型参数，检查线路阻抗、外部电源和负荷数据
"""

import pandapower as pp
import os
import numpy as np

# 分析网络模型参数
data_dir = os.path.dirname(os.path.abspath(__file__))
net_path = os.path.join(data_dir, 'yantian_402_net.json')

print(f"分析网络模型: {net_path}")
try:
    net = pp.from_json(net_path)
    print("网络模型加载成功！")
    
    # 检查外部电源
    print("\n=== 外部电源配置 ===")
    if hasattr(net, 'ext_grid') and len(net.ext_grid) > 0:
        print(f"外部电源数量: {len(net.ext_grid)}")
        for i, eg in net.ext_grid.iterrows():
            print(f"外部电源 {i+1}:")
            print(f"  母线: {eg['bus']}")
            print(f"  电压: {eg['vm_pu']} pu")
            print(f"  相角: {eg['va_degree']} 度")
            print(f"  状态: {'运行中' if eg['in_service'] else '停运'}")
    else:
        print("没有外部电源配置！")
    
    # 检查线路参数
    print("\n=== 线路参数 ===")
    if hasattr(net, 'line') and len(net.line) > 0:
        print(f"线路数量: {len(net.line)}")
        # 检查线路阻抗
        r_values = net.line['r_ohm_per_km'].values
        x_values = net.line['x_ohm_per_km'].values
        length_values = net.line['length_km'].values
        
        print(f"线路电阻范围: {np.min(r_values):.6f} - {np.max(r_values):.6f} ohm/km")
        print(f"线路电抗范围: {np.min(x_values):.6f} - {np.max(x_values):.6f} ohm/km")
        print(f"线路长度范围: {np.min(length_values):.6f} - {np.max(length_values):.6f} km")
        
        # 检查是否有零阻抗线路
        zero_r_lines = net.line[net.line['r_ohm_per_km'] <= 0]
        zero_x_lines = net.line[net.line['x_ohm_per_km'] <= 0]
        zero_length_lines = net.line[net.line['length_km'] <= 0]
        
        if len(zero_r_lines) > 0:
            print(f"警告: 发现 {len(zero_r_lines)} 条线路电阻为零或负数")
        if len(zero_x_lines) > 0:
            print(f"警告: 发现 {len(zero_x_lines)} 条线路电抗为零或负数")
        if len(zero_length_lines) > 0:
            print(f"警告: 发现 {len(zero_length_lines)} 条线路长度为零或负数")
    else:
        print("没有线路配置！")
    
    # 检查负荷数据
    print("\n=== 负荷数据 ===")
    if hasattr(net, 'load') and len(net.load) > 0:
        print(f"负荷数量: {len(net.load)}")
        p_values = net.load['p_mw'].values
        q_values = net.load['q_mvar'].values
        
        print(f"有功功率范围: {np.min(p_values):.4f} - {np.max(p_values):.4f} MW")
        print(f"无功功率范围: {np.min(q_values):.4f} - {np.max(q_values):.4f} MVar")
        
        # 检查是否有负负荷
        negative_p_loads = net.load[net.load['p_mw'] < 0]
        negative_q_loads = net.load[net.load['q_mvar'] < 0]
        
        if len(negative_p_loads) > 0:
            print(f"警告: 发现 {len(negative_p_loads)} 个负有功负荷")
        if len(negative_q_loads) > 0:
            print(f"警告: 发现 {len(negative_q_loads)} 个负无功负荷")
    else:
        print("没有负荷配置！")
    
    # 检查母线
    print("\n=== 母线配置 ===")
    if hasattr(net, 'bus') and len(net.bus) > 0:
        print(f"母线数量: {len(net.bus)}")
        print(f"母线电压等级: {net.bus['vn_kv'].unique()}")
    else:
        print("没有母线配置！")
    
    # 检查开关
    print("\n=== 开关配置 ===")
    if hasattr(net, 'switch') and len(net.switch) > 0:
        print(f"开关数量: {len(net.switch)}")
        closed_switches = len(net.switch[net.switch['closed'] == True])
        open_switches = len(net.switch[net.switch['closed'] == False])
        print(f"闭合开关: {closed_switches}")
        print(f"打开开关: {open_switches}")
    else:
        print("没有开关配置！")
    
    # 尝试运行潮流计算
    print("\n=== 测试潮流计算 ===")
    try:
        pp.runpp(net, numba=False)
        print("潮流计算成功！")
        
        # 检查计算结果
        if hasattr(net, 'res_bus'):
            voltages = net.res_bus['vm_pu'].values
            print(f"电压范围: {np.min(voltages):.4f} - {np.max(voltages):.4f} pu")
        
        if hasattr(net, 'res_line'):
            line_losses = net.res_line['pl_mw'].sum()
            loading_percent = net.res_line['loading_percent'].values
            print(f"总线损: {line_losses:.4f} MW")
            print(f"线路负载率范围: {np.min(loading_percent):.2f}% - {np.max(loading_percent):.2f}%")
            
    except Exception as e:
        print(f"潮流计算失败: {e}")
        import traceback
        traceback.print_exc()
        
    print("\n网络模型分析完成！")
    
except Exception as e:
    print(f"网络模型加载失败: {e}")
    import traceback
    traceback.print_exc()
