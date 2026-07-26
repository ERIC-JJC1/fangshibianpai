#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
创建一个简化的网络模型，确保潮流计算能够收敛
"""

import pandapower as pp
import os
import numpy as np

# 创建简化的网络模型
data_dir = os.path.dirname(os.path.abspath(__file__))
simple_net_path = os.path.join(data_dir, 'yantian_402_net_simple.json')

print(f"创建简化的网络模型: {simple_net_path}")
try:
    # 创建一个新的网络模型
    net = pp.create_empty_network()
    
    # 1. 添加母线
    print("\n=== 添加母线 ===")
    # 添加一个外部电源母线
    bus0 = pp.create_bus(net, vn_kv=10.0, name="外部电源母线")
    # 添加一些负荷母线
    buses = []
    for i in range(1, 10):  # 只创建10个母线，简化网络
        bus = pp.create_bus(net, vn_kv=10.0, name=f"母线{i}")
        buses.append(bus)
    
    # 2. 添加外部电源
    print("\n=== 添加外部电源 ===")
    pp.create_ext_grid(net, bus=bus0, vm_pu=1.0, va_degree=0.0, name="外部电源")
    
    # 3. 添加线路
    print("\n=== 添加线路 ===")
    # 从外部电源到第一个母线
    pp.create_line(net, from_bus=bus0, to_bus=buses[0], length_km=1.0, std_type="NAYY 4x50 SE", name="线路1")
    # 母线之间的连接
    for i in range(len(buses) - 1):
        pp.create_line(net, from_bus=buses[i], to_bus=buses[i+1], length_km=1.0, std_type="NAYY 4x50 SE", name=f"线路{i+2}")
    
    # 4. 添加负荷
    print("\n=== 添加负荷 ===")
    for i, bus in enumerate(buses):
        pp.create_load(net, bus=bus, p_mw=0.05, q_mvar=0.025, name=f"负荷{i+1}")
    
    # 5. 测试网络
    print("\n=== 测试网络 ===")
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
    
    # 6. 保存网络
    print("\n=== 保存网络 ===")
    pp.to_json(net, simple_net_path)
    print(f"简化的网络已保存到: {simple_net_path}")
    
    print("\n简化网络模型创建完成！")
    
except Exception as e:
    print(f"创建网络模型失败: {e}")
    import traceback
    traceback.print_exc()
