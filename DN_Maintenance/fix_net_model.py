#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修复网络模型中的线路参数和负荷配置
"""

import pandapower as pp
import os
import numpy as np

# 修复网络模型
data_dir = os.path.dirname(os.path.abspath(__file__))
net_path = os.path.join(data_dir, 'yantian_402_net.json')
fixed_net_path = os.path.join(data_dir, 'yantian_402_net_fixed.json')

print(f"修复网络模型: {net_path}")
try:
    net = pp.from_json(net_path)
    print("网络模型加载成功！")
    
    # 1. 修复线路参数
    print("\n=== 修复线路参数 ===")
    if hasattr(net, 'line') and len(net.line) > 0:
        print(f"线路数量: {len(net.line)}")
        
        # 统计零阻抗线路
        zero_r_lines = net.line[net.line['r_ohm_per_km'] <= 0]
        zero_x_lines = net.line[net.line['x_ohm_per_km'] <= 0]
        print(f"零电阻线路: {len(zero_r_lines)}")
        print(f"零电抗线路: {len(zero_x_lines)}")
        
        # 为零阻抗线路设置合理的默认值
        # 对于10kV线路，典型值：电阻约0.27 ohm/km，电抗约0.42 ohm/km
        default_r = 0.27  # ohm/km
        default_x = 0.42  # ohm/km
        
        # 修复电阻
        net.line.loc[net.line['r_ohm_per_km'] <= 0, 'r_ohm_per_km'] = default_r
        # 修复电抗
        net.line.loc[net.line['x_ohm_per_km'] <= 0, 'x_ohm_per_km'] = default_x
        
        print(f"修复后线路电阻范围: {np.min(net.line['r_ohm_per_km']):.6f} - {np.max(net.line['r_ohm_per_km']):.6f} ohm/km")
        print(f"修复后线路电抗范围: {np.min(net.line['x_ohm_per_km']):.6f} - {np.max(net.line['x_ohm_per_km']):.6f} ohm/km")
    
    # 2. 添加负荷数据
    print("\n=== 添加负荷数据 ===")
    if not hasattr(net, 'load') or len(net.load) == 0:
        # 为每个母线添加负荷，假设平均负荷为0.1 MW
        for bus_id in net.bus.index:
            # 跳过外部电源母线
            if bus_id not in net.ext_grid['bus'].values:
                pp.create_load(net, bus=bus_id, p_mw=0.1, q_mvar=0.05, name=f"Load_{bus_id}")
        print(f"添加了 {len(net.load)} 个负荷")
    else:
        print(f"已有 {len(net.load)} 个负荷，无需添加")
    
    # 3. 测试修复后的网络
    print("\n=== 测试修复后的网络 ===")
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
    
    # 4. 保存修复后的网络
    print("\n=== 保存修复后的网络 ===")
    pp.to_json(net, fixed_net_path)
    print(f"修复后的网络已保存到: {fixed_net_path}")
    
    print("\n网络模型修复完成！")
    
except Exception as e:
    print(f"网络模型加载失败: {e}")
    import traceback
    traceback.print_exc()
