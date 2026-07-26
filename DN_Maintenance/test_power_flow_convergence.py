#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试402节点网络的潮流计算收敛性
"""

import os
import pandapower as pp
import json

# 加载网络数据
data_dir = os.path.dirname(os.path.abspath(__file__))
net_path = os.path.join(data_dir, 'yantian_402_net_optimized.json')

print(f"=== 测试402节点网络潮流计算收敛性 ===")
print(f"网络文件: {net_path}")

# 加载网络
try:
    net = pp.from_json(net_path)
    print(f"网络加载成功: {len(net.bus)} 个节点, {len(net.line)} 条线路, {len(net.switch)} 个开关")
except Exception as e:
    print(f"网络加载失败: {str(e)}")
    exit(1)

# 检查网络连通性
print("\n=== 检查网络连通性 ===")
try:
    # 构建网络拓扑图
    import networkx as nx
    G = nx.Graph()
    
    # 添加母线节点
    for bus in net.bus.index:
        G.add_node(bus)
    
    # 添加线路连接
    for idx, line in net.line.iterrows():
        if line['in_service']:
            G.add_edge(line['from_bus'], line['to_bus'])
    
    # 添加闭合开关连接
    for idx, switch in net.switch.iterrows():
        if switch['closed']:
            if switch['et'] == 'l':
                # 对于线路开关，添加对应的线路连接
                if switch['element'] in net.line.index:
                    line = net.line.loc[switch['element']]
                    G.add_edge(line['from_bus'], line['to_bus'])
            elif switch['et'] == 'b':
                # 对于母线开关，直接连接母线
                G.add_edge(switch['bus'], switch['element'])
    
    # 获取外部电源节点
    slack_buses = list(net.ext_grid['bus'])
    print(f"外部电源节点: {slack_buses}")
    
    # 检查每个节点是否连接到至少一个外部电源
    connected_nodes = set()
    for slack_bus in slack_buses:
        if slack_bus in G.nodes():
            connected_nodes.update(nx.node_connected_component(G, slack_bus))
    
    # 计算未连接的节点
    all_nodes = set(net.bus.index)
    isolated_nodes = all_nodes - connected_nodes
    
    print(f"总节点数: {len(all_nodes)}")
    print(f"连通节点数: {len(connected_nodes)}")
    print(f"孤立节点数: {len(isolated_nodes)}")
    if isolated_nodes:
        print(f"孤立节点: {list(isolated_nodes)}")
    else:
        print("网络完全连通，无孤立节点")
        
except Exception as e:
    print(f"连通性检查失败: {str(e)}")

# 测试潮流计算
print("\n=== 测试潮流计算 ===")
try:
    # 尝试不同的潮流计算参数
    print("尝试默认参数...")
    pp.runpp(net, numba=False)
    print("潮流计算成功收敛！")
    
    # 打印结果摘要
    print("\n=== 潮流计算结果摘要 ===")
    print(f"电压范围: {net.res_bus.vm_pu.min():.4f} - {net.res_bus.vm_pu.max():.4f} p.u.")
    print(f"平均电压: {net.res_bus.vm_pu.mean():.4f} p.u.")
    
    if hasattr(net, 'res_line'):
        line_loadings = net.res_line.loading_percent
        if len(line_loadings) > 0:
            print(f"线路负载率范围: {line_loadings.min():.2f}% - {line_loadings.max():.2f}%")
            print(f"平均线路负载率: {line_loadings.mean():.2f}%")
    
    # 检查电压越限
    voltage_violations = sum(1 for v in net.res_bus.vm_pu.values if v < 0.95 or v > 1.05)
    print(f"电压越限节点数: {voltage_violations}")
    
    if voltage_violations > 0:
        print("电压越限节点:")
        for bus_idx, vm_pu in net.res_bus.vm_pu.items():
            if vm_pu < 0.95 or vm_pu > 1.05:
                print(f"  节点 {bus_idx}: {vm_pu:.4f} p.u.")
    
except Exception as e:
    print(f"潮流计算失败: {str(e)}")
    
    # 尝试调整参数
    print("\n尝试调整潮流计算参数...")
    try:
        net_copy = pp.from_json(pp.to_json(net))
        pp.runpp(net_copy, numba=False, max_iteration=50, tolerance_mva=1e-6, algorithm='bfsw')
        print("调整参数后潮流计算成功收敛！")
    except Exception as e2:
        print(f"调整参数后仍然失败: {str(e2)}")

print("\n=== 测试完成 ===")
