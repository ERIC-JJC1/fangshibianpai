#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析402节点网络潮流计算无法收敛的原因
"""

import os
import pandapower as pp
import numpy as np
import json

# 加载网络数据
data_dir = os.path.dirname(os.path.abspath(__file__))
net_path = os.path.join(data_dir, 'yantian_402_net_optimized.json')

print(f"=== 详细分析402节点网络问题 ===")
print(f"网络文件: {net_path}")

# 加载网络
try:
    net = pp.from_json(net_path)
    print(f"网络加载成功: {len(net.bus)} 个节点, {len(net.line)} 条线路, {len(net.switch)} 个开关")
except Exception as e:
    print(f"网络加载失败: {str(e)}")
    exit(1)

# 1. 检查外部电源设置
print("\n=== 1. 检查外部电源设置 ===")
print(f"外部电源数量: {len(net.ext_grid)}")
print("外部电源详情:")
for idx, ext_grid in net.ext_grid.iterrows():
    print(f"  索引 {idx}: 母线 {ext_grid['bus']}, 电压 {ext_grid['vm_pu']} p.u., 角度 {ext_grid['va_degree']}度")

# 2. 检查负载数据
print("\n=== 2. 检查负载数据 ===")
print(f"负载数量: {len(net.load)}")
if len(net.load) > 0:
    p_mw = net.load['p_mw'].values
    q_mvar = net.load['q_mvar'].values
    print(f"  有功功率范围: {p_mw.min():.4f} - {p_mw.max():.4f} MW")
    print(f"  无功功率范围: {q_mvar.min():.4f} - {q_mvar.max():.4f} MVar")
    print(f"  总有功功率: {p_mw.sum():.4f} MW")
    print(f"  总有功功率: {q_mvar.sum():.4f} MVar")

# 3. 检查线路参数
print("\n=== 3. 检查线路参数 ===")
print(f"线路数量: {len(net.line)}")
if len(net.line) > 0:
    r_ohm = net.line['r_ohm_per_km'] * net.line['length_km']
    x_ohm = net.line['x_ohm_per_km'] * net.line['length_km']
    print(f"  线路电阻范围: {r_ohm.min():.4f} - {r_ohm.max():.4f} Ω")
    print(f"  线路电抗范围: {x_ohm.min():.4f} - {x_ohm.max():.4f} Ω")
    print(f"  平均阻抗比 (X/R): {(x_ohm/r_ohm).mean():.4f}")

# 4. 检查开关状态
print("\n=== 4. 检查开关状态 ===")
print(f"开关数量: {len(net.switch)}")
print(f"  闭合开关: {len(net.switch[net.switch.closed == True])}")
print(f"  打开开关: {len(net.switch[net.switch.closed == False])}")

# 5. 检查网络拓扑结构
print("\n=== 5. 检查网络拓扑结构 ===")
try:
    import networkx as nx
    G = nx.Graph()
    
    # 添加所有节点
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
                if switch['element'] in net.line.index:
                    line = net.line.loc[switch['element']]
                    G.add_edge(line['from_bus'], line['to_bus'])
            elif switch['et'] == 'b':
                G.add_edge(switch['bus'], switch['element'])
    
    # 检查连通性
    connected_components = list(nx.connected_components(G))
    print(f"网络连通分量数量: {len(connected_components)}")
    for i, component in enumerate(connected_components):
        print(f"  分量 {i+1}: {len(component)} 个节点")
    
    # 检查每个外部电源所在的连通分量
    slack_buses = list(net.ext_grid['bus'])
    for slack_bus in slack_buses:
        if slack_bus in G.nodes():
            component = nx.node_connected_component(G, slack_bus)
            print(f"  外部电源 {slack_bus} 所在分量: {len(component)} 个节点")
            
            # 检查该分量中的负载
            component_loads = net.load[net.load['bus'].isin(component)]
            if len(component_loads) > 0:
                print(f"    分量内负载: {len(component_loads)} 个, 总功率: {component_loads['p_mw'].sum():.2f} MW")
            else:
                print(f"    分量内无负载")
        else:
            print(f"  外部电源 {slack_bus} 不在网络拓扑中")
            
except Exception as e:
    print(f"拓扑分析失败: {str(e)}")

# 6. 尝试简化网络测试
print("\n=== 6. 简化网络测试 ===")
try:
    # 创建一个简化版本的网络，只保留一个外部电源
    net_single_slack = pp.from_json(pp.to_json(net))
    
    # 只保留第一个外部电源，移除其他
    if len(net_single_slack.ext_grid) > 1:
        net_single_slack.ext_grid = net_single_slack.ext_grid.iloc[[0]]
        print(f"创建单外部电源网络: 保留外部电源 {net_single_slack.ext_grid.iloc[0]['bus']}")
    
    # 尝试潮流计算
    print("尝试单外部电源网络潮流计算...")
    pp.runpp(net_single_slack, numba=False, max_iteration=30, tolerance_mva=1e-4)
    print("单外部电源网络潮流计算成功！")
    
except Exception as e:
    print(f"单外部电源网络测试失败: {str(e)}")

# 7. 检查节点类型
print("\n=== 7. 检查节点类型 ===")
if 'type' in net.bus.columns:
    print("节点类型分布:")
    for node_type, count in net.bus['type'].value_counts().items():
        print(f"  {node_type}: {count} 个节点")
else:
    print("节点表中无类型信息")

# 8. 检查网络是否存在环网
print("\n=== 8. 检查网络环网 ===")
try:
    # 构建有向图检查环
    DG = nx.DiGraph()
    for idx, line in net.line.iterrows():
        if line['in_service']:
            DG.add_edge(line['from_bus'], line['to_bus'])
            DG.add_edge(line['to_bus'], line['from_bus'])
    
    # 检查是否存在环
    cycles = list(nx.simple_cycles(DG))
    print(f"发现 {len(cycles)} 个环")
    if len(cycles) > 0:
        print(f"最大环长度: {max(len(cycle) for cycle in cycles) if cycles else 0}")
        print(f"最小环长度: {min(len(cycle) for cycle in cycles) if cycles else 0}")
    
except Exception as e:
    print(f"环网检查失败: {str(e)}")

# 9. 检查网络参数异常值
print("\n=== 9. 检查网络参数异常值 ===")

# 检查线路电阻
if len(net.line) > 0:
    r_ohm = net.line['r_ohm_per_km'] * net.line['length_km']
    if any(r <= 0 for r in r_ohm):
        print("警告: 存在零或负电阻的线路")
    if any(r > 100 for r in r_ohm):
        print("警告: 存在电阻过大的线路")

# 检查线路电抗
if len(net.line) > 0:
    x_ohm = net.line['x_ohm_per_km'] * net.line['length_km']
    if any(x <= 0 for x in x_ohm):
        print("警告: 存在零或负电抗的线路")

# 检查负载
if len(net.load) > 0:
    if any(p < 0 for p in net.load['p_mw']):
        print("警告: 存在负有功功率的负载")
    if any(q < -10 for q in net.load['q_mvar']):
        print("警告: 存在异常负无功功率的负载")

print("\n=== 分析完成 ===")
