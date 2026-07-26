#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成盐田区402节点网络拓扑图
"""

import json
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from collections import defaultdict

# 加载网络数据
def load_network_data():
    """加载网络数据"""
    net_path = '/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance/yantian_402_net.json'
    with open(net_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data

# 解析网络数据
def parse_network_data(data):
    """解析网络数据"""
    # 提取母线数据
    bus_data = json.loads(data['_object']['bus']['_object'])
    buses = {}
    for idx, bus_info in zip(bus_data['index'], bus_data['data']):
        bus_id = int(idx)
        bus_name = bus_info[0]
        vn_kv = bus_info[1]
        bus_type = bus_info[2]
        zone = bus_info[3]
        in_service = bus_info[4]
        buses[bus_id] = {
            'name': bus_name,
            'vn_kv': vn_kv,
            'type': bus_type,
            'zone': zone,
            'in_service': in_service
        }
    
    # 提取线路数据
    line_data = json.loads(data['_object']['line']['_object'])
    lines = []
    for idx, line_info in zip(line_data['index'], line_data['data']):
        from_bus = line_info[2]  # from_bus
        to_bus = line_info[3]    # to_bus
        length = line_info[4]     # length
        r_ohm_per_km = line_info[5]  # resistance
        x_ohm_per_km = line_info[6]  # reactance
        c_nf_per_km = line_info[7]   # capacitance
        lines.append({
            'from_bus': from_bus,
            'to_bus': to_bus,
            'length': length,
            'r_ohm_per_km': r_ohm_per_km,
            'x_ohm_per_km': x_ohm_per_km,
            'c_nf_per_km': c_nf_per_km
        })
    
    # 提取开关数据
    switch_data = json.loads(data['_object']['switch']['_object'])
    switches = {}
    for idx, switch_info in zip(switch_data['index'], switch_data['data']):
        bus = switch_info[0]
        element = switch_info[1]
        et = switch_info[2]
        switch_type = switch_info[3]
        closed = switch_info[4]
        switches[idx] = {
            'bus': bus,
            'element': element,
            'type': switch_type,
            'closed': closed
        }
    
    # 提取外部电网数据
    ext_grid_data = json.loads(data['_object']['ext_grid']['_object'])
    ext_grids = [int(bus) for bus in ext_grid_data['data']]
    
    return buses, lines, switches, ext_grids

# 创建拓扑图
def create_topology_graph(buses, lines, switches, ext_grids):
    """创建拓扑图"""
    # 创建有向图
    G = nx.Graph()
    
    # 添加节点
    for bus_id, bus_info in buses.items():
        G.add_node(bus_id, 
                   name=bus_info['name'], 
                   is_ext_grid=bus_id in ext_grids,
                   type=bus_info['type'],
                   vn_kv=bus_info['vn_kv'])
    
    # 添加边
    for line in lines:
        G.add_edge(line['from_bus'], line['to_bus'], 
                   length=line['length'],
                   r_ohm_per_km=line['r_ohm_per_km'],
                   x_ohm_per_km=line['x_ohm_per_km'])
    
    return G

# 生成IP地址（模拟）
def generate_ip_addresses(buses, ext_grids):
    """生成模拟IP地址"""
    ip_addresses = {}
    base_ip = [192, 168, 1]
    
    # 为外部电网分配IP
    for i, ext_grid in enumerate(ext_grids):
        ip_addresses[ext_grid] = f"{base_ip[0]}.{base_ip[1]}.{base_ip[2]}.{i+1}"
    
    # 为其他节点分配IP
    counter = 10
    for bus_id in buses:
        if bus_id not in ext_grids:
            ip_addresses[bus_id] = f"{base_ip[0]}.{base_ip[1]}.{base_ip[2]}.{counter}"
            counter += 1
            if counter > 254:
                base_ip[2] += 1
                counter = 1
    
    return ip_addresses

# 划分网络区域
def partition_network_zones(buses, ext_grids):
    """划分网络区域"""
    zones = {}
    zone_names = ['北区', '南区', '东区', '西区']
    
    # 为每个外部电网及其连接的节点分配区域
    for i, ext_grid in enumerate(ext_grids):
        zones[ext_grid] = zone_names[i]
    
    # 为其他节点分配区域（基于节点ID范围）
    for bus_id in buses:
        if bus_id not in zones:
            if 1 <= bus_id <= 100:
                zones[bus_id] = '北区'
            elif 101 <= bus_id <= 200:
                zones[bus_id] = '南区'
            elif 201 <= bus_id <= 300:
                zones[bus_id] = '东区'
            else:
                zones[bus_id] = '西区'
    
    return zones

# 绘制拓扑图
def draw_topology_graph(G, buses, switches, ext_grids, ip_addresses, zones):
    """绘制拓扑图"""
    plt.figure(figsize=(24, 18))
    
    # 使用Kamada-Kawai布局
    pos = nx.kamada_kawai_layout(G)
    
    # 为不同区域分配颜色
    zone_colors = {
        '北区': '#FF9999',  # 浅红色
        '南区': '#99FF99',  # 浅绿色
        '东区': '#9999FF',  # 浅蓝色
        '西区': '#FFFF99'   # 浅黄色
    }
    
    # 节点颜色：根据区域
    node_colors = []
    for node in G.nodes():
        if node in ext_grids:
            node_colors.append('red')
        else:
            zone = zones.get(node, '北区')
            node_colors.append(zone_colors[zone])
    
    # 绘制节点
    nx.draw_networkx_nodes(G, pos, node_size=300, node_color=node_colors, alpha=0.8, 
                         linewidths=2, edgecolors='black')
    
    # 绘制边
    nx.draw_networkx_edges(G, pos, width=1, alpha=0.6, edge_color='gray')
    
    # 绘制开关（使用特殊标记）
    switch_nodes = [switch['bus'] for switch in switches.values()]
    switch_pos = {node: pos[node] for node in switch_nodes if node in pos}
    if switch_pos:
        nx.draw_networkx_nodes(G, switch_pos, node_size=400, node_color='yellow', 
                             alpha=0.8, linewidths=2, edgecolors='black', node_shape='s')
    
    # 绘制节点标签（外部电网、开关节点和关键节点）
    labels = {}
    for node in G.nodes():
        if node in ext_grids:
            labels[node] = f"ExtGrid_{node}\n{ip_addresses[node]}"
        elif node in switch_nodes:
            labels[node] = f"Switch_{node}\n{ip_addresses[node]}"
        elif len(list(G.neighbors(node))) > 3:
            labels[node] = f"Bus_{node}\n{ip_addresses[node]}"
    
    nx.draw_networkx_labels(G, pos, labels, font_size=7, font_weight='bold')
    
    # 添加图例
    legend_elements = [
        mpatches.Patch(color='red', label='外部电网 (External Grid)'),
        mpatches.Patch(color='yellow', label='开关节点 (Switch)'),
        mpatches.Patch(color='#FF9999', label='北区 (North Zone)'),
        mpatches.Patch(color='#99FF99', label='南区 (South Zone)'),
        mpatches.Patch(color='#9999FF', label='东区 (East Zone)'),
        mpatches.Patch(color='#FFFF99', label='西区 (West Zone)'),
        mpatches.Patch(color='gray', label='线路 (Line)')
    ]
    plt.legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    # 添加标题和说明
    plt.title('盐田区402节点网络拓扑图', fontsize=20, fontweight='bold')
    plt.figtext(0.5, 0.01, '注：红色节点为外部电网，黄色方形为开关节点，不同颜色区域表示不同网络分区，\n每个节点标注包含节点类型、编号和模拟IP地址', 
               ha='center', fontsize=12)
    
    # 添加网络服务说明
    plt.figtext(0.5, 0.97, '网络服务：潮流计算、故障检测、维护任务编排、网络重构', 
               ha='center', fontsize=12, fontweight='bold')
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片
    output_path = '/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance/yantian_402_topology_professional.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return output_path

# 生成馈线拓扑子图
def generate_feeder_subgraphs(G, ext_grids):
    """生成馈线拓扑子图"""
    feeder_subgraphs = []
    
    for ext_grid in ext_grids:
        # 找到与外部电网相连的子图
        if ext_grid in G:
            # 使用广度优先搜索找到所有相连的节点
            visited = set()
            queue = [ext_grid]
            while queue:
                node = queue.pop(0)
                if node not in visited:
                    visited.add(node)
                    queue.extend([n for n in G.neighbors(node) if n not in visited])
            
            # 创建子图
            subgraph = G.subgraph(visited)
            feeder_subgraphs.append((ext_grid, subgraph))
    
    return feeder_subgraphs

# 绘制馈线子图
def draw_feeder_subgraphs(feeder_subgraphs, buses, ip_addresses, zones):
    """绘制馈线子图"""
    n_feeders = len(feeder_subgraphs)
    fig, axes = plt.subplots(2, 2, figsize=(24, 18))
    axes = axes.flatten()
    
    # 为不同区域分配颜色
    zone_colors = {
        '北区': '#FF9999',  # 浅红色
        '南区': '#99FF99',  # 浅绿色
        '东区': '#9999FF',  # 浅蓝色
        '西区': '#FFFF99'   # 浅黄色
    }
    
    for i, (ext_grid, subgraph) in enumerate(feeder_subgraphs):
        ax = axes[i]
        
        # 使用Kamada-Kawai布局
        pos = nx.kamada_kawai_layout(subgraph)
        
        # 节点颜色：外部电网为红色，其他根据区域
        node_colors = []
        for node in subgraph.nodes():
            if node == ext_grid:
                node_colors.append('red')
            else:
                zone = zones.get(node, '北区')
                node_colors.append(zone_colors[zone])
        
        # 绘制节点
        nx.draw_networkx_nodes(subgraph, pos, node_size=200, node_color=node_colors, 
                             alpha=0.8, linewidths=1, edgecolors='black', ax=ax)
        
        # 绘制边
        nx.draw_networkx_edges(subgraph, pos, width=1, alpha=0.6, edge_color='gray', ax=ax)
        
        # 绘制节点标签
        labels = {}
        for node in subgraph.nodes():
            if node == ext_grid:
                labels[node] = f"ExtGrid_{node}\n{ip_addresses[node]}"
            elif len(list(subgraph.neighbors(node))) > 2:
                labels[node] = f"Bus_{node}\n{ip_addresses[node]}"
        
        nx.draw_networkx_labels(subgraph, pos, labels, font_size=7, font_weight='bold', ax=ax)
        
        # 添加标题
        zone = zones.get(ext_grid, '未知区域')
        ax.set_title(f'馈线 {i+1} (外部电网: {ext_grid}, 区域: {zone})', 
                    fontsize=14, fontweight='bold')
        ax.axis('off')
    
    # 添加总标题
    plt.suptitle('盐田区402节点网络馈线拓扑图', fontsize=20, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    # 保存图片
    output_path = '/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance/yantian_402_feeder_topology_professional.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return output_path

# 主函数
def main():
    """主函数"""
    print("=== 生成盐田区402节点网络拓扑图 ===")
    
    # 加载网络数据
    data = load_network_data()
    print("  - 加载网络数据完成")
    
    # 解析网络数据
    buses, lines, switches, ext_grids = parse_network_data(data)
    print(f"  - 解析网络数据完成: {len(buses)}个节点, {len(lines)}条线路, {len(switches)}个开关, {len(ext_grids)}个外部电网")
    
    # 生成模拟IP地址
    ip_addresses = generate_ip_addresses(buses, ext_grids)
    print("  - 生成模拟IP地址完成")
    
    # 划分网络区域
    zones = partition_network_zones(buses, ext_grids)
    print("  - 划分网络区域完成")
    
    # 创建拓扑图
    G = create_topology_graph(buses, lines, switches, ext_grids)
    print("  - 创建拓扑图完成")
    
    # 绘制拓扑图
    topology_path = draw_topology_graph(G, buses, switches, ext_grids, ip_addresses, zones)
    print(f"  - 绘制拓扑图完成，保存至: {topology_path}")
    
    # 生成馈线子图
    feeder_subgraphs = generate_feeder_subgraphs(G, ext_grids)
    print(f"  - 生成馈线子图完成: {len(feeder_subgraphs)}个馈线")
    
    # 绘制馈线子图
    feeder_path = draw_feeder_subgraphs(feeder_subgraphs, buses, ip_addresses, zones)
    print(f"  - 绘制馈线子图完成，保存至: {feeder_path}")
    
    print("=== 拓扑图生成完成 ===")

if __name__ == "__main__":
    main()
