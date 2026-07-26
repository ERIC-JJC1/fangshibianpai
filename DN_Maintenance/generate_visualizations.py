#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成项目的专业可视化图片
"""

import plotly.graph_objects as go
import plotly.express as px
import json
import os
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
    # 处理ext_grid_data['data']的不同格式
    if isinstance(ext_grid_data['data'], list):
        # 如果data是列表，直接使用其中的元素
        ext_grids = []
        for item in ext_grid_data['data']:
            if isinstance(item, list):
                # 如果是嵌套列表，取第一个元素
                ext_grids.extend([int(bus) for bus in item if isinstance(bus, (int, str))])
            else:
                # 如果是单个元素
                ext_grids.append(int(item))
    else:
        # 否则按原方式处理
        ext_grids = [int(bus) for bus in ext_grid_data['data']]
    
    return buses, lines, switches, ext_grids

# 划分网络区域
def partition_network_zones(buses, ext_grids):
    """划分网络区域"""
    zones = {}
    zone_names = ['北区', '南区', '东区', '西区']
    
    # 为每个外部电网及其连接的节点分配区域
    for i, ext_grid in enumerate(ext_grids):
        # 循环使用区域名称
        zone_index = i % len(zone_names)
        zones[ext_grid] = zone_names[zone_index]
    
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

# 生成网络概览图表
def generate_network_overview(buses, lines, switches, ext_grids, zones):
    """生成网络概览图表"""
    # 统计区域节点数量
    zone_counts = defaultdict(int)
    for bus_id, zone in zones.items():
        zone_counts[zone] += 1
    
    # 准备数据
    zone_names = list(zone_counts.keys())
    node_counts = list(zone_counts.values())
    
    # 创建饼图
    fig = go.Figure(data=[go.Pie(
        labels=zone_names,
        values=node_counts,
        hole=.3,
        textinfo='label+percent',
        marker=dict(
            colors=['#FF9999', '#99FF99', '#9999FF', '#FFFF99'],
            line=dict(color='#000000', width=2)
        )
    )])
    
    fig.update_layout(
        title=dict(
            text='盐田区402节点网络区域分布',
            font=dict(size=20, color='#333333')
        ),
        legend=dict(
            font=dict(size=12),
            orientation='h',
            yanchor='bottom',
            y=0.01,
            xanchor='center',
            x=0.5
        ),
        margin=dict(l=50, r=50, t=80, b=50)
    )
    
    # 保存图表
    output_path = '/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance/visualizations/network_overview.png'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.write_image(output_path, width=1000, height=600, scale=3)
    
    return output_path

# 生成开关状态图表
def generate_switch_status(switches):
    """生成开关状态图表"""
    # 统计开关状态
    closed_count = sum(1 for switch in switches.values() if switch['closed'])
    open_count = len(switches) - closed_count
    
    # 创建条形图
    fig = go.Figure(data=[go.Bar(
        x=['闭合', '断开'],
        y=[closed_count, open_count],
        marker=dict(
            color=['#4CAF50', '#F44336'],
            line=dict(color='#000000', width=1)
        )
    )])
    
    fig.update_layout(
        title=dict(
            text='开关状态分布',
            font=dict(size=20, color='#333333')
        ),
        xaxis=dict(
            title='状态',
            font=dict(size=14)
        ),
        yaxis=dict(
            title='数量',
            font=dict(size=14),
            tickmode='linear',
            dtick=1
        ),
        margin=dict(l=50, r=50, t=80, b=50)
    )
    
    # 保存图表
    output_path = '/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance/visualizations/switch_status.png'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.write_image(output_path, width=1000, height=600, scale=3)
    
    return output_path

# 生成网络连接密度图表
def generate_connection_density(lines):
    """生成网络连接密度图表"""
    # 统计每个节点的连接数
    node_connections = defaultdict(int)
    for line in lines:
        node_connections[line['from_bus']] += 1
        node_connections[line['to_bus']] += 1
    
    # 准备数据
    nodes = list(node_connections.keys())
    connections = list(node_connections.values())
    
    # 创建直方图
    fig = go.Figure(data=[go.Histogram(
        x=connections,
        marker=dict(
            color='#3498db',
            line=dict(color='#000000', width=1)
        ),
        opacity=0.7
    )])
    
    fig.update_layout(
        title=dict(
            text='节点连接密度分布',
            font=dict(size=20, color='#333333')
        ),
        xaxis=dict(
            title='连接数',
            font=dict(size=14),
            tickmode='linear'
        ),
        yaxis=dict(
            title='节点数量',
            font=dict(size=14)
        ),
        margin=dict(l=50, r=50, t=80, b=50)
    )
    
    # 保存图表
    output_path = '/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance/visualizations/connection_density.png'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.write_image(output_path, width=1000, height=600, scale=3)
    
    return output_path

# 生成网络结构概览
def generate_network_summary(buses, lines, switches, ext_grids):
    """生成网络结构概览"""
    # 准备数据
    categories = ['节点数', '线路数', '开关数', '外部电网数']
    values = [len(buses), len(lines), len(switches), len(ext_grids)]
    colors = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c']
    
    # 创建水平条形图
    fig = go.Figure(data=[go.Bar(
        y=categories,
        x=values,
        orientation='h',
        marker=dict(
            color=colors,
            line=dict(color='#000000', width=1)
        )
    )])
    
    fig.update_layout(
        title=dict(
            text='盐田区402节点网络结构概览',
            font=dict(size=20, color='#333333')
        ),
        xaxis=dict(
            title='数量',
            font=dict(size=14)
        ),
        yaxis=dict(
            font=dict(size=14)
        ),
        margin=dict(l=100, r=50, t=80, b=50)
    )
    
    # 保存图表
    output_path = '/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance/visualizations/network_summary.png'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.write_image(output_path, width=1000, height=600, scale=3)
    
    return output_path

# 主函数
def main():
    """主函数"""
    print("=== 生成项目可视化图片 ===")
    
    # 加载网络数据
    data = load_network_data()
    print("  - 加载网络数据完成")
    
    # 解析网络数据
    buses, lines, switches, ext_grids = parse_network_data(data)
    print(f"  - 解析网络数据完成: {len(buses)}个节点, {len(lines)}条线路, {len(switches)}个开关, {len(ext_grids)}个外部电网")
    
    # 划分网络区域
    zones = partition_network_zones(buses, ext_grids)
    print("  - 划分网络区域完成")
    
    # 生成网络概览图表
    overview_path = generate_network_overview(buses, lines, switches, ext_grids, zones)
    print(f"  - 生成网络概览图表完成，保存至: {overview_path}")
    
    # 生成开关状态图表
    switch_path = generate_switch_status(switches)
    print(f"  - 生成开关状态图表完成，保存至: {switch_path}")
    
    # 生成网络连接密度图表
    density_path = generate_connection_density(lines)
    print(f"  - 生成网络连接密度图表完成，保存至: {density_path}")
    
    # 生成网络结构概览
    summary_path = generate_network_summary(buses, lines, switches, ext_grids)
    print(f"  - 生成网络结构概览完成，保存至: {summary_path}")
    
    print("=== 可视化图片生成完成 ===")

if __name__ == "__main__":
    main()
