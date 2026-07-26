#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成盐田区402节点网络拓扑描述
"""

import json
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

# 生成拓扑描述
def generate_topology_description(buses, lines, switches, ext_grids, ip_addresses, zones):
    """生成拓扑描述"""
    description = []
    
    # 网络概览
    description.append("# 盐田区402节点网络拓扑描述")
    description.append("")
    description.append(f"## 网络概览")
    description.append(f"- 总节点数: {len(buses)}")
    description.append(f"- 线路数: {len(lines)}")
    description.append(f"- 开关数: {len(switches)}")
    description.append(f"- 外部电网数: {len(ext_grids)}")
    description.append("")
    
    # 外部电网信息
    description.append("## 外部电网信息")
    for i, ext_grid in enumerate(ext_grids):
        description.append(f"- 外部电网 {i+1}: 节点ID = {ext_grid}, IP = {ip_addresses[ext_grid]}, 区域 = {zones[ext_grid]}")
    description.append("")
    
    # 区域划分
    description.append("## 区域划分")
    zone_counts = defaultdict(int)
    for bus_id, zone in zones.items():
        zone_counts[zone] += 1
    for zone, count in zone_counts.items():
        description.append(f"- {zone}: {count}个节点")
    description.append("")
    
    # 开关信息
    description.append("## 开关信息")
    for switch_id, switch_info in switches.items():
        description.append(f"- 开关 {switch_id}: 节点 = {switch_info['bus']}, 类型 = {switch_info['type']}, 状态 = {'闭合' if switch_info['closed'] else '断开'}")
    description.append("")
    
    # 网络服务
    description.append("## 网络服务")
    description.append("- 潮流计算")
    description.append("- 故障检测")
    description.append("- 维护任务编排")
    description.append("- 网络重构")
    description.append("")
    
    # 关键节点信息（前20个节点）
    description.append("## 关键节点信息（前20个）")
    for i, (bus_id, bus_info) in enumerate(list(buses.items())[:20]):
        description.append(f"- 节点 {bus_id}: 名称 = {bus_info['name']}, 电压等级 = {bus_info['vn_kv']}kV, IP = {ip_addresses[bus_id]}, 区域 = {zones[bus_id]}")
    description.append("")
    
    # 线路连接示例（前10条）
    description.append("## 线路连接示例（前10条）")
    for i, line in enumerate(lines[:10]):
        description.append(f"- 线路 {i+1}: 从节点 {line['from_bus']} 到节点 {line['to_bus']}, 长度 = {line['length']}km")
    description.append("")
    
    # 图例说明
    description.append("## 图例说明")
    description.append("- 外部电网: 红色节点")
    description.append("- 普通节点: 根据区域显示不同颜色")
    description.append("- 开关节点: 黄色方形")
    description.append("- 线路: 灰色线条")
    description.append("")
    
    return '\n'.join(description)

# 生成拓扑数据（JSON格式）
def generate_topology_data(buses, lines, switches, ext_grids, ip_addresses, zones):
    """生成拓扑数据（JSON格式）"""
    topology_data = {
        'network_overview': {
            'total_nodes': len(buses),
            'total_lines': len(lines),
            'total_switches': len(switches),
            'total_ext_grids': len(ext_grids)
        },
        'ext_grids': [],
        'zones': {},
        'nodes': {},
        'lines': [],
        'switches': {}
    }
    
    # 外部电网信息
    for i, ext_grid in enumerate(ext_grids):
        topology_data['ext_grids'].append({
            'id': ext_grid,
            'ip': ip_addresses[ext_grid],
            'zone': zones[ext_grid]
        })
    
    # 区域信息
    zone_counts = defaultdict(int)
    for bus_id, zone in zones.items():
        zone_counts[zone] += 1
    topology_data['zones'] = dict(zone_counts)
    
    # 节点信息
    for bus_id, bus_info in buses.items():
        topology_data['nodes'][bus_id] = {
            'name': bus_info['name'],
            'vn_kv': bus_info['vn_kv'],
            'type': bus_info['type'],
            'ip': ip_addresses[bus_id],
            'zone': zones[bus_id],
            'is_ext_grid': bus_id in ext_grids
        }
    
    # 线路信息
    for i, line in enumerate(lines):
        topology_data['lines'].append({
            'id': i+1,
            'from_bus': line['from_bus'],
            'to_bus': line['to_bus'],
            'length': line['length']
        })
    
    # 开关信息
    for switch_id, switch_info in switches.items():
        topology_data['switches'][switch_id] = {
            'bus': switch_info['bus'],
            'type': switch_info['type'],
            'closed': switch_info['closed']
        }
    
    return topology_data

# 主函数
def main():
    """主函数"""
    print("=== 生成盐田区402节点网络拓扑描述 ===")
    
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
    
    # 生成拓扑描述
    description = generate_topology_description(buses, lines, switches, ext_grids, ip_addresses, zones)
    description_path = '/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance/yantian_402_topology_description.md'
    with open(description_path, 'w', encoding='utf-8') as f:
        f.write(description)
    print(f"  - 生成拓扑描述完成，保存至: {description_path}")
    
    # 生成拓扑数据
    topology_data = generate_topology_data(buses, lines, switches, ext_grids, ip_addresses, zones)
    data_path = '/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance/yantian_402_topology_data.json'
    with open(data_path, 'w', encoding='utf-8') as f:
        json.dump(topology_data, f, ensure_ascii=False, indent=2)
    print(f"  - 生成拓扑数据完成，保存至: {data_path}")
    
    print("=== 拓扑描述生成完成 ===")

if __name__ == "__main__":
    main()
