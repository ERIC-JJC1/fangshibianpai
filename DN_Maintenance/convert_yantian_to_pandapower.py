#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将盐田区402的数据集转换为pandapower格式
用于检修任务编排
"""

import pandas as pd
import numpy as np
import json
import os
import pandapower as pp
import networkx as nx

# 设置数据路径
data_dir = '/home/wzseu/JJC_project/fangshibianpai/数据集制备-思维链式/数据集制备-思维链式'
output_dir = '/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance'


def load_yantian_data():
    """加载盐田区402的原始数据"""
    print("=== 加载盐田区402数据 ===")
    
    # 1. 加载支路数据
    branch_path = os.path.join(data_dir, 'branch终版_缩减开关.xlsx')
    df_branch = pd.read_excel(branch_path, sheet_name='Sheet1')
    print(f"  - 加载支路数据: {df_branch.shape[0]} 条支路")
    
    # 2. 加载节点命名（同时作为节点映射）
    node_name_map_path = os.path.join(data_dir, '节点编号命名映射改.json')
    with open(node_name_map_path, 'r', encoding='utf-8') as f:
        node_name_map = json.load(f)
    print(f"  - 加载节点命名: {len(node_name_map)} 个命名")
    
    # 3. 创建完整的节点映射（使用连续编号）
    bus_map = {}
    for i, node_id in enumerate(sorted(node_name_map.keys()), 1):
        bus_map[node_id] = i
    print(f"  - 创建节点映射: {len(bus_map)} 个节点")
    
    # 4. 加载负荷数据
    p_active_path = os.path.join(data_dir, 'p_active_fp32.npy')
    q_reactive_path = os.path.join(data_dir, 'q_reactive_fp32.npy')
    p_active = np.load(p_active_path, mmap_mode='r')
    q_reactive = np.load(q_reactive_path, mmap_mode='r')
    print(f"  - 加载负荷数据: 有功{p_active.shape}, 无功{q_reactive.shape}")
    
    return df_branch, bus_map, node_name_map, p_active, q_reactive


def create_pandapower_network(df_branch, bus_map, node_name_map):
    """创建pandapower网络"""
    print("\n=== 创建pandapower网络 ===")
    
    net = pp.create_empty_network()
    
    # 1. 收集所有节点
    all_nodes = set()
    for _, row in df_branch.iterrows():
        all_nodes.add(str(int(row['F-Node'])))
        all_nodes.add(str(int(row['T-Node'])))
    
    # 2. 添加所有节点
    print(f"  - 添加母线: {len(bus_map)} 个")
    for node_id, simplified_id in bus_map.items():
        node_name = node_name_map.get(node_id, f"bus_{simplified_id}")
        pp.create_bus(net, vn_kv=10.0, name=node_name, index=simplified_id)
    
    # 3. 添加根节点（ slack buses）
    original_root_nodes = [4, 59, 199, 251]
    root_nodes = []
    for root_id in original_root_nodes:
        simplified_id = bus_map.get(str(root_id), -1)
        if simplified_id != -1:
            root_nodes.append(simplified_id)
    print(f"  - 原始根节点: {original_root_nodes}")
    print(f"  - 映射后根节点: {root_nodes}")
    for root_id in root_nodes:
        if root_id in net.bus.index:
            pp.create_ext_grid(net, bus=root_id, vm_pu=1.0, va_degree=0.0)
    
    # 4. 添加线路
    print(f"  - 添加线路: {len(df_branch)} 条")
    switch_branches = []
    valid_lines = 0
    for idx, row in df_branch.iterrows():
        from_bus_id = str(int(row['F-Node']))
        to_bus_id = str(int(row['T-Node']))
        from_bus = bus_map.get(from_bus_id, -1)
        to_bus = bus_map.get(to_bus_id, -1)
        
        if from_bus == -1 or to_bus == -1:
            continue
        valid_lines += 1
        
        r_ohm = float(row['r']) if pd.notna(row['r']) else 0.0
        x_ohm = float(row['x']) if pd.notna(row['x']) else 0.0
        length_km = 1.0
        
        # 计算标幺值阻抗（假设基准容量100MVA，基准电压10kV）
        s_base = 100.0  # MVA
        v_base = 10.0   # kV
        z_base = (v_base ** 2) / s_base
        
        r_pu = r_ohm / z_base
        x_pu = x_ohm / z_base
        
        # 添加线路
        line_idx = pp.create_line_from_parameters(
            net,
            from_bus=from_bus,
            to_bus=to_bus,
            length_km=length_km,
            r_ohm_per_km=r_ohm,
            x_ohm_per_km=x_ohm,
            c_nf_per_km=0.0,
            max_i_ka=float(row['maxAmp']) / 1000.0 if pd.notna(row['maxAmp']) else 1.0,
            name=f"line_{idx}"
        )
        
        # 记录断路器类型的支路（需要添加开关）
        if str(row.get('type', '')) == '断路器':
            switch_branches.append({
                'line_idx': line_idx,
                'from_bus': from_bus,
                'to_bus': to_bus,
                'closed': bool(row.get('SwitchState', True))
            })
    
    # 5. 添加开关
    print(f"  - 添加开关: {len(switch_branches)} 个")
    for sw_info in switch_branches:
        pp.create_switch(
            net,
            bus=sw_info['from_bus'],
            element=sw_info['line_idx'],
            et='l',
            closed=sw_info['closed'],
            type='CB'
        )
    
    # 6. 添加负荷（使用平均负荷）
    print("  - 添加负荷节点")
    # 这里我们暂时只创建结构，后续再添加具体负荷值
    
    print(f"  - 网络创建完成: {len(net.bus)} 母线, {valid_lines} 线路, {len(net.switch)} 开关")
    
    return net


def identify_feeders(net, bus_map):
    """识别馈线分组"""
    print("\n=== 识别馈线分组 ===")
    
    # 使用映射后的根节点ID
    original_root_nodes = [4, 59, 199, 251]
    root_nodes = []
    for root_id in original_root_nodes:
        simplified_id = bus_map.get(str(root_id), -1)
        if simplified_id != -1:
            root_nodes.append(simplified_id)
    
    # 创建网络图
    G = pp.topology.create_nxgraph(net, respect_switches=True)
    
    feeders = []
    for root in root_nodes:
        if root not in G:
            continue
        feeder_nodes = list(nx.node_connected_component(G, root))
        feeders.append(sorted(feeder_nodes))
    
    # 创建馈线映射
    feeder_map = {}
    for feeder_idx, feeder_nodes in enumerate(feeders):
        for bus in feeder_nodes:
            feeder_map[bus] = feeder_idx + 1  # 馈线编号从1开始
    
    print(f"  - 识别到 {len(feeders)} 条馈线")
    for i, nodes in enumerate(feeders):
        print(f"    馈线{i+1}: {len(nodes)} 个节点")
    
    return feeders, feeder_map


def identify_inter_feeder_switches(net, feeder_map):
    """识别馈线间联络开关"""
    print("\n=== 识别馈线间联络开关 ===")
    
    inter_feeder_switches = []
    
    for idx, switch in net.switch.iterrows():
        if switch['et'] != 'l':
            continue
        
        line_idx = switch['element']
        if line_idx not in net.line.index:
            continue
        
        from_bus = net.line.at[line_idx, 'from_bus']
        to_bus = net.line.at[line_idx, 'to_bus']
        
        feeder_from = feeder_map.get(from_bus)
        feeder_to = feeder_map.get(to_bus)
        
        if feeder_from is not None and feeder_to is not None and feeder_from != feeder_to:
            inter_feeder_switches.append({
                'switch_id': idx,
                'line_id': line_idx,
                'from_bus': from_bus,
                'to_bus': to_bus,
                'from_feeder': feeder_from,
                'to_feeder': feeder_to,
                'closed': switch['closed']
            })
    
    print(f"  - 识别到 {len(inter_feeder_switches)} 个联络开关")
    
    # 创建联络开关映射
    inter_feeder_switch_map = {}
    for sw in inter_feeder_switches:
        feeder_id = sw['from_feeder']
        if feeder_id not in inter_feeder_switch_map:
            inter_feeder_switch_map[feeder_id] = []
        
        inter_feeder_switch_map[feeder_id].append({
            'with_feeder': sw['to_feeder'],
            'switch_pair': [sw['switch_id']],  # 简化为单个开关
            'line': sw['line_id'],
            'bus1': sw['from_bus'],
            'bus2': sw['to_bus']
        })
    
    return inter_feeder_switches, inter_feeder_switch_map


def save_converted_data(net, feeders, feeder_map, inter_feeder_switch_map, p_active, q_reactive):
    """保存转换后的数据"""
    print("\n=== 保存转换后的数据 ===")
    
    # 1. 保存pandapower网络
    net_path = os.path.join(output_dir, 'yantian_402_net.json')
    pp.to_json(net, net_path)
    print(f"  - 保存网络: {net_path}")
    
    # 2. 保存馈线信息
    # 转换NumPy类型为Python原生类型
    def convert_numpy_types(obj):
        if isinstance(obj, (np.int32, np.int64, np.uint32, np.uint64)):
            return int(obj)
        elif isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            # 确保字典的键也被转换为Python原生类型
            new_dict = {}
            for k, v in obj.items():
                new_key = convert_numpy_types(k) if isinstance(k, (np.int32, np.int64, np.uint32, np.uint64, np.float32, np.float64)) else k
                new_dict[new_key] = convert_numpy_types(v)
            return new_dict
        elif isinstance(obj, list):
            return [convert_numpy_types(item) for item in obj]
        else:
            return obj
    
    feeder_info = {
        'feeders': convert_numpy_types(feeders),
        'feeder_map': convert_numpy_types(feeder_map),
        'root_nodes': [4, 59, 199, 251]
    }
    feeder_path = os.path.join(output_dir, 'yantian_402_feeders.json')
    with open(feeder_path, 'w', encoding='utf-8') as f:
        json.dump(feeder_info, f, ensure_ascii=False, indent=2)
    print(f"  - 保存馈线信息: {feeder_path}")
    
    # 3. 保存联络开关映射
    switch_map_path = os.path.join(output_dir, 'yantian_402_inter_feeder_switch_map.json')
    with open(switch_map_path, 'w', encoding='utf-8') as f:
        json.dump(convert_numpy_types(inter_feeder_switch_map), f, ensure_ascii=False, indent=2)
    print(f"  - 保存联络开关映射: {switch_map_path}")
    
    # 4. 保存负荷数据（只保存峰值）
    load_data = {
        'p_active_peak': convert_numpy_types(p_active.max(axis=1).tolist()),
        'q_reactive_peak': convert_numpy_types(q_reactive.max(axis=1).tolist()),
        'p_active_mean': convert_numpy_types(p_active.mean(axis=1).tolist()),
        'q_reactive_mean': convert_numpy_types(q_reactive.mean(axis=1).tolist())
    }
    load_path = os.path.join(output_dir, 'yantian_402_loads.json')
    with open(load_path, 'w', encoding='utf-8') as f:
        json.dump(load_data, f, ensure_ascii=False, indent=2)
    print(f"  - 保存负荷数据: {load_path}")
    
    return net_path, feeder_path, switch_map_path, load_path


def main():
    """主函数"""
    # 1. 加载数据
    df_branch, bus_map, node_name_map, p_active, q_reactive = load_yantian_data()
    
    # 2. 创建pandapower网络
    net = create_pandapower_network(df_branch, bus_map, node_name_map)
    
    # 3. 识别馈线
    feeders, feeder_map = identify_feeders(net, bus_map)
    
    # 4. 识别联络开关
    _, inter_feeder_switch_map = identify_inter_feeder_switches(net, feeder_map)
    
    # 5. 保存数据
    save_converted_data(net, feeders, feeder_map, inter_feeder_switch_map, p_active, q_reactive)
    
    print("\n=== 转换完成 ===")


if __name__ == '__main__':
    main()
