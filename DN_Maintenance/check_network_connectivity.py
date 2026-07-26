#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查网络连通性的脚本
"""

import pandapower as pp
import networkx as nx
import json
import os

def check_network_connectivity(net):
    """检查网络连通性，确保所有节点都能连接到外部电源"""
    try:
        # 构建网络拓扑图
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
            if switch['closed'] and switch['et'] == 'l':
                # 对于线路开关，添加对应的线路连接
                if switch['element'] in net.line.index:
                    line = net.line.loc[switch['element']]
                    G.add_edge(line['from_bus'], line['to_bus'])
        
        # 获取外部电源节点
        slack_buses = list(net.ext_grid['bus'])
        print(f"外部电源节点: {slack_buses}")
        
        # 检查每个节点是否连接到至少一个外部电源
        connected_nodes = set()
        for slack_bus in slack_buses:
            if slack_bus in G.nodes():
                component = nx.node_connected_component(G, slack_bus)
                connected_nodes.update(component)
                print(f"外部电源 {slack_bus} 连接的节点数: {len(component)}")
        
        # 计算未连接的节点
        all_nodes = set(net.bus.index)
        isolated_nodes = all_nodes - connected_nodes
        
        print(f"总节点数: {len(all_nodes)}")
        print(f"连接的节点数: {len(connected_nodes)}")
        print(f"孤立节点数: {len(isolated_nodes)}")
        if isolated_nodes:
            print(f"孤立节点: {list(isolated_nodes)}")
        
        return len(isolated_nodes) == 0, isolated_nodes
    except Exception as e:
        print(f"检查网络连通性时出错: {e}")
        return False, set()

if __name__ == "__main__":
    # 加载网络数据
    data_dir = '/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance'
    net_path = os.path.join(data_dir, 'yantian_402_net.json')
    
    try:
        net = pp.from_json(net_path)
        print(f"成功加载网络: {len(net.bus)} 母线, {len(net.line)} 线路, {len(net.switch)} 开关")
        
        # 检查连通性
        is_connected, isolated_nodes = check_network_connectivity(net)
        
        if is_connected:
            print("网络连通性良好，所有节点都能连接到外部电源")
        else:
            print(f"网络存在孤立节点，共 {len(isolated_nodes)} 个")
            print(f"孤立节点列表: {list(isolated_nodes)}")
            
    except Exception as e:
        print(f"加载网络失败: {e}")
