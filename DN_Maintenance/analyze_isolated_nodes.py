#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析原始网络中的孤立节点
"""

import os
import sys

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from utils.data_utils import load_network_data, check_network_connectivity

def main():
    data_dir = os.path.dirname(os.path.abspath(__file__))
    
    print("=== 分析原始网络连通性 ===")
    
    # 加载网络数据
    net, feeders, feeder_map, inter_feeder_switch_map, load_data = load_network_data(data_dir)
    
    print(f"\n网络基本信息:")
    print(f"  - 总节点数: {len(net.bus)}")
    print(f"  - 总线路数: {len(net.line)}")
    print(f"  - 总开关数: {len(net.switch)}")
    print(f"  - 负荷数: {len(net.load)}")
    
    # 检查原始网络的连通性
    print(f"\n检查原始网络连通性...")
    is_connected, isolated_nodes, connectivity_info = check_network_connectivity(net)
    
    print(f"\n原始网络连通性: {'✅ 完全连通' if is_connected else '❌ 存在孤立节点'}")
    print(f"  - 连通节点数: {connectivity_info.get('connected_nodes', 0)}")
    print(f"  - 孤立节点数: {len(isolated_nodes)}")
    
    if isolated_nodes:
        print(f"\n孤立节点列表: {sorted(list(isolated_nodes))}")
        
        # 检查这些孤立节点的详细信息
        print(f"\n孤立节点详细信息:")
        for node in sorted(list(isolated_nodes)):
            if node in net.bus.index:
                bus_info = net.bus.loc[node]
                has_load = node in net.load['bus'].values
                print(f"  节点 {node}:")
                print(f"    - 名称: {bus_info.get('name', 'N/A')}")
                print(f"    - 电压等级: {bus_info.get('vn_kv', 'N/A')} kV")
                print(f"    - 是否有负荷: {'是' if has_load else '否'}")
                
                # 检查是否有连接的线路
                connected_lines = []
                for idx, line in net.line.iterrows():
                    if line['from_bus'] == node or line['to_bus'] == node:
                        connected_lines.append(idx)
                print(f"    - 连接的线路数: {len(connected_lines)}")
                
                # 检查是否有连接的开关
                connected_switches = []
                for idx, switch in net.switch.iterrows():
                    if switch.get('bus') == node or switch.get('element') == node:
                        connected_switches.append(idx)
                print(f"    - 连接的开关数: {len(connected_switches)}")
                print()
    
    # 检查节点59和319（诊断中发现的主要孤立节点）
    print(f"\n{'='*60}")
    print(f"检查诊断中发现的关键孤立节点:")
    print(f"{'='*60}")
    
    for target_node in [59, 319]:
        print(f"\n节点 {target_node}:")
        
        if target_node in net.bus.index:
            bus_info = net.bus.loc[target_node]
            print(f"  - 存在: ✅")
            print(f"  - 名称: {bus_info.get('name', 'N/A')}")
            
            # 查找连接的线路
            connected_lines = []
            for idx, line in net.line.iterrows():
                if line['from_bus'] == target_node or line['to_bus'] == target_node:
                    connected_lines.append(idx)
            print(f"  - 连接的线路: {connected_lines}")
            
            # 检查这些线路的状态
            if connected_lines:
                print(f"  - 线路详细信息:")
                for line_id in connected_lines:
                    line = net.line.loc[line_id]
                    print(f"    线路 {line_id}: {line['from_bus']} → {line['to_bus']}, "
                          f"运行状态: {'✅' if line['in_service'] else '❌'}")
        else:
            print(f"  - 存在: ❌ (不在网络中)")

if __name__ == "__main__":
    main()
