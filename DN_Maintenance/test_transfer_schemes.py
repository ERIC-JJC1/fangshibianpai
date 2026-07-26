#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试转供方案生成
"""

import os
import sys
import json

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

def load_json_file(file_path):
    """加载JSON文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def test_transfer_schemes():
    """测试转供方案生成"""
    print("=== 测试转供方案生成 ===")
    
    data_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 加载联络开关映射
    switch_map_path = os.path.join(data_dir, 'yantian_402_inter_feeder_switch_map.json')
    inter_feeder_switch_map = load_json_file(switch_map_path)
    
    print(f"  - 加载联络开关映射，包含 {len(inter_feeder_switch_map)} 个馈线")
    print(f"  - 可用的馈线ID: {list(inter_feeder_switch_map.keys())}")
    
    # 测试馈线ID映射
    from utils.data_utils import get_feeder_transfer_schemes
    
    print("\n=== 测试馈线ID 0 (映射到1) ===")
    schemes_0 = get_feeder_transfer_schemes(0, inter_feeder_switch_map)
    print(f"  - 找到 {len(schemes_0)} 个转供方案")
    for scheme in schemes_0:
        print(f"    - {scheme['desc']}")
    
    print("\n=== 测试馈线ID 1 (映射到2) ===")
    schemes_1 = get_feeder_transfer_schemes(1, inter_feeder_switch_map)
    print(f"  - 找到 {len(schemes_1)} 个转供方案")
    for scheme in schemes_1:
        print(f"    - {scheme['desc']}")
    
    print("\n=== 测试馈线ID 2 (映射到3) ===")
    schemes_2 = get_feeder_transfer_schemes(2, inter_feeder_switch_map)
    print(f"  - 找到 {len(schemes_2)} 个转供方案")
    for scheme in schemes_2:
        print(f"    - {scheme['desc']}")
    
    print("\n=== 测试馈线ID 3 (映射到4) ===")
    schemes_3 = get_feeder_transfer_schemes(3, inter_feeder_switch_map)
    print(f"  - 找到 {len(schemes_3)} 个转供方案")
    for scheme in schemes_3:
        print(f"    - {scheme['desc']}")
    
    print("\n=== 测试完成 ===")

if __name__ == "__main__":
    test_transfer_schemes()
