#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析网络模型文件，检查外部电源配置
"""

import json
import os

# 读取网络模型文件
data_dir = os.path.dirname(os.path.abspath(__file__))
net_path = os.path.join(data_dir, 'yantian_402_net.json')

with open(net_path, 'r', encoding='utf-8') as f:
    net_data = json.load(f)

# 检查外部电源配置
print("=== 外部电源配置 ===")
if 'ext_grid' in net_data:
    ext_grid = net_data['ext_grid']
    print(f"外部电源数量: {len(ext_grid)}")
    for i, eg in enumerate(ext_grid):
        print(f"外部电源 {i+1}:")
        print(f"  母线: {eg.get('bus')}")
        print(f"  电压: {eg.get('vm_pu')} pu")
        print(f"  相角: {eg.get('va_degree')} 度")
        print(f"  有功功率: {eg.get('p_mw')} MW")
        print(f"  无功功率: {eg.get('q_mvar')} MVar")
        print(f"  状态: {'运行中' if eg.get('in_service', True) else '停运'}")
else:
    print("没有外部电源配置！")

# 检查母线数量
print("\n=== 母线配置 ===")
if 'bus' in net_data:
    print(f"母线数量: {len(net_data['bus'])}")
else:
    print("没有母线配置！")

# 检查线路数量
print("\n=== 线路配置 ===")
if 'line' in net_data:
    print(f"线路数量: {len(net_data['line'])}")
else:
    print("没有线路配置！")

# 检查开关数量
print("\n=== 开关配置 ===")
if 'switch' in net_data:
    print(f"开关数量: {len(net_data['switch'])}")
else:
    print("没有开关配置！")

# 检查负荷数量
print("\n=== 负荷配置 ===")
if 'load' in net_data:
    print(f"负荷数量: {len(net_data['load'])}")
else:
    print("没有负荷配置！")

# 检查变压器数量
print("\n=== 变压器配置 ===")
if 'trafo' in net_data:
    print(f"变压器数量: {len(net_data['trafo'])}")
else:
    print("没有变压器配置！")
