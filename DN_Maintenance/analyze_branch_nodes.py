#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析分支数据中的节点映射情况
"""

import pandas as pd
import json
import os

# 设置数据路径
data_dir = '/home/wzseu/JJC_project/fangshibianpai/数据集制备-思维链式/数据集制备-思维链式'

# 加载分支数据
df_branch = pd.read_excel(os.path.join(data_dir, 'branch终版_缩减开关.xlsx'))

# 加载节点映射
with open(os.path.join(data_dir, 'bus_map.json'), 'r', encoding='utf-8') as f:
    bus_map = json.load(f)

print("=== 分支节点映射分析 ===")
print(f"总支路数: {len(df_branch)}")
print(f"bus_map节点数: {len(bus_map)}")

# 收集所有节点
all_nodes = set()
for _, row in df_branch.iterrows():
    all_nodes.add(int(row['F-Node']))
    all_nodes.add(int(row['T-Node']))

print(f"分支中总节点数: {len(all_nodes)}")

# 检查节点是否在bus_map中
mapped_nodes = set()
unmapped_nodes = set()

for node in all_nodes:
    if str(node) in bus_map:
        mapped_nodes.add(node)
    else:
        unmapped_nodes.add(node)

print(f"映射到bus_map的节点数: {len(mapped_nodes)}")
print(f"未映射到bus_map的节点数: {len(unmapped_nodes)}")
print(f"未映射节点: {sorted(unmapped_nodes)[:10]}...")

# 分析各类型支路的映射情况
types = df_branch['type'].unique()
print("\n=== 各类型支路映射情况 ===")

for branch_type in types:
    df_type = df_branch[df_branch['type'] == branch_type]
    mapped_count = 0
    
    for _, row in df_type.iterrows():
        from_bus = str(int(row['F-Node']))
        to_bus = str(int(row['T-Node']))
        if from_bus in bus_map and to_bus in bus_map:
            mapped_count += 1
    
    print(f"{branch_type}: {mapped_count}/{len(df_type)} 条支路映射成功")

# 分析断路器的映射情况
print("\n=== 断路器映射情况 ===")
df_breaker = df_branch[df_branch['type'] == '断路器']
mapped_breakers = 0

for _, row in df_breaker.iterrows():
    from_bus = str(int(row['F-Node']))
    to_bus = str(int(row['T-Node']))
    if from_bus in bus_map and to_bus in bus_map:
        mapped_breakers += 1
        print(f"  断路器 {row.get('name', '未知')}: F-Node={row['F-Node']}({from_bus in bus_map}), T-Node={row['T-Node']}({to_bus in bus_map})")

print(f"\n断路器映射成功: {mapped_breakers}/{len(df_breaker)}")
