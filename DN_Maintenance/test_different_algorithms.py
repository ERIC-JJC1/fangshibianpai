#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试不同的pandapower潮流计算算法
"""

import os
import pandapower as pp
import time

# 加载网络数据
data_dir = os.path.dirname(os.path.abspath(__file__))
net_path = os.path.join(data_dir, 'yantian_402_net_optimized.json')

print(f"=== 测试不同的pandapower潮流计算算法 ===")
print(f"网络文件: {net_path}")

# 加载网络
try:
    net = pp.from_json(net_path)
    print(f"网络加载成功: {len(net.bus)} 个节点, {len(net.line)} 条线路, {len(net.switch)} 个开关")
except Exception as e:
    print(f"网络加载失败: {str(e)}")
    exit(1)

# 定义要测试的算法
algorithms = [
    'nr',      # 牛顿-拉夫逊法（默认）
    'gs',      # 高斯-赛德尔法
    'bfsw',    # 快速解耦法
    'fdxb',    # 快速解耦法（X-B版本）
    'fdbx'     # 快速解耦法（B-X版本）
]

# 测试不同的算法
print("\n=== 测试不同算法的收敛性 ===")
for algorithm in algorithms:
    print(f"\n测试算法: {algorithm}")
    
    # 创建网络副本
    net_copy = pp.from_json(pp.to_json(net))
    
    # 尝试不同的参数组合
    for max_iteration in [10, 30, 50]:
        for tolerance_mva in [1e-4, 1e-3, 1e-2]:
            print(f"  尝试: 最大迭代次数={max_iteration}, 收敛阈值={tolerance_mva}")
            
            try:
                start_time = time.time()
                pp.runpp(net_copy, numba=False, algorithm=algorithm, 
                        max_iteration=max_iteration, tolerance_mva=tolerance_mva)
                end_time = time.time()
                
                print(f"    ✅ 成功收敛！耗时: {end_time - start_time:.2f} 秒")
                print(f"    电压范围: {net_copy.res_bus.vm_pu.min():.4f} - {net_copy.res_bus.vm_pu.max():.4f} p.u.")
                print(f"    平均电压: {net_copy.res_bus.vm_pu.mean():.4f} p.u.")
                
                # 检查电压越限
                voltage_violations = sum(1 for v in net_copy.res_bus.vm_pu.values if v < 0.95 or v > 1.05)
                print(f"    电压越限节点数: {voltage_violations}")
                
                # 检查线路负载
                if hasattr(net_copy, 'res_line'):
                    line_loadings = net_copy.res_line.loading_percent
                    if len(line_loadings) > 0:
                        print(f"    线路负载率范围: {line_loadings.min():.2f}% - {line_loadings.max():.2f}%")
                
                # 找到成功的参数组合后，跳出循环
                break
            except Exception as e:
                print(f"    ❌ 失败: {str(e)}")
                continue
        else:
            # 所有tolerance_mva都失败，继续下一个max_iteration
            continue
        # 找到成功的tolerance_mva，跳出循环
        break
    else:
        # 所有max_iteration都失败
        print(f"  ❌ 所有参数组合都失败")

# 尝试单外部电源 + 不同算法
print("\n=== 测试单外部电源 + 不同算法 ===")
net_single_slack = pp.from_json(pp.to_json(net))
# 只保留第一个外部电源
if len(net_single_slack.ext_grid) > 1:
    net_single_slack.ext_grid = net_single_slack.ext_grid.iloc[[0]]
    print(f"创建单外部电源网络: 保留外部电源 {net_single_slack.ext_grid.iloc[0]['bus']}")

for algorithm in algorithms:
    print(f"\n测试算法: {algorithm}")
    
    # 创建网络副本
    net_copy = pp.from_json(pp.to_json(net_single_slack))
    
    try:
        start_time = time.time()
        pp.runpp(net_copy, numba=False, algorithm=algorithm, 
                max_iteration=50, tolerance_mva=1e-3)
        end_time = time.time()
        
        print(f"  ✅ 成功收敛！耗时: {end_time - start_time:.2f} 秒")
        print(f"  电压范围: {net_copy.res_bus.vm_pu.min():.4f} - {net_copy.res_bus.vm_pu.max():.4f} p.u.")
    except Exception as e:
        print(f"  ❌ 失败: {str(e)}")

print("\n=== 测试完成 ===")
