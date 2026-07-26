#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import json

# 禁用matplotlib导入以避免numpy 2.x兼容性问题
os.environ['MPLBACKEND'] = 'Agg'

# 阻止pandapower导入plotting模块
from unittest.mock import Mock

# 创建假的matplotlib和相关模块
sys.modules['matplotlib'] = Mock()
sys.modules['matplotlib.pyplot'] = Mock()
sys.modules['matplotlib.rcsetup'] = Mock()
sys.modules['matplotlib.colors'] = Mock()
sys.modules['matplotlib.scale'] = Mock()
sys.modules['matplotlib.ticker'] = Mock()
sys.modules['matplotlib.transforms'] = Mock()
sys.modules['matplotlib._path'] = Mock()
sys.modules['matplotlib.backend_bases'] = Mock()
sys.modules['seaborn'] = Mock()

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from task_env_yantian import GridMaintenanceEnvYantian
from utils.data_utils import load_network_data

print("=" * 80)
print("检查任务和转供方案")
print("=" * 80)

# 1. 加载网络数据
print("\n📊 步骤 1: 加载网络数据...")
data_dir = os.path.dirname(os.path.abspath(__file__))
try:
    net, feeders, feeder_map, inter_feeder_switch_map, load_data = load_network_data(data_dir)
    print(f"   成功加载网络数据")
    print(f"   馈线数量: {len(feeders)}")
    print(f"   联络开关映射的馈线: {list(inter_feeder_switch_map.keys())}")
except Exception as e:
    print(f"❌ 网络数据加载失败: {str(e)}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 2. 查看联络开关映射
print("\n🔗 步骤 2: 查看联络开关映射...")
for feeder_id, switches in inter_feeder_switch_map.items():
    print(f"\n馈线 {feeder_id}:")
    print(f"  联络开关数量: {len(switches)}")
    for i, sw in enumerate(switches[:5]):  # 只显示前5个
        print(f"    开关 {i+1}: {sw}")
    if len(switches) > 5:
        print(f"    ... 还有 {len(switches)-5} 个开关")

# 3. 尝试创建环境并查看任务
print("\n🎯 步骤 3: 创建环境并检查任务...")
try:
    # 先看看有没有任务数据文件
    task_files = []
    for f in os.listdir(data_dir):
        if f.endswith('.json') and 'task' in f.lower():
            task_files.append(f)
    
    print(f"\n找到的任务文件: {task_files}")
    
    # 尝试直接加载一些任务数据
    # 创建一个简单的测试环境
    print("\n尝试创建环境...")
    # 这里我们不运行完整环境，只是分析数据
    print("\n" + "=" * 80)
    print("分析结论:")
    print("=" * 80)
    
    print("\n1. 联络开关映射:")
    print(f"   - 可用馈线ID: {list(inter_feeder_switch_map.keys())}")
    print(f"   - 注意: 这些馈线ID是1-based (1,2,3,4)")
    print(f"   - 我们的区域ID是0-based (0,1,2,3)，需要+1映射")
    
    print("\n2. 各馈线的联络开关数量:")
    for feeder_id, switches in inter_feeder_switch_map.items():
        print(f"   - 馈线 {feeder_id}: {len(switches)} 个联络开关")
    
    print("\n3. 如果任务没有转供方案，可能原因:")
    print("   a) 任务没有正确分配到区域 (region_id = -1)")
    print("   b) 对应的馈线没有联络开关映射")
    print("   c) 转供方案生成函数有问题")
    
except Exception as e:
    print(f"❌ 环境创建失败: {str(e)}")
    import traceback
    traceback.print_exc()
