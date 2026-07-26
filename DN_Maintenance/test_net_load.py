#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试网络模型加载
"""

import pandapower as pp
import os

# 测试网络模型加载
data_dir = os.path.dirname(os.path.abspath(__file__))
net_path = os.path.join(data_dir, 'yantian_402_net.json')

print(f"尝试加载网络模型: {net_path}")
try:
    net = pp.from_json(net_path)
    print("网络模型加载成功！")
    print(f"母线数量: {len(net.bus)}")
    print(f"线路数量: {len(net.line)}")
    print(f"开关数量: {len(net.switch)}")
    print(f"外部电源数量: {len(net.ext_grid)}")
except Exception as e:
    print(f"网络模型加载失败: {e}")
    import traceback
    traceback.print_exc()
