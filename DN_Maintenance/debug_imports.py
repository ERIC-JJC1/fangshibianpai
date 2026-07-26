#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
调试导入问题：找出哪个模块需要GLIBCXX_3.4.29
"""

import sys
import os

print("=" * 80)
print("开始调试导入问题")
print("=" * 80)

# 步骤1：基本导入
print("\n[1/8] 导入基本模块...")
import json
from datetime import datetime
print("✅ 基本模块导入成功")

# 步骤2：禁用matplotlib
print("\n[2/8] 禁用matplotlib...")
os.environ['MPLBACKEND'] = 'Agg'
from unittest.mock import Mock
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
print("✅ matplotlib禁用成功")

# 步骤3：添加路径
print("\n[3/8] 添加Python路径...")
data_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, data_dir)
sys.path.insert(0, os.path.join(data_dir, '..'))
print("✅ 路径添加成功")

# 步骤4：尝试导入main_application
print("\n[4/8] 尝试导入main_application...")
try:
    from main_application import MaintenanceTaskSystem
    print("✅ main_application导入成功")
except Exception as e:
    print(f"❌ main_application导入失败: {type(e).__name__}: {str(e)}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 步骤5：检查导入了什么pandas相关的
print("\n[5/8] 检查当前导入的模块...")
imported_modules = list(sys.modules.keys())
pandas_related = [m for m in imported_modules if 'pandas' in m.lower()]
if pandas_related:
    print(f"⚠️  发现pandas相关模块: {pandas_related}")
else:
    print("✅ 没有发现pandas相关模块")

# 步骤6：检查transformers
print("\n[6/8] 检查transformers相关模块...")
transformers_related = [m for m in imported_modules if 'transformers' in m.lower()]
if transformers_related:
    print(f"发现transformers相关模块: {transformers_related[:5]}...")
else:
    print("还没有导入transformers相关模块")

# 步骤7：尝试导入transformers
print("\n[7/8] 尝试导入transformers...")
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    print("✅ transformers导入成功")
except Exception as e:
    print(f"❌ transformers导入失败: {type(e).__name__}: {str(e)}")
    import traceback
    traceback.print_exc()

# 步骤8：尝试导入peft
print("\n[8/8] 尝试导入peft...")
try:
    from peft import PeftModel
    print("✅ peft导入成功")
except Exception as e:
    print(f"❌ peft导入失败: {type(e).__name__}: {str(e)}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 80)
print("✅ 调试完成")
print("=" * 80)
