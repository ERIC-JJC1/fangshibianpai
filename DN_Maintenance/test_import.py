#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单测试：验证环境配置正确
"""

import os
import sys

# 设置环境变量
os.environ['MPLBACKEND'] = 'Agg'
os.environ['LD_LIBRARY_PATH'] = '/home/wzseu/anaconda3/envs/LLM_DN/lib:' + os.environ.get('LD_LIBRARY_PATH', '')

# 先 mock matplotlib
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

# 添加路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

print("测试导入...")

try:
    import pandas as pd
    print(f"✅ pandas {pd.__version__}")
except Exception as e:
    print(f"❌ pandas 导入失败：{e}")

try:
    import numpy as np
    print(f"✅ numpy {np.__version__}")
except Exception as e:
    print(f"❌ numpy 导入失败：{e}")

try:
    from main_application import MaintenanceTaskSystem
    print("✅ main_application 导入成功")
except Exception as e:
    print(f"❌ main_application 导入失败：{e}")
    import traceback
    traceback.print_exc()

print("\n测试完成！")
