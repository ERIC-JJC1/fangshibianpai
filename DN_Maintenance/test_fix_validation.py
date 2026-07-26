#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
验证修复是否生效：测试不同候选方案是否有不同评分
"""

import os
import sys
import logging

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

from main_application import LLMForecastService

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def test_fix():
    """测试修复是否生效"""
    print("=" * 70)
    print("验证修复：不同候选方案是否有不同评分")
    print("=" * 70)
    
    try:
        print("\n[1/2] 初始化 LLMForecastService...")
        llm_service = LLMForecastService()
        print("✅ 服务初始化成功")
        
        print("\n[2/2] 测试多个不同的transfer_option...")
        test_task = {
            'task_id': 1,
            'task_type': 'line',
            'line_id': 45,
            'feeder_id': 2,
            'priority': 1
        }
        
        scores = []
        for i in range(5):
            converged, voltage, combined_score = llm_service.predict_grid_state(test_task, 10, i)
            scores.append(combined_score)
            print(f"  - transfer_option={i}: converged={converged}, voltage={voltage:.4f}, score={combined_score:.4f}")
        
        # 检查评分是否有差异
        print("\n" + "=" * 70)
        print("检查结果：")
        print("=" * 70)
        
        unique_scores = len(set(scores))
        print(f"  - 测试了 {len(scores)} 个候选方案")
        print(f"  - 有 {unique_scores} 个不同的评分")
        
        if unique_scores > 1:
            print("✅ 修复成功！不同候选方案有不同的评分了！")
            print(f"   - 评分范围: [{min(scores):.4f}, {max(scores):.4f}]")
        else:
            print("❌ 修复失败！所有评分都一样！")
        
        print("=" * 70)
        
    except Exception as e:
        print(f"\n❌ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_fix()
