#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化版的主应用程序测试 - 只运行几步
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

from main_application import MaintenanceTaskSystem

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def test_main_application():
    """测试主应用程序"""
    print("=" * 60)
    print("测试主应用程序：强化学习 + LLM判别器")
    print("=" * 60)
    
    try:
        data_dir = os.path.dirname(os.path.abspath(__file__))
        
        print("\n[1/4] 初始化系统...")
        system = MaintenanceTaskSystem(data_dir)
        print("✅ 系统初始化成功")
        
        print("\n[2/4] 生成任务...")
        tasks = system.generate_tasks(
            n_nodes=1,
            n_lines=1,
            n_switches=0,
            start_date="2025-05-01",
            planning_horizon_days=30
        )
        print(f"✅ 生成了 {len(tasks)} 个任务")
        
        print("\n[3/4] 查看统计信息...")
        stats = system.get_statistics()
        print(f"✅ 统计信息: {stats}")
        
        print("\n[4/4] 运行模拟（5次搜索迭代，7天代理窗口）...")
        result = system.run_simulation(tasks, search_steps=5)
        if result:
            print(f"✅ 模拟完成!")
            print(f"   - 总奖励: {result['total_reward']:.2f}")
            print(f"   - 最佳奖励: {result['best_reward']:.2f}")
            print(f"   - 步数: {result['steps']}")
        
        print("\n" + "=" * 60)
        print("🎉 所有测试完成！")
        print("=" * 60)
        return True
        
    except Exception as e:
        print(f"\n❌ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_main_application()
    sys.exit(0 if success else 1)
