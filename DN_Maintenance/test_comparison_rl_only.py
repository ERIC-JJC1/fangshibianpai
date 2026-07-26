#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试纯RL方法：仅强化学习，不使用LLM判别器 (100步)
"""

import os
import sys
import logging
import json
from datetime import datetime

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

# 创建一个不使用LLM的MaintenanceTaskSystem子类
class MaintenanceTaskSystemRLOnly(MaintenanceTaskSystem):
    """仅使用RL，不使用LLM的版本"""
    
    def _initialize_system(self):
        """初始化系统组件，不初始化LLM"""
        try:
            logger = logging.getLogger(__name__)
            from utils.data_utils import load_network_data
            
            # 加载网络数据
            logger.info("加载网络数据...")
            self.net, self.feeders, self.feeder_map, self.inter_feeder_switch_map, self.load_data = load_network_data(self.data_dir)
            
            if self.net is None:
                logger.error("网络数据加载失败，系统初始化失败")
                raise Exception("网络数据加载失败")
            
            logger.info(f"网络数据加载成功: {len(self.feeders)} 个馈线")
            
            # 初始化任务库
            logger.info("初始化任务库...")
            from utils.task_library import TaskLibrary
            self.task_library = TaskLibrary(self.data_dir)
            logger.info(f"任务库初始化成功: {len(self.task_library.tasks)} 个任务")
            
            # 不初始化LLM服务
            self.llm_service = None
            logger.info("RL-only模式：不使用LLM判别器")
            
        except Exception as e:
            logger.error(f"系统初始化失败: {str(e)}")
            from utils.security_utils import log_security_event
            log_security_event('ERROR', '系统初始化失败', {'error': str(e)})
            raise

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def test_rl_only():
    """测试纯RL方法"""
    print("=" * 60)
    print("测试纯RL方法：仅强化学习 (100步)")
    print("=" * 60)
    
    try:
        data_dir = os.path.dirname(os.path.abspath(__file__))
        
        print("\n[1/3] 初始化系统...")
        system = MaintenanceTaskSystemRLOnly(data_dir)
        print("✅ 系统初始化成功 (RL-only模式)")
        
        print("\n[2/3] 生成任务...")
        tasks = system.generate_tasks(
            n_nodes=15,
            n_lines=30,
            n_switches=20,
            start_date="2025-05-01",
            days_span=30
        )
        print(f"✅ 生成了 {len(tasks)} 个任务")
        
        print("\n[3/3] 运行100步模拟...")
        result = system.run_simulation(tasks, steps=100)
        
        if result:
            print("\n" + "=" * 60)
            print("🎉 纯RL方法模拟完成!")
            print("=" * 60)
            print(f"总奖励: {result['total_reward']:.2f}")
            print(f"最佳奖励: {result['best_reward']:.2f}")
            print(f"平均奖励: {result['total_reward'] / result['steps']:.2f}")
            print(f"步数: {result['steps']}")
            
            # 保存结果
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            results_dir = os.path.join(data_dir, 'evaluation_results')
            os.makedirs(results_dir, exist_ok=True)
            
            result_data = {
                'method': 'rl_only',
                'timestamp': timestamp,
                'total_reward': float(result['total_reward']),
                'best_reward': float(result['best_reward']),
                'avg_reward': float(result['total_reward'] / result['steps']),
                'steps': result['steps'],
                'reward_history': [float(r) for r in result['reward_history']],
                'cumulative_reward_history': [float(r) for r in result['cumulative_reward_history']],
                'best_tasks': result['best_tasks']
            }
            
            output_file = os.path.join(results_dir, f'rl_only_results_{timestamp}.json')
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(result_data, f, ensure_ascii=False, indent=2)
            
            print(f"\n结果已保存至: {output_file}")
            return result_data
        
        return None
        
    except Exception as e:
        print(f"\n❌ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    test_rl_only()
