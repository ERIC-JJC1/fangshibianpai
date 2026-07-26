#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
综合对比测试脚本：一次性测试三种方法并生成对比报告
用于学术展示和论文实验
"""

import os
import sys
import logging
import json
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional

# 禁用matplotlib导入以避免numpy 2.x兼容性问题
os.environ['MPLBACKEND'] = 'Agg'

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

# 先设置 matplotlib mock，然后再导入 main_application
from unittest.mock import Mock
if 'matplotlib' not in sys.modules:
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

from main_application import MaintenanceTaskSystem, LLMForecastService


class MaintenanceTaskSystemRLOnly(MaintenanceTaskSystem):
    """仅使用 RL，不使用 LLM 的版本"""
    
    def _initialize_system(self):
        """初始化系统组件，不初始化 LLM"""
        try:
            logger = logging.getLogger(__name__)
            from utils.data_utils import load_network_data
            
            # 加载网络数据
            logger.info("加载网络数据...")
            self.net, self.feeders, self.feeder_map, self.inter_feeder_switch_map, self.load_data = load_network_data(self.data_dir)
            
            if self.net is None:
                logger.error("网络数据加载失败，系统初始化失败")
                raise Exception("网络数据加载失败")
            
            logger.info(f"网络数据加载成功：{len(self.feeders)} 个馈线")
            
            # 初始化任务库
            logger.info("初始化任务库...")
            from utils.task_library import TaskLibrary
            self.task_library = TaskLibrary(self.data_dir)
            logger.info(f"任务库初始化成功：{len(self.task_library.tasks)} 个任务")
            
            # 不初始化 LLM 服务
            self.llm_service = None
            logger.info("RL-only 模式：不使用 LLM 判别器")
            
        except Exception as e:
            logger.error(f"系统初始化失败：{str(e)}")
            from utils.security_utils import log_security_event
            log_security_event('ERROR', '系统初始化失败', {'error': str(e)})
            raise


# 配置日志
logging.basicConfig(
    level=logging.WARNING,  # 减少日志输出
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ComprehensiveTester:
    """综合测试器"""
    
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.results = {}
        
    def test_rl_only(self, tasks: List[Dict], steps: int = 100, run_id: int = 0) -> Dict:
        """测试纯 RL 方法"""
        print(f"\n{'='*70}")
        print(f"测试纯 RL 方法 (运行 {run_id+1}/10)")
        print(f"{'='*70}")
        
        # 创建不使用 LLM 的系统
        system = MaintenanceTaskSystemRLOnly(self.data_dir)
        
        result = system.run_simulation(tasks, steps=steps)
        
        return {
            'method': 'rl_only',
            'run_id': run_id,
            'total_reward': float(result['total_reward']),
            'best_reward': float(result['best_reward']),
            'avg_reward': float(result['total_reward'] / result['steps']),
            'steps': result['steps'],
            'reward_history': [float(r) for r in result['reward_history']],
            'cumulative_reward_history': [float(r) for r in result['cumulative_reward_history']]
        }
    
    def test_hybrid_base(self, tasks: List[Dict], steps: int = 100, run_id: int = 0) -> Optional[Dict]:
        """测试原有混合方法（基线LLM，如果有的话）"""
        print(f"\n{'='*70}")
        print(f"测试原有混合方法 (运行 {run_id+1}/10)")
        print(f"{'='*70}")
        
        try:
            system = MaintenanceTaskSystem(self.data_dir, use_lora_finetuned=False)
            result = system.run_simulation(tasks, steps=steps)
            
            return {
                'method': 'hybrid_base',
                'run_id': run_id,
                'total_reward': float(result['total_reward']),
                'best_reward': float(result['best_reward']),
                'avg_reward': float(result['total_reward'] / result['steps']),
                'steps': result['steps'],
                'reward_history': [float(r) for r in result['reward_history']],
                'cumulative_reward_history': [float(r) for r in result['cumulative_reward_history']]
            }
        except Exception as e:
            print(f"⚠️  基线混合方法测试失败：{str(e)}")
            return None
    
    def test_hybrid_lora(self, tasks: List[Dict], steps: int = 100, run_id: int = 0) -> Dict:
        """测试LoRA微调混合方法"""
        print(f"\n{'='*70}")
        print(f"测试LoRA微调混合方法 (运行 {run_id+1}/10)")
        print(f"{'='*70}")
        
        lora_model_path = os.path.join(
            self.data_dir, '..', 'LLM_GP_Project', 'checkpoints', 
            'contrastive_discriminator', 'best_model'
        )
        
        system = MaintenanceTaskSystem(
            self.data_dir,
            use_lora_finetuned=True,
            lora_model_path=lora_model_path
        )
        
        result = system.run_simulation(tasks, steps=steps)
        
        return {
            'method': 'hybrid_lora',
            'run_id': run_id,
            'total_reward': float(result['total_reward']),
            'best_reward': float(result['best_reward']),
            'avg_reward': float(result['total_reward'] / result['steps']),
            'steps': result['steps'],
            'reward_history': [float(r) for r in result['reward_history']],
            'cumulative_reward_history': [float(r) for r in result['cumulative_reward_history']]
        }
    
    def run_comprehensive_test(self, num_runs: int = 10, steps: int = 100):
        """运行综合测试"""
        print("\n" + "="*70)
        print("           综合对比测试")
        print("="*70)
        
        # 生成任务
        print("\n[1/4] 生成测试任务...")
        system_temp = MaintenanceTaskSystem(self.data_dir)
        tasks = system_temp.generate_tasks(
            n_nodes=15,
            n_lines=30,
            n_switches=20,
            start_date="2025-05-01",
            days_span=30
        )
        print(f"✅ 生成了 {len(tasks)} 个任务")
        
        # 初始化结果存储
        self.results = {
            'rl_only': [],
            'hybrid_base': [],
            'hybrid_lora': []
        }
        
        # 多次运行取平均
        for run_id in range(num_runs):
            print(f"\n{'='*70}")
            print(f"第 {run_id+1}/{num_runs} 轮测试")
            print(f"{'='*70}")
            
            # 测试纯RL
            rl_result = self.test_rl_only(tasks, steps, run_id)
            self.results['rl_only'].append(rl_result)
            
            # 测试LoRA微调混合
            lora_result = self.test_hybrid_lora(tasks, steps, run_id)
            self.results['hybrid_lora'].append(lora_result)
            
            # 测试基线混合（可选）
            # base_result = self.test_hybrid_base(tasks, steps, run_id)
            # if base_result:
            #     self.results['hybrid_base'].append(base_result)
        
        # 统计分析
        self._generate_statistics_report(num_runs)
        
        # 保存结果
        self._save_results()
        
        return self.results
    
    def _generate_statistics_report(self, num_runs: int):
        """生成统计报告"""
        print("\n" + "="*70)
        print("           统计分析报告")
        print("="*70)
        
        # 纯RL统计
        rl_rewards = [r['total_reward'] for r in self.results['rl_only']]
        rl_mean = np.mean(rl_rewards)
        rl_std = np.std(rl_rewards)
        
        # LoRA微调混合统计
        lora_rewards = [r['total_reward'] for r in self.results['hybrid_lora']]
        lora_mean = np.mean(lora_rewards)
        lora_std = np.std(lora_rewards)
        
        # 计算提升
        improvement = lora_mean - rl_mean
        improvement_pct = (improvement / rl_mean) * 100
        
        print(f"\n📊 纯RL方法 ({num_runs}次运行平均):")
        print(f"  总奖励：{rl_mean:.2f} ± {rl_std:.2f}")
        print(f"  平均奖励：{rl_mean/100:.2f} ± {rl_std/100:.2f}")
        
        print(f"\n📊 LoRA微调混合方法 ({num_runs}次运行平均):")
        print(f"  总奖励：{lora_mean:.2f} ± {lora_std:.2f}")
        print(f"  平均奖励：{lora_mean/100:.2f} ± {lora_std/100:.2f}")
        
        print(f"\n🎯 性能提升:")
        print(f"  绝对提升：+{improvement:.2f}")
        print(f"  相对提升：+{improvement_pct:.1f}%")
        print(f"  稳定性：RL标准差={rl_std:.2f}, LoRA标准差={lora_std:.2f}")
        
        # t-test（简化版）
        if num_runs > 1:
            from scipy import stats
            t_stat, p_value = stats.ttest_ind(lora_rewards, rl_rewards)
            print(f"\n📈 统计显著性检验:")
            print(f"  t-statistic: {t_stat:.4f}")
            print(f"  p-value: {p_value:.6f}")
            if p_value < 0.05:
                print(f"  ✅ 提升具有统计显著性 (p < 0.05)")
            else:
                print(f"  ⚠️  提升不具有统计显著性 (p >= 0.05)")
        
        print("\n" + "="*70)
    
    def _save_results(self):
        """保存结果"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_dir = os.path.join(self.data_dir, 'evaluation_results')
        os.makedirs(results_dir, exist_ok=True)
        
        # 保存详细结果
        output_file = os.path.join(results_dir, f'comprehensive_comparison_{timestamp}.json')
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2)
        
        print(f"\n💾 结果已保存至：{output_file}")
        
        # 生成可视化数据（CSV格式）
        csv_file = os.path.join(results_dir, f'comparison_summary_{timestamp}.csv')
        with open(csv_file, 'w', encoding='utf-8') as f:
            f.write("Method,Mean Total Reward,Std Total Reward,Mean Avg Reward,Std Avg Reward,Improvement\n")
            
            rl_rewards = [r['total_reward'] for r in self.results['rl_only']]
            lora_rewards = [r['total_reward'] for r in self.results['hybrid_lora']]
            
            rl_mean = np.mean(rl_rewards)
            rl_std = np.std(rl_rewards)
            lora_mean = np.mean(lora_rewards)
            lora_std = np.std(lora_rewards)
            
            improvement = lora_mean - rl_mean
            improvement_pct = (improvement / rl_mean) * 100
            
            f.write(f"RL Only,{rl_mean:.4f},{rl_std:.4f},{rl_mean/100:.4f},{rl_std/100:.4f},-\n")
            f.write(f"Hybrid LoRA,{lora_mean:.4f},{lora_std:.4f},{lora_mean/100:.4f},{lora_std/100:.4f},+{improvement_pct:.1f}%\n")
        
        print(f"📊 汇总数据已保存至：{csv_file}")


def main():
    """主函数"""
    data_dir = os.path.dirname(os.path.abspath(__file__))
    
    tester = ComprehensiveTester(data_dir)
    
    # 运行综合测试（10次取平均）
    results = tester.run_comprehensive_test(num_runs=10, steps=100)
    
    print("\n" + "="*70)
    print("🎉 综合对比测试完成!")
    print("="*70)


if __name__ == "__main__":
    main()
