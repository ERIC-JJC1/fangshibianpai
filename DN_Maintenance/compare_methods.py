#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
比较纯RL方法和混合方法(RL+LLM)的性能
"""

import json
import os
from datetime import datetime

def load_results(file_path):
    """加载结果文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def compare_methods():
    """比较两种方法"""
    print("=" * 70)
    print("纯RL方法 vs 混合方法(RL+LLM) 性能比较")
    print("=" * 70)
    
    # 找到最新的结果文件
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'evaluation_results')
    
    rl_files = [f for f in os.listdir(results_dir) if f.startswith('rl_only_results_') and f.endswith('.json')]
    hybrid_files = [f for f in os.listdir(results_dir) if f.startswith('hybrid_results_') and f.endswith('.json')]
    
    if not rl_files or not hybrid_files:
        print("❌ 找不到结果文件!")
        return
    
    # 取最新的文件
    rl_file = sorted(rl_files)[-1]
    hybrid_file = sorted(hybrid_files)[-1]
    
    rl_path = os.path.join(results_dir, rl_file)
    hybrid_path = os.path.join(results_dir, hybrid_file)
    
    rl_data = load_results(rl_path)
    hybrid_data = load_results(hybrid_path)
    
    # 打印比较表
    print("\n📊 性能指标比较:")
    print("-" * 70)
    print(f"{'指标':<25} {'纯RL方法':<20} {'混合方法(RL+LLM)':<20} {'差异':<10}")
    print("-" * 70)
    
    metrics = [
        ('总奖励', 'total_reward', ''),
        ('平均奖励', 'avg_reward', ''),
        ('最佳奖励', 'best_reward', ''),
        ('步数', 'steps', ''),
    ]
    
    for name, key, unit in metrics:
        rl_val = rl_data[key]
        hybrid_val = hybrid_data[key]
        diff = rl_val - hybrid_val
        diff_pct = (diff / rl_val * 100) if rl_val != 0 else 0
        
        if isinstance(rl_val, float):
            rl_str = f"{rl_val:.2f}"
            hybrid_str = f"{hybrid_val:.2f}"
            diff_str = f"{diff:+.2f} ({diff_pct:+.1f}%)"
        else:
            rl_str = str(rl_val)
            hybrid_str = str(hybrid_val)
            diff_str = f"{diff:+d}"
        
        print(f"{name:<25} {rl_str:<20} {hybrid_str:<20} {diff_str:<10}")
    
    print("-" * 70)
    
    # 分析奖励历史
    print("\n📈 奖励历史分析:")
    print("-" * 70)
    
    rl_rewards = rl_data['reward_history']
    hybrid_rewards = hybrid_data['reward_history']
    
    # 计算统计信息
    import numpy as np
    rl_std = np.std(rl_rewards)
    hybrid_std = np.std(hybrid_rewards)
    
    rl_max = max(rl_rewards)
    hybrid_max = max(hybrid_rewards)
    
    rl_min = min(rl_rewards)
    hybrid_min = min(hybrid_rewards)
    
    print(f"纯RL方法:")
    print(f"  - 奖励范围: [{rl_min:.2f}, {rl_max:.2f}]")
    print(f"  - 奖励标准差: {rl_std:.4f}")
    
    print(f"\n混合方法:")
    print(f"  - 奖励范围: [{hybrid_min:.2f}, {hybrid_max:.2f}]")
    print(f"  - 奖励标准差: {hybrid_std:.4f}")
    
    # 比较结论
    print("\n" + "=" * 70)
    print("📝 比较结论:")
    print("=" * 70)
    
    if rl_data['total_reward'] > hybrid_data['total_reward']:
        print(f"✅ 纯RL方法表现更好，总奖励高出 {(rl_data['total_reward'] - hybrid_data['total_reward']):.2f}")
    elif hybrid_data['total_reward'] > rl_data['total_reward']:
        print(f"✅ 混合方法(RL+LLM)表现更好，总奖励高出 {(hybrid_data['total_reward'] - rl_data['total_reward']):.2f}")
    else:
        print("🤝 两种方法表现相当")
    
    if rl_std < hybrid_std:
        print(f"✅ 纯RL方法更稳定，奖励标准差更低 ({rl_std:.4f} < {hybrid_std:.4f})")
    elif hybrid_std < rl_std:
        print(f"✅ 混合方法更稳定，奖励标准差更低 ({hybrid_std:.4f} < {rl_std:.4f})")
    else:
        print("🤝 两种方法稳定性相当")
    
    print("\n" + "=" * 70)
    print(f"结果文件:")
    print(f"  - 纯RL: {rl_path}")
    print(f"  - 混合方法: {hybrid_path}")
    print("=" * 70)
    
    # 保存比较结果
    comparison_result = {
        'timestamp': datetime.now().strftime("%Y%m%d_%H%M%S"),
        'rl_only': rl_data,
        'hybrid': hybrid_data,
        'comparison': {
            'total_reward_diff': rl_data['total_reward'] - hybrid_data['total_reward'],
            'avg_reward_diff': rl_data['avg_reward'] - hybrid_data['avg_reward'],
            'best_reward_diff': rl_data['best_reward'] - hybrid_data['best_reward'],
            'rl_std': float(rl_std),
            'hybrid_std': float(hybrid_std)
        }
    }
    
    comparison_file = os.path.join(results_dir, f'comparison_results_{comparison_result["timestamp"]}.json')
    with open(comparison_file, 'w', encoding='utf-8') as f:
        json.dump(comparison_result, f, ensure_ascii=False, indent=2)
    
    print(f"\n比较结果已保存至: {comparison_file}")

if __name__ == "__main__":
    compare_methods()
