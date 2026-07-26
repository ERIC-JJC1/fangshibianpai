#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试100个样本的生成和质量
"""

import os
import sys
import time
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sample_generator import SampleGenerator


def test_sample_quality(samples, llm_samples):
    """测试样本质量"""
    print("\n" + "=" * 70)
    print("                     样本质量评估")
    print("=" * 70)
    
    rewards = [s['reward'] for s in samples]
    
    print(f"\n📊 质量统计:")
    print(f"  样本总数: {len(samples)}")
    print(f"  平均奖励: {np.mean(rewards):.4f}")
    print(f"  奖励标准差: {np.std(rewards):.4f}")
    print(f"  最小奖励: {np.min(rewards):.4f}")
    print(f"  最大奖励: {np.max(rewards):.4f}")
    print(f"  奖励中位数: {np.median(rewards):.4f}")
    
    q25 = np.percentile(rewards, 25)
    q75 = np.percentile(rewards, 75)
    print(f"  25%分位数: {q25:.4f}")
    print(f"  75%分位数: {q75:.4f}")
    
    high_quality_threshold = np.percentile(rewards, 75)
    high_quality_count = sum(1 for r in rewards if r >= high_quality_threshold)
    print(f"\n🎯 高质量样本 (Top 25%):")
    print(f"  阈值: {high_quality_threshold:.4f}")
    print(f"  数量: {high_quality_count}")
    print(f"  占比: {high_quality_count/len(rewards)*100:.1f}%")
    
    excellent_threshold = np.percentile(rewards, 90)
    excellent_count = sum(1 for r in rewards if r >= excellent_threshold)
    print(f"\n⭐ 优秀样本 (Top 10%):")
    print(f"  阈值: {excellent_threshold:.4f}")
    print(f"  数量: {excellent_count}")
    print(f"  占比: {excellent_count/len(rewards)*100:.1f}%")
    
    print(f"\n📝 LLM微调样本格式检查:")
    valid_count = 0
    for llm_sample in llm_samples:
        if llm_sample.get('prompt') and llm_sample.get('completion'):
            valid_count += 1
    print(f"  有效样本: {valid_count}/{len(llm_samples)}")
    
    print("\n" + "=" * 70)
    
    return {
        'avg_reward': float(np.mean(rewards)),
        'std_reward': float(np.std(rewards)),
        'min_reward': float(np.min(rewards)),
        'max_reward': float(np.max(rewards)),
        'high_quality_threshold': float(high_quality_threshold),
        'excellent_threshold': float(excellent_threshold)
    }


def main():
    """主函数"""
    
    print("=" * 70)
    print("       100个样本测试（优化后的贪心算法）")
    print("=" * 70)
    
    generator = SampleGenerator()
    
    num_samples = 100
    num_tasks_per_sample = 20
    
    print(f"\n🚀 配置:")
    print(f"  样本数量: {num_samples}")
    print(f"  每个样本任务数: {num_tasks_per_sample}")
    print(f"  求解器类型: greedy (优化后，快速+高质量)")
    
    start_time = time.time()
    
    samples, llm_samples = generator.generate_batch(
        num_samples=num_samples,
        num_tasks_per_sample=num_tasks_per_sample,
        solver_type='greedy'
    )
    
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    print(f"\n⏱️  总耗时: {elapsed_time:.2f}秒 ({elapsed_time/60:.2f}分钟)")
    print(f"   平均每个样本: {elapsed_time/num_samples:.4f}秒")
    print(f"   预计10000个样本需要: {elapsed_time/num_samples*10000/60:.1f}分钟")
    
    quality_stats = test_sample_quality(samples, llm_samples)
    
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    quality_file = os.path.join(generator.samples_dir, f'quality_report_100samples_{timestamp}.json')
    with open(quality_file, 'w', encoding='utf-8') as f:
        json.dump(quality_stats, f, ensure_ascii=False, indent=2)
    print(f"\n📄 质量报告已保存到: {quality_file}")
    
    print(f"\n✅ 如果100个样本的质量令人满意，可以运行 'python generate_10k_samples.py' 来生成10000个样本！")
    
    return samples, llm_samples, quality_stats


if __name__ == "__main__":
    main()
