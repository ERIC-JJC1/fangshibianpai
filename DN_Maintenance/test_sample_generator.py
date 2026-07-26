#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试样本生成系统
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sample_generator import SampleGenerator


def test_single_sample():
    """测试生成单个样本"""
    print("=" * 70)
    print("测试生成单个样本")
    print("=" * 70)
    
    generator = SampleGenerator()
    
    print("\n正在生成单个样本（使用贪心算法）...")
    sample = generator.generate_sample(num_tasks=10, solver_type='greedy')
    
    print(f"\n✅ 样本生成成功!")
    print(f"  样本ID: {sample['scenario_id']}")
    print(f"  任务数量: {len(sample['tasks'])}")
    print(f"  奖励: {sample['reward']:.4f}")
    print(f"  求解器: {sample['solver_type']}")
    
    print(f"\n指标:")
    for key, value in sample['metrics'].items():
        print(f"  {key}: {value}")
    
    print("\n正在格式化LLM微调样本...")
    llm_sample = generator.format_for_llm(sample)
    
    print(f"\n✅ LLM样本格式化成功!")
    print(f"\nPrompt 预览:")
    print(llm_sample['prompt'][:500] + "..." if len(llm_sample['prompt']) > 500 else llm_sample['prompt'])
    
    print(f"\nCompletion 预览:")
    print(llm_sample['completion'][:300] + "..." if len(llm_sample['completion']) > 300 else llm_sample['completion'])
    
    return sample, llm_sample


def test_small_batch():
    """测试生成小批量样本"""
    print("\n" + "=" * 70)
    print("测试生成小批量样本 (5个)")
    print("=" * 70)
    
    generator = SampleGenerator()
    
    samples, llm_samples = generator.generate_batch(
        num_samples=5,
        num_tasks_per_sample=15,
        solver_type='greedy'
    )
    
    print(f"\n✅ 批量生成完成!")
    print(f"  生成样本数: {len(samples)}")
    
    if samples:
        rewards = [s['reward'] for s in samples]
        print(f"  平均奖励: {sum(rewards)/len(rewards):.4f}")
        print(f"  奖励范围: [{min(rewards):.4f}, {max(rewards):.4f}]")


def main():
    """主测试函数"""
    print("\n" + "=" * 70)
    print("           样本生成系统测试")
    print("=" * 70)
    
    try:
        test_single_sample()
        test_small_batch()
        
        print("\n" + "=" * 70)
        print("✅ 所有测试通过!")
        print("=" * 70)
        
    except Exception as e:
        print(f"\n❌ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
