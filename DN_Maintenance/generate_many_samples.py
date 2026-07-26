#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量生成大量微调样本
使用贪心算法以提高效率
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sample_generator import SampleGenerator


def main():
    """主函数"""
    
    print("=" * 70)
    print("       大规模样本生成（贪心算法）")
    print("=" * 70)
    
    generator = SampleGenerator()
    
    num_samples = 100
    num_tasks_per_sample = 20
    
    print(f"\n配置:")
    print(f"  样本数量: {num_samples}")
    print(f"  每个样本任务数: {num_tasks_per_sample}")
    print(f"  求解器类型: greedy (快速)")
    
    samples, llm_samples = generator.generate_batch(
        num_samples=num_samples,
        num_tasks_per_sample=num_tasks_per_sample,
        solver_type='greedy'
    )


if __name__ == "__main__":
    main()
