#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
调试样本生成
"""

import os
import sys
import pickle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sample_generator import SampleGenerator


def debug_sample():
    """调试生成单个样本"""
    print("=" * 70)
    print("调试样本生成")
    print("=" * 70)
    
    generator = SampleGenerator()
    
    print("\n正在生成单个样本（使用贪心算法）...")
    sample = generator.generate_sample(num_tasks=5, solver_type='greedy')
    
    print(f"\n✅ 样本生成成功!")
    print(f"  样本ID: {sample['scenario_id']}")
    print(f"  任务数量: {len(sample['tasks'])}")
    print(f"  奖励: {sample['reward']:.4f}")
    
    print(f"\n=== 任务详情 ===")
    for task in sample['tasks']:
        print(f"  T{task['task_id']}: region_id={task.get('region_id', 'N/A')}, {task['desc']}")
    
    print(f"\n=== 最优动作 ===")
    for agent_id, agent_actions in enumerate(sample['optimal_actions']):
        print(f"  Agent {agent_id}: {len(agent_actions)} actions")
        for i, action in enumerate(agent_actions):
            print(f"    Action {i}: start={action[0]}, duration={action[1]}, transfer={action[2]}")
    
    print(f"\n正在格式化LLM样本...")
    llm_sample = generator.format_for_llm(sample)
    
    print(f"\n=== LLM样本 ===")
    print(f"Prompt: {llm_sample['prompt'][:300]}...")
    print(f"Completion: {llm_sample['completion']}")
    
    return sample, llm_sample


if __name__ == "__main__":
    debug_sample()
