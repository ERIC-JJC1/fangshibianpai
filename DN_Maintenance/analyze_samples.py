#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析当前微调样本的详细信息
"""

import os
import json
import pickle
import numpy as np
from collections import Counter

def main():
    data_dir = os.path.dirname(os.path.abspath(__file__))
    samples_file = os.path.join(data_dir, "llm_training_samples", "samples_llm_20260316_021958.jsonl")
    raw_samples_file = os.path.join(data_dir, "llm_training_samples", "samples_raw_20260316_021958.pkl")
    
    print("=" * 80)
    print("              微调样本详细分析")
    print("=" * 80)
    
    # 1. 加载JSONL样本
    print("\n[1/4] 加载JSONL样本...")
    llm_samples = []
    with open(samples_file, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                sample = json.loads(line.strip())
                llm_samples.append(sample)
            except:
                pass
    print(f"  加载了 {len(llm_samples)} 个JSONL样本")
    
    # 2. 加载原始样本
    print("\n[2/4] 加载原始样本...")
    with open(raw_samples_file, 'rb') as f:
        raw_samples = pickle.load(f)
    print(f"  加载了 {len(raw_samples)} 个原始样本")
    
    # 3. 分析任务数量分布
    print("\n[3/4] 分析任务数量分布...")
    task_counts = []
    rewards = []
    feeder_counts = []
    priority_counts = []
    duration_counts = []
    
    for sample in raw_samples:
        tasks = sample.get('tasks', [])
        reward = sample.get('reward', 0)
        
        task_counts.append(len(tasks))
        rewards.append(reward)
        
        for task in tasks:
            feeder_counts.append(task.get('feeder_id', 0))
            priority_counts.append(task.get('priority', 2))
            duration_counts.append(task.get('duration_h', 4))
    
    print(f"\n任务数量统计:")
    print(f"  最小任务数: {min(task_counts)}")
    print(f"  最大任务数: {max(task_counts)}")
    print(f"  平均任务数: {np.mean(task_counts):.1f}")
    
    print(f"\n奖励统计:")
    print(f"  平均奖励: {np.mean(rewards):.4f}")
    print(f"  奖励标准差: {np.std(rewards):.4f}")
    print(f"  最小奖励: {min(rewards):.4f}")
    print(f"  最大奖励: {max(rewards):.4f}")
    
    print(f"\n馈线分布:")
    feeder_counter = Counter(feeder_counts)
    for feeder_id, count in sorted(feeder_counter.items()):
        print(f"  馈线 {feeder_id}: {count} 次")
    
    print(f"\n优先级分布:")
    priority_counter = Counter(priority_counts)
    for priority, count in sorted(priority_counter.items()):
        print(f"  优先级 {priority}: {count} 次")
    
    print(f"\n持续时间分布:")
    duration_counter = Counter(duration_counts)
    for duration, count in sorted(duration_counter.items()):
        print(f"  持续时间 {duration}h: {count} 次")
    
    # 4. 高质量样本分析
    print("\n[4/4] 高质量样本分析...")
    high_quality_threshold = 5.8
    high_quality_samples = [s for s in raw_samples if s.get('reward', 0) >= high_quality_threshold]
    
    print(f"\n高质量样本 (奖励 ≥ {high_quality_threshold}):")
    print(f"  数量: {len(high_quality_samples)} ({len(high_quality_samples)/len(raw_samples)*100:.1f}%)")
    
    if high_quality_samples:
        hq_rewards = [s.get('reward', 0) for s in high_quality_samples]
        print(f"  平均奖励: {np.mean(hq_rewards):.4f}")
    
    print("\n" + "=" * 80)
    print("分析完成!")
    print("=" * 80)
    
    print("\n💡 建议改进方向:")
    print("1. 添加更多中文样本（当前全部是英文）")
    print("2. 添加负荷信息到prompt中")
    print("3. 添加新能源出力信息到prompt中")
    print("4. 可以添加思维链提示（Chain-of-Thought）")
    print("5. 可以增加边缘案例样本")
    print("=" * 80)

if __name__ == "__main__":
    main()
