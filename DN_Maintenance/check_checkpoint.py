
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查样本生成进度
"""

import pickle
import os
from datetime import datetime

checkpoint_dir = "/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance/llm_training_samples"

# 查找所有检查点文件
checkpoint_files = []
for f in os.listdir(checkpoint_dir):
    if f.startswith("checkpoint_") and f.endswith(".pkl"):
        checkpoint_files.append(f)

checkpoint_files.sort(key=lambda x: int(x.split("_")[1].split(".")[0]))

print("=" * 80)
print("样本生成进度检查")
print("=" * 80)

if not checkpoint_files:
    print("未找到检查点文件")
    exit()

print(f"\n找到 {len(checkpoint_files)} 个检查点文件")
print(f"最新检查点: {checkpoint_files[-1]}")

# 加载最新检查点
latest_checkpoint = os.path.join(checkpoint_dir, checkpoint_files[-1])
with open(latest_checkpoint, 'rb') as f:
    data = pickle.load(f)

samples = data.get('samples', [])
llm_samples = data.get('llm_samples', [])

print(f"\n已生成样本数: {len(samples)}")
print(f"已生成LLM样本数: {len(llm_samples)}")

if samples:
    print(f"\n第一个样本奖励: {samples[0].get('reward', 'N/A'):.4f}")
    print(f"最后一个样本奖励: {samples[-1].get('reward', 'N/A'):.4f}")
    
    rewards = [s.get('reward', 0) for s in samples]
    import numpy as np
    print(f"\n奖励统计:")
    print(f"  平均奖励: {np.mean(rewards):.4f}")
    print(f"  最小奖励: {np.min(rewards):.4f}")
    print(f"  最大奖励: {np.max(rewards):.4f}")
    print(f"  奖励中位数: {np.median(rewards):.4f}")

if llm_samples:
    print(f"\n【样本示例】")
    print("-" * 80)
    print("Prompt (前500字符):")
    print(llm_samples[0]['prompt'][:500])
    print("-" * 80)
    print(f"样本ID: {llm_samples[0].get('sample_id', 'N/A')}")
    print(f"奖励: {llm_samples[0].get('reward', 'N/A'):.4f}")

# 检查文件时间
file_time = os.path.getmtime(latest_checkpoint)
file_datetime = datetime.fromtimestamp(file_time)
print(f"\n检查点更新时间: {file_datetime}")

# 预估剩余时间
current_count = len(samples)
target_count = 10000

if current_count > 0:
    # 获取第一个检查点时间
    first_checkpoint = os.path.join(checkpoint_dir, checkpoint_files[0])
    first_time = os.path.getmtime(first_checkpoint)
    elapsed_hours = (file_time - first_time) / 3600
    
    first_count = int(checkpoint_files[0].split("_")[1].split(".")[0])
    samples_per_hour = (current_count - first_count) / elapsed_hours if elapsed_hours > 0 else 0
    
    if samples_per_hour > 0:
        remaining_samples = target_count - current_count
        remaining_hours = remaining_samples / samples_per_hour
        
        print(f"\n【进度预估】")
        print(f"  已生成: {current_count}/{target_count} ({current_count/target_count*100:.2f}%)")
        print(f"  生成速度: {samples_per_hour:.1f} 样本/小时")
        print(f"  已用时间: {elapsed_hours:.1f} 小时")
        print(f"  剩余样本: {remaining_samples}")
        print(f"  预估剩余时间: {remaining_hours:.1f} 小时")
        print(f"  预计完成: {remaining_hours/24:.1f} 天")

print("\n" + "=" * 80)

