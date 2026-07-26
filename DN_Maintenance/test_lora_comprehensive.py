#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import os
import pandas as pd
import random

# 添加路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'LLM_GP_Project'))

from contrastive_discriminator_service import ContrastiveDiscriminatorService

print("=" * 80)
print("全面测试 LoRA 微调模型的识别能力")
print("=" * 80)

# 1. 加载模型
print("\n🚀 步骤 1: 加载模型...")
model_path = "../LLM_GP_Project/checkpoints/contrastive_discriminator/best_model"

try:
    service = ContrastiveDiscriminatorService(model_path)
except Exception as e:
    print(f"❌ 模型加载失败: {str(e)}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 2. 加载训练数据
print("\n📊 步骤 2: 加载训练数据...")
data_path = "../dataset_multitask_v4.csv"
try:
    df = pd.read_csv(data_path)
    print(f"   成功加载 {len(df)} 个样本")
except Exception as e:
    print(f"❌ 数据加载失败: {str(e)}")
    sys.exit(1)

# 分离成功和失败样本
success_df = df[df['converged'] == 1].reset_index(drop=True)
fail_df = df[df['converged'] == 0].reset_index(drop=True)

print(f"\n   成功样本: {len(success_df)} 个")
print(f"   失败样本: {len(fail_df)} 个")

# 3. 测试样本选择
print("\n🎯 步骤 3: 选择测试样本...")
num_test_each = 20  # 各选20个测试

# 随机选择样本
random.seed(42)
success_test_indices = random.sample(range(len(success_df)), min(num_test_each, len(success_df)))
fail_test_indices = random.sample(range(len(fail_df)), min(num_test_each, len(fail_df)))

success_test_samples = success_df.iloc[success_test_indices]
fail_test_samples = fail_df.iloc[fail_test_indices]

print(f"\n   测试成功样本: {len(success_test_samples)} 个")
print(f"   测试失败样本: {len(fail_test_samples)} 个")

# 4. 开始预测
print("\n🔍 步骤 4: 开始预测测试...")
print("-" * 80)

results = []
correct_converged = 0
total_converged = 0

print("\n📋 测试成功样本（应该被预测为收敛）:")
print("-" * 80)
for i, (_, row) in enumerate(success_test_samples.iterrows()):
    prompt = row['prompt']
    true_converged = bool(row['converged'])
    true_voltage = row['min_voltage']
    
    try:
        score, converged_prob, voltage = service.predict_single(prompt)
        pred_converged = converged_prob > 0.5
        
        is_correct = pred_converged == true_converged
        if is_correct:
            correct_converged += 1
        total_converged += 1
        
        results.append({
            'type': 'success',
            'prompt': prompt,
            'true_converged': true_converged,
            'pred_converged': pred_converged,
            'converged_prob': converged_prob,
            'true_voltage': true_voltage,
            'pred_voltage': voltage,
            'score': score,
            'correct': is_correct
        })
        
        status = "✅" if is_correct else "❌"
        print(f"{status} 样本 {i+1}:")
        print(f"    Prompt: {prompt[:80]}...")
        print(f"    真实: Converged={true_converged}, Voltage={true_voltage:.4f}")
        print(f"    预测: Converged={pred_converged} ({converged_prob:.4f}), Voltage={voltage:.4f}, Score={score:.4f}")
        
    except Exception as e:
        print(f"❌ 样本 {i+1} 预测失败: {str(e)}")

print("\n" + "=" * 80)
print("\n📋 测试失败样本（应该被预测为不收敛）:")
print("-" * 80)
for i, (_, row) in enumerate(fail_test_samples.iterrows()):
    prompt = row['prompt']
    true_converged = bool(row['converged'])
    true_voltage = row['min_voltage']
    
    try:
        score, converged_prob, voltage = service.predict_single(prompt)
        pred_converged = converged_prob > 0.5
        
        is_correct = pred_converged == true_converged
        if is_correct:
            correct_converged += 1
        total_converged += 1
        
        results.append({
            'type': 'fail',
            'prompt': prompt,
            'true_converged': true_converged,
            'pred_converged': pred_converged,
            'converged_prob': converged_prob,
            'true_voltage': true_voltage,
            'pred_voltage': voltage,
            'score': score,
            'correct': is_correct
        })
        
        status = "✅" if is_correct else "❌"
        print(f"{status} 样本 {i+1}:")
        print(f"    Prompt: {prompt[:80]}...")
        print(f"    真实: Converged={true_converged}, Voltage={true_voltage:.4f}")
        print(f"    预测: Converged={pred_converged} ({converged_prob:.4f}), Voltage={voltage:.4f}, Score={score:.4f}")
        
    except Exception as e:
        print(f"❌ 样本 {i+1} 预测失败: {str(e)}")

# 5. 统计结果
print("\n" + "=" * 80)
print("📊 测试结果统计")
print("=" * 80)

accuracy = correct_converged / total_converged if total_converged > 0 else 0

print(f"\n总测试样本数: {total_converged}")
print(f"收敛性预测正确数: {correct_converged}")
print(f"收敛性预测准确率: {accuracy * 100:.2f}%")

# 分别统计成功和失败样本的准确率
success_results = [r for r in results if r['type'] == 'success']
fail_results = [r for r in results if r['type'] == 'fail']

success_correct = sum(1 for r in success_results if r['correct'])
fail_correct = sum(1 for r in fail_results if r['correct'])

print(f"\n成功样本测试数: {len(success_results)}")
print(f"成功样本正确率: {success_correct / len(success_results) * 100:.2f}%" if success_results else "N/A")

print(f"\n失败样本测试数: {len(fail_results)}")
print(f"失败样本正确率: {fail_correct / len(fail_results) * 100:.2f}%" if fail_results else "N/A")

# 分析评分分布
success_scores = [r['score'] for r in success_results]
fail_scores = [r['score'] for r in fail_results]

if success_scores:
    print(f"\n成功样本评分 - 均值: {sum(success_scores)/len(success_scores):.4f}, 范围: [{min(success_scores):.4f}, {max(success_scores):.4f}]")
if fail_scores:
    print(f"失败样本评分 - 均值: {sum(fail_scores)/len(fail_scores):.4f}, 范围: [{min(fail_scores):.4f}, {max(fail_scores):.4f}]")

print("\n" + "=" * 80)
print("测试完成！")
print("=" * 80)
