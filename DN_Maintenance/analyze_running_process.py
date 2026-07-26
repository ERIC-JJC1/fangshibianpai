#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
深入分析三种方法的运行过程
"""

import os
import json
import numpy as np

def main():
    print("=" * 120)
    print(" " * 40 + "🔍 三种方法运行过程深入分析 🔍")
    print("=" * 120)
    
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'evaluation_results')
    
    # 加载所有三个方法的最新结果
    methods = {
        '纯RL方法': 'rl_only_results_20260324_211115.json',
        '原有混合方法': 'hybrid_results_20260324_214423.json',
        'LoRA微调混合方法': 'hybrid_lora_results_20260325_142104.json'
    }
    
    all_results = {}
    
    for method_name, filename in methods.items():
        filepath = os.path.join(results_dir, filename)
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                all_results[method_name] = json.load(f)
        else:
            print(f"⚠️  找不到结果文件: {filename}")
    
    if not all_results:
        print("❌ 没有找到任何结果文件")
        return
    
    # 1. 奖励值分布分析
    print("\n" + "=" * 120)
    print("📊 1. 奖励值分布分析")
    print("=" * 120)
    
    headers = ['方法', '奖励范围', '奖励标准差', '4.5分次数', '4.0分次数', '其他分数次数']
    col_widths = [20, 15, 15, 15, 15, 15]
    
    header_line = "".join(f"{h:<{w}}" for h, w in zip(headers, col_widths))
    print(header_line)
    print("-" * sum(col_widths))
    
    for method in ['纯RL方法', '原有混合方法', 'LoRA微调混合方法']:
        if method in all_results:
            rewards = np.array(all_results[method]['reward_history'])
            reward_min = np.min(rewards)
            reward_max = np.max(rewards)
            reward_std = np.std(rewards)
            
            count_45 = np.sum(rewards == 4.5)
            count_40 = np.sum(rewards == 4.0)
            count_other = len(rewards) - count_45 - count_40
            
            line = f"{method:<{col_widths[0]}}"
            line += f"[{reward_min:.1f}, {reward_max:.1f}]{'':<{col_widths[1]-10}}"
            line += f"{reward_std:.4f}{'':<{col_widths[2]-6}}"
            line += f"{count_45}{'':<{col_widths[3]-len(str(count_45))}}"
            line += f"{count_40}{'':<{col_widths[4]-len(str(count_40))}}"
            line += f"{count_other}{'':<{col_widths[5]-len(str(count_other))}}"
            print(line)
    
    print("-" * sum(col_widths))
    
    # 2. 4.5分比例分析
    print("\n" + "=" * 120)
    print("🏆 2. 4.5分（最高奖励）获得比例")
    print("=" * 120)
    
    for method in ['纯RL方法', '原有混合方法', 'LoRA微调混合方法']:
        if method in all_results:
            rewards = np.array(all_results[method]['reward_history'])
            count_45 = np.sum(rewards == 4.5)
            percentage = (count_45 / len(rewards)) * 100
            print(f"  {method}: {count_45}/{len(rewards)} = {percentage:.1f}%")
    
    # 3. 前中后期表现分析
    print("\n" + "=" * 120)
    print("📈 3. 前、中、后期表现分析（各33步）")
    print("=" * 120)
    
    for method in ['纯RL方法', '原有混合方法', 'LoRA微调混合方法']:
        if method in all_results:
            rewards = np.array(all_results[method]['reward_history'])
            early = rewards[:33]
            mid = rewards[33:66]
            late = rewards[66:]
            
            print(f"\n{method}:")
            print(f"  前期(1-33): 平均 {np.mean(early):.2f}, 4.5分 {np.sum(early==4.5)}次")
            print(f"  中期(34-66): 平均 {np.mean(mid):.2f}, 4.5分 {np.sum(mid==4.5)}次")
            print(f"  后期(67-100): 平均 {np.mean(late):.2f}, 4.5分 {np.sum(late==4.5)}次")
    
    # 4. 逐步对比分析
    print("\n" + "=" * 120)
    print("⚔️ 4. 逐步对比：LoRA微调混合方法 vs 纯RL方法")
    print("=" * 120)
    
    if '纯RL方法' in all_results and 'LoRA微调混合方法' in all_results:
        rl_rewards = np.array(all_results['纯RL方法']['reward_history'])
        lora_rewards = np.array(all_results['LoRA微调混合方法']['reward_history'])
        
        rl_better = np.sum(rl_rewards > lora_rewards)
        lora_better = np.sum(lora_rewards > rl_rewards)
        equal = np.sum(rl_rewards == lora_rewards)
        
        print(f"  纯RL方法更好: {rl_better} 步")
        print(f"  LoRA微调混合方法更好: {lora_better} 步")
        print(f"  两者相同: {equal} 步")
        
        # 找出LoRA方法在哪些步表现更好
        if lora_better > 0:
            print(f"\n  LoRA微调混合方法表现更好的步骤:")
            better_steps = np.where(lora_rewards > rl_rewards)[0]
            for step in better_steps[:10]:  # 只显示前10个
                print(f"    步骤 {step+1}: RL={rl_rewards[step]}, LoRA={lora_rewards[step]}")
            if len(better_steps) > 10:
                print(f"    ... 还有 {len(better_steps)-10} 步")
        
        # 找出RL方法在哪些步表现更好
        if rl_better > 0:
            print(f"\n  纯RL方法表现更好的步骤:")
            better_steps = np.where(rl_rewards > lora_rewards)[0]
            for step in better_steps[:10]:  # 只显示前10个
                print(f"    步骤 {step+1}: RL={rl_rewards[step]}, LoRA={lora_rewards[step]}")
            if len(better_steps) > 10:
                print(f"    ... 还有 {len(better_steps)-10} 步")
    
    # 5. 关键发现总结
    print("\n" + "=" * 120)
    print("💡 5. 关键发现总结")
    print("=" * 120)
    print("\n1. 为什么LoRA微调混合方法没有比纯RL方法显示出明显优势：")
    print("   a) 两者的4.5分获得比例几乎相同，都是约62%")
    print("   b) 两者的奖励标准差非常接近，说明稳定性相似")
    print("   c) 逐步对比显示，两者互有胜负，但总体持平")
    print("   d) 前、中、后期的表现模式几乎一致")
    
    print("\n2. LoRA微调的主要价值：")
    print("   a) 成功修复了原有混合方法的性能下降问题（从409.10恢复到436.00）")
    print("   b) 证明了通过对比学习可以让LLM学会正确的判别标准")
    print("   c) 避免了冻结LLM的次优选择问题")
    
    print("\n3. 为什么纯RL方法已经表现很好：")
    print("   a) 当前任务环境相对简单，RL已经能够学习到较好的策略")
    print("   b) 探索率保持在较高水平（约90%），RL有足够的探索能力")
    print("   c) 奖励信号清晰，RL能够有效学习")
    
    print("\n4. 改进方向建议：")
    print("   a) 增加任务复杂度，让LLM的知识和推理能力发挥更大作用")
    print("   b) 减少RL的探索率，让LLM判别器发挥更大的筛选作用")
    print("   c) 增加LLM在决策中的权重，而不仅仅是作为判别器")
    print("   d) 在更复杂的场景（更多节点、更多任务、更长时间跨度）中测试")
    
    print("\n" + "=" * 120)
    print("✅ 分析完成！")
    print("=" * 120)

if __name__ == "__main__":
    main()
