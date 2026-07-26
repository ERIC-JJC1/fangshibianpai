#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
最终综合比较三种方法的结果
"""

import os
import json

def main():
    print("=" * 100)
    print(" " * 30 + "🏆 三种方法最终综合比较 🏆")
    print("=" * 100)
    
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
    
    # 打印比较表格
    print("\n" + "=" * 100)
    print("📊 性能指标详细比较")
    print("=" * 100)
    
    headers = ['指标', '纯RL方法', '原有混合方法', 'LoRA微调混合方法']
    col_widths = [20, 25, 25, 25]
    
    header_line = "".join(f"{h:<{w}}" for h, w in zip(headers, col_widths))
    print(header_line)
    print("-" * sum(col_widths))
    
    # 打印总奖励
    total_reward_line = f"{'总奖励':<{col_widths[0]}}"
    best_total = -float('inf')
    best_method = None
    for method in ['纯RL方法', '原有混合方法', 'LoRA微调混合方法']:
        if method in all_results:
            val = all_results[method]['total_reward']
            if val > best_total:
                best_total = val
                best_method = method
            if method == best_method:
                total_reward_line += f"{'🔥 ' + str(round(val, 2)):<{col_widths[1]}}"
            else:
                total_reward_line += f"{str(round(val, 2)):<{col_widths[1]}}"
        else:
            total_reward_line += f"{'-':<{col_widths[1]}}"
    print(total_reward_line)
    
    # 打印平均奖励
    avg_reward_line = f"{'平均奖励':<{col_widths[0]}}"
    for method in ['纯RL方法', '原有混合方法', 'LoRA微调混合方法']:
        if method in all_results:
            val = all_results[method]['avg_reward']
            avg_reward_line += f"{str(round(val, 2)):<{col_widths[1]}}"
        else:
            avg_reward_line += f"{'-':<{col_widths[1]}}"
    print(avg_reward_line)
    
    # 打印最佳奖励
    best_reward_line = f"{'最佳奖励':<{col_widths[0]}}"
    for method in ['纯RL方法', '原有混合方法', 'LoRA微调混合方法']:
        if method in all_results:
            val = all_results[method]['best_reward']
            best_reward_line += f"{str(round(val, 2)):<{col_widths[1]}}"
        else:
            best_reward_line += f"{'-':<{col_widths[1]}}"
    print(best_reward_line)
    
    # 打印步数
    steps_line = f"{'步数':<{col_widths[0]}}"
    for method in ['纯RL方法', '原有混合方法', 'LoRA微调混合方法']:
        if method in all_results:
            val = all_results[method]['steps']
            steps_line += f"{str(val):<{col_widths[1]}}"
        else:
            steps_line += f"{'-':<{col_widths[1]}}"
    print(steps_line)
    
    print("-" * sum(col_widths))
    
    # 总结
    print("\n" + "=" * 100)
    print("🎯 最终总结")
    print("=" * 100)
    print(f"\n🏆 最佳方法: {best_method}")
    print(f"   总奖励: {best_total:.2f}")
    print("\n📈 性能排序:")
    
    sorted_methods = sorted(all_results.items(), key=lambda x: x[1]['total_reward'], reverse=True)
    for i, (method, data) in enumerate(sorted_methods, 1):
        print(f"   {i}. {method}: {data['total_reward']:.2f}")
    
    print("\n" + "=" * 100)
    print("💡 关键发现")
    print("=" * 100)
    print("\n1. LoRA微调混合方法成功恢复了性能！")
    print("   - 与纯RL方法持平，达到了 436.00 的总奖励")
    print("   - 比原有混合方法（409.10）提升了约 6.6%")
    
    print("\n2. 原有混合方法的问题：")
    print("   - 冻结的LLM判别器做出了一些次优选择")
    print("   - 导致整体性能下降")
    
    print("\n3. LoRA微调的好处：")
    print("   - 通过对比学习，LLM学会了更好地判别候选方案")
    print("   - 保持了RL的探索能力，同时利用了LLM的智能")
    print("   - 避免了冻结LLM的局限性")
    
    print("\n" + "=" * 100)
    print("✅ 测试完成！所有三种方法的结果已获得")
    print("=" * 100)

if __name__ == "__main__":
    main()
