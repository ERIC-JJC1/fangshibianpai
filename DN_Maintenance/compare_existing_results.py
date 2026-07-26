#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
比较已有的结果（纯RL和原有混合方法）
并说明如何运行LoRA微调混合方法
"""

import os
import json
import glob

def find_results(results_dir, prefix):
    """找到所有相关结果文件"""
    pattern = os.path.join(results_dir, f"{prefix}*.json")
    files = glob.glob(pattern)
    files.sort(reverse=True)
    return files

def load_latest_result(results_dir, prefix):
    """加载最新的结果"""
    files = find_results(results_dir, prefix)
    if not files:
        return None
    with open(files[0], 'r', encoding='utf-8') as f:
        return json.load(f), files[0]

def main():
    print("=" * 80)
    print("                    📊 三种方法结果比较")
    print("=" * 80)
    
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'evaluation_results')
    
    if not os.path.exists(results_dir):
        print(f"❌ 结果目录不存在: {results_dir}")
        return
    
    # 加载结果
    print("\n" + "=" * 80)
    print("📂 加载已有的结果...")
    print("=" * 80)
    
    rl_data = load_latest_result(results_dir, 'rl_only_results')
    hybrid_old_data = load_latest_result(results_dir, 'hybrid_results')
    hybrid_lora_data = load_latest_result(results_dir, 'hybrid_lora_results')
    
    results = {}
    if rl_data is not None:
        rl_result, rl_file = rl_data
        results['纯RL方法'] = (rl_result, rl_file)
    if hybrid_old_data is not None:
        hybrid_old_result, hybrid_old_file = hybrid_old_data
        results['原有混合方法'] = (hybrid_old_result, hybrid_old_file)
    if hybrid_lora_data is not None:
        hybrid_lora_result, hybrid_lora_file = hybrid_lora_data
        results['LoRA微调混合方法'] = (hybrid_lora_result, hybrid_lora_file)
    
    if not results:
        print("❌ 没有找到结果文件")
        return
    
    # 打印文件位置
    print("\n📁 结果文件位置:")
    for method, (data, filepath) in results.items():
        print(f"  {method}: {filepath}")
    
    # 打印比较表格
    print("\n" + "=" * 80)
    print("📊 性能指标比较:")
    print("=" * 80)
    
    headers = ['指标', '纯RL方法', '原有混合方法', 'LoRA微调混合方法']
    metrics = [
        ('总奖励', 'total_reward', True),
        ('平均奖励', 'avg_reward', True),
        ('最佳奖励', 'best_reward', True),
        ('步数', 'steps', False)
    ]
    
    # 计算列宽
    col_widths = [15, 20, 20, 20]
    
    # 打印表头
    header_line = "".join(f"{h:<{w}}" for h, w in zip(headers, col_widths))
    print(header_line)
    print("-" * sum(col_widths))
    
    # 打印数据
    for metric_name, metric_key, is_float in metrics:
        line = f"{metric_name:<{col_widths[0]}}"
        for i, method in enumerate(['纯RL方法', '原有混合方法', 'LoRA微调混合方法']):
            if method in results:
                data, _ = results[method]
                if metric_key in data:
                    val = data[metric_key]
                    if is_float:
                        line += f"{val:<{col_widths[i+1]}.2f}"
                    else:
                        line += f"{val:<{col_widths[i+1]}}"
                else:
                    line += f"{'-':<{col_widths[i+1]}}"
            else:
                line += f"{'-':<{col_widths[i+1]}}"
        print(line)
    
    print("-" * sum(col_widths))
    
    # 找出最佳方法
    print("\n" + "=" * 80)
    print("🏆 最佳方法:")
    print("=" * 80)
    
    best_method = None
    best_reward = -float('inf')
    
    for method, (data, _) in results.items():
        if data and 'total_reward' in data:
            if data['total_reward'] > best_reward:
                best_reward = data['total_reward']
                best_method = method
    
    if best_method:
        print(f"🎉 {best_method}")
        print(f"   总奖励: {best_reward:.2f}")
    
    # 奖励历史分析
    print("\n" + "=" * 80)
    print("📈 奖励历史分析:")
    print("=" * 80)
    
    for method, (data, _) in results.items():
        if data and 'reward_history' in data:
            rewards = data['reward_history']
            print(f"\n{method}:")
            print(f"  奖励范围: [{min(rewards):.2f}, {max(rewards):.2f}]")
    
    print("\n" + "=" * 80)
    print("🔧 如何运行LoRA微调混合方法测试:")
    print("=" * 80)
    print("\n当前遇到系统级问题: GLIBCXX_3.4.29 not found")
    print("\n解决方案1: 使用之前成功运行过的Python环境")
    print("  查看历史终端记录，找到之前成功运行时的Python路径")
    print("\n解决方案2: 升级系统libstdc++（需要管理员权限）")
    print("  sudo apt-get update && sudo apt-get install libstdc++6")
    print("\n解决方案3: 使用conda创建新环境（指定glibc兼容版本）")
    print("  conda create -n dn_new python=3.10")
    print("  conda activate dn_new")
    print("  pip install torch transformers peft pandas numpy scikit-learn tqdm")
    print("\n解决方案4: 使用已有结果进行比较")
    print("  我们已经有纯RL和原有混合方法的结果了！")
    print("  LoRA微调模型已训练好，可以在环境问题解决后测试")
    print("\n" + "=" * 80)
    print("✅ LoRA微调模型已就绪:")
    print("=" * 80)
    print("\n模型位置: LLM_GP_Project/checkpoints/contrastive_discriminator/best_model/")
    print("训练结果: Val Loss = 0.0636 (训练成功!)")
    print("\n等环境问题解决后，运行:")
    print("  python test_comparison_hybrid_lora.py")
    print("\n" + "=" * 80)

if __name__ == "__main__":
    main()
