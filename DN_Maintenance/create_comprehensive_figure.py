#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
创建一个综合可视化图表，将所有重要信息整合到一张大图中
适合用于学术展示和论文
"""

import os
import json
import numpy as np
import pandas as pd
from datetime import datetime

# 设置 matplotlib
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


def load_latest_results():
    """加载最新的结果"""
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'evaluation_results')
    
    rl_files = sorted([f for f in os.listdir(results_dir) if f.startswith('rl_only_results_') and f.endswith('.json')])
    lora_files = sorted([f for f in os.listdir(results_dir) if f.startswith('hybrid_lora_results_') and f.endswith('.json')])
    
    with open(os.path.join(results_dir, rl_files[-1]), 'r') as f:
        rl = json.load(f)
    with open(os.path.join(results_dir, lora_files[-1]), 'r') as f:
        lora = json.load(f)
    
    return rl, lora


def create_comprehensive_figure():
    """创建综合可视化大图"""
    print("创建综合可视化图表...")
    
    rl, lora = load_latest_results()
    
    # 提取数据
    rl_rewards = np.array(rl['reward_history'])
    lora_rewards = np.array(lora['reward_history'])
    rl_cum = np.array(rl['cumulative_reward_history'])
    lora_cum = np.array(lora['cumulative_reward_history'])
    steps = np.arange(1, 101)
    
    # 创建大图
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)
    
    # 配色方案
    rl_color = '#2E86AB'  # 蓝色
    lora_color = '#A23B72'  # 紫红色
    
    # 1. 奖励对比折线图 (左上)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(steps, rl_rewards, color=rl_color, label='RL', alpha=0.7, linewidth=1.5)
    ax1.plot(steps, lora_rewards, color=lora_color, label='LoRA+RL', alpha=0.7, linewidth=1.5)
    ax1.set_xlabel('Step', fontsize=10)
    ax1.set_ylabel('Reward', fontsize=10)
    ax1.set_title('(a) Per-Step Reward', fontsize=11, fontweight='bold')
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # 2. 累积奖励图 (中上)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(steps, rl_cum, color=rl_color, label='RL', linewidth=2)
    ax2.plot(steps, lora_cum, color=lora_color, label='LoRA+RL', linewidth=2)
    ax2.set_xlabel('Step', fontsize=10)
    ax2.set_ylabel('Cumulative Reward', fontsize=10)
    ax2.set_title('(b) Cumulative Reward', fontsize=11, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    # 3. 箱线图 (右上)
    ax3 = fig.add_subplot(gs[0, 2])
    data = [rl_rewards, lora_rewards]
    bp = ax3.boxplot(data, labels=['RL', 'LoRA+RL'], patch_artist=True)
    colors = [rl_color, lora_color]
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)
    ax3.set_ylabel('Reward Distribution', fontsize=10)
    ax3.set_title('(c) Distribution', fontsize=11, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. 柱状图对比 (左中)
    ax4 = fig.add_subplot(gs[1, 0])
    metrics = ['Total\nReward', 'Average\nReward', 'Best\nReward']
    rl_vals = [rl['total_reward'], rl['avg_reward'], rl['best_reward']]
    lora_vals = [lora['total_reward'], lora['avg_reward'], lora['best_reward']]
    
    x = np.arange(len(metrics))
    width = 0.35
    bars1 = ax4.bar(x - width/2, rl_vals, width, label='RL', color=rl_color, edgecolor='black')
    bars2 = ax4.bar(x + width/2, lora_vals, width, label='LoRA+RL', color=lora_color, edgecolor='black')
    ax4.set_ylabel('Reward Value', fontsize=10)
    ax4.set_title('(d) Key Metrics', fontsize=11, fontweight='bold')
    ax4.set_xticks(x)
    ax4.set_xticklabels(metrics, fontsize=9)
    ax4.legend(fontsize=9)
    ax4.grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}', ha='center', va='bottom', fontsize=8)
    
    # 5. 直方图 (中中)
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.hist(rl_rewards, bins=15, alpha=0.6, color=rl_color, edgecolor='black', label='RL', density=True)
    ax5.hist(lora_rewards, bins=15, alpha=0.6, color=lora_color, edgecolor='black', label='LoRA+RL', density=True)
    ax5.set_xlabel('Reward', fontsize=10)
    ax5.set_ylabel('Density', fontsize=10)
    ax5.set_title('(e) Reward Distribution', fontsize=11, fontweight='bold')
    ax5.legend(fontsize=9)
    ax5.grid(True, alpha=0.3)
    
    # 6. 提升百分比 (右中)
    ax6 = fig.add_subplot(gs[1, 2])
    improvements = {
        'Total': ((lora['total_reward'] - rl['total_reward']) / rl['total_reward']) * 100,
        'Average': ((lora['avg_reward'] - rl['avg_reward']) / rl['avg_reward']) * 100,
        'Best': ((lora['best_reward'] - rl['best_reward']) / rl['best_reward']) * 100
    }
    
    colors_improve = ['green' if v > 0 else 'red' for v in improvements.values()]
    bars = ax6.bar(list(improvements.keys()), list(improvements.values()), 
                   color=colors_improve, edgecolor='black')
    ax6.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax6.set_ylabel('Improvement (%)', fontsize=10)
    ax6.set_title('(f) Improvement', fontsize=11, fontweight='bold')
    ax6.grid(True, alpha=0.3, axis='y')
    
    for bar, value in zip(bars, improvements.values()):
        height = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width()/2., height,
                f'{value:+.1f}%', ha='center', va='bottom' if height > 0 else 'top', 
                fontsize=9, fontweight='bold')
    
    # 7. 滑动平均 (左下，占两列)
    ax7 = fig.add_subplot(gs[2, :2])
    window = 10
    rl_ma = pd.Series(rl_rewards).rolling(window=window).mean().dropna()
    lora_ma = pd.Series(lora_rewards).rolling(window=window).mean().dropna()
    ma_steps = np.arange(window, 101)
    
    ax7.plot(ma_steps, rl_ma, color=rl_color, label=f'RL (MA-{window})', linewidth=2)
    ax7.plot(ma_steps, lora_ma, color=lora_color, label=f'LoRA+RL (MA-{window})', linewidth=2)
    ax7.set_xlabel('Step', fontsize=10)
    ax7.set_ylabel(f'{window}-Step Moving Average', fontsize=10)
    ax7.set_title('(g) Moving Average Trend', fontsize=11, fontweight='bold')
    ax7.legend(fontsize=9)
    ax7.grid(True, alpha=0.3)
    
    # 8. 统计信息表格 (右下)
    ax8 = fig.add_subplot(gs[2, 2])
    ax8.axis('off')
    
    stats_text = f"""
    Statistical Summary
    
    RL Method:
    • Total: {rl['total_reward']:.2f}
    • Average: {rl['avg_reward']:.2f}
    • Std: {np.std(rl_rewards):.4f}
    • Min: {np.min(rl_rewards):.2f}
    • Max: {np.max(rl_rewards):.2f}
    
    LoRA+RL Method:
    • Total: {lora['total_reward']:.2f}
    • Average: {lora['avg_reward']:.2f}
    • Std: {np.std(lora_rewards):.4f}
    • Min: {np.min(lora_rewards):.2f}
    • Max: {np.max(lora_rewards):.2f}
    
    Key Improvements:
    ✓ Total: +{((lora['total_reward']/rl['total_reward'])-1)*100:.1f}%
    ✓ Average: +{((lora['avg_reward']/rl['avg_reward'])-1)*100:.1f}%
    ✓ Best: +{((lora['best_reward']/rl['best_reward'])-1)*100:.1f}%
    """
    
    ax8.text(0.1, 0.9, stats_text, transform=ax8.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 总标题
    fig.suptitle('Power Grid Maintenance Task Scheduling: RL vs LoRA-Enhanced Hybrid Method', 
                 fontsize=14, fontweight='bold', y=0.995)
    
    # 保存
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'visualization_results')
    output_file = os.path.join(output_dir, 'comprehensive_analysis.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"✓ 生成综合可视化图：{output_file}")
    return output_file


def main():
    print("="*70)
    print("        创建综合可视化图表")
    print("="*70)
    
    output_file = create_comprehensive_figure()
    
    print("\n" + "="*70)
    print("🎉 综合可视化图表创建完成！")
    print("="*70)
    print(f"\n文件位置：{output_file}")
    print("\n这个综合图表包含:")
    print("  (a) 每步奖励对比")
    print("  (b) 累积奖励趋势")
    print("  (c) 奖励分布箱线图")
    print("  (d) 关键指标柱状图")
    print("  (e) 奖励分布直方图")
    print("  (f) 提升百分比")
    print("  (g) 滑动平均趋势")
    print("  (h) 统计信息汇总")
    print("\n适合用于:")
    print("  ✓ 学术报告展示")
    print("  ✓ 论文插图")
    print("  ✓ 项目汇报")
    print("="*70)


if __name__ == "__main__":
    main()
