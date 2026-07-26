#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
改进版综合可视化图表 - 优化垂直空间
解决拥挤问题，增加图表间距
"""

import os
import json
import numpy as np
import pandas as pd
from datetime import datetime

# 设置 matplotlib
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['font.size'] = 10
matplotlib.rcParams['axes.titlesize'] = 12
matplotlib.rcParams['axes.labelsize'] = 11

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


def create_spaced_comprehensive_figure():
    """创建垂直空间更充足的综合可视化大图"""
    print("创建优化版综合可视化图表（增加垂直空间）...")
    
    rl, lora = load_latest_results()
    
    # 提取数据
    rl_rewards = np.array(rl['reward_history'])
    lora_rewards = np.array(lora['reward_history'])
    rl_cum = np.array(rl['cumulative_reward_history'])
    lora_cum = np.array(lora['cumulative_reward_history'])
    steps = np.arange(1, 101)
    
    # 计算统计信息
    stats = {
        'RL': {
            'total': rl['total_reward'],
            'mean': rl['avg_reward'],
            'std': np.std(rl_rewards),
            'max': rl['best_reward'],
            'median': np.median(rl_rewards)
        },
        'LoRA': {
            'total': lora['total_reward'],
            'mean': lora['avg_reward'],
            'std': np.std(lora_rewards),
            'max': lora['best_reward'],
            'median': np.median(lora_rewards)
        }
    }
    
    # 计算提升百分比
    improvements = {
        'total': ((lora['total_reward'] - rl['total_reward']) / rl['total_reward']) * 100,
        'mean': ((lora['avg_reward'] - rl['avg_reward']) / rl['avg_reward']) * 100,
        'max': ((lora['best_reward'] - rl['best_reward']) / rl['best_reward']) * 100
    }
    
    # 创建优化版大图 - 显著增加垂直空间
    fig = plt.figure(figsize=(16, 22))  # 更瘦高的比例
    
    # 使用 GridSpec 并设置充足的间距
    gs = GridSpec(5, 2, figure=fig, 
                  height_ratios=[1.2, 1.2, 1.2, 1.2, 0.8],  # 前 4 行等高，最后一行稍矮
                  hspace=0.35,  # 垂直间距 35%
                  wspace=0.3)   # 水平间距 30%
    
    # 配色方案
    rl_color = '#1f77b4'  # 标准蓝
    lora_color = '#ff7f0e'  # 标准橙
    
    # ========== 第一行：累积奖励趋势 ==========
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(steps, rl_cum, color=rl_color, label='Pure RL', linewidth=2.5)
    ax1.plot(steps, lora_cum, color=lora_color, label='LoRA + RL', linewidth=2.5)
    ax1.fill_between(steps, rl_cum, alpha=0.2, color=rl_color)
    ax1.fill_between(steps, lora_cum, alpha=0.2, color=lora_color)
    ax1.set_xlabel('Step', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Cumulative Reward', fontsize=11, fontweight='bold')
    ax1.set_title('(A) Cumulative Reward Growth', fontsize=13, fontweight='bold', pad=10)
    ax1.legend(loc='upper left', fontsize=10)
    ax1.grid(True, alpha=0.3, linestyle='--')
    
    # 添加最终值标注
    ax1.annotate(f'{rl_cum[-1]:.1f}', xy=(100, rl_cum[-1]), xytext=(85, rl_cum[-1]-30),
                fontsize=9, color=rl_color, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=rl_color, lw=1.5))
    ax1.annotate(f'{lora_cum[-1]:.1f}', xy=(100, lora_cum[-1]), xytext=(85, lora_cum[-1]+30),
                fontsize=9, color=lora_color, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=lora_color, lw=1.5))
    
    # ========== 第二行：每步奖励趋势 ==========
    ax2 = fig.add_subplot(gs[1, 0])
    window = 5
    rl_ma = pd.Series(rl_rewards).rolling(window=window).mean().dropna()
    lora_ma = pd.Series(lora_rewards).rolling(window=window).mean().dropna()
    ma_steps = np.arange(window, 101)
    
    ax2.plot(ma_steps, rl_ma, color=rl_color, label=f'Pure RL (MA-{window})', linewidth=2, alpha=0.8)
    ax2.plot(ma_steps, lora_ma, color=lora_color, label=f'LoRA + RL (MA-{window})', linewidth=2, alpha=0.8)
    ax2.fill_between(ma_steps, rl_ma, alpha=0.3, color=rl_color)
    ax2.fill_between(ma_steps, lora_ma, alpha=0.3, color=lora_color)
    ax2.set_xlabel('Step', fontsize=11, fontweight='bold')
    ax2.set_ylabel(f'{window}-Step Moving Average', fontsize=11, fontweight='bold')
    ax2.set_title('(B) Per-Step Reward Trend', fontsize=13, fontweight='bold', pad=10)
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(True, alpha=0.3, linestyle='--')
    
    # ========== 第三行：奖励分布箱线图 ==========
    ax3 = fig.add_subplot(gs[2, 0])
    data = [rl_rewards, lora_rewards]
    positions = [1, 2]
    
    bp = ax3.boxplot(data, positions=positions, patch_artist=True,
                     showmeans=True, notch=True)
    
    for patch, color in zip(bp['boxes'], [rl_color, lora_color]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
        patch.set_edgecolor('black')
    
    bp['means'][0].set_color('white')
    bp['means'][1].set_color('white')
    bp['means'][0].set_marker('D')
    bp['means'][1].set_marker('D')
    bp['means'][0].set_markersize(8)
    bp['means'][1].set_markersize(8)
    
    ax3.set_xticks([1, 2])
    ax3.set_xticklabels(['Pure RL', 'LoRA + RL'], fontsize=11)
    ax3.set_ylabel('Reward Distribution', fontsize=11, fontweight='bold')
    ax3.set_title('(C) Reward Distribution', fontsize=13, fontweight='bold', pad=10)
    ax3.grid(True, alpha=0.3, linestyle='--', axis='y')
    
    # ========== 第四行：关键指标柱状图 ==========
    ax4 = fig.add_subplot(gs[3, 0])
    metrics = ['Total\nReward', 'Average\nReward', 'Maximum\nReward']
    rl_vals = [stats['RL']['total'], stats['RL']['mean'], stats['RL']['max']]
    lora_vals = [stats['LoRA']['total'], stats['LoRA']['mean'], stats['LoRA']['max']]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    bars1 = ax4.bar(x - width/2, rl_vals, width, label='Pure RL', 
                    color=rl_color, edgecolor='black', linewidth=1.5)
    bars2 = ax4.bar(x + width/2, lora_vals, width, label='LoRA + RL',
                    color=lora_color, edgecolor='black', linewidth=1.5)
    
    ax4.set_ylabel('Reward Value', fontsize=11, fontweight='bold')
    ax4.set_title('(D) Key Performance Metrics', fontsize=13, fontweight='bold', pad=10)
    ax4.set_xticks(x)
    ax4.set_xticklabels(metrics, fontsize=10)
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3, linestyle='--', axis='y')
    
    # 添加数值标签
    for bars, values in [(bars1, rl_vals), (bars2, lora_vals)]:
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # ========== 右侧：提升百分比和统计 ==========
    
    # 提升百分比图 (占用右侧上半部分)
    ax5 = fig.add_subplot(gs[0:2, 1])
    imp_categories = ['Total\nReward', 'Average\nReward', 'Maximum\nReward', 'Median']
    imp_values = [
        improvements['total'],
        improvements['mean'],
        improvements['max'],
        ((stats['LoRA']['median']/stats['RL']['median'])-1)*100
    ]
    imp_colors = ['#2ca02c' if v > 0 else '#d62728' for v in imp_values]
    
    bars = ax5.bar(imp_categories, imp_values, color=imp_colors, 
                   edgecolor='black', linewidth=1.5, width=0.6)
    
    ax5.axhline(y=0, color='black', linestyle='-', linewidth=1.5)
    ax5.set_ylabel('Improvement (%)', fontsize=11, fontweight='bold')
    ax5.set_title('(E) Performance Improvement', fontsize=13, fontweight='bold', pad=10)
    ax5.grid(True, alpha=0.3, linestyle='--', axis='y')
    
    # 添加数值标签
    for bar, value in zip(bars, imp_values):
        height = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width()/2., 
                height + (3 if height > 0 else -8),
                f'{value:+.1f}%', ha='center', va='bottom' if height > 0 else 'top',
                fontsize=11, fontweight='bold')
    
    # 奖励分布直方图 (右侧中间)
    ax6 = fig.add_subplot(gs[2:4, 1])
    n, bins, patches = ax6.hist(rl_rewards, bins=15, alpha=0.6, color=rl_color, 
                                 edgecolor='black', linewidth=1, label='Pure RL', density=True)
    n, bins, patches = ax6.hist(lora_rewards, bins=15, alpha=0.6, color=lora_color,
                                 edgecolor='black', linewidth=1, label='LoRA + RL', density=True)
    
    # 添加 KDE 曲线
    from scipy import stats as scipy_stats
    rl_kde = scipy_stats.gaussian_kde(rl_rewards)
    lora_kde = scipy_stats.gaussian_kde(lora_rewards)
    x_range = np.linspace(min(rl_rewards.min(), lora_rewards.min()),
                          max(rl_rewards.max(), lora_rewards.max()), 100)
    ax6.plot(x_range, rl_kde(x_range), color=rl_color, linewidth=2.5, label='Pure RL KDE')
    ax6.plot(x_range, lora_kde(x_range), color=lora_color, linewidth=2.5, label='LoRA + RL KDE')
    
    ax6.set_xlabel('Reward', fontsize=11, fontweight='bold')
    ax6.set_ylabel('Probability Density', fontsize=11, fontweight='bold')
    ax6.set_title('(F) Reward Distribution Density', fontsize=13, fontweight='bold', pad=10)
    ax6.legend(fontsize=10)
    ax6.grid(True, alpha=0.3, linestyle='--')
    
    # ========== 底部：统计信息表格 ==========
    ax7 = fig.add_subplot(gs[4, :])
    ax7.axis('off')
    
    # 创建统计表格
    table_data = [
        ['Metric', 'Pure RL', 'LoRA + RL', 'Improvement', 'Relative Gain'],
        ['Total Reward', f'{stats["RL"]["total"]:.2f}', f'{stats["LoRA"]["total"]:.2f}', 
         f'+{improvements["total"]:.1f}%', f'{lora["total_reward"]/rl["total_reward"]:.2f}x'],
        ['Average Reward', f'{stats["RL"]["mean"]:.2f}', f'{stats["LoRA"]["mean"]:.2f}',
         f'+{improvements["mean"]:.1f}%', f'{lora["avg_reward"]/rl["avg_reward"]:.2f}x'],
        ['Best Reward', f'{stats["RL"]["max"]:.2f}', f'{stats["LoRA"]["max"]:.2f}',
         f'+{improvements["max"]:.1f}%', f'{lora["best_reward"]/rl["best_reward"]:.2f}x'],
        ['Median', f'{stats["RL"]["median"]:.2f}', f'{stats["LoRA"]["median"]:.2f}',
         f'+{((stats["LoRA"]["median"]/stats["RL"]["median"])-1)*100:.1f}%', 
         f'{stats["LoRA"]["median"]/stats["RL"]["median"]:.2f}x'],
        ['Std Deviation', f'{stats["RL"]["std"]:.4f}', f'{stats["LoRA"]["std"]:.4f}',
         f'{((stats["LoRA"]["std"]/stats["RL"]["std"])-1)*100:+.1f}%', '-'],
    ]
    
    table = ax7.table(cellText=table_data[1:],
                      colLabels=table_data[0],
                      loc='center',
                      cellLoc='center',
                      colColours=['#f0f0f0'] * 5,
                      bbox=[0.05, 0.1, 0.9, 0.8])
    
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 2.0)  # 增加表格高度
    
    # 设置表格样式
    for (i, j), cell in table.get_celld().items():
        if i == 0:  # 表头
            cell.set_text_props(fontweight='bold', fontsize=12)
            cell.set_facecolor('#4472C4')
            cell.set_text_props(color='white')
        elif j == 0:  # 第一列
            cell.set_text_props(fontweight='bold')
            cell.set_facecolor('#e7e6e6')
        elif j == 4 and i > 0:  # 最后一列
            cell.set_text_props(fontweight='bold', color='#1f77b4')
        
        cell.set_edgecolor('black')
        cell.set_linewidth(1)
    
    # 添加总标题
    fig.suptitle('Power Grid Maintenance Scheduling: Pure RL vs LoRA-Enhanced Hybrid Method\n'
                 'Comprehensive Performance Analysis (100 Steps, 402-Bus System)',
                 fontsize=16, fontweight='bold', y=0.995, verticalalignment='top')
    
    # 保存
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'visualization_results')
    output_file = os.path.join(output_dir, 'comprehensive_analysis_SPACED.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white', 
                edgecolor='none')
    plt.close()
    
    print(f"✓ 生成优化版综合可视化图：{output_file}")
    print(f"  - 增加了垂直空间（22 英寸高度）")
    print(f"  - 增大了子图间距（35%）")
    print(f"  - 优化了布局（5 行 2 列）")
    print(f"  - 避免了重叠问题")
    
    return output_file


def main():
    print("="*70)
    print("        创建优化版综合可视化图表（增加垂直空间）")
    print("="*70)
    print()
    
    output_file = create_spaced_comprehensive_figure()
    
    print("\n" + "="*70)
    print("🎉 优化版综合可视化图表创建完成！")
    print("="*70)
    print(f"\n文件位置：{output_file}")
    print("\n优化内容:")
    print("  ✓ 增加垂直空间（18x22 英寸，更瘦高）")
    print("  ✓ 增大子图间距（35% 垂直间距）")
    print("  ✓ 优化布局结构（5 行 2 列，更清晰）")
    print("  ✓ 避免元素重叠")
    print("  ✓ 表格高度增加")
    print("  ✓ 所有标签和标题有充足空间")
    print("\n适合用于:")
    print("  ✓ 学术期刊论文（无重叠问题）")
    print("  ✓ 会议海报展示")
    print("  ✓ 项目汇报")
    print("="*70)


if __name__ == "__main__":
    main()
