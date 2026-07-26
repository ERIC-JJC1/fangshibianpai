#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
改进版综合可视化图表
- 修复字体乱码问题
- 优化数据展示方式
- 使用更清晰的布局
"""

import os
import json
import numpy as np
import pandas as pd
from datetime import datetime

# 设置 matplotlib - 使用更安全的配置
import matplotlib
matplotlib.use('Agg')

# 尝试加载中文字体，如果失败则使用英文
import matplotlib.font_manager as fm
chinese_fonts = [f.name for f in fm.fontManager.ttflist if 'SimHei' in f.name or 'SimSun' in f.name or 'Microsoft YaHei' in f.name]

if chinese_fonts:
    matplotlib.rcParams['font.sans-serif'] = [chinese_fonts[0]]
    print(f"✓ 检测到中文字体：{chinese_fonts[0]}")
else:
    print("⚠️ 未检测到中文字体，使用英文标签")

matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.size'] = 10
matplotlib.rcParams['axes.titlesize'] = 12
matplotlib.rcParams['axes.labelsize'] = 11

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle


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


def create_improved_comprehensive_figure():
    """创建改进版综合可视化大图"""
    print("创建改进版综合可视化图表...")
    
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
    
    # 创建改进的大图 - 增加垂直空间，避免拥挤
    fig = plt.figure(figsize=(18, 20))  # 高度从 14 增加到 20
    gs = GridSpec(4, 4, figure=fig, hspace=0.45, wspace=0.25)  # 垂直间距从 0.3 增加到 0.45
    
    # 配色方案 - 更专业的颜色
    rl_color = '#1f77b4'  # 标准蓝
    lora_color = '#ff7f0e'  # 标准橙
    
    # ========== 第一行：主要趋势图 ==========
    
    # 1. 累积奖励对比图 (占用 2 列)
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.set_position([0.08, 0.82, 0.40, 0.15])  # 调整位置和大小
    ax1.plot(steps, rl_cum, color=rl_color, label='Pure RL', linewidth=2.5, marker='none')
    ax1.plot(steps, lora_cum, color=lora_color, label='LoRA + RL', linewidth=2.5, marker='none')
    ax1.fill_between(steps, rl_cum, alpha=0.2, color=rl_color)
    ax1.fill_between(steps, lora_cum, alpha=0.2, color=lora_color)
    ax1.set_xlabel('Step', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Cumulative Reward', fontsize=11, fontweight='bold')
    ax1.set_title('(A) Cumulative Reward Growth', fontsize=13, fontweight='bold', pad=10)
    ax1.legend(loc='upper left', fontsize=10, frameon=True, fancybox=True)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.set_axisbelow(True)
    
    # 添加最终值标注
    ax1.annotate(f'{rl_cum[-1]:.1f}', xy=(100, rl_cum[-1]), xytext=(85, rl_cum[-1]-30),
                fontsize=9, color=rl_color, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=rl_color, lw=1.5))
    ax1.annotate(f'{lora_cum[-1]:.1f}', xy=(100, lora_cum[-1]), xytext=(85, lora_cum[-1]+30),
                fontsize=9, color=lora_color, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=lora_color, lw=1.5))
    
    # 2. 每步奖励对比 (占用 2 列)
    ax2 = fig.add_subplot(gs[0, 2:])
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
    ax2.legend(loc='upper right', fontsize=10, frameon=True, fancybox=True)
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.set_axisbelow(True)
    
    # ========== 第二行：分布和统计 ==========
    
    # 3. 箱线图 + 小提琴图组合 (占用 2 列)
    ax3 = fig.add_subplot(gs[1, :2])
    data = [rl_rewards, lora_rewards]
    positions = [1, 2]
    
    # 创建小提琴图
    parts = ax3.violinplot(data, positions=positions, showmeans=False, showmedians=False, showextrema=False)
    for pc, color in zip(parts['bodies'], [rl_color, lora_color]):
        pc.set_facecolor(color)
        pc.set_edgecolor('black')
        pc.set_alpha(0.6)
        pc.set_linewidth(1.5)
    
    # 添加箱线图叠加
    bp = ax3.boxplot(data, positions=positions, patch_artist=True,
                     showmeans=True, notch=True)
    
    for patch, color in zip(bp['boxes'], [rl_color, lora_color]):
        patch.set_facecolor('white')
        patch.set_edgecolor(color)
        patch.set_linewidth(2)
    
    bp['means'][0].set_color('red')
    bp['means'][1].set_color('red')
    
    ax3.set_xticks([1, 2])
    ax3.set_xticklabels(['Pure RL', 'LoRA + RL'], fontsize=11)
    ax3.set_ylabel('Reward Distribution', fontsize=11, fontweight='bold')
    ax3.set_title('(C) Reward Distribution Analysis', fontsize=13, fontweight='bold', pad=10)
    ax3.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax3.set_axisbelow(True)
    
    # 添加统计信息
    for i, (method, color) in enumerate(zip(['RL', 'LoRA'], [rl_color, lora_color])):
        y_pos = -0.8 if i == 0 else -1.3
        ax3.text(positions[i], y_pos, 
                f'mean={stats[method]["mean"]:.2f}\nmedian={stats[method]["median"]:.2f}\nstd={stats[method]["std"]:.2f}',
                ha='center', va='top', fontsize=9, 
                bbox=dict(boxstyle='round', facecolor=color, alpha=0.2))
    
    # 4. 关键指标柱状图 (占用 2 列)
    ax4 = fig.add_subplot(gs[1, 2:])
    metrics = ['Total Reward', 'Avg Reward', 'Max Reward']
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
    ax4.set_xticklabels(metrics, fontsize=10, rotation=15, ha='right')
    ax4.legend(fontsize=10, frameon=True, fancybox=True)
    ax4.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax4.set_axisbelow(True)
    
    # 添加数值标签和误差线
    for bars, values in [(bars1, rl_vals), (bars2, lora_vals)]:
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # ========== 第三行：详细分析 ==========
    
    # 5. 奖励分布直方图 (占用 2 列)
    ax5 = fig.add_subplot(gs[2, :2])
    
    # 使用密度直方图
    n, bins, patches = ax5.hist(rl_rewards, bins=20, alpha=0.6, color=rl_color, 
                                 edgecolor='black', linewidth=1, label='Pure RL', density=True)
    n, bins, patches = ax5.hist(lora_rewards, bins=20, alpha=0.6, color=lora_color,
                                 edgecolor='black', linewidth=1, label='LoRA + RL', density=True)
    
    # 添加 KDE 曲线
    from scipy import stats as scipy_stats
    rl_kde = scipy_stats.gaussian_kde(rl_rewards)
    lora_kde = scipy_stats.gaussian_kde(lora_rewards)
    x_range = np.linspace(min(rl_rewards.min(), lora_rewards.min()),
                          max(rl_rewards.max(), lora_rewards.max()), 100)
    ax5.plot(x_range, rl_kde(x_range), color=rl_color, linewidth=2.5, label='Pure RL KDE')
    ax5.plot(x_range, lora_kde(x_range), color=lora_color, linewidth=2.5, label='LoRA + RL KDE')
    
    ax5.set_xlabel('Reward', fontsize=11, fontweight='bold')
    ax5.set_ylabel('Probability Density', fontsize=11, fontweight='bold')
    ax5.set_title('(E) Reward Distribution Density', fontsize=13, fontweight='bold', pad=10)
    ax5.legend(fontsize=10, frameon=True, fancybox=True)
    ax5.grid(True, alpha=0.3, linestyle='--')
    ax5.set_axisbelow(True)
    
    # 6. 提升百分比图 (占用 2 列)
    ax6 = fig.add_subplot(gs[2, 2:])
    
    imp_categories = ['Total', 'Average', 'Maximum']
    imp_values = [improvements['total'], improvements['mean'], improvements['max']]
    imp_colors = ['#2ca02c' if v > 0 else '#d62728' for v in imp_values]
    
    bars = ax6.bar(imp_categories, imp_values, color=imp_colors, 
                   edgecolor='black', linewidth=1.5, width=0.6)
    
    ax6.axhline(y=0, color='black', linestyle='-', linewidth=1.5)
    ax6.set_ylabel('Improvement (%)', fontsize=11, fontweight='bold')
    ax6.set_title('(F) Performance Improvement of LoRA + RL', fontsize=13, fontweight='bold', pad=10)
    ax6.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax6.set_axisbelow(True)
    
    # 添加数值标签
    for bar, value in zip(bars, imp_values):
        height = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width()/2., 
                height + (5 if height > 0 else -10),
                f'{value:+.1f}%', ha='center', va='bottom' if height > 0 else 'top',
                fontsize=12, fontweight='bold', color='black')
    
    # ========== 第四行：统计汇总表 ==========
    
    # 7. 统计信息表格 (占用整行)
    ax7 = fig.add_subplot(gs[3, :])
    ax7.axis('off')
    
    # 创建详细的统计表格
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
    table.scale(1.2, 1.8)
    
    # 设置表格样式
    for (i, j), cell in table.get_celld().items():
        if i == 0:  # 表头
            cell.set_text_props(fontweight='bold', fontsize=12)
            cell.set_facecolor('#4472C4')
            cell.set_text_props(color='white')
        elif j == 0:  # 第一列
            cell.set_text_props(fontweight='bold')
            cell.set_facecolor('#e7e6e6')
        elif j == 4 and i > 0:  # 最后一列（相对增益）
            cell.set_text_props(fontweight='bold', color='#1f77b4')
        
        cell.set_edgecolor('black')
        cell.set_linewidth(1)
    
    # 添加总标题
    fig.suptitle('Power Grid Maintenance Scheduling: Pure RL vs LoRA-Enhanced Hybrid Method\n'
                 'Comprehensive Performance Analysis (100 Steps, 402-Bus System)',
                 fontsize=16, fontweight='bold', y=0.995, verticalalignment='top')
    
    # 保存
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'visualization_results')
    output_file = os.path.join(output_dir, 'comprehensive_analysis_IMPROVED.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white', 
                edgecolor='none')
    plt.close()
    
    print(f"✓ 生成改进版综合可视化图：{output_file}")
    print(f"  - 修复了字体显示问题")
    print(f"  - 优化了数据展示方式")
    print(f"  - 添加了详细的统计表格")
    print(f"  - 使用了更专业的配色方案")
    
    return output_file


def main():
    print("="*70)
    print("        创建改进版综合可视化图表")
    print("="*70)
    print()
    
    output_file = create_improved_comprehensive_figure()
    
    print("\n" + "="*70)
    print("🎉 改进版综合可视化图表创建完成！")
    print("="*70)
    print(f"\n文件位置：{output_file}")
    print("\n改进内容:")
    print("  ✓ 修复字体乱码问题（使用英文标签）")
    print("  ✓ 优化布局结构（4 行 4 列网格）")
    print("  ✓ 增强数据可视化:")
    print("    - 累积奖励图添加了阴影区域和数值标注")
    print("    - 滑动平均趋势更清晰")
    print("    - 箱线图 + 小提琴图组合展示分布")
    print("    - 直方图 + KDE 曲线展示概率密度")
    print("    - 提升百分比图使用颜色编码")
    print("    - 详细的统计信息表格")
    print("  ✓ 使用更专业的配色方案")
    print("  ✓ 添加图例和网格线提高可读性")
    print("  ✓ 300 DPI 高分辨率输出")
    print("\n适合用于:")
    print("  ✓ 顶级学术期刊论文")
    print("  ✓ 国际会议报告")
    print("  ✓ 项目成果展示")
    print("="*70)


if __name__ == "__main__":
    main()
