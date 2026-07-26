
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_results():
    results_dir = Path('/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance/evaluation_results')
    
    rl_only = json.load(open(results_dir / 'rl_only_results_20260326_022556.json', 'r'))
    hybrid = json.load(open(results_dir / 'hybrid_results_20260326_034213.json', 'r'))
    hybrid_lora = json.load(open(results_dir / 'hybrid_lora_results_20260326_050947.json', 'r'))
    
    return {
        '纯RL方法': rl_only,
        '原有混合方法': hybrid,
        'LoRA微调混合方法': hybrid_lora
    }

def analyze_statistics(results):
    print("=" * 80)
    print("402节点复杂场景 - 三种方法结果分析")
    print("=" * 80)
    print()
    
    methods = list(results.keys())
    
    print("{:<20} {:<15} {:<15} {:<15} {:<15}".format(
        "方法", "总奖励", "平均奖励", "最佳奖励", "奖励标准差"))
    print("-" * 80)
    
    stats = {}
    for name, data in results.items():
        rewards = np.array(data['reward_history'])
        stats[name] = {
            'total': data['total_reward'],
            'avg': data['avg_reward'],
            'best': data['best_reward'],
            'std': np.std(rewards),
            'min': np.min(rewards),
            'max': np.max(rewards),
            'positive_rate': np.sum(rewards > 0) / len(rewards),
            'rewards': rewards
        }
        
        print("{:<20} {:<15.2f} {:<15.2f} {:<15.2f} {:<15.2f}".format(
            name, stats[name]['total'], stats[name]['avg'], 
            stats[name]['best'], stats[name]['std']))
    
    print()
    print("=" * 80)
    print("详细统计信息")
    print("=" * 80)
    
    for name, s in stats.items():
        print(f"\n{name}:")
        print(f"  总奖励: {s['total']:.2f}")
        print(f"  平均奖励: {s['avg']:.2f}")
        print(f"  最佳奖励: {s['best']:.2f}")
        print(f"  最差奖励: {s['min']:.2f}")
        print(f"  奖励标准差: {s['std']:.2f}")
        print(f"  正奖励比例: {s['positive_rate']*100:.1f}%")
        
        rewards = s['rewards']
        print(f"  奖励分布:")
        ranges = [(0, 2), (2, 4), (4, 6), (6, 8)]
        for low, high in ranges:
            count = np.sum((rewards >= low) & (rewards < high))
            print(f"    [{low}, {high}): {count}次 ({count/len(rewards)*100:.1f}%)")
    
    print()
    print("=" * 80)
    print("对比分析")
    print("=" * 80)
    
    rl_stats = stats['纯RL方法']
    hybrid_stats = stats['原有混合方法']
    lora_stats = stats['LoRA微调混合方法']
    
    print(f"\n纯RL vs 原有混合:")
    print(f"  总奖励差异: {rl_stats['total'] - hybrid_stats['total']:.2f} "
          f"({(rl_stats['total']/hybrid_stats['total']-1)*100:+.1f}%)")
    print(f"  平均奖励差异: {rl_stats['avg'] - hybrid_stats['avg']:.2f}")
    
    print(f"\n纯RL vs LoRA微调混合:")
    print(f"  总奖励差异: {rl_stats['total'] - lora_stats['total']:.2f} "
          f"({(rl_stats['total']/lora_stats['total']-1)*100:+.1f}%)")
    print(f"  平均奖励差异: {rl_stats['avg'] - lora_stats['avg']:.2f}")
    
    print(f"\n原有混合 vs LoRA微调混合:")
    print(f"  总奖励差异: {hybrid_stats['total'] - lora_stats['total']:.2f} "
          f"({(hybrid_stats['total']/lora_stats['total']-1)*100:+.1f}%)")
    
    return stats

def plot_results(results, stats):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    colors = ['#2E86AB', '#A23B72', '#F18F01']
    
    ax = axes[0, 0]
    for i, (name, data) in enumerate(results.items()):
        ax.plot(data['cumulative_reward_history'], label=name, 
                color=colors[i], linewidth=2)
    ax.set_xlabel('步数', fontsize=12)
    ax.set_ylabel('累积奖励', fontsize=12)
    ax.set_title('累积奖励对比', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    ax = axes[0, 1]
    for i, (name, s) in enumerate(stats.items()):
        ax.plot(s['rewards'], label=name, color=colors[i], 
                alpha=0.7, linewidth=1.5)
    ax.set_xlabel('步数', fontsize=12)
    ax.set_ylabel('单步奖励', fontsize=12)
    ax.set_title('单步奖励变化', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    ax = axes[1, 0]
    x = np.arange(len(stats))
    width = 0.25
    
    totals = [s['total'] for s in stats.values()]
    avgs = [s['avg'] * 100 for s in stats.values()]
    bests = [s['best'] * 20 for s in stats.values()]
    
    ax.bar(x - width, totals, width, label='总奖励', color=colors[0])
    ax.bar(x, avgs, width, label='平均奖励x100', color=colors[1])
    ax.bar(x + width, bests, width, label='最佳奖励x20', color=colors[2])
    
    ax.set_xticks(x)
    ax.set_xticklabels(stats.keys(), rotation=15)
    ax.set_ylabel('数值', fontsize=12)
    ax.set_title('关键指标对比（已缩放）', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    ax = axes[1, 1]
    reward_data = [s['rewards'] for s in stats.values()]
    bp = ax.boxplot(reward_data, labels=stats.keys(), patch_artist=True)
    
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_ylabel('奖励值', fontsize=12)
    ax.set_title('奖励分布箱线图', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance/402_results_analysis.png', 
                dpi=300, bbox_inches='tight')
    print("\n图表已保存为: 402_results_analysis.png")
    
    fig2, ax = plt.subplots(figsize=(12, 6))
    window_size = 10
    for i, (name, s) in enumerate(stats.items()):
        rewards = s['rewards']
        rolling_avg = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
        ax.plot(rolling_avg, label=f'{name} (滚动平均{window_size}步)', 
                color=colors[i], linewidth=2)
    
    ax.set_xlabel('步数', fontsize=12)
    ax.set_ylabel('滚动平均奖励', fontsize=12)
    ax.set_title(f'滚动平均奖励对比 (窗口大小={window_size})', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance/402_rolling_avg.png', 
                dpi=300, bbox_inches='tight')
    print("滚动平均图表已保存为: 402_rolling_avg.png")

def main():
    results = load_results()
    stats = analyze_statistics(results)
    plot_results(results, stats)
    
    print("\n" + "=" * 80)
    print("分析结论")
    print("=" * 80)
    print("""
1. 性能排名:
   - 第1名: 纯RL方法
   - 第2名: 原有混合方法
   - 第3名: LoRA微调混合方法

2. 关键发现:
   - 纯RL方法在复杂场景中表现最佳，总奖励比原有混合方法高约53%
   - 混合方法（包括LoRA微调）在复杂场景中反而不如纯RL
   - LoRA微调混合方法表现最差，说明微调策略需要优化

3. 可能原因:
   - 复杂场景下LLM的判别可能引入了噪声
   - 微调数据可能与402节点场景分布不匹配
   - 候选生成 + LLM判别 + 选最优的 pipeline 在复杂场景下效率低
""")

if __name__ == '__main__':
    main()

