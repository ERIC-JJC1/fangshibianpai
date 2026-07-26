
import json
import numpy as np
from pathlib import Path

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

def print_text_charts(stats):
    print("\n" + "=" * 80)
    print("文本图表分析")
    print("=" * 80)
    
    print("\n【总奖励对比】")
    max_total = max(s['total'] for s in stats.values())
    for name, s in stats.items():
        bar_len = int(s['total'] / max_total * 50)
        print(f"{name:<20} |{'='*bar_len} {s['total']:.2f}")
    
    print("\n【平均奖励对比】")
    max_avg = max(s['avg'] for s in stats.values())
    for name, s in stats.items():
        bar_len = int(s['avg'] / max_avg * 50)
        print(f"{name:<20} |{'='*bar_len} {s['avg']:.2f}")
    
    print("\n【滚动平均趋势（前20步）】")
    window_size = 5
    for name, s in stats.items():
        rewards = s['rewards'][:20]
        rolling = []
        for i in range(len(rewards) - window_size + 1):
            rolling.append(np.mean(rewards[i:i+window_size]))
        print(f"{name}:", " ".join([f"{x:.1f}" for x in rolling]))

def main():
    results = load_results()
    stats = analyze_statistics(results)
    print_text_charts(stats)
    
    print("\n" + "=" * 80)
    print("分析结论")
    print("=" * 80)
    print("""
1. 性能排名:
   - 第1名: 纯RL方法 (总奖励 419.87)
   - 第2名: 原有混合方法 (总奖励 273.70)
   - 第3名: LoRA微调混合方法 (总奖励 232.61)

2. 关键发现:
   - 纯RL方法在复杂场景中表现最佳，总奖励比原有混合方法高约53.4%
   - 混合方法（包括LoRA微调）在复杂场景中反而不如纯RL
   - LoRA微调混合方法表现最差，比原有混合方法还要差17.7%
   - 纯RL方法的奖励分布更好，高奖励（4-6, 6-8区间）出现频率更高

3. 详细数据:
   - 纯RL: 6-8奖励区间出现11次，4-6区间出现34次
   - 原有混合: 6-8奖励区间0次，4-6区间只有9次
   - LoRA微调混合: 6-8奖励区间只有1次，4-6区间只有8次

4. 可能原因:
   - 复杂场景下LLM的判别可能引入了噪声或误判
   - 微调数据可能与402节点场景分布不匹配，导致泛化能力差
   - 候选生成 + LLM判别 + 选最优的 pipeline 在复杂场景下效率低
   - 纯RL通过直接探索学习，在复杂场景下适应性更强
""")

if __name__ == '__main__':
    main()

