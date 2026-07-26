
import json
import numpy as np
from collections import Counter, defaultdict

def analyze_samples(samples_file):
    samples = []
    with open(samples_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    
    print("="*80)
    print(f"样本文件: {samples_file}")
    print(f"总样本数: {len(samples)}")
    print("="*80)
    print()
    
    rewards = [s.get('reward', 0) for s in samples]
    
    print("[1] 奖励值分析")
    print("="*80)
    print(f"平均奖励: {np.mean(rewards):.4f}")
    print(f"奖励标准差: {np.std(rewards):.4f}")
    print(f"奖励中位数: {np.median(rewards):.4f}")
    print(f"奖励最小值: {np.min(rewards):.4f}")
    print(f"奖励最大值: {np.max(rewards):.4f}")
    print(f"奖励25分位数: {np.percentile(rewards, 25):.4f}")
    print(f"奖励50分位数: {np.percentile(rewards, 50):.4f}")
    print(f"奖励75分位数: {np.percentile(rewards, 75):.4f}")
    print(f"奖励90分位数: {np.percentile(rewards, 90):.4f}")
    
    high_quality = [r for r in rewards if r >= 5.8]
    excellent = [r for r in rewards if r >= 6.3]
    print()
    print(f"高质量样本(>=5.8): {len(high_quality)}个 ({len(high_quality)/len(samples)*100:.2f}%)")
    print(f"优秀样本(>=6.3): {len(excellent)}个 ({len(excellent)/len(samples)*100:.2f}%)")
    
    negative_rewards = [r for r in rewards if r < 0]
    if negative_rewards:
        print(f"负奖励样本: {len(negative_rewards)}个 ({len(negative_rewards)/len(samples)*100:.2f}%)")
        print(f"负奖励范围: {min(negative_rewards):.4f} ~ {max(negative_rewards):.4f}")
    print()
    
    print("[2] 任务数量分布分析")
    print("="*80)
    num_tasks_list = []
    feeder_counts = defaultdict(int)
    priority_counts = defaultdict(int)
    duration_counts = defaultdict(int)
    
    for sample in samples:
        prompt = sample['prompt']
        lines = prompt.split('\n')
        task_lines = [line for line in lines if line.startswith('T')]
        num_tasks = len(task_lines)
        num_tasks_list.append(num_tasks)
        
        for task_line in task_lines:
            parts = task_line.split(', ')
            for part in parts:
                if 'feeder' in part:
                    feeder_id = part.split('feeder ')[1].strip()
                    feeder_counts[feeder_id] += 1
                elif 'priority' in part:
                    priority = part.split('priority ')[1].strip()
                    priority_counts[priority] += 1
                elif 'duration' in part:
                    duration = part.split('duration ')[1].strip().replace('h', '')
                    duration_counts[int(duration)] += 1
    
    print("任务数量统计:")
    print(f"  平均每个样本任务数: {np.mean(num_tasks_list):.2f}")
    print(f"  最少任务数: {min(num_tasks_list)}")
    print(f"  最多任务数: {max(num_tasks_list)}")
    print(f"  任务数量分布: {Counter(num_tasks_list)}")
    
    print()
    print("馈线使用情况:")
    for feeder in sorted(feeder_counts.keys()):
        print(f"  馈线{feeder}: {feeder_counts[feeder]}次")
    
    print()
    print("优先级分布:")
    total_priorities = sum(priority_counts.values())
    for priority in sorted(priority_counts.keys()):
        print(f"  优先级{priority}: {priority_counts[priority]}次 ({priority_counts[priority]/total_priorities*100:.2f}%)")
    
    print()
    print("持续时间分布:")
    for duration in sorted(duration_counts.keys()):
        print(f"  {duration}小时: {duration_counts[duration]}次")
    print()
    
    print("[3] 完成情况分析")
    print("="*80)
    valid_samples = [s for s in samples if 'completion' in s]
    print(f"有completion的样本: {len(valid_samples)}/{len(samples)}")
    
    has_sample_id = [s for s in samples if 'sample_id' in s]
    print(f"有sample_id的样本: {len(has_sample_id)}/{len(samples)}")
    
    has_reward = [s for s in samples if 'reward' in s]
    print(f"有reward的样本: {len(has_reward)}/{len(samples)}")
    print()
    
    print("[4] 语言和格式分析")
    print("="*80)
    chinese_chars = 0
    total_chars = 0
    for sample in samples:
        prompt = sample.get('prompt', '')
        total_chars += len(prompt)
        chinese_chars += sum(1 for c in prompt if '\u4e00' <= c <= '\u9fff')
    
    print(f"Prompt字符总数: {total_chars}")
    print(f"中文字符数: {chinese_chars}")
    print(f"中文字符占比: {chinese_chars/total_chars*100:.4f}%")
    if chinese_chars == 0:
        print("-> 所有Prompt均为英文")
    else:
        print("-> 包含中文内容")
    
    print()
    print("[5] 样本示例（前3个）")
    print("="*80)
    for i, sample in enumerate(samples[:3]):
        print()
        print(f"【样本{i+1}】")
        print(f"Sample ID: {sample.get('sample_id', 'N/A')}")
        print(f"Reward: {sample.get('reward', 'N/A')}")
        print(f"Prompt长度: {len(sample.get('prompt', ''))}")
        print(f"Completion长度: {len(sample.get('completion', ''))}")
    
    print()
    print("="*80)
    print("分析完成")
    print("="*80)
    
    return {
        'num_samples': len(samples),
        'avg_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'rewards': rewards,
        'num_tasks_list': num_tasks_list,
        'feeder_counts': feeder_counts,
        'priority_counts': priority_counts,
        'duration_counts': duration_counts
    }

if __name__ == '__main__':
    samples_file = '/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance/llm_training_samples/samples_llm_20260316_021958.jsonl'
    analysis_result = analyze_samples(samples_file)
