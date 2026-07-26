
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
旧版微调模型测试（中文Prompt + 负荷曲线信息）。

LEGACY SAMPLE/PROMPT TEST:
该脚本保留早期让 LLM 输出 duration 的测试模板。当前冻结主问题中
duration_h 是固定任务输入，不是优化变量；该脚本不代表当前主链路定义。
"""

import os
import sys
import json
import random
import pickle
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from transformers import AutoTokenizer, AutoModelForCausalLM
from task_env_yantian import GridMaintenanceEnvYantian


class QwenPlannerChinese:
    def __init__(self, model_path, use_cuda=True):
        self.model_path = model_path
        self.use_cuda = use_cuda
        self.load_model()

    def load_model(self):
        print(f"加载模型: {os.path.basename(self.model_path)}...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            dtype=torch.bfloat16,
            trust_remote_code=True
        )
        
        if self.use_cuda and torch.cuda.is_available():
            self.model = self.model.to("cuda")
            print("  使用GPU")
        else:
            print("  使用CPU")
        
        self.model.eval()
        print("  ✅ 加载成功")

    def create_prompt_chinese(self, tasks):
        """创建中文Prompt（与训练时相同格式）"""
        task_desc = []
        for task in tasks:
            priority_map = {1: '高', 2: '中', 3: '低'}
            priority_chinese = priority_map.get(task['priority'], '中')
            task_str = f"任务{task['task_id']}: {task['task_type']}类型，位于馈线{task['feeder_id']}，"
            task_str += f"优先级{priority_chinese}({task['priority']})，持续时间{task['duration_h']}小时"
            task_desc.append(task_str)
        
        load_info = ""
        load_info += "\n【负荷曲线信息】\n"
        
        num_hours = 24
        base_load = np.random.uniform(50, 150)
        peak_load = base_load * np.random.uniform(1.5, 2.5)
        valley_load = base_load * np.random.uniform(0.3, 0.6)
        pv_max = np.random.uniform(20, 80)
        
        load_info += f"  负荷时段数: {num_hours}\n"
        load_info += f"  平均负荷峰值: {peak_load:.2f} MW\n"
        load_info += f"  平均负荷谷值: {valley_load:.2f} MW\n"
        load_info += f"  新能源最大出力: {pv_max:.2f} MW\n"

        prompt = f"""配电网检修计划编排任务:

【可用任务列表】
{chr(10).join(task_desc)}
{load_info}

请为这些任务提供最优的检修计划编排方案。
请以JSON格式输出答案，包含每个任务的task_id、start_time_slot（开始时段）、duration（持续时间）和transfer_option（转供选项）。"""

        return prompt

    def parse_response(self, response):
        try:
            import re
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except:
            pass
        return None

    def generate_schedule(self, tasks):
        prompt = self.create_prompt_chinese(tasks)
        
        messages = [
            {"role": "user", "content": prompt}
        ]
        
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = self.tokenizer(text, return_tensors="pt", max_length=512, truncation=True)
        
        if self.use_cuda and torch.cuda.is_available():
            inputs = {k: v.to("cuda") for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.2,
                do_sample=True,
                top_p=0.9,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )

        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = response.replace(text, "").strip()
        
        return self.parse_response(response), response


def evaluate_schedule(data_dir, tasks, schedule):
    if not schedule:
        return None

    try:
        # 为每个评估创建新的环境实例
        env = GridMaintenanceEnvYantian(data_dir=data_dir, initial_tasks=tasks)
        
        task_map = {t['task_id']: t for t in tasks}
        actions = [[] for _ in range(env.agent_num)]

        for item in schedule:
            task_id = item.get('task_id')
            start = item.get('start_time_slot', 0)
            duration = item.get('duration', 4)
            transfer = item.get('transfer_option', 0)

            if task_id in task_map:
                task = task_map[task_id]
                region_id = task.get('region_id', 0)
                if region_id < len(actions):
                    actions[region_id].append((start, duration, transfer))

        for agent_id in range(env.agent_num):
            region_tasks = [t for t in tasks if t.get('region_id') == agent_id]
            while len(actions[agent_id]) < len(region_tasks):
                actions[agent_id].append((0, 4, 0))

        obs, state = env.reset()
        reward, done, info = env.step(actions)
        return reward
    except Exception as e:
        print(f"  评估失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    data_dir = "/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance"
    base_model_path = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"
    old_finetuned_path = os.path.join(data_dir, "finetuned_model_qwen")
    improved_finetuned_path = os.path.join(data_dir, "finetuned_model_qwen_improved")
    sample_file = os.path.join(data_dir, "llm_training_samples", "samples_raw_20260316_021958.pkl")

    print("=" * 80)
    print("   原始模型 vs 旧微调模型 vs 改进版微调模型 - 效果对比测试")
    print("=" * 80)

    print("\n[1/5] 加载测试样本...")
    with open(sample_file, 'rb') as f:
        samples = pickle.load(f)
    test_samples = random.sample(samples, min(30, len(samples)))
    print(f"   测试样本数: {len(test_samples)}")

    print("\n[2/5] 加载原始模型...")
    base_planner = QwenPlannerChinese(base_model_path, use_cuda=True)

    print("\n[3/5] 加载旧微调模型（英文）...")
    old_finetuned_planner = QwenPlannerChinese(old_finetuned_path, use_cuda=True)

    print("\n[4/5] 加载改进版微调模型（中文+负荷）...")
    improved_finetuned_planner = QwenPlannerChinese(improved_finetuned_path, use_cuda=True)

    print("\n[5/5] 开始比较测试...")
    print("=" * 80)

    results = []
    
    for i, sample in enumerate(test_samples):
        tasks = sample.get('tasks', [])
        heuristic_reward = sample.get('reward', 0)
        
        print(f"\n样本 {i+1}/{len(test_samples)}:")
        print(f"  启发式奖励: {heuristic_reward:.2f}")
        
        base_schedule, base_raw = base_planner.generate_schedule(tasks)
        base_reward = evaluate_schedule(data_dir, tasks, base_schedule) if base_schedule else None
        
        old_schedule, old_raw = old_finetuned_planner.generate_schedule(tasks)
        old_reward = evaluate_schedule(data_dir, tasks, old_schedule) if old_schedule else None
        
        improved_schedule, improved_raw = improved_finetuned_planner.generate_schedule(tasks)
        improved_reward = evaluate_schedule(data_dir, tasks, improved_schedule) if improved_schedule else None
        
        results.append({
            'sample_id': i,
            'tasks': tasks,
            'heuristic_reward': heuristic_reward,
            'base_schedule_valid': base_schedule is not None,
            'base_reward': base_reward,
            'old_finetuned_valid': old_schedule is not None,
            'old_finetuned_reward': old_reward,
            'improved_finetuned_valid': improved_schedule is not None,
            'improved_finetuned_reward': improved_reward
        })
        
        base_str = f"{base_reward:.2f}" if base_reward is not None else "N/A"
        old_str = f"{old_reward:.2f}" if old_reward is not None else "N/A"
        improved_str = f"{improved_reward:.2f}" if improved_reward is not None else "N/A"
        
        base_valid = "✓" if base_schedule else "✗"
        old_valid = "✓" if old_schedule else "✗"
        improved_valid = "✓" if improved_schedule else "✗"
        
        print(f"  原始模型: {base_valid} 奖励={base_str}")
        print(f"  旧微调: {old_valid} 奖励={old_str}")
        print(f"  改进版: {improved_valid} 奖励={improved_str}")

    print("\n" + "=" * 80)
    print("                    综合比较结果")
    print("=" * 80)

    base_valid = [r for r in results if r['base_reward'] is not None]
    old_valid = [r for r in results if r['old_finetuned_reward'] is not None]
    improved_valid = [r for r in results if r['improved_finetuned_reward'] is not None]
    
    print(f"\n有效样本数:")
    print(f"  原始模型: {len(base_valid)}/{len(results)} ({len(base_valid)/len(results)*100:.1f}%)")
    print(f"  旧微调模型: {len(old_valid)}/{len(results)} ({len(old_valid)/len(results)*100:.1f}%)")
    print(f"  改进版模型: {len(improved_valid)}/{len(results)} ({len(improved_valid)/len(results)*100:.1f}%)")

    if base_valid:
        avg_base = np.mean([r['base_reward'] for r in base_valid])
        avg_heuristic_base = np.mean([r['heuristic_reward'] for r in base_valid])
        print(f"\n【原始模型】:")
        print(f"  平均奖励: {avg_base:.4f}")
        print(f"  启发式平均: {avg_heuristic_base:.4f}")
        if avg_heuristic_base > 0:
            ratio_base = avg_base / avg_heuristic_base * 100
            print(f"  相对启发式: {ratio_base:.1f}%")

    if old_valid:
        avg_old = np.mean([r['old_finetuned_reward'] for r in old_valid])
        avg_heuristic_old = np.mean([r['heuristic_reward'] for r in old_valid])
        print(f"\n【旧微调模型（英文）】:")
        print(f"  平均奖励: {avg_old:.4f}")
        print(f"  启发式平均: {avg_heuristic_old:.4f}")
        if avg_heuristic_old > 0:
            ratio_old = avg_old / avg_heuristic_old * 100
            print(f"  相对启发式: {ratio_old:.1f}%")

    if improved_valid:
        avg_improved = np.mean([r['improved_finetuned_reward'] for r in improved_valid])
        avg_heuristic_improved = np.mean([r['heuristic_reward'] for r in improved_valid])
        print(f"\n【改进版模型（中文+负荷）】:")
        print(f"  平均奖励: {avg_improved:.4f}")
        print(f"  启发式平均: {avg_heuristic_improved:.4f}")
        if avg_heuristic_improved > 0:
            ratio_improved = avg_improved / avg_heuristic_improved * 100
            print(f"  相对启发式: {ratio_improved:.1f}%")

    both_old_improved = [r for r in results if r['old_finetuned_reward'] is not None and r['improved_finetuned_reward'] is not None]
    if both_old_improved:
        better = sum(1 for r in both_old_improved if r['improved_finetuned_reward'] > r['old_finetuned_reward'])
        worse = sum(1 for r in both_old_improved if r['improved_finetuned_reward'] < r['old_finetuned_reward'])
        equal = sum(1 for r in both_old_improved if r['improved_finetuned_reward'] == r['old_finetuned_reward'])
        
        print(f"\n【改进版 vs 旧微调】 (两者都有效, n={len(both_old_improved)}):")
        print(f"  改进版更优: {better} ({better/len(both_old_improved)*100:.1f}%)")
        print(f"  持平: {equal} ({equal/len(both_old_improved)*100:.1f}%)")
        print(f"  改进版稍差: {worse} ({worse/len(both_old_improved)*100:.1f}%)")
        
        if len(both_old_improved) > 0:
            avg_old = np.mean([r['old_finetuned_reward'] for r in both_old_improved])
            avg_improved = np.mean([r['improved_finetuned_reward'] for r in both_old_improved])
            improvement = ((avg_improved - avg_old) / avg_old * 100) if avg_old > 0 else 0
            print(f"  平均奖励提升: {improvement:+.1f}%")

    print("\n" + "=" * 80)
    print("测试完成!")
    print("=" * 80)
    
    # 保存结构化结果
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 1. 保存详细结果（JSON格式）
    results_json = {
        'timestamp': timestamp,
        'test_samples': len(test_samples),
        'results': results,
        'summary': {}
    }
    
    # 添加摘要
    base_valid = [r for r in results if r['base_reward'] is not None]
    old_valid = [r for r in results if r['old_finetuned_reward'] is not None]
    improved_valid = [r for r in results if r['improved_finetuned_reward'] is not None]
    
    results_json['summary'] = {
        'base_model': {
            'valid_count': len(base_valid),
            'valid_rate': len(base_valid) / len(results) if results else 0,
            'avg_reward': np.mean([r['base_reward'] for r in base_valid]) if base_valid else None,
            'avg_heuristic': np.mean([r['heuristic_reward'] for r in base_valid]) if base_valid else None,
            'relative_heuristic': np.mean([r['base_reward'] / r['heuristic_reward'] * 100 for r in base_valid if r['heuristic_reward'] > 0]) if base_valid else None
        },
        'old_finetuned': {
            'valid_count': len(old_valid),
            'valid_rate': len(old_valid) / len(results) if results else 0,
            'avg_reward': np.mean([r['old_finetuned_reward'] for r in old_valid]) if old_valid else None,
            'avg_heuristic': np.mean([r['heuristic_reward'] for r in old_valid]) if old_valid else None,
            'relative_heuristic': np.mean([r['old_finetuned_reward'] / r['heuristic_reward'] * 100 for r in old_valid if r['heuristic_reward'] > 0]) if old_valid else None
        },
        'improved_finetuned': {
            'valid_count': len(improved_valid),
            'valid_rate': len(improved_valid) / len(results) if results else 0,
            'avg_reward': np.mean([r['improved_finetuned_reward'] for r in improved_valid]) if improved_valid else None,
            'avg_heuristic': np.mean([r['heuristic_reward'] for r in improved_valid]) if improved_valid else None,
            'relative_heuristic': np.mean([r['improved_finetuned_reward'] / r['heuristic_reward'] * 100 for r in improved_valid if r['heuristic_reward'] > 0]) if improved_valid else None
        }
    }
    
    # 直接对比（两者都有效）
    both_old_improved = [r for r in results if r['old_finetuned_reward'] is not None and r['improved_finetuned_reward'] is not None]
    if both_old_improved:
        better = sum(1 for r in both_old_improved if r['improved_finetuned_reward'] > r['old_finetuned_reward'])
        worse = sum(1 for r in both_old_improved if r['improved_finetuned_reward'] < r['old_finetuned_reward'])
        equal = sum(1 for r in both_old_improved if r['improved_finetuned_reward'] == r['old_finetuned_reward'])
        
        avg_old = np.mean([r['old_finetuned_reward'] for r in both_old_improved])
        avg_improved = np.mean([r['improved_finetuned_reward'] for r in both_old_improved])
        improvement = ((avg_improved - avg_old) / avg_old * 100) if avg_old > 0 else 0
        
        results_json['summary']['direct_comparison'] = {
            'both_valid_count': len(both_old_improved),
            'improved_better': better,
            'improved_worse': worse,
            'improved_equal': equal,
            'avg_old_reward': avg_old,
            'avg_improved_reward': avg_improved,
            'improvement_percent': improvement
        }
    
    # 保存JSON
    json_path = os.path.join(data_dir, "evaluation_results", f"comparison_results_{timestamp}.json")
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results_json, f, indent=2, ensure_ascii=False)
    print(f"\n✅ 详细结果已保存: {json_path}")
    
    # 2. 保存简洁结果（CSV格式）
    import csv
    csv_path = os.path.join(data_dir, "evaluation_results", f"comparison_summary_{timestamp}.csv")
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['指标', '原始模型', '旧微调(英文)', '改进版(中文+负荷)'])
        
        summary = results_json['summary']
        writer.writerow(['有效样本数', summary['base_model']['valid_count'], summary['old_finetuned']['valid_count'], summary['improved_finetuned']['valid_count']])
        writer.writerow(['有效率(%)', f"{summary['base_model']['valid_rate']*100:.1f}", f"{summary['old_finetuned']['valid_rate']*100:.1f}", f"{summary['improved_finetuned']['valid_rate']*100:.1f}"])
        
        base_avg = summary['base_model']['avg_reward']
        old_avg = summary['old_finetuned']['avg_reward']
        improved_avg = summary['improved_finetuned']['avg_reward']
        
        writer.writerow(['平均奖励', f"{base_avg:.4f}" if base_avg else 'N/A', f"{old_avg:.4f}" if old_avg else 'N/A', f"{improved_avg:.4f}" if improved_avg else 'N/A'])
        
        base_rel = summary['base_model']['relative_heuristic']
        old_rel = summary['old_finetuned']['relative_heuristic']
        improved_rel = summary['improved_finetuned']['relative_heuristic']
        
        writer.writerow(['相对启发式(%)', f"{base_rel:.1f}" if base_rel else 'N/A', f"{old_rel:.1f}" if old_rel else 'N/A', f"{improved_rel:.1f}" if improved_rel else 'N/A'])
        
        # 直接对比
        if 'direct_comparison' in summary:
            dc = summary['direct_comparison']
            writer.writerow([])
            writer.writerow(['直接对比(n=' + str(dc['both_valid_count']) + ')', '', '', ''])
            writer.writerow(['改进版更优', '', '', f"{dc['improved_better']} ({dc['improved_better']/dc['both_valid_count']*100:.1f}%)"])
            writer.writerow(['改进版持平', '', '', f"{dc['improved_equal']} ({dc['improved_equal']/dc['both_valid_count']*100:.1f}%)"])
            writer.writerow(['改进版稍差', '', '', f"{dc['improved_worse']} ({dc['improved_worse']/dc['both_valid_count']*100:.1f}%)"])
            writer.writerow(['平均奖励提升', '', '', f"{dc['improvement_percent']:+.1f}%"])
    
    print(f"✅ 摘要结果已保存: {csv_path}")
    
    return results_json


if __name__ == "__main__":
    main()
