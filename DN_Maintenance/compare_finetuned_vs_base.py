#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
比较原始模型和微调模型的效果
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


class QwenPlanner:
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

    def create_prompt(self, tasks):
        """创建与训练时相同格式的prompt"""
        task_desc = []
        for task in tasks:
            task_str = f"T{task['task_id']}: {task['task_type']} at feeder {task['feeder_id']}, "
            task_str += f"priority {task['priority']}, duration {task['duration_h']}h"
            task_desc.append(task_str)

        prompt = f"""Grid Maintenance Scheduling Task:
Available Tasks:
{chr(10).join(task_desc)}

Please provide the optimal scheduling plan for these tasks.
Format your answer as JSON with task_id, start_time_slot, duration, and transfer_option for each task."""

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
        prompt = self.create_prompt(tasks)
        
        # 使用Qwen2.5的对话格式
        messages = [
            {"role": "user", "content": prompt}
        ]
        
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = self.tokenizer(text, return_tensors="pt", max_length=1024, truncation=True)
        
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


def evaluate_schedule(env, tasks, schedule):
    if not schedule:
        return None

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

    try:
        obs, state = env.reset()
        reward, done, info = env.step(actions)
        return reward
    except Exception as e:
        return None


def main():
    data_dir = "/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance"
    base_model_path = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"
    finetuned_model_path = os.path.join(data_dir, "finetuned_model_qwen")
    sample_file = os.path.join(data_dir, "llm_training_samples", "samples_raw_20260316_021958.pkl")

    print("=" * 80)
    print("      原始模型 vs 微调模型 - 效果对比测试")
    print("=" * 80)

    print("\n[1/5] 加载测试样本...")
    with open(sample_file, 'rb') as f:
        samples = pickle.load(f)
    test_samples = random.sample(samples, min(20, len(samples)))  # 测试20个样本
    print(f"   测试样本数: {len(test_samples)}")

    print("\n[2/5] 初始化评估环境...")
    env = GridMaintenanceEnvYantian(data_dir=data_dir)
    print("   ✅ 环境初始化成功")

    print("\n[3/5] 加载原始模型...")
    base_planner = QwenPlanner(base_model_path, use_cuda=True)

    print("\n[4/5] 加载微调模型...")
    finetuned_planner = QwenPlanner(finetuned_model_path, use_cuda=True)

    print("\n[5/5] 开始比较测试...")
    print("=" * 80)

    results = []
    
    for i, sample in enumerate(test_samples):
        tasks = sample.get('tasks', [])
        heuristic_reward = sample.get('reward', 0)
        
        print(f"\n样本 {i+1}/{len(test_samples)}:")
        print(f"  启发式奖励: {heuristic_reward:.2f}")
        
        # 原始模型
        base_schedule, base_raw = base_planner.generate_schedule(tasks)
        base_reward = evaluate_schedule(env, tasks, base_schedule) if base_schedule else None
        
        # 微调模型
        finetuned_schedule, finetuned_raw = finetuned_planner.generate_schedule(tasks)
        finetuned_reward = evaluate_schedule(env, tasks, finetuned_schedule) if finetuned_schedule else None
        
        results.append({
            'sample_id': i,
            'tasks': tasks,
            'heuristic_reward': heuristic_reward,
            'base_schedule_valid': base_schedule is not None,
            'base_reward': base_reward,
            'finetuned_schedule_valid': finetuned_schedule is not None,
            'finetuned_reward': finetuned_reward
        })
        
        base_str = f"{base_reward:.2f}" if base_reward is not None else "N/A"
        finetuned_str = f"{finetuned_reward:.2f}" if finetuned_reward is not None else "N/A"
        
        base_valid = "✓" if base_schedule else "✗"
        finetuned_valid = "✓" if finetuned_schedule else "✗"
        
        print(f"  原始模型: {base_valid} 奖励={base_str}")
        print(f"  微调模型: {finetuned_valid} 奖励={finetuned_str}")

    print("\n" + "=" * 80)
    print("                    综合比较结果")
    print("=" * 80)

    # 统计
    base_valid = [r for r in results if r['base_reward'] is not None]
    finetuned_valid = [r for r in results if r['finetuned_reward'] is not None]
    
    print(f"\n有效样本数:")
    print(f"  原始模型: {len(base_valid)}/{len(results)} ({len(base_valid)/len(results)*100:.1f}%)")
    print(f"  微调模型: {len(finetuned_valid)}/{len(results)} ({len(finetuned_valid)/len(results)*100:.1f}%)")

    if base_valid:
        avg_base = np.mean([r['base_reward'] for r in base_valid])
        avg_heuristic_base = np.mean([r['heuristic_reward'] for r in base_valid])
        print(f"\n原始模型:")
        print(f"  平均奖励: {avg_base:.4f}")
        print(f"  启发式平均: {avg_heuristic_base:.4f}")
        if avg_heuristic_base > 0:
            ratio_base = avg_base / avg_heuristic_base * 100
            print(f"  相对启发式: {ratio_base:.1f}%")

    if finetuned_valid:
        avg_finetuned = np.mean([r['finetuned_reward'] for r in finetuned_valid])
        avg_heuristic_finetuned = np.mean([r['heuristic_reward'] for r in finetuned_valid])
        print(f"\n微调模型:")
        print(f"  平均奖励: {avg_finetuned:.4f}")
        print(f"  启发式平均: {avg_heuristic_finetuned:.4f}")
        if avg_heuristic_finetuned > 0:
            ratio_finetuned = avg_finetuned / avg_heuristic_finetuned * 100
            print(f"  相对启发式: {ratio_finetuned:.1f}%")

    # 直接比较
    both_valid = [r for r in results if r['base_reward'] is not None and r['finetuned_reward'] is not None]
    if both_valid:
        better = sum(1 for r in both_valid if r['finetuned_reward'] > r['base_reward'])
        worse = sum(1 for r in both_valid if r['finetuned_reward'] < r['base_reward'])
        equal = sum(1 for r in both_valid if r['finetuned_reward'] == r['base_reward'])
        
        print(f"\n直接比较 (两者都有效, n={len(both_valid)}):")
        print(f"  微调更优: {better} ({better/len(both_valid)*100:.1f}%)")
        print(f"  持平: {equal} ({equal/len(both_valid)*100:.1f}%)")
        print(f"  微调稍差: {worse} ({worse/len(both_valid)*100:.1f}%)")

    print("\n" + "=" * 80)
    print("测试完成!")
    print("=" * 80)


if __name__ == "__main__":
    main()
