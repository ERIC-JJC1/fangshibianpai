#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分步执行LLM策略测试
步骤1: 使用LLM生成调度方案 (保存到文件)
"""

import os
import sys
import json
import random
import pickle
import torch

sys.path.insert(0, '/tmp/user_pip/lib/python3.12/site-packages')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from transformers import AutoTokenizer, AutoModelForCausalLM


class LLMPlanner:
    def __init__(self, model_path):
        self.model_path = model_path
        self.load_model()

    def load_model(self):
        print("=" * 70)
        print("加载Qwen2.5-1.5B模型...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.float32,
            trust_remote_code=True
        )
        self.model.eval()
        print(f"✅ 模型加载成功!")

    def create_prompt(self, tasks):
        task_desc = []
        for task in tasks:
            task_str = f"T{task['task_id']}: {task['task_type']} at feeder {task['feeder_id']}, "
            task_str += f"priority {task['priority']}, duration {task['duration_h']}h"
            task_desc.append(task_str)

        prompt = f"""你是一个配电网检修计划编排专家。请根据以下检修任务，制定最优的调度计划。

检修任务列表:
{chr(10).join(task_desc)}

请按照以下JSON格式输出调度计划:
[
  {{"task_id": 1, "start_time_slot": 0, "duration": 4, "transfer_option": 0}},
  ...
]

注意事项:
1. 时间槽范围: 0-90
2. 持续时间应与任务要求一致
3. 优先处理高优先级任务

请直接输出JSON格式的调度计划:"""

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
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=1024, truncation=True)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.3,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )

        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = response.replace(prompt, "").strip()
        
        return self.parse_response(response), response


def main():
    model_path = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"
    data_dir = "/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance"
    sample_file = os.path.join(data_dir, "llm_training_samples", "samples_raw_20260316_021958.pkl")
    output_file = os.path.join(data_dir, "llm_schedules.json")

    print("=" * 70)
    print("步骤1: LLM生成调度方案")
    print("=" * 70)

    print("\n[1/2] 加载测试样本...")
    with open(sample_file, 'rb') as f:
        samples = pickle.load(f)
    print(f"   加载了 {len(samples)} 个样本")

    print("\n[2/2] 加载LLM并生成调度...")
    llm_planner = LLMPlanner(model_path)

    test_samples = random.sample(samples, min(10, len(samples)))

    results = []
    for i, sample in enumerate(test_samples):
        tasks = sample.get('tasks', [])
        expected_reward = sample.get('reward', 0)

        schedule, raw_response = llm_planner.generate_schedule(tasks)

        results.append({
            'sample_id': i,
            'tasks': tasks,
            'expected_reward': expected_reward,
            'llm_schedule': schedule,
            'raw_response': raw_response[:500]
        })

        print(f"   样本 {i+1}/10: 调度{'有效' if schedule else '无效'} (期望奖励: {expected_reward:.2f})")

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 调度方案已保存到: {output_file}")
    print("\n现在请运行: python3 evaluate_llm_schedules.py")
    print("=" * 70)


if __name__ == "__main__":
    main()
