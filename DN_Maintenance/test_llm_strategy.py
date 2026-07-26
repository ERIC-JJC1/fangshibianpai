#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试LLM策略在真实配电网环境中的表现
与启发式策略对比
"""

import os
import sys
import json
import random
import pickle
import numpy as np
import torch
from datetime import datetime

sys.path.insert(0, '/tmp/user_pip/lib/python3.12/site-packages')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

os.environ['MPLBACKEND'] = 'Agg'
from unittest.mock import Mock
sys.modules['matplotlib'] = Mock()

import pandapower as pp
import pandapower.networks as pn

from transformers import AutoTokenizer, AutoModelForCausalLM

from task_env_yantian import GridMaintenanceEnvYantian
from utils.data_utils import load_network_data, get_transfer_options


class LLMPlanner:
    """基于Qwen2.5的检修计划编排器"""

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
        if torch.cuda.is_available():
            self.model = self.model.to("cuda")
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

请按照以下JSON格式输出调度计划（每个任务需要指定开始时间槽、持续时间和转供方案）:
[
  {{"task_id": 1, "start_time_slot": 0, "duration": 4, "transfer_option": 0}},
  ...
]

注意事项:
1. 时间槽范围: 0-90 (共91个时间槽)
2. 持续时间应与任务要求一致
3. 优先处理高优先级任务
4. 尽量避免时间冲突

请直接输出JSON格式的调度计划，不要包含其他内容:"""

        return prompt

    def parse_response(self, response):
        try:
            import re
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                schedule = json.loads(json_match.group())
                return schedule
        except:
            pass
        return None

    def generate_schedule(self, tasks):
        prompt = self.create_prompt(tasks)

        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=1024, truncation=True)
        if torch.cuda.is_available():
            inputs = {k: v.to("cuda") for k, v in inputs.items()}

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

        schedule = self.parse_response(response)
        return schedule, response


def evaluate_schedule(env, tasks, schedule):
    """评估生成的调度计划"""
    if not schedule:
        return None, None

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
        return reward, actions
    except Exception as e:
        print(f"评估失败: {str(e)}")
        return None, None


def test_llm_strategy(data_dir, model_path, num_tests=10):
    """测试LLM策略"""
    print("=" * 70)
    print("       LLM策略测试")
    print("=" * 70)

    print("\n[1/4] 加载网络数据...")
    net, feeders, feeder_map, inter_feeder_switch_map, _ = load_network_data(data_dir)
    print(f"   网络加载成功: {len(feeders)} 个馈线")

    print("\n[2/4] 加载LLM模型...")
    llm_planner = LLMPlanner(model_path)

    print("\n[3/4] 加载测试样本...")
    sample_file = os.path.join(data_dir, "llm_training_samples", "samples_raw_20260316_021958.pkl")
    with open(sample_file, 'rb') as f:
        samples = pickle.load(f)
    print(f"   加载了 {len(samples)} 个样本")

    test_samples = random.sample(samples, min(num_tests, len(samples)))

    print("\n[4/4] 执行测试...")
    results = []

    for i, sample in enumerate(test_samples):
        tasks = sample.get('tasks', [])
        expected_reward = sample.get('reward', 0)

        env = GridMaintenanceEnvYantian(
            net=net,
            feeders=feeders,
            feeder_map=feeder_map,
            inter_feeder_switch_map=inter_feeder_switch_map,
            task_list=tasks,
            max_steps=100
        )

        schedule, raw_response = llm_planner.generate_schedule(tasks)

        if schedule:
            llm_reward, _ = evaluate_schedule(env, tasks, schedule)
        else:
            llm_reward = None

        results.append({
            'sample_id': i,
            'expected_reward': expected_reward,
            'llm_reward': llm_reward,
            'schedule_valid': schedule is not None
        })

        print(f"\n   测试 {i+1}/{num_tests}:")
        print(f"      期望奖励: {expected_reward:.2f}")
        print(f"      LLM奖励: {llm_reward:.2f if llm_reward else 'N/A'}")
        print(f"      调度有效: {schedule is not None}")

    print("\n" + "=" * 70)
    print("       LLM策略测试结果")
    print("=" * 70)

    valid_results = [r for r in results if r['llm_reward'] is not None]

    if valid_results:
        avg_expected = np.mean([r['expected_reward'] for r in valid_results])
        avg_llm = np.mean([r['llm_reward'] for r in valid_results])

        print(f"\n有效测试数: {len(valid_results)}/{num_tests}")
        print(f"期望平均奖励: {avg_expected:.4f}")
        print(f"LLM平均奖励: {avg_llm:.4f}")
        print(f"相对启发式: {avg_llm/avg_expected*100:.1f}%")

    return results


def main():
    data_dir = "/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance"
    model_path = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"

    results = test_llm_strategy(data_dir, model_path, num_tests=10)

    print("\n" + "=" * 70)
    print("✅ 测试完成!")
    print("=" * 70)


if __name__ == "__main__":
    main()
