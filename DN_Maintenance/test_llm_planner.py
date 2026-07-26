#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
旧版 Qwen2.5 检修计划编排推理测试。

LEGACY LLM-AS-PLANNER TEST:
该脚本保留早期让 LLM 直接输出 start_time_slot/duration/transfer_option
的测试模板。当前冻结主链路不是 end-to-end LLM planner；duration_h 是固定
任务输入，不是当前优化变量。
"""

import os
import sys
import json
import torch
import numpy as np

sys.path.insert(0, '/tmp/user_pip/lib/python3.12/site-packages')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from transformers import AutoTokenizer, AutoModelForCausalLM
from task_env_yantian import GridMaintenanceEnvYantian
from utils.data_utils import load_network_data
from create_realistic_scenario import create_realistic_scenario


class LLMPlanner:
    """基于LLM的检修计划编排器"""

    def __init__(self, model_path):
        self.model_path = model_path
        self.tokenizer = None
        self.model = None
        self.load_model()

    def load_model(self):
        """加载模型"""
        print("=" * 70)
        print("加载Qwen2.5-1.5B模型...")
        print("=" * 70)

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=True
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.float32,
                device_map="auto",
                trust_remote_code=True
            )
            self.model.eval()

            print(f"✅ 模型加载成功!")
            print(f"   参数数量: {sum(p.numel() for p in self.model.parameters())/1e9:.1f}B")

        except Exception as e:
            print(f"❌ 模型加载失败: {str(e)}")
            sys.exit(1)

    def create_prompt(self, tasks):
        """创建检修计划编排的prompt"""

        task_desc = []
        for task in tasks:
            task_str = f"T{task['task_id']}: {task['task_type']} at feeder {task['feeder_id']}, "
            task_str += f"priority {task['priority']}, duration {task['duration_h']}h"
            task_desc.append(task_str)

        prompt = f"""你是一个配电网检修计划编排专家。请根据以下检修任务，制定最优的调度计划。

检修任务列表:
{chr(10).join(task_desc)}

请按照以下JSON格式输出调度计划（每个任务需要指定开始时间槽、持续时间和转供方案）:
```json
[
  {{"task_id": 1, "start_time_slot": 0, "duration": 4, "transfer_option": 0}},
  ...
]
```

注意事项:
1. 时间槽范围: 0-90 (共91个时间槽，每个时间槽1小时)
2. 持续时间应与任务要求一致
3. 优先处理高优先级任务
4. 尽量避免时间冲突
5. 转供方案: 0-2

请直接输出JSON格式的调度计划，不要包含其他内容:"""

        return prompt

    def parse_response(self, response):
        """解析LLM响应"""
        try:
            import re
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                schedule = json.loads(json_match.group())
                return schedule
        except Exception as e:
            print(f"解析响应失败: {str(e)}")

        return None

    def generate_schedule(self, tasks):
        """生成调度计划"""
        prompt = self.create_prompt(tasks)

        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=1024, truncation=True)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.3,
                do_sample=True,
                top_p=0.9,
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
        return None

    actions = [[] for _ in range(env.agent_num)]

    task_map = {t['task_id']: t for t in tasks}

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
        while len(actions[agent_id]) < sum(1 for t in tasks if t.get('region_id') == agent_id):
            actions[agent_id].append((0, 4, 0))

    obs, state = env.reset()
    reward, done, info = env.step(actions)

    return reward, actions


def main():
    """主函数"""
    data_dir = "/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance"
    model_path = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"

    print("=" * 70)
    print("      LLM检修计划编排测试")
    print("=" * 70)

    print("\n[1/4] 加载网络数据...")
    net, feeders, feeder_map, inter_feeder_switch_map, _ = load_network_data(data_dir)
    print(f"   网络加载成功: {len(feeders)} 个馈线")

    print("\n[2/4] 初始化LLM...")
    llm_planner = LLMPlanner(model_path)

    print("\n[3/4] 生成测试任务...")
    import random
    random.seed(42)

    num_tasks = 10
    tasks = []
    for i in range(num_tasks):
        feeder_idx = random.randint(0, len(feeders)-1) if feeders else 0
        feeder = feeders[feeder_idx] if feeder_idx < len(feeders) else (feeders[0] if feeders else [])

        if feeder:
            node_id = random.choice(feeder)
            tasks.append({
                "task_id": i + 1,
                "task_type": "node",
                "feeder_id": feeder_idx + 1,
                "node_id": node_id,
                "duration_h": random.choice([4, 6, 8]),
                "priority": random.randint(1, 3),
                "desc": f"馈线{feeder_idx+1}节点{node_id}检修"
            })

    print(f"   生成了 {len(tasks)} 个任务")
    for task in tasks:
        print(f"   - 任务{task['task_id']}: {task['desc']}, 优先级{task['priority']}, 持续{task['duration_h']}h")

    print("\n[4/4] 使用LLM生成调度计划...")
    schedule, raw_response = llm_planner.generate_schedule(tasks)

    if schedule:
        print(f"\n   LLM生成的调度计划:")
        for item in schedule[:5]:
            print(f"   - 任务{item.get('task_id')}: 开始时间槽{item.get('start_time_slot')}, "
                  f"持续{item.get('duration')}h, 转供方案{item.get('transfer_option')}")
    else:
        print("\n   ⚠️ 无法解析LLM响应")

    print("\n" + "=" * 70)
    print("测试完成!")
    print("=" * 70)


if __name__ == "__main__":
    main()
