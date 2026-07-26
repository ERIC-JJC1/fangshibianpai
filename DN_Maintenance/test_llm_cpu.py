#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
旧版 Qwen2.5 检修计划编排推理测试 - CPU版本。

LEGACY LLM-AS-PLANNER TEST:
该脚本保留早期让 LLM 直接输出 start_time_slot/duration/transfer_option
的测试模板。当前冻结主链路不是 end-to-end LLM planner；duration_h 是固定
任务输入，不是当前优化变量。
"""

import os
import sys
import json
import torch

sys.path.insert(0, '/tmp/user_pip/lib/python3.12/site-packages')

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


class SimpleLLMPlanner:
    """简化的LLM检修计划编排器"""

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
                trust_remote_code=True
            )

            if torch.cuda.is_available():
                self.model = self.model.to("cuda")
                print("   使用GPU推理")
            else:
                print("   使用CPU推理")

            self.model.eval()

            print(f"✅ 模型加载成功!")
            print(f"   参数数量: {sum(p.numel() for p in self.model.parameters())/1e9:.1f}B")

        except Exception as e:
            print(f"❌ 模型加载失败: {str(e)}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    def create_prompt(self, tasks):
        """创建检修计划编排的prompt"""
        task_desc = []
        for task in tasks:
            task_str = f"  - 任务{task['task_id']}: {task['task_type']} at feeder {task['feeder_id']}, "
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
1. 时间槽范围: 0-90 (共91个时间槽)
2. 持续时间应与任务要求一致
3. 优先处理高优先级任务
4. 尽量避免时间冲突

请直接输出JSON格式的调度计划:"""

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
            print(f"响应内容: {response[:200]}")

        return None

    def generate_schedule(self, tasks):
        """生成调度计划"""
        prompt = self.create_prompt(tasks)

        print("\n生成调度计划...")
        print(f"Prompt长度: {len(prompt)} 字符")

        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=1024, truncation=True)
        if torch.cuda.is_available():
            inputs = {k: v.to("cuda") for k, v in inputs.items()}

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

        device = "cuda" if torch.cuda.is_available() else "cpu"
        full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        response = full_response.replace(prompt, "").strip()

        print(f"响应长度: {len(response)} 字符")

        schedule = self.parse_response(response)

        return schedule, response, full_response


def main():
    """主函数"""
    model_path = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"

    print("=" * 70)
    print("      LLM检修计划编排测试")
    print("=" * 70)

    print("\n[1/2] 初始化LLM...")
    llm_planner = SimpleLLMPlanner(model_path)

    print("\n[2/2] 测试LLM推理能力...")

    tasks = [
        {"task_id": 1, "task_type": "node", "feeder_id": 1, "priority": 1, "duration_h": 8},
        {"task_id": 2, "task_type": "node", "feeder_id": 2, "priority": 2, "duration_h": 4},
        {"task_id": 3, "task_type": "node", "feeder_id": 1, "priority": 3, "duration_h": 6},
        {"task_id": 4, "task_type": "line", "feeder_id": 3, "priority": 1, "duration_h": 8},
        {"task_id": 5, "task_type": "node", "feeder_id": 2, "priority": 2, "duration_h": 4},
    ]

    print(f"\n测试任务:")
    for task in tasks:
        print(f"  - 任务{task['task_id']}: {task['task_type']} at feeder {task['feeder_id']}, "
              f"priority {task['priority']}, duration {task['duration_h']}h")

    schedule, response, full = llm_planner.generate_schedule(tasks)

    print("\n" + "=" * 70)
    print("LLM生成的调度计划:")
    print("=" * 70)

    if schedule:
        print("\n✅ 成功解析调度计划:")
        for item in schedule:
            print(f"  任务{item.get('task_id')}: 开始时间槽{item.get('start_time_slot')}, "
                  f"持续{item.get('duration')}h, 转供方案{item.get('transfer_option')}")

        print("\n原始响应:")
        print(response[:500])
    else:
        print("\n⚠️ 无法解析LLM响应")
        print(f"\n原始响应:\n{response[:1000]}")

    print("\n" + "=" * 70)
    print("测试完成!")
    print("=" * 70)


if __name__ == "__main__":
    main()
