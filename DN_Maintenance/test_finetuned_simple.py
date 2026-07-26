#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化版测试：直接比较原始LLM和微调LLM生成调度方案的能力
使用已有的样本数据
"""

import os
import sys
import json
import pickle
import random
import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class LLMComparator:
    """LLM比较器"""
    
    def __init__(self, base_model_path, finetuned_model_path):
        self.base_model_path = base_model_path
        self.finetuned_model_path = finetuned_model_path
        self.base_tokenizer = None
        self.base_model = None
        self.finetuned_tokenizer = None
        self.finetuned_model = None
        
    def load_models(self):
        """加载两个模型"""
        print("=" * 80)
        print("加载模型...")
        print("=" * 80)
        
        print("\n[1/2] 加载原始模型...")
        self.base_tokenizer = AutoTokenizer.from_pretrained(self.base_model_path, trust_remote_code=True)
        if self.base_tokenizer.pad_token is None:
            self.base_tokenizer.pad_token = self.base_tokenizer.eos_token
        
        self.base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_path,
            dtype=torch.bfloat16,
            trust_remote_code=True
        )
        
        if torch.cuda.is_available():
            self.base_model = self.base_model.to("cuda")
            print("  使用GPU")
        
        self.base_model.eval()
        print("  ✅ 原始模型加载成功")
        
        print("\n[2/2] 加载微调模型...")
        self.finetuned_tokenizer = AutoTokenizer.from_pretrained(self.finetuned_model_path, trust_remote_code=True)
        if self.finetuned_tokenizer.pad_token is None:
            self.finetuned_tokenizer.pad_token = self.finetuned_tokenizer.eos_token
        
        self.finetuned_model = AutoModelForCausalLM.from_pretrained(
            self.finetuned_model_path,
            dtype=torch.bfloat16,
            trust_remote_code=True
        )
        
        if torch.cuda.is_available():
            self.finetuned_model = self.finetuned_model.to("cuda")
            print("  使用GPU")
        
        self.finetuned_model.eval()
        print("  ✅ 微调模型加载成功")
    
    def create_prompt(self, tasks):
        """创建与训练时相同的prompt"""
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
    
    def generate_schedule(self, model, tokenizer, tasks):
        """生成调度方案"""
        prompt = self.create_prompt(tasks)
        
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = tokenizer(text, return_tensors="pt", max_length=1024, truncation=True)
        
        if torch.cuda.is_available():
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.2,
                do_sample=True,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = response.replace(text, "").strip()
        
        return response
    
    def parse_json(self, text):
        """解析JSON响应"""
        try:
            json_match = re.search(r'\[.*\]', text, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                if isinstance(result, list):
                    return result
        except:
            pass
        return None
    
    def validate_schedule(self, schedule, tasks):
        """验证调度方案的合理性"""
        if not schedule or not isinstance(schedule, list):
            return False
        
        task_ids = {t['task_id'] for t in tasks}
        schedule_task_ids = {item.get('task_id') for item in schedule}
        
        # 检查任务ID是否匹配
        if not task_ids.issubset(schedule_task_ids):
            return False
        
        # 检查关键字段
        required_fields = ['task_id', 'start_time_slot', 'duration', 'transfer_option']
        for item in schedule:
            for field in required_fields:
                if field not in item:
                    return False
        
        return True
    
    def compare_models(self, samples, num_tests=20):
        """比较两个模型"""
        print("\n" + "=" * 80)
        print(f"开始比较测试 (共 {num_tests} 个样本)")
        print("=" * 80)
        
        test_samples = random.sample(samples, min(num_tests, len(samples)))
        
        results = []
        base_valid = 0
        finetuned_valid = 0
        
        for i, sample in enumerate(test_samples):
            tasks = sample.get('tasks', [])
            heuristic_reward = sample.get('reward', 0)
            
            print(f"\n--- 样本 {i+1}/{num_tests} ---")
            print(f"  任务数: {len(tasks)}, 启发式奖励: {heuristic_reward:.2f}")
            
            # 原始模型
            base_response = self.generate_schedule(self.base_model, self.base_tokenizer, tasks)
            base_schedule = self.parse_json(base_response)
            base_is_valid = self.validate_schedule(base_schedule, tasks)
            
            if base_is_valid:
                base_valid += 1
                print(f"  原始模型: ✅ 有效JSON")
            else:
                print(f"  原始模型: ❌ 无效 (响应长度: {len(base_response)})")
            
            # 微调模型
            finetuned_response = self.generate_schedule(self.finetuned_model, self.finetuned_tokenizer, tasks)
            finetuned_schedule = self.parse_json(finetuned_response)
            finetuned_is_valid = self.validate_schedule(finetuned_schedule, tasks)
            
            if finetuned_is_valid:
                finetuned_valid += 1
                print(f"  微调模型: ✅ 有效JSON")
            else:
                print(f"  微调模型: ❌ 无效 (响应长度: {len(finetuned_response)})")
            
            results.append({
                'sample_id': i,
                'num_tasks': len(tasks),
                'heuristic_reward': heuristic_reward,
                'base_valid': base_is_valid,
                'finetuned_valid': finetuned_is_valid,
                'base_response_len': len(base_response),
                'finetuned_response_len': len(finetuned_response)
            })
        
        # 打印总结
        print("\n" + "=" * 80)
        print("                    📊 比较结果总结")
        print("=" * 80)
        
        print(f"\n测试样本数: {num_tests}")
        print(f"\n原始模型有效率: {base_valid}/{num_tests} ({base_valid/num_tests*100:.1f}%)")
        print(f"微调模型有效率: {finetuned_valid}/{num_tests} ({finetuned_valid/num_tests*100:.1f}%)")
        
        if base_valid > 0:
            improvement = (finetuned_valid - base_valid) / base_valid * 100
            print(f"\n微调模型有效率改进: {improvement:+.1f}%")
        
        if finetuned_valid > base_valid:
            print("\n🎉 微调模型胜出！有效率更高！")
        elif finetuned_valid == base_valid:
            print("\n🤝 两者持平")
        else:
            print("\n📉 原始模型略胜一筹")
        
        print("\n" + "=" * 80)
        
        return results


def main():
    data_dir = os.path.dirname(os.path.abspath(__file__))
    base_model_path = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"
    finetuned_model_path = os.path.join(data_dir, "finetuned_model_qwen")
    sample_file = os.path.join(data_dir, "llm_training_samples", "samples_raw_20260316_021958.pkl")
    
    print("=" * 80)
    print("         原始LLM vs 微调LLM - 简化版比较测试")
    print("=" * 80)
    
    print("\n[1/3] 加载样本数据...")
    with open(sample_file, 'rb') as f:
        samples = pickle.load(f)
    print(f"  加载了 {len(samples)} 个样本")
    
    print("\n[2/3] 初始化比较器...")
    comparator = LLMComparator(base_model_path, finetuned_model_path)
    comparator.load_models()
    
    print("\n[3/3] 开始比较测试...")
    results = comparator.compare_models(samples, num_tests=20)
    
    print("\n测试完成!")


if __name__ == "__main__":
    main()
