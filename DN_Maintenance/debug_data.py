#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据调试脚本 - 检查样本数据和处理过程
"""

import json
import torch
from transformers import AutoTokenizer


def debug_data():
    data_dir = "/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance"
    model_path = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"
    train_file = f"{data_dir}/llm_training_samples/samples_llm_20260316_021958.jsonl"
    
    print("加载Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print("\n检查样本数据...")
    samples = []
    with open(train_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 10:  # 只检查前10个样本
                break
            try:
                sample = json.loads(line.strip())
                prompt = sample.get('prompt', '')
                completion = sample.get('completion', '')
                
                print(f"\n样本{i+1}:")
                print(f"  Prompt长度: {len(prompt)}")
                print(f"  Completion长度: {len(completion)}")
                print(f"  Prompt前50字符: {prompt[:50]}...")
                print(f"  Completion前50字符: {completion[:50]}...")
                
                # 检查tokenization
                prompt_tokens = tokenizer(prompt)['input_ids']
                completion_tokens = tokenizer(completion)['input_ids']
                print(f"  Prompt token数: {len(prompt_tokens)}")
                print(f"  Completion token数: {len(completion_tokens)}")
                
                # 检查完整文本
                text = prompt + "\n" + completion + tokenizer.eos_token
                full_tokens = tokenizer(text)['input_ids']
                print(f"  完整文本token数: {len(full_tokens)}")
                
                samples.append(sample)
                
            except Exception as e:
                print(f"  错误: {e}")
    
    print(f"\n成功加载 {len(samples)} 个样本")


if __name__ == "__main__":
    debug_data()
