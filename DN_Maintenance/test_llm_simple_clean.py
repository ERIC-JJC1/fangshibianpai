#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完全简洁的测试脚本 - 不需要Mock任何东西！
"""

import os
import sys

# 添加我们的包路径（新安装的transformers在这里）
sys.path.insert(0, '/tmp/user_pip/lib/python3.12/site-packages')

print("=" * 70)
print("   transformers 4.35.0 + Qwen2.5 测试 (Clean Version)")
print("=" * 70)

print("\n[1] 导入torch...")
import torch
print(f"✅ torch {torch.__version__}")

print("\n[2] 导入transformers...")
from transformers import AutoTokenizer, AutoModelForCausalLM
print(f"✅ transformers 导入成功")

# 检查模型路径
model_path = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"

print(f"\n[3] 检查模型路径: {model_path}")
if not os.path.exists(model_path):
    print(f"❌ 模型不存在！")
    sys.exit(1)
print(f"✅ 模型存在")

print(f"\n[4] 加载tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_path)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
print(f"✅ tokenizer加载成功")

print(f"\n[5] 加载model (CPU, float32)...")
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float32,
    low_cpu_mem_usage=False
)
model.eval()
print(f"✅ model加载成功!")
print(f"   参数: {sum(p.numel() for p in model.parameters())/1e9:.1f}B")

# 测试推理
print(f"\n[6] 测试推理...")
test_prompt = "Hello, this is a test of Qwen2.5 model!"
inputs = tokenizer(test_prompt, return_tensors="pt")

with torch.no_grad():
    outputs = model(**inputs, output_hidden_states=True)

print(f"✅ 推理成功!")
print(f"   输出形状: {outputs.logits.shape}")
print(f"   隐藏层数: {len(outputs.hidden_states)}")

# 特征提取
last_hidden = outputs.hidden_states[-1]
mask = inputs.attention_mask.unsqueeze(-1)
feats = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1)
print(f"   特征形状: {feats.shape}")
print(f"   特征均值: {feats.mean().item():.4f}")

print(f"\n" + "="*70)
print(f"🎉🎉🎉 完全成功！真实LLM已成功接入！🎉🎉🎉")
print(f"="*70)
