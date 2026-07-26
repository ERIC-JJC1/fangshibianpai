#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化的LLM微调脚本 - 不使用Trainer
直接使用PyTorch进行训练
"""

import os
import sys
import json
import torch

sys.path.insert(0, '/tmp/user_pip/lib/python3.12/site-packages')

from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForCausalLM


class MaintenanceDataset(Dataset):
    def __init__(self, samples, tokenizer, max_length=256):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        prompt = sample.get('prompt', '')[:120]
        completion = sample.get('completion', '')[:100]

        text = prompt + "\n" + completion + self.tokenizer.eos_token

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        input_ids = encoding['input_ids'].squeeze()
        labels = input_ids.clone()

        try:
            prompt_len = len(self.tokenizer(prompt)['input_ids'])
            labels[:prompt_len] = -100
        except:
            labels[:5] = -100

        return input_ids, labels


def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0
    for batch_idx, (input_ids, labels) in enumerate(dataloader):
        input_ids = input_ids.to(device)
        labels = labels.to(device)

        outputs = model(input_ids=input_ids, labels=labels)
        loss = outputs.loss

        optimizer.zero_grad()
        loss.backward()
        # 添加梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

        if batch_idx % 50 == 0:
            print(f"  Batch {batch_idx}/{len(dataloader)}, Loss: {loss.item():.4f}")

    return total_loss / len(dataloader)


def main():
    data_dir = "/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance"
    model_path = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"
    train_file = os.path.join(data_dir, "llm_training_samples", "samples_llm_20260316_021958.jsonl")
    output_dir = os.path.join(data_dir, "finetuned_model_simple")

    print("=" * 70)
    print("       LLM微调 - 简化版本")
    print("=" * 70)

    num_samples = 500
    epochs = 2
    batch_size = 1  # 保持为1以最小化内存使用
    lr = 1e-5  # 降低学习率以避免梯度爆炸

    print(f"样本数: {num_samples}, 轮次: {epochs}, 批次: {batch_size}")

    print("\n[1/4] 加载Tokenizer和模型...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.float16,
        trust_remote_code=True
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"  设备: {device}")

    print("\n[2/4] 加载数据...")
    samples = []
    with open(train_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= num_samples:
                break
            try:
                sample = json.loads(line.strip())
                if sample.get('prompt') and sample.get('completion'):
                    samples.append(sample)
            except:
                continue

    dataset = MaintenanceDataset(samples, tokenizer)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    print(f"  样本数: {len(dataset)}, 批次: {len(dataloader)}")

    print("\n[3/4] 配置优化器...")
    optimizer = AdamW(model.parameters(), lr=lr)

    print("\n[4/4] 开始训练...")
    import time
    start = time.time()

    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        loss = train_epoch(model, dataloader, optimizer, device)
        print(f"  Epoch平均Loss: {loss:.4f}")

    elapsed = time.time() - start
    print(f"\n训练耗时: {elapsed/60:.1f} 分钟")

    print("\n保存模型...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    print("\n" + "=" * 70)
    print("✅ 微调完成!")
    print(f"   模型: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
