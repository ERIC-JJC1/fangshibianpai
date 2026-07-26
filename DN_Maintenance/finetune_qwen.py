#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen2.5 专用微调脚本
使用正确的格式和稳定的训练参数
"""

import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForCausalLM


class QwenMaintenanceDataset(Dataset):
    def __init__(self, samples, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        prompt = sample.get('prompt', '')
        completion = sample.get('completion', '')

        # 使用Qwen2.5的对话格式
        messages = [
            {
                "role": "user",
                "content": prompt
            },
            {
                "role": "assistant",
                "content": completion
            }
        ]

        # 应用模板
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )

        # Tokenization
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        input_ids = encoding['input_ids'].squeeze()
        labels = input_ids.clone()

        # 找出assistant部分的开始位置
        assistant_start = "assistant\n\n"
        if assistant_start in text:
            assistant_pos = text.index(assistant_start) + len(assistant_start)
            assistant_tokens = self.tokenizer(text[assistant_pos:])['input_ids']
            assistant_start_idx = len(self.tokenizer(text[:assistant_pos])['input_ids'])
            # 只计算assistant部分的损失
            labels[:assistant_start_idx] = -100
        else:
            # 保守处理
            labels[:10] = -100

        return input_ids, labels


def train_epoch(model, dataloader, optimizer, device, epoch):
    model.train()
    total_loss = 0
    
    for batch_idx, (input_ids, labels) in enumerate(dataloader):
        input_ids = input_ids.to(device)
        labels = labels.to(device)

        outputs = model(input_ids=input_ids, labels=labels)
        loss = outputs.loss

        # 检查loss是否为nan
        if torch.isnan(loss):
            print(f"  ⚠️  Batch {batch_idx} 出现NaN损失，跳过")
            continue

        optimizer.zero_grad()
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

        if batch_idx % 20 == 0:
            print(f"  Batch {batch_idx}/{len(dataloader)}, Loss: {loss.item():.4f}")

    avg_loss = total_loss / len(dataloader) if len(dataloader) > 0 else 0
    print(f"  Epoch {epoch} 平均Loss: {avg_loss:.4f}")
    return avg_loss


def load_samples(train_file, max_samples=500):
    """加载和验证样本数据"""
    samples = []
    with open(train_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= max_samples:
                break
            try:
                sample = json.loads(line.strip())
                if sample.get('prompt') and sample.get('completion'):
                    # 验证completion是否为有效的JSON
                    try:
                        # 尝试解析completion
                        if isinstance(sample['completion'], str):
                            # 检查是否是JSON格式
                            json.loads(sample['completion'])
                    except:
                        print(f"  ⚠️  样本{i+1}的completion不是有效JSON，跳过")
                        continue
                    samples.append(sample)
            except Exception as e:
                print(f"  ⚠️  样本{i+1}解析错误: {e}")
                continue
    return samples


def find_latest_samples_file(samples_dir):
    """查找最新的samples_llm文件"""
    import glob
    sample_files = glob.glob(os.path.join(samples_dir, "samples_llm_*.jsonl"))
    if not sample_files:
        return None
    sample_files.sort(key=os.path.getmtime, reverse=True)
    return sample_files[0]

def main():
    data_dir = "/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance"
    model_path = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"
    samples_dir = os.path.join(data_dir, "llm_training_samples")
    
    train_file = find_latest_samples_file(samples_dir)
    if train_file is None:
        print("❌ 未找到样本文件！请先生成样本。")
        return
    
    output_dir = os.path.join(data_dir, "finetuned_model_qwen_improved")

    print("=" * 70)
    print("      Qwen2.5 专用微调脚本（改进版）")
    print("=" * 70)

    print(f"\n使用的样本文件: {train_file}")

    # 训练参数
    num_samples = 1000  # 使用1000个高质量样本
    epochs = 3
    batch_size = 1  # 减小batch_size避免OOM
    lr = 2e-6  # 非常小的学习率
    max_length = 512  # 减小序列长度

    print(f"\n训练配置:")
    print(f"  样本数: {num_samples}, 轮次: {epochs}, 批次: {batch_size}")
    print(f"  学习率: {lr}, 最大长度: {max_length}")
    print(f"  改进特性: 中文Prompt + 负荷曲线信息")

    print("\n[1/4] 加载Tokenizer和模型...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 使用bfloat16以获得更好的数值稳定性
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        trust_remote_code=True
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"  设备: {device}")
    print(f"  模型类型: {model.dtype}")

    print("\n[2/4] 加载和验证数据...")
    samples = load_samples(train_file, num_samples)
    print(f"  有效样本数: {len(samples)}")

    dataset = QwenMaintenanceDataset(samples, tokenizer, max_length)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    print(f"  批次数量: {len(dataloader)}")

    print("\n[3/4] 配置优化器...")
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    print("\n[4/4] 开始训练...")
    import time
    start = time.time()

    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")
        loss = train_epoch(model, dataloader, optimizer, device, epoch)

    elapsed = time.time() - start
    print(f"\n训练耗时: {elapsed/60:.1f} 分钟")

    print("\n保存模型...")
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    print("\n" + "=" * 70)
    print("✅ 微调完成!")
    print(f"   模型: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
