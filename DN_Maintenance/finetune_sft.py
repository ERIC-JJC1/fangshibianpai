#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLM监督微调脚本
使用Qwen2.5-1.5B进行SFT训练
"""

import os
import sys
import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling

sys.path.insert(0, '/tmp/user_pip/lib/python3.12/site-packages')

os.environ['MPLBACKEND'] = 'Agg'
from unittest.mock import Mock
sys.modules['matplotlib'] = Mock()


class MaintenanceDataset(Dataset):
    """检修计划数据集"""

    def __init__(self, data_file, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []

        print(f"加载数据: {data_file}")
        with open(data_file, 'r', encoding='utf-8') as f:
            for line in f:
                sample = json.loads(line.strip())
                if sample.get('prompt') and sample.get('completion'):
                    self.samples.append(sample)

        print(f"加载了 {len(self.samples)} 个有效样本")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        prompt = sample.get('prompt', '')
        completion = sample.get('completion', '')

        text = prompt + "\n" + completion + self.tokenizer.eos_token

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        input_ids = encoding['input_ids'].squeeze()
        attention_mask = encoding['attention_mask'].squeeze()

        labels = input_ids.clone()
        prompt_len = len(self.tokenizer(prompt)['input_ids'])
        labels[:prompt_len] = -100

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }


def main():
    data_dir = "/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance"
    model_path = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"
    train_file = os.path.join(data_dir, "llm_training_samples", "samples_llm_20260316_021958.jsonl")
    output_dir = os.path.join(data_dir, "finetuned_model")

    print("=" * 70)
    print("       LLM监督微调(SFT) - 配电网检修计划编排")
    print("=" * 70)
    print(f"模型: {model_path}")
    print(f"训练数据: {train_file}")
    print(f"输出目录: {output_dir}")

    os.makedirs(output_dir, exist_ok=True)

    print("\n[1/5] 加载Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("  Tokenizer加载成功")

    print("\n[2/5] 加载基础模型...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float32,
        trust_remote_code=True
    )
    model.print_trainable_parameters()
    print("  模型加载成功")

    print("\n[3/5] 准备数据集...")
    train_dataset = MaintenanceDataset(train_file, tokenizer, max_length=512)
    print(f"  训练集大小: {len(train_dataset)}")

    print("\n[4/5] 配置训练参数...")
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=1,
        learning_rate=2e-4,
        logging_steps=10,
        save_steps=100,
        save_total_limit=2,
        warmup_steps=10,
        fp16=False,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        gradient_accumulation_steps=4,
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )

    print("\n[5/5] 开始训练...")
    print(f"  训练轮次: 3")
    print(f"  批次大小: 1 (梯度累积: 4)")
    print(f"  学习率: 2e-4")

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )

    trainer.train()

    print("\n保存模型...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    print("\n" + "=" * 70)
    print("✅ 微调完成!")
    print(f"   模型已保存到: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
