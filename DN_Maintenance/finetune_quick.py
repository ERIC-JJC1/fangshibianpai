#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLM快速微调脚本 - CPU版本
使用较少样本进行快速训练验证
"""

import os
import sys
import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling

sys.path.insert(0, '/tmp/user_pip/lib/python3.12/site-packages')


class MaintenanceDataset(Dataset):
    """检修计划数据集"""

    def __init__(self, samples, tokenizer, max_length=384):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        prompt = sample.get('prompt', '')[:200]
        completion = sample.get('completion', '')[:150]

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

        try:
            prompt_len = len(self.tokenizer(prompt)['input_ids'])
            labels[:prompt_len] = -100
        except:
            labels[:10] = -100

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }


def main():
    data_dir = "/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance"
    model_path = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"
    train_file = os.path.join(data_dir, "llm_training_samples", "samples_llm_20260316_021958.jsonl")
    output_dir = os.path.join(data_dir, "finetuned_model_quick")

    print("=" * 70)
    print("       LLM快速微调 - CPU版本")
    print("=" * 70)

    num_samples = 200
    epochs = 2

    print(f"使用 {num_samples} 个样本训练 {epochs} 轮")

    print("\n[1/5] 加载Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("  加载成功")

    print("\n[2/5] 加载模型...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float32,
        trust_remote_code=True
    )
    print(f"  参数数量: {sum(p.numel() for p in model.parameters())/1e9:.1f}B")

    print("\n[3/5] 加载数据...")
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
    print(f"  加载了 {len(samples)} 个样本")

    train_dataset = MaintenanceDataset(samples, tokenizer)

    print("\n[4/5] 配置训练...")
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=1,
        learning_rate=3e-4,
        logging_steps=20,
        save_steps=100,
        save_total_limit=1,
        warmup_steps=5,
        fp16=False,
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    print("\n[5/5] 开始训练...")
    print(f"  设备: CPU")
    print(f"  样本数: {len(samples)}")
    print(f"  轮次: {epochs}")

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )

    import time
    start = time.time()
    trainer.train()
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
