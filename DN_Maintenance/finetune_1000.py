#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLM微调脚本 - 1000样本完整训练
"""

import os
import sys
import json
import torch

sys.path.insert(0, '/tmp/user_pip/lib/python3.12/site-packages')

from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling


class MaintenanceDataset(Dataset):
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
    output_dir = os.path.join(data_dir, "finetuned_model_1000")

    print("=" * 70)
    print("       LLM微调 - 1000样本完整训练")
    print("=" * 70)

    num_samples = 1000
    epochs = 3

    print(f"样本数: {num_samples}")
    print(f"训练轮次: {epochs}")
    print(f"预计耗时: 12-18小时(CPU)")

    print("\n[1/5] 加载Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("\n[2/5] 加载模型...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float32,
        trust_remote_code=True
    )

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
    print(f"  有效样本: {len(samples)}")

    train_dataset = MaintenanceDataset(samples, tokenizer)

    print("\n[4/5] 配置训练...")
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=1,
        learning_rate=2e-4,
        logging_steps=50,
        save_steps=200,
        save_total_limit=2,
        warmup_steps=20,
        fp16=False,
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    print("\n[5/5] 开始训练...")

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

    print(f"\n总耗时: {elapsed/3600:.1f} 小时")

    print("\n保存模型...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    print("\n" + "=" * 70)
    print("✅ 微调完成!")
    print("=" * 70)


if __name__ == "__main__":
    main()
