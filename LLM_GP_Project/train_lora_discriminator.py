#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
端到端LoRA微调LLM作为判别器
直接微调Qwen2.5-1.5B-Instruct作为判别器
使用LoRA（Low-Rank Adaptation）进行高效微调
"""

import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    get_scheduler
)
from peft import LoraConfig, get_peft_model
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import os
import sys

# ==========================================
# 1. 全局配置
# ==========================================
DATA_PATH = "../dataset_multitask_v4.csv"
MODEL_PATH = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"
OUTPUT_DIR = "checkpoints/lora_discriminator"

# 训练超参数
BATCH_SIZE = 8
EPOCHS = 3
LEARNING_RATE = 2e-4
MAX_SEQ_LEN = 128
GRADIENT_ACCUMULATION_STEPS = 4

# LoRA配置
LORA_R = 8
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

os.makedirs(OUTPUT_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔥 正在使用设备: {device}")

# ==========================================
# 2. 数据集定义
# ==========================================
class DiscriminatorDataset(Dataset):
    def __init__(self, df, tokenizer, max_len=MAX_SEQ_LEN):
        self.prompts = df['prompt'].tolist()
        self.converged = df['converged'].values.astype(np.float32)
        self.min_voltage = df['min_voltage'].values.astype(np.float32)
        self.tokenizer = tokenizer
        self.max_len = max_len
        
    def __len__(self):
        return len(self.prompts)
    
    def __getitem__(self, idx):
        prompt = self.prompts[idx]
        converged = self.converged[idx]
        min_voltage = self.min_voltage[idx]
        
        # 计算综合评分
        # 收敛 + 电压（归一化到[0,1]范围）
        normalized_voltage = np.clip((min_voltage - 0.9) / 0.15, 0.0, 1.0) if converged == 1 else 0.0
        combined_score = converged * 0.8 + normalized_voltage * 0.2
        
        return {
            'prompt': prompt,
            'converged': torch.tensor(converged, dtype=torch.float32),
            'min_voltage': torch.tensor(min_voltage, dtype=torch.float32),
            'score': torch.tensor(combined_score, dtype=torch.float32)
        }

def collate_fn(batch, tokenizer, max_len=MAX_SEQ_LEN):
    prompts = [item['prompt'] for item in batch]
    converged = torch.stack([item['converged'] for item in batch])
    min_voltage = torch.stack([item['min_voltage'] for item in batch])
    scores = torch.stack([item['score'] for item in batch])
    
    encodings = tokenizer(
        prompts,
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors='pt'
    )
    
    return {
        'input_ids': encodings['input_ids'],
        'attention_mask': encodings['attention_mask'],
        'converged': converged,
        'min_voltage': min_voltage,
        'score': scores
    }

# ==========================================
# 3. 模型定义
# ==========================================
class LoraDiscriminator(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
        self.hidden_size = base_model.config.hidden_size
        
        # 评分头
        self.score_head = nn.Sequential(
            nn.Linear(self.hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1)
        )
        
        # 收敛分类头
        self.converge_head = nn.Sequential(
            nn.Linear(self.hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
        
        # 电压回归头
        self.voltage_head = nn.Sequential(
            nn.Linear(self.hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1)
        )
    
    def forward(self, input_ids, attention_mask):
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True
        )
        
        # 提取 <[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]> hidden state，取 mean pooling
        last_hidden = outputs.hidden_states[-1]
        mask = attention_mask.unsqueeze(-1)
        pooled_output = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1)
        
        # 转换到 float32，因为评分头在 float32 上更稳定
        pooled_output = pooled_output.to(torch.float32)
        
        # 预测
        score = self.score_head(pooled_output).squeeze(-1)
        converged = self.converge_head(pooled_output).squeeze(-1)
        voltage = self.voltage_head(pooled_output).squeeze(-1)
        
        return score, converged, voltage

# ==========================================
# 4. 训练函数
# ==========================================
def train():
    print("=" * 60)
    print("     端到端LoRA微调LLM判别器")
    print("=" * 60)
    
    # 1. 加载数据
    print(f"\n📊 加载数据: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print(f"   总样本数: {len(df)}")
    print(f"   成功样本: {(df['converged'] == 1).sum()}")
    print(f"   失败样本: {(df['converged'] == 0).sum()}")
    
    # 2. 划分训练/验证集
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
    print(f"\n📊 训练集: {len(train_df)}, 验证集: {len(val_df)}")
    
    # 3. 加载tokenizer和model
    print(f"\n🤖 加载模型: {MODEL_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32
    )
    base_model = base_model.to(device)
    
    # 4. 配置LoRA
    print("\n🔧 配置LoRA...")
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    base_model = get_peft_model(base_model, lora_config)
    base_model.print_trainable_parameters()
    
    # 5. 创建完整模型
    model = LoraDiscriminator(base_model)
    model = model.to(device)
    
    # 6. 创建数据集和dataloader
    train_dataset = DiscriminatorDataset(train_df, tokenizer)
    val_dataset = DiscriminatorDataset(val_df, tokenizer)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=lambda x: collate_fn(x, tokenizer)
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=lambda x: collate_fn(x, tokenizer)
    )
    
    # 7. 优化器和调度器
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    
    num_training_steps = len(train_loader) * EPOCHS // GRADIENT_ACCUMULATION_STEPS
    lr_scheduler = get_scheduler(
        name="cosine",
        optimizer=optimizer,
        num_warmup_steps=num_training_steps // 10,
        num_training_steps=num_training_steps
    )
    
    # 8. 损失函数
    score_loss_fn = nn.MSELoss()
    converge_loss_fn = nn.BCELoss()
    voltage_loss_fn = nn.MSELoss()
    
    # 9. 训练循环
    print(f"\n🚀 开始训练...")
    best_val_loss = float('inf')
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for step, batch in enumerate(progress_bar):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            target_score = batch['score'].to(device)
            target_converged = batch['converged'].to(device)
            target_voltage = batch['min_voltage'].to(device)
            
            # 前向传播
            pred_score, pred_converged, pred_voltage = model(input_ids, attention_mask)
            
            # 计算损失
            loss_score = score_loss_fn(pred_score, target_score)
            loss_converge = converge_loss_fn(pred_converged, target_converged)
            
            # 只对成功样本计算电压损失
            success_mask = (target_converged == 1)
            if success_mask.sum() > 0:
                loss_voltage = voltage_loss_fn(pred_voltage[success_mask], target_voltage[success_mask])
            else:
                loss_voltage = 0.0
            
            # 综合损失
            loss = loss_score * 0.5 + loss_converge * 0.3 + loss_voltage * 0.2
            
            # 反向传播
            loss = loss / GRADIENT_ACCUMULATION_STEPS
            loss.backward()
            
            if (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
            
            total_loss += loss.item() * GRADIENT_ACCUMULATION_STEPS
            progress_bar.set_postfix({'loss': f'{loss.item() * GRADIENT_ACCUMULATION_STEPS:.4f}'})
        
        avg_train_loss = total_loss / len(train_loader)
        
        # 验证
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                target_score = batch['score'].to(device)
                target_converged = batch['converged'].to(device)
                target_voltage = batch['min_voltage'].to(device)
                
                pred_score, pred_converged, pred_voltage = model(input_ids, attention_mask)
                
                loss_score = score_loss_fn(pred_score, target_score)
                loss_converge = converge_loss_fn(pred_converged, target_converged)
                
                success_mask = (target_converged == 1)
                if success_mask.sum() > 0:
                    loss_voltage = voltage_loss_fn(pred_voltage[success_mask], target_voltage[success_mask])
                else:
                    loss_voltage = 0.0
                
                loss = loss_score * 0.5 + loss_converge * 0.3 + loss_voltage * 0.2
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        print(f"  Train Loss: {avg_train_loss:.4f}")
        print(f"  Val Loss:   {avg_val_loss:.4f}")
        
        # 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_path = os.path.join(OUTPUT_DIR, "best_model")
            print(f"\n💾 保存最佳模型到: {save_path}")
            
            # 保存LoRA权重
            base_model.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)
            
            # 保存评分头
            torch.save({
                'score_head': model.score_head.state_dict(),
                'converge_head': model.converge_head.state_dict(),
                'voltage_head': model.voltage_head.state_dict()
            }, os.path.join(save_path, "heads.pth"))
    
    print("\n🎉 训练完成!")
    print(f"最佳验证损失: {best_val_loss:.4f}")

if __name__ == "__main__":
    train()
