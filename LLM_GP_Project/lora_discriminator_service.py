#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LoRA微调后的判别器推理服务
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import os

class LoraDiscriminator(nn.Module):
    """与训练时相同的模型架构"""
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
        
        # 提取 last hidden state，取 mean pooling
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


class LoraDiscriminatorService:
    """LoRA判别器推理服务"""
    
    def __init__(self, model_path, base_model_path=None):
        """
        初始化服务
        Args:
            model_path: LoRA微调后的模型路径
            base_model_path: 基础模型路径（可选，默认与训练时相同）
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🔥 正在使用设备: {self.device}")
        
        # 默认基础模型路径
        if base_model_path is None:
            base_model_path = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"
        
        # 加载tokenizer
        print(f"📄 加载tokenizer: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # 加载基础模型 + LoRA权重
        print(f"🤖 加载模型: {base_model_path}")
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32
        )
        base_model = base_model.to(self.device)
        
        print(f"🔧 加载LoRA权重: {model_path}")
        self.base_model = PeftModel.from_pretrained(base_model, model_path)
        self.base_model.eval()
        
        # 创建完整模型
        self.model = LoraDiscriminator(self.base_model)
        self.model = self.model.to(self.device)
        
        # 加载评分头权重
        heads_path = os.path.join(model_path, "heads.pth")
        if os.path.exists(heads_path):
            print(f"📦 加载评分头: {heads_path}")
            heads_state = torch.load(heads_path, map_location=self.device)
            self.model.score_head.load_state_dict(heads_state['score_head'])
            self.model.converge_head.load_state_dict(heads_state['converge_head'])
            self.model.voltage_head.load_state_dict(heads_state['voltage_head'])
        
        self.model.eval()
        print("✅ LoRA判别器服务初始化完成")
    
    def predict(self, prompts, max_len=128):
        """
        批量预测
        Args:
            prompts: 提示文本列表
            max_len: 最大序列长度
        Returns:
            scores: 综合评分列表
            converged_probs: 收敛概率列表
            voltages: 电压预测列表
        """
        if isinstance(prompts, str):
            prompts = [prompts]
        
        encodings = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors='pt'
        )
        
        input_ids = encodings['input_ids'].to(self.device)
        attention_mask = encodings['attention_mask'].to(self.device)
        
        with torch.no_grad():
            scores, converged_probs, voltages = self.model(input_ids, attention_mask)
        
        return (
            scores.cpu().numpy(),
            converged_probs.cpu().numpy(),
            voltages.cpu().numpy()
        )
    
    def predict_single(self, prompt, max_len=128):
        """
        单个预测
        Args:
            prompt: 提示文本
            max_len: 最大序列长度
        Returns:
            score: 综合评分
            converged_prob: 收敛概率
            voltage: 电压预测
        """
        scores, converged_probs, voltages = self.predict([prompt], max_len)
        return float(scores[0]), float(converged_probs[0]), float(voltages[0])


if __name__ == "__main__":
    # 测试代码
    import sys
    
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
    else:
        model_path = "checkpoints/lora_discriminator/best_model"
    
    if not os.path.exists(model_path):
        print(f"❌ 模型路径不存在: {model_path}")
        print("请先运行 train_lora_discriminator.py 训练模型")
        sys.exit(1)
    
    service = LoraDiscriminatorService(model_path)
    
    # 测试样本
    test_prompts = [
        "Grid:Load=0.62x,PV=0.90x || TT001:Line_94(Len:0.3km,R:0.04,Fdr2) || ActT001:Close_Tie_144",
        "Grid:Load=0.66x,PV=0.80x || TT001:Line_22(Len:0.3km,R:0.05,Fdr2) & TT002:Line_47(Len:1.5km,R:0.25,Fdr1) || ActT001:Close_Tie_48 & ActT002:Close_Tie_107"
    ]
    
    print("\n🔍 测试预测:")
    scores, converged_probs, voltages = service.predict(test_prompts)
    
    for i, prompt in enumerate(test_prompts):
        print(f"\n样本 {i+1}:")
        print(f"  Prompt: {prompt[:80]}...")
        print(f"  Score: {scores[i]:.4f}")
        print(f"  Converged: {converged_probs[i]:.4f}")
        print(f"  Voltage: {voltages[i]:.4f}")
