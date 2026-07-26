import torch
import gpytorch
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
import matplotlib.pyplot as plt
import os

# --- 配置 ---
# 必须和训练时完全一致！
MODEL_PATH = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"
CHECKPOINT_PATH = "checkpoints/qwen_dkl_v1.pth"
DATA_PATH = "dataset_multitask_v4.csv"

# 定义模型结构 (必须和训练代码一致)
class GPModel(gpytorch.models.ApproximateGP):
    def __init__(self, inducing_points):
        variational_distribution = gpytorch.variational.CholeskyVariationalDistribution(inducing_points.size(0))
        variational_strategy = gpytorch.variational.VariationalStrategy(
            self, inducing_points, variational_distribution, learn_inducing_locations=True
        )
        super().__init__(variational_strategy)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)

def evaluate():
    print("🚀 开始加载模型进行评估...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. 加载 Checkpoint
    state_dict = torch.load(CHECKPOINT_PATH)
    y_mean = state_dict['y_mean']
    y_std = state_dict['y_std']
    print(f"   -> 数据统计: Mean={y_mean:.4f}, Std={y_std:.4f}")
    
    # 2. 恢复 GP 模型
    # 注意：我们需要 dummy inducing points 来初始化，然后加载参数
    dummy_inducing = torch.zeros(500, 1536) # Qwen 1.5B dim is 1536
    model = GPModel(dummy_inducing)
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    
    model.load_state_dict(state_dict['model'])
    likelihood.load_state_dict(state_dict['likelihood'])
    
    model.to(device).eval()
    likelihood.to(device).eval()
    
    # 3. 加载 Qwen (仅用于提取特征)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    llm = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, trust_remote_code=True, torch_dtype=torch.float16, device_map="auto"
    )
    llm.eval()
    
    # 4. 挑选几个测试样本 (包含成功和失败的)
    df = pd.read_csv(DATA_PATH)
    # 随机挑 5 条成功的，5 条失败的
    test_samples = pd.concat([
        df[df['converged']==1].sample(5),
        df[df['converged']==0].sample(5)
    ])
    
    print("\n🔍 --- 预测结果展示 ---")
    print(f"{'True Voltage':<15} | {'Pred Mean':<15} | {'Uncertainty (Std)':<20} | {'Prompt Snippet'}")
    print("-" * 100)
    
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        for _, row in test_samples.iterrows():
            text = row['prompt']
            true_val = row['min_voltage']
            
            # (A) 提取特征
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(device)
            outputs = llm(**inputs, output_hidden_states=True)
            last_hidden = outputs.hidden_states[-1]
            mask = inputs.attention_mask.unsqueeze(-1)
            # Mean Pooling
            feat = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1)
            feat = feat.float() # 转 float32
            
            # (B) GP 预测
            observed_pred = likelihood(model(feat))
            
            # (C) 反归一化
            # pred_mean_norm = observed_pred.mean
            # pred_mean_real = pred_mean_norm * y_std + y_mean
            # 简化写法：
            pred_dist = observed_pred
            lower, upper = pred_dist.confidence_region()
            
            # 还原到真实电压值
            pred_val = pred_dist.mean.item() * y_std + y_mean
            pred_std = pred_dist.stddev.item() * y_std # 标准差也要缩放
            
            # 打印
            snippet = text[:50] + "..."
            print(f"{true_val:.4f}          | {pred_val:.4f}          | {pred_std:.4f}               | {snippet}")

if __name__ == "__main__":
    evaluate()