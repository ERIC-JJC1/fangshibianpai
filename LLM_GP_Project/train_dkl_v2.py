import torch
import gpytorch
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import os

# --- 配置 ---
DATA_PATH = "dataset_multitask_v4.csv"
# 请确认这个路径是正确的
MODEL_NAME = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"
SAVE_PATH = "checkpoints/qwen_dkl_v1.pth"
BATCH_SIZE = 8  # 显存不够可调小
EPOCHS = 100
LR = 1e-3       # 稍微调大一点学习率，GP收敛通常需要

# 1. 准备数据 (Features Extraction)
def extract_features(csv_file, model_name):
    print("⏳ 正在预提取 LLM 特征 (这可能需要几分钟)...")
    df = pd.read_csv(csv_file)
    
    prompts = df['prompt'].tolist()
    targets = df['min_voltage'].values.astype(np.float32)
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    
    # LLM 用 float16 跑推理（省显存）
    model = AutoModelForCausalLM.from_pretrained(
        model_name, trust_remote_code=True, torch_dtype=torch.float16, device_map="auto"
    )
    model.eval()
    
    features = []
    # 提取特征时的 batch_size，显存不够改小
    extract_batch_size = 16 
    
    with torch.no_grad():
        for i in tqdm(range(0, len(prompts), extract_batch_size)):
            batch_texts = prompts[i : i+extract_batch_size]
            inputs = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(model.device)
            
            outputs = model(**inputs, output_hidden_states=True)
            last_hidden = outputs.hidden_states[-1]
            
            # Mean Pooling
            mask = inputs.attention_mask.unsqueeze(-1)
            feats = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1)
            
            # === 关键修改：提取完立刻转为 float32 ===
            features.append(feats.float().cpu())
            
    # 拼接并确保是 float32
    return torch.cat(features).float(), torch.tensor(targets).float()

# 2. 定义 GP 模型 (GPyTorch)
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

# 3. 训练流程
def train():
    os.makedirs("checkpoints", exist_ok=True)
    
    # Step A: 提取特征
    train_x, train_y = extract_features(DATA_PATH, MODEL_NAME)
    print(f"特征提取完毕: X shape={train_x.shape}, Y shape={train_y.shape}, dtype={train_x.dtype}")
    
    # 归一化 Target
    y_mean, y_std = train_y.mean(), train_y.std()
    train_y_norm = (train_y - y_mean) / (y_std + 1e-6)
    
    dataset = TensorDataset(train_x, train_y_norm)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # Step B: 初始化 GP
    # 随机选取 500 个诱导点 (Inducing Points)
    # 确保诱导点也是 float32
    inducing_idx = torch.randperm(len(train_x))[:500]
    inducing_points = train_x[inducing_idx].clone()
    
    model = GPModel(inducing_points).cuda()
    likelihood = gpytorch.likelihoods.GaussianLikelihood().cuda()
    
    model.train()
    likelihood.train()
    
    optimizer = torch.optim.Adam([
        {'params': model.parameters()},
        {'params': likelihood.parameters()},
    ], lr=LR)
    
    mll = gpytorch.mlls.VariationalELBO(likelihood, model, num_data=len(train_y))
    
    print("🚀 开始训练 GP 层...")
    
    # === 关键修改：增加 Jitter 设置，防止数值不稳 ===
    with gpytorch.settings.cholesky_jitter(1e-5):
        for epoch in range(EPOCHS):
            total_loss = 0
            for x_batch, y_batch in loader:
                x_batch, y_batch = x_batch.cuda(), y_batch.cuda()
                optimizer.zero_grad()
                output = model(x_batch)
                loss = -mll(output, y_batch)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                
            print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {total_loss/len(loader):.4f}")
        
    # 保存
    torch.save({
        'model': model.state_dict(),
        'likelihood': likelihood.state_dict(),
        'y_mean': y_mean,
        'y_std': y_std
    }, SAVE_PATH)
    print(f"✅ 训练完成！模型已保存至 {SAVE_PATH}")

if __name__ == "__main__":
    train()