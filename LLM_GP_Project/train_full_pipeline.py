import torch
import torch.nn as nn
import gpytorch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score
import os
import sys

# ==========================================
# 1. 全局配置 (Configuration)
# ==========================================
DATA_PATH = "dataset_multitask_v4.csv"
# 你的本地模型路径
MODEL_PATH = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"
CHECKPOINT_DIR = "checkpoints"

# 训练超参数
BATCH_SIZE = 16       # 显存不够改小 (如 4 或 8)
EXTRACT_BATCH_SIZE = 32 # 提取特征时的 Batch Size
EPOCHS_CLS = 50       # 分类器训练轮数
EPOCHS_GP = 100        # 回归器训练轮数 (建议多训一会)
LR_CLS = 1e-3
LR_GP = 1e-2          # GP 通常需要稍大的学习率

# 自动创建目录
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔥 正在使用设备: {device}")

# ==========================================
# 2. 模型定义 (Model Definitions)
# ==========================================

# --- A. 分类器模型 (判别是否收敛) ---
class BinaryClassifier(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.head(x).squeeze()

# --- B. 回归器模型 (DKL - GPyTorch) ---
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

# ==========================================
# 3. 核心工具函数 (Utils)
# ==========================================

def extract_all_features():
    """
    一次性提取所有数据的特征，避免重复加载 LLM
    返回: (Features, Labels_Converged, Labels_Voltage)
    """
    if not os.path.exists(DATA_PATH):
        print(f"❌ 错误：找不到数据文件 {DATA_PATH}，请先运行 data_factory.py")
        sys.exit(1)
        
    print(f"⏳ [Step 1/3] 正在加载 Qwen 模型以提取特征 (路径: {MODEL_PATH})...")
    
    # 加载 Tokenizer 和 Model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    
    # 使用 float16 节省显存用于推理
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, trust_remote_code=True, dtype=torch.float16, device_map="auto"
    )
    model.eval()
    
    # 读取数据
    df = pd.read_csv(DATA_PATH)
    print(f"   -> 数据集大小: {len(df)}")
    
    prompts = df['prompt'].tolist()
    y_conv = df['converged'].values.astype(np.float32)
    y_volt = df['min_voltage'].values.astype(np.float32)
    
    features = []
    
    with torch.no_grad():
        for i in tqdm(range(0, len(prompts), EXTRACT_BATCH_SIZE), desc="Feature Extraction"):
            batch_texts = prompts[i : i+EXTRACT_BATCH_SIZE]
            inputs = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(model.device)
            
            outputs = model(**inputs, output_hidden_states=True)
            last_hidden = outputs.hidden_states[-1]
            
            # Mean Pooling
            mask = inputs.attention_mask.unsqueeze(-1)
            feats = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1)
            
            # 关键：转为 float32 并移到 CPU 以防显存爆炸
            features.append(feats.float().cpu())
            
    # 清理显存 (释放 LLM)
    del model
    del tokenizer
    torch.cuda.empty_cache()
    print("   -> 特征提取完成，已释放 LLM 显存。")
    
    return torch.cat(features), torch.tensor(y_conv), torch.tensor(y_volt)

# ==========================================
# 4. 训练流程 (Training Pipelines)
# ==========================================

def train_classifier(X, y):
    print("\n🚀 [Step 2/3] 开始训练生存判别器 (Classifier)...")
    
    # 划分数据集
    split = int(0.8 * len(X))
    train_ds = TensorDataset(X[:split], y[:split])
    val_ds = TensorDataset(X[split:], y[split:])
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
    
    model = BinaryClassifier(X.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR_CLS)
    criterion = nn.BCELoss()
    
    best_acc = 0.0
    
    for epoch in range(EPOCHS_CLS):
        model.train()
        total_loss = 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        # 验证
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for bx, by in val_loader:
                bx = bx.to(device)
                pred = model(bx)
                all_preds.extend((pred > 0.5).cpu().numpy())
                all_labels.extend(by.numpy())
        
        acc = accuracy_score(all_labels, all_preds)
        print(f"   Ep {epoch+1}/{EPOCHS_CLS} | Loss: {total_loss/len(train_loader):.4f} | Val Acc: {acc:.4f}")
        
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "classifier_best.pth"))
            
    print(f"✅ 分类器训练完成！最佳准确率: {best_acc:.4f}")
    return model

def train_regressor(X_all, y_conv_all, y_volt_all):
    print("\n🚀 [Step 3/3] 开始训练电压回归器 (GP Regressor)...")
    
    # 关键：只筛选成功的样本进行训练
    success_mask = (y_conv_all == 1)
    X_success = X_all[success_mask]
    y_success = y_volt_all[success_mask]
    
    print(f"   -> 筛选后样本数: {len(X_success)} (原始: {len(X_all)})")
    
    # 归一化 Target
    y_mean = y_success.mean()
    y_std = y_success.std()
    y_norm = (y_success - y_mean) / (y_std + 1e-6)
    
    dataset = TensorDataset(X_success, y_norm)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # 初始化 GP
    inducing_idx = torch.randperm(len(X_success))[:500]
    inducing_points = X_success[inducing_idx].clone()
    
    model = GPModel(inducing_points).to(device)
    likelihood = gpytorch.likelihoods.GaussianLikelihood().to(device)
    
    model.train()
    likelihood.train()
    
    optimizer = torch.optim.Adam([
        {'params': model.parameters()},
        {'params': likelihood.parameters()},
    ], lr=LR_GP)
    
    mll = gpytorch.mlls.VariationalELBO(likelihood, model, num_data=len(y_success))
    
    # 增加 Jitter 保证数值稳定
    with gpytorch.settings.cholesky_jitter(1e-5):
        for epoch in range(EPOCHS_GP):
            total_loss = 0
            for bx, by in loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                output = model(bx)
                loss = -mll(output, by)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                
            print(f"   Ep {epoch+1}/{EPOCHS_GP} | GP Loss: {total_loss/len(loader):.4f}")
            
    # 保存包含统计信息的完整 Checkpoint
    save_path = os.path.join(CHECKPOINT_DIR, "dkl_regressor_best.pth")
    torch.save({
        'model': model.state_dict(),
        'likelihood': likelihood.state_dict(),
        'y_mean': y_mean,
        'y_std': y_std
    }, save_path)
    print(f"✅ 回归器训练完成！模型已保存至 {save_path}")

# ==========================================
# 5. 主程序 (Main Execution)
# ==========================================

if __name__ == "__main__":
    # 1. 提取所有特征
    features, labels_conv, labels_volt = extract_all_features()
    
    # 2. 训练分类器 (用全部数据)
    train_classifier(features, labels_conv)
    
    # 3. 训练回归器 (只用成功数据)
    train_regressor(features, labels_conv, labels_volt)
    
    print("\n🎉 === 全流程训练结束 ===")
    print(f"输出文件位于 {CHECKPOINT_DIR}/ 目录下。")