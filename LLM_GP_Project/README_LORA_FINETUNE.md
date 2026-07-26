# 🚀 LLM判别器LoRA微调方案

## 📋 当前问题分析

### 原有方法的问题
1. **LLM完全冻结**：只作为特征提取器，没有针对任务进行微调
2. **两阶段训练**：特征提取 → 训练分类器/回归器，没有端到端优化
3. **评分区分度低**：所有候选方案评分相近，无法有效区分好坏

---

## 🎯 推荐方案：端到端LoRA微调

### 方案优势
1. **高效微调**：使用LoRA（Low-Rank Adaptation），只训练约0.1%的参数
2. **端到端优化**：直接优化判别任务，学习更好的特征表示
3. **显存友好**：使用bfloat16 + 梯度累积，适合1.5B模型
4. **多任务学习**：同时学习综合评分、收敛概率、电压预测

---

## 📁 文件说明

### 训练脚本
- `train_lora_discriminator.py` - LoRA微调训练脚本

### 推理服务
- `lora_discriminator_service.py` - 微调后模型的推理服务

### 配置参数
```python
# LoRA配置
LORA_R = 8              # LoRA秩
LORA_ALPHA = 32         # LoRA alpha
LORA_DROPOUT = 0.05     # Dropout率

# 训练配置
BATCH_SIZE = 8
EPOCHS = 3
LEARNING_RATE = 2e-4
GRADIENT_ACCUMULATION_STEPS = 4
```

---

## 🚀 使用步骤

### 1. 安装依赖
```bash
pip install peft transformers torch scikit-learn tqdm pandas
```

### 2. 运行训练
```bash
cd LLM_GP_Project
python train_lora_discriminator.py
```

### 3. 模型输出
训练完成后，模型保存在：
```
checkpoints/lora_discriminator/best_model/
├── adapter_config.json    # LoRA配置
├── adapter_model.bin      # LoRA权重
├── tokenizer_config.json  # Tokenizer配置
├── tokenizer.json         # Tokenizer
└── heads.pth              # 评分头权重
```

### 4. 在main_application.py中集成

修改 `LLMForecastService` 类，使用LoRA微调后的模型：

```python
# 导入新服务
from LLM_GP_Project.lora_discriminator_service import LoraDiscriminatorService

class LLMForecastService:
    def __init__(self, ...):
        # 使用LoRA微调后的模型
        self.llm_service = LoraDiscriminatorService(
            model_path="LLM_GP_Project/checkpoints/lora_discriminator/best_model"
        )
    
    def predict_grid_state(self, prompt):
        score, converged_prob, voltage = self.llm_service.predict_single(prompt)
        # 返回 (converged, voltage, combined_score)
        return converged_prob > 0.5, voltage, score
```

---

## 📊 损失函数设计

综合损失 = 评分损失(0.5) + 收敛损失(0.3) + 电压损失(0.2)

```python
# 综合评分计算（训练时）
normalized_voltage = np.clip((min_voltage - 0.9) / 0.15, 0.0, 1.0) if converged == 1 else 0.0
combined_score = converged * 0.8 + normalized_voltage * 0.2
```

---

## 🎨 其他可选方案

### 方案2：对比学习微调
让LLM学习对比"好方案" vs "坏方案"
- 使用对比损失（Contrastive Loss）
- 需要构造正负样本对

### 方案3：奖励模型（Reward Model）
让LLM直接预测最终奖励
- 用环境实际的奖励来训练
- 需要收集更多带奖励的样本

---

## 🔧 调试建议

1. **先测试训练脚本**：运行训练看是否能正常收敛
2. **检查显存使用**：如果显存不够，减小batch size或增大gradient accumulation
3. **验证推理服务**：训练完成后用测试脚本验证预测是否正常
4. **逐步集成**：先在小脚本中测试，再集成到main_application.py

---

## 📝 注意事项

1. 训练需要约30000个样本（已有的dataset_multitask_v4.csv）
2. LoRA微调只修改约0.1%的参数，不会影响基础模型
3. 训练时间取决于GPU，预计1-3小时
4. 推理速度会比原方法稍慢，但依然很快
