
# LLM微调改进版操作指南

## 📋 概述
本指南包含使用改进版样本（中文Prompt + 负荷曲线信息）进行LLM微调的完整步骤。

## 🚀 第一步：生成10000个改进版样本

### 在本地终端执行：
```bash
cd /home/wzseu/JJC_project/fangshibianpai/DN_Maintenance
python sample_generator.py
```

### 预期结果：
- 生成10000个样本
- 每个样本包含约20个任务
- 使用hybrid求解器（贪心+模拟退火+遗传算法）
- 样本文件保存在 `llm_training_samples/` 目录下
- 文件命名格式：`samples_llm_YYYYMMDD_HHMMSS.jsonl`

### 改进特性：
✅ Prompt全部改为中文
✅ 优先级显示为中文（高/中/低）
✅ 添加负荷曲线信息（峰值、谷值、新能源出力）

---

## 🎯 第二步：使用新样本微调Qwen模型

### 在本地终端执行：
```bash
cd /home/wzseu/JJC_project/fangshibianpai/DN_Maintenance
python finetune_qwen.py
```

### 训练配置：
- **样本数**: 10000个（全部使用）
- **训练轮次**: 3 epochs
- **批次大小**: 2
- **学习率**: 2e-6
- **最大序列长度**: 1024
- **精度**: bfloat16
- **优化器**: AdamW + 梯度裁剪

### 输出：
- 微调后的模型保存在：`finetuned_model_qwen_improved/`
- 包含模型权重、tokenizer配置和chat_template

---

## 📊 第三步：测试微调效果

测试脚本待生成，完成微调后执行。

---

## ⚠️ 注意事项

1. **环境要求**：
   - 确保在本地终端运行（非沙盒环境）
   - 确保有足够的GPU内存（建议12GB+）
   - NumPy版本可能需要调整为<2.0

2. **时间预估**：
   - 生成10000个样本：约2-4小时（取决于求解器速度）
   - 微调10000个样本3轮：约4-8小时（取决于GPU性能）

3. **磁盘空间**：
   - 样本文件：约500MB-1GB
   - 微调模型：约3GB（Qwen2.5-1.5B）

---

## 📁 文件说明

| 文件 | 说明 |
|------|------|
| `sample_generator.py` | 改进版样本生成器（中文+负荷信息） |
| `finetune_qwen.py` | 改进版微调脚本（自动找最新样本） |
| `llm_training_samples/` | 样本存放目录 |
| `finetuned_model_qwen_improved/` | 改进版微调模型输出目录 |

---

## 🔄 回退方案

如果需要使用原来的样本和模型：
- 原样本：`llm_training_samples/samples_llm_20260316_021958.jsonl`
- 原模型：`finetuned_model_qwen/`

