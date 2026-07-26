# 当前最小可运行主流程

## 项目一句话定位
这是一个基于大语言模型（Qwen2.5-1.5B-Instruct）微调的配电网检修任务编排优化系统，针对深圳市盐田区402节点真实电网场景。

---

## 最小可运行主链路

### 1. 输入数据在哪里
- **原始高质量样本**：`llm_training_samples/samples_raw_20260316_021958.pkl`
  - 1000个样本，包含tasks和heuristic_reward
  - 使用高级启发式算法标注
  
- **英文训练样本**：`llm_training_samples/samples_llm_20260316_021958.jsonl`
  - JSONL格式，每行一个{"prompt":..., "completion":...}
  - 英文Prompt格式

- **改进版训练样本**：`llm_training_samples/samples_llm_improved_20260323_102126.jsonl`
  - JSONL格式
  - 中文Prompt + 负荷曲线信息

- **网络数据**：项目根目录下的`yantian_402_*.json`文件
  - `yantian_402_net_with_impedance_and_loads.json` - 主网络模型
  - `yantian_402_feeders.json` - 馈线信息
  - `yantian_402_loads.json` - 负荷数据

---

### 2. 经过哪个脚本处理

#### 数据转换（改进版样本）
- **脚本**：`convert_existing_samples.py`
- **输入**：`samples_raw_20260316_021958.pkl`
- **输出**：`samples_llm_improved_*.jsonl`
- **功能**：
  - 将英文Prompt改为中文
  - 添加负荷曲线信息（峰值、谷值、新能源出力）
  - 绕过环境兼容性问题

#### 样本生成（原始方式）
- **脚本**：`sample_generator.py`
- **核心类**：`AdvancedHeuristicSolver`
- **算法**：
  - 贪心算法（快速）
  - 模拟退火算法
  - 遗传算法
- **输出**：`samples_raw_*.pkl` + `samples_llm_*.jsonl`

---

### 3. 训练入口是哪个
- **主训练脚本**：`finetune_qwen.py` ⭐
- **模型**：Qwen2.5-1.5B-Instruct（ModelScope）
- **微调方法**：SFT（监督微调）+ LoRA + bfloat16
- **关键配置**：
  ```python
  num_samples = 1000    # 使用样本数
  epochs = 3            # 训练轮次
  batch_size = 1        # 避免OOM
  lr = 2e-6             # 学习率
  max_length = 512      # 序列长度
  ```
- **核心机制**：
  - 使用`apply_chat_template`构建对话格式
  - 仅计算assistant部分损失（user部分mask为-100）
  - 梯度裁剪（max_norm=1.0）
  - 自动查找最新样本文件

- **输出模型**：
  - 旧版：`finetuned_model_qwen/`（英文Prompt）
  - 改进版：`finetuned_model_qwen_improved/`（中文+负荷）

---

### 4. 评估入口是哪个
- **主评测脚本**：`test_improved_model.py` ⭐
- **对比三个模型**：
  1. 原始Qwen2.5-1.5B-Instruct
  2. 旧微调模型（英文）
  3. 改进版微调模型（中文+负荷）

- **评估指标**：
  - 有效样本率（能否生成有效JSON）
  - 平均奖励（环境综合奖励）
  - 相对启发式百分比（LLM奖励 / 启发式奖励）

- **关键改进**：
  - 每次评估创建独立环境实例
  - 任务正确初始化到环境
  - 保存结构化结果（JSON + CSV）

- **输出**：
  - 终端打印对比结果
  - `evaluation_results/comparison_results_*.json` - 详细结果
  - `evaluation_results/comparison_summary_*.csv` - 摘要结果

---

### 5. 结果保存到哪里
- **详细结果**：`evaluation_results/comparison_results_YYYYMMDD_HHMMSS.json`
  - 包含每个样本的详细结果
  - 包含统计摘要

- **摘要结果**：`evaluation_results/comparison_summary_YYYYMMDD_HHMMSS.csv`
  - 适合直接汇报的表格
  - 包含关键指标对比

- **训练模型**：
  - `finetuned_model_qwen/` - 旧微调
  - `finetuned_model_qwen_improved/` - 改进版微调

---

### 6. 当前链路哪个环节最脆弱

#### 🔴 高脆弱性环节
1. **评测环境初始化**
   - 问题：之前测试显示潮流0/91成功
   - 修复：已修改为每个评估创建独立环境
   - 状态：需要验证

2. **环境兼容性（GLIBCXX）**
   - 问题：LLM_DN环境有GLIBCXX_3.4.29缺失
   - 影响：无法运行需要pandas的脚本
   -  workaround：使用已有的高质量样本，不重新生成

#### 🟡 中脆弱性环节
3. **测试样本数量**
   - 当前：仅30个样本
   - 问题：结论不够稳健
   - 建议：扩展到100-500个样本

4. **缺少消融实验**
   - 问题：无法区分中文Prompt vs 负荷信息的贡献
   - 建议：设计并运行消融实验

---

## 快速运行指南

### 方式1：运行完整对比（推荐）
```bash
# 1. 激活工作的conda环境
conda activate <你的环境>

# 2. 进入项目目录
cd /home/wzseu/JJC_project/fangshibianpai/DN_Maintenance

# 3. 运行评测
python test_improved_model.py

# 4. 查看结果
# 结果保存在 evaluation_results/ 目录
```

### 方式2：重新训练改进版模型
```bash
# 1. 确认样本存在
ll llm_training_samples/samples_llm_improved_*.jsonl

# 2. 运行训练
python finetune_qwen.py

# 3. 模型保存到 finetuned_model_qwen_improved/
```

---

## 核心文件清单（新成员先看这5个）

1. **`README.md`** - 项目整体介绍
2. **`task_env_yantian.py`** - 核心环境和奖励机制 ⭐
3. **`sample_generator.py`** - 样本生成和标注 ⭐
4. **`finetune_qwen.py`** - 模型微调 ⭐
5. **`test_improved_model.py`** - 对比评测 ⭐

---

## 已知问题与限制

1. **GLIBCXX兼容性问题**
   - 影响：LLM_DN环境无法运行pandas相关脚本
   - 临时方案：使用已有样本，不重新生成

2. **测试环境需验证**
   - 状态：已修复，但需要验证
   - 修复内容：每个评估创建独立环境实例

3. **缺少消融实验**
   - 建议优先级：中
   - 内容：仅中文Prompt、仅负荷信息等实验组

---

## 下一步优先级

【P0】验证评测链路修复效果
【P1】扩大测试样本到100-500个
【P2】设计并运行消融实验
【P3】往方式编排主线升级
