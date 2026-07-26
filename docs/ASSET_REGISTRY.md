# 资产登记册

本登记册用于回答“这个大文件为什么还在”。资产的保留状态分为：`ACTIVE`（当前主线直接使用）、`EVIDENCE`（复现或论文证据）、`ARCHIVE`（历史可追溯）和 `REVIEW`（待确认）。

| 状态 | 资产/路径 | 用途与处理要求 |
|---|---|---|
| ACTIVE | `data/converted_feeder_groups/` | 统一 pipeline 的转换馈线输入。不得在无数据版本记录时删除或覆盖。 |
| ACTIVE | `DN_Maintenance/`、`LLM_GP_Project/`、`scripts/`、`configs/` | 当前实现和可调用入口。源码改动需与实验产物分开提交。 |
| ACTIVE | `reports/llm_sample_bank_402_xlarge_20260421/critic_train_smoke/best_model/` | 当前 402 Qwen/default critic 的主线 checkpoint 来源，见 `MAIN/README.md`。 |
| EVIDENCE | `MAIN/yantian402_20260430_fixed/` | 固定 402 sidecar 复现证据。 |
| EVIDENCE | `reports/skill_user_display_run_20260702_160225/` | 当前展示和后安全复核产物。 |
| ARCHIVE | `archive/deprecated_20260411_214000/` | 早期 3 万样本 / LoRA-RL 证据链；非当前运行入口。 |
| ARCHIVE | `deployment_package_20260608.tar.gz` + `.sha256` | 校验通过的 2026-06-08 发布快照；替代已展开副本。 |
| REMOVED | `DN_Maintenance/llm_training_samples/checkpoint_*.pkl` | 184 个、约 106 GB 的 2026-03 训练过程断点；没有代码运行时引用，已移入系统回收站。保留 1 个原始样本、2 个 JSONL 样本和 2 个样本说明文件。 |
| ARCHIVE | `DN_Maintenance/finetuned_model_qwen/`、`DN_Maintenance/finetuned_model_qwen_improved/` | 旧 SFT 对照模型；当前 `CURRENT_PIPELINE.md` 与评估脚本仍显式使用，保留但不作为方式编排主线模型。 |
| REMOVED | `DN_Maintenance/finetuned_model_simple/` | 约 2.9 GB 的孤立旧 SFT 输出；没有评估脚本或当前流程加载，已移入系统回收站。 |
| REVIEW | `LLM_GP_Project/checkpoints/` | critic/馈线组模型集合。需要补充每个子目录的模型 manifest。 |
| REVIEW | `LLM_DN_env_20260609.tar.gz` | 环境备份；可由 `.sha256` 与环境导出文件共同校验。 |

## 每次新增大资产时必须记录

- 生成脚本与 Git 版本；
- 数据来源和 SHA-256；
- 运行配置、随机种子和评估报告；
- 是否为当前主线必需资产；
- 可删除/可归档日期及替代副本位置。

未登记的模型、原始样本、环境目录和超过 500 MiB 的日志不应进入主线发布包。
