# 清理登记册

更新时间：2026-07-26。本文件是清理决策台账，不是删除脚本。任何删除、移动或压缩前，都应先写明“保留副本位置、校验值、责任人、删除日期”。

## 清理原则

1. 先冻结当前可复现实验，再删除重复副本。
2. 每个模型、数据集、报告目录只能在确认其来源、用途和替代副本后清理。
3. 不删除 `archive/`、当前主线源码、`data/` 或正式证据，除非另有可验证的归档副本。
4. `.gitignore` 只避免新增噪声；不会让现有 Git 变更消失，也不会释放磁盘。

## 高优先级空间候选（均需人工确认）

| 优先级 | 目标 | 盘点规模 | 建议动作 | 删除前必须确认 |
|---|---|---:|---|---|
| P0 | `DN_Maintenance/trash/` | 约 32 GB | 逐个核对后删除或移至独立冷归档 | 与 `llm_training_samples/`、checkpoint 的 SHA-256 不存在唯一资产 |
| P0 | `deployment_package_20260608/` + `deployment_package_20260608.tar.gz` | 约 15 GB + 7.5 GB | 二选一保留发布快照；建议保留压缩包及 manifest | 压缩包能完整解压，SHA-256 与记录一致，确认目录不是后来修改版 |
| P0 | `.git/` | 约 100 GB | 先做 `git fsck`、检查大对象和远端备份，再由维护者执行 Git 垃圾回收 | 当前工作区未提交改动已经分类/提交或另存；远端或 bundle 可恢复 |
| P1 | `DN_Maintenance/llm_training_samples/checkpoint_*.pkl` | 约 100 GB（目录总量） | 保留最终/可复现实验所需 checkpoint，其余按训练 run 归档 | 每个要删的 checkpoint 已验证不是唯一模型、唯一样本或断点 |
| P1 | `DN_Maintenance/finetuned_model_*` | 约 8.7 GB | 每个模型保留一个说明文件：训练数据、脚本、评估、用途 | 模型不属于当前 Qwen/default critic 主线，或有校验过的备份 |
| P1 | `LLM_DN_env_20260609.tar.gz` | 约 4.6 GB | 若环境导出可重建且压缩包已有外部备份，可转冷归档 | `LLM_DN_environment_export_20260609.yml` 可重建；SHA-256 正确 |
| P2 | `reports/` 中大体积搜索日志/重复样本 | 约 4 GB（目录总量） | 为每个正式 run 保留报告、配置、汇总、关键 trace；大原始检索日志转归档 | 不被论文、复现、模型训练或下一步决策引用 |
| P2 | `SKILL_EXAMPLE/__MACOSX/` | 约 11 MB | 删除 macOS 打包元数据 | 示例包本体仍完整 |

## 当前不能直接清理

- `archive/deprecated_20260411_214000/`：它是早期 LoRA/RL 证据链的冻结源。
- `MAIN/yantian402_20260430_fixed/`：当前 402 固定证据入口。
- `data/converted_feeder_groups/`：当前 pipeline 输入。
- `DN_Maintenance/benchmark/`、`DN_Maintenance/task_env_yantian.py`、`LLM_GP_Project/contrastive_discriminator_service.py`：当前调用链。

## 已执行清理（2026-07-26）

- 已移入系统回收站 `DN_Maintenance/trash/`：约 32 GB。该目录只有 2026-03 的旧样本、训练 checkpoint、临时网络与缓存；主线源码没有运行时引用。
- 已移入系统回收站已展开的 `deployment_package_20260608/`：约 15 GB。保留了已通过 SHA-256 校验的 `deployment_package_20260608.tar.gz` 及其校验文件，可完整恢复该发布快照。
- 已移入系统回收站 Python `__pycache__`、`.pytest_cache` 和 `SKILL_EXAMPLE/__MACOSX/` 元数据；不触碰 `archive/` 内的冻结内容和任何虚拟环境。

这些目标尚未执行“清空系统回收站”，以避免误删同一回收站中的其他用户文件。确认无须恢复后，应由文件所有者在系统文件管理器中选择性永久清除。

### 第二批已验证清理（2026-07-26）

- 已移入系统回收站 `DN_Maintenance/llm_training_samples/checkpoint_*.pkl`：184 个文件、约 106 GB。它们全部是 2026-03-22 至 23 的训练过程断点；源码没有运行时引用。保留 `samples_raw_20260316_021958.pkl`、两个 JSONL 训练样本和两个样本说明文件。

`DN_Maintenance/finetuned_model_qwen/` 与 `finetuned_model_qwen_improved/` 仍被旧版对照评估引用，保留。`LLM_GP_Project/checkpoints/` 是按馈线选择的具名 critic 模型，也保留；见 `docs/ASSET_REGISTRY.md`。

### 第三批已验证清理（2026-07-26）

- 已移入系统回收站 `reports/402_env_parallel_sample_rolling_audit_20260520_133259/tables/rg_history_hits_raw.txt`：约 1.12 GB。它只是原始文本检索命中日志，未被任何代码或报告引用；保留同目录的汇总报告、配置和结构化表格。
- 已移入系统回收站 `.git/objects/pack/tmp_pack_x8UIiz`：约 442 MB。它是 Git `count-objects` 标记的未完成临时 pack，并非已登记的 Git pack。

当前 Git 仓库仍约 100 GB，主要是可达历史对象；由于工作区尚有 7 个修改、126 个删除和 262 个未跟踪文件，在这些变更完成分类和提交/归档前，不执行会丢弃不可达历史的 Git 清理。

本地 `main` 与 `origin/main` 当前指向同一提交，但 2026-07-26 的远端探测被用户 SSH 配置第 2 行格式错误阻断。修复该 SSH 配置并确认可从远端完整恢复后，才能制定 `.git` 的重建/瘦身方案；本次不改动用户级 SSH 配置。

### 第四批已验证清理（2026-07-26）

- 已移入系统回收站 `DN_Maintenance/finetuned_model_simple/`：约 2.9 GB。它只被旧训练脚本作为输出目录引用，任何评估脚本或当前编排流程均不加载它。

## Git 状态治理

本次盘点时工作区包含约 7 个已修改、126 个已删除、266 个未跟踪条目。清理前建议依次处理：

1. 将真正的源码变更与实验产物分开，生成一次 `git status --short` 快照。
2. 恢复误删文件或确认这些删除是刻意的；不能把“删除”当作清理完成。
3. 将要保留的新源码、配置、文档提交到独立提交；模型、环境、报表等大文件按资产策略另存。
4. 最后再处理 `.git/` 压缩和不再需要的未跟踪产物。

## 建议的最终目标结构

```text
source/           # 可跟踪源码：DN_Maintenance、LLM_GP_Project、scripts、tests、configs
data/             # 受版本控制的数据或外部数据清单
artifacts/models/ # 大模型、checkpoint（manifest + checksum）
artifacts/runs/   # 已冻结实验输出（每个 run 一个 manifest）
archive/          # 只读历史快照
docs/             # 导航、清理登记、方法/数据约束
```

本次不强制移动目录，避免破坏硬编码路径。待主线入口全部改为相对路径后，再分批迁移到该目标结构。
