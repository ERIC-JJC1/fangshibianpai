# 仓库导航与分层

本仓库是“配电网固定工期检修任务方式编排”项目的工作区。当前正式问题是：在固定 `duration_h` 前提下，为每项检修任务选择开始时隙和已定义的转供/运行方式；LLM 仅在安全候选短名单内作为 progress critic / reranker，最终结果以项目的全物理潮流校核为准。

## 从哪里开始

1. 阅读根目录的 `README_PIPELINE.md`，了解统一流水线和运行口径。
2. 阅读 `MAIN/README.md`，区分当前 402 sidecar 主线与 2026-04-11 的早期 LoRA/RL 线。
3. 查阅 `reports/pipeline_code_map.md` 和 `reports/pipeline_dataflow.md`，定位真实调用链。
4. 需要运行时使用 `scripts/run_project_pipeline.py`；不要从大量 `test_llm_*.py`、`legacy` 或归档脚本开始。
5. 查阅 `docs/ASSET_REGISTRY.md`，确认模型、样本和环境资产是否属于当前主线。

## 目录职责

| 路径 | 分层 | 作用 | 日常处理原则 |
|---|---|---|---|
| `DN_Maintenance/` | 主实现 | 环境、候选生成、物理校核、shield、benchmark | 保留；将临时训练物和运行产物与源码分开管理 |
| `LLM_GP_Project/` | 主实现 | critic、LoRA 训练/推理、馈线拓扑辅助代码 | 保留；checkpoint 不和源码混淆 |
| `scripts/`、`configs/`、`tests/` | 主线入口 | 统一流水线、冻结配置、冒烟测试 | 优先维护和提交 |
| `data/` | 输入数据 | 转换馈线组和数据转换过程 | 保留；数据来源和版本必须记录 |
| `reports/` | 实验与审计证据 | 多轮实验、展示、审计报告 | 只保留可复现/需引用的运行；其余候选归档 |
| `results/` | 流水线输出 | `PIPELINE_*` 运行输出 | 可再生；保留重要 run 的报告和冻结配置 |
| `MAIN/` | 导航层 | 主线快照、关键资产清单、固定证据入口 | 保留，作为阅读入口而非第二份源码 |
| `archive/` | 历史冻结 | 早期版本及其证据 | 只读保留；不要把它当成当前入口 |
| `SKILL/` | 可交付技能包 | 面向调用的维护编排封装 | 保留，需单独版本冻结 |
| `SKILL_EXAMPLE/` | 示例/外部材料 | 示例和第三方样例 | 非主线；清理前逐项确认 |
| `deployment_package_20260608/` 与 `.tar.gz` | 发布快照 | 2026-06-08 的部署副本与压缩包 | 二者高度可能重复；按清理登记处理 |
| `402csv/`、`44馈线组非gurobi/` | 支线/对照 | 外部数据与非 Gurobi 对照实验 | 保留证据，避免作为当前默认入口 |

## 当前主线证据

- 固定 402 sidecar 10-seed 复现：`MAIN/yantian402_20260430_fixed/LATEST_FULL_RERUN_REPORT.md`。
- 统一 pipeline：`README_PIPELINE.md` 和 `scripts/run_project_pipeline.py`。
- 最新展示与后安全复核：`reports/skill_user_display_run_20260702_160225/`。
- 当前问题边界：`reports/current_issue_summary_20260524_001603/`。

## 不应作为当前入口的内容

- `pymarl2/`、`archive/deprecated_20260411_214000/`：早期或冻结代码。
- `DN_Maintenance/test_llm_*.py`、大量单用途 `analyze_*.py`：探索/诊断脚本，不构成统一实验入口。
- `DN_Maintenance/finetuned_model_*`、`LLM_GP_Project/checkpoints/`：模型资产，需由 manifest 说明对应训练和评估，而不是直接编辑。

## 每次实验的最低归档要求

新 run 统一写入 `results/pipeline_runs/PIPELINE_<timestamp>/`，至少保留冻结配置、输入清单、task/candidate snapshot、最终 safe plan、physics metrics、汇总 JSON/CSV 和主报告。报告中要注明数据属于 converted/simplified benchmark、真实预测 replay 或实际工程数据中的哪一种。

运行只读现状盘点：

```bash
bash scripts/audit_repository.sh
```

清理前先读 `docs/CLEANUP_REGISTER.md`；该清单刻意不包含删除命令。
