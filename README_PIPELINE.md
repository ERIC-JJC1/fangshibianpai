# Project Pipeline README

## 1. 用途

仓库导航和清理边界见 `docs/REPOSITORY_MAP.md` 与 `docs/CLEANUP_REGISTER.md`。它们不改变运行逻辑，但明确哪些目录属于主线、历史证据和待确认清理对象。

`scripts/run_project_pipeline.py` 是本项目的统一可审计 pipeline 入口，用于把当前“检修任务方式编排”研究链路串起来：

```text
converted feeder data
  -> fixed-duration task snapshot
  -> structured candidate actions
  -> safety backbone
  -> optional LLM/progress critic sidecar
  -> softshield / fallback boundary
  -> full physics verification
  -> metrics and report
```

它不是新算法，而是复用现有代码的工程化 wrapper。

## 2. 适用研究问题

当前 pipeline 面向：

**固定工期配电网检修任务的开始时刻选择 + 预定义运行方式 / 转供方案选择问题。**

其中：

- `duration_h` 是固定输入，不是优化变量；
- LLM/progress critic 只作为 safe shortlist 内的 sidecar / process verifier；
- full physics verification 是最终物理裁判；
- converted/simplified feeder 结果不能写成 actual engineering validation。

## 3. 输入数据要求

默认输入目录：

```text
data/converted_feeder_groups/馈线组*/
```

每个馈线组至少需要：

- `network.json`
- `feeders.json`
- `loads.json`
- `inter_feeder_switch_map.json`
- `conversion_summary.json`

真实工程 pilot 还需要额外补齐：

- 实际任务台账；
- 设备容量；
- 操作约束；
- 真实预测误差 replay；
- 工程可执行转供方案确认。

## 4. 运行 audit

```bash
python scripts/run_project_pipeline.py --mode audit
```

audit 只检查代码结构和数据存在性，不加载 LLM，不跑潮流。

输出：

- `reports/pipeline_code_map.md`
- `reports/pipeline_dataflow.md`
- `results/pipeline_runs/PIPELINE_*/metrics/data_inventory.json`
- `results/pipeline_runs/PIPELINE_*/reports/pipeline_master_report.md`

## 5. 运行 dry-run

```bash
python scripts/run_project_pipeline.py --mode dry-run
```

dry-run 只打印将要执行的阶段、配置和输出目录，不创建文件、不加载模型、不跑仿真。

## 6. 运行 smoke

```bash
PYTHONPATH=$PWD/DN_Maintenance:$PWD/LLM_GP_Project:$PWD CUDA_VISIBLE_DEVICES=0 \
python scripts/run_project_pipeline.py \
  --mode smoke \
  --feeder-group 馈线组15 \
  --seed 101
```

smoke 会跑一个最小真实链路：

1. 生成 task snapshot；
2. 生成 candidate bundle；
3. 运行 backbone；
4. 如果 checkpoint 存在且可加载，运行 LLM sidecar；
5. 做 full physics verification；
6. 输出 summary 和 master report。

如果没有 GPU 或 GLM checkpoint，可以使用：

```bash
python scripts/run_project_pipeline.py --mode smoke --disable-llm
```

这会跑 backbone-only smoke，并在报告中标记 LLM 未触发。

## 7. 运行 full

```bash
python scripts/run_project_pipeline.py --mode full --config configs/pipeline_default.yaml
```

当前默认 full 配置是小范围的，不会默认跑 44 组或大规模训练。需要扩展时，请显式修改：

```yaml
full:
  feeder_groups:
    - 馈线组15
    - 馈线组18
  seeds:
    - 101
```

## 8. 重新生成 report

```bash
python scripts/run_project_pipeline.py --mode report --run-dir results/pipeline_runs/<RUN_ID>
```

report 模式基于已有 `metrics/pipeline_summary.json` 和 stage 记录重新生成报告，不重复训练或仿真。

## 9. 输出目录结构

```text
results/pipeline_runs/PIPELINE_<YYYYMMDD_HHMMSS>/
  configs/
    frozen_config.yaml
    frozen_config.json
  logs/
    pipeline.log
  intermediate/
    parsed_tasks.json
    scenario_manifest.json
    candidate_actions.json
    ranked_actions.json
    safe_plan.json
  metrics/
    data_inventory.json
    decision_trace.json
    shield_metrics.json
    physics_metrics.json
    pipeline_summary.json
    pipeline_summary.csv
  reports/
    data_inventory.md
    pipeline_master_report.md
    pipeline_mermaid.md
    stage_status.csv
  artifacts/
    runs/
    snapshots/
```

## 10. 指标含义

| 指标 | 含义 |
|---|---|
| reward | 当前 reward 函数下的综合质量分 |
| convergence_ratio | 潮流收敛比例 |
| line_overloads | 线路过载计数 |
| max_line_loading | 最大线路负载率 |
| voltage_violations | 电压越限计数 |
| task_completion_ratio | 检修任务完成比例 |
| fallback_count | sidecar 被拒绝或回退 backbone 的次数 |
| veto_count | 当前封装中保留字段，正式 veto 路径依赖具体 shield 实现 |
| sidecar_activation_count | LLM/progress critic sidecar 介入次数 |
| llm_trigger_count | LLM/critic 调用次数 |
| safety_regression_count | 相比 backbone 是否出现硬安全退化 |

## 11. 真实实现与 TODO

已真实实现：

- converted feeder 数据盘点；
- proxy fixed-duration task snapshot；
- structured candidate generation；
- safety backbone；
- optional LLM/progress critic sidecar；
- softshield_v2 / fallback 边界；
- pandapower-backed full physics benchmark path；
- metrics 和 markdown/json/csv 报告。

仍是 TODO / PENDING：

- actual feeder engineering validation；
- 真实预测误差 replay；
- actual task ledger 正式接入；
- 生产级 API 服务；
- 操作票自动生成；
- LLM end-to-end planner，这不是当前方法目标。
