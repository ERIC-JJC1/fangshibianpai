# 检修任务方式编排封装说明

## 1. 当前方式编排解决什么问题

当前框架解决的是：

**固定工期检修任务的开始时刻选择 + 预定义运行方式 / 转供方案选择问题。**

也就是说，系统不去决定“检修要做多久”，也不直接生成操作票或设备级操作顺序，而是在给定任务库和馈线数据后，为每个检修任务选择：

- 是否安排在当前窗口；
- 如果安排，选择哪个 `start_slot`；
- 选择哪个预定义 `transfer_idx / mode_idx`；
- 最终形成一个可通过潮流校核的方式编排方案。

## 2. 核心链路

当前封装链路如下：

```text
馈线数据 + 固定工期任务库
  -> 构造 task_snapshot
  -> 构造 candidate_bundle
  -> 安全骨干 backbone 先给出可靠方案
  -> 从安全候选中形成 safe shortlist
  -> GLM/Qwen progress critic sidecar 只在 shortlist 内局部重排
  -> softshield_v2 控制 sidecar 是否可以温和介入
  -> full physics verification 做最终物理校核
  -> 输出最终方式编排方案和安全指标
```

## 3. 输入

| 输入 | 含义 | 当前实现位置 |
|---|---|---|
| feeder topology | 馈线拓扑、节点、支路、联络关系 | `data/converted_feeder_groups/<馈线组>` |
| load profile | 负荷曲线 / 转换后的负荷数据 | `data/converted_feeder_groups/<馈线组>` |
| task library / task_snapshot | 固定工期检修任务 | 当前 smoke 由 `build_proxy_task_snapshot` 生成 |
| duration_h | 每个任务的固定工期 | task snapshot 字段，非优化变量 |
| candidate_bundle | 每个任务的候选开始时刻和转供方案 | `build_candidate_bundle` 生成 |
| transfer_idx / mode_idx | 预定义运行方式 / 转供方案编号 | candidate bundle 字段 |
| old_ckpt | 安全骨干评分模型 | `old_physics_aware_baseline` |
| progress_ckpt | 微调后的 GLM/Qwen progress critic | safe shortlist 内 sidecar |

## 4. 输出

| 输出文件 | 内容 |
|---|---|
| `selected_plan.csv` | 最终检修任务安排：`task_id/start_slot/duration_h/transfer_idx/is_skip/candidate_id` |
| `planner_metrics.csv` | backbone 与 sidecar 的安全、质量和运行指标 |
| `sidecar_interventions.csv` | LLM sidecar 的介入记录 |
| `orchestration_result.json` | 本次编排的最终方法、指标、快照 SHA、是否采用 sidecar |
| `task_snapshot.json` | 本次使用的任务快照 |
| `candidate_bundle.json` | 本次使用的候选方案包 |

## 5. LLM 在哪里起作用

LLM 不是直接生成检修计划，也不是全局决策器。

它的角色是：

**在安全骨干已经筛出的 safe shortlist 内，判断哪个候选更有安全裕度或过程收益，然后建议是否进行局部重排。**

因此，LLM 的作用边界是：

- 不接管全局 planner；
- 不直接修改所有候选；
- 不越过 hard safety boundary；
- 不替代 full physics verification；
- 只作为 progress critic sidecar / process verifier。

## 6. 安全机制

当前封装中有三层安全约束：

1. **Safety backbone**：先给出一个物理感知的安全下限方案。
2. **softshield_v2**：限制 sidecar 只能温和介入，不允许破坏安全边界。
3. **full physics verification**：最终用真实潮流校核判断 overload、max loading、voltage violations 和 convergence。

如果 sidecar 相对 backbone 出现硬安全退化，封装入口应回退到 backbone 方案。

## 7. 当前 smoke 入口

```bash
PYTHONPATH=$PWD/DN_Maintenance:$PWD/LLM_GP_Project:$PWD CUDA_VISIBLE_DEVICES=0 \
python DN_Maintenance/benchmark/run_way_orchestration_packaged_smoke.py \
  --feeder-group 馈线组15 \
  --seed 101 \
  --progress-ckpt-template 'LLM_GP_Project/checkpoints/feederwise_glm9b_progress_critic_trace_distilled_20260519_v3/{feeder}/model/glm9b_lora_from_base/best_model' \
  --output-dir reports/way_orchestration_packaged_smoke_<timestamp>
```

## 8. 结论边界

当前封装 smoke 说明方法链路可以从 converted/simplified feeder 数据、任务快照和候选包出发，生成方式编排结果并完成 full physics 校核。

它不能被表述为实际工程部署或现场验证；actual feeder 仍需要真实任务台账、设备容量、操作约束和真实预测误差 replay 的进一步接入。
