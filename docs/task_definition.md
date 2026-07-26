# 检修任务方式编排任务定义冻结

## 正式主任务标签

本项目保留历史主任务标签：

`30-day maintenance scheduling`

但该标签在当前仓库中必须按下面的精确定义理解：

**固定工期配电网检修任务的开始时刻选择 + 预定义运行方式/转供方案选择问题。**

当前系统不是完整检修排程优化器，也不是持续时间和操作顺序的联合优化器。

## 当前真实问题定义

给定未来 30 天任务台账、电网拓扑、运行边界、负荷/PV 条件、安全约束，以及每个任务的固定工期和预定义转供方案集合，当前主求解器在 7 天 proxy 窗口中为任务选择候选方案。

候选方案的核心字段是：

- `candidate_id`
- `start_slot`
- `transfer_idx` / `mode_idx`
- `is_skip`，仅在当前窗口允许跳过时存在
- `duration_h`，固定任务输入，随 candidate 携带，但不是优化变量

## 当前系统输出对象

当前系统输出的是“候选选择后的检修方式编排方案”，包括：

- 每个任务在当前 proxy 窗口内是否执行或跳过
- 每个被执行任务的开始时间槽 `start_slot`
- 每个被执行任务选择的预定义运行方式/转供方案 `transfer_idx`
- 对应的规则校验、critic 风险解释、shield 介入记录
- 真实潮流后校验结果

`duration_h` 只作为任务固定输入和潮流校核参数输出/回显，不表示系统优化了持续时间。

## 当前 benchmark 定位

当前仓库默认验证口径是：

`7-day proxy benchmark for 30-day planning`

这表示：

- `target_horizon_days = 30`
- `eval_window_days = 7`
- `402-only` 是当前真实主分析对象
- 7 天窗口只是 30 天正式任务的 proxy 验证窗口
- 当前阶段不是完整 30 天连续工程调度求解

## 时间语义

仓库内必须明确区分两类时间语义：

- `search_step`：搜索/优化迭代步
- `calendar_slot` / `start_slot`：真实日历时间槽

当前白天离散时段采用代码中的 13 个时间槽：

- `slots_per_day = 13`
- `target_total_slots = 30 * 13 = 390`
- `eval_total_slots = 7 * 13 = 91`

`search_step` 不是自然日推进，也不是计划时长；它只表示一次搜索迭代。

## 当前系统不是什么

当前系统不应被表述为：

- 完整 30 天工程调度求解器
- 完整检修排程优化器
- 联合持续时间优化器
- 联合停复役操作顺序优化器
- 设备级操作票生成器
- end-to-end LLM planner
- 标准 actor-critic 算法

更准确的阶段性表述是：

**search / local scoring driven candidate-selection framework with actor + physics critic + shield**

下一阶段希望迁移并固定的方法族目标是：

**Safe Structured Candidate-Selection RL**
