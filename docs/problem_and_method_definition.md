# 问题定义与方法定义冻结文档

本文档固定当前仓库的研究口径、方法口径与主链路边界。后续报告、代码注释、页面说明和论文方法部分应优先采用本文档中的表述。

## 1. 当前问题定义

当前问题固定为：

**固定工期配电网检修任务的开始时刻选择 + 预定义运行方式/转供方案选择问题。**

给定配电网拓扑、负荷/PV 数据、运行边界、安全约束、待检修任务台账、每个任务的固定持续时间 `duration_h`，以及每个任务可用的预定义转供/运行方式集合，系统在有限候选集合中为任务选择执行候选。

当前主任务标签保留为 `30-day maintenance scheduling`，当前实验口径固定为 `7-day proxy benchmark for 30-day planning`，当前真实主分析对象固定为 `402-only`。这表示当前阶段是在 7 天 proxy 上验证 30 天规划任务中的候选选择能力，而不是已经完成完整 30 天连续工程调度求解。

## 2. 当前直接决策变量

当前主求解器直接选择的是结构化 candidate。candidate 的核心字段包括：

- `candidate_id`：实现上的候选决策单元。
- `start_slot`：任务开始时间槽。
- `transfer_idx` / `mode_idx`：预定义运行方式或转供方案索引。
- `is_skip`：当前 proxy 窗口允许跳过时，表示任务延后到当前窗口之外。

实现上，`candidate_id` 通常封装了 `start_slot + transfer_idx/mode_idx + is_skip + fixed duration_h`。其中 `duration_h` 只是固定任务参数，随 candidate 携带用于校核和仿真，不是被优化的自由变量。

## 3. 当前非决策变量

当前不是优化变量的是：

- `duration_h`：任务固定持续时间，来自任务台账。
- 检修对象、任务类型、馈线、区域、优先级。
- `transfer_options` 内部的开关动作集合。
- 负荷/PV 曲线和网络拓扑。
- 停复役动作、设备级执行建议、操作顺序、操作票文本。

如果 `duration_h` 出现在 candidate、environment action、trace 或报告中，它只表示固定任务参数的携带、回显或校核输入，不表示系统正在联合优化工期。

## 4. 当前派生结果

当前派生结果包括：

- selected plan / selected candidates。
- actor 的 candidate score、rank、shortlist 标记。
- critic 的 convergence、voltage、overload、schedule conflict progress/risk 解释。
- shield 的过滤、惩罚、重排、veto、fallback 记录。
- 根据已选 `transfer_idx` 映射出的 `switch_ops`。
- 真实潮流后校验指标，例如收敛率、电压越限、线路过载、最大负载率、平均负载率和总 reward。

停复役动作、设备级执行建议、操作顺序和操作票文本应由规则、模板、仿真映射或后处理模块生成，不属于当前主求解器联合搜索变量。

## 5. 当前方法定义

当前方法固定为：

**Hierarchical Scheduler + Structured Candidate Actor + Calibrated Multi-Head Progress Critic + Adaptive Runtime Safety Shield + Full Physics Verification**

中文表述为：

**分层调度器 + 结构化候选 actor + 校准的多头 progress critic + 自适应运行时安全屏蔽 + 真实潮流后校验**

当前主线名称固定为：

**Hierarchical Safe Structured Candidate-Selection RL**

中文表述为：

**分层安全结构化候选选择强化学习框架**

## 6. 五层职责边界

### 6.1 Hierarchical Scheduler

Scheduler 负责管理 planning horizon、eval window 和 partial schedule，为候选评估提供已选任务上下文。Scheduler 不负责优化 `duration_h`，不生成设备级操作顺序，也不替代真实潮流校验。

当前实现状态：已进入主链路，但当前 402 proxy 主要使用第一个 7 天窗口，属于浅分层验证阶段。

### 6.2 Structured Candidate Actor

Actor 负责对候选 `start_slot + transfer_idx/mode_idx + is_skip` 组合做初筛和排序。actor 输入应显式包含结构化候选 bundle 特征，包括 task identity/type、start_slot、transfer_idx、skip、partial schedule context、local topology summary、resource/conflict summary 和 local physical proxy features。

Actor 输出包括：

- `actor_score`
- `actor_rank`
- `shortlist_topk`

Actor 不负责直接生成完整计划，不负责优化持续时间，不作为最终物理裁判。

### 6.3 Calibrated Multi-Head Progress Critic

LLM 的角色固定为 calibrated multi-head physics/progress critic。它负责评估：

- convergence progress / risk
- voltage progress / risk
- overload progress / risk
- schedule conflict progress / risk
- confidence-aware evaluation

Critic 输出包括 total score、head scores、confidence、calibrated confidence / uncertainty 和风险解释。

Critic 不负责 full plan generation，不负责 duration optimization，不负责 operation sequence generation，也不是标准 actor-critic 中的 value critic。

### 6.4 Adaptive Runtime Safety Shield

Shield 负责基于规则、风险头和置信度进行过滤、惩罚、重排、veto 与 fallback。当前 shield 应采用 head-wise + confidence-aware 介入方式：

- convergence 高风险：偏硬 veto。
- overload 高风险：强惩罚或强 veto。
- voltage 中高风险：优先重排或软惩罚。
- schedule conflict：软约束惩罚或重排。
- 低置信 critic：减少强介入，回退 actor / legacy safe baseline / best feasible candidate。

Shield 是安全层，不是学习策略本体，也不替代真实潮流。

### 6.5 Full Physics Verification

Full Physics Verification 是最终物理裁判。它将 selected plan 映射到环境 action，应用固定工期、检修停运和预定义转供方案，执行真实潮流计算，并输出最终 planner-level 指标。

Surrogate 只能作为 pre-screen 或 side-channel，不能替代 full physics verification。

## 7. 当前方法不是什么

当前系统不应被写成：

- 完整检修排程优化器。
- 联合持续时间优化器。
- 联合操作顺序优化器。
- 标准 PPO。
- 标准 actor-critic。
- end-to-end LLM planner。
- planner directly generates full plan。
- 设备级操作票生成系统。
- 7-day scheduling task / weekly scheduling task。

推荐统一写法：

**固定工期检修任务开始时刻与预定义运行方式选择的分层安全结构化候选选择框架。**

## 8. 当前阶段冻结口径

- 主任务标签：`30-day maintenance scheduling`
- 当前实验口径：`7-day proxy benchmark for 30-day planning`
- 当前真实主分析对象：`402-only`
- 当前实现目标：在 402 上验证 actor -> progress critic -> adaptive shield -> full physics verification 的闭环是否能稳定转化为 planner-level 改善。

