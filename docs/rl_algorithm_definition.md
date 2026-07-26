# RL 算法本体定义冻结文档

本文档固定当前仓库中 RL / RL-like 方法的真实边界。后续不再把当前系统写成标准 PPO 或标准 actor-critic。

## 1. 当前方法族定义

当前主线固定为：

**Hierarchical Safe Structured Candidate-Selection RL**

中文表述为：

**分层安全结构化候选选择强化学习框架**

当前实现是该方法族的工程化候选选择版本：它由分层调度器管理 partial schedule，由 structured candidate actor 对有限候选做 shortlist，由 calibrated multi-head progress critic 评估物理进展/风险，由 adaptive runtime safety shield 做安全介入，最后由 full physics verification 做真实物理裁判。

当前系统不是标准 PPO，也不是标准 actor-critic。当前 critic 是 physics/progress critic，不是 `V(s)` 或 `Q(s,a)` value critic。

## 2. 当前 RL 五元组 / 六元组

### 2.1 State

当前 state / context 包括：

- 当前任务信息：`task_id`、任务类型、检修对象、优先级、馈线、区域、固定 `duration_h`。
- 当前候选信息：`candidate_id`、`start_slot`、`transfer_idx/mode_idx`、`is_skip`。
- partial schedule：已选任务、同区域/同馈线重叠、资源与冲突上下文。
- 局部拓扑与转供摘要：开关动作数量、联络开关、转供馈线/线路数量、影响负荷或母线数量。
- 局部物理 proxy：电压 proxy、负载率 proxy、收敛 proxy。
- critic/shield 上下文：head scores、confidence、veto/fallback 记录。

### 2.2 Action

当前 action 是：

**在当前任务和 partial schedule 上选择一个结构化 candidate。**

candidate 的核心决策字段是：

- `candidate_id`
- `start_slot`
- `transfer_idx` / `mode_idx`
- `is_skip`

`duration_h` 随 candidate 携带，但不是 action 中被优化的自由变量。

### 2.3 Reward

当前 reward 和 safety metrics 来自 full physics verification：

- `total_reward`
- `convergence_ratio`
- `voltage_violations`
- `line_overloads`
- `max_line_loading`
- `avg_loading`
- `task_completion_ratio`

LLM critic 的输出不是最终 reward，只是运行时风险/进展信号。

### 2.4 Transition

当前 transition 是：

```text
partial schedule
-> 选择一个 candidate
-> 更新 selected_plan / ScheduleState
-> 后续任务看到新的 partial schedule context
```

在 local mutation 阶段，transition 表现为：

```text
当前 plan
-> 替换某个 task 的 candidate
-> 真实环境评估新 plan
-> 若指标更优则接受
```

### 2.5 Done / Termination

当前 termination 主要是工程控制条件：

- 所有任务已完成 candidate 选择。
- local search / mutation steps 达到上限。
- benchmark case 评估结束。

它不是连续控制环境中的自然 episode 终止。

### 2.6 Policy / Value / Score Objects

当前存在的对象：

- Structured Candidate Actor：学习 candidate utility / shortlist score。
- Calibrated Multi-Head Progress Critic：学习或预测物理 progress/risk，不是 value critic。
- Adaptive Runtime Safety Shield：规则、风险头和置信度驱动的安全层。
- Legacy q-like local scorer：legacy 分支中的局部候选打分器。
- Full Physics Verification：最终物理裁判。

当前不存在或不完整的对象：

- 标准 policy-gradient actor。
- 标准 `V(s)` value critic。
- 标准 `Q(s,a)` deep Q critic。
- actor 与 value critic 的 TD / advantage / Bellman backup 闭环。

## 3. Actor / Critic / Shield 各自角色

### 3.1 Actor 学了什么

Actor 学的是：

**在给定任务、结构化 candidate bundle、partial schedule、局部拓扑/冲突/物理 proxy 上，哪个 candidate 更值得进入 shortlist。**

当前训练形式应固定为 imitation / ranking / offline supervision。actor 暂时不承担复杂 policy gradient，也不承担最终安全裁判。

### 3.2 Critic 学了什么

Critic 学的是：

**在当前 partial schedule 下，一个 candidate 相比其他 candidate 是否让系统更接近安全可行状态，还是更远离安全边界。**

重点 heads 包括：

- convergence progress / risk
- voltage progress / risk
- overload progress / risk
- schedule conflict progress / risk

当前 402 阶段重点关注 overload head。critic 必须输出 total score、head scores、confidence、calibrated confidence / uncertainty。

### 3.3 Shield 做了什么

Shield 做的是：

- 静态规则过滤。
- 按风险头做 soft penalty、rerank 或 hard veto。
- 按 confidence 决定介入强度。
- 当 critic 不可靠或候选全被 veto 时 fallback。

Shield 是 adaptive safety layer，不是学习策略本体。

## 4. 为什么当前不是标准 actor-critic

当前系统不能叫标准 actor-critic，原因是：

1. actor 是 structured candidate selector / ranker，不是 policy-gradient actor。
2. critic 是 physics/progress critic，不估计 `V(s)` 或 `Q(s,a)`。
3. 主链路没有 TD target、advantage、Bellman backup 或 actor-critic 联合在线更新。
4. actor 的训练信号主要来自离线候选偏好、排序和 imitation，而不是由 value critic 在线反传。
5. 动作选择是 actor shortlist + progress critic scoring + adaptive shield + full physics verification，而不是端到端策略优化。

因此，当前系统有 actor 和 critic 两类模块，但算法本体不能写成标准 actor-critic。

## 5. 与 Safe Structured Candidate-Selection RL 的关系

当前系统已经具备目标方法族的关键构件：

- 动作是有限结构化候选。
- state 包含 partial schedule。
- actor 输出 candidate utility。
- critic 输出多头物理 progress/risk。
- shield 显式处理安全约束。
- full physics verification 作为最终裁判。

仍需继续补强的部分：

- 更稳定的 optimization-backed selection layer。
- 更明确的 constrained objective / safety budget。
- actor 对 shield intervention 和 plan-level counterfactual 反馈的吸收。
- progress critic 与未来可能的 value critic 的命名和职责拆分。
- 更深的 30 天滚动分层验证。

## 6. 后续迁移顺序

建议迁移顺序固定为：

1. 锁死 402，先验证 structured actor、progress critic、adaptive shield 是否在 paired benchmark 上有效。
2. 保持 `duration_h` fixed，继续只优化 `start_slot + transfer_idx/mode_idx + is_skip`。
3. 先强化 overload progress/risk head 和 confidence calibration。
4. 用 head-wise shield 做阈值标定，再用固定阈值重跑 paired benchmark。
5. 只有当 402 上不弱于 old physics-aware baseline 且 overload 不再是主要退化项时，才讨论扩到 5 feeder groups。
6. 未来若引入标准 value critic，必须单独命名，不得混淆当前 physics/progress critic。

