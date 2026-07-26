# 安全骨干约束的预测感知候选选择方法

英文名称：**Safety-Backbone-Constrained Forecast-Aware Candidate Selection (SBC-FACS)**。

本项目当前冻结的方法不是一个端到端自动排程器，也不是让大模型直接生成检修计划。它解决的是一个更收敛、更容易物理校核的问题：在给定固定工期检修任务和预定义运行方式/转供方案的前提下，从结构化候选中选择合适的开始时刻、转供方式以及是否跳过当前窗口。

## 方法边界

当前方法的基本线为 **安全骨干约束的候选选择主线（Safety-Backbone-Constrained Candidate Selection (SBC-CS)）**。它由以下模块组成：

1. **安全骨干（old physics-aware safety backbone）**：先用已有物理规则和安全启发式给出可靠的安全下限，保证即使智能侧车不介入，也有可执行的保守方案。
2. **安全候选短名单（safe shortlist）**：从候选池中筛出一小批已通过基础安全筛查的候选，限制大模型/critic 只能在安全候选内部做局部择优。
3. **进展评价侧车（progress critic sidecar）**：利用历史结构化案例学习到的风险/进展判断能力，在安全短名单内识别更有安全裕度或更有收益的候选。它不是全局 planner，不是全局 veto，也不是操作票生成器。
4. **安全保持型渐进重排序盾（实现名：softshield_v2）**：控制 sidecar 的温和重排序介入，防止它越过安全骨干和物理边界。
5. **适用域门控（applicability gate）**：根据馈线类型、负荷风险、转供资源和候选空间决定是否启用 sidecar。轻载和转供紧张场景默认关闭或严格限制；重载、拓扑复杂、高负荷复杂场景推荐启用；转供丰富场景条件启用并记录安全-收益权衡。
6. **完整物理校核（full physics verification）**：最终结果必须通过潮流/安全指标校核，任何 surrogate 或 LLM 判断都不能替代最终物理裁判。

## 滚动预测扩展

滚动版本在上述框架上加入 15d / 7d / 3d 多阶段预测更新机制：15d 生成初始粗计划，7d 承担主要常规风险修正，3d 更偏向执行前应急校正。滚动版本同时引入 synthetic forecast uncertainty、freeze window、rescheduling cost、uncertainty-aware sidecar，以及 actual_load_replay 下的 full physics verification。

需要强调：当前 rolling forecast 中的 15d / 7d / 3d forecast 是 **synthetic forecast uncertainty**，用于机制验证，不能表述为真实负荷预测数据实验。
