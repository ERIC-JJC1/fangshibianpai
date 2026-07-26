# 项目主线方法定义（冻结版）

## 问题定义

本项目当前固定研究问题为：**固定工期配电网检修任务的开始时刻选择 + 预定义运行方式 / 转供方案选择问题**。

直接决策变量包括：

- `candidate_id`
- `start_slot`
- `transfer_idx / mode_idx`
- `is_skip`

当前不作为优化变量的内容包括：

- `duration_h`：固定输入，不由模型优化；
- 停复役动作；
- 设备级执行建议；
- 操作顺序；
- 操作票文本。

## 静态 / 单窗口主线

当前静态候选选择主线定义为：

**old physics-aware safety backbone + safe shortlist + progress critic sidecar + softshield_v2 + applicability gate + full physics verification**

含义如下：

1. **old physics-aware safety backbone** 提供安全下限和兜底候选，不以最大 reward 为唯一目标。
2. **safe shortlist** 将候选空间限制到结构化、规则可解释、相对安全的候选集合。
3. **progress critic sidecar** 只在 safe shortlist 内做风险评估、过程校验或重排序。
4. **softshield_v2** 控制 sidecar 的温和介入，避免破坏安全边界。
5. **applicability gate** 根据 feeder 类型和 case bucket 决定是否启用 sidecar。
6. **full physics verification** 是最终物理裁判，不能被 surrogate 或 LLM 替代。

## Rolling Forecast 扩展主线

rolling 扩展定义为：

**15d / 7d / 3d rolling horizon + synthetic forecast uncertainty + uncertainty-aware sidecar + freeze window + rescheduling cost + actual_load_replay full physics verification**

该扩展用于研究不同预测时间尺度下的滚动修正能力。当前 15d / 7d / 3d forecast 是 **synthetic forecast uncertainty**，不能写成真实负荷预测数据实验。最终安全指标应来自 `actual_load_replay + full physics verification`。

## LLM / Qwen / GLM 作用边界

LLM / Qwen / GLM / progress critic 的固定角色是：

**safe shortlist 内的 sidecar / residual / process verifier / risk scorer / reranker**。

它不是：

- 全局 planner；
- 全局 veto 中心；
- 全局 fallback 主裁判；
- 端到端操作票生成器；
- 标准 actor-critic 中的 value critic。

只有在报告或日志中同时存在 backend/checkpoint 加载、scorer 调用、activation、decision trace 或 changed decision 证据时，才允许把某轮 planner-level 结果归因于 Qwen/LoRA/GLM。否则只能说使用了 structured sidecar / rule / softshield / rolling 机制。

## 数据边界

- `data/converted_feeder_groups/` 上的实验只能称为 **converted/simplified feeder-group controlled validation**。
- 这些结果不能称为 actual engineering validation、field deployment 或 real feeder operational proof。
- actual feeder 方向目前应表述为 **actual-data readiness / preflight**，除非后续实际馈线 offline pilot 真实跑完并通过。
