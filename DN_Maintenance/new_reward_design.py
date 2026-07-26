#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
新奖励机制设计文档
"""

def print_new_reward_design():
    """打印新奖励机制设计"""
    print("=" * 80)
    print("🎯 新奖励机制设计方案")
    print("=" * 80)
    
    print("\n📋 设计原则:")
    print("-" * 80)
    print("1. 数值范围可控: 总奖励在 [-1000, 1000] 范围内")
    print("2. 逻辑清晰: 每个组成部分都有明确含义")
    print("3. 多目标平衡: 同时考虑多个优化目标")
    print("4. 惩罚明确: 对违规行为有明确的惩罚")
    
    print("\n🎯 奖励组成部分:")
    print("-" * 80)
    
    print("\n1️⃣  基础奖励 (权重: 0.3):")
    print("   - 目的: 鼓励潮流计算成功")
    print("   - 计算:")
    print("     • 成功时间槽比例: success_ratio = successful_slots / total_slots")
    print("     • 基础奖励: base_reward = 300 * success_ratio")
    print("   - 范围: [0, 300]")
    
    print("\n2️⃣  电压质量奖励 (权重: 0.3):")
    print("   - 目的: 鼓励电压接近额定值 (1.0 pu)")
    print("   - 计算:")
    print("     • 平均电压偏差: avg_voltage_deviation = mean(|v - 1.0| for all buses)")
    print("     • 使用线性映射:")
    print("       - dev ≤ 0.01 (±1%): 100分 (优秀)")
    print("       - dev ≤ 0.03 (±3%): 70分  (良好)")
    print("       - dev ≤ 0.05 (±5%): 40分  (合格)")
    print("       - dev > 0.05: 0分 (不合格)")
    print("     • 电压奖励: voltage_reward = 300 * (score / 100)")
    print("   - 范围: [0, 300]")
    
    print("\n3️⃣  重要节点电压奖励 (权重: 0.2):")
    print("   - 目的: 更重视重要节点（馈线根节点）的电压质量")
    print("   - 计算:")
    print("     • 与普通节点相同的评分标准")
    print("     • 重要节点奖励: important_reward = 200 * (score / 100)")
    print("   - 范围: [0, 200]")
    
    print("\n4️⃣  线路负载奖励 (权重: 0.1):")
    print("   - 目的: 鼓励线路不过载")
    print("   - 计算:")
    print("     • 最大线路负载率: max_loading")
    print("     • 评分标准:")
    print("       - max_loading ≤ 50%: 100分 (优秀)")
    print("       - max_loading ≤ 70%: 70分  (良好)")
    print("       - max_loading ≤ 100%: 40分 (合格)")
    print("       - max_loading > 100%: 0分 (不合格)")
    print("     • 线路负载奖励: loading_reward = 100 * (score / 100)")
    print("   - 范围: [0, 100]")
    
    print("\n5️⃣  转供方案奖励 (权重: 0.1):")
    print("   - 目的: 鼓励使用转供方案")
    print("   - 计算:")
    print("     • 有活跃任务且使用了非默认转供方案: +100")
    print("     • 有活跃任务但使用默认转供方案: +50")
    print("     • 无活跃任务: +100 (基准分)")
    print("   - 范围: [50, 100]")
    
    print("\n⚠️  惩罚项:")
    print("-" * 80)
    
    print("\n1️⃣  电压越限惩罚:")
    print("   - 每个电压越限节点: -10")
    print("   - 封顶: -200")
    
    print("\n2️⃣  线路过载惩罚:")
    print("   - 每条过载线路: -20")
    print("   - 封顶: -200")
    
    print("\n3️⃣  潮流计算失败惩罚:")
    print("   - 每个失败时间槽: -50")
    print("   - 封顶: -500")
    
    print("\n📊 总奖励计算:")
    print("-" * 80)
    print("total_reward = (base_reward + voltage_reward + important_reward + ")
    print("                loading_reward + transfer_reward)")
    print("total_reward -= (voltage_violation_penalty + line_overload_penalty + ")
    print("                 power_flow_failure_penalty)")
    print("total_reward = clip(total_reward, -1000, 1000)")
    
    print("\n" + "=" * 80)
    print("✅ 设计优势:")
    print("=" * 80)
    print("1. 数值范围可控: [-1000, 1000]")
    print("2. 多目标平衡: 同时考虑6个优化目标")
    print("3. 逻辑清晰: 每个组成部分都有明确含义")
    print("4. 可解释性强: 容易理解为什么得到这个奖励")
    print("5. 易于调整: 可以通过调整权重来优化不同目标")
    print("=" * 80)

if __name__ == "__main__":
    print_new_reward_design()
