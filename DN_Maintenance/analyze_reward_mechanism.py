#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析当前奖励机制的问题
"""

import numpy as np

def analyze_current_reward_mechanism():
    """分析当前奖励机制"""
    print("=" * 80)
    print("📊 当前奖励机制分析")
    print("=" * 80)
    
    # 1. 分析单个节点的电压奖励
    print("\n1️⃣  单个节点电压奖励分析:")
    print("-" * 80)
    
    deviations = np.linspace(0, 0.2, 100)  # 0% 到 20% 的偏差
    rewards_normal = []
    rewards_important = []
    
    for dev in deviations:
        if 0 <= dev <= 0.05:
            r_normal = 100 * np.exp(-20 * dev)
            r_important = 200 * np.exp(-30 * dev)
        else:
            r_normal = -100 * np.exp(10 * (dev - 0.05))
            r_important = -200 * np.exp(15 * (dev - 0.05))
        rewards_normal.append(r_normal)
        rewards_important.append(r_important)
    
    print(f"   电压偏差 0% (理想):  普通节点奖励 = {rewards_normal[0]:.2f}, 重要节点奖励 = {rewards_important[0]:.2f}")
    print(f"   电压偏差 5% (临界):  普通节点奖励 = {rewards_normal[25]:.2f}, 重要节点奖励 = {rewards_important[25]:.2f}")
    print(f"   电压偏差 10% (越限): 普通节点奖励 = {rewards_normal[50]:.2f}, 重要节点奖励 = {rewards_important[50]:.2f}")
    print(f"   电压偏差 20% (严重): 普通节点奖励 = {rewards_normal[-1]:.2f}, 重要节点奖励 = {rewards_important[-1]:.2f}")
    
    # 2. 分析402个节点的总奖励
    print("\n2️⃣  402个节点的总奖励估算:")
    print("-" * 80)
    
    # 假设所有节点电压都是 1.0 (理想情况)
    total_reward_ideal = 402 * rewards_normal[0]
    total_v_deviation_ideal = -total_reward_ideal
    print(f"   理想情况 (所有节点 1.0 pu):")
    print(f"     - 单个时间槽总电压奖励: {total_reward_ideal:.2f}")
    print(f"     - v_deviation = -sum(voltage_rewards) = {total_v_deviation_ideal:.2f}")
    
    # 3. 分析91个时间槽的总奖励
    print("\n3️⃣  91个时间槽的总奖励:")
    print("-" * 80)
    
    total_v_deviation_all_slots_ideal = 91 * total_v_deviation_ideal
    base_reward = 91 * 1000
    print(f"   base_reward = 成功时间槽 * 1000 = {base_reward:.2f}")
    print(f"   total_v_deviation (91个理想时间槽) = {total_v_deviation_all_slots_ideal:.2f}")
    print(f"   deviation_penalty = total_v_deviation + 3*total_important_dev = (假设重要节点为1/4)")
    
    # 估算完整奖励
    total_important_dev = total_v_deviation_all_slots_ideal * 0.25  # 假设重要节点占25%
    deviation_penalty = total_v_deviation_all_slots_ideal + 3 * total_important_dev
    reward_ideal = base_reward - deviation_penalty
    
    print(f"   deviation_penalty = {deviation_penalty:.2f}")
    print(f"   reward = base_reward - deviation_penalty = {reward_ideal:.2f}")
    
    print("\n" + "=" * 80)
    print("❌ 问题诊断:")
    print("=" * 80)
    print("1. 逻辑混乱: v_deviation = -sum(voltage_rewards)，导致偏差变成了很大的负数")
    print("2. 数值膨胀: reward = base_reward - deviation_penalty 实际上变成了 base_reward + |deviation_penalty|")
    print("3. 指数函数导致数值范围过大")
    print("4. 没有对任务完成度、转供方案有效性等的奖励")
    print("=" * 80)

if __name__ == "__main__":
    analyze_current_reward_mechanism()
