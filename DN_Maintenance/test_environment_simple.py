#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单的环境测试脚本
"""

import os
import sys
import pickle
import random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from task_env_yantian import GridMaintenanceEnvYantian


def test_environment():
    data_dir = "/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance"
    sample_file = os.path.join(data_dir, "llm_training_samples", "samples_raw_20260316_021958.pkl")
    
    print("=" * 80)
    print("   环境测试")
    print("=" * 80)
    
    print("\n[1] 加载测试样本...")
    with open(sample_file, 'rb') as f:
        samples = pickle.load(f)
    sample = random.choice(samples)
    tasks = sample.get('tasks', [])
    print(f"   测试样本任务数: {len(tasks)}")
    print(f"   启发式奖励: {sample.get('reward', 0):.2f}")
    
    print("\n[2] 创建环境...")
    try:
        # 重定向stdout以减少输出
        import io
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        
        env = GridMaintenanceEnvYantian(data_dir=data_dir, initial_tasks=tasks)
        
        # 恢复stdout
        sys.stdout = old_stdout
        
        print("   ✅ 环境创建成功")
        print(f"   智能体数: {env.agent_num}")
        print(f"   时间槽数: {env.time_slots}")
    except Exception as e:
        sys.stdout = old_stdout
        print(f"   ❌ 环境创建失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n[3] 创建简单的调度方案...")
    actions = [[] for _ in range(env.agent_num)]
    for agent_id in range(env.agent_num):
        region_tasks = [t for t in tasks if t.get('region_id') == agent_id]
        for task in region_tasks:
            actions[agent_id].append((0, 4, 0))
    
    print("   ✅ 调度方案创建成功")
    
    print("\n[4] 执行调度...")
    try:
        # 重定向stdout以减少输出
        import io
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        
        obs, state = env.reset()
        reward, done, info = env.step(actions)
        
        # 恢复stdout
        sys.stdout = old_stdout
        
        print(f"   ✅ 调度执行成功")
        print(f"   奖励: {reward:.4f}")
    except Exception as e:
        sys.stdout = old_stdout
        print(f"   ❌ 调度执行失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n" + "=" * 80)
    print("测试完成!")
    print("=" * 80)


if __name__ == "__main__":
    test_environment()
