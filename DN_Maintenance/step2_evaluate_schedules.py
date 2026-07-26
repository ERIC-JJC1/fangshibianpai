#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分步执行LLM策略测试
步骤2: 评估LLM生成的调度方案
"""

import os
import sys
import json
import pickle
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from task_env_yantian import GridMaintenanceEnvYantian
from utils.data_utils import load_network_data


def evaluate_schedule(env, tasks, schedule):
    if not schedule:
        return None

    task_map = {t['task_id']: t for t in tasks}
    actions = [[] for _ in range(env.agent_num)]

    for item in schedule:
        task_id = item.get('task_id')
        start = item.get('start_time_slot', 0)
        duration = item.get('duration', 4)
        transfer = item.get('transfer_option', 0)

        if task_id in task_map:
            task = task_map[task_id]
            region_id = task.get('region_id', 0)
            if region_id < len(actions):
                actions[region_id].append((start, duration, transfer))

    for agent_id in range(env.agent_num):
        region_tasks = [t for t in tasks if t.get('region_id') == agent_id]
        while len(actions[agent_id]) < len(region_tasks):
            actions[agent_id].append((0, 4, 0))

    try:
        obs, state = env.reset()
        reward, done, info = env.step(actions)
        return reward
    except Exception as e:
        print(f"评估失败: {str(e)}")
        return None


def main():
    data_dir = "/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance"
    schedule_file = os.path.join(data_dir, "llm_schedules.json")

    print("=" * 70)
    print("步骤2: 评估LLM调度方案")
    print("=" * 70)

    print("\n[1/3] 加载LLM生成的调度...")
    with open(schedule_file, 'r', encoding='utf-8') as f:
        results = json.load(f)
    print(f"   加载了 {len(results)} 个调度方案")

    print("\n[2/3] 初始化环境...")
    env = GridMaintenanceEnvYantian(data_dir=data_dir)
    print(f"   环境初始化成功")

    print("\n[3/3] 评估调度方案...")
    eval_results = []

    for item in results:
        tasks = item.get('tasks', [])
        expected_reward = item.get('expected_reward', 0)
        llm_schedule = item.get('llm_schedule', None)

        if llm_schedule:
            llm_reward = evaluate_schedule(env, tasks, llm_schedule)
        else:
            llm_reward = None

        eval_results.append({
            'sample_id': item['sample_id'],
            'expected_reward': expected_reward,
            'llm_reward': llm_reward,
            'schedule_valid': llm_schedule is not None
        })

        status = "✓" if llm_schedule else "✗"
        llm_reward_str = f"{llm_reward:.2f}" if llm_reward is not None else "N/A"
        print(f"   {status} 样本 {item['sample_id']}: 期望={expected_reward:.2f}, LLM={llm_reward_str}")

    print("\n" + "=" * 70)
    print("       LLM策略评估结果")
    print("=" * 70)

    valid_results = [r for r in eval_results if r['llm_reward'] is not None]

    if valid_results:
        avg_expected = np.mean([r['expected_reward'] for r in valid_results])
        avg_llm = np.mean([r['llm_reward'] for r in valid_results])

        print(f"\n有效测试数: {len(valid_results)}")
        print(f"期望平均奖励: {avg_expected:.4f}")
        print(f"LLM平均奖励:  {avg_llm:.4f}")
        
        if avg_expected > 0:
            ratio = avg_llm / avg_expected * 100
            print(f"相对启发式: {ratio:.1f}%")
    else:
        print("\n⚠️ 没有有效的LLM调度方案可供评估")
        print("   基础Qwen模型对JSON格式解析能力有限")

    print("\n" + "=" * 70)
    print("💡 建议: 进行LLM微调后可以显著提升调度方案生成质量")
    print("=" * 70)


if __name__ == "__main__":
    main()
