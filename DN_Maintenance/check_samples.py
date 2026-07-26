#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查测试样本格式
"""

import os
import sys
import pickle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def main():
    data_dir = "/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance"
    sample_file = os.path.join(data_dir, "llm_training_samples", "samples_raw_20260316_021958.pkl")
    
    print("=" * 80)
    print("检查测试样本")
    print("=" * 80)
    
    with open(sample_file, 'rb') as f:
        samples = pickle.load(f)
    
    print(f"\n总样本数: {len(samples)}")
    
    print("\n第一个样本:")
    sample = samples[0]
    print(f"  Keys: {list(sample.keys())}")
    print(f"  Reward: {sample.get('reward')}")
    
    tasks = sample.get('tasks', [])
    print(f"\n任务数: {len(tasks)}")
    
    if tasks:
        print("\n第一个任务:")
        task = tasks[0]
        for k, v in task.items():
            print(f"  {k}: {v}")
    
    print("\n" + "=" * 80)
    print("现在测试用这些任务创建环境...")
    print("=" * 80)
    
    from task_env_yantian import GridMaintenanceEnvYantian
    from utils.data_utils import load_network_data
    
    net, feeders, feeder_map, inter_feeder_switch_map, load_data = load_network_data(data_dir)
    
    print("\n尝试创建环境...")
    try:
        env = GridMaintenanceEnvYantian(data_dir=data_dir, initial_tasks=tasks)
        print("  ✅ 环境创建成功!")
        
        print("\n尝试随机动作...")
        obs, state = env.reset()
        
        actions = []
        for agent_id in range(env.agent_num):
            region_tasks = [t for t in env.tasks if t.get('region_id') == agent_id]
            agent_actions = []
            
            for task in region_tasks:
                start = 2
                duration = task.get('duration_h', 4)
                transfer_options = task.get('transfer_options', [])
                transfer = 0 if transfer_options else 0
                
                agent_actions.append((start, duration, transfer))
            
            actions.append(agent_actions)
        
        print(f"  动作: {actions}")
        
        reward, done, info = env.step(actions)
        print(f"  奖励: {reward}")
        
    except Exception as e:
        print(f"  ❌ 错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
