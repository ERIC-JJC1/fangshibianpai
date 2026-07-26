#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成判别器训练样本
对于每个任务候选方案，评估其收敛概率和电压偏差
"""

import os
import sys
import json
import pickle
import random
import copy
import numpy as np
from datetime import datetime
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from task_env_yantian import GridMaintenanceEnvYantian
from utils.data_utils import load_network_data
from utils.llm_context import render_risk_prompt


class DiscriminatorSampleGenerator:
    """判别器样本生成器"""
    
    def __init__(self, data_dir='/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance'):
        self.data_dir = data_dir
        self.samples_dir = os.path.join(data_dir, 'llm_training_samples')
        os.makedirs(self.samples_dir, exist_ok=True)
        
        print("=== 加载网络数据 ===")
        self.net, self.feeders, self.feeder_map, self.inter_feeder_switch_map, self.load_data = load_network_data(data_dir)
        print(f"网络数据加载成功: {len(self.feeders)} 个馈线, {len(self.net.bus)} 个节点")
    
    def load_raw_samples(self, sample_file):
        """加载原始样本"""
        print(f"加载原始样本: {sample_file}")
        with open(sample_file, 'rb') as f:
            samples = pickle.load(f)
        print(f"加载了 {len(samples)} 个原始样本")
        return samples
    
    def generate_candidate_for_task(self, task, env, num_candidates=5):
        """为单个任务生成候选方案"""
        candidates = []
        transfer_options = task.get('transfer_options', [])
        num_transfers = len(transfer_options) if transfer_options else 1
        duration = task.get('duration_h', 4)
        
        for _ in range(num_candidates):
            start = random.randint(0, env.time_slots - duration)
            
            hour_of_day = start % 13
            if 0 <= hour_of_day < 2 or 10 <= hour_of_day < 13:
                start = random.randint(2, 9)
            
            transfer = random.randint(0, num_transfers - 1) if num_transfers > 0 else 0
            candidates.append((start, duration, transfer))
        
        return candidates
    
    def evaluate_candidate(self, task, candidate, original_tasks, env):
        """评估单个候选方案"""
        start, duration, transfer = candidate
        
        temp_tasks = copy.deepcopy(original_tasks)
        
        for t in temp_tasks:
            if t.get('task_id') == task.get('task_id'):
                t['assigned_time_idx'] = start
                t['duration'] = duration
                t['transfer_idx'] = transfer
                t['status'] = 'assigned'
            else:
                t['status'] = 'unassigned'
        
        temp_env = GridMaintenanceEnvYantian(data_dir=self.data_dir, initial_tasks=temp_tasks)
        
        try:
            actions = [[] for _ in range(temp_env.agent_num)]
            for agent_id in range(temp_env.agent_num):
                region_tasks = [t for t in temp_tasks if t.get('region_id') == agent_id]
                for t in region_tasks:
                    if t.get('status') == 'assigned':
                        actions[agent_id].append((
                            t.get('assigned_time_idx', 0),
                            t.get('duration', 4),
                            t.get('transfer_idx', 0)
                        ))
            
            obs, state = temp_env.reset()
            reward, done, info = temp_env.step(actions)
            
            results = []
            for t in range(temp_env.time_slots):
                r = temp_env._calculate_time_slot_reward(t)
                results.append(r)
            
            successful_slots = sum(1 for r in results if r['power_flow_success'])
            total_slots = temp_env.time_slots
            converge_prob = successful_slots / total_slots if total_slots > 0 else 0.0
            
            valid_results = [r for r in results if r['power_flow_success']]
            voltage_devs = [r['avg_voltage_deviation'] for r in valid_results if not np.isnan(r['avg_voltage_deviation'])]
            avg_voltage_dev = np.mean(voltage_devs) if voltage_devs else 0.1
            avg_voltage_dev = min(0.1, max(0.0, avg_voltage_dev))
            
            scheduled_tasks = [
                {
                    "task_id": t.get("task_id"),
                    "task_type": t.get("task_type"),
                    "element_id": t.get("node_id") or t.get("line_id") or t.get("switch_id"),
                    "feeder_id": t.get("feeder_id"),
                    "region_id": t.get("region_id"),
                    "start_slot": t.get("assigned_time_idx", 0),
                    "duration_h": t.get("duration", t.get("duration_h", 0)),
                    "transfer_idx": t.get("transfer_idx", 0),
                }
                for t in temp_tasks
                if t.get("status") == "assigned"
            ]
            context = temp_env.build_candidate_risk_context(
                task=task,
                start_slot=start,
                transfer_idx=transfer,
                scheduled_tasks=scheduled_tasks,
                overlap_intervals=[(item["start_slot"], item["duration_h"]) for item in scheduled_tasks],
                last_risk_summary=temp_env.last_reward_summary,
            )
            return converge_prob, avg_voltage_dev, reward, context
            
        except Exception as e:
            print(f"  评估失败: {e}")
            fallback_context = env.build_candidate_risk_context(
                task=task,
                start_slot=start,
                transfer_idx=transfer,
                scheduled_tasks=[],
                overlap_intervals=[],
                last_risk_summary=env.last_reward_summary,
            )
            return 0.5, 0.05, 0.0, fallback_context
    
    def generate_discriminator_samples(self, raw_samples, num_candidates_per_task=3):
        """生成判别器训练样本"""
        discriminator_samples = []
        
        print(f"\n开始生成判别器样本...")
        print(f"  原始样本数: {len(raw_samples)}")
        print(f"  每个任务候选数: {num_candidates_per_task}")
        
        for sample_idx, sample in enumerate(tqdm(raw_samples, desc="处理样本")):
            scenario_id = sample.get('scenario_id', f'sample_{sample_idx}')
            tasks = sample.get('tasks', [])
            
            env = GridMaintenanceEnvYantian(data_dir=self.data_dir, initial_tasks=tasks)
            
            for task in tasks:
                candidates = self.generate_candidate_for_task(task, env, num_candidates_per_task)
                
                for candidate_idx, candidate in enumerate(candidates):
                    converge_prob, voltage_dev, reward, context = self.evaluate_candidate(
                        task, candidate, tasks, env
                    )
                    prompt = render_risk_prompt(context)
                    
                    completion = json.dumps({
                        "converge_prob": float(converge_prob),
                        "voltage_deviation": float(voltage_dev)
                    }, ensure_ascii=False)
                    
                    discriminator_samples.append({
                        "sample_id": f"{scenario_id}_task{task['task_id']}_candidate{candidate_idx}",
                        "scenario_id": scenario_id,
                        "task_id": task['task_id'],
                        "candidate_idx": candidate_idx,
                        "prompt": prompt,
                        "context": context,
                        "completion": completion,
                        "converge_prob": float(converge_prob),
                        "voltage_deviation": float(voltage_dev),
                        "reward": float(reward) if reward is not None else 0.0
                    })
        
        return discriminator_samples
    
    def save_samples(self, samples, prefix="discriminator"):
        """保存样本"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        jsonl_path = os.path.join(self.samples_dir, f"samples_{prefix}_{timestamp}.jsonl")
        with open(jsonl_path, 'w', encoding='utf-8') as f:
            for sample in samples:
                f.write(json.dumps(sample, ensure_ascii=False) + '\n')
        
        pkl_path = os.path.join(self.samples_dir, f"samples_{prefix}_{timestamp}.pkl")
        with open(pkl_path, 'wb') as f:
            pickle.dump(samples, f)
        
        print(f"\n判别器样本已保存:")
        print(f"  JSONL: {jsonl_path}")
        print(f"  PKL: {pkl_path}")
        print(f"  样本总数: {len(samples)}")
        
        return jsonl_path, pkl_path


def main():
    """主函数"""
    print("=" * 70)
    print("       判别器训练样本生成")
    print("=" * 70)
    
    data_dir = "/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance"
    raw_sample_file = os.path.join(data_dir, "llm_training_samples", "samples_raw_20260316_021958.pkl")
    
    generator = DiscriminatorSampleGenerator(data_dir)
    
    raw_samples = generator.load_raw_samples(raw_sample_file)
    
    num_raw_samples_to_use = min(100, len(raw_samples))
    raw_samples_subset = random.sample(raw_samples, num_raw_samples_to_use)
    print(f"使用 {num_raw_samples_to_use} 个原始样本来生成判别器样本")
    
    discriminator_samples = generator.generate_discriminator_samples(
        raw_samples_subset,
        num_candidates_per_task=3
    )
    
    print("\n" + "=" * 70)
    print("       判别器样本统计")
    print("=" * 70)
    
    converge_probs = [s['converge_prob'] for s in discriminator_samples]
    voltage_devs = [s['voltage_deviation'] for s in discriminator_samples]
    
    print(f"\n收敛概率:")
    print(f"  均值: {np.mean(converge_probs):.4f}")
    print(f"  标准差: {np.std(converge_probs):.4f}")
    print(f"  最小值: {np.min(converge_probs):.4f}")
    print(f"  最大值: {np.max(converge_probs):.4f}")
    
    print(f"\n电压偏差:")
    print(f"  均值: {np.mean(voltage_devs):.4f}")
    print(f"  标准差: {np.std(voltage_devs):.4f}")
    print(f"  最小值: {np.min(voltage_devs):.4f}")
    print(f"  最大值: {np.max(voltage_devs):.4f}")
    
    generator.save_samples(discriminator_samples, prefix="discriminator")
    
    print("\n" + "=" * 70)
    print("判别器样本生成完成!")
    print("=" * 70)


if __name__ == "__main__":
    main()
