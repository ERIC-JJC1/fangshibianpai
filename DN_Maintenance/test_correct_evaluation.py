#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
旧版综合测试脚本。

LEGACY LLM-AS-PLANNER TEST:
该脚本直接让 LLM 生成完整调度方案，是早期实验口径。当前冻结主链路不是
end-to-end LLM planner；duration_h 是固定任务输入，不是当前优化变量。
"""

import os
import sys
import json
import csv
import pickle
import random
import numpy as np
from datetime import datetime
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from task_env_yantian import GridMaintenanceEnvYantian
from utils.data_utils import load_network_data
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


class LLMPlanner:
    """直接用LLM生成调度方案的规划器"""
    
    def __init__(self, model_path, use_cuda=True):
        self.model_path = model_path
        self.use_cuda = use_cuda
        self.load_model()
    
    def load_model(self):
        print(f"\n加载LLM模型: {os.path.basename(self.model_path)}...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            dtype=torch.bfloat16,
            trust_remote_code=True
        )
        
        if self.use_cuda and torch.cuda.is_available():
            self.model = self.model.to("cuda")
            print("  使用GPU")
        
        self.model.eval()
        print("  ✅ 加载成功")
    
    def build_prompt(self, tasks, load_data):
        """构建和微调时一样的prompt"""
        
        task_desc = []
        for task in tasks:
            priority_str = {1: '高(1)', 2: '中(2)', 3: '低(3)'}.get(task.get('priority', 2), '中(2)')
            task_str = f"任务{task['task_id']}: {task['task_type']}类型，位于馈线{task['feeder_id']}，优先级{priority_str}，持续时间{task['duration_h']}小时"
            task_desc.append(task_str)
        
        load_info = ""
        if load_data:
            p_active_profiles = load_data.get('p_active_profiles', [])
            pv_output = load_data.get('pv_output', [])
            
            if p_active_profiles and len(p_active_profiles) > 0:
                all_loads = np.array(p_active_profiles)
                avg_peak = np.max(np.mean(all_loads, axis=0)) / 1000
                avg_valley = np.min(np.mean(all_loads, axis=0)) / 1000
                num_slots = all_loads.shape[1]
                
                pv_max = 0
                if pv_output and len(pv_output) > 0:
                    all_pv = np.array(pv_output)
                    pv_max = np.max(np.sum(all_pv, axis=0)) / 1000
                
                load_info = f"""
【负荷曲线信息】
  负荷时段数: {num_slots}
  平均负荷峰值: {avg_peak:.2f} MW
  平均负荷谷值: {avg_valley:.2f} MW
  新能源最大出力: {pv_max:.2f} MW"""
        
        prompt = f"""配电网检修计划编排任务:

【可用任务列表】
{chr(10).join(task_desc)}{load_info}


请为这些任务提供最优的检修计划编排方案。
请以JSON格式输出答案，包含每个任务的task_id、start_time_slot（开始时段）、duration（持续时间）和transfer_option（转供选项）。"""
        
        return prompt
    
    def generate_schedule(self, tasks, load_data, num_attempts=3):
        """生成调度方案"""
        
        prompt = self.build_prompt(tasks, load_data)
        
        for attempt in range(num_attempts):
            try:
                messages = [{"role": "user", "content": prompt}]
                text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
                
                inputs = self.tokenizer(text, return_tensors="pt", max_length=1024, truncation=True)
                
                if self.use_cuda and torch.cuda.is_available():
                    inputs = {k: v.to("cuda") for k, v in inputs.items()}
                
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=1024,
                        temperature=0.3 if attempt == 0 else 0.7,
                        do_sample=True,
                        top_p=0.9,
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=self.tokenizer.eos_token_id
                    )
                
                response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                response = response.replace(text, "").strip()
                
                import re
                json_match = re.search(r'\[.*\]', response, re.DOTALL)
                if json_match:
                    schedule = json.loads(json_match.group())
                    return schedule
                
            except Exception as e:
                print(f"  尝试 {attempt+1} 失败: {e}")
                continue
        
        return None
    
    def schedule_to_actions(self, schedule, tasks, env):
        """将LLM生成的调度转换为环境动作"""
        try:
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
            
            return actions
        except Exception as e:
            print(f"  转换动作失败: {e}")
            return None


class CorrectEvaluator:
    """正确的评估器"""
    
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.results_dir = os.path.join(data_dir, 'evaluation_results')
        os.makedirs(self.results_dir, exist_ok=True)
        
        print("=" * 80)
        print("加载网络数据")
        print("=" * 80)
        self.net, self.feeders, self.feeder_map, self.inter_feeder_switch_map, self.load_data = load_network_data(data_dir)
        print(f"  ✅ 网络数据加载成功: {len(self.feeders)} 个馈线, {len(self.net.bus)} 个节点")
    
    def random_policy(self, env, num_trials=10):
        """随机策略"""
        best_reward = float('-inf')
        
        for trial in range(num_trials):
            obs, state = env.reset()
            actions = []
            for agent_id in range(env.agent_num):
                region_tasks = [t for t in env.tasks if t.get('region_id') == agent_id]
                agent_actions = []
                for task in region_tasks:
                    start = random.randint(0, env.time_slots - 1)
                    duration = task.get('duration_h', 4)
                    transfer_options = task.get('transfer_options', [])
                    transfer = random.randint(0, max(0, len(transfer_options) - 1))
                    agent_actions.append((start, duration, transfer))
                actions.append(agent_actions)
            reward, done, info = env.step(actions)
            if reward > best_reward:
                best_reward = reward
        
        return best_reward
    
    def heuristic_policy(self, env, num_trials=50):
        """启发式策略"""
        best_reward = float('-inf')
        
        for trial in range(num_trials):
            obs, state = env.reset()
            actions = []
            for agent_id in range(env.agent_num):
                region_tasks = [t for t in env.tasks if t.get('region_id') == agent_id]
                agent_actions = []
                for task in region_tasks:
                    avoid_slots = list(range(0, 2)) + list(range(10, 13))
                    valid_slots = [s for s in range(env.time_slots) if s % 13 not in avoid_slots]
                    if valid_slots:
                        start = random.choice(valid_slots)
                    else:
                        start = random.randint(0, env.time_slots - 1)
                    duration = task.get('duration_h', 4)
                    transfer_options = task.get('transfer_options', [])
                    if transfer_options and len(transfer_options) > 1:
                        transfer = random.randint(1, len(transfer_options) - 1)
                    else:
                        transfer = 0
                    agent_actions.append((start, duration, transfer))
                actions.append(agent_actions)
            reward, done, info = env.step(actions)
            if reward > best_reward:
                best_reward = reward
        
        return best_reward
    
    def llm_policy(self, planner, env, tasks, num_trials=5):
        """LLM策略：直接生成调度方案"""
        rewards = []
        
        for trial in range(num_trials):
            obs, state = env.reset()
            
            schedule = planner.generate_schedule(tasks, self.load_data)
            if schedule is None:
                continue
            
            actions = planner.schedule_to_actions(schedule, tasks, env)
            if actions is None:
                continue
            
            reward, done, info = env.step(actions)
            rewards.append(reward)
            print(f"    尝试 {trial+1}: 奖励 = {reward:.2f}")
        
        if rewards:
            return max(rewards), np.mean(rewards)
        return None, None
    
    def run_evaluation(self, test_samples, base_planner, finetuned_planner):
        """运行完整评估"""
        results = []
        
        print("\n" + "=" * 80)
        print("开始综合评估")
        print("=" * 80)
        
        for i, sample in enumerate(test_samples):
            print(f"\n--- 样本 {i+1}/{len(test_samples)} ---")
            
            tasks = sample.get('tasks', [])
            heuristic_reward = sample.get('reward', 0)
            
            print(f"  启发式奖励: {heuristic_reward:.2f}")
            
            env = GridMaintenanceEnvYantian(data_dir=self.data_dir, initial_tasks=tasks)
            
            random_reward = self.random_policy(env, num_trials=10)
            print(f"  随机策略最佳: {random_reward:.2f}")
            
            heuristic_best = self.heuristic_policy(env, num_trials=50)
            print(f"  启发式策略最佳: {heuristic_best:.2f}")
            
            base_best, base_avg = self.llm_policy(base_planner, env, tasks, num_trials=3)
            if base_best is not None:
                print(f"  原始LLM最佳: {base_best:.2f}, 平均: {base_avg:.2f}")
            
            finetuned_best, finetuned_avg = self.llm_policy(finetuned_planner, env, tasks, num_trials=3)
            if finetuned_best is not None:
                print(f"  微调LLM最佳: {finetuned_best:.2f}, 平均: {finetuned_avg:.2f}")
            
            results.append({
                'sample_id': i,
                'heuristic_reward': heuristic_reward,
                'random_reward': random_reward,
                'heuristic_best': heuristic_best,
                'base_best': base_best,
                'base_avg': base_avg,
                'finetuned_best': finetuned_best,
                'finetuned_avg': finetuned_avg
            })
        
        return results
    
    def save_and_print_results(self, results):
        """保存并打印结果"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        csv_path = os.path.join(self.results_dir, f'correct_evaluation_{timestamp}.csv')
        with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow([
                '样本ID', '启发式原始', '随机最佳', '启发式最佳', 
                '原始LLM最佳', '原始LLM平均', '微调LLM最佳', '微调LLM平均'
            ])
            for r in results:
                writer.writerow([
                    r['sample_id'],
                    f"{r['heuristic_reward']:.2f}",
                    f"{r['random_reward']:.2f}",
                    f"{r['heuristic_best']:.2f}",
                    f"{r['base_best']:.2f}" if r['base_best'] else 'N/A',
                    f"{r['base_avg']:.2f}" if r['base_avg'] else 'N/A',
                    f"{r['finetuned_best']:.2f}" if r['finetuned_best'] else 'N/A',
                    f"{r['finetuned_avg']:.2f}" if r['finetuned_avg'] else 'N/A'
                ])
        
        print("\n" + "=" * 80)
        print("综合结果统计")
        print("=" * 80)
        
        valid_base = [r for r in results if r['base_best'] is not None]
        valid_finetuned = [r for r in results if r['finetuned_best'] is not None]
        
        print(f"\n测试样本数: {len(results)}")
        
        heuristic_avg = np.mean([r['heuristic_reward'] for r in results])
        random_avg = np.mean([r['random_reward'] for r in results])
        heuristic_best_avg = np.mean([r['heuristic_best'] for r in results])
        
        print(f"\n【启发式原始】 平均: {heuristic_avg:.2f}")
        print(f"【随机策略】   平均: {random_avg:.2f}")
        print(f"【启发式最佳】 平均: {heuristic_best_avg:.2f}")
        
        if valid_base:
            base_best_avg = np.mean([r['base_best'] for r in valid_base])
            base_avg_avg = np.mean([r['base_avg'] for r in valid_base])
            print(f"\n【原始LLM】    最佳平均: {base_best_avg:.2f}, 平均: {base_avg_avg:.2f}")
            print(f"              有效率: {len(valid_base)}/{len(results)} ({len(valid_base)/len(results)*100:.1f}%)")
        
        if valid_finetuned:
            finetuned_best_avg = np.mean([r['finetuned_best'] for r in valid_finetuned])
            finetuned_avg_avg = np.mean([r['finetuned_avg'] for r in valid_finetuned])
            print(f"\n【微调LLM】    最佳平均: {finetuned_best_avg:.2f}, 平均: {finetuned_avg_avg:.2f}")
            print(f"              有效率: {len(valid_finetuned)}/{len(results)} ({len(valid_finetuned)/len(results)*100:.1f}%)")
            
            if valid_base and valid_finetuned:
                improvement = ((finetuned_best_avg - base_best_avg) / abs(base_best_avg) * 100) if base_best_avg != 0 else 0
                print(f"\n【微调提升】  相对于原始LLM: {improvement:+.1f}%")
        
        print(f"\n详细结果已保存: {csv_path}")
        print("=" * 80)


def main():
    data_dir = "/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance"
    base_model_path = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"
    finetuned_model_path = os.path.join(data_dir, "finetuned_model_qwen_improved")
    sample_file = os.path.join(data_dir, "llm_training_samples", "samples_raw_20260316_021958.pkl")
    
    print("=" * 80)
    print("正确的综合评估 - 直接让LLM生成调度方案")
    print("=" * 80)
    
    print("\n[1/5] 加载测试样本...")
    with open(sample_file, 'rb') as f:
        samples = pickle.load(f)
    test_samples = random.sample(samples, min(10, len(samples)))
    print(f"  测试样本数: {len(test_samples)}")
    
    print("\n[2/5] 初始化评估器...")
    evaluator = CorrectEvaluator(data_dir)
    
    print("\n[3/5] 初始化原始LLM规划器...")
    base_planner = LLMPlanner(base_model_path, use_cuda=True)
    
    print("\n[4/5] 初始化微调LLM规划器...")
    finetuned_planner = LLMPlanner(finetuned_model_path, use_cuda=True)
    
    print("\n[5/5] 运行综合评估...")
    results = evaluator.run_evaluation(test_samples, base_planner, finetuned_planner)
    
    evaluator.save_and_print_results(results)
    
    print("\n" + "=" * 80)
    print("评估完成!")
    print("=" * 80)


if __name__ == "__main__":
    main()
