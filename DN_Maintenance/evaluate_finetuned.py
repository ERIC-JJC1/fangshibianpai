#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完整的强化学习算法有效性评估工具
- 包含：随机策略、启发式策略、RL策略、原始LLM策略、微调LLM策略
"""

import os
import sys
import json
import csv
import numpy as np
import random
import copy

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from task_env_yantian import GridMaintenanceEnvYantian
from utils.data_utils import load_network_data
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


class FinetunedLLMService:
    """微调后的LLM预测服务"""
    
    def __init__(self, model_path="/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct", finetuned_path=None):
        self.base_model_path = model_path
        self.finetuned_path = finetuned_path
        self.tokenizer = None
        self.model = None
        self.load_data = None
        self.load_models()
    
    def set_load_data(self, load_data):
        self.load_data = load_data
    
    def load_models(self):
        try:
            model_to_use = self.finetuned_path if self.finetuned_path else self.base_model_path
            print(f"\n=== 加载LLM模型: {os.path.basename(model_to_use)} ===")
            
            print("  加载Tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(model_to_use, trust_remote_code=True)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            print("  加载Model (bfloat16)...")
            self.model = AutoModelForCausalLM.from_pretrained(
                model_to_use,
                dtype=torch.bfloat16,
                trust_remote_code=True
            )
            
            if torch.cuda.is_available():
                self.model = self.model.to("cuda")
                print("  使用GPU")
            
            self.model.eval()
            print(f"✅ 模型加载成功!")
            
        except Exception as e:
            print(f"❌ LLM模型加载失败: {str(e)}")
            self.tokenizer = None
            self.model = None
    
    def generate_schedule_directly(self, tasks):
        """直接使用LLM生成调度方案"""
        if self.tokenizer is None or self.model is None:
            return None
        
        try:
            task_desc = []
            for task in tasks:
                task_str = f"T{task['task_id']}: {task['task_type']} at feeder {task['feeder_id']}, "
                task_str += f"priority {task['priority']}, duration {task['duration_h']}h"
                task_desc.append(task_str)

            prompt = f"""Grid Maintenance Scheduling Task:
Available Tasks:
{chr(10).join(task_desc)}

Please provide the optimal scheduling plan for these tasks.
Format your answer as JSON with task_id, start_time_slot, duration, and transfer_option for each task."""

            messages = [{"role": "user", "content": prompt}]
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            
            inputs = self.tokenizer(text, return_tensors="pt", max_length=1024, truncation=True)
            
            if torch.cuda.is_available():
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=512,
                    temperature=0.2,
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
                return json.loads(json_match.group())
            
            return None
            
        except Exception as e:
            print(f"  LLM生成失败: {str(e)}")
            return None


class CompleteRLEvaluator:
    """完整的强化学习算法评估器"""
    
    def __init__(self, data_dir, finetuned_model_path=None):
        self.data_dir = data_dir
        self.finetuned_model_path = finetuned_model_path
        self.results_dir = os.path.join(data_dir, 'evaluation_results')
        os.makedirs(self.results_dir, exist_ok=True)
        
        print("=== 加载网络数据 ===")
        self.net, self.feeders, self.feeder_map, self.inter_feeder_switch_map, self.load_data = load_network_data(data_dir)
        print(f"网络数据加载成功: {len(self.feeders)} 个馈线, {len(self.net.bus)} 个节点")
        
        self.llm_service_base = FinetunedLLMService()
        self.llm_service_base.set_load_data(self.load_data)
        
        if self.finetuned_model_path:
            self.llm_service_finetuned = FinetunedLLMService(finetuned_path=self.finetuned_model_path)
            self.llm_service_finetuned.set_load_data(self.load_data)
        
        self._show_scenario_statistics()
    
    def _show_scenario_statistics(self):
        print("\n" + "=" * 80)
        print("                     真实场景统计信息")
        print("=" * 80)
        
        if hasattr(self.load_data, 'get'):
            p_active_profiles = self.load_data.get('p_active_profiles', [])
            if p_active_profiles and len(p_active_profiles) > 0:
                all_loads = np.array(p_active_profiles)
                print(f"  节点数量: {all_loads.shape[0]}")
                print(f"  时间槽数量: {all_loads.shape[1]}")
                print(f"  有功功率范围: {np.min(all_loads):.2f} - {np.max(all_loads):.2f} kW")
                print(f"  平均有功功率: {np.mean(all_loads):.2f} kW")
        
        print("=" * 80)
    
    def generate_test_tasks(self, num_tasks=10):
        print(f"\n=== 生成 {num_tasks} 个测试任务 ===")
        
        tasks = []
        task_id = 1
        
        for _ in range(num_tasks):
            feeder_idx = random.randint(0, len(self.feeders)-1) if self.feeders else 0
            feeder = self.feeders[feeder_idx] if feeder_idx < len(self.feeders) else (self.feeders[0] if self.feeders else [])
            
            task_type = random.choice(['node', 'line', 'switch'])
            
            if task_type == 'node' and feeder:
                node_id = random.choice(feeder)
                tasks.append({
                    "task_id": task_id,
                    "task_type": "node",
                    "feeder_id": feeder_idx + 1,
                    "node_id": node_id,
                    "start_time": f"2025-05-01 {random.randint(7,17):02d}:00",
                    "duration_h": random.choice([4, 6, 8]),
                    "priority": random.randint(1, 3),
                    "equipment": {"nodes": [node_id]},
                    "equipment_counts": {"nodes": 1},
                    "affected_buses": [node_id],
                    "needs_transfer": True,
                    "desc": f"馈线{feeder_idx+1}节点{node_id}检修"
                })
            task_id += 1
        
        print(f"  成功生成 {len(tasks)} 个测试任务")
        return tasks[:num_tasks]
    
    def random_policy(self, env, num_trials=30):
        print(f"\n=== 随机策略测试 ({num_trials}次) ===")
        
        best_reward = float('-inf')
        best_metrics = None
        reward_history = []
        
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
                    
                    if transfer_options:
                        transfer = random.randint(0, len(transfer_options) - 1)
                    else:
                        transfer = 0
                    
                    agent_actions.append((start, duration, transfer))
                
                actions.append(agent_actions)
            
            reward, done, info = env.step(actions)
            reward_history.append(reward)
            
            if reward > best_reward:
                best_reward = reward
                best_metrics = self._extract_metrics(env)
                print(f"  试验 {trial+1}: 奖励 = {reward:.4f} (新最佳!)")
            else:
                if (trial + 1) % 10 == 0:
                    print(f"  试验 {trial+1}: 奖励 = {reward:.4f}")
        
        return {
            'best_reward': best_reward,
            'avg_reward': np.mean(reward_history),
            'std_reward': np.std(reward_history),
            'reward_history': reward_history,
            'best_metrics': best_metrics
        }
    
    def heuristic_policy(self, env, num_trials=200):
        print(f"\n=== 启发式策略测试 ({num_trials}次) ===")
        
        best_reward = float('-inf')
        best_metrics = None
        reward_history = []
        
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
            reward_history.append(reward)
            
            if reward > best_reward:
                best_reward = reward
                best_metrics = self._extract_metrics(env)
                print(f"  试验 {trial+1}: 奖励 = {reward:.4f} (新最佳!)")
            else:
                if (trial + 1) % 20 == 0:
                    print(f"  试验 {trial+1}: 奖励 = {reward:.4f}")
        
        return {
            'best_reward': best_reward,
            'avg_reward': np.mean(reward_history),
            'std_reward': np.std(reward_history),
            'reward_history': reward_history,
            'best_metrics': best_metrics
        }
    
    def rl_policy(self, env, num_trials=20):
        print(f"\n=== RL策略测试 ({num_trials}次) ===")
        
        best_reward = float('-inf')
        best_metrics = None
        reward_history = []
        
        q_table = {}
        learning_rate = 0.1
        discount_factor = 0.95
        
        for trial in range(num_trials):
            obs, state = env.reset()
            
            actions = []
            for agent_id in range(env.agent_num):
                region_tasks = [t for t in env.tasks if t.get('region_id') == agent_id]
                agent_actions = []
                
                for task in region_tasks:
                    task_id = task.get('task_id')
                    state_key = (task_id, task.get('priority'))
                    
                    if state_key not in q_table:
                        q_table[state_key] = {}
                    
                    if random.random() < 0.3 or trial < 5:
                        start = self._smart_time_selection(task)
                        transfer = self._smart_transfer_selection(task)
                    else:
                        if q_table[state_key]:
                            best_action = max(q_table[state_key].items(), key=lambda x: x[1])[0]
                            start, duration, transfer = best_action
                        else:
                            start = self._smart_time_selection(task)
                            transfer = self._smart_transfer_selection(task)
                    
                    duration = task.get('duration_h', 4)
                    action_key = (start, duration, transfer)
                    
                    agent_actions.append(action_key)
                
                actions.append(agent_actions)
            
            reward, done, info = env.step(actions)
            reward_history.append(reward)
            
            for agent_id in range(env.agent_num):
                region_tasks = [t for t in env.tasks if t.get('region_id') == agent_id]
                if len(region_tasks) > 0 and len(actions) > agent_id:
                    agent_actions = actions[agent_id]
                    for i, task in enumerate(region_tasks):
                        if i < len(agent_actions):
                            state_key = (task.get('task_id'), task.get('priority'))
                            action_key = agent_actions[i]
                            
                            if state_key not in q_table:
                                q_table[state_key] = {}
                            if action_key not in q_table[state_key]:
                                q_table[state_key][action_key] = 0
                            
                            old_q = q_table[state_key][action_key]
                            new_q = old_q + learning_rate * (reward - old_q)
                            q_table[state_key][action_key] = new_q
            
            if reward > best_reward:
                best_reward = reward
                best_metrics = self._extract_metrics(env)
                print(f"  试验 {trial+1}: 奖励 = {reward:.4f} (新最佳!)")
            else:
                if (trial + 1) % 5 == 0:
                    print(f"  试验 {trial+1}: 奖励 = {reward:.4f}")
        
        return {
            'best_reward': best_reward,
            'avg_reward': np.mean(reward_history),
            'std_reward': np.std(reward_history),
            'reward_history': reward_history,
            'best_metrics': best_metrics
        }
    
    def llm_policy_direct(self, env, llm_service, num_trials=10):
        """直接使用LLM生成调度方案"""
        print(f"\n=== LLM策略 (直接生成, {num_trials}次) ===")
        
        best_reward = float('-inf')
        best_metrics = None
        reward_history = []
        valid_count = 0
        
        for trial in range(num_trials):
            obs, state = env.reset()
            
            schedule = llm_service.generate_schedule_directly(env.tasks)
            
            if schedule:
                valid_count += 1
                actions = self._schedule_to_actions(env, schedule)
                
                if actions:
                    reward, done, info = env.step(actions)
                    reward_history.append(reward)
                    
                    if reward > best_reward:
                        best_reward = reward
                        best_metrics = self._extract_metrics(env)
                        print(f"  试验 {trial+1}: 奖励 = {reward:.4f} (新最佳!)")
                    else:
                        print(f"  试验 {trial+1}: 奖励 = {reward:.4f}")
                else:
                    print(f"  试验 {trial+1}: 调度无效")
                    reward_history.append(-10)
            else:
                print(f"  试验 {trial+1}: 生成失败")
                reward_history.append(-10)
        
        return {
            'best_reward': best_reward,
            'avg_reward': np.mean(reward_history),
            'std_reward': np.std(reward_history),
            'reward_history': reward_history,
            'best_metrics': best_metrics,
            'valid_rate': valid_count / num_trials
        }
    
    def _schedule_to_actions(self, env, schedule):
        """将LLM生成的调度转换为环境动作"""
        try:
            task_map = {t['task_id']: t for t in env.tasks}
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
                region_tasks = [t for t in env.tasks if t.get('region_id') == agent_id]
                while len(actions[agent_id]) < len(region_tasks):
                    actions[agent_id].append((0, 4, 0))
            
            return actions
        except:
            return None
    
    def _smart_time_selection(self, task):
        try:
            p_active_profiles = self.load_data.get('p_active_profiles', [])
            pv_output = self.load_data.get('pv_output', [])
            
            if p_active_profiles and len(p_active_profiles) > 0:
                slot_scores = []
                for t in range(min(91, len(p_active_profiles[0]))):
                    total_load = 0
                    total_pv = 0
                    for bus_idx in range(len(p_active_profiles)):
                        if t < len(p_active_profiles[bus_idx]):
                            total_load += p_active_profiles[bus_idx][t]
                        if pv_output and bus_idx < len(pv_output) and t < len(pv_output[bus_idx]):
                            total_pv += pv_output[bus_idx][t]
                    
                    net_load = total_load - total_pv
                    score = -net_load
                    slot_scores.append((t, score))
                
                slot_scores.sort(key=lambda x: x[1], reverse=True)
                top_slots = [s[0] for s in slot_scores[:15]]
                
                return random.choice(top_slots)
        except:
            pass
        
        return random.randint(0, 90)
    
    def _smart_transfer_selection(self, task):
        transfer_options = task.get('transfer_options', [])
        if transfer_options and len(transfer_options) > 1:
            return random.randint(1, len(transfer_options) - 1)
        else:
            return 0
    
    def _extract_metrics(self, env):
        metrics = {
            'avg_voltage_deviation': 0,
            'important_voltage_deviation': 0,
            'voltage_violations': 0,
            'line_overloads': 0,
            'max_line_loading': 0,
            'successful_slots': 0,
            'total_slots': env.time_slots
        }
        
        try:
            results = []
            for t in range(env.time_slots):
                result = env._calculate_time_slot_reward(t)
                results.append(result)
            
            valid_results = [r for r in results if r['power_flow_success']]
            
            if valid_results:
                metrics['avg_voltage_deviation'] = np.mean([r['avg_voltage_deviation'] for r in valid_results])
                metrics['important_voltage_deviation'] = np.mean([r['important_voltage_deviation'] for r in valid_results])
                metrics['voltage_violations'] = sum(r['voltage_violations'] for r in valid_results)
                metrics['line_overloads'] = sum(r['line_overloads'] for r in valid_results)
                metrics['max_line_loading'] = max([r['max_line_loading'] for r in valid_results])
            
            metrics['successful_slots'] = sum(1 for r in results if r['power_flow_success'])
            
        except Exception as e:
            pass
        
        return metrics
    
    def save_results(self, results_dict):
        print("\n=== 保存评估结果 ===")
        
        csv_path = os.path.join(self.results_dir, 'finetuned_evaluation_results.csv')
        
        with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['策略类型', '最佳奖励', '平均奖励', '平均电压偏差', '电压越限次数', '线路过载次数', '最大线路负载', '成功时间槽'])
            
            for strategy_name, result in results_dict.items():
                if 'best_metrics' in result:
                    metrics = result['best_metrics']
                    reward = result['best_reward']
                    avg_reward = result.get('avg_reward', reward)
                else:
                    metrics = result['metrics']
                    reward = result['reward']
                    avg_reward = reward
                
                writer.writerow([
                    strategy_name,
                    f'{reward:.4f}',
                    f'{avg_reward:.4f}',
                    f'{metrics["avg_voltage_deviation"]:.4f}',
                    f'{metrics["voltage_violations"]}',
                    f'{metrics["line_overloads"]}',
                    f'{metrics["max_line_loading"]:.1f}',
                    f'{metrics["successful_slots"]}/{metrics["total_slots"]}'
                ])
        
        print(f"  详细结果已保存到: {csv_path}")
        return csv_path
    
    def print_summary(self, results_dict):
        print("\n" + "=" * 90)
        print("                 📊 完整评估结果总结 (包含微调模型)")
        print("=" * 90)
        
        print(f"\n{'策略':<25} {'最佳奖励':<12} {'平均奖励':<12} {'电压偏差':<12} {'电压越限':<10} {'线路过载':<10}")
        print("-" * 90)
        
        best_reward = -float('inf')
        best_strategy = None
        
        for strategy_name, result in results_dict.items():
            if 'best_metrics' in result:
                metrics = result['best_metrics']
                reward = result['best_reward']
                avg_reward = result.get('avg_reward', reward)
            else:
                metrics = result['metrics']
                reward = result['reward']
                avg_reward = reward
            
            print(f"{strategy_name:<25} {reward:<12.4f} {avg_reward:<12.4f} "
                  f"{metrics['avg_voltage_deviation']:<12.4f} "
                  f"{metrics['voltage_violations']:<10} "
                  f"{metrics['line_overloads']:<10}")
            
            if reward > best_reward:
                best_reward = reward
                best_strategy = strategy_name
        
        print("=" * 90)
        print(f"\n🏆 最佳策略: {best_strategy} (奖励 = {best_reward:.4f})")
        
        if '随机策略' in results_dict:
            random_reward = results_dict['随机策略']['best_reward']
            improvement = (best_reward - random_reward) / abs(random_reward) * 100 if random_reward != 0 else 0
            print(f"📈 相对于随机策略的改进: {improvement:+.2f}%")
        
        if '原始LLM策略' in results_dict and '微调LLM策略' in results_dict:
            base_reward = results_dict['原始LLM策略']['best_reward']
            finetuned_reward = results_dict['微调LLM策略']['best_reward']
            improvement = (finetuned_reward - base_reward) / abs(base_reward) * 100 if base_reward != 0 else 0
            print(f"🚀 微调模型相对于原始模型的改进: {improvement:+.2f}%")
        
        print(f"\n评估结果已保存到: {self.results_dir}")
        print("=" * 90)
    
    def run_evaluation(self, num_tasks=20):
        print("=" * 90)
        print("         完整的强化学习算法有效性评估 (含微调模型对比)")
        print("=" * 90)
        
        tasks = self.generate_test_tasks(num_tasks)
        
        print("\n=== 创建评估环境 ===")
        env = GridMaintenanceEnvYantian(
            data_dir=self.data_dir,
            initial_tasks=tasks
        )
        print(f"环境创建成功: {env.agent_num} 个智能体, {env.time_slots} 个时间槽, {len(tasks)} 个任务")
        
        results_dict = {}
        results_dict['随机策略'] = self.random_policy(env, num_trials=5)
        results_dict['启发式策略'] = self.heuristic_policy(env, num_trials=5)
        results_dict['RL策略'] = self.rl_policy(env, num_trials=5)
        results_dict['原始LLM策略'] = self.llm_policy_direct(env, self.llm_service_base, num_trials=5)
        
        if self.finetuned_model_path:
            results_dict['微调LLM策略'] = self.llm_policy_direct(env, self.llm_service_finetuned, num_trials=5)
        
        csv_path = self.save_results(results_dict)
        self.print_summary(results_dict)
        
        return results_dict


def main():
    data_dir = os.path.dirname(os.path.abspath(__file__))
    finetuned_path = os.path.join(data_dir, "finetuned_model_qwen")
    
    evaluator = CompleteRLEvaluator(data_dir, finetuned_model_path=finetuned_path)
    results = evaluator.run_evaluation(num_tasks=20)
    
    return results


if __name__ == "__main__":
    main()
