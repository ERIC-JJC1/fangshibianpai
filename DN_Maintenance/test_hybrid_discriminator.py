#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于LLM判别器的混合策略测试脚本
- 候选生成（启发式/随机） + LLM判别器（预测候选质量）
- 对比三个模型：原始、旧微调、改进版微调
"""

import os
import sys
import json
import pickle
import random
import numpy as np
from datetime import datetime

sys.path.insert(0, '/tmp/user_pip/lib/python3.12/site-packages')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from transformers import AutoTokenizer, AutoModelForCausalLM
from task_env_yantian import GridMaintenanceEnvYantian
import torch


class LLMDiscriminatorService:
    """LLM判别器服务 - 预测候选方案质量"""
    
    def __init__(self, model_path, use_cuda=True):
        self.model_path = model_path
        self.use_cuda = use_cuda
        self.load_model()
    
    def load_model(self):
        print(f"加载LLM判别器: {os.path.basename(self.model_path)}...")
        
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
        else:
            print("  使用CPU")
        
        self.model.eval()
        print("  ✅ 加载成功")
    
    def extract_features(self, prompt):
        """从Prompt提取特征"""
        try:
            with torch.no_grad():
                inputs = self.tokenizer(
                    [prompt],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=256
                )
                
                if self.use_cuda and torch.cuda.is_available():
                    inputs = {k: v.to("cuda") for k, v in inputs.items()}
                
                outputs = self.model(**inputs, output_hidden_states=True)
                last_hidden = outputs.hidden_states[-1]
                mask = inputs.attention_mask.unsqueeze(-1)
                feats = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1)
                return feats.float()
        except Exception as e:
            print(f"  特征提取失败: {e}")
            return None
    
    def predict_candidate_quality(self, task, time_slot, transfer_option, load_data=None):
        """
        预测单个候选方案的质量
        返回：(收敛概率, 电压偏差)
        """
        task_type = task.get('task_type', 'line')
        element_id = task.get('node_id') or task.get('line_id') or task.get('switch_id')
        feeder_id = task.get('feeder_id', 0)
        priority = task.get('priority', 2)
        
        load_info = ""
        if load_data:
            p_active_profiles = load_data.get('p_active_profiles', [])
            if p_active_profiles and len(p_active_profiles) > 0:
                total_load = 0
                for bus_idx in range(len(p_active_profiles)):
                    if time_slot < len(p_active_profiles[bus_idx]):
                        total_load += p_active_profiles[bus_idx][time_slot]
                load_info = f", Load={total_load/1000:.1f}MW"
        
        prompt = f"""电网状态评估:
任务: T{task['task_id']} ({task_type} {element_id}, 馈线{feeder_id}, 优先级{'高' if priority==1 else '中' if priority==2 else '低'})
时间槽: {time_slot}{load_info}
动作: 转供方案{transfer_option}

请评估这个候选方案的质量，以JSON格式输出：
{{"converge_prob": 0.0-1.0, "voltage_deviation": 0.0-0.1}}"""
        
        try:
            with torch.no_grad():
                messages = [
                    {"role": "system", "content": "你是一个电网检修计划评估专家，需要评估候选方案的质量。"},
                    {"role": "user", "content": prompt}
                ]
                
                text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
                
                inputs = self.tokenizer(
                    [text],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512
                )
                
                if self.use_cuda and torch.cuda.is_available():
                    inputs = {k: v.to("cuda") for k, v in inputs.items()}
                
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=128,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
                
                generated_text = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
                
                json_start = generated_text.find('{')
                json_end = generated_text.rfind('}')
                if json_start != -1 and json_end != -1:
                    json_str = generated_text[json_start:json_end+1]
                    result = json.loads(json_str)
                    converge_prob = float(result.get('converge_prob', 0.7))
                    voltage_dev = float(result.get('voltage_deviation', 0.05))
                    converge_prob = max(0.0, min(1.0, converge_prob))
                    voltage_dev = max(0.0, min(0.1, voltage_dev))
                    return converge_prob, voltage_dev
                
        except Exception as e:
            print(f"  LLM推理失败: {e}")
        
        return 0.7, 0.05


class HybridPlanner:
    """混合策略规划器 - 候选生成 + LLM判别"""
    
    def __init__(self, discriminator_service, num_candidates=10):
        self.discriminator = discriminator_service
        self.num_candidates = num_candidates
    
    def generate_candidates(self, task, num_candidates, env):
        """生成候选方案"""
        candidates = []
        transfer_options = task.get('transfer_options', [])
        num_transfers = len(transfer_options) if transfer_options else 1
        
        for _ in range(num_candidates):
            start = random.randint(0, env.time_slots - 1)
            duration = task.get('duration_h', 4)
            transfer = random.randint(0, max(0, num_transfers - 1))
            
            if start + duration > env.time_slots:
                continue
            
            hour_of_day = start % 13
            if 0 <= hour_of_day < 2 or 10 <= hour_of_day < 13:
                continue
            
            candidates.append((start, duration, transfer))
        
        if not candidates:
            for _ in range(num_candidates):
                start = random.randint(0, env.time_slots - task.get('duration_h', 4))
                candidates.append((start, task.get('duration_h', 4), 0))
        
        return candidates
    
    def rank_candidates(self, task, candidates, load_data):
        """用LLM判别器给候选排序"""
        scored_candidates = []
        
        for candidate in candidates:
            start, duration, transfer = candidate
            converge_prob, voltage_dev = self.discriminator.predict_candidate_quality(
                task, start, transfer, load_data
            )
            score = converge_prob * 10 - voltage_dev * 100
            scored_candidates.append((score, start, duration, transfer, converge_prob, voltage_dev))
        
        scored_candidates.sort(key=lambda x: x[0], reverse=True)
        return scored_candidates
    
    def generate_schedule(self, tasks, env, load_data):
        """生成完整调度方案"""
        actions = [[] for _ in range(env.agent_num)]
        
        for agent_id in range(env.agent_num):
            region_tasks = [t for t in tasks if t.get('region_id') == agent_id]
            
            for task in region_tasks:
                candidates = self.generate_candidates(task, self.num_candidates, env)
                scored = self.rank_candidates(task, candidates, load_data)
                
                if scored:
                    best_score, best_start, best_duration, best_transfer, _, _ = scored[0]
                    actions[agent_id].append((best_start, best_duration, best_transfer))
                else:
                    actions[agent_id].append((0, 4, 0))
        
        return actions


def evaluate_with_hybrid_strategy(data_dir, tasks, planner, load_data):
    """用混合策略评估"""
    try:
        env = GridMaintenanceEnvYantian(data_dir=data_dir, initial_tasks=tasks)
        actions = planner.generate_schedule(tasks, env, load_data)
        obs, state = env.reset()
        reward, done, info = env.step(actions)
        return reward
    except Exception as e:
        print(f"  评估失败: {e}")
        return None


def main():
    data_dir = "/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance"
    base_model_path = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"
    old_finetuned_path = os.path.join(data_dir, "finetuned_model_qwen")
    improved_finetuned_path = os.path.join(data_dir, "finetuned_model_qwen_improved")
    sample_file = os.path.join(data_dir, "llm_training_samples", "samples_raw_20260316_021958.pkl")
    
    print("=" * 80)
    print("   混合策略测试 - 候选生成 + LLM判别器")
    print("=" * 80)
    
    print("\n[1/6] 加载测试样本...")
    with open(sample_file, 'rb') as f:
        samples = pickle.load(f)
    test_samples = random.sample(samples, min(30, len(samples)))
    print(f"   测试样本数: {len(test_samples)}")
    
    print("\n[2/6] 加载网络数据...")
    from utils.data_utils import load_network_data
    net, feeders, feeder_map, inter_feeder_switch_map, load_data = load_network_data(data_dir)
    print("   ✅ 网络数据加载成功")
    
    print("\n[3/6] 初始化原始模型判别器...")
    base_discriminator = LLMDiscriminatorService(base_model_path, use_cuda=True)
    base_planner = HybridPlanner(base_discriminator, num_candidates=10)
    
    print("\n[4/6] 初始化旧微调模型判别器...")
    old_discriminator = LLMDiscriminatorService(old_finetuned_path, use_cuda=True)
    old_planner = HybridPlanner(old_discriminator, num_candidates=10)
    
    print("\n[5/6] 初始化改进版模型判别器...")
    improved_discriminator = LLMDiscriminatorService(improved_finetuned_path, use_cuda=True)
    improved_planner = HybridPlanner(improved_discriminator, num_candidates=10)
    
    print("\n[6/6] 开始混合策略测试...")
    print("=" * 80)
    
    results = []
    
    for i, sample in enumerate(test_samples):
        tasks = sample.get('tasks', [])
        heuristic_reward = sample.get('reward', 0)
        
        print(f"\n样本 {i+1}/{len(test_samples)}:")
        print(f"  启发式奖励: {heuristic_reward:.2f}")
        
        base_reward = evaluate_with_hybrid_strategy(data_dir, tasks, base_planner, load_data)
        old_reward = evaluate_with_hybrid_strategy(data_dir, tasks, old_planner, load_data)
        improved_reward = evaluate_with_hybrid_strategy(data_dir, tasks, improved_planner, load_data)
        
        results.append({
            'sample_id': i,
            'heuristic_reward': heuristic_reward,
            'base_reward': base_reward,
            'old_finetuned_reward': old_reward,
            'improved_finetuned_reward': improved_reward
        })
        
        base_str = f"{base_reward:.2f}" if base_reward is not None else "N/A"
        old_str = f"{old_reward:.2f}" if old_reward is not None else "N/A"
        improved_str = f"{improved_reward:.2f}" if improved_reward is not None else "N/A"
        
        print(f"  原始模型(判别): {base_str}")
        print(f"  旧微调(判别): {old_str}")
        print(f"  改进版(判别): {improved_str}")
    
    print("\n" + "=" * 80)
    print("                    混合策略综合结果")
    print("=" * 80)
    
    base_valid = [r for r in results if r['base_reward'] is not None]
    old_valid = [r for r in results if r['old_finetuned_reward'] is not None]
    improved_valid = [r for r in results if r['improved_finetuned_reward'] is not None]
    
    print(f"\n有效样本数:")
    print(f"  原始模型(判别): {len(base_valid)}/{len(results)} ({len(base_valid)/len(results)*100:.1f}%)")
    print(f"  旧微调(判别): {len(old_valid)}/{len(results)} ({len(old_valid)/len(results)*100:.1f}%)")
    print(f"  改进版(判别): {len(improved_valid)}/{len(results)} ({len(improved_valid)/len(results)*100:.1f}%)")
    
    if base_valid:
        avg_base = np.mean([r['base_reward'] for r in base_valid])
        avg_heuristic_base = np.mean([r['heuristic_reward'] for r in base_valid])
        print(f"\n【原始模型(判别)】:")
        print(f"  平均奖励: {avg_base:.4f}")
        print(f"  启发式平均: {avg_heuristic_base:.4f}")
        if avg_heuristic_base > 0:
            ratio_base = avg_base / avg_heuristic_base * 100
            print(f"  相对启发式: {ratio_base:.1f}%")
    
    if old_valid:
        avg_old = np.mean([r['old_finetuned_reward'] for r in old_valid])
        avg_heuristic_old = np.mean([r['heuristic_reward'] for r in old_valid])
        print(f"\n【旧微调模型(判别)】:")
        print(f"  平均奖励: {avg_old:.4f}")
        print(f"  启发式平均: {avg_heuristic_old:.4f}")
        if avg_heuristic_old > 0:
            ratio_old = avg_old / avg_heuristic_old * 100
            print(f"  相对启发式: {ratio_old:.1f}%")
    
    if improved_valid:
        avg_improved = np.mean([r['improved_finetuned_reward'] for r in improved_valid])
        avg_heuristic_improved = np.mean([r['heuristic_reward'] for r in improved_valid])
        print(f"\n【改进版模型(判别)】:")
        print(f"  平均奖励: {avg_improved:.4f}")
        print(f"  启发式平均: {avg_heuristic_improved:.4f}")
        if avg_heuristic_improved > 0:
            ratio_improved = avg_improved / avg_heuristic_improved * 100
            print(f"  相对启发式: {ratio_improved:.1f}%")
    
    both_old_improved = [r for r in results if r['old_finetuned_reward'] is not None and r['improved_finetuned_reward'] is not None]
    if both_old_improved:
        better = sum(1 for r in both_old_improved if r['improved_finetuned_reward'] > r['old_finetuned_reward'])
        worse = sum(1 for r in both_old_improved if r['improved_finetuned_reward'] < r['old_finetuned_reward'])
        equal = sum(1 for r in both_old_improved if r['improved_finetuned_reward'] == r['old_finetuned_reward'])
        
        print(f"\n【改进版 vs 旧微调】 (两者都有效, n={len(both_old_improved)}):")
        print(f"  改进版更优: {better} ({better/len(both_old_improved)*100:.1f}%)")
        print(f"  持平: {equal} ({equal/len(both_old_improved)*100:.1f}%)")
        print(f"  改进版稍差: {worse} ({worse/len(both_old_improved)*100:.1f}%)")
        
        if len(both_old_improved) > 0:
            avg_old = np.mean([r['old_finetuned_reward'] for r in both_old_improved])
            avg_improved = np.mean([r['improved_finetuned_reward'] for r in both_old_improved])
            improvement = ((avg_improved - avg_old) / avg_old * 100) if avg_old > 0 else 0
            print(f"  平均奖励提升: {improvement:+.1f}%")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_json = {
        'timestamp': timestamp,
        'test_samples': len(test_samples),
        'results': results,
        'strategy': 'hybrid_discriminator',
        'num_candidates': 10
    }
    
    json_path = os.path.join(data_dir, "evaluation_results", f"hybrid_results_{timestamp}.json")
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results_json, f, indent=2, ensure_ascii=False)
    print(f"\n✅ 混合策略结果已保存: {json_path}")
    
    print("\n" + "=" * 80)
    print("混合策略测试完成!")
    print("=" * 80)


if __name__ == "__main__":
    main()
