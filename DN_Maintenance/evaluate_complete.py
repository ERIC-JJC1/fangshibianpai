#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完整的强化学习算法有效性评估工具
- 包含：随机策略、启发式策略、RL策略、LLM策略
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
from utils.llm_context import build_risk_context, compute_risk_assessment, render_risk_prompt

class RealLLMService:
    """真实LLM预测服务（使用Qwen2.5-1.5B-Instruct）"""
    
    def __init__(self, model_path="/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"):
        """
        初始化真实LLM服务
        
        Args:
            model_path: Qwen2.5模型路径
        """
        # 添加transformers包路径
        sys.path.insert(0, '/tmp/user_pip/lib/python3.12/site-packages')
        
        self.model_path = model_path
        self.tokenizer = None
        self.model = None
        self.load_data = None
        self.load_models()
    
    def set_load_data(self, load_data):
        """设置负荷数据"""
        self.load_data = load_data
    
    def load_models(self):
        """加载LLM模型"""
        try:
            print("\n=== 加载Qwen2.5-1.5B-Instruct模型 ===")
            
            from transformers import AutoTokenizer, AutoModelForCausalLM
            import torch
            
            # 检查模型路径是否存在
            if not os.path.exists(self.model_path):
                print(f"⚠️  模型路径不存在: {self.model_path}")
                print("  使用简化版LLM预测...")
                self.tokenizer = None
                self.model = None
                return
            
            # 加载Tokenizer和Model
            print("  加载Tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            print("  加载Model (float32, CPU)...")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=False
            )
            self.model.eval()
            
            print("✅ Qwen2.5模型加载成功!")
            print(f"   参数: {sum(p.numel() for p in self.model.parameters())/1e9:.1f}B")
            
        except Exception as e:
            print(f"❌ LLM模型加载失败: {str(e)}")
            print("  使用简化版LLM预测...")
            self.tokenizer = None
            self.model = None
    
    def extract_features(self, prompt):
        """从LLM提取特征"""
        if self.tokenizer is None or self.model is None:
            return None
        
        try:
            import torch
            with torch.no_grad():
                inputs = self.tokenizer([prompt], return_tensors="pt", padding=True, truncation=True, max_length=128)
                outputs = self.model(**inputs, output_hidden_states=True)
                last_hidden = outputs.hidden_states[-1]
                mask = inputs.attention_mask.unsqueeze(-1)
                feats = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1)
                return feats.float()
        except Exception as e:
            print(f"  特征提取失败: {str(e)}")
            return None
    
    def predict_grid_state(self, task, time_slot, transfer_option, load_data=None):
        """
        使用真实LLM预测电网状态（方案1）
        
        Args:
            task: 任务信息
            time_slot: 时间槽
            transfer_option: 转供方案索引
            load_data: 负荷数据
            
        Returns:
            预测结果: (预测收敛概率, 预测电压偏差)
        """
        if load_data is None:
            load_data = self.load_data
        
        # 如果LLM模型没加载成功，使用简化版预测
        if self.tokenizer is None or self.model is None:
            return self._simplified_prediction(task, time_slot, transfer_option, load_data)
        
        try:
            context = build_risk_context(
                task=task,
                time_slot=time_slot,
                transfer_option=transfer_option,
                load_data=load_data,
            )
            prompt = render_risk_prompt(context)
            
            # 2. 使用LLM提取特征
            features = self.extract_features(prompt)
            
            if features is not None:
                # 3. 基于特征进行简单预测（实际项目中可以用训练好的分类器/回归器）
                import torch
                
                feat_norm = torch.norm(features).item()
                raw_score = max(min((feat_norm / 100.0) - 0.5, 2.0), -2.0)
                load_ratio = context["load"]["load_ratio"]
                converge_prob = max(0.45, min(0.98, 0.9 - max(load_ratio - 1.0, 0.0) * 0.18 + 0.03 * transfer_option))
                predicted_voltage = max(0.90, min(1.05, 1.0 - max(load_ratio - 1.0, 0.0) * 0.03 + 0.005 * transfer_option))
                assessment = compute_risk_assessment(
                    context=context,
                    raw_score=raw_score,
                    converge_prob=converge_prob,
                    predicted_voltage=predicted_voltage,
                    supports_physics_heads=False,
                )
                return assessment["converge_prob"], assessment["predicted_voltage_risk"]
            
        except Exception as e:
            print(f"  LLM预测失败: {str(e)}")
        
        # 回退到简化版预测
        return self._simplified_prediction(task, time_slot, transfer_option, load_data)
    
    def _simplified_prediction(self, task, time_slot, transfer_option, load_data):
        """简化版预测（当LLM不可用时）"""
        if load_data is None:
            load_data = self.load_data
        
        try:
            context = build_risk_context(
                task=task,
                time_slot=time_slot,
                transfer_option=transfer_option,
                load_data=load_data,
            )
            load_ratio = context["load"]["load_ratio"]
            converge_prob = max(0.5, min(1.0, 0.95 - max(load_ratio - 1.0, 0.0) * 0.3 + 0.03 * transfer_option))
            predicted_voltage = max(0.90, min(1.05, 1.0 - max(load_ratio - 1.0, 0.0) * 0.04 + 0.005 * transfer_option))
            assessment = compute_risk_assessment(
                context=context,
                raw_score=converge_prob - abs(predicted_voltage - 1.0) * 10.0,
                converge_prob=converge_prob,
                predicted_voltage=predicted_voltage,
                supports_physics_heads=False,
            )
            return assessment["converge_prob"], assessment["predicted_voltage_risk"]
            
        except Exception as e:
            print(f"  简化预测出错: {e}")
        
        return 0.9, 0.03


class SimpleLLMService:
    """简化版LLM预测服务（方案1：在奖励计算前预测电网状态）"""
    
    def __init__(self):
        """初始化简化的LLM服务"""
        self.load_data = None
    
    def set_load_data(self, load_data):
        """设置负荷数据"""
        self.load_data = load_data
    
    def predict_grid_state(self, task, time_slot, transfer_option, load_data=None):
        """
        预测电网状态（简化版，基于负荷数据）
        
        Args:
            task: 任务信息
            time_slot: 时间槽
            transfer_option: 转供方案索引
            load_data: 负荷数据
            
        Returns:
            预测结果: (预测收敛概率, 预测电压偏差)
        """
        if load_data is None:
            load_data = self.load_data
        
        # 基于历史负荷数据进行简单预测
        try:
            # 1. 分析该时间槽的负荷水平
            p_active_profiles = load_data.get('p_active_profiles', [])
            pv_output = load_data.get('pv_output', [])
            
            if p_active_profiles and len(p_active_profiles) > 0:
                # 获取该时间槽的总负荷
                total_load = 0
                total_pv = 0
                for bus_idx in range(len(p_active_profiles)):
                    if time_slot < len(p_active_profiles[bus_idx]):
                        total_load += p_active_profiles[bus_idx][time_slot]
                    if pv_output and bus_idx < len(pv_output) and time_slot < len(pv_output[bus_idx]):
                        total_pv += pv_output[bus_idx][time_slot]
                
                # 计算净负荷
                net_load = total_load - total_pv
                
                # 2. 简单预测逻辑
                # - 净负荷越高，电压偏差越大，收敛概率越低
                # - 转供方案索引越高（非默认），通常越稳定
                
                # 归一化净负荷（假设最大净负荷为10000kW）
                norm_load = min(net_load / 10000.0, 1.0)
                
                # 预测收敛概率
                base_converge_prob = 0.95
                load_penalty = norm_load * 0.3  # 高负荷降低收敛概率
                transfer_bonus = 0.05 * transfer_option  # 非默认转供方案加分
                
                converge_prob = max(0.5, min(1.0, base_converge_prob - load_penalty + transfer_bonus))
                
                # 预测电压偏差
                base_voltage_dev = 0.02
                load_dev_penalty = norm_load * 0.04
                transfer_dev_bonus = -0.005 * transfer_option
                
                predicted_voltage_dev = max(0.001, base_voltage_dev + load_dev_penalty + transfer_dev_bonus)
                
                return converge_prob, predicted_voltage_dev
            
        except Exception as e:
            print(f"  LLM预测出错: {e}")
        
        # 默认预测
        return 0.9, 0.03

class CompleteRLEvaluator:
    """完整的强化学习算法评估器"""
    
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.results_dir = os.path.join(data_dir, 'evaluation_results')
        os.makedirs(self.results_dir, exist_ok=True)
        
        # 加载网络数据
        print("=== 加载网络数据 ===")
        self.net, self.feeders, self.feeder_map, self.inter_feeder_switch_map, self.load_data = load_network_data(data_dir)
        print(f"网络数据加载成功: {len(self.feeders)} 个馈线, {len(self.net.bus)} 个节点")
        
        # 初始化真实LLM服务
        self.llm_service = RealLLMService()
        self.llm_service.set_load_data(self.load_data)
        
        # 显示场景统计
        self._show_scenario_statistics()
    
    def _show_scenario_statistics(self):
        """显示场景统计信息"""
        print("\n" + "=" * 70)
        print("                     真实场景统计信息")
        print("=" * 70)
        
        if hasattr(self.load_data, 'get'):
            p_active_profiles = self.load_data.get('p_active_profiles', [])
            if p_active_profiles and len(p_active_profiles) > 0:
                all_loads = np.array(p_active_profiles)
                print(f"  节点数量: {all_loads.shape[0]}")
                print(f"  时间槽数量: {all_loads.shape[1]}")
                print(f"  有功功率范围: {np.min(all_loads):.2f} - {np.max(all_loads):.2f} kW")
                print(f"  平均有功功率: {np.mean(all_loads):.2f} kW")
                
                # 计算日负荷曲线
                if all_loads.shape[1] >= 13:
                    daily_profile = np.mean(all_loads[:, :13], axis=0)
                    load_min = np.min(daily_profile)
                    load_max = np.max(daily_profile)
                    load_mean = np.mean(daily_profile)
                    print(f"  日负荷最小值: {load_min:.2f} kW")
                    print(f"  日负荷最大值: {load_max:.2f} kW")
                    print(f"  日负荷波动系数: {(load_max - load_min) / load_mean if load_mean > 0 else 0:.2f}")
            
            # 检查新能源出力
            pv_output = self.load_data.get('pv_output', [])
            if pv_output and len(pv_output) > 0:
                all_pv = np.array(pv_output)
                print(f"\n  新能源出力 (光伏):")
                print(f"    光伏节点数量: {np.sum(np.max(all_pv, axis=1) > 0)}")
                print(f"    光伏出力范围: {np.min(all_pv):.2f} - {np.max(all_pv):.2f} kW")
                print(f"    总光伏容量: {np.sum(np.max(all_pv, axis=1)):.2f} kW")
                
                # 计算光伏渗透率
                if len(p_active_profiles) > 0 and len(pv_output) > 0:
                    total_load = np.sum(np.array(p_active_profiles), axis=0)
                    total_pv = np.sum(np.array(pv_output), axis=0)
                    penetration = total_pv / (total_load + 1e-6)
                    print(f"    最大光伏渗透率: {np.max(penetration) * 100:.2f}%")
                    print(f"    平均光伏渗透率: {np.mean(penetration) * 100:.2f}%")
        
        print("=" * 70)
    
    def generate_test_tasks(self, num_tasks=10):
        """生成测试任务"""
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
            elif task_type == 'line':
                feeder_lines = []
                for idx, line in self.net.line.iterrows():
                    from_bus = line['from_bus']
                    to_bus = line['to_bus']
                    if self.feeder_map.get(from_bus, -1) == feeder_idx or self.feeder_map.get(to_bus, -1) == feeder_idx:
                        feeder_lines.append(idx)
                
                if feeder_lines:
                    line_id = random.choice(feeder_lines)
                    tasks.append({
                        "task_id": task_id,
                        "task_type": "line",
                        "feeder_id": feeder_idx + 1,
                        "line_id": line_id,
                        "start_time": f"2025-05-01 {random.randint(7,17):02d}:00",
                        "duration_h": random.choice([4, 6, 8]),
                        "priority": random.randint(1, 3),
                        "equipment": {"lines": [line_id]},
                        "equipment_counts": {"lines": 1},
                        "affected_lines": [line_id],
                        "needs_transfer": True,
                        "desc": f"馈线{feeder_idx+1}线路{line_id}检修"
                    })
                else:
                    if feeder:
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
        """随机策略：多次尝试取最优"""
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
        """启发式策略：早高峰不安排任务，优先使用转供方案"""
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
        """简化的RL策略：基于Q-learning的搜索"""
        print(f"\n=== RL策略测试 ({num_trials}次) ===")
        
        best_reward = float('-inf')
        best_metrics = None
        reward_history = []
        
        # 简单的Q-table用于动作选择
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
                    
                    # 构建状态
                    state_key = (task_id, task.get('priority'))
                    
                    if state_key not in q_table:
                        q_table[state_key] = {}
                    
                    # 探索或利用
                    if random.random() < 0.3 or trial < 5:
                        # 探索：基于场景智能选择
                        start = self._smart_time_selection(task)
                        transfer = self._smart_transfer_selection(task)
                    else:
                        # 利用：选择Q值最高的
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
            
            # 更新Q-table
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
    
    def llm_policy(self, env, num_trials=20):
        """LLM策略（方案1）：在动作选择前使用LLM预测电网状态"""
        print(f"\n=== LLM策略测试 (方案1, {num_trials}次) ===")
        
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
                    # 使用LLM预测来指导动作选择
                    best_start = None
                    best_transfer = None
                    best_score = float('-inf')
                    
                    # 尝试几个候选时间槽和转供方案
                    transfer_options = task.get('transfer_options', [])
                    num_transfers = len(transfer_options) if transfer_options else 1
                    
                    for _ in range(10):
                        start = random.randint(0, env.time_slots - 1)
                        transfer = random.randint(0, max(0, num_transfers - 1))
                        
                        # 使用LLM预测电网状态
                        converge_prob, voltage_dev = self.llm_service.predict_grid_state(
                            task, start, transfer, self.load_data
                        )
                        
                        # 计算得分：收敛概率越高越好，电压偏差越小越好
                        score = converge_prob * 10 - voltage_dev * 100
                        
                        if score > best_score:
                            best_score = score
                            best_start = start
                            best_transfer = transfer
                    
                    duration = task.get('duration_h', 4)
                    agent_actions.append((best_start, duration, best_transfer))
                
                actions.append(agent_actions)
            
            reward, done, info = env.step(actions)
            reward_history.append(reward)
            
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
    
    def _smart_time_selection(self, task):
        """智能时间选择：避开高负荷时段"""
        try:
            p_active_profiles = self.load_data.get('p_active_profiles', [])
            pv_output = self.load_data.get('pv_output', [])
            
            if p_active_profiles and len(p_active_profiles) > 0:
                # 计算每个时间槽的净负荷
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
                    # 净负荷越低，得分越高
                    score = -net_load
                    slot_scores.append((t, score))
                
                # 选择得分最高的几个时间槽
                slot_scores.sort(key=lambda x: x[1], reverse=True)
                top_slots = [s[0] for s in slot_scores[:15]]
                
                return random.choice(top_slots)
        except:
            pass
        
        return random.randint(0, 90)
    
    def _smart_transfer_selection(self, task):
        """智能转供方案选择：优先选择非默认方案"""
        transfer_options = task.get('transfer_options', [])
        if transfer_options and len(transfer_options) > 1:
            # 有多个转供方案，优先选择非默认的
            return random.randint(1, len(transfer_options) - 1)
        else:
            return 0
    
    def _extract_metrics(self, env):
        """从环境中提取关键指标"""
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
            print(f"  提取指标时出错: {e}")
        
        return metrics
    
    def save_results(self, results_dict):
        """保存结果到CSV"""
        print("\n=== 保存评估结果 ===")
        
        csv_path = os.path.join(self.results_dir, 'complete_evaluation_results.csv')
        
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
        """打印评估总结"""
        print("\n" + "=" * 80)
        print("                     📊 完整评估结果总结")
        print("=" * 80)
        
        print(f"\n{'策略':<20} {'最佳奖励':<12} {'平均奖励':<12} {'电压偏差':<12} {'电压越限':<10} {'线路过载':<10}")
        print("-" * 80)
        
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
            
            print(f"{strategy_name:<20} {reward:<12.4f} {avg_reward:<12.4f} "
                  f"{metrics['avg_voltage_deviation']:<12.4f} "
                  f"{metrics['voltage_violations']:<10} "
                  f"{metrics['line_overloads']:<10}")
            
            if reward > best_reward:
                best_reward = reward
                best_strategy = strategy_name
        
        print("=" * 80)
        print(f"\n🏆 最佳策略: {best_strategy} (奖励 = {best_reward:.4f})")
        
        # 计算相对于随机策略的改进
        if '随机策略' in results_dict:
            random_reward = results_dict['随机策略']['best_reward']
            improvement = (best_reward - random_reward) / abs(random_reward) * 100 if random_reward != 0 else 0
            print(f"📈 相对于随机策略的改进: {improvement:+.2f}%")
        
        print(f"\n评估结果已保存到: {self.results_dir}")
        print("=" * 80)
    
    def run_evaluation(self, num_tasks=40):
        """运行完整评估"""
        print("=" * 80)
        print("         完整的强化学习算法有效性评估 (高负荷场景)")
        print("=" * 80)
        
        # 生成测试任务
        tasks = self.generate_test_tasks(num_tasks)
        
        # 创建环境
        print("\n=== 创建评估环境 ===")
        env = GridMaintenanceEnvYantian(
            data_dir=self.data_dir,
            initial_tasks=tasks
        )
        print(f"环境创建成功: {env.agent_num} 个智能体, {env.time_slots} 个时间槽, {len(tasks)} 个任务")
        
        # 测试所有策略 - 先用5次测试LLM是否正常工作
        results_dict = {}
        
        results_dict['随机策略'] = self.random_policy(env, num_trials=5)
        results_dict['启发式策略'] = self.heuristic_policy(env, num_trials=5)
        results_dict['RL策略'] = self.rl_policy(env, num_trials=5)
        results_dict['LLM策略'] = self.llm_policy(env, num_trials=5)
        
        # 保存结果
        csv_path = self.save_results(results_dict)
        
        # 打印总结
        self.print_summary(results_dict)
        
        return results_dict

def main():
    """主函数"""
    data_dir = os.path.dirname(os.path.abspath(__file__))
    
    evaluator = CompleteRLEvaluator(data_dir)
    results = evaluator.run_evaluation(num_tasks=40)
    
    return results

if __name__ == "__main__":
    main()
