#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
专门测试LLM策略的详细测试脚本
"""

import os
import sys
import numpy as np
import random
import csv
from datetime import datetime

# 添加当前目录和transformers包路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, '/tmp/user_pip/lib/python3.12/site-packages')

from task_env_yantian import GridMaintenanceEnvYantian
from utils.data_utils import load_network_data
from evaluate_complete import RealLLMService


class LLMOnlyEvaluator:
    """只测试LLM策略的评估器"""
    
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.results_dir = os.path.join(data_dir, 'llm_policy_results')
        os.makedirs(self.results_dir, exist_ok=True)
        
        # 加载网络数据
        print("=" * 80)
        print("                   加载网络数据")
        print("=" * 80)
        self.net, self.feeders, self.feeder_map, self.inter_feeder_switch_map, self.load_data = load_network_data(data_dir)
        print(f"✅ 网络数据加载成功: {len(self.feeders)} 个馈线, {len(self.net.bus)} 个节点")
        
        # 初始化真实LLM服务
        print("\n" + "=" * 80)
        print("                   初始化真实LLM服务")
        print("=" * 80)
        self.llm_service = RealLLMService()
        self.llm_service.set_load_data(self.load_data)
        
        # 显示场景统计
        self._show_scenario_statistics()
    
    def _show_scenario_statistics(self):
        """显示场景统计信息"""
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
                
                if all_loads.shape[1] >= 13:
                    daily_profile = np.mean(all_loads[:, :13], axis=0)
                    load_min = np.min(daily_profile)
                    load_max = np.max(daily_profile)
                    load_mean = np.mean(daily_profile)
                    print(f"  日负荷最小值: {load_min:.2f} kW")
                    print(f"  日负荷最大值: {load_max:.2f} kW")
                    print(f"  日负荷波动系数: {(load_max - load_min) / load_mean if load_mean > 0 else 0:.2f}")
            
            pv_output = self.load_data.get('pv_output', [])
            if pv_output and len(pv_output) > 0:
                all_pv = np.array(pv_output)
                print(f"\n  新能源出力 (光伏):")
                print(f"    光伏节点数量: {np.sum(np.max(all_pv, axis=1) > 0)}")
                print(f"    光伏出力范围: {np.min(all_pv):.2f} - {np.max(all_pv):.2f} kW")
                print(f"    总光伏容量: {np.sum(np.max(all_pv, axis=1)):.2f} kW")
                
                if len(p_active_profiles) > 0 and len(pv_output) > 0:
                    total_load = np.sum(np.array(p_active_profiles), axis=0)
                    total_pv = np.sum(np.array(pv_output), axis=0)
                    penetration = total_pv / (total_load + 1e-6)
                    print(f"    最大光伏渗透率: {np.max(penetration) * 100:.2f}%")
                    print(f"    平均光伏渗透率: {np.mean(penetration) * 100:.2f}%")
        
        print("=" * 80)
    
    def generate_test_tasks(self, num_tasks=20):
        """生成测试任务"""
        print(f"\n" + "=" * 80)
        print(f"                   生成 {num_tasks} 个测试任务")
        print("=" * 80)
        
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
        
        print(f"✅ 成功生成 {len(tasks)} 个测试任务")
        return tasks[:num_tasks]
    
    def llm_policy_detailed(self, env, num_trials=50):
        """详细的LLM策略测试"""
        print(f"\n" + "=" * 80)
        print(f"                   LLM策略详细测试 ({num_trials}次)")
        print("=" * 80)
        
        best_reward = float('-inf')
        best_metrics = None
        reward_history = []
        llm_predictions_log = []
        
        for trial in range(num_trials):
            print(f"\n--- 试验 {trial+1}/{num_trials} ---")
            obs, state = env.reset()
            
            actions = []
            trial_predictions = []
            
            for agent_id in range(env.agent_num):
                region_tasks = [t for t in env.tasks if t.get('region_id') == agent_id]
                agent_actions = []
                
                for task in region_tasks:
                    best_start = None
                    best_transfer = None
                    best_score = float('-inf')
                    best_prediction = None
                    
                    transfer_options = task.get('transfer_options', [])
                    num_transfers = len(transfer_options) if transfer_options else 1
                    
                    for _ in range(10):
                        start = random.randint(0, env.time_slots - 1)
                        transfer = random.randint(0, max(0, num_transfers - 1))
                        
                        converge_prob, voltage_dev = self.llm_service.predict_grid_state(
                            task, start, transfer, self.load_data
                        )
                        
                        score = converge_prob * 10 - voltage_dev * 100
                        
                        if score > best_score:
                            best_score = score
                            best_start = start
                            best_transfer = transfer
                            best_prediction = {
                                'task_id': task.get('task_id'),
                                'time_slot': start,
                                'transfer_option': transfer,
                                'converge_prob': converge_prob,
                                'voltage_dev': voltage_dev,
                                'score': score
                            }
                    
                    duration = task.get('duration_h', 4)
                    agent_actions.append((best_start, duration, best_transfer))
                    
                    if best_prediction:
                        trial_predictions.append(best_prediction)
                
                actions.append(agent_actions)
            
            reward, done, info = env.step(actions)
            reward_history.append(reward)
            
            if trial_predictions:
                llm_predictions_log.append({
                    'trial': trial + 1,
                    'reward': reward,
                    'predictions': trial_predictions
                })
            
            metrics = self._extract_metrics(env)
            
            if reward > best_reward:
                best_reward = reward
                best_metrics = metrics
                print(f"✅ 新最佳! 奖励 = {reward:.4f}")
                print(f"   电压偏差: {metrics['avg_voltage_deviation']:.4f}")
                print(f"   电压越限: {metrics['voltage_violations']}")
                print(f"   线路过载: {metrics['line_overloads']}")
            else:
                print(f"   奖励 = {reward:.4f} (最佳: {best_reward:.4f})")
        
        return {
            'best_reward': best_reward,
            'avg_reward': np.mean(reward_history),
            'std_reward': np.std(reward_history),
            'reward_history': reward_history,
            'best_metrics': best_metrics,
            'llm_predictions_log': llm_predictions_log
        }
    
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
            print(f"⚠️  提取指标时出错: {e}")
        
        return metrics
    
    def save_llm_predictions(self, llm_predictions_log):
        """保存LLM预测日志"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = os.path.join(self.results_dir, f'llm_predictions_{timestamp}.csv')
        
        with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['试验', '任务ID', '时间槽', '转供方案', '收敛概率', '电压偏差', '得分'])
            
            for trial_data in llm_predictions_log:
                trial = trial_data['trial']
                for pred in trial_data['predictions']:
                    writer.writerow([
                        trial,
                        pred['task_id'],
                        pred['time_slot'],
                        pred['transfer_option'],
                        f"{pred['converge_prob']:.4f}",
                        f"{pred['voltage_dev']:.4f}",
                        f"{pred['score']:.4f}"
                    ])
        
        print(f"\n✅ LLM预测日志已保存到: {csv_path}")
        return csv_path
    
    def save_results(self, results):
        """保存结果"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = os.path.join(self.results_dir, f'llm_policy_results_{timestamp}.csv')
        
        with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['指标', '值'])
            writer.writerow(['最佳奖励', f"{results['best_reward']:.4f}"])
            writer.writerow(['平均奖励', f"{results['avg_reward']:.4f}"])
            writer.writerow(['奖励标准差', f"{results['std_reward']:.4f}"])
            
            if results['best_metrics']:
                metrics = results['best_metrics']
                writer.writerow(['平均电压偏差', f"{metrics['avg_voltage_deviation']:.4f}"])
                writer.writerow(['重要节点电压偏差', f"{metrics['important_voltage_deviation']:.4f}"])
                writer.writerow(['电压越限次数', f"{metrics['voltage_violations']}"])
                writer.writerow(['线路过载次数', f"{metrics['line_overloads']}"])
                writer.writerow(['最大线路负载', f"{metrics['max_line_loading']:.1f}%"])
                writer.writerow(['成功时间槽', f"{metrics['successful_slots']}/{metrics['total_slots']}"])
        
        print(f"\n✅ LLM策略结果已保存到: {csv_path}")
        
        reward_history_path = os.path.join(self.results_dir, f'llm_reward_history_{timestamp}.csv')
        with open(reward_history_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['试验', '奖励'])
            for i, reward in enumerate(results['reward_history']):
                writer.writerow([i+1, f"{reward:.4f}"])
        
        print(f"✅ 奖励历史已保存到: {reward_history_path}")
        
        return csv_path
    
    def print_summary(self, results):
        """打印总结"""
        print("\n" + "=" * 80)
        print("                     📊 LLM策略详细测试结果")
        print("=" * 80)
        
        print(f"\n📈 奖励统计:")
        print(f"  最佳奖励: {results['best_reward']:.4f}")
        print(f"  平均奖励: {results['avg_reward']:.4f}")
        print(f"  奖励标准差: {results['std_reward']:.4f}")
        
        if results['best_metrics']:
            metrics = results['best_metrics']
            print(f"\n📊 最佳试验指标:")
            print(f"  平均电压偏差: {metrics['avg_voltage_deviation']:.4f}")
            print(f"  重要节点电压偏差: {metrics['important_voltage_deviation']:.4f}")
            print(f"  电压越限次数: {metrics['voltage_violations']}")
            print(f"  线路过载次数: {metrics['line_overloads']}")
            print(f"  最大线路负载: {metrics['max_line_loading']:.1f}%")
            print(f"  成功时间槽: {metrics['successful_slots']}/{metrics['total_slots']}")
        
        print("\n" + "=" * 80)
        print(f"📁 结果目录: {self.results_dir}")
        print("=" * 80)
    
    def run_evaluation(self, num_tasks=20, num_trials=50):
        """运行详细的LLM策略评估"""
        print("\n" + "=" * 80)
        print("         LLM策略详细评估 (真实LLM + 高负荷场景)")
        print("=" * 80)
        
        tasks = self.generate_test_tasks(num_tasks)
        
        print("\n" + "=" * 80)
        print("                   创建评估环境")
        print("=" * 80)
        env = GridMaintenanceEnvYantian(
            data_dir=self.data_dir,
            initial_tasks=tasks
        )
        print(f"✅ 环境创建成功: {env.agent_num} 个智能体, {env.time_slots} 个时间槽, {len(tasks)} 个任务")
        
        results = self.llm_policy_detailed(env, num_trials=num_trials)
        
        if 'llm_predictions_log' in results:
            self.save_llm_predictions(results['llm_predictions_log'])
        
        self.save_results(results)
        
        self.print_summary(results)
        
        return results


def main():
    """主函数"""
    data_dir = os.path.dirname(os.path.abspath(__file__))
    
    evaluator = LLMOnlyEvaluator(data_dir)
    results = evaluator.run_evaluation(num_tasks=20, num_trials=50)
    
    return results


if __name__ == "__main__":
    main()
