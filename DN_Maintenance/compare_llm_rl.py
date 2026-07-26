#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
专门比较LLM策略和RL策略前20步的脚本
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


class StrategyComparator:
    """LLM策略和RL策略比较器"""
    
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.results_dir = os.path.join(data_dir, 'strategy_comparison')
        os.makedirs(self.results_dir, exist_ok=True)
        
        print("=" * 80)
        print("                   加载网络数据")
        print("=" * 80)
        self.net, self.feeders, self.feeder_map, self.inter_feeder_switch_map, self.load_data = load_network_data(data_dir)
        print(f"✅ 网络数据加载成功: {len(self.feeders)} 个馈线, {len(self.net.bus)} 个节点")
        
        print("\n" + "=" * 80)
        print("                   初始化真实LLM服务")
        print("=" * 80)
        self.llm_service = RealLLMService()
        self.llm_service.set_load_data(self.load_data)
        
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
            
            pv_output = self.load_data.get('pv_output', [])
            if pv_output and len(pv_output) > 0:
                all_pv = np.array(pv_output)
                print(f"\n  新能源出力 (光伏):")
                print(f"    光伏节点数量: {np.sum(np.max(all_pv, axis=1) > 0)}")
        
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
    
    def llm_policy(self, env):
        """LLM策略"""
        obs, state = env.reset()
        
        actions = []
        llm_predictions = []
        
        for agent_id in range(env.agent_num):
            region_tasks = [t for t in env.tasks if t.get('region_id') == agent_id]
            agent_actions = []
            
            for task in region_tasks:
                best_start = None
                best_transfer = None
                best_score = float('-inf')
                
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
                        best_pred = {
                            'task_id': task.get('task_id'),
                            'time_slot': start,
                            'transfer_option': transfer,
                            'converge_prob': converge_prob,
                            'voltage_dev': voltage_dev,
                            'score': score
                        }
                
                duration = task.get('duration_h', 4)
                agent_actions.append((best_start, duration, best_transfer))
                
                if best_pred:
                    llm_predictions.append(best_pred)
            
            actions.append(agent_actions)
        
        reward, done, info = env.step(actions)
        metrics = self._extract_metrics(env)
        
        return {
            'reward': reward,
            'metrics': metrics,
            'actions': actions,
            'llm_predictions': llm_predictions
        }
    
    def rl_policy(self, env):
        """简化的RL策略（基于Q-learning的搜索）"""
        obs, state = env.reset()
        
        q_table = {}
        learning_rate = 0.1
        discount_factor = 0.95
        
        actions = []
        
        for agent_id in range(env.agent_num):
            region_tasks = [t for t in env.tasks if t.get('region_id') == agent_id]
            agent_actions = []
            
            for task in region_tasks:
                task_id = task.get('task_id')
                state_key = (task_id, task.get('priority'))
                
                if state_key not in q_table:
                    q_table[state_key] = {}
                
                if random.random() < 0.3:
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
        metrics = self._extract_metrics(env)
        
        return {
            'reward': reward,
            'metrics': metrics,
            'actions': actions
        }
    
    def _smart_time_selection(self, task):
        """智能时间选择：避开高负荷时段"""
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
        """智能转供方案选择：优先选择非默认方案"""
        transfer_options = task.get('transfer_options', [])
        if transfer_options and len(transfer_options) > 1:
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
            print(f"⚠️  提取指标时出错: {e}")
        
        return metrics
    
    def compare_strategies(self, num_trials=20):
        """比较LLM策略和RL策略"""
        print("\n" + "=" * 80)
        print("                   比较LLM策略和RL策略")
        print("=" * 80)
        
        tasks = self.generate_test_tasks(num_tasks=20)
        
        print("\n" + "=" * 80)
        print("                   创建评估环境")
        print("=" * 80)
        
        llm_results = []
        rl_results = []
        
        for trial in range(num_trials):
            print(f"\n--- 试验 {trial+1}/{num_trials} ---")
            
            env_llm = GridMaintenanceEnvYantian(
                data_dir=self.data_dir,
                initial_tasks=tasks
            )
            llm_result = self.llm_policy(env_llm)
            llm_results.append(llm_result)
            print(f"LLM策略: 奖励 = {llm_result['reward']:.4f}")
            
            env_rl = GridMaintenanceEnvYantian(
                data_dir=self.data_dir,
                initial_tasks=tasks
            )
            rl_result = self.rl_policy(env_rl)
            rl_results.append(rl_result)
            print(f"RL策略: 奖励 = {rl_result['reward']:.4f}")
        
        return llm_results, rl_results
    
    def save_comparison(self, llm_results, rl_results):
        """保存比较结果"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        comparison_csv = os.path.join(self.results_dir, f'comparison_{timestamp}.csv')
        
        with open(comparison_csv, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['试验', 'LLM奖励', 'RL奖励', 'LLM电压偏差', 'RL电压偏差', 
                           'LLM电压越限', 'RL电压越限', 'LLM线路过载', 'RL线路过载'])
            
            for i in range(len(llm_results)):
                llm = llm_results[i]
                rl = rl_results[i]
                
                writer.writerow([
                    i + 1,
                    f"{llm['reward']:.4f}",
                    f"{rl['reward']:.4f}",
                    f"{llm['metrics']['avg_voltage_deviation']:.4f}" if llm['metrics']['avg_voltage_deviation'] else 'nan',
                    f"{rl['metrics']['avg_voltage_deviation']:.4f}" if rl['metrics']['avg_voltage_deviation'] else 'nan',
                    llm['metrics']['voltage_violations'],
                    rl['metrics']['voltage_violations'],
                    llm['metrics']['line_overloads'],
                    rl['metrics']['line_overloads']
                ])
        
        print(f"\n✅ 比较结果已保存到: {comparison_csv}")
        
        summary_csv = os.path.join(self.results_dir, f'summary_{timestamp}.csv')
        
        with open(summary_csv, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['指标', 'LLM策略', 'RL策略'])
            
            llm_rewards = [r['reward'] for r in llm_results]
            rl_rewards = [r['reward'] for r in rl_results]
            
            writer.writerow(['平均奖励', f"{np.mean(llm_rewards):.4f}", f"{np.mean(rl_rewards):.4f}"])
            writer.writerow(['最佳奖励', f"{np.max(llm_rewards):.4f}", f"{np.max(rl_rewards):.4f}"])
            writer.writerow(['奖励标准差', f"{np.std(llm_rewards):.4f}", f"{np.std(rl_rewards):.4f}"])
            
            llm_violations = [r['metrics']['voltage_violations'] for r in llm_results]
            rl_violations = [r['metrics']['voltage_violations'] for r in rl_results]
            
            writer.writerow(['平均电压越限', f"{np.mean(llm_violations):.0f}", f"{np.mean(rl_violations):.0f}"])
        
        print(f"✅ 总结结果已保存到: {summary_csv}")
        
        return comparison_csv, summary_csv
    
    def print_comparison(self, llm_results, rl_results):
        """打印比较结果"""
        print("\n" + "=" * 80)
        print("                     📊 LLM策略 vs RL策略 比较结果")
        print("=" * 80)
        
        llm_rewards = [r['reward'] for r in llm_results]
        rl_rewards = [r['reward'] for r in rl_results]
        
        print(f"\n{'指标':<25} {'LLM策略':<15} {'RL策略':<15}")
        print("-" * 70)
        print(f"{'平均奖励':<25} {np.mean(llm_rewards):<15.4f} {np.mean(rl_rewards):<15.4f}")
        print(f"{'最佳奖励':<25} {np.max(llm_rewards):<15.4f} {np.max(rl_rewards):<15.4f}")
        print(f"{'奖励标准差':<25} {np.std(llm_rewards):<15.4f} {np.std(rl_rewards):<15.4f}")
        
        llm_wins = sum(1 for i in range(len(llm_results)) if llm_results[i]['reward'] > rl_results[i]['reward'])
        rl_wins = sum(1 for i in range(len(llm_results)) if rl_results[i]['reward'] > llm_results[i]['reward'])
        ties = len(llm_results) - llm_wins - rl_wins
        
        print(f"\n📈 胜负统计:")
        print(f"  LLM策略获胜: {llm_wins} 次")
        print(f"  RL策略获胜: {rl_wins} 次")
        print(f"  平局: {ties} 次")
        
        if np.mean(llm_rewards) > np.mean(rl_rewards):
            winner = "LLM策略"
            improvement = (np.mean(llm_rewards) - np.mean(rl_rewards)) / abs(np.mean(rl_rewards)) * 100
        else:
            winner = "RL策略"
            improvement = (np.mean(rl_rewards) - np.mean(llm_rewards)) / abs(np.mean(llm_rewards)) * 100
        
        print(f"\n🏆 总体获胜: {winner}")
        print(f"📈 平均改进: +{improvement:.2f}%")
        
        print("\n" + "=" * 80)
        print(f"📁 结果目录: {self.results_dir}")
        print("=" * 80)
    
    def run_comparison(self, num_trials=20):
        """运行完整比较"""
        llm_results, rl_results = self.compare_strategies(num_trials=num_trials)
        self.save_comparison(llm_results, rl_results)
        self.print_comparison(llm_results, rl_results)
        
        return llm_results, rl_results


def main():
    """主函数"""
    data_dir = os.path.dirname(os.path.abspath(__file__))
    
    comparator = StrategyComparator(data_dir)
    llm_results, rl_results = comparator.run_comparison(num_trials=20)
    
    return llm_results, rl_results


if __name__ == "__main__":
    main()
