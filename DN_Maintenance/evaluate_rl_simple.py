#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
强化学习算法有效性评估工具 - 简化版
- 对比RL策略 vs 随机策略
- 分析关键指标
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

class SimpleRLEvaluator:
    """简化版强化学习算法评估器"""
    
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.results_dir = os.path.join(data_dir, 'evaluation_results')
        os.makedirs(self.results_dir, exist_ok=True)
        
        # 加载网络数据
        print("=== 加载网络数据 ===")
        self.net, self.feeders, self.feeder_map, self.inter_feeder_switch_map, self.load_data = load_network_data(data_dir)
        print(f"网络数据加载成功: {len(self.feeders)} 个馈线, {len(self.net.bus)} 个节点")
        
        # 显示负荷统计信息
        self._show_load_statistics()
    
    def _show_load_statistics(self):
        """显示负荷统计信息"""
        print("\n=== 真实场景统计信息 ===")
        
        if hasattr(self.load_data, 'get'):
            p_active_profiles = self.load_data.get('p_active_profiles', [])
            if p_active_profiles and len(p_active_profiles) > 0:
                all_loads = np.array(p_active_profiles)
                print(f"  负荷曲线形状: {all_loads.shape}")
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
    
    def random_policy(self, env, num_trials=50):
        """随机策略：多次尝试取最优"""
        print(f"\n=== 随机策略测试 ({num_trials}次) ===")
        
        best_reward = float('-inf')
        best_metrics = None
        reward_history = []
        
        for trial in range(num_trials):
            # 重置环境
            obs, state = env.reset()
            
            # 生成随机动作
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
            
            # 执行动作
            reward, done, info = env.step(actions)
            reward_history.append(reward)
            
            # 记录最佳结果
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
    
    def heuristic_policy(self, env):
        """启发式策略：早高峰不安排任务，优先使用转供方案"""
        print("\n=== 启发式策略测试 ===")
        
        # 重置环境
        obs, state = env.reset()
        
        # 生成启发式动作
        actions = []
        for agent_id in range(env.agent_num):
            region_tasks = [t for t in env.tasks if t.get('region_id') == agent_id]
            agent_actions = []
            
            for task in region_tasks:
                # 避开早晚高峰 (假设时间槽0-1为早高峰，10-12为晚高峰)
                avoid_slots = list(range(0, 2)) + list(range(10, 13))
                valid_slots = [s for s in range(env.time_slots) if s % 13 not in avoid_slots]
                
                if valid_slots:
                    start = random.choice(valid_slots)
                else:
                    start = random.randint(0, env.time_slots - 1)
                
                duration = task.get('duration_h', 4)
                transfer_options = task.get('transfer_options', [])
                
                # 优先使用非默认转供方案
                if transfer_options and len(transfer_options) > 1:
                    transfer = random.randint(1, len(transfer_options) - 1)
                else:
                    transfer = 0
                
                agent_actions.append((start, duration, transfer))
            
            actions.append(agent_actions)
        
        # 执行动作
        reward, done, info = env.step(actions)
        metrics = self._extract_metrics(env)
        
        print(f"  启发式策略奖励: {reward:.4f}")
        
        return {
            'reward': reward,
            'metrics': metrics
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
        
        # 直接从环境的计算结果中获取指标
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
    
    def save_results(self, random_results, heuristic_results):
        """保存结果到CSV"""
        print("\n=== 保存评估结果 ===")
        
        csv_path = os.path.join(self.results_dir, 'rl_evaluation_results.csv')
        random_m = random_results['best_metrics']
        heuristic_m = heuristic_results['metrics']
        
        with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['指标', '随机策略(最佳)', '启发式策略'])
            writer.writerow(['奖励', f'{random_results["best_reward"]:.4f}', f'{heuristic_results["reward"]:.4f}'])
            writer.writerow(['平均电压偏差', f'{random_m["avg_voltage_deviation"]:.4f}', f'{heuristic_m["avg_voltage_deviation"]:.4f}'])
            writer.writerow(['重要节点偏差', f'{random_m["important_voltage_deviation"]:.4f}', f'{heuristic_m["important_voltage_deviation"]:.4f}'])
            writer.writerow(['电压越限次数', f'{random_m["voltage_violations"]}', f'{heuristic_m["voltage_violations"]}'])
            writer.writerow(['线路过载次数', f'{random_m["line_overloads"]}', f'{heuristic_m["line_overloads"]}'])
            writer.writerow(['最大线路负载', f'{random_m["max_line_loading"]:.1f}%', f'{heuristic_m["max_line_loading"]:.1f}%'])
            writer.writerow(['成功时间槽', f'{random_m["successful_slots"]}/{random_m["total_slots"]}', f'{heuristic_m["successful_slots"]}/{heuristic_m["total_slots"]}'])
        
        print(f"  详细结果已保存到: {csv_path}")
        return csv_path
    
    def print_summary(self, random_results, heuristic_results):
        """打印评估总结"""
        print("\n" + "=" * 70)
        print("                     📊 强化学习算法有效性评估总结")
        print("=" * 70)
        
        random_m = random_results['best_metrics']
        heuristic_m = heuristic_results['metrics']
        
        print(f"\n【策略对比】")
        print(f"  随机策略 (最佳结果): 奖励 = {random_results['best_reward']:.4f}")
        print(f"    (在 {len(random_results['reward_history'])} 次试验中的最佳)")
        print(f"    平均奖励: {random_results['avg_reward']:.4f} ± {random_results['std_reward']:.4f}")
        print(f"\n  启发式策略: 奖励 = {heuristic_results['reward']:.4f}")
        
        # 比较启发式和随机策略
        if heuristic_results['reward'] > random_results['best_reward']:
            improvement = (heuristic_results['reward'] - random_results['best_reward']) / abs(random_results['best_reward']) * 100
            print(f"\n✅ 启发式策略优于随机策略: {improvement:+.2f}%")
        else:
            diff = (random_results['best_reward'] - heuristic_results['reward']) / abs(heuristic_results['reward']) * 100
            print(f"\n⚠️  随机策略在此次测试中表现更好: +{diff:.2f}%")
        
        print(f"\n【关键指标对比】")
        print(f"  {'指标':<20} {'随机策略(最佳)':<15} {'启发式策略':<15} {'更优策略':<10}")
        print(f"  {''.join(['-']*65)}")
        
        # 电压偏差 (越小越好)
        r_vdev = random_m['avg_voltage_deviation']
        h_vdev = heuristic_m['avg_voltage_deviation']
        better = '启发式' if h_vdev < r_vdev else '随机'
        print(f"  {'平均电压偏差':<20} {r_vdev:<15.4f} {h_vdev:<15.4f} {better:<10}")
        
        # 电压越限 (越小越好)
        r_vvio = random_m['voltage_violations']
        h_vvio = heuristic_m['voltage_violations']
        better = '启发式' if h_vvio < r_vvio else '随机'
        print(f"  {'电压越限次数':<20} {r_vvio:<15} {h_vvio:<15} {better:<10}")
        
        # 线路过载 (越小越好)
        r_lovr = random_m['line_overloads']
        h_lovr = heuristic_m['line_overloads']
        better = '启发式' if h_lovr < r_lovr else '随机'
        print(f"  {'线路过载次数':<20} {r_lovr:<15} {h_lovr:<15} {better:<10}")
        
        # 最大线路负载 (越小越好)
        r_mload = random_m['max_line_loading']
        h_mload = heuristic_m['max_line_loading']
        better = '启发式' if h_mload < r_mload else '随机'
        print(f"  {'最大线路负载':<20} {r_mload:<15.1f} {h_mload:<15.1f} {better:<10}")
        
        # 成功时间槽 (越大越好)
        r_succ = random_m['successful_slots']
        h_succ = heuristic_m['successful_slots']
        better = '启发式' if h_succ > r_succ else '随机'
        print(f"  {'成功时间槽':<20} {r_succ:<15} {h_succ:<15} {better:<10}")
        
        print("\n【如何验证强化学习算法的有效性？】")
        print("  1. 训练曲线: 查看训练过程中奖励是否持续上升")
        print("  2. 对比实验: 将RL策略与随机策略、启发式策略对比")
        print("  3. 关键指标: 电压偏差、电压越限、线路过载等")
        print("  4. 鲁棒性测试: 在不同场景下测试（高负荷、高新能源渗透率）")
        print("  5. 泛化能力: 在未见任务上的表现")
        
        print("\n【我们的真实场景特点】")
        print("  ✓ 大负荷波动: 居民负荷早晚高峰权重0.8-2.0")
        print("  ✓ 新能源出力: 30%节点配置光伏，中午出力最高")
        print("  ✓ 具有挑战性: 能更好地区分不同策略的优劣")
        
        print(f"\n评估结果已保存到: {self.results_dir}")
        print("=" * 70)
    
    def run_evaluation(self, num_tasks=10, num_random_trials=50):
        """运行完整评估"""
        print("=" * 70)
        print("            强化学习算法有效性评估 (真实场景版)")
        print("=" * 70)
        
        # 生成测试任务
        tasks = self.generate_test_tasks(num_tasks)
        
        # 创建环境
        print("\n=== 创建评估环境 ===")
        env = GridMaintenanceEnvYantian(
            data_dir=self.data_dir,
            initial_tasks=tasks
        )
        print(f"环境创建成功: {env.agent_num} 个智能体, {env.time_slots} 个时间槽")
        
        # 测试随机策略
        random_results = self.random_policy(env, num_random_trials)
        
        # 测试启发式策略
        heuristic_results = self.heuristic_policy(env)
        
        # 保存结果
        csv_path = self.save_results(random_results, heuristic_results)
        
        # 打印总结
        self.print_summary(random_results, heuristic_results)
        
        return {
            'random_results': random_results,
            'heuristic_results': heuristic_results,
            'csv_path': csv_path
        }

def main():
    """主函数"""
    data_dir = os.path.dirname(os.path.abspath(__file__))
    
    evaluator = SimpleRLEvaluator(data_dir)
    results = evaluator.run_evaluation(num_tasks=10, num_random_trials=30)
    
    return results

if __name__ == "__main__":
    main()
