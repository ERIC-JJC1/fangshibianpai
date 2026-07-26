#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
强化学习算法有效性评估工具
- 可视化训练曲线
- 对比RL策略 vs 随机策略
- 分析关键指标
"""

import os
import sys
import json
import csv
import numpy as np
import pandas as pd
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.font_manager import FontProperties

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from task_env_yantian import GridMaintenanceEnvYantian, generate_yantian_maintenance_tasks
from utils.data_utils import load_network_data
import random
import copy

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'SimHei', 'WenQuanYi Micro Hei']
plt.rcParams['axes.unicode_minus'] = False

class RLEvaluator:
    """强化学习算法评估器"""
    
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
        print("\n=== 负荷统计信息 ===")
        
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
                    print(f"  日负荷波动系数: {(np.max(daily_profile) - np.min(daily_profile)) / np.mean(daily_profile) if np.mean(daily_profile) > 0 else 0:.2f}")
            
            # 检查新能源出力
            pv_output = self.load_data.get('pv_output', [])
            if pv_output and len(pv_output) > 0:
                all_pv = np.array(pv_output)
                print(f"\n  新能源出力:")
                print(f"    光伏节点数量: {np.sum(np.max(all_pv, axis=1) > 0)}")
                print(f"    光伏出力范围: {np.min(all_pv):.2f} - {np.max(all_pv):.2f} kW")
                print(f"    最大光伏渗透率: {np.max(all_pv / (all_loads + 1e-6)) * 100:.2f}%")
    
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
    
    def visualize_comparison(self, random_results, heuristic_results, rl_results=None):
        """可视化对比结果"""
        print("\n=== 生成可视化图表 ===")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('强化学习算法有效性评估', fontsize=16, fontweight='bold')
        
        # 1. 奖励对比
        ax1 = axes[0, 0]
        strategies = ['随机策略(最佳)', '启发式策略']
        rewards = [random_results['best_reward'], heuristic_results['reward']]
        colors = ['#FF6B6B', '#4ECDC4']
        
        if rl_results:
            strategies.append('RL策略')
            rewards.append(rl_results['reward'])
            colors.append('#45B7D1')
        
        bars = ax1.bar(strategies, rewards, color=colors, alpha=0.8)
        ax1.set_ylabel('奖励值', fontsize=12)
        ax1.set_title('策略奖励对比', fontsize=14, fontweight='bold')
        ax1.grid(axis='y', alpha=0.3)
        
        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}', ha='center', va='bottom', fontsize=11)
        
        # 2. 随机策略奖励分布
        ax2 = axes[0, 1]
        ax2.hist(random_results['reward_history'], bins=15, alpha=0.7, color='#FF6B6B', edgecolor='black')
        ax2.axvline(random_results['avg_reward'], color='red', linestyle='--', linewidth=2, label=f'平均值: {random_results["avg_reward"]:.4f}')
        ax2.axvline(random_results['best_reward'], color='green', linestyle='--', linewidth=2, label=f'最佳值: {random_results["best_reward"]:.4f}')
        ax2.set_xlabel('奖励值', fontsize=12)
        ax2.set_ylabel('频数', fontsize=12)
        ax2.set_title('随机策略奖励分布', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)
        
        # 3. 关键指标对比
        ax3 = axes[1, 0]
        metrics_names = ['电压偏差', '电压越限', '线路过载', '最大负载']
        
        random_m = random_results['best_metrics']
        heuristic_m = heuristic_results['metrics']
        
        # 归一化指标以便对比
        max_v_dev = max(random_m['avg_voltage_deviation'], heuristic_m['avg_voltage_deviation'], 0.01)
        max_v_vio = max(random_m['voltage_violations'], heuristic_m['voltage_violations'], 1)
        max_l_ovr = max(random_m['line_overloads'], heuristic_m['line_overloads'], 1)
        max_l_load = max(random_m['max_line_loading'], heuristic_m['max_line_loading'], 1)
        
        random_norm = [
            random_m['avg_voltage_deviation'] / max_v_dev,
            random_m['voltage_violations'] / max_v_vio,
            random_m['line_overloads'] / max_l_ovr,
            random_m['max_line_loading'] / max_l_load
        ]
        
        heuristic_norm = [
            heuristic_m['avg_voltage_deviation'] / max_v_dev,
            heuristic_m['voltage_violations'] / max_v_vio,
            heuristic_m['line_overloads'] / max_l_ovr,
            heuristic_m['max_line_loading'] / max_l_load
        ]
        
        x = np.arange(len(metrics_names))
        width = 0.35
        
        bars1 = ax3.bar(x - width/2, random_norm, width, label='随机策略', color='#FF6B6B', alpha=0.8)
        bars2 = ax3.bar(x + width/2, heuristic_norm, width, label='启发式策略', color='#4ECDC4', alpha=0.8)
        
        ax3.set_xticks(x)
        ax3.set_xticklabels(metrics_names, fontsize=11)
        ax3.set_ylabel('归一化指标 (越小越好)', fontsize=12)
        ax3.set_title('关键指标对比 (归一化)', fontsize=14, fontweight='bold')
        ax3.legend()
        ax3.grid(axis='y', alpha=0.3)
        
        # 4. 详细指标表
        ax4 = axes[1, 1]
        ax4.axis('tight')
        ax4.axis('off')
        
        table_data = [
            ['指标', '随机策略(最佳)', '启发式策略'],
            ['奖励', f'{random_results["best_reward"]:.4f}', f'{heuristic_results["reward"]:.4f}'],
            ['平均电压偏差', f'{random_m["avg_voltage_deviation"]:.4f}', f'{heuristic_m["avg_voltage_deviation"]:.4f}'],
            ['重要节点偏差', f'{random_m["important_voltage_deviation"]:.4f}', f'{heuristic_m["important_voltage_deviation"]:.4f}'],
            ['电压越限次数', f'{random_m["voltage_violations"]}', f'{heuristic_m["voltage_violations"]}'],
            ['线路过载次数', f'{random_m["line_overloads"]}', f'{heuristic_m["line_overloads"]}'],
            ['最大线路负载', f'{random_m["max_line_loading"]:.1f}%', f'{heuristic_m["max_line_loading"]:.1f}%'],
            ['成功时间槽', f'{random_m["successful_slots"]}/{random_m["total_slots"]}', f'{heuristic_m["successful_slots"]}/{heuristic_m["total_slots"]}']
        ]
        
        table = ax4.table(cellText=table_data, cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)
        
        # 高亮第一行
        for i in range(len(table_data[0])):
            table[(0, i)].set_facecolor('#45B7D1')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        plt.tight_layout()
        
        # 保存图表
        chart_path = os.path.join(self.results_dir, 'rl_evaluation_comparison.png')
        plt.savefig(chart_path, dpi=300, bbox_inches='tight')
        print(f"  对比图表已保存到: {chart_path}")
        plt.close()
        
        # 保存详细数据到CSV
        csv_path = os.path.join(self.results_dir, 'rl_evaluation_results.csv')
        with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['策略类型', '奖励', '平均电压偏差', '重要节点偏差', '电压越限', '线路过载', '最大负载', '成功时间槽'])
            writer.writerow(['随机策略(最佳)', random_results['best_reward'], 
                           random_m['avg_voltage_deviation'], random_m['important_voltage_deviation'],
                           random_m['voltage_violations'], random_m['line_overloads'],
                           random_m['max_line_loading'], f"{random_m['successful_slots']}/{random_m['total_slots']}"])
            writer.writerow(['启发式策略', heuristic_results['reward'],
                           heuristic_m['avg_voltage_deviation'], heuristic_m['important_voltage_deviation'],
                           heuristic_m['voltage_violations'], heuristic_m['line_overloads'],
                           heuristic_m['max_line_loading'], f"{heuristic_m['successful_slots']}/{heuristic_m['total_slots']}"])
        
        print(f"  详细结果已保存到: {csv_path}")
        
        return chart_path, csv_path
    
    def run_evaluation(self, num_tasks=10, num_random_trials=50):
        """运行完整评估"""
        print("=" * 60)
        print("       强化学习算法有效性评估")
        print("=" * 60)
        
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
        
        # 可视化对比
        chart_path, csv_path = self.visualize_comparison(random_results, heuristic_results)
        
        # 打印总结
        print("\n" + "=" * 60)
        print("📊 评估结果总结")
        print("=" * 60)
        print(f"随机策略 (最佳/{num_random_trials}次): 奖励 = {random_results['best_reward']:.4f}")
        print(f"  平均奖励: {random_results['avg_reward']:.4f} ± {random_results['std_reward']:.4f}")
        print(f"启发式策略: 奖励 = {heuristic_results['reward']:.4f}")
        
        # 比较启发式和随机策略
        if heuristic_results['reward'] > random_results['best_reward']:
            improvement = (heuristic_results['reward'] - random_results['best_reward']) / abs(random_results['best_reward']) * 100
            print(f"\n✅ 启发式策略优于随机策略: {improvement:+.2f}%")
        else:
            print(f"\n⚠️  随机策略在此次测试中表现更好")
        
        print(f"\n评估结果已保存到: {self.results_dir}")
        
        return {
            'random_results': random_results,
            'heuristic_results': heuristic_results,
            'chart_path': chart_path,
            'csv_path': csv_path
        }

def main():
    """主函数"""
    data_dir = os.path.dirname(os.path.abspath(__file__))
    
    evaluator = RLEvaluator(data_dir)
    results = evaluator.run_evaluation(num_tasks=10, num_random_trials=50)
    
    return results

if __name__ == "__main__":
    main()
