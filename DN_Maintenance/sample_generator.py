#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
旧版检修计划编排样本生成系统。

LEGACY SAMPLE TEMPLATE:
该脚本保留早期 SFT 样本格式，可能在 prompt/completion 中输出 duration。
当前冻结主问题中 duration_h 是固定任务输入，不是优化变量；新报告和论文
不应把这些旧样本模板作为当前主链路定义依据。
"""

import os
import sys

os.environ['MPLBACKEND'] = 'Agg'

from unittest.mock import Mock

sys.modules['matplotlib'] = Mock()
sys.modules['matplotlib.pyplot'] = Mock()
sys.modules['matplotlib.rcsetup'] = Mock()
sys.modules['matplotlib.colors'] = Mock()
sys.modules['matplotlib.scale'] = Mock()
sys.modules['matplotlib.ticker'] = Mock()
sys.modules['matplotlib.transforms'] = Mock()
sys.modules['matplotlib._path'] = Mock()
sys.modules['matplotlib.backend_bases'] = Mock()
sys.modules['seaborn'] = Mock()

import json
import pickle
import random
import copy
import numpy as np
from datetime import datetime
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from task_env_yantian import GridMaintenanceEnvYantian
from utils.data_utils import load_network_data
from create_realistic_scenario import create_realistic_scenario


class AdvancedHeuristicSolver:
    """高级启发式求解器"""
    
    def __init__(self, env):
        self.env = env
        self.time_slots = env.time_slots
        self.hours_per_day = 13
    
    def solve_greedy(self, max_iterations=1):
        """贪心算法：按优先级排序，逐个安排最优时间（快速版）"""
        
        best_reward = float('-inf')
        best_actions = None
        
        for iteration in range(max_iterations):
            actions = []
            
            for agent_id in range(self.env.agent_num):
                region_tasks = [t for t in self.env.tasks if t.get('region_id') == agent_id]
                agent_actions = []
                
                sorted_tasks = sorted(
                    region_tasks,
                    key=lambda t: (t.get('priority', 2), -t.get('duration_h', 4))
                )
                
                used_time_slots = set()
                
                for task in sorted_tasks:
                    best_start = None
                    best_transfer = None
                    best_score = float('-inf')
                    
                    transfer_options = task.get('transfer_options', [])
                    num_transfers = len(transfer_options) if transfer_options else 1
                    
                    valid_starts = []
                    for start in range(self.time_slots):
                        duration = task.get('duration_h', 4)
                        if start + duration > self.time_slots:
                            continue
                        
                        overlap = False
                        for s in range(start, start + duration):
                            if s in used_time_slots:
                                overlap = True
                                break
                        if overlap:
                            continue
                        
                        hour_of_day = start % self.hours_per_day
                        if 0 <= hour_of_day < 2 or 10 <= hour_of_day < 13:
                            continue
                        
                        valid_starts.append(start)
                    
                    if not valid_starts:
                        valid_starts = list(range(self.time_slots - task.get('duration_h', 4) + 1))
                    
                    for start in valid_starts[:10]:
                        for transfer in range(min(num_transfers, 2)):
                            score = self._evaluate_action(task, start, transfer)
                            if score > best_score:
                                best_score = score
                                best_start = start
                                best_transfer = transfer
                    
                    if best_start is None:
                        best_start = random.randint(0, self.time_slots - 1)
                        best_transfer = 0
                    
                    duration = task.get('duration_h', 4)
                    agent_actions.append((best_start, duration, best_transfer))
                    
                    for s in range(best_start, best_start + duration):
                        if s < self.time_slots:
                            used_time_slots.add(s)
                
                actions.append(agent_actions)
            
            obs, state = self.env.reset()
            reward, done, info = self.env.step(actions)
            
            if reward > best_reward:
                best_reward = reward
                best_actions = copy.deepcopy(actions)
        
        return best_actions, best_reward
    
    def solve_simulated_annealing(self, initial_temperature=100.0, cooling_rate=0.995, num_iterations=500):
        """模拟退火算法"""
        
        current_actions, current_reward = self._generate_random_solution()
        best_actions = copy.deepcopy(current_actions)
        best_reward = current_reward
        
        temperature = initial_temperature
        
        for iteration in range(num_iterations):
            neighbor_actions = self._generate_neighbor(current_actions)
            
            obs, state = self.env.reset()
            neighbor_reward, done, info = self.env.step(neighbor_actions)
            
            if neighbor_reward > current_reward:
                current_actions = neighbor_actions
                current_reward = neighbor_reward
                
                if neighbor_reward > best_reward:
                    best_actions = copy.deepcopy(neighbor_actions)
                    best_reward = neighbor_reward
            else:
                acceptance_prob = np.exp((neighbor_reward - current_reward) / max(temperature, 1e-10))
                if random.random() < acceptance_prob:
                    current_actions = neighbor_actions
                    current_reward = neighbor_reward
            
            temperature *= cooling_rate
        
        return best_actions, best_reward
    
    def solve_genetic(self, population_size=50, num_generations=100, mutation_rate=0.2):
        """遗传算法"""
        
        population = []
        for _ in range(population_size):
            actions, reward = self._generate_random_solution()
            population.append((actions, reward))
        
        best_actions = None
        best_reward = float('-inf')
        
        for generation in range(num_generations):
            population.sort(key=lambda x: x[1], reverse=True)
            
            if population[0][1] > best_reward:
                best_reward = population[0][1]
                best_actions = copy.deepcopy(population[0][0])
            
            new_population = []
            
            elite_size = max(2, population_size // 10)
            new_population.extend(population[:elite_size])
            
            while len(new_population) < population_size:
                parent1 = self._selection(population)
                parent2 = self._selection(population)
                
                child = self._crossover(parent1[0], parent2[0])
                
                if random.random() < mutation_rate:
                    child = self._mutate(child)
                
                obs, state = self.env.reset()
                reward, done, info = self.env.step(child)
                
                new_population.append((child, reward))
            
            population = new_population
        
        return best_actions, best_reward
    
    def _evaluate_action(self, task, start, transfer):
        """评估单个动作的质量"""
        hour_of_day = start % self.hours_per_day
        
        score = 0
        
        if 2 <= hour_of_day < 10:
            score += 10
        elif hour_of_day >= 13:
            score += 5
        
        priority = task.get('priority', 2)
        score += (4 - priority) * 5
        
        if transfer > 0:
            score += 3
        
        return score
    
    def _generate_random_solution(self):
        """生成随机解"""
        actions = []
        
        for agent_id in range(self.env.agent_num):
            region_tasks = [t for t in self.env.tasks if t.get('region_id') == agent_id]
            agent_actions = []
            
            for task in region_tasks:
                start = random.randint(0, self.time_slots - 1)
                duration = task.get('duration_h', 4)
                transfer_options = task.get('transfer_options', [])
                
                if transfer_options:
                    transfer = random.randint(0, len(transfer_options) - 1)
                else:
                    transfer = 0
                
                agent_actions.append((start, duration, transfer))
            
            actions.append(agent_actions)
        
        obs, state = self.env.reset()
        reward, done, info = self.env.step(actions)
        
        return actions, reward
    
    def _generate_neighbor(self, actions):
        """生成邻域解"""
        neighbor = copy.deepcopy(actions)
        
        agent_idx = random.randint(0, len(neighbor) - 1)
        if not neighbor[agent_idx]:
            return neighbor
        
        task_idx = random.randint(0, len(neighbor[agent_idx]) - 1)
        start, duration, transfer = neighbor[agent_idx][task_idx]
        
        mutation_type = random.choice(['time', 'transfer', 'both'])
        
        if mutation_type in ['time', 'both']:
            new_start = start + random.randint(-5, 5)
            new_start = max(0, min(new_start, self.time_slots - 1))
            start = new_start
        
        if mutation_type in ['transfer', 'both']:
            region_tasks = [t for t in self.env.tasks if t.get('region_id') == agent_idx]
            if task_idx < len(region_tasks):
                task = region_tasks[task_idx]
                transfer_options = task.get('transfer_options', [])
                if transfer_options and len(transfer_options) > 1:
                    transfer = random.randint(0, len(transfer_options) - 1)
        
        neighbor[agent_idx][task_idx] = (start, duration, transfer)
        
        return neighbor
    
    def _selection(self, population):
        """选择父代"""
        tournament_size = 5
        tournament = random.sample(population, tournament_size)
        tournament.sort(key=lambda x: x[1], reverse=True)
        return tournament[0]
    
    def _crossover(self, parent1, parent2):
        """交叉"""
        child = []
        
        for agent_id in range(len(parent1)):
            if random.random() < 0.5:
                child.append(copy.deepcopy(parent1[agent_id]))
            else:
                child.append(copy.deepcopy(parent2[agent_id]))
        
        return child
    
    def _mutate(self, actions):
        """变异"""
        return self._generate_neighbor(actions)


class SampleGenerator:
    """样本生成器"""
    
    def __init__(self, data_dir='/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance'):
        self.data_dir = data_dir
        self.samples_dir = os.path.join(data_dir, 'llm_training_samples')
        os.makedirs(self.samples_dir, exist_ok=True)
        
        print("=== 加载网络数据 ===")
        self.net, self.feeders, self.feeder_map, self.inter_feeder_switch_map, _ = load_network_data(data_dir)
        print(f"网络数据加载成功: {len(self.feeders)} 个馈线, {len(self.net.bus)} 个节点")
    
    def generate_tasks(self, num_tasks=20):
        """生成测试任务"""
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
    
    def generate_sample(self, num_tasks=20, solver_type='genetic'):
        """生成单个样本"""
        
        load_data = create_realistic_scenario(num_buses=len(self.net.bus))
        tasks = self.generate_tasks(num_tasks)
        
        env = GridMaintenanceEnvYantian(
            data_dir=self.data_dir,
            initial_tasks=tasks,
            forecast_loads=load_data
        )
        env.load_data = load_data
        
        tasks = copy.deepcopy(env.tasks)
        
        solver = AdvancedHeuristicSolver(env)
        
        if solver_type == 'greedy':
            best_actions, best_reward = solver.solve_greedy(max_iterations=10)
        elif solver_type == 'sa':
            best_actions, best_reward = solver.solve_simulated_annealing(num_iterations=100)
        elif solver_type == 'genetic':
            best_actions, best_reward = solver.solve_genetic(population_size=20, num_generations=30)
        else:
            best_actions_greedy, best_reward_greedy = solver.solve_greedy(max_iterations=10)
            best_actions_sa, best_reward_sa = solver.solve_simulated_annealing(num_iterations=100)
            best_actions_genetic, best_reward_genetic = solver.solve_genetic(population_size=20, num_generations=30)
            
            rewards = [best_reward_greedy, best_reward_sa, best_reward_genetic]
            best_idx = np.argmax(rewards)
            
            if best_idx == 0:
                best_actions, best_reward = best_actions_greedy, best_reward_greedy
                solver_type = 'greedy'
            elif best_idx == 1:
                best_actions, best_reward = best_actions_sa, best_reward_sa
                solver_type = 'sa'
            else:
                best_actions, best_reward = best_actions_genetic, best_reward_genetic
                solver_type = 'genetic'
        
        obs, state = env.reset()
        reward, done, info = env.step(best_actions)
        
        sample = {
            'scenario_id': f'sample_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}',
            'timestamp': datetime.now().isoformat(),
            'tasks': tasks,
            'load_data': {
                'p_active_profiles': load_data.get('p_active_profiles', []),
                'pv_output': load_data.get('pv_output_profiles', [])
            },
            'optimal_actions': best_actions,
            'reward': float(reward),
            'solver_type': solver_type,
            'metrics': self._extract_metrics(env)
        }
        
        return sample
    
    def _extract_metrics(self, env):
        """提取指标"""
        metrics = {}
        
        if hasattr(env, 'voltage_violations'):
            metrics['voltage_violations'] = int(env.voltage_violations) if isinstance(env.voltage_violations, (int, float)) else 0
        
        if hasattr(env, 'power_flow_converged'):
            metrics['power_flow_converged'] = bool(env.power_flow_converged)
        
        if hasattr(env, 'isolated_nodes'):
            metrics['isolated_nodes'] = int(env.isolated_nodes) if isinstance(env.isolated_nodes, (int, float)) else 0
        
        assigned_count = sum(1 for t in env.tasks if t.get('status') == 'assigned')
        metrics['assigned_tasks'] = assigned_count
        metrics['total_tasks'] = len(env.tasks)
        
        return metrics
    
    def format_for_llm(self, sample):
        """格式化为LLM微调格式（中文+负荷曲线信息）"""
        
        tasks_desc = []
        for task in sample['tasks']:
            priority_map = {1: '高', 2: '中', 3: '低'}
            task_str = f"任务{task['task_id']}: {task['task_type']}类型，位于馈线{task['feeder_id']}，"
            task_str += f"优先级{priority_map.get(task['priority'], '中')}({task['priority']})，持续时间{task['duration_h']}小时"
            tasks_desc.append(task_str)
        
        load_info = ""
        if 'load_data' in sample:
            load_data = sample['load_data']
            p_active = load_data.get('p_active_profiles', [])
            pv_output = load_data.get('pv_output', [])
            
            if p_active and len(p_active) > 0:
                load_info += "\n【负荷曲线信息】\n"
                load_info += f"  负荷时段数: {len(p_active[0]) if isinstance(p_active[0], list) else len(p_active)}\n"
                
                if isinstance(p_active[0], list):
                    avg_load = np.mean(p_active, axis=0)
                    peak_load = np.max(avg_load)
                    valley_load = np.min(avg_load)
                    load_info += f"  平均负荷峰值: {peak_load:.2f} MW\n"
                    load_info += f"  平均负荷谷值: {valley_load:.2f} MW\n"
                else:
                    peak_load = np.max(p_active)
                    valley_load = np.min(p_active)
                    load_info += f"  负荷峰值: {peak_load:.2f} MW\n"
                    load_info += f"  负荷谷值: {valley_load:.2f} MW\n"
            
            if pv_output and len(pv_output) > 0:
                if isinstance(pv_output[0], list):
                    avg_pv = np.mean(pv_output, axis=0)
                    max_pv = np.max(avg_pv)
                else:
                    max_pv = np.max(pv_output)
                load_info += f"  新能源最大出力: {max_pv:.2f} MW\n"
        
        prompt = f"""配电网检修计划编排任务:

【可用任务列表】
{chr(10).join(tasks_desc)}
{load_info}

请为这些任务提供最优的检修计划编排方案。
请以JSON格式输出答案，包含每个任务的task_id、start_time_slot（开始时段）、duration（持续时间）和transfer_option（转供选项）。"""
        
        actions_list = []
        
        task_id_to_action = {}
        for agent_id, agent_actions in enumerate(sample['optimal_actions']):
            region_tasks = [t for t in sample['tasks'] if t.get('region_id') == agent_id]
            for i, task in enumerate(region_tasks):
                if i < len(agent_actions):
                    start, duration, transfer = agent_actions[i]
                    task_id_to_action[task['task_id']] = (start, duration, transfer)
        
        for task in sample['tasks']:
            task_id = task['task_id']
            if task_id in task_id_to_action:
                start, duration, transfer = task_id_to_action[task_id]
                actions_list.append({
                    'task_id': task_id,
                    'start_time_slot': start,
                    'duration': duration,
                    'transfer_option': transfer
                })
            else:
                actions_list.append({
                    'task_id': task_id,
                    'start_time_slot': 0,
                    'duration': task.get('duration_h', 4),
                    'transfer_option': 0
                })
        
        completion = json.dumps(actions_list, ensure_ascii=False)
        
        return {
            'prompt': prompt,
            'completion': completion,
            'sample_id': sample['scenario_id'],
            'reward': sample['reward']
        }
    
    def generate_batch(self, num_samples=100, num_tasks_per_sample=20, solver_type='hybrid'):
        """批量生成样本"""
        
        samples = []
        llm_samples = []
        
        print(f"\n{'='*70}")
        print(f"开始生成 {num_samples} 个样本")
        print(f"{'='*70}\n")
        
        for i in tqdm(range(num_samples), desc="生成样本"):
            try:
                sample = self.generate_sample(num_tasks=num_tasks_per_sample, solver_type=solver_type)
                samples.append(sample)
                
                llm_sample = self.format_for_llm(sample)
                llm_samples.append(llm_sample)
                
                if (i + 1) % 10 == 0:
                    print(f"\n已生成 {i+1}/{num_samples} 个样本")
                    avg_reward = np.mean([s['reward'] for s in samples])
                    print(f"平均奖励: {avg_reward:.4f}")
                    self._save_checkpoint(samples, llm_samples, i + 1)
            
            except Exception as e:
                print(f"\n生成样本 {i+1} 时出错: {str(e)}")
                import traceback
                traceback.print_exc()
                continue
        
        self._save_final(samples, llm_samples)
        
        return samples, llm_samples
    
    def _save_checkpoint(self, samples, llm_samples, count):
        """保存检查点"""
        checkpoint_file = os.path.join(self.samples_dir, f'checkpoint_{count}.pkl')
        with open(checkpoint_file, 'wb') as f:
            pickle.dump({'samples': samples, 'llm_samples': llm_samples}, f)
    
    def _save_final(self, samples, llm_samples):
        """保存最终结果"""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        raw_file = os.path.join(self.samples_dir, f'samples_raw_{timestamp}.pkl')
        with open(raw_file, 'wb') as f:
            pickle.dump(samples, f)
        print(f"\n原始样本已保存到: {raw_file}")
        
        llm_file = os.path.join(self.samples_dir, f'samples_llm_{timestamp}.jsonl')
        with open(llm_file, 'w', encoding='utf-8') as f:
            for sample in llm_samples:
                f.write(json.dumps(sample, ensure_ascii=False) + '\n')
        print(f"LLM微调样本已保存到: {llm_file}")
        
        stats_file = os.path.join(self.samples_dir, f'samples_stats_{timestamp}.json')
        rewards = [s['reward'] for s in samples]
        stats = {
            'num_samples': len(samples),
            'avg_reward': float(np.mean(rewards)),
            'std_reward': float(np.std(rewards)),
            'min_reward': float(np.min(rewards)),
            'max_reward': float(np.max(rewards)),
            'timestamp': timestamp
        }
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        print(f"统计信息已保存到: {stats_file}")
        
        print(f"\n{'='*70}")
        print("样本生成完成!")
        print(f"  总样本数: {len(samples)}")
        print(f"  平均奖励: {stats['avg_reward']:.4f}")
        print(f"  奖励范围: [{stats['min_reward']:.4f}, {stats['max_reward']:.4f}]")
        print(f"{'='*70}")


def main():
    """主函数"""
    
    print("=" * 70)
    print("       检修计划编排样本生成系统（改进版-快速）")
    print("=" * 70)
    
    generator = SampleGenerator()
    
    num_samples = 5000
    num_tasks_per_sample = 20
    solver_type = 'greedy'
    
    print(f"\n配置:")
    print(f"  样本数量: {num_samples}")
    print(f"  每个样本任务数: {num_tasks_per_sample}")
    print(f"  求解器类型: {solver_type} (快速)")
    print(f"  改进特性: 中文Prompt + 负荷曲线信息")
    
    samples, llm_samples = generator.generate_batch(
        num_samples=num_samples,
        num_tasks_per_sample=num_tasks_per_sample,
        solver_type=solver_type
    )


if __name__ == "__main__":
    main()
