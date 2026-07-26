#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修改版测试脚本：捕获并保存完整65个任务安排
"""

import os
import sys
import logging
import json
from datetime import datetime

# 禁用matplotlib导入以避免numpy 2.x兼容性问题
os.environ['MPLBACKEND'] = 'Agg'

# 阻止pandapower导入plotting模块
from unittest.mock import Mock

# 创建假的matplotlib和相关模块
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

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from main_application import MaintenanceTaskSystem

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# 创建一个能捕获best_tasks的子类
class MaintenanceTaskSystemWithTaskSave(MaintenanceTaskSystem):
    """修改版，能捕获并保存best_tasks"""
    
    def __init__(self, data_dir, use_lora_finetuned=False, 
                 lora_model_path="../LLM_GP_Project/checkpoints/contrastive_discriminator/best_model"):
        super().__init__(data_dir, use_lora_finetuned, lora_model_path)
        self.captured_best_tasks = None
    
    def run_simulation_capture_tasks(self, tasks=None, steps=100):
        """
        运行模拟并捕获best_tasks
        
        Args:
            tasks: 任务列表
            steps: 模拟步数
        
        Returns:
            模拟结果，包含best_tasks
        """
        try:
            env = self.create_environment(tasks)
            if env is None:
                return None
            
            logger = logging.getLogger(__name__)
            logger.info(f"开始模拟: {steps} 步")
            
            obs, state = env.reset()
            total_reward = 0
            best_reward = float('-inf')
            best_tasks = None
            
            reward_history = []
            cumulative_reward_history = []
            
            q_table = {}
            learning_rate = 0.1
            discount_factor = 0.9
            exploration_rate = 1.0
            max_exploration_rate = 1.0
            min_exploration_rate = 0.01
            exploration_decay_rate = 0.001
            
            for step in range(steps):
                actions = []
                assigned_time_slots = {}
                
                for agent_id in range(env.agent_num):
                    region_tasks = [t for t in env.tasks if t.get('region_id') == agent_id]
                    agent_actions = []
                    
                    for task in region_tasks:
                        other_tasks_times = []
                        for other_task in env.tasks:
                            if other_task.get('task_id') != task.get('task_id'):
                                assigned_time = other_task.get('assigned_time_idx')
                                assigned_duration = other_task.get('duration')
                                if assigned_time is not None and assigned_duration is not None:
                                    other_tasks_times.append((assigned_time, assigned_duration))
                        
                        task_state = (task.get('task_id'), task.get('priority'), task.get('region_id'), 
                                      tuple(sorted(other_tasks_times)))
                        transfer_options = task.get('transfer_options', [])
                        num_transfer_options = len(transfer_options)
                        priority = task.get('priority', 1)
                        original_start_time = task.get('start_time')
                        
                        if priority == 1:
                            if original_start_time:
                                import datetime
                                try:
                                    original_dt = datetime.datetime.strptime(original_start_time, "%Y-%m-%d %H:%M")
                                    start_date = datetime.datetime(2025, 5, 1)
                                    delta = original_dt - start_date
                                    original_time_slot = delta.days * 24 + original_dt.hour
                                    start = original_time_slot
                                except:
                                    start = __import__('random').randint(0, env.time_slots - 1)
                            else:
                                start = __import__('random').randint(0, env.time_slots - 1)
                        elif priority == 2:
                            if original_start_time:
                                import datetime
                                try:
                                    original_dt = datetime.datetime.strptime(original_start_time, "%Y-%m-%d %H:%M")
                                    start_date = datetime.datetime(2025, 5, 1)
                                    delta = original_dt - start_date
                                    day_slot = delta.days * 24
                                    start = day_slot + __import__('random').randint(0, 23)
                                except:
                                    start = __import__('random').randint(0, env.time_slots - 1)
                            else:
                                start = __import__('random').randint(0, env.time_slots - 1)
                        else:
                            start = __import__('random').randint(0, env.time_slots - 1)
                        
                        duration = task.get('duration_h', 4)
                        transfer = __import__('random').randint(0, max(0, num_transfer_options - 1))
                        
                        if __import__('random').uniform(0, 1) < exploration_rate:
                            max_attempts = 10
                            best_score = float('-inf')
                            best_action = None
                            
                            for _ in range(max_attempts):
                                if priority == 1:
                                    if original_start_time:
                                        import datetime
                                        try:
                                            original_dt = datetime.datetime.strptime(original_start_time, "%Y-%m-%d %H:%M")
                                            start_date = datetime.datetime(2025, 5, 1)
                                            delta = original_dt - start_date
                                            original_time_slot = delta.days * 24 + original_dt.hour
                                            current_start = original_time_slot
                                        except:
                                            current_start = __import__('random').randint(0, env.time_slots - 1)
                                    else:
                                        current_start = __import__('random').randint(0, env.time_slots - 1)
                                elif priority == 2:
                                    if original_start_time:
                                        import datetime
                                        try:
                                            original_dt = datetime.datetime.strptime(original_start_time, "%Y-%m-%d %H:%M")
                                            start_date = datetime.datetime(2025, 5, 1)
                                            delta = original_dt - start_date
                                            day_slot = delta.days * 24
                                            current_start = day_slot + __import__('random').randint(0, 23)
                                        except:
                                            current_start = __import__('random').randint(0, env.time_slots - 1)
                                    else:
                                        current_start = __import__('random').randint(0, env.time_slots - 1)
                                else:
                                    current_start = __import__('random').randint(0, env.time_slots - 1)
                                
                                current_duration = task.get('duration_h', 4)
                                current_transfer = __import__('random').randint(0, max(0, num_transfer_options - 1))
                                
                                has_conflict = False
                                for existing_start, existing_duration in assigned_time_slots.values():
                                    if current_start < existing_start + existing_duration and current_start + current_duration > existing_start:
                                        has_conflict = True
                                        break
                                
                                if not has_conflict:
                                    if self.llm_service:
                                        converged, voltage, combined_score = self.llm_service.predict_grid_state(
                                            task, current_start, current_transfer)
                                        score = combined_score
                                    else:
                                        score = 1.0
                                    
                                    if score > best_score:
                                        best_score = score
                                        best_action = (current_start, current_duration, current_transfer)
                            
                            if best_action:
                                start, duration, transfer = best_action
                            else:
                                if priority == 1 and original_start_time:
                                    import datetime
                                    try:
                                        original_dt = datetime.datetime.strptime(original_start_time, "%Y-%m-%d %H:%M")
                                        start_date = datetime.datetime(2025, 5, 1)
                                        delta = original_dt - start_date
                                        start = delta.days * 24 + original_dt.hour
                                    except:
                                        start = __import__('random').randint(0, env.time_slots - 1)
                                elif priority == 2 and original_start_time:
                                    import datetime
                                    try:
                                        original_dt = datetime.datetime.strptime(original_start_time, "%Y-%m-%d %H:%M")
                                        start_date = datetime.datetime(2025, 5, 1)
                                        delta = original_dt - start_date
                                        day_slot = delta.days * 24
                                        start = day_slot + __import__('random').randint(0, 23)
                                    except:
                                        start = __import__('random').randint(0, env.time_slots - 1)
                                else:
                                    start = __import__('random').randint(0, env.time_slots - 1)
                                duration = task.get('duration_h', 4)
                                transfer = __import__('random').randint(0, max(0, num_transfer_options - 1))
                        else:
                            if task_state not in q_table:
                                q_table[task_state] = {}
                            
                            best_action = None
                            best_q = float('-inf')
                            best_conflict_free_action = None
                            best_conflict_free_q = float('-inf')
                            
                            for _ in range(10):
                                if priority == 1:
                                    if original_start_time:
                                        import datetime
                                        try:
                                            original_dt = datetime.datetime.strptime(original_start_time, "%Y-%m-%d %H:%M")
                                            start_date = datetime.datetime(2025, 5, 1)
                                            delta = original_dt - start_date
                                            original_time_slot = delta.days * 24 + original_dt.hour
                                            current_start = original_time_slot
                                        except:
                                            current_start = __import__('random').randint(0, env.time_slots - 1)
                                    else:
                                        current_start = __import__('random').randint(0, env.time_slots - 1)
                                elif priority == 2:
                                    if original_start_time:
                                        import datetime
                                        try:
                                            original_dt = datetime.datetime.strptime(original_start_time, "%Y-%m-%d %H:%M")
                                            start_date = datetime.datetime(2025, 5, 1)
                                            delta = original_dt - start_date
                                            day_slot = delta.days * 24
                                            current_start = day_slot + __import__('random').randint(0, 23)
                                        except:
                                            current_start = __import__('random').randint(0, env.time_slots - 1)
                                    else:
                                        current_start = __import__('random').randint(0, env.time_slots - 1)
                                else:
                                    current_start = __import__('random').randint(0, env.time_slots - 1)
                                
                                current_duration = task.get('duration_h', 4)
                                current_transfer = __import__('random').randint(0, max(0, num_transfer_options - 1))
                                action_key = (current_start, current_duration, current_transfer)
                                
                                if action_key not in q_table[task_state]:
                                    q_table[task_state][action_key] = 0
                                
                                q_value = q_table[task_state][action_key]
                                
                                has_conflict = False
                                for existing_start, existing_duration in assigned_time_slots.values():
                                    if current_start < existing_start + existing_duration and current_start + current_duration > existing_start:
                                        has_conflict = True
                                        break
                                
                                if not has_conflict:
                                    if q_value > best_conflict_free_q:
                                        best_conflict_free_q = q_value
                                        best_conflict_free_action = (current_start, current_duration, current_transfer)
                                
                                if q_value > best_q:
                                    best_q = q_value
                                    best_action = (current_start, current_duration, current_transfer)
                            
                            if best_conflict_free_action:
                                start, duration, transfer = best_conflict_free_action
                            elif best_action:
                                start, duration, transfer = best_action
                            else:
                                if priority == 1 and original_start_time:
                                    import datetime
                                    try:
                                        original_dt = datetime.datetime.strptime(original_start_time, "%Y-%m-%d %H:%M")
                                        start_date = datetime.datetime(2025, 5, 1)
                                        delta = original_dt - start_date
                                        start = delta.days * 24 + original_dt.hour
                                    except:
                                        start = __import__('random').randint(0, env.time_slots - 1)
                                elif priority == 2 and original_start_time:
                                    import datetime
                                    try:
                                        original_dt = datetime.datetime.strptime(original_start_time, "%Y-%m-%d %H:%M")
                                        start_date = datetime.datetime(2025, 5, 1)
                                        delta = original_dt - start_date
                                        day_slot = delta.days * 24
                                        start = day_slot + __import__('random').randint(0, 23)
                                    except:
                                        start = __import__('random').randint(0, env.time_slots - 1)
                                else:
                                    start = __import__('random').randint(0, env.time_slots - 1)
                                duration = task.get('duration_h', 4)
                                transfer = __import__('random').randint(0, max(0, num_transfer_options - 1))
                        
                        assigned_time_slots[task.get('task_id')] = (start, duration)
                        agent_actions.append((start, duration, transfer))
                    actions.append(agent_actions)
                
                print(f"\r模拟步骤 {step+1}/{steps}...", end='', flush=True)
                
                try:
                    reward, done, info = env.step(actions)
                    total_reward += reward
                    
                    for agent_id in range(env.agent_num):
                        region_tasks = [t for t in env.tasks if t.get('region_id') == agent_id]
                        if len(region_tasks) > 0 and len(actions) > agent_id:
                            agent_actions = actions[agent_id]
                            for i, task in enumerate(region_tasks):
                                if i < len(agent_actions):
                                    start, duration, transfer = agent_actions[i]
                                    
                                    other_tasks_times = []
                                    for other_task in env.tasks:
                                        if other_task.get('task_id') != task.get('task_id'):
                                            assigned_time = other_task.get('assigned_time_idx')
                                            assigned_duration = other_task.get('duration')
                                            if assigned_time is not None and assigned_duration is not None:
                                                other_tasks_times.append((assigned_time, assigned_duration))
                                    
                                    task_state = (task.get('task_id'), task.get('priority'), task.get('region_id'), 
                                                  tuple(sorted(other_tasks_times)))
                                    action_key = (start, duration, transfer)
                                    
                                    if task_state not in q_table:
                                        q_table[task_state] = {}
                                    if action_key not in q_table[task_state]:
                                        q_table[task_state][action_key] = 0
                                    
                                    old_q = q_table[task_state][action_key]
                                    new_q = old_q + learning_rate * (reward - old_q)
                                    q_table[task_state][action_key] = new_q
                    
                    if reward > best_reward:
                        best_reward = reward
                        best_tasks = [dict(t) for t in env.tasks]
                    
                    reward_history.append(reward)
                    cumulative_reward_history.append(total_reward)
                    
                    exploration_rate = min_exploration_rate + \
                        (max_exploration_rate - min_exploration_rate) * \
                        __import__('numpy').exp(-exploration_decay_rate * step)
                    
                except Exception as e:
                    print(f"\n步骤 {step+1} 执行失败: {str(e)}")
                    logger.error(f"步骤 {step+1} 执行失败: {str(e)}")
                    continue
            
            print("\n")
            logger.info(f"模拟完成，总奖励: {total_reward}, 最佳奖励: {best_reward}")
            
            return {
                'total_reward': total_reward,
                'best_reward': best_reward,
                'steps': steps,
                'done': True,
                'reward_history': reward_history,
                'cumulative_reward_history': cumulative_reward_history,
                'best_tasks': best_tasks  # 这里包含完整的65个任务安排！
            }
        except Exception as e:
            logger.error(f"模拟运行失败: {str(e)}")
            print(f"模拟运行失败: {str(e)}")
            return None


def run_test_with_full_save(method='rl_only', num_steps=100):
    """运行测试并保存完整任务安排"""
    
    print(f"="*70)
    print(f"运行 {method} 方法测试（保存完整任务安排）")
    print(f"="*70)
    print()
    
    data_dir = os.path.dirname(os.path.abspath(__file__))
    
    print("初始化系统...")
    use_lora = (method == 'hybrid_lora')
    system = MaintenanceTaskSystemWithTaskSave(data_dir, use_lora_finetuned=use_lora)
    print("✅ 系统初始化成功")
    print()
    
    print("生成65个任务...")
    tasks = system.generate_tasks(
        n_nodes=15,
        n_lines=30,
        n_switches=20,
        start_date="2025-05-01",
        days_span=30
    )
    print(f"✅ 生成了 {len(tasks)} 个任务")
    print(f"  - 节点检修: {sum(1 for t in tasks if t['task_type'] == 'node')}")
    print(f"  - 线路检修: {sum(1 for t in tasks if t['task_type'] == 'line')}")
    print(f"  - 开关检修: {sum(1 for t in tasks if t['task_type'] == 'switch')}")
    print()
    
    print(f"开始运行 {num_steps} 步决策...")
    result = system.run_simulation_capture_tasks(tasks, steps=num_steps)
    
    if result:
        print(f"\n✅ 测试完成！")
        print(f"  总奖励: {result['total_reward']:.2f}")
        print(f"  平均奖励: {result['total_reward']/num_steps:.2f}")
        print(f"  最优奖励: {result['best_reward']:.2f}")
        
        # 保存完整结果
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = os.path.join(data_dir, 'evaluation_results')
        os.makedirs(output_dir, exist_ok=True)
        
        # 转换任务为可序列化格式
        def convert_task(t):
            return {k: (int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 
                     str(v) if isinstance(v, (list, dict, tuple)) else v) 
                   for k, v in t.items()}
        
        result_data = {
            'method': method,
            'timestamp': timestamp,
            'num_tasks': len(tasks),
            'num_steps': num_steps,
            'total_reward': float(result['total_reward']),
            'avg_reward': float(result['total_reward'] / num_steps),
            'best_reward': float(result['best_reward']),
            'reward_history': [float(r) for r in result['reward_history']],
            'cumulative_reward_history': [float(r) for r in result['cumulative_reward_history']],
            'best_tasks': [convert_task(t) for t in result['best_tasks']] if result['best_tasks'] else []
        }
        
        result_file = os.path.join(output_dir, f'{method}_full_results_{timestamp}.json')
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(result_data, f, ensure_ascii=False, indent=2)
        
        print(f"\n✅ 完整结果已保存至: {result_file}")
        return result_data, result_file
    
    return None, None


def main():
    print("="*70)
    print("        运行测试并保存完整65个任务安排")
    print("="*70)
    print()
    
    # 运行 RL 测试
    print("---")
    print("1. 运行 RL 方法测试...")
    print("---")
    rl_data, rl_file = run_test_with_full_save(method='rl_only', num_steps=100)
    
    # 运行 LoRA 测试
    print("\n---")
    print("2. 运行 LoRA 微调混合方法测试...")
    print("---")
    lora_data, lora_file = run_test_with_full_save(method='hybrid_lora', num_steps=100)
    
    # 生成对比报告
    if rl_data and lora_data:
        print("\n---")
        print("3. 生成对比报告...")
        print("---")
        output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'optimization_analysis')
        os.makedirs(output_dir, exist_ok=True)
        
        report_file = os.path.join(output_dir, '65个任务完整安排对比.md')
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("# 65个任务完整安排对比分析\n\n")
            f.write(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("## 📊 基本信息对比\n\n")
            f.write("| 项目 | RL 方法 | LoRA 方法 | 提升 |\n")
            f.write("|------|---------|----------|------|\n")
            f.write(f"| **总奖励** | {rl_data['total_reward']:.2f} | {lora_data['total_reward']:.2f} | **{((lora_data['total_reward']/rl_data['total_reward'])-1)*100:+.1f}%** |\n")
            f.write(f"| **平均奖励** | {rl_data['avg_reward']:.2f} | {lora_data['avg_reward']:.2f} | **{((lora_data['avg_reward']/rl_data['avg_reward'])-1)*100:+.1f}%** |\n")
            f.write(f"| **最优奖励** | {rl_data['best_reward']:.2f} | {lora_data['best_reward']:.2f} | **{((lora_data['best_reward']/rl_data['best_reward'])-1)*100:+.1f}%** |\n")
            f.write("\n")
            
            f.write("## 📋 RL 方法最优步65个任务安排\n\n")
            f.write(f"**最优奖励**: {rl_data['best_reward']:.2f}\n\n")
            f.write("| 序号 | 任务ID | 类型 | 设备编号 | 馈线 | 优先级 | 时长(h) | 开始时间 | 状态 |\n")
            f.write("|------|--------|------|---------|------|--------|---------|---------|------|\n")
            
            for i, task in enumerate(rl_data['best_tasks'], 1):
                f.write(f"| {i} | {task.get('task_id', 'N/A')} | {task.get('task_type', 'N/A')} | {task.get('node_id', task.get('line_id', task.get('switch_id', 'N/A')))} | Fdr{task.get('feeder_id', 'N/A')} | {task.get('priority', 'N/A')} | {task.get('duration_h', 'N/A')} | 槽{task.get('assigned_time_idx', 'N/A')} | {task.get('status', 'N/A')} |\n")
            
            f.write("\n")
            
            f.write("## 📋 LoRA 微调混合方法最优步65个任务安排\n\n")
            f.write(f"**最优奖励**: {lora_data['best_reward']:.2f}\n\n")
            f.write("| 序号 | 任务ID | 类型 | 设备编号 | 馈线 | 优先级 | 时长(h) | 开始时间 | 状态 |\n")
            f.write("|------|--------|------|---------|------|--------|---------|---------|------|\n")
            
            for i, task in enumerate(lora_data['best_tasks'], 1):
                f.write(f"| {i} | {task.get('task_id', 'N/A')} | {task.get('task_type', 'N/A')} | {task.get('node_id', task.get('line_id', task.get('switch_id', 'N/A')))} | Fdr{task.get('feeder_id', 'N/A')} | {task.get('priority', 'N/A')} | {task.get('duration_h', 'N/A')} | 槽{task.get('assigned_time_idx', 'N/A')} | {task.get('status', 'N/A')} |\n")
            
            f.write("\n---\n\n**报告完成**\n")
        
        print(f"✅ 对比报告已保存至: {report_file}")
        
        comparison_file = os.path.join(output_dir, '65个任务完整安排对比.json')
        comparison_data = {'rl': rl_data, 'lora': lora_data}
        with open(comparison_file, 'w', encoding='utf-8') as f:
            json.dump(comparison_data, f, ensure_ascii=False, indent=2)
        print(f"✅ 对比数据已保存至: {comparison_file}")
    
    print("\n" + "="*70)
    print("🎉 所有测试完成！")
    print("="*70)


if __name__ == "__main__":
    main()
