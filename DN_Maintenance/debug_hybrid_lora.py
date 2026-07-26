
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
调试版本：详细分析LoRA微调混合方法的每一步
"""

import os
import sys
import logging
import json
import csv
from datetime import datetime
from collections import defaultdict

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

from main_application import MaintenanceTaskSystem, LLMForecastService

# 配置调试日志
debug_log_file = 'debug_hybrid_lora.log'
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(debug_log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 全局调试统计
debug_stats = defaultdict(int)
llm_predictions = []

class DebugLLMForecastService(LLMForecastService):
    """调试版本的LLM预测服务，记录每一次预测"""
    
    def predict_grid_state(self, task, time_slot, transfer_option):
        """重写预测方法，记录详细信息"""
        global llm_predictions
        
        step_num = debug_stats.get('current_step', 0)
        task_id = task.get('task_id', 'unknown')
        
        logger.debug(f"[Step {step_num}] LLM预测 - 任务ID: {task_id}, 时间槽: {time_slot}, 转供方案: {transfer_option}")
        
        # 调用原始方法
        result = super().predict_grid_state(task, time_slot, transfer_option)
        converged, voltage, score = result
        
        # 记录预测结果
        prediction_record = {
            'step': step_num,
            'task_id': task_id,
            'time_slot': time_slot,
            'transfer_option': transfer_option,
            'converged': converged,
            'voltage': voltage,
            'score': score,
            'use_lora': self.use_lora_finetuned
        }
        llm_predictions.append(prediction_record)
        
        debug_stats['llm_predictions'] += 1
        if converged:
            debug_stats['llm_converged'] += 1
        else:
            debug_stats['llm_not_converged'] += 1
        
        logger.debug(f"[Step {step_num}] LLM预测结果 - 收敛: {converged}, 电压: {voltage:.3f}, 评分: {score:.3f}")
        
        return result

class DebugMaintenanceTaskSystem(MaintenanceTaskSystem):
    """调试版本的任务系统，记录关键决策过程"""
    
    def __init__(self, data_dir, use_lora_finetuned=False, lora_model_path="../LLM_GP_Project/checkpoints/contrastive_discriminator/best_model"):
        super().__init__(data_dir, use_lora_finetuned, lora_model_path)
        # 替换为调试版本的LLM服务
        if self.llm_service:
            self.llm_service = DebugLLMForecastService(
                use_lora_finetuned=use_lora_finetuned,
                lora_model_path=lora_model_path
            )
    
    def run_simulation(self, tasks=None, steps=100):
        """重写模拟方法，记录详细调试信息"""
        global debug_stats
        
        try:
            env = self.create_environment(tasks)
            if env is None:
                return None
            
            logger.info(f"开始调试模拟: {steps} 步")
            obs, state = env.reset()
            total_reward = 0
            best_reward = float('-inf')
            best_tasks = None
            
            # 记录奖励变化
            reward_history = []
            cumulative_reward_history = []
            
            # 初始化Q-table
            q_table = {}
            learning_rate = 0.1
            discount_factor = 0.9
            exploration_rate = 1.0
            max_exploration_rate = 1.0
            min_exploration_rate = 0.01
            exploration_decay_rate = 0.001
            
            # 打开CSV文件记录详细数据
            csv_file = open('debug_detailed_records.csv', 'w', newline='', encoding='utf-8-sig')
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow([
                'step', 'reward', 'cumulative_reward', 
                'num_llm_predictions', 'llm_converged_count', 'llm_not_converged_count',
                'exploration_rate'
            ])
            
            for step in range(steps):
                debug_stats['current_step'] = step + 1
                logger.info(f"\n{'='*60}")
                logger.info(f"调试步骤 {step+1}/{steps}")
                logger.info(f"{'='*60}")
                
                # 生成动作
                actions = []
                assigned_time_slots = {}
                
                # 记录候选方案统计
                candidate_stats = {
                    'total_candidates': 0,
                    'selected_by_llm': 0,
                    'selected_randomly': 0
                }
                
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
                        
                        task_state = (task.get('task_id'), task.get('priority'), task.get('region_id'), tuple(sorted(other_tasks_times)))
                        transfer_options = task.get('transfer_options', [])
                        num_transfer_options = len(transfer_options)
                        priority = task.get('priority', 1)
                        original_start_time = task.get('start_time')
                        
                        # 探索与利用
                        if random.uniform(0, 1) < exploration_rate:
                            debug_stats['exploration_actions'] += 1
                            candidate_stats['selected_randomly'] += 1
                            
                            max_attempts = 10
                            best_score = float('-inf')
                            best_action = None
                            
                            # 生成多个候选方案并让LLM评分
                            candidates = []
                            for attempt in range(max_attempts):
                                if priority == 1 and original_start_time:
                                    try:
                                        original_dt = datetime.strptime(original_start_time, "%Y-%m-%d %H:%M")
                                        start_date = datetime(2025, 5, 1)
                                        delta = original_dt - start_date
                                        current_start = delta.days * 24 + original_dt.hour
                                    except ValueError:
                                        current_start = random.randint(0, env.time_slots - 1)
                                else:
                                    current_start = random.randint(0, env.time_slots - 1)
                                
                                duration = task.get('duration_h', 4)
                                transfer = random.randint(0, max(0, num_transfer_options - 1))
                                
                                has_conflict = False
                                for other_start, other_duration in other_tasks_times:
                                    if current_start < other_start + other_duration and current_start + duration > other_start:
                                        has_conflict = True
                                        break
                                for existing_start, existing_duration in assigned_time_slots.values():
                                    if current_start < existing_start + existing_duration and current_start + duration > existing_start:
                                        has_conflict = True
                                        break
                                
                                if not has_conflict:
                                    candidate_stats['total_candidates'] += 1
                                    if self.llm_service:
                                        converged, voltage, combined_score = self.llm_service.predict_grid_state(task, current_start, transfer)
                                        score = combined_score
                                        candidates.append((score, current_start, duration, transfer, converged, voltage))
                                    else:
                                        score = 1.0
                                        candidates.append((score, current_start, duration, transfer, True, 0.95))
                            
                            # 选择LLM评分最高的候选
                            if candidates:
                                candidate_stats['selected_by_llm'] += 1
                                candidates.sort(reverse=True, key=lambda x: x[0])
                                best_score, start, duration, transfer, converged, voltage = candidates[0]
                                logger.debug(f"[Step {step+1}] 从 {len(candidates)} 个候选中选择 - 评分: {best_score:.3f}, 收敛: {converged}")
                                
                                # 记录所有候选的评分
                                for i, (c_score, c_start, c_dur, c_trans, c_conv, c_volt) in enumerate(candidates[:5]):
                                    logger.debug(f"  候选{i+1}: 评分={c_score:.3f}, 收敛={c_conv}, 电压={c_volt:.3f}")
                            else:
                                start = random.randint(0, env.time_slots - 1)
                                duration = task.get('duration_h', 4)
                                transfer = random.randint(0, max(0, num_transfer_options - 1))
                        else:
                            debug_stats['exploitation_actions'] += 1
                            candidate_stats['selected_randomly'] += 1
                            
                            if task_state not in q_table:
                                q_table[task_state] = {}
                            
                            best_action = None
                            best_q = float('-inf')
                            best_conflict_free_action = None
                            best_conflict_free_q = float('-inf')
                            
                            for _ in range(10):
                                if priority == 1 and original_start_time:
                                    try:
                                        original_dt = datetime.strptime(original_start_time, "%Y-%m-%d %H:%M")
                                        start_date = datetime(2025, 5, 1)
                                        delta = original_dt - start_date
                                        current_start = delta.days * 24 + original_dt.hour
                                    except ValueError:
                                        current_start = random.randint(0, env.time_slots - 1)
                                else:
                                    current_start = random.randint(0, env.time_slots - 1)
                                
                                duration = task.get('duration_h', 4)
                                transfer = random.randint(0, max(0, num_transfer_options - 1))
                                action_key = (current_start, duration, transfer)
                                
                                if action_key not in q_table[task_state]:
                                    q_table[task_state][action_key] = 0
                                
                                q_value = q_table[task_state][action_key]
                                
                                has_conflict = False
                                for other_start, other_duration in other_tasks_times:
                                    if current_start < other_start + other_duration and current_start + duration > other_start:
                                        has_conflict = True
                                        break
                                for existing_start, existing_duration in assigned_time_slots.values():
                                    if current_start < existing_start + existing_duration and current_start + duration > existing_start:
                                        has_conflict = True
                                        break
                                
                                if self.llm_service and not has_conflict:
                                    converged, voltage, combined_score = self.llm_service.predict_grid_state(task, current_start, transfer)
                                    if converged:
                                        q_value += combined_score * 0.1
                                    else:
                                        q_value -= 1.0
                                
                                if q_value > best_q:
                                    best_q = q_value
                                    best_action = (current_start, duration, transfer)
                                
                                if not has_conflict and q_value > best_conflict_free_q:
                                    best_conflict_free_q = q_value
                                    best_conflict_free_action = (current_start, duration, transfer)
                            
                            if best_conflict_free_action:
                                start, duration, transfer = best_conflict_free_action
                            elif best_action:
                                start, duration, transfer = best_action
                            else:
                                start = random.randint(0, env.time_slots - 1)
                                duration = task.get('duration_h', 4)
                                transfer = random.randint(0, max(0, num_transfer_options - 1))
                        
                        assigned_time_slots[task.get('task_id')] = (start, duration)
                        agent_actions.append((start, duration, transfer))
                    actions.append(agent_actions)
                
                logger.info(f"步骤 {step+1} - 候选统计: 总候选={candidate_stats['total_candidates']}, LLM选择={candidate_stats['selected_by_llm']}, 随机选择={candidate_stats['selected_randomly']}")
                
                try:
                    reward, done, info = env.step(actions)
                    total_reward += reward
                    
                    # 更新Q-table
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
                                    
                                    task_state = (task.get('task_id'), task.get('priority'), task.get('region_id'), tuple(sorted(other_tasks_times)))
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
                        logger.info(f"🎉 发现更好的方案！奖励: {reward:.2f}")
                    
                    reward_history.append(reward)
                    cumulative_reward_history.append(total_reward)
                    
                    # 记录到CSV
                    csv_writer.writerow([
                        step + 1, reward, total_reward,
                        debug_stats.get('llm_predictions', 0),
                        debug_stats.get('llm_converged', 0),
                        debug_stats.get('llm_not_converged', 0),
                        exploration_rate
                    ])
                    csv_file.flush()
                    
                    logger.info(f"步骤 {step+1} 完成 - 奖励: {reward:.2f}, 累计: {total_reward:.2f}, 探索率: {exploration_rate:.4f}")
                    
                    exploration_rate = min_exploration_rate + \
                        (max_exploration_rate - min_exploration_rate) * \
                        np.exp(-exploration_decay_rate * step)
                    
                except Exception as e:
                    logger.error(f"步骤 {step+1} 执行失败: {str(e)}")
                    import traceback
                    traceback.print_exc()
                    continue
            
            csv_file.close()
            
            # 生成检修任务清单
            logger.info("\n生成检修任务清单...")
            self._generate_maintenance_plan(best_tasks)
            
            # 保存LLM预测记录
            predictions_file = 'debug_llm_predictions.json'
            with open(predictions_file, 'w', encoding='utf-8') as f:
                json.dump(llm_predictions, f, ensure_ascii=False, indent=2)
            logger.info(f"LLM预测记录已保存至: {predictions_file}")
            
            # 打印调试统计
            logger.info("\n" + "="*60)
            logger.info("调试统计汇总")
            logger.info("="*60)
            for key, value in debug_stats.items():
                logger.info(f"{key}: {value}")
            
            # 保存结果
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'evaluation_results')
            os.makedirs(results_dir, exist_ok=True)
            
            result_data = {
                'method': 'hybrid (RL + LoRA LLM) - DEBUG',
                'timestamp': timestamp,
                'total_reward': float(total_reward),
                'best_reward': float(best_reward),
                'avg_reward': float(total_reward / steps),
                'steps': steps,
                'reward_history': [float(r) for r in reward_history],
                'cumulative_reward_history': [float(r) for r in cumulative_reward_history],
                'debug_stats': dict(debug_stats)
            }
            
            output_file = os.path.join(results_dir, f'hybrid_lora_debug_{timestamp}.json')
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(result_data, f, ensure_ascii=False, indent=2)
            
            logger.info(f"\n结果已保存至: {output_file}")
            logger.info(f"调试日志已保存至: {debug_log_file}")
            logger.info(f"详细记录已保存至: debug_detailed_records.csv")
            
            return result_data
            
        except Exception as e:
            logger.error(f"模拟运行失败: {str(e)}")
            import traceback
            traceback.print_exc()
            return None

import random
import numpy as np

def main():
    """主函数"""
    print("=" * 80)
    print("调试版本：LoRA微调混合方法详细分析")
    print("=" * 80)
    
    try:
        data_dir = os.path.dirname(os.path.abspath(__file__))
        lora_model_path = os.path.join(data_dir, '..', 'LLM_GP_Project', 'checkpoints', 'contrastive_discriminator', 'best_model')
        
        print("\n[1/3] 初始化调试系统...")
        system = DebugMaintenanceTaskSystem(
            data_dir,
            use_lora_finetuned=True,
            lora_model_path=lora_model_path
        )
        print("✅ 调试系统初始化成功")
        
        print("\n[2/3] 生成任务...")
        tasks = system.generate_tasks(
            n_nodes=15,
            n_lines=30,
            n_switches=20,
            start_date="2025-05-01",
            days_span=30
        )
        print(f"✅ 生成了 {len(tasks)} 个任务")
        
        print("\n[3/3] 运行10步调试模拟（快速测试）...")
        result = system.run_simulation(tasks, steps=10)
        
        if result:
            print("\n" + "=" * 80)
            print("🎉 调试模拟完成!")
            print("=" * 80)
            print(f"总奖励: {result['total_reward']:.2f}")
            print(f"最佳奖励: {result['best_reward']:.2f}")
            print(f"平均奖励: {result['avg_reward']:.2f}")
            
            print("\n调试统计:")
            for key, value in result['debug_stats'].items():
                print(f"  {key}: {value}")
        
    except Exception as e:
        print(f"\n❌ 调试失败: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
