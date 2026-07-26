#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
运行测试并保存完整任务安排
"""

import os
import sys
import json
import numpy as np
from datetime import datetime

# 设置环境
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 导入我们的系统
from main_application import MaintenanceTaskSystem


def run_test_with_full_save(method='rl_only', num_steps=100):
    """
    运行测试并保存完整的任务安排
    
    Args:
        method: 'rl_only' 或 'hybrid_lora'
        num_steps: 决策步数
    """
    
    print(f"="*70)
    print(f"运行 {method} 方法测试（保存完整任务安排）")
    print(f"="*70)
    print()
    
    # 初始化系统
    print("初始化系统...")
    use_lora = (method == 'hybrid_lora')
    
    system = MaintenanceTaskSystem(
        network_file='yantian_402_net_fixed.json',
        load_file='yantian_402_loads.json',
        feeder_file='yantian_402_feeders.json',
        switch_map_file='yantian_402_inter_feeder_switch_map.json',
        task_library_file='task_library.json',
        use_lora_finetuned=use_lora
    )
    
    # 生成任务
    print("生成65个任务...")
    tasks = system.generate_tasks(
        n_nodes=15,
        n_lines=30,
        n_switches=20,
        start_date="2025-05-01",
        days_span=30
    )
    
    print(f"生成了 {len(tasks)} 个任务！")
    print(f"  - 节点检修: {sum(1 for t in tasks if t['task_type'] == 'node')}")
    print(f"  - 线路检修: {sum(1 for t in tasks if t['task_type'] == 'line')}")
    print(f"  - 开关检修: {sum(1 for t in tasks if t['task_type'] == 'switch')}")
    print()
    
    # 运行测试
    print(f"开始运行 {num_steps} 步决策...")
    print(f"  方法: {method}")
    print(f"  步骤: {num_steps}")
    print()
    
    reward_history = []
    cumulative_rewards = []
    step_task_changes = []  # 记录每一步修改的任务
    total_cumulative = 0.0
    
    # 找到最优步
    best_reward = -float('inf')
    best_step = -1
    best_tasks_snapshot = None
    
    for step in range(num_steps):
        print(f"\r第 {step+1}/{num_steps} 步...", end='', flush=True)
        
        # 执行一步决策
        reward = system.step()
        
        # 记录奖励
        reward_history.append(reward)
        total_cumulative += reward
        cumulative_rewards.append(total_cumulative)
        
        # 记录这一步修改了哪些任务
        changed_tasks = []
        for task in tasks:
            if task.get('status') == 'assigned':
                changed_tasks.append({
                    'task_id': task['task_id'],
                    'assigned_time_idx': task.get('assigned_time_idx'),
                    'duration': task.get('duration'),
                    'transfer_idx': task.get('transfer_idx')
                })
        step_task_changes.append(changed_tasks)
        
        # 检查是否是最优步
        if reward > best_reward:
            best_reward = reward
            best_step = step + 1
            
            # 保存当前所有任务的完整安排
            best_tasks_snapshot = []
            for task in tasks:
                task_info = {
                    'task_id': task['task_id'],
                    'task_type': task['task_type'],
                    'element_id': task['element_id'],
                    'feeder_id': task['feeder_id'],
                    'priority': task['priority'],
                    'duration_h': task['duration_h'],
                    'description': task['description'],
                    'status': task.get('status', 'unassigned'),
                    'assigned_time_idx': task.get('assigned_time_idx'),
                    'duration': task.get('duration'),
                    'transfer_idx': task.get('transfer_idx'),
                    'transfer_option': task.get('transfer_option', ''),
                    'transfer_switch_id': task.get('transfer_switch_id')
                }
                best_tasks_snapshot.append(task_info)
    
    print("\n")
    print(f"测试完成！")
    print(f"  总奖励: {total_cumulative:.2f}")
    print(f"  平均奖励: {total_cumulative/num_steps:.2f}")
    print(f"  最优奖励: {best_reward:.2f}（第 {best_step} 步）")
    print()
    
    # 保存完整结果（包括任务安排）
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    result_data = {
        'method': method,
        'timestamp': timestamp,
        'num_tasks': len(tasks),
        'num_steps': num_steps,
        'total_reward': float(total_cumulative),
        'avg_reward': float(total_cumulative / num_steps),
        'best_reward': float(best_reward),
        'best_step': best_step,
        'reward_history': [float(r) for r in reward_history],
        'cumulative_reward_history': [float(r) for r in cumulative_rewards],
        'best_tasks_snapshot': best_tasks_snapshot,  # 最优步的所有任务安排
        'step_task_changes': step_task_changes  # 每一步的任务变化
    }
    
    # 保存结果
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'evaluation_results')
    os.makedirs(output_dir, exist_ok=True)
    
    result_file = os.path.join(output_dir, f'{method}_full_results_{timestamp}.json')
    with open(result_file, 'w', encoding='utf-8') as f:
        json.dump(result_data, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 完整结果已保存至: {result_file}")
    
    return result_data, result_file


def analyze_and_compare_results(rl_result_file, lora_result_file):
    """分析和对比两个结果"""
    
    print(f"\n{'='*70}")
    print("分析和对比结果")
    print(f"{'='*70}")
    
    # 加载结果
    with open(rl_result_file, 'r', encoding='utf-8') as f:
        rl_data = json.load(f)
    
    with open(lora_result_file, 'r', encoding='utf-8') as f:
        lora_data = json.load(f)
    
    # 生成对比报告
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'optimization_analysis')
    os.makedirs(output_dir, exist_ok=True)
    
    report_file = os.path.join(output_dir, '65个任务完整安排对比.md')
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(f"# 65个任务完整安排对比分析\n\n")
        f.write(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # 基本信息对比
        f.write("## 📊 基本信息对比\n\n")
        f.write("| 项目 | RL 方法 | LoRA 方法 | 提升 |\n")
        f.write("|------|---------|----------|------|\n")
        f.write(f"| **总奖励** | {rl_data['total_reward']:.2f} | {lora_data['total_reward']:.2f} | **{((lora_data['total_reward']/rl_data['total_reward'])-1)*100:+.1f}%** |\n")
        f.write(f"| **平均奖励** | {rl_data['avg_reward']:.2f} | {lora_data['avg_reward']:.2f} | **{((lora_data['avg_reward']/rl_data['avg_reward'])-1)*100:+.1f}%** |\n")
        f.write(f"| **最优奖励** | {rl_data['best_reward']:.2f}（第 {rl_data['best_step']} 步） | {lora_data['best_reward']:.2f}（第 {lora_data['best_step']} 步） | **{((lora_data['best_reward']/rl_data['best_reward'])-1)*100:+.1f}%** |\n")
        f.write("\n")
        
        # RL 方法任务安排
        f.write("## 📋 RL 方法最优步任务安排（第 " + str(rl_data['best_step']) + " 步）\n\n")
        f.write(f"**最优奖励**: {rl_data['best_reward']:.2f}\n\n")
        f.write("| 序号 | 任务ID | 类型 | 设备编号 | 馈线 | 优先级 | 时长(h) | 开始时间 | 转供方案 | 状态 |\n")
        f.write("|------|--------|------|---------|------|--------|---------|---------|---------|------|\n")
        
        for i, task in enumerate(rl_data['best_tasks_snapshot'], 1):
            f.write(f"| {i} | {task['task_id']} | {task['task_type']} | {task['element_id']} | Fdr{task['feeder_id']} | {task['priority']} | {task['duration_h']} | 槽{task.get('assigned_time_idx', 'N/A')} | {task.get('transfer_option', 'N/A')} | {task['status']} |\n")
        
        f.write("\n")
        
        # LoRA 方法任务安排
        f.write("## 📋 LoRA 微调混合方法最优步任务安排（第 " + str(lora_data['best_step']) + " 步）\n\n")
        f.write(f"**最优奖励**: {lora_data['best_reward']:.2f}\n\n")
        f.write("| 序号 | 任务ID | 类型 | 设备编号 | 馈线 | 优先级 | 时长(h) | 开始时间 | 转供方案 | 状态 |\n")
        f.write("|------|--------|------|---------|------|--------|---------|---------|---------|------|\n")
        
        for i, task in enumerate(lora_data['best_tasks_snapshot'], 1):
            f.write(f"| {i} | {task['task_id']} | {task['task_type']} | {task['element_id']} | Fdr{task['feeder_id']} | {task['priority']} | {task['duration_h']} | 槽{task.get('assigned_time_idx', 'N/A')} | {task.get('transfer_option', 'N/A')} | {task['status']} |\n")
        
        f.write("\n")
        
        # 统计对比
        f.write("## 📈 统计对比\n\n")
        
        # RL 统计
        rl_assigned = sum(1 for t in rl_data['best_tasks_snapshot'] if t['status'] == 'assigned')
        rl_p1 = sum(1 for t in rl_data['best_tasks_snapshot'] if t['priority'] == 1 and t['status'] == 'assigned')
        rl_p2 = sum(1 for t in rl_data['best_tasks_snapshot'] if t['priority'] == 2 and t['status'] == 'assigned')
        rl_p3 = sum(1 for t in rl_data['best_tasks_snapshot'] if t['priority'] == 3 and t['status'] == 'assigned')
        
        # LoRA 统计
        lora_assigned = sum(1 for t in lora_data['best_tasks_snapshot'] if t['status'] == 'assigned')
        lora_p1 = sum(1 for t in lora_data['best_tasks_snapshot'] if t['priority'] == 1 and t['status'] == 'assigned')
        lora_p2 = sum(1 for t in lora_data['best_tasks_snapshot'] if t['priority'] == 2 and t['status'] == 'assigned')
        lora_p3 = sum(1 for t in lora_data['best_tasks_snapshot'] if t['priority'] == 3 and t['status'] == 'assigned')
        
        f.write("| 统计项 | RL 方法 | LoRA 方法 | 差异 |\n")
        f.write("|--------|---------|----------|------|\n")
        f.write(f"| 已安排任务数 | {rl_assigned} | {lora_assigned} | {lora_assigned-rl_assigned:+d} |\n")
        f.write(f"| 优先级1任务 | {rl_p1} | {lora_p1} | {lora_p1-rl_p1:+d} |\n")
        f.write(f"| 优先级2任务 | {rl_p2} | {lora_p2} | {lora_p2-rl_p2:+d} |\n")
        f.write(f"| 优先级3任务 | {rl_p3} | {lora_p3} | {lora_p3-rl_p3:+d} |\n")
        f.write("\n")
        
        f.write("---\n\n**报告完成**\n")
    
    print(f"\n✅ 对比分析报告已保存至: {report_file}")
    
    # 也保存对比数据为 JSON
    comparison_file = os.path.join(output_dir, '65个任务完整安排对比.json')
    comparison_data = {
        'rl': rl_data,
        'lora': lora_data
    }
    with open(comparison_file, 'w', encoding='utf-8') as f:
        json.dump(comparison_data, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 对比数据已保存至: {comparison_file}")
    
    return report_file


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
    
    # 分析和对比
    print("\n---")
    print("3. 分析和对比结果...")
    print("---")
    report_file = analyze_and_compare_results(rl_file, lora_file)
    
    print("\n" + "="*70)
    print("🎉 所有测试和分析完成！")
    print("="*70)
    print(f"\n生成的文件:")
    print(f"  📄 RL 完整结果: evaluation_results/{os.path.basename(rl_file)}")
    print(f"  📄 LoRA 完整结果: evaluation_results/{os.path.basename(lora_file)}")
    print(f"  📊 对比报告: optimization_analysis/65个任务完整安排对比.md")
    print(f"  📊 对比数据: optimization_analysis/65个任务完整安排对比.json")
    print("\n包含内容:")
    print(f"  ✓ 完整的 65 个任务安排")
    print(f"  ✓ 每一步的决策记录")
    print(f"  ✓ 最优步的完整任务快照")
    print(f"  ✓ 详细统计对比")
    print("="*70)


if __name__ == "__main__":
    main()
