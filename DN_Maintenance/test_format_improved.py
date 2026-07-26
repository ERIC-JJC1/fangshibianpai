
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
仅测试format_for_llm函数的改进
使用模拟数据验证中文Prompt和负荷曲线信息
"""

import json
import numpy as np

def format_for_llm_improved(sample):
    """改进后的format_for_llm函数"""
    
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
        'sample_id': sample.get('scenario_id', 'test_sample'),
        'reward': sample.get('reward', 0)
    }

def create_mock_sample():
    """创建模拟样本数据"""
    return {
        'scenario_id': 'test_sample_20260320',
        'reward': 5.8,
        'tasks': [
            {
                'task_id': 1,
                'task_type': 'node',
                'feeder_id': 1,
                'priority': 1,
                'duration_h': 4,
                'region_id': 0
            },
            {
                'task_id': 2,
                'task_type': 'line',
                'feeder_id': 2,
                'priority': 2,
                'duration_h': 6,
                'region_id': 1
            },
            {
                'task_id': 3,
                'task_type': 'switch',
                'feeder_id': 3,
                'priority': 3,
                'duration_h': 8,
                'region_id': 2
            }
        ],
        'load_data': {
            'p_active_profiles': [np.random.rand(24) * 100 for _ in range(4)],
            'pv_output': [np.random.rand(24) * 50 for _ in range(4)]
        },
        'optimal_actions': [
            [(2, 4, 0)],
            [(5, 6, 1)],
            [(8, 8, 0)]
        ]
    }

def main():
    print("=" * 80)
    print("测试改进后的format_for_llm函数")
    print("=" * 80)
    
    mock_sample = create_mock_sample()
    
    print("\n[1/2] 调用改进后的格式化函数...")
    llm_sample = format_for_llm_improved(mock_sample)
    
    print("\n" + "=" * 80)
    print("生成的结果:")
    print("=" * 80)
    
    print("\n【Prompt内容】:")
    print("-" * 80)
    print(llm_sample['prompt'])
    print("-" * 80)
    
    print("\n【样本元数据】:")
    print(f"  Sample ID: {llm_sample['sample_id']}")
    print(f"  Reward: {llm_sample['reward']:.4f}")
    print(f"  Prompt长度: {len(llm_sample['prompt'])} 字符")
    print(f"  Completion长度: {len(llm_sample['completion'])} 字符")
    
    chinese_chars = sum(1 for c in llm_sample['prompt'] if '\u4e00' <= c <= '\u9fff')
    print(f"  中文字符数: {chinese_chars}")
    
    checks = [
        ('Prompt已改为中文', chinese_chars > 0),
        ('包含负荷曲线信息', '负荷曲线' in llm_sample['prompt']),
        ('优先级显示为中文', '高' in llm_sample['prompt'] or '中' in llm_sample['prompt'] or '低' in llm_sample['prompt']),
        ('包含负荷峰值', '峰值' in llm_sample['prompt']),
        ('包含负荷谷值', '谷值' in llm_sample['prompt']),
        ('包含新能源出力', '新能源' in llm_sample['prompt'])
    ]
    
    print("\n【检查项】:")
    all_passed = True
    for check_name, passed in checks:
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"  {check_name}: {status}")
        if not passed:
            all_passed = False
    
    print("\n" + "=" * 80)
    if all_passed:
        print("✅ 所有检查项通过！改进成功！")
    else:
        print("⚠️  部分检查项失败")
    print("=" * 80)

if __name__ == '__main__':
    main()

