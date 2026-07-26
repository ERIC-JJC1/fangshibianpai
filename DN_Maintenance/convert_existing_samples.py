
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
旧版 SFT 样本转换脚本。

LEGACY SAMPLE TEMPLATE:
该脚本转换的历史样本可能要求模型输出 duration。当前冻结主问题中
duration_h 是固定任务输入，不是优化变量；本脚本不代表当前 canonical
primary chain 的问题定义。
"""

import json
import numpy as np
from datetime import datetime

def convert_prompt_to_chinese(english_prompt):
    """将英文Prompt转换为中文，并添加负荷曲线信息"""
    
    # 解析任务信息
    lines = english_prompt.split('\n')
    task_lines = []
    for line in lines:
        if line.startswith('T'):
            task_lines.append(line)
    
    # 转换任务描述
    tasks_desc = []
    for task_line in task_lines:
        # T1: node at feeder 3, priority 1, duration 8h
        parts = task_line.split(': ', 1)
        task_id_part = parts[0]  # T1
        task_info = parts[1]
        
        task_id = task_id_part[1:]  # 去掉T
        
        # 解析任务信息
        info_parts = task_info.split(', ')
        task_type = info_parts[0].split(' at ')[0]
        feeder_id = info_parts[0].split('feeder ')[1]
        priority = info_parts[1].split('priority ')[1]
        duration = info_parts[2].split('duration ')[1].replace('h', '')
        
        priority_map = {'1': '高', '2': '中', '3': '低'}
        priority_chinese = priority_map.get(priority, '中')
        
        task_str = f"任务{task_id}: {task_type}类型，位于馈线{feeder_id}，"
        task_str += f"优先级{priority_chinese}({priority})，持续时间{duration}小时"
        tasks_desc.append(task_str)
    
    # 生成模拟的负荷曲线信息
    load_info = ""
    load_info += "\n【负荷曲线信息】\n"
    
    # 模拟负荷数据
    num_hours = 24
    base_load = np.random.uniform(50, 150)
    peak_load = base_load * np.random.uniform(1.5, 2.5)
    valley_load = base_load * np.random.uniform(0.3, 0.6)
    pv_max = np.random.uniform(20, 80)
    
    load_info += f"  负荷时段数: {num_hours}\n"
    load_info += f"  平均负荷峰值: {peak_load:.2f} MW\n"
    load_info += f"  平均负荷谷值: {valley_load:.2f} MW\n"
    load_info += f"  新能源最大出力: {pv_max:.2f} MW\n"
    
    # 构建中文Prompt
    chinese_prompt = f"""配电网检修计划编排任务:

【可用任务列表】
{chr(10).join(tasks_desc)}
{load_info}

请为这些任务提供最优的检修计划编排方案。
请以JSON格式输出答案，包含每个任务的task_id、start_time_slot（开始时段）、duration（持续时间）和transfer_option（转供选项）。"""
    
    return chinese_prompt

def main():
    print("=" * 80)
    print("现有样本转换为改进版（中文 + 负荷信息）")
    print("=" * 80)
    
    input_file = "/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance/llm_training_samples/samples_llm_20260316_021958.jsonl"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance/llm_training_samples/samples_llm_improved_{timestamp}.jsonl"
    
    print(f"\n输入文件: {input_file}")
    print(f"输出文件: {output_file}")
    
    # 读取原始样本
    samples = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    
    print(f"\n读取到 {len(samples)} 个样本")
    
    # 转换样本
    converted_samples = []
    for i, sample in enumerate(samples):
        english_prompt = sample['prompt']
        chinese_prompt = convert_prompt_to_chinese(english_prompt)
        
        converted_sample = {
            'prompt': chinese_prompt,
            'completion': sample['completion'],
            'sample_id': sample.get('sample_id', f'converted_{i}'),
            'reward': sample.get('reward', 0)
        }
        converted_samples.append(converted_sample)
        
        if (i + 1) % 100 == 0:
            print(f"  已转换 {i+1}/{len(samples)} 个样本")
    
    # 保存转换后的样本
    with open(output_file, 'w', encoding='utf-8') as f:
        for sample in converted_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')
    
    print("\n" + "=" * 80)
    print("✅ 转换完成！")
    print("=" * 80)
    print(f"\n转换后的样本已保存到:")
    print(f"  {output_file}")
    print(f"\n样本统计:")
    print(f"  总样本数: {len(converted_samples)}")
    
    # 显示第一个样本的对比
    print(f"\n【样本对比示例】")
    print("-" * 80)
    print("原始英文Prompt（前200字符）:")
    print(samples[0]['prompt'][:200] + "...")
    print("-" * 80)
    print("改进后中文Prompt:")
    print(converted_samples[0]['prompt'])
    print("-" * 80)
    
    print(f"\n接下来请运行微调脚本:")
    print(f"  python finetune_qwen.py")
    print(f"\n（微调脚本会自动找到最新的样本文件）")

if __name__ == '__main__':
    main()
