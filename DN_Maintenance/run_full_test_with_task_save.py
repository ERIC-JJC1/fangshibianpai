#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
一次性运行RL和LoRA方法测试，保存完整任务安排并生成对比报告
"""

import os
import sys
import json
from datetime import datetime

# 设置环境
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 导入测试模块
from test_comparison_rl_only import test_rl_only
from test_comparison_hybrid_lora import test_hybrid_lora


def main():
    print("="*70)
    print("        运行完整测试并生成65个任务安排对比")
    print("="*70)
    print()
    
    # 运行 RL 方法
    print("---")
    print("第 1/3 步：运行 RL 方法测试...")
    print("---")
    rl_result = test_rl_only()
    
    if rl_result is None:
        print("\n❌ RL 方法测试失败，退出")
        return
    
    print()
    
    # 运行 LoRA 方法
    print("---")
    print("第 2/3 步：运行 LoRA 微调混合方法测试...")
    print("---")
    lora_result = test_hybrid_lora()
    
    if lora_result is None:
        print("\n❌ LoRA 方法测试失败，退出")
        return
    
    print()
    
    # 生成对比报告
    print("---")
    print("第 3/3 步：生成 65 个任务安排对比报告...")
    print("---")
    
    data_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(data_dir, 'optimization_analysis')
    os.makedirs(output_dir, exist_ok=True)
    
    # 生成 Markdown 报告
    report_file = os.path.join(output_dir, '65个任务完整安排对比.md')
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("# 65个任务完整安排对比分析\n\n")
        f.write(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # 基本信息对比
        f.write("## 📊 基本信息对比\n\n")
        f.write("| 项目 | RL 方法 | LoRA 方法 | 提升 |\n")
        f.write("|------|---------|----------|------|\n")
        f.write(f"| **总奖励** | {rl_result['total_reward']:.2f} | {lora_result['total_reward']:.2f} | **{((lora_result['total_reward']/rl_result['total_reward'])-1)*100:+.1f}%** |\n")
        f.write(f"| **平均奖励** | {rl_result['avg_reward']:.2f} | {lora_result['avg_reward']:.2f} | **{((lora_result['avg_reward']/rl_result['avg_reward'])-1)*100:+.1f}%** |\n")
        f.write(f"| **最优奖励** | {rl_result['best_reward']:.2f} | {lora_result['best_reward']:.2f} | **{((lora_result['best_reward']/rl_result['best_reward'])-1)*100:+.1f}%** |\n")
        f.write("\n")
        
        # RL 方法任务安排
        f.write("## 📋 RL 方法最优步 65 个任务安排\n\n")
        f.write(f"**最优奖励**: {rl_result['best_reward']:.2f}\n\n")
        f.write("| 序号 | 任务ID | 类型 | 设备编号 | 馈线 | 优先级 | 时长(h) | 开始时间 | 状态 |\n")
        f.write("|------|--------|------|---------|------|--------|---------|---------|------|\n")
        
        if rl_result.get('best_tasks'):
            for i, task in enumerate(rl_result['best_tasks'], 1):
                element_id = task.get('node_id') or task.get('line_id') or task.get('switch_id', 'N/A')
                f.write(f"| {i} | {task.get('task_id', 'N/A')} | {task.get('task_type', 'N/A')} | {element_id} | Fdr{task.get('feeder_id', 'N/A')} | {task.get('priority', 'N/A')} | {task.get('duration_h', 'N/A')} | 槽{task.get('assigned_time_idx', 'N/A')} | {task.get('status', 'N/A')} |\n")
        else:
            f.write("| - | - | - | - | - | - | - | - | - |\n")
        
        f.write("\n")
        
        # LoRA 方法任务安排
        f.write("## 📋 LoRA 微调混合方法最优步 65 个任务安排\n\n")
        f.write(f"**最优奖励**: {lora_result['best_reward']:.2f}\n\n")
        f.write("| 序号 | 任务ID | 类型 | 设备编号 | 馈线 | 优先级 | 时长(h) | 开始时间 | 状态 |\n")
        f.write("|------|--------|------|---------|------|--------|---------|---------|------|\n")
        
        if lora_result.get('best_tasks'):
            for i, task in enumerate(lora_result['best_tasks'], 1):
                element_id = task.get('node_id') or task.get('line_id') or task.get('switch_id', 'N/A')
                f.write(f"| {i} | {task.get('task_id', 'N/A')} | {task.get('task_type', 'N/A')} | {element_id} | Fdr{task.get('feeder_id', 'N/A')} | {task.get('priority', 'N/A')} | {task.get('duration_h', 'N/A')} | 槽{task.get('assigned_time_idx', 'N/A')} | {task.get('status', 'N/A')} |\n")
        else:
            f.write("| - | - | - | - | - | - | - | - | - |\n")
        
        f.write("\n---\n\n**报告完成**\n")
    
    print(f"✅ Markdown 报告已保存至: {report_file}")
    
    # 保存 JSON 对比数据
    comparison_file = os.path.join(output_dir, '65个任务完整安排对比.json')
    comparison_data = {
        'rl': rl_result,
        'lora': lora_result
    }
    
    with open(comparison_file, 'w', encoding='utf-8') as f:
        json.dump(comparison_data, f, ensure_ascii=False, indent=2)
    
    print(f"✅ JSON 数据已保存至: {comparison_file}")
    
    # 统计对比
    print("\n" + "="*70)
    print("📊 统计对比")
    print("="*70)
    
    if rl_result.get('best_tasks') and lora_result.get('best_tasks'):
        rl_assigned = sum(1 for t in rl_result['best_tasks'] if t.get('status') == 'assigned')
        lora_assigned = sum(1 for t in lora_result['best_tasks'] if t.get('status') == 'assigned')
        
        rl_p1 = sum(1 for t in rl_result['best_tasks'] if t.get('priority') == 1 and t.get('status') == 'assigned')
        lora_p1 = sum(1 for t in lora_result['best_tasks'] if t.get('priority') == 1 and t.get('status') == 'assigned')
        
        rl_p2 = sum(1 for t in rl_result['best_tasks'] if t.get('priority') == 2 and t.get('status') == 'assigned')
        lora_p2 = sum(1 for t in lora_result['best_tasks'] if t.get('priority') == 2 and t.get('status') == 'assigned')
        
        print(f"\n已安排任务数:")
        print(f"  RL:   {rl_assigned}/65")
        print(f"  LoRA: {lora_assigned}/65")
        print(f"  差异: {lora_assigned - rl_assigned:+d}")
        
        print(f"\n优先级1任务:")
        print(f"  RL:   {rl_p1}")
        print(f"  LoRA: {lora_p1}")
        print(f"  差异: {lora_p1 - rl_p1:+d}")
        
        print(f"\n优先级2任务:")
        print(f"  RL:   {rl_p2}")
        print(f"  LoRA: {lora_p2}")
        print(f"  差异: {lora_p2 - rl_p2:+d}")
    
    print("\n" + "="*70)
    print("🎉 所有测试和分析完成！")
    print("="*70)


if __name__ == "__main__":
    main()
