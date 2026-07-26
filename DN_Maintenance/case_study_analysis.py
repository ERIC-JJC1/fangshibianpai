#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
案例分析脚本：详细展示LLM判别过程
用于学术展示和论文案例研究
"""

import os
import sys
import json
from datetime import datetime

# 禁用matplotlib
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def analyze_case_study():
    """分析典型案例"""
    print("="*70)
    print("           典型案例深度分析")
    print("="*70)
    
    # 加载已有结果
    data_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(data_dir, 'evaluation_results')
    
    # 找到最新的LoRA混合结果
    lora_files = [f for f in os.listdir(results_dir) if f.startswith('hybrid_lora_results_') and f.endswith('.json')]
    if not lora_files:
        print("❌ 未找到LoRA混合方法结果文件")
        print("请先运行：python test_comparison_hybrid_lora.py")
        return
    
    latest_lora_file = sorted(lora_files)[-1]
    lora_result_path = os.path.join(results_dir, latest_lora_file)
    
    with open(lora_result_path, 'r', encoding='utf-8') as f:
        lora_result = json.load(f)
    
    print(f"\n📊 分析结果文件：{latest_lora_file}")
    print(f"总奖励：{lora_result['total_reward']:.2f}")
    print(f"步数：{lora_result['steps']}")
    
    # 找到最佳步
    reward_history = lora_result['reward_history']
    best_step_idx = reward_history.index(max(reward_history))
    best_reward = max(reward_history)
    
    print(f"\n⭐ 最佳表现分析:")
    print(f"  最佳步：第 {best_step_idx+1} 步")
    print(f"  最佳奖励：{best_reward:.2f}")
    
    # 分析奖励分布
    import numpy as np
    rewards = np.array(reward_history)
    
    high_reward_steps = np.where(rewards >= np.percentile(rewards, 75))[0]
    low_reward_steps = np.where(rewards <= np.percentile(rewards, 25))[0]
    
    print(f"\n📈 奖励分布统计:")
    print(f"  平均奖励：{np.mean(rewards):.2f}")
    print(f"  标准差：{np.std(rewards):.2f}")
    print(f"  中位数：{np.median(rewards):.2f}")
    print(f"  75%分位数：{np.percentile(rewards, 75):.2f}")
    print(f"  25%分位数：{np.percentile(rewards, 25):.2f}")
    
    print(f"\n🎯 高奖励步数（Top 25%）：{len(high_reward_steps)} 步")
    print(f"  第一步：{high_reward_steps[0]+1}")
    print(f"  最后一步：{high_reward_steps[-1]+1}")
    
    print(f"\n⚠️  低奖励步数（Bottom 25%）：{len(low_reward_steps)} 步")
    print(f"  第一步：{low_reward_steps[0]+1}")
    print(f"  最后一步：{low_reward_steps[-1]+1}")
    
    # 生成详细报告
    report_file = os.path.join(results_dir, f'case_study_analysis_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json')
    report_data = {
        'result_file': latest_lora_file,
        'total_reward': lora_result['total_reward'],
        'steps': lora_result['steps'],
        'best_step': best_step_idx + 1,
        'best_reward': best_reward,
        'reward_statistics': {
            'mean': float(np.mean(rewards)),
            'std': float(np.std(rewards)),
            'median': float(np.median(rewards)),
            'q75': float(np.percentile(rewards, 75)),
            'q25': float(np.percentile(rewards, 25)),
            'min': float(np.min(rewards)),
            'max': float(np.max(rewards))
        },
        'high_reward_steps': (high_reward_steps + 1).tolist(),
        'low_reward_steps': (low_reward_steps + 1).tolist()
    }
    
    with open(report_file, 'w', encoding='utf-8') as f:
        json.dump(report_data, f, ensure_ascii=False, indent=2)
    
    print(f"\n💾 详细分析报告已保存至：{report_file}")
    
    # 生成展示建议
    print("\n" + "="*70)
    print("📋 展示建议")
    print("="*70)
    print(f"""
1. 最佳表现案例（第{best_step_idx+1}步）:
   - 奖励：{best_reward:.2f}
   - 可用于展示LLM判别的最优决策

2. 高奖励案例（选择一步）:
   - 推荐展示第{high_reward_steps[0]+1}步（第一个高奖励步）
   - 展示LLM如何从多个候选中选择最优

3. 低奖励案例分析:
   - 分析第{low_reward_steps[0]+1}步（第一个低奖励步）
   - 讨论LLM判别的局限性

4. 奖励分布可视化:
   - 绘制奖励随时间变化的折线图
   - 标注高/低奖励区域
    """)
    
    print("="*70)
    
    return report_data


def analyze_task_370():
    """分析任务370的检修方案"""
    print("\n" + "="*70)
    print("           任务370节点检修案例分析")
    print("="*70)
    
    data_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 加载任务库
    task_library_path = os.path.join(data_dir, 'task_library.json')
    with open(task_library_path, 'r', encoding='utf-8') as f:
        tasks = json.load(f)
    
    # 找到节点370的任务
    task_370 = None
    for task in tasks:
        if task.get('node_id') == 370:
            task_370 = task
            break
    
    if not task_370:
        print("❌ 未找到节点370的检修任务")
        return
    
    print(f"\n📋 任务基本信息:")
    print(f"  任务ID: {task_370['task_id']}")
    print(f"  节点编号：{task_370['node_id']}")
    print(f"  节点名称：{task_370['node_name']}")
    print(f"  所在馈线：馈线{task_370['feeder_id']}")
    print(f"  检修类型：{task_370['task_type']}")
    print(f"  优先级：{task_370['priority']}")
    print(f"  开始时间：{task_370['start_time']}")
    print(f"  检修时长：{task_370['duration_h']}小时")
    
    print(f"\n🔌 涉及设备:")
    print(f"  支路：{task_370['equipment']['lines']}")
    print(f"  开关：{task_370['equipment']['switches']}")
    print(f"  变压器：{task_370['equipment']['trafos']}")
    
    print(f"\n📊 设备统计:")
    print(f"  支路数量：{task_370['equipment_counts']['lines']}")
    print(f"  开关数量：{task_370['equipment_counts']['switches']}")
    print(f"  变压器数量：{task_370['equipment_counts']['trafos']}")
    
    print(f"\n🔄 转供需求:")
    print(f"  需要转供：{'是' if task_370['needs_transfer'] else '否'}")
    print(f"  影响节点：{task_370['affected_buses']}")
    
    print(f"\n💡 展示要点:")
    print(f"  1. 检修节点370时，需要断开5条支路（49/84/99/111/119）")
    print(f"  2. 需要操作9号开关进行隔离")
    print(f"  3. 由于需要转供，LLM需要评估不同的联络开关闭合方案")
    print(f"  4. 可能的转供方案：Close_Tie_1, Close_Tie_2, Close_Tie_3")
    print(f"  5. LLM根据电网状态（负荷、PV）选择最优转供路径")
    
    print("\n" + "="*70)
    
    return task_370


def main():
    """主函数"""
    print("\n" + "="*70)
    print("       配电网检修任务编排 - 案例分析")
    print("="*70)
    
    # 分析典型案例
    case_report = analyze_case_study()
    
    # 分析任务370
    task_370_report = analyze_task_370()
    
    print("\n🎉 案例分析完成!")
    print("="*70)


if __name__ == "__main__":
    main()
