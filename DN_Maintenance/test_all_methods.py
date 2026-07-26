#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
综合测试：一次性测试三个方法
1. 纯RL方法
2. 原有混合方法（RL + 冻结LLM）
3. LoRA微调混合方法（RL + LoRA微调LLM）
"""

import os
import sys
import subprocess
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


def run_test(script_name, method_name):
    """运行单个测试"""
    print("\n" + "=" * 60)
    print(f"🎯 开始测试: {method_name}")
    print("=" * 60)
    
    try:
        result = subprocess.run(
            [sys.executable, script_name],
            capture_output=False,
        text=True
    )
        
        if result.returncode == 0:
            print(f"\n✅ {method_name} 测试完成!")
            return True
        else:
            print(f"\n❌ {method_name} 测试失败!")
            print(f"错误输出:\n{result.stderr}")
            return False
    except Exception as e:
        print(f"\n❌ {method_name} 运行异常: {str(e)}")
        return False


def find_latest_result(results_dir, prefix):
    """找到最新的结果文件"""
    try:
        files = [f for f in os.listdir(results_dir) if f.startswith(prefix) and f.endswith('.json')]
        if not files:
            return None
        files.sort(reverse=True)
        return os.path.join(results_dir, files[0])
    except:
        return None


def load_result(filepath):
    """加载结果文件"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except:
        return None


def compare_results():
    """比较三个方法的结果"""
    print("\n" + "=" * 60)
    print("📊 三种方法结果比较")
    print("=" * 60)
    
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'evaluation_results')
    
    if not os.path.exists(results_dir):
        print("❌ 结果目录不存在")
        return
    
    # 找到三个方法的最新结果
    rl_file = find_latest_result(results_dir, 'rl_only_results')
    hybrid_old_file = find_latest_result(results_dir, 'hybrid_results')
    hybrid_lora_file = find_latest_result(results_dir, 'hybrid_lora_results')
    
    results = {}
    
    if rl_file:
        results['纯RL方法'] = load_result(rl_file)
    
    if hybrid_old_file:
        results['原有混合方法'] = load_result(hybrid_old_file)
    
    if hybrid_lora_file:
        results['LoRA微调混合方法'] = load_result(hybrid_lora_file)
    
    if not results:
        print("❌ 没有找到结果文件")
        return
    
    # 打印比较表格
    print("\n📊 性能指标比较:")
    print("-" * 80)
    print(f"{'指标':<20} {'纯RL方法':<20} {'原有混合方法':<20} {'LoRA微调混合方法':<20}")
    print("-" * 80)
    
    metrics = ['total_reward', 'avg_reward', 'best_reward', 'steps']
    metric_names = {
        'total_reward': '总奖励',
        'avg_reward': '平均奖励',
        'best_reward': '最佳奖励',
        'steps': '步数'
    }
    
    for metric in metrics:
        line = f"{metric_names[metric]:<20}"
        for method in ['纯RL方法', '原有混合方法', 'LoRA微调混合方法']:
            if method in results and results[method] and metric in results[method]:
                val = results[method][metric]
                if isinstance(val, float):
                    line += f"{val:<20.2f}"
                else:
                    line += f"{val:<20}"
            else:
                line += f"{'-':<20}"
        print(line)
    
    print("-" * 80)
    
    # 找出最佳方法
    print("\n🏆 最佳方法:")
    best_method = None
    best_reward = -float('inf')
    
    for method, data in results.items():
        if data and 'total_reward' in data:
            if data['total_reward'] > best_reward:
                best_reward = data['total_reward']
                best_method = method
    
    if best_method:
        print(f"🎉 {best_method} (总奖励: {best_reward:.2f})")


def main():
    print("=" * 60)
    print("     综合测试：三种方法对比")
    print("=" * 60)
    
    data_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(data_dir)
    
    # 测试1: 纯RL方法
    success1 = run_test('test_comparison_rl_only.py', '纯RL方法')
    
    # 测试2: 原有混合方法
    success2 = run_test('test_comparison_hybrid.py', '原有混合方法')
    
    # 测试3: LoRA微调混合方法
    success3 = run_test('test_comparison_hybrid_lora.py', 'LoRA微调混合方法')
    
    # 比较结果
    compare_results()
    
    print("\n" + "=" * 60)
    print("🎉 综合测试完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
