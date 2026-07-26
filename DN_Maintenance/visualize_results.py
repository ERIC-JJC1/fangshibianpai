#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
评测结果可视化脚本
"""

import os
import sys
import json
import glob
import numpy as np
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def find_latest_results(data_dir):
    """查找最新的结果文件"""
    results_dir = os.path.join(data_dir, "evaluation_results")
    json_files = glob.glob(os.path.join(results_dir, "comparison_results_*.json"))
    
    if not json_files:
        return None
    
    json_files.sort(key=os.path.getmtime, reverse=True)
    return json_files[0]


def load_results(json_path):
    """加载结果文件"""
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def print_text_summary(results):
    """打印文本摘要"""
    print("=" * 80)
    print("                    📊 评测结果摘要")
    print("=" * 80)
    
    summary = results['summary']
    timestamp = results['timestamp']
    test_samples = results['test_samples']
    
    print(f"\n测试时间: {timestamp}")
    print(f"测试样本数: {test_samples}")
    
    print("\n" + "-" * 80)
    print(f"{'指标':<25} {'原始模型':<15} {'旧微调(英文)':<15} {'改进版(中文+负荷)':<15}")
    print("-" * 80)
    
    base = summary['base_model']
    old = summary['old_finetuned']
    improved = summary['improved_finetuned']
    
    print(f"{'有效样本数':<25} {base['valid_count']:<15} {old['valid_count']:<15} {improved['valid_count']:<15}")
    print(f"{'有效率(%)':<25} {base['valid_rate']*100:<15.1f} {old['valid_rate']*100:<15.1f} {improved['valid_rate']*100:<15.1f}")
    
    base_avg = base['avg_reward'] if base['avg_reward'] is not None else np.nan
    old_avg = old['avg_reward'] if old['avg_reward'] is not None else np.nan
    improved_avg = improved['avg_reward'] if improved['avg_reward'] is not None else np.nan
    
    print(f"{'平均奖励':<25} {base_avg:<15.4f} {old_avg:<15.4f} {improved_avg:<15.4f}")
    
    base_rel = base['relative_heuristic'] if base['relative_heuristic'] is not None else np.nan
    old_rel = old['relative_heuristic'] if old['relative_heuristic'] is not None else np.nan
    improved_rel = improved['relative_heuristic'] if improved['relative_heuristic'] is not None else np.nan
    
    print(f"{'相对启发式(%)':<25} {base_rel:<15.1f} {old_rel:<15.1f} {improved_rel:<15.1f}")
    
    print("-" * 80)
    
    if 'direct_comparison' in summary:
        dc = summary['direct_comparison']
        print(f"\n【改进版 vs 旧微调】 (n={dc['both_valid_count']})")
        print(f"  改进版更优: {dc['improved_better']} ({dc['improved_better']/dc['both_valid_count']*100:.1f}%)")
        print(f"  改进版持平: {dc['improved_equal']} ({dc['improved_equal']/dc['both_valid_count']*100:.1f}%)")
        print(f"  改进版稍差: {dc['improved_worse']} ({dc['improved_worse']/dc['both_valid_count']*100:.1f}%)")
        print(f"  平均奖励提升: {dc['improvement_percent']:+.1f}%")
    
    print("\n" + "=" * 80)


def main():
    data_dir = "/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance"
    
    print("=" * 80)
    print("   评测结果可视化工具")
    print("=" * 80)
    
    # 查找最新结果
    print("\n[1] 查找最新结果文件...")
    latest_json = find_latest_results(data_dir)
    
    if not latest_json:
        print("❌ 未找到结果文件！请先运行 test_improved_model.py")
        return
    
    print(f"✅ 找到: {os.path.basename(latest_json)}")
    
    # 加载结果
    print("\n[2] 加载结果...")
    results = load_results(latest_json)
    print("✅ 加载成功")
    
    # 打印摘要
    print("\n[3] 生成摘要...")
    print_text_summary(results)
    
    print("\n✅ 完成！")
    print("=" * 80)


if __name__ == "__main__":
    main()
