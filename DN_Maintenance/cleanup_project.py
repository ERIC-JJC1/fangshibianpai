#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
项目清理脚本 - 安全删除冗余文件
先移到trash目录，确认无误后再永久删除
"""

import os
import shutil
import sys
from datetime import datetime

def main():
    project_dir = os.path.dirname(os.path.abspath(__file__))
    trash_dir = os.path.join(project_dir, 'trash')
    
    print("=" * 80)
    print("                  项目清理工具")
    print("=" * 80)
    print(f"\n项目目录: {project_dir}")
    print(f"回收站目录: {trash_dir}")
    
    if not os.path.exists(trash_dir):
        os.makedirs(trash_dir)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_trash = os.path.join(trash_dir, timestamp)
    os.makedirs(session_trash)
    
    print(f"\n本次清理会话: {session_trash}")
    
    moved_files = []
    
    # 1. 移动Python缓存
    print("\n" + "=" * 80)
    print("[1/6] 移动Python缓存文件...")
    cache_dirs = ['__pycache__', 'utils/__pycache__', 'tests/__pycache__']
    for cache_dir in cache_dirs:
        cache_path = os.path.join(project_dir, cache_dir)
        if os.path.exists(cache_path):
            target_path = os.path.join(session_trash, cache_dir.replace('/', '_'))
            shutil.move(cache_path, target_path)
            moved_files.append(cache_dir)
            print(f"  ✅ 移动: {cache_dir}")
    
    # 2. 移动检查点文件
    print("\n" + "=" * 80)
    print("[2/6] 移动样本检查点文件...")
    samples_dir = os.path.join(project_dir, 'llm_training_samples')
    if os.path.exists(samples_dir):
        checkpoint_files = [f for f in os.listdir(samples_dir) if f.startswith('checkpoint_') and f.endswith('.pkl')]
        if checkpoint_files:
            checkpoint_trash = os.path.join(session_trash, 'checkpoints')
            os.makedirs(checkpoint_trash)
            for f in checkpoint_files:
                src = os.path.join(samples_dir, f)
                dst = os.path.join(checkpoint_trash, f)
                shutil.move(src, dst)
                moved_files.append(f"llm_training_samples/{f}")
            print(f"  ✅ 移动了 {len(checkpoint_files)} 个检查点文件")
    
    # 3. 移动旧样本文件
    print("\n" + "=" * 80)
    print("[3/6] 移动旧样本文件...")
    old_samples_trash = os.path.join(session_trash, 'old_samples')
    os.makedirs(old_samples_trash, exist_ok=True)
    
    if os.path.exists(samples_dir):
        old_files = [f for f in os.listdir(samples_dir) if '20260315' in f or '100samples' in f]
        if old_files:
            for f in old_files:
                src = os.path.join(samples_dir, f)
                dst = os.path.join(old_samples_trash, f)
                shutil.move(src, dst)
                moved_files.append(f"llm_training_samples/{f}")
            print(f"  ✅ 移动了 {len(old_files)} 个旧样本文件")
    
    # 4. 移动临时数据文件
    print("\n" + "=" * 80)
    print("[4/6] 移动临时数据文件...")
    temp_data_trash = os.path.join(session_trash, 'temp_data')
    os.makedirs(temp_data_trash, exist_ok=True)
    
    temp_patterns = [
        'reward_history.csv',
        'reward_history_',
        'detailed_reward_records.csv',
        'maintenance_plan.csv',
        'maintenance_plan_',
        'time_slot_analysis.json',
        'failed_slots_diagnosis.json',
        'llm_schedules.json'
    ]
    
    for pattern in temp_patterns:
        for f in os.listdir(project_dir):
            if f.startswith(pattern) or f == pattern:
                src = os.path.join(project_dir, f)
                dst = os.path.join(temp_data_trash, f)
                shutil.move(src, dst)
                moved_files.append(f)
                print(f"  ✅ 移动: {f}")
    
    # 5. 移动临时网络文件
    print("\n" + "=" * 80)
    print("[5/6] 移动临时网络文件...")
    temp_net_trash = os.path.join(session_trash, 'temp_net')
    os.makedirs(temp_net_trash, exist_ok=True)
    
    temp_net_files = [
        'yantian_402_net_fixed.json',
        'yantian_402_net_simple.json',
        'yantian_402_net_optimized.json',
        'yantian_402_net_with_impedance.json',
        'yantian_402_net_with_impedance_and_loads.json'
    ]
    
    for f in temp_net_files:
        f_path = os.path.join(project_dir, f)
        if os.path.exists(f_path):
            dst = os.path.join(temp_net_trash, f)
            shutil.move(f_path, dst)
            moved_files.append(f)
            print(f"  ✅ 移动: {f}")
    
    # 6. 显示总结
    print("\n" + "=" * 80)
    print("                      清理总结")
    print("=" * 80)
    
    print(f"\n本次共移动了 {len(moved_files)} 个文件/目录")
    print(f"移动到: {session_trash}")
    
    if moved_files:
        print("\n移动的文件列表（前20个）:")
        for i, f in enumerate(moved_files[:20]):
            print(f"  {i+1}. {f}")
        if len(moved_files) > 20:
            print(f"  ... 还有 {len(moved_files) - 20} 个文件")
    
    print("\n" + "=" * 80)
    print("⚠️  重要提示:")
    print("=" * 80)
    print("1. 文件已移到回收站，尚未永久删除")
    print("2. 请确认项目运行正常后，再考虑清空回收站")
    print("3. 如果发现误删除，可以从回收站恢复")
    print("\n清空回收站命令（确认无误后执行）:")
    print(f"  rm -rf {session_trash}")
    print("=" * 80)
    
    # 保存移动记录
    log_file = os.path.join(session_trash, 'cleanup_log.txt')
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write(f"清理时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"移动文件数: {len(moved_files)}\n\n")
        f.write("移动文件列表:\n")
        for f in moved_files:
            f.write(f"  {f}\n")
    
    print(f"\n清理日志已保存: {log_file}")

if __name__ == "__main__":
    main()
