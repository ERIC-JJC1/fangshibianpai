#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试LLM加载和简单预测
"""

import os
import sys

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from evaluate_complete import RealLLMService

def test_llm():
    """测试LLM服务"""
    print("=" * 70)
    print("           Qwen2.5 LLM 测试")
    print("=" * 70)
    
    # 创建LLM服务
    print("\n[1] 创建RealLLMService...")
    llm_service = RealLLMService()
    
    # 测试一个简单的预测
    print("\n[2] 测试简单预测...")
    test_task = {
        'task_id': 1,
        'task_type': 'line',
        'node_id': None,
        'line_id': 10,
        'feeder_id': 1,
        'priority': 2
    }
    
    time_slot = 5
    transfer_option = 1
    
    converge_prob, voltage_dev = llm_service.predict_grid_state(
        test_task, time_slot, transfer_option
    )
    
    print(f"  时间槽: {time_slot}")
    print(f"  转供方案: {transfer_option}")
    print(f"  预测收敛概率: {converge_prob:.4f}")
    print(f"  预测电压偏差: {voltage_dev:.4f}")
    
    # 检查是否加载了真实LLM
    if llm_service.tokenizer is not None and llm_service.model is not None:
        print("\n✅ 真实LLM已成功加载！")
        print(f"   Tokenizer: {type(llm_service.tokenizer)}")
        print(f"   Model: {type(llm_service.model)}")
        print(f"   Model device: {llm_service.model.device}")
    else:
        print("\n⚠️  使用简化版预测（LLM未加载）")
    
    print("\n" + "=" * 70)
    print("测试完成！")
    print("=" * 70)

if __name__ == "__main__":
    test_llm()
