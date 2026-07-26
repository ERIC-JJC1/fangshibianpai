#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
调试LLM预测功能，找出问题所在
"""

import os
import sys
import logging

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

from main_application import LLMForecastService

# 配置日志
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def debug_llm_prediction():
    """调试LLM预测"""
    print("=" * 70)
    print("调试 LLM 预测功能")
    print("=" * 70)
    
    try:
        print("\n[1/5] 初始化 LLMForecastService...")
        llm_service = LLMForecastService()
        print("✅ 服务初始化成功")
        
        print(f"\n[2/5] 检查回归器统计信息...")
        print(f"  - y_mean: {llm_service.y_mean:.4f}")
        print(f"  - y_std: {llm_service.y_std:.4f}")
        
        print("\n[3/5] 测试多个不同的prompt...")
        test_task = {
            'task_id': 1,
            'task_type': 'line',
            'line_id': 45,
            'feeder_id': 2,
            'priority': 1
        }
        
        # 测试多个不同的transfer_option
        for i in range(5):
            print(f"\n--- 测试 {i+1} ---")
            converged, voltage = llm_service.predict_grid_state(test_task, 10, i)
            print(f"  - 输入: transfer_option={i}")
            print(f"  - 输出: converged={converged}, voltage={voltage:.4f}")
            print(f"  - 评分: {(1.0 if converged else 0.0) + voltage:.4f}")
        
        print("\n[4/5] 直接测试回归器...")
        if llm_service.regressor and llm_service.regressor_likelihood:
            # 使用训练数据中的一个真实prompt
            real_prompt = "Grid:Load=0.80x,PV=0.50x || TT001:Line_45(Fdr2) || ActTT001:Close_Tie_34"
            print(f"  - 使用真实prompt: {real_prompt[:60]}...")
            
            features = llm_service.extract_features(real_prompt)
            if features is not None:
                import torch
                import gpytorch
                with torch.no_grad(), gpytorch.settings.fast_pred_var():
                    features_device = features.to(llm_service.device)
                    observed_pred = llm_service.regressor_likelihood(llm_service.regressor(features_device))
                    pred_norm = observed_pred.mean.item()
                    print(f"  - 归一化预测: {pred_norm:.4f}")
                    
                    predicted_voltage = pred_norm * llm_service.y_std + llm_service.y_mean
                    print(f"  - 反归一化后: {predicted_voltage:.4f}")
                    
                    # 计算电压标幺值应该是0.9-1.05左右
                    print(f"  - 合理范围应该是: 0.9 - 1.05")
                    print(f"  - 现在的结果: {predicted_voltage:.4f}")
                    print(f"  - 问题: 这个结果不在合理范围内!")
        
        print("\n[5/5] 检查训练数据...")
        import pandas as pd
        data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'dataset_multitask_v4.csv')
        if os.path.exists(data_path):
            df = pd.read_csv(data_path)
            print(f"  - 训练数据样本数: {len(df)}")
            print(f"  - min_voltage 统计:")
            print(f"    - 均值: {df['min_voltage'].mean():.4f}")
            print(f"    - 标准差: {df['min_voltage'].std():.4f}")
            print(f"    - 最小值: {df['min_voltage'].min():.4f}")
            print(f"    - 最大值: {df['min_voltage'].max():.4f}")
            
            # 看看成功样本的电压
            success_df = df[df['converged'] == 1]
            print(f"\n  - 成功样本 (converged=1):")
            print(f"    - 样本数: {len(success_df)}")
            if len(success_df) > 0:
                print(f"    - min_voltage 均值: {success_df['min_voltage'].mean():.4f}")
                print(f"    - min_voltage 标准差: {success_df['min_voltage'].std():.4f}")
        
        print("\n" + "=" * 70)
        print("🔍 问题分析:")
        print("=" * 70)
        print("问题1: 回归器预测的电压值不在合理范围(0.9-1.05)内!")
        print("问题2: 训练数据的min_voltage标签可能不是标幺值!")
        print("问题3: 需要检查训练数据的标签含义!")
        print("=" * 70)
        
    except Exception as e:
        print(f"\n❌ 调试失败: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_llm_prediction()
