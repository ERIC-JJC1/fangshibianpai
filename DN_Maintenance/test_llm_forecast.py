#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试 LLMForecastService 功能
"""

import os
import sys
import logging

# 添加路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from main_application import LLMForecastService

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def test_llm_forecast_service():
    """测试LLM预测服务"""
    print("=" * 60)
    print("测试 LLMForecastService")
    print("=" * 60)
    
    try:
        # 初始化服务
        print("\n[1/4] 初始化 LLMForecastService...")
        llm_service = LLMForecastService()
        print("✅ 服务初始化成功")
        
        # 测试特征提取
        print("\n[2/4] 测试特征提取...")
        test_prompt = "Grid:Load=0.80x,PV=0.50x || TT001:Line_45(Fdr2) || ActTT001:Close_Tie_34"
        features = llm_service.extract_features(test_prompt)
        if features is not None:
            print(f"✅ 特征提取成功，特征维度: {features.shape}")
        else:
            print("❌ 特征提取失败")
            return False
        
        # 测试分类器
        print("\n[3/4] 测试分类器...")
        if llm_service.classifier:
            import torch
            with torch.no_grad():
                features_device = features.to(llm_service.device)
                converge_prob = llm_service.classifier(features_device).item()
                print(f"✅ 分类器工作正常，收敛概率: {converge_prob:.4f}")
        else:
            print("⚠️ 分类器未加载")
        
        # 测试回归器
        print("\n[4/4] 测试回归器...")
        if llm_service.regressor and llm_service.regressor_likelihood:
            import torch
            import gpytorch
            with torch.no_grad(), gpytorch.settings.fast_pred_var():
                features_device = features.to(llm_service.device)
                observed_pred = llm_service.regressor_likelihood(llm_service.regressor(features_device))
                pred_norm = observed_pred.mean.item()
                predicted_voltage = pred_norm * llm_service.y_std + llm_service.y_mean
                print(f"✅ 回归器工作正常")
                print(f"   - 归一化预测: {pred_norm:.4f}")
                print(f"   - 预测电压: {predicted_voltage:.4f}")
                print(f"   - 数据统计: mean={llm_service.y_mean:.4f}, std={llm_service.y_std:.4f}")
        else:
            print("⚠️ 回归器未加载")
        
        # 测试完整的 predict_grid_state 方法
        print("\n" + "=" * 60)
        print("测试完整的 predict_grid_state 方法")
        print("=" * 60)
        
        test_task = {
            'task_id': 1,
            'task_type': 'line',
            'line_id': 45,
            'feeder_id': 2,
            'priority': 1
        }
        
        for i in range(3):
            converged, voltage = llm_service.predict_grid_state(test_task, 10, i)
            print(f"\n测试 {i+1}:")
            print(f"  - 是否收敛: {converged}")
            print(f"  - 预测电压: {voltage:.4f}")
        
        print("\n" + "=" * 60)
        print("🎉 所有测试完成！")
        print("=" * 60)
        return True
        
    except Exception as e:
        print(f"\n❌ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_llm_forecast_service()
    sys.exit(0 if success else 1)
