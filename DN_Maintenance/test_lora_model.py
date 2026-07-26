
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试LoRA模型是否正常工作
"""

import os
import sys

# 添加路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'LLM_GP_Project'))

from contrastive_discriminator_service import ContrastiveDiscriminatorService

def main():
    print("=" * 80)
    print("测试LoRA微调模型")
    print("=" * 80)
    
    model_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        '..', 'LLM_GP_Project', 'checkpoints', 'contrastive_discriminator', 'best_model'
    )
    
    print(f"\n模型路径: {model_path}")
    print(f"模型路径存在: {os.path.exists(model_path)}")
    print(f"heads.pth存在: {os.path.exists(os.path.join(model_path, 'heads.pth'))}")
    
    try:
        print("\n[1/2] 初始化服务...")
        service = ContrastiveDiscriminatorService(model_path)
        print("✅ 服务初始化成功")
        
        print("\n[2/2] 测试预测...")
        
        # 测试一些样本
        test_prompts = [
            "Grid:Load=0.62x,PV=0.90x || TT001:Line_94(Fdr2) || ActTT001:Close_Tie_144",
            "Grid:Load=0.80x,PV=0.50x || TT002:node_100(Fdr1) || ActTT002:Close_Tie_50",
        ]
        
        scores, converged_probs, voltages = service.predict(test_prompts)
        
        print("\n预测结果:")
        for i, prompt in enumerate(test_prompts):
            print(f"\n样本 {i+1}:")
            print(f"  Prompt: {prompt}")
            print(f"  Score: {scores[i]:.4f}")
            print(f"  Converged Prob: {converged_probs[i]:.4f}")
            print(f"  Converged: {converged_probs[i] > 0.5}")
            print(f"  Voltage: {voltages[i]:.4f}")
        
        # 测试单个预测
        print("\n" + "=" * 80)
        print("测试单个预测 (与主应用相同的格式):")
        print("=" * 80)
        
        test_prompt = "Grid:Load=0.75x,PV=0.65x || TT005:line_58(Fdr3) || ActTT005:Close_Tie_10"
        score, converged_prob, voltage = service.predict_single(test_prompt)
        
        print(f"\nPrompt: {test_prompt}")
        print(f"Score: {score:.4f}")
        print(f"Converged Prob: {converged_prob:.4f}")
        print(f"Converged: {converged_prob > 0.5}")
        print(f"Voltage: {voltage:.4f}")
        
    except Exception as e:
        print(f"\n❌ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

