#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完全独立的LLM加载测试脚本
"""

import os
import sys

# 禁用torch dynamo，避免导入问题
os.environ['TORCH_COMPILE_DISABLE'] = '1'
os.environ['TORCHDYNAMO_DISABLE'] = '1'

# 添加我们安装的包路径
sys.path.insert(0, '/tmp/pip_packages/lib/python3.12/site-packages')

def test_llm_direct():
    """直接测试LLM加载"""
    print("=" * 70)
    print("           直接测试 Qwen2.5 LLM 加载")
    print("=" * 70)
    
    model_path = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"
    
    print(f"\n[1] 检查模型路径: {model_path}")
    if not os.path.exists(model_path):
        print(f"❌ 模型路径不存在！")
        return
    
    print(f"✅ 模型路径存在")
    
    # 列出模型文件
    print(f"\n[2] 模型文件列表:")
    try:
        files = os.listdir(model_path)
        for f in sorted(files):
            fpath = os.path.join(model_path, f)
            size = os.path.getsize(fpath) / (1024*1024)
            print(f"  - {f} ({size:.1f} MB)")
    except Exception as e:
        print(f"❌ 无法列出文件: {e}")
    
    # 尝试导入transformers
    print(f"\n[3] 尝试导入 transformers...")
    try:
        import transformers
        print(f"✅ transformers 版本: {transformers.__version__}")
    except ImportError as e:
        print(f"❌ 无法导入 transformers: {e}")
        print(f"\n💡 尝试安装: pip install transformers torch sentencepiece")
        return
    
    # 尝试导入torch
    print(f"\n[4] 尝试导入 torch...")
    try:
        import torch
        print(f"✅ torch 版本: {torch.__version__}")
        print(f"   CUDA可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"   CUDA版本: {torch.version.cuda}")
            print(f"   GPU数量: {torch.cuda.device_count()}")
            print(f"   GPU名称: {torch.cuda.get_device_name(0)}")
    except ImportError as e:
        print(f"❌ 无法导入 torch: {e}")
        return
    
    # 尝试加载模型
    print(f"\n[5] 尝试加载模型...")
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        
        print(f"  加载 Tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        print(f"  ✅ Tokenizer 加载成功")
        
        print(f"  加载 Model (float16, device_map='auto')...")
        model = AutoModelForCausalLM.from_pretrained(
            model_path, 
            trust_remote_code=True, 
            dtype=torch.float16, 
            device_map="auto"
        )
        model.eval()
        print(f"  ✅ Model 加载成功")
        print(f"  模型设备: {model.device}")
        print(f"  模型参数: {sum(p.numel() for p in model.parameters()) / 1e9:.1f} B")
        
        # 测试一个简单的推理
        print(f"\n[6] 测试简单推理...")
        test_prompt = "Hello, how are you?"
        
        inputs = tokenizer([test_prompt], return_tensors="pt", padding=True, truncation=True, max_length=64).to(model.device)
        
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        
        print(f"  推理成功！")
        print(f"  输出形状: {outputs.logits.shape}")
        print(f"  隐藏层数量: {len(outputs.hidden_states)}")
        
        # 测试特征提取
        print(f"\n[7] 测试特征提取...")
        last_hidden = outputs.hidden_states[-1]
        mask = inputs.attention_mask.unsqueeze(-1)
        feats = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1)
        print(f"  特征形状: {feats.shape}")
        print(f"  特征均值: {feats.mean().item():.4f}")
        print(f"  特征范数: {torch.norm(feats).item():.4f}")
        
        print(f"\n" + "=" * 70)
        print(f"✅ 所有测试通过！LLM已成功接入！")
        print(f"=" * 70)
        
    except Exception as e:
        print(f"\n❌ 加载模型失败: {e}")
        import traceback
        traceback.print_exc()
        print(f"\n" + "=" * 70)

if __name__ == "__main__":
    test_llm_direct()
