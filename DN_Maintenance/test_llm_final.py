#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
最终版LLM加载测试 - 在最开始就Mock掉问题模块
"""

# ============= 第一步：在导入任何其他模块前，先Mock掉有问题的模块 =============
import sys
import unittest.mock

# 禁用torch dynamo
import os
os.environ['TORCH_COMPILE_DISABLE'] = '1'
os.environ['TORCHDYNAMO_DISABLE'] = '1'

# Mock sklearn - 完整mock整个模块
class MockModule:
    def __getattr__(self, name):
        return MockModule()
    
    def __call__(self, *args, **kwargs):
        return MockModule()

mock_sklearn = MockModule()
sys.modules['sklearn'] = mock_sklearn
sys.modules['sklearn.metrics'] = mock_sklearn
sys.modules['sklearn.base'] = mock_sklearn
sys.modules['sklearn.utils'] = mock_sklearn
sys.modules['sklearn.utils._metadata_requests'] = mock_sklearn
sys.modules['sklearn.utils._chunking'] = mock_sklearn
sys.modules['sklearn.utils._param_validation'] = mock_sklearn
sys.modules['sklearn.utils.validation'] = mock_sklearn
sys.modules['sklearn.utils._array_api'] = mock_sklearn
sys.modules['sklearn.utils.fixes'] = mock_sklearn
sys.modules['sklearn.utils._missing'] = mock_sklearn

# Mock pandas
mock_pandas = MockModule()
sys.modules['pandas'] = mock_pandas

# Mock pyarrow
mock_pyarrow = MockModule()
sys.modules['pyarrow'] = mock_pyarrow
sys.modules['pyarrow.lib'] = mock_pyarrow

# ============= 第二步：现在添加我们的包路径 =============
sys.path.insert(0, '/tmp/pip_packages/lib/python3.12/site-packages')

def test_final_llm():
    """最终版LLM加载测试"""
    print("=" * 70)
    print("           最终版 Qwen2.5 LLM 加载测试")
    print("=" * 70)
    
    model_path = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"
    
    print(f"\n[1] 检查模型路径: {model_path}")
    if not os.path.exists(model_path):
        print(f"❌ 模型路径不存在！")
        return
    
    print(f"✅ 模型路径存在")
    
    # 先尝试导入torch
    print(f"\n[2] 导入 torch...")
    try:
        import torch
        print(f"✅ torch 版本: {torch.__version__}")
    except Exception as e:
        print(f"❌ 导入torch失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 尝试导入transformers
    print(f"\n[3] 导入 transformers...")
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        print(f"✅ 成功导入 AutoTokenizer 和 AutoModelForCausalLM")
    except Exception as e:
        print(f"❌ 导入失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 加载tokenizer
    print(f"\n[4] 加载 Tokenizer...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        print(f"✅ Tokenizer 加载成功")
    except Exception as e:
        print(f"❌ Tokenizer加载失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 加载model
    print(f"\n[5] 加载 Model (float32, cpu)...")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, 
            trust_remote_code=True, 
            torch_dtype=torch.float32,
            device_map="cpu"
        )
        model.eval()
        print(f"✅ Model 加载成功")
        print(f"  模型参数: {sum(p.numel() for p in model.parameters()) / 1e9:.1f} B")
    except Exception as e:
        print(f"❌ Model加载失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 测试推理
    print(f"\n[6] 测试简单推理...")
    try:
        test_prompt = "Hello, how are you?"
        
        inputs = tokenizer([test_prompt], return_tensors="pt", padding=True, truncation=True, max_length=64)
        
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
        print(f"❌ 推理测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_final_llm()
