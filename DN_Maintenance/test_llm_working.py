#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
最终可用的LLM测试脚本
"""

# 第一步：在导入任何东西前，设置环境变量
import os
os.environ['TORCH_COMPILE_DISABLE'] = '1'
os.environ['TORCHDYNAMO_DISABLE'] = '1'

# 添加我们的包路径
import sys
sys.path.insert(0, '/tmp/pip_packages/lib/python3.12/site-packages')

# 改进的Mock，包含torch._dynamo需要的属性
class SimpleMock:
    __file__ = __file__  # 添加__file__属性
    __path__ = []  # 添加__path__属性
    
    def __getattr__(self, name):
        mock = SimpleMock()
        mock.__file__ = __file__
        mock.__path__ = []
        return mock
    
    def __call__(self, *args, **kwargs):
        mock = SimpleMock()
        mock.__file__ = __file__
        mock.__path__ = []
        return mock

# 只Mock最关键的几个模块，避免torch._dynamo的问题
for mod_name in ['sklearn', 'sklearn.metrics', 'pandas', 'pyarrow', 'pyarrow.lib']:
    mock = SimpleMock()
    mock.__file__ = __file__
    mock.__path__ = []
    sys.modules[mod_name] = mock

def test_working_llm():
    """最终可用的LLM测试"""
    print("=" * 70)
    print("        最终可用测试: transformers 4.40.0 + Qwen2.5")
    print("=" * 70)
    
    model_path = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"
    
    print(f"\n[1] 模型路径: {model_path}")
    if not os.path.exists(model_path):
        print(f"❌ 路径不存在")
        return
    print(f"✅ 路径存在")
    
    # 导入torch
    print(f"\n[2] 导入torch...")
    import torch
    print(f"✅ torch {torch.__version__}")
    
    # 导入transformers
    print(f"\n[3] 导入transformers...")
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        print(f"✅ transformers导入成功")
    except Exception as e:
        print(f"❌ 导入失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 加载tokenizer
    print(f"\n[4] 加载tokenizer...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        print(f"✅ tokenizer加载成功")
    except Exception as e:
        print(f"❌ tokenizer失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 加载model（使用CPU，float32）
    print(f"\n[5] 加载model (CPU, float32)...")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float32,
            device_map="cpu"
        )
        model.eval()
        print(f"✅ model加载成功!")
        print(f"   参数数量: {sum(p.numel() for p in model.parameters())/1e9:.1f}B")
    except Exception as e:
        print(f"❌ model失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 简单推理测试
    print(f"\n[6] 测试推理...")
    try:
        test_prompt = "Hi, test!"
        inputs = tokenizer(test_prompt, return_tensors="pt")
        
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        
        print(f"✅ 推理成功!")
        print(f"   输出logits形状: {outputs.logits.shape}")
        print(f"   隐藏层数量: {len(outputs.hidden_states)}")
        
        # 特征提取
        last_hidden = outputs.hidden_states[-1]
        mask = inputs.attention_mask.unsqueeze(-1)
        feats = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1)
        print(f"   提取特征形状: {feats.shape}")
        print(f"   特征均值: {feats.mean().item():.4f}")
        
        print(f"\n" + "="*70)
        print(f"🎉🎉🎉 完全成功！真实LLM已成功接入！🎉🎉🎉")
        print(f"="*70)
        
    except Exception as e:
        print(f"❌ 推理失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_working_llm()
