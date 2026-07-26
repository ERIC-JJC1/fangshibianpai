#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
更简单的LLM加载测试脚本
"""

import os
import sys

# 禁用torch dynamo
os.environ['TORCH_COMPILE_DISABLE'] = '1'
os.environ['TORCHDYNAMO_DISABLE'] = '1'

# 添加我们安装的包路径
sys.path.insert(0, '/tmp/pip_packages/lib/python3.12/site-packages')

def test_simple_llm():
    """更简单的LLM加载测试"""
    print("=" * 70)
    print("           简化版 Qwen2.5 LLM 加载测试")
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
        return
    
    # 尝试导入transformers的核心组件，尽量避免导入复杂模块
    print(f"\n[3] 导入 transformers 核心组件...")
    try:
        # 直接导入我们需要的类，而不是通过Auto
        from transformers import Qwen2Tokenizer, Qwen2ForCausalLM
        print(f"✅ 成功导入 Qwen2Tokenizer 和 Qwen2ForCausalLM")
    except Exception as e:
        print(f"❌ 导入失败: {e}")
        import traceback
        traceback.print_exc()
        
        # 尝试另一种方式
        print(f"\n[3a] 尝试通过Auto导入...")
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            print(f"✅ 成功通过Auto导入")
        except Exception as e2:
            print(f"❌ Auto导入也失败: {e2}")
            traceback.print_exc()
            return
    
    print(f"\n[4] 所有依赖导入成功！准备加载模型...")
    print("=" * 70)

if __name__ == "__main__":
    test_simple_llm()
