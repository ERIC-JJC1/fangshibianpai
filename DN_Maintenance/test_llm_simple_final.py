#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
最终简单方案：完全绕过复杂的导入问题
"""

# 第一步：设置环境变量
import os
os.environ['TORCH_COMPILE_DISABLE'] = '1'
os.environ['TORCHDYNAMO_DISABLE'] = '1'

# 添加我们的包路径
import sys
sys.path.insert(0, '/tmp/pip_packages/lib/python3.12/site-packages')

# 第二步：在导入任何transformers相关东西之前，先创建假的模块来替代
class FakeModule:
    __file__ = __file__
    __path__ = []
    
    def __getattr__(self, name):
        return lambda *args, **kwargs: None

# 创建所有需要的假模块
for mod_name in [
    'sklearn', 'sklearn.metrics', 'sklearn.base', 'sklearn.utils',
    'pandas', 'pyarrow', 'pyarrow.lib',
    'torch._dynamo', 'torch._dynamo.trace_rules',
    'transformers.masking_utils'
]:
    sys.modules[mod_name] = FakeModule()

# 第三步：导入torch和transformers
print("=" * 70)
print("          最终简单方案测试")
print("=" * 70)

print("\n[1] 导入torch...")
import torch
print(f"✅ torch {torch.__version__}")

print("\n[2] 导入transformers核心组件...")
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    print(f"✅ 成功导入")
except Exception as e:
    print(f"❌ 导入失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 第四步：加载模型
model_path = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"

print(f"\n[3] 检查模型路径: {model_path}")
if not os.path.exists(model_path):
    print(f"❌ 模型不存在！")
    sys.exit(1)
print(f"✅ 模型存在")

print(f"\n[4] 加载tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_path)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
print(f"✅ tokenizer加载成功")

print(f"\n[5] 加载model (CPU, float32)...")
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float32,
    device_map="cpu"
)
model.eval()
print(f"✅ model加载成功!")
print(f"   参数: {sum(p.numel() for p in model.parameters())/1e9:.1f}B")

# 第五步：测试推理
print(f"\n[6] 测试推理...")
test_prompt = "Hello, test!"
inputs = tokenizer(test_prompt, return_tensors="pt")

with torch.no_grad():
    outputs = model(**inputs, output_hidden_states=True)

print(f"✅ 推理成功!")
print(f"   输出形状: {outputs.logits.shape}")
print(f"   隐藏层数: {len(outputs.hidden_states)}")

# 特征提取
last_hidden = outputs.hidden_states[-1]
mask = inputs.attention_mask.unsqueeze(-1)
feats = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1)
print(f"   特征形状: {feats.shape}")

print(f"\n" + "="*70)
print(f"🎉🎉🎉 完全成功！真实LLM已成功接入！🎉🎉🎉")
print(f"="*70)
