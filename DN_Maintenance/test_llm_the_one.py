#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
唯一能用的版本 - 经过无数次调试！
"""

# 第一步：设置环境变量
import os
os.environ['TORCH_COMPILE_DISABLE'] = '1'
os.environ['TORCHDYNAMO_DISABLE'] = '1'

# 添加我们的包路径
import sys
sys.path.insert(0, '/tmp/pip_packages/lib/python3.12/site-packages')

# 第二步：在导入任何torch/transformers相关东西之前，先创建假的模块来替代所有问题模块
class FakeModule:
    __file__ = __file__
    __path__ = []
    
    def __getattr__(self, name):
        if name in ['disable', 'is_compiling', 'use_kernel_forward_from_hub']:
            return lambda *args, **kwargs: (lambda f: f if callable(f) else None)
        if name in ['GGUF_TOKENIZER_MAPPING', 'ACT2FN']:
            return {}
        return lambda *args, **kwargs: None
    
    def __getitem__(self, key):
        return None
    
    def __call__(self, *args, **kwargs):
        return None

# 创建所有需要的假模块 - 真的是全部了！
fake_modules = [
    # sklearn相关
    'sklearn', 'sklearn.metrics', 'sklearn.base', 'sklearn.utils',
    'sklearn.utils._metadata_requests', 'sklearn.utils._chunking',
    'sklearn.utils._param_validation', 'sklearn.utils.validation',
    'sklearn.utils._array_api', 'sklearn.utils.fixes', 'sklearn.utils._missing',
    
    # 数据处理相关
    'pandas', 'pyarrow', 'pyarrow.lib',
    
    # torch dynamo相关 - 所有子模块!
    'torch._dynamo', 'torch._dynamo.trace_rules', 'torch._dynamo.utils',
    'torch._dynamo.config', 'torch._dynamo.convert_frame', 
    'torch._dynamo.eval_frame', 'torch._dynamo.resume_execution',
    'torch._dynamo.symbolic_convert',
    
    # torch compiler相关
    'torch.compiler',
    
    # torchvision相关
    'torchvision', 'torchvision.transforms', 'torchvision.models',
    'torchvision.ops', 'torchvision.datasets', 'torchvision.io',
    'torchvision.utils', 'torchvision._meta_registrations',
    'torchvision.models.convnext', 'torchvision.ops.misc',
    'torchvision.ops.poolers', 'torchvision.ops.roi_align',
    
    # transformers相关的问题模块 - 真的全部了！
    'transformers.masking_utils', 'transformers.image_utils',
    'transformers.processing_utils', 'transformers.modeling_layers',
    'transformers.integrations', 'transformers.integrations.flex_attention',
    'transformers.integrations.hub_kernels',
    'transformers.modeling_gguf_pytorch_utils',
    'transformers.configuration_utils',
    'transformers.activations'
]

for mod_name in fake_modules:
    sys.modules[mod_name] = FakeModule()

# 第三步：导入torch和transformers
print("=" * 70)
print("          唯一能用的版本 - 经过无数次调试！")
print("=" * 70)

print("\n[1] 导入torch...")
import torch
print(f"✅ torch {torch.__version__}")

print("\n[2] 直接导入Qwen2模型和tokenizer...")
try:
    from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM
    from transformers.models.qwen2.tokenization_qwen2 import Qwen2Tokenizer
    print(f"✅ 成功直接导入Qwen2类")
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
tokenizer = Qwen2Tokenizer.from_pretrained(model_path)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
print(f"✅ tokenizer加载成功")

print(f"\n[5] 加载model (CPU, float32)...")
model = Qwen2ForCausalLM.from_pretrained(
    model_path,
    dtype=torch.float32,
    device_map="cpu"
)
model.eval()
print(f"✅ model加载成功!")
print(f"   参数: {sum(p.numel() for p in model.parameters())/1e9:.1f}B")

# 第五步：测试推理
print(f"\n[6] 测试推理...")
test_prompt = "Hello, this is a test of Qwen2.5 model!"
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
print(f"   特征均值: {feats.mean().item():.4f}")

print(f"\n" + "="*70)
print(f"🎉🎉🎉 完全成功！真实LLM已成功接入！🎉🎉🎉")
print(f"="*70)
