#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
针对 transformers 4.35.0 的超简洁测试脚本
"""

# 第一步：设置环境变量
import os
os.environ['TORCH_COMPILE_DISABLE'] = '1'
os.environ['TORCHDYNAMO_DISABLE'] = '1'

# 添加我们的包路径
import sys
sys.path.insert(0, '/tmp/pip_packages/lib/python3.12/site-packages')

# 第二步：在导入任何torch/transformers相关东西之前，先创建假的模块来替代问题模块
def identity_decorator(func):
    return func

class FakeModuleSpec:
    def __init__(self, name):
        self.name = name
        self.loader = None
        self.origin = None
        self.submodule_search_locations = []

class FakeModule:
    __file__ = __file__
    __path__ = []
    __spec__ = FakeModuleSpec('fake_module')
    
    def __getattr__(self, name):
        if name == 'disable':
            return lambda *args, **kwargs: identity_decorator
        if name == 'GGUF_TOKENIZER_MAPPING':
            return {}
        if name.startswith('use_') or name.endswith('_decorator') or 'kernel' in name.lower() or 'attention' in name.lower():
            def decorator_wrapper(*args, **kwargs):
                return identity_decorator
            return decorator_wrapper
        if name.startswith('__') and name.endswith('__'):
            raise AttributeError(name)
        return FakeModule()
    
    def __getitem__(self, key):
        return FakeModule()
    
    def __call__(self, *args, **kwargs):
        return None

# Mock基础模块
for mod_name in [
    'sklearn', 'sklearn.metrics',
    'pandas', 'pyarrow',
    'torch._dynamo', 'torch._dynamo.trace_rules', 'torch._dynamo.utils',
    'torch._dynamo._trace_wrapped_higher_order_op',
    'torch.compiler',
    'transformers.masking_utils',
    'transformers.image_utils',
    'transformers.processing_utils',
    'transformers.modeling_layers',
    'transformers.modeling_gguf_pytorch_utils'
]:
    sys.modules[mod_name] = FakeModule()

# 让torchvision完全不可用，而不是Mock它
sys.modules['torchvision'] = None

# 重写importlib.util.find_spec，让它对torchvision返回None
import importlib.util
original_find_spec = importlib.util.find_spec

def patched_find_spec(name, package=None):
    if name == 'torchvision' or name.startswith('torchvision.'):
        return None
    return original_find_spec(name, package)

importlib.util.find_spec = patched_find_spec

# 自定义模块查找器，自动处理所有transformers.integrations.*模块
class CustomMetaPathFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith('transformers.integrations.'):
            return self._create_spec(fullname)
        return None
    
    def _create_spec(self, fullname):
        import importlib.util
        spec = importlib.util.spec_from_loader(
            fullname,
            CustomLoader()
        )
        return spec

class CustomLoader:
    def create_module(self, spec):
        return FakeModule()
    
    def exec_module(self, module):
        pass

# 注册我们的自定义查找器
sys.meta_path.insert(0, CustomMetaPathFinder())

# 先创建基础的transformers.integrations模块
integrations_fake = FakeModule()
sys.modules['transformers.integrations'] = integrations_fake

# 第三步：导入torch和transformers
print("=" * 70)
print("   transformers 4.35.0 + Qwen2.5 测试")
print("=" * 70)

print("\n[1] 导入torch...")
import torch
print(f"✅ torch {torch.__version__}")

print("\n[2] 导入transformers...")
from transformers import AutoTokenizer, AutoModelForCausalLM
print(f"✅ transformers 导入成功")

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
