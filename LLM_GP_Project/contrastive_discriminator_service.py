#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
对比学习微调后的判别器推理服务
"""

import os
import json
import sys
import types
import importlib.machinery

import torch


def _install_sklearn_metrics_stub_if_needed():
    """Keep inference usable when an unrelated local sklearn wheel is ABI-broken."""
    try:
        from sklearn.metrics import roc_curve as _roc_curve  # noqa: F401
        return
    except Exception:
        sklearn = types.ModuleType("sklearn")
        sklearn.__spec__ = importlib.machinery.ModuleSpec("sklearn", loader=None)
        metrics = types.ModuleType("sklearn.metrics")
        metrics.__spec__ = importlib.machinery.ModuleSpec("sklearn.metrics", loader=None)

        def roc_curve(*args, **kwargs):
            raise RuntimeError("roc_curve stub should not be called during critic inference")

        metrics.roc_curve = roc_curve
        sklearn.metrics = metrics
        sys.modules["sklearn"] = sklearn
        sys.modules["sklearn.metrics"] = metrics


_install_sklearn_metrics_stub_if_needed()

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import numpy as np

from critic_model import (
    CriticV2MultiHead,
    LegacyContrastiveDiscriminator,
    load_legacy_heads_state,
    load_v2_heads_state,
)
from DN_Maintenance.utils.llm_context import structured_numeric_dim


def _resolve_local_model_path(path_value):
    """Resolve checkpoint paths relative to this module instead of cwd."""
    if not path_value:
        return path_value
    if os.path.isabs(path_value):
        return path_value
    cwd_candidate = os.path.abspath(path_value)
    if os.path.exists(cwd_candidate):
        return cwd_candidate
    module_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(module_dir, path_value))


def _looks_like_local_path(path_value):
    if not path_value:
        return False
    return os.path.isabs(path_value) or path_value.startswith(".") or os.sep in path_value


def _load_adapter_base_model_hint(model_path):
    adapter_config_path = os.path.join(model_path, "adapter_config.json")
    if not os.path.exists(adapter_config_path):
        return None
    try:
        with open(adapter_config_path, "r", encoding="utf-8") as f:
            adapter_config = json.load(f)
        return adapter_config.get("base_model_name_or_path")
    except Exception:
        return None


def _iter_existing_snapshot_dirs(root_path):
    """Yield common HuggingFace snapshot dirs under a local cache root."""
    if not root_path or not os.path.isdir(root_path):
        return
    snapshots_dir = os.path.join(root_path, "snapshots")
    if os.path.isdir(snapshots_dir):
        for name in sorted(os.listdir(snapshots_dir)):
            candidate = os.path.join(snapshots_dir, name)
            if os.path.isdir(candidate):
                yield candidate
    yield root_path


def _resolve_base_model_path(model_path, model_metadata, explicit_base_model_path=None):
    """Resolve the Qwen base model without handing stale absolute paths to transformers.

    Older checkpoints store the training machine path in adapter_config.json. Newer
    transformers versions reject that missing absolute path before trying any
    fallback. We therefore resolve a real local path first, and only allow remote
    repo ids when explicitly requested.
    """
    env_candidates = [
        os.getenv("YANTIAN402_QWEN_BASE_MODEL"),
        os.getenv("QWEN_BASE_MODEL_PATH"),
        os.getenv("YANTIAN402_BASE_MODEL_PATH"),
    ]
    candidate_values = [
        explicit_base_model_path,
        *(env_candidates),
        model_metadata.get("base_model_path"),
        model_metadata.get("base_model_id"),
        _load_adapter_base_model_hint(model_path),
        "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct",
        "/home/research/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct",
        "/home/research/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct",
        "/home/wzseu/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct",
    ]

    missing_local = []
    remote_repo_id = None
    for raw_value in candidate_values:
        if not raw_value:
            continue
        value = str(raw_value).strip()
        if not value:
            continue
        if _looks_like_local_path(value):
            resolved = _resolve_local_model_path(value)
            for snapshot_candidate in _iter_existing_snapshot_dirs(resolved):
                if os.path.exists(os.path.join(snapshot_candidate, "config.json")):
                    return snapshot_candidate
            missing_local.append(resolved)
            continue
        remote_repo_id = remote_repo_id or value

    if remote_repo_id and os.getenv("YANTIAN402_ALLOW_REMOTE_MODEL", "0") == "1":
        return remote_repo_id

    message = [
        "Qwen/default critic base model is not available locally.",
        "Set YANTIAN402_QWEN_BASE_MODEL or QWEN_BASE_MODEL_PATH to a local Qwen2.5-1.5B-Instruct directory.",
        "For online HuggingFace/modelscope loading, set YANTIAN402_ALLOW_REMOTE_MODEL=1 explicitly.",
    ]
    if missing_local:
        message.append("Checked local paths:")
        message.extend(f"  - {p}" for p in missing_local)
    if remote_repo_id:
        message.append(f"Remote repo id candidate was '{remote_repo_id}', but remote loading is disabled by default.")
    raise RuntimeError("\n".join(message))


class ContrastiveDiscriminatorService:
    """对比学习判别器推理服务"""
    
    def __init__(self, model_path, base_model_path=None):
        """
        初始化服务
        Args:
            model_path: 对比学习微调后的模型路径
            base_model_path: 基础模型路径（可选，默认与训练时相同）
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🔥 正在使用设备: {self.device}")
        model_path = _resolve_local_model_path(model_path)
        self.model_path = model_path
        self.model_metadata = {
            "dataset_format": "legacy_contrastive",
            "supports_physics_heads": True,
            "score_semantics": "convergence_voltage_quality",
            "use_multihead_risk": False,
        }
        self._load_model_metadata(model_path)
        
        # 默认基础模型路径；非 Qwen adapter 可在 model_metadata.json 写入
        # base_model_path/base_model_id。旧 adapter_config 中的训练机绝对路径
        # 只作为候选，不存在时不会直接传给 transformers。
        base_model_path = _resolve_base_model_path(model_path, self.model_metadata, base_model_path)
        self.base_model_path = base_model_path
        
        # 加载tokenizer
        print(f"📄 加载tokenizer: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # 加载基础模型 + LoRA权重
        print(f"🤖 加载模型: {base_model_path}")
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32
        )
        base_model = base_model.to(self.device)
        
        print(f"🔧 加载LoRA权重: {model_path}")
        self.base_model = PeftModel.from_pretrained(base_model, model_path)
        self.base_model.eval()
        
        self.use_multihead_risk = bool(self.model_metadata.get("use_multihead_risk", False))
        self.structured_dim = int(self.model_metadata.get("structured_dim", structured_numeric_dim()))

        # 创建完整模型
        if self.use_multihead_risk:
            self.model = CriticV2MultiHead(self.base_model, structured_dim=self.structured_dim)
        else:
            self.model = LegacyContrastiveDiscriminator(self.base_model)
        self.model = self.model.to(self.device)
        
        # 加载评分头权重
        heads_path = os.path.join(model_path, "heads.pth")
        if os.path.exists(heads_path):
            print(f"📦 加载评分头: {heads_path}")
            heads_state = torch.load(heads_path, map_location=self.device)
            if self.use_multihead_risk:
                load_v2_heads_state(self.model, heads_state)
            else:
                load_legacy_heads_state(self.model, heads_state)
        
        self.model.eval()
        print("✅ 对比学习判别器服务初始化完成")

    def _load_model_metadata(self, model_path):
        metadata_path = os.path.join(model_path, "model_metadata.json")
        if not os.path.exists(metadata_path):
            return
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                self.model_metadata.update(loaded)
        except Exception as exc:
            print(f"⚠️ 读取模型元数据失败: {exc}")

    @property
    def supports_physics_heads(self):
        return bool(self.model_metadata.get("supports_physics_heads", True))

    @property
    def multihead_enabled(self):
        return bool(self.use_multihead_risk)

    def _encode(self, prompts, max_len=128):
        encodings = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors='pt'
        )
        input_ids = encodings['input_ids'].to(self.device)
        attention_mask = encodings['attention_mask'].to(self.device)
        return input_ids, attention_mask

    def predict_heads(self, prompts, structured_features=None, max_len=128):
        if isinstance(prompts, str):
            prompts = [prompts]
        input_ids, attention_mask = self._encode(prompts, max_len=max_len)
        if self.multihead_enabled:
            if structured_features is None:
                structured_features = [[0.0] * self.structured_dim for _ in prompts]
            structured_tensor = torch.tensor(structured_features, dtype=torch.float32, device=self.device)
            with torch.no_grad():
                outputs = self.model(input_ids, attention_mask, structured_tensor)
            return {
                "raw_total_score": outputs["total_score"].detach().cpu().numpy(),
                "convergence_risk": outputs["convergence_risk"].detach().cpu().numpy(),
                "voltage_risk": outputs["voltage_risk"].detach().cpu().numpy(),
                "overload_risk": outputs["overload_risk"].detach().cpu().numpy(),
                "schedule_conflict_risk": outputs["schedule_conflict_risk"].detach().cpu().numpy(),
            }

        with torch.no_grad():
            _, scores, converged_probs, voltages = self.model(input_ids, attention_mask)
        scores_np = scores.cpu().numpy()
        converged_np = converged_probs.cpu().numpy()
        voltages_np = voltages.cpu().numpy()
        if not self.supports_physics_heads:
            converged_np = np.full_like(scores_np, 0.5, dtype=float)
            voltages_np = np.full_like(scores_np, 1.0, dtype=float)
        return {
            "raw_total_score": scores_np,
            "converged_prob": converged_np,
            "predicted_voltage": voltages_np,
        }
    
    def predict(self, prompts, max_len=128):
        """
        批量预测
        Args:
            prompts: 提示文本列表
            max_len: 最大序列长度
        Returns:
            scores: 综合评分列表
            converged_probs: 收敛概率列表
            voltages: 电压预测列表
        """
        outputs = self.predict_heads(prompts, structured_features=None, max_len=max_len)
        scores_np = outputs["raw_total_score"]
        if self.multihead_enabled:
            converged_np = 1.0 - outputs["convergence_risk"]
            voltages_np = 1.0 - 0.08 * outputs["voltage_risk"]
        else:
            converged_np = outputs["converged_prob"]
            voltages_np = outputs["predicted_voltage"]
        return (
            scores_np,
            converged_np,
            voltages_np,
        )
    
    def predict_single(self, prompt, max_len=128):
        """
        单个预测
        Args:
            prompt: 提示文本
            max_len: 最大序列长度
        Returns:
            score: 综合评分
            converged_prob: 收敛概率
            voltage: 电压预测
        """
        scores, converged_probs, voltages = self.predict([prompt], max_len)
        return float(scores[0]), float(converged_probs[0]), float(voltages[0])


if __name__ == "__main__":
    # 测试代码
    import sys
    
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
    else:
        model_path = "checkpoints/contrastive_discriminator/best_model"
    
    if not os.path.exists(model_path):
        print(f"❌ 模型路径不存在: {model_path}")
        print("请先运行 train_contrastive_discriminator.py 训练模型")
        sys.exit(1)
    
    service = ContrastiveDiscriminatorService(model_path)
    
    # 测试样本
    test_prompts = [
        "Grid:Load=0.62x,PV=0.90x || TT001:Line_94(Len:0.3km,R:0.04,Fdr2) || ActT001:Close_Tie_144",
        "Grid:Load=0.66x,PV=0.80x || TT001:Line_22(Len:0.3km,R:0.05,Fdr2) & TT002:Line_47(Len:1.5km,R:0.25,Fdr1) || ActT001:Close_Tie_48 & ActT002:Close_Tie_107"
    ]
    
    print("\n🔍 测试预测:")
    scores, converged_probs, voltages = service.predict(test_prompts)
    
    for i, prompt in enumerate(test_prompts):
        print(f"\n样本 {i+1}:")
        print(f"  Prompt: {prompt[:80]}...")
        print(f"  Score: {scores[i]:.4f}")
        print(f"  Converged: {converged_probs[i]:.4f}")
        print(f"  Voltage: {voltages[i]:.4f}")
