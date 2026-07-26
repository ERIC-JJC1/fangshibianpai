#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配电网检修任务编排系统旧应用入口。

LEGACY INTERFACE:
当前冻结主链路以 benchmark/evaluate_framework_upgrade.py 和
planner/local_execution_planner.py 为准。本文件保留早期搜索流程以兼容旧脚本。
其中 action tuple 中的 duration 来自 task["duration_h"]，是固定任务参数，
不是当前主问题中的优化变量。
"""

import os
import sys
import json
import logging
import random
import numpy as np
from datetime import datetime
from typing import Iterable, List, Sequence, Tuple

# 禁用matplotlib导入以避免numpy 2.x兼容性问题
os.environ['MPLBACKEND'] = 'Agg'

# 阻止pandapower导入plotting模块。
#
# GLM/Transformers 后端会通过 importlib 检查模块 __spec__。旧的 Mock
# matplotlib 会让 GLM sidecar 初始化失败；因此在需要真实 LLM 后端的评测
# 中可设置 DN_DISABLE_MATPLOTLIB_MOCK=1 跳过该兼容层。
if os.getenv("DN_DISABLE_MATPLOTLIB_MOCK", "0") != "1":
    from unittest.mock import Mock

    # 创建假的matplotlib和相关模块
    sys.modules['matplotlib'] = Mock()
    sys.modules['matplotlib.pyplot'] = Mock()
    sys.modules['matplotlib.rcsetup'] = Mock()
    sys.modules['matplotlib.colors'] = Mock()
    sys.modules['matplotlib.scale'] = Mock()
    sys.modules['matplotlib.ticker'] = Mock()
    sys.modules['matplotlib.transforms'] = Mock()
    sys.modules['matplotlib._path'] = Mock()
    sys.modules['matplotlib.backend_bases'] = Mock()
    sys.modules['seaborn'] = Mock()

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from utils.task_library import TaskLibrary
from task_env_yantian import GridMaintenanceEnvYantian, generate_yantian_maintenance_tasks
from utils.data_utils import load_network_data, validate_candidate_action
from utils.llm_context import (
    build_risk_context,
    compute_multihead_risk_assessment,
    compute_risk_assessment,
    render_risk_prompt,
)
from utils.security_utils import log_security_event
from utils.monitoring import monitor, monitored_task
from task_definition import (
    BENCHMARK_MODE,
    CALENDAR_TIME_SEMANTICS,
    DEFAULT_EVAL_WINDOW_DAYS,
    SEARCH_STEP_SEMANTICS,
    TARGET_HORIZON_DAYS,
    build_task_definition_metadata,
    calendar_slot_to_datetime_label,
    datetime_to_calendar_slot,
    describe_search_iterations,
    resolve_eval_window_days,
    resolve_planning_horizon_days,
)


def _resolve_repo_relative_path(path_value):
    """Resolve project-local paths relative to this file instead of cwd."""
    if not path_value:
        return path_value
    if os.path.isabs(path_value):
        return path_value
    module_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(module_dir, path_value))

class LLMForecastService:
    """LLM预测服务类"""
    
    def __init__(self, model_path="/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct", 
                 use_lora_finetuned=False,
                 lora_model_path="../LLM_GP_Project/checkpoints/contrastive_discriminator/best_model"):
        """
        初始化LLM预测服务
        
        Args:
            model_path: 基础模型路径
            use_lora_finetuned: 是否使用LoRA微调后的模型
            lora_model_path: LoRA微调模型路径
        """
        self.model_path = _resolve_repo_relative_path(model_path)
        self.use_lora_finetuned = use_lora_finetuned
        self.lora_model_path = _resolve_repo_relative_path(lora_model_path)
        self.load_data = None
        self.backend_available = False
        self.backend_name = "unavailable"
        self.backend_error = ""
        self.tokenizer = None
        self.model = None
        self.classifier = None
        self.regressor = None
        self.regressor_likelihood = None
        self.y_mean = 0
        self.y_std = 1
        self.device = None
        self.lora_service = None
        
        if use_lora_finetuned:
            self._init_lora_service()
        else:
            self.load_models()
    
    def set_load_data(self, load_data):
        """设置用于构造时序网况上下文的负荷数据。"""
        self.load_data = load_data or {}
    
    def is_available(self):
        """返回后端是否真正可用。"""
        return bool(self.backend_available)
    
    def _init_lora_service(self):
        """初始化LoRA微调后的判别器服务"""
        try:
            import sys
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'LLM_GP_Project'))
            
            metadata_path = os.path.join(self.lora_model_path, "model_metadata.json")
            metadata = {}
            if os.path.exists(metadata_path):
                try:
                    with open(metadata_path, "r", encoding="utf-8") as f:
                        metadata = json.load(f)
                except Exception:
                    metadata = {}
            backend_type = str(metadata.get("backend_type", "")).lower()
            base_model_hint = str(metadata.get("base_model_id", metadata.get("base_model_path", ""))).lower()
            if "glm4" in backend_type or "glm-4" in base_model_hint:
                # Some legacy DN modules mock matplotlib with unittest.mock.Mock to
                # avoid plotting imports. Transformers probes optional packages via
                # importlib and fails if such mocks have no __spec__. Clear only the
                # mocked plotting modules immediately before the GLM backend loads.
                for module_name in list(sys.modules):
                    if module_name == "matplotlib" or module_name.startswith("matplotlib.") or module_name == "seaborn":
                        module_obj = sys.modules.get(module_name)
                        if getattr(module_obj, "__spec__", None) is None:
                            sys.modules.pop(module_name, None)
                from llm_backends.glm4_backend import GLM4ProgressCriticBackend

                self.lora_service = GLM4ProgressCriticBackend(
                    self.lora_model_path,
                    base_model_path=metadata.get("base_model_path") or metadata.get("base_model_id"),
                )
                service_metadata = getattr(self.lora_service, "model_metadata", {}) or {}
                self.backend_name = str(
                    service_metadata.get("backend_type")
                    or metadata.get("backend_type")
                    or "glm4_9b_chat_hf_progress_critic"
                )
            else:
                from contrastive_discriminator_service import ContrastiveDiscriminatorService

                self.lora_service = ContrastiveDiscriminatorService(self.lora_model_path)
                service_metadata = getattr(self.lora_service, "model_metadata", {}) or {}
                self.backend_name = str(service_metadata.get("backend_type") or "lora_discriminator")
            self.backend_available = self.lora_service is not None
            self.backend_name = self.backend_name if self.backend_available else "unavailable"
            logging.info(f"LoRA微调模型加载成功: {self.lora_model_path}")
        except Exception as e:
            self.backend_error = str(e)
            logging.error(f"LoRA微调模型加载失败: {str(e)}")
            import traceback
            traceback.print_exc()
            self.lora_service = None
            self.backend_available = False
            self.backend_name = "unavailable"
    
    def load_models(self):
        """加载模型"""
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM
            
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            logging.info(f"使用设备: {self.device}")
            
            # 加载Tokenizer和Model
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # 使用float32和CPU以兼容各种环境
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path, trust_remote_code=True, torch_dtype=torch.float32
            )
            self.model.to(self.device)
            self.model.eval()
            
            # 加载训练好的分类器和回归器
            checkpoint_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'checkpoints')
            
            # 加载分类器
            classifier_path = os.path.join(checkpoint_dir, 'classifier_best.pth')
            if os.path.exists(classifier_path):
                from torch import nn
                class BinaryClassifier(nn.Module):
                    def __init__(self, input_dim):
                        super().__init__()
                        self.head = nn.Sequential(
                            nn.Linear(input_dim, 256),
                            nn.ReLU(),
                            nn.Dropout(0.2),
                            nn.Linear(256, 1),
                            nn.Sigmoid()
                        )
                    def forward(self, x):
                        return self.head(x).squeeze()
                
                self.classifier = BinaryClassifier(1536)  # Qwen2.5-1.5B的特征维度
                self.classifier.load_state_dict(torch.load(classifier_path, map_location=self.device))
                self.classifier.to(self.device)
                self.classifier.eval()
                logging.info(f"分类器加载成功: {classifier_path}")
            else:
                logging.warning(f"分类器文件不存在: {classifier_path}")
            
            # 加载回归器
            regressor_path = os.path.join(checkpoint_dir, 'qwen_dkl_v1.pth')
            if os.path.exists(regressor_path):
                import gpytorch
                class GPModel(gpytorch.models.ApproximateGP):
                    def __init__(self, inducing_points):
                        variational_distribution = gpytorch.variational.CholeskyVariationalDistribution(inducing_points.size(0))
                        variational_strategy = gpytorch.variational.VariationalStrategy(
                            self, inducing_points, variational_distribution, learn_inducing_locations=True
                        )
                        super().__init__(variational_strategy)
                        self.mean_module = gpytorch.means.ConstantMean()
                        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

                    def forward(self, x):
                        mean_x = self.mean_module(x)
                        covar_x = self.covar_module(x)
                        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)
                
                checkpoint = torch.load(regressor_path, map_location=self.device)
                self.y_mean = checkpoint.get('y_mean', 0)
                self.y_std = checkpoint.get('y_std', 1)
                
                # 使用dummy inducing points初始化模型
                dummy_inducing = torch.zeros(500, 1536).to(self.device)
                self.regressor = GPModel(dummy_inducing)
                self.regressor_likelihood = gpytorch.likelihoods.GaussianLikelihood()
                
                self.regressor.load_state_dict(checkpoint['model'])
                self.regressor_likelihood.load_state_dict(checkpoint['likelihood'])
                
                self.regressor.to(self.device)
                self.regressor_likelihood.to(self.device)
                self.regressor.eval()
                self.regressor_likelihood.eval()
                logging.info(f"回归器加载成功: {regressor_path}")
            else:
                logging.warning(f"回归器文件不存在: {regressor_path}")
            
            self.backend_available = bool(
                self.model is not None
                and self.tokenizer is not None
                and (self.classifier is not None or self.regressor is not None)
            )
            self.backend_name = "base_discriminator" if self.backend_available else "unavailable"
            logging.info("LLM模型加载成功")
        except Exception as e:
            self.backend_error = str(e)
            logging.error(f"LLM模型加载失败: {str(e)}")
            import traceback
            traceback.print_exc()
            self.backend_available = False
            self.backend_name = "unavailable"
    
    def extract_features(self, prompt):
        """提取特征"""
        try:
            import torch
            with torch.no_grad():
                inputs = self.tokenizer([prompt], return_tensors="pt", padding=True, truncation=True, max_length=128).to(self.model.device)
                outputs = self.model(**inputs, output_hidden_states=True)
                last_hidden = outputs.hidden_states[-1]
                mask = inputs.attention_mask.unsqueeze(-1)
                feats = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1)
                return feats.float().cpu()
        except Exception as e:
            logging.error(f"特征提取失败: {str(e)}")
            return None

    def extract_features_batch(self, prompts: Sequence[str]):
        """批量提取特征，减少逐候选推理开销。"""
        try:
            if not prompts:
                return None
            import torch
            with torch.no_grad():
                inputs = self.tokenizer(
                    list(prompts),
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=128,
                ).to(self.model.device)
                outputs = self.model(**inputs, output_hidden_states=True)
                last_hidden = outputs.hidden_states[-1]
                mask = inputs.attention_mask.unsqueeze(-1)
                feats = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1)
                return feats.float().cpu()
        except Exception as e:
            logging.error(f"批量特征提取失败: {str(e)}")
            return None
    
    def _normalize_request(self, request):
        if isinstance(request, dict):
            return {
                "task": request.get("task") or {},
                "time_slot": int(request.get("time_slot", 0)),
                "transfer_option": int(request.get("transfer_option", 0)),
                "scheduled_tasks": request.get("scheduled_tasks") or [],
                "overlap_intervals": request.get("overlap_intervals") or [],
                "last_risk_summary": request.get("last_risk_summary") or {},
                "planning_start_date": request.get("planning_start_date"),
                "validator_ok": bool(request.get("validator_ok", True)),
                "validator_reasons": request.get("validator_reasons") or [],
            }
        if isinstance(request, tuple):
            task = request[0]
            time_slot = int(request[1])
            transfer_option = int(request[2])
            scheduled_tasks = request[3] if len(request) > 3 else []
            overlap_intervals = request[4] if len(request) > 4 else []
            last_risk_summary = request[5] if len(request) > 5 else {}
            planning_start_date = request[6] if len(request) > 6 else None
            return {
                "task": task,
                "time_slot": time_slot,
                "transfer_option": transfer_option,
                "scheduled_tasks": scheduled_tasks or [],
                "overlap_intervals": overlap_intervals or [],
                "last_risk_summary": last_risk_summary or {},
                "planning_start_date": planning_start_date,
                "validator_ok": True,
                "validator_reasons": [],
            }
        raise TypeError(f"Unsupported LLM request type: {type(request)!r}")

    def _build_context(self, normalized_request):
        return build_risk_context(
            task=normalized_request["task"],
            time_slot=normalized_request["time_slot"],
            transfer_option=normalized_request["transfer_option"],
            load_data=self.load_data,
            planning_start_date=normalized_request.get("planning_start_date"),
            scheduled_tasks=normalized_request.get("scheduled_tasks") or [],
            overlap_intervals=normalized_request.get("overlap_intervals") or [],
            last_risk_summary=normalized_request.get("last_risk_summary") or {},
            validator_ok=bool(normalized_request.get("validator_ok", True)),
            validator_reasons=normalized_request.get("validator_reasons") or [],
        )

    def assess_candidates(self, requests: Sequence[dict | tuple]):
        """Return physics-aware risk assessments for candidate actions."""
        fallback_template = {
            "raw_score": 0.0,
            "converge_prob": 0.5,
            "predicted_voltage": 1.0,
            "predicted_voltage_risk": 0.3,
            "overload_risk": 0.4,
            "safety_score": 0.5,
            "severe_risk": False,
            "supports_physics_heads": False,
        }
        if not requests:
            return []
        try:
            normalized_requests = [self._normalize_request(request) for request in requests]
            contexts = [self._build_context(request) for request in normalized_requests]
            prompts = [render_risk_prompt(context) for context in contexts]

            if not self.backend_available:
                return [
                    {
                        **fallback_template,
                        **compute_risk_assessment(
                            context=context,
                            raw_score=0.0,
                            converge_prob=fallback_template["converge_prob"],
                            predicted_voltage=fallback_template["predicted_voltage"],
                            supports_physics_heads=False,
                        ),
                        "prompt": prompt,
                        "context": context,
                    }
                    for context, prompt in zip(contexts, prompts)
                ]

            if self.use_lora_finetuned and self.lora_service:
                structured_vectors = [context.get("structured", {}).get("numeric_vector", []) for context in contexts]
                head_outputs = self.lora_service.predict_heads(prompts, structured_features=structured_vectors)
                results = []
                if getattr(self.lora_service, "multihead_enabled", False):
                    for idx, (context, prompt) in enumerate(zip(contexts, prompts)):
                        assessment = compute_multihead_risk_assessment(
                            context=context,
                            total_head_score=float(head_outputs["raw_total_score"][idx]),
                            convergence_risk=float(head_outputs["convergence_risk"][idx]),
                            voltage_risk=float(head_outputs["voltage_risk"][idx]),
                            overload_risk=float(head_outputs["overload_risk"][idx]),
                            schedule_conflict_risk=float(head_outputs["schedule_conflict_risk"][idx]),
                        )
                        assessment["prompt"] = prompt
                        assessment["context"] = context
                        results.append(assessment)
                    return results

                scores, converged_probs, voltages = self.lora_service.predict(prompts)
                supports_physics_heads = bool(getattr(self.lora_service, "supports_physics_heads", True))
                for context, prompt, score, converged_prob, voltage in zip(
                    contexts,
                    prompts,
                    scores,
                    converged_probs,
                    voltages,
                ):
                    assessment = compute_risk_assessment(
                        context=context,
                        raw_score=float(score),
                        converge_prob=float(converged_prob),
                        predicted_voltage=float(voltage),
                        supports_physics_heads=supports_physics_heads,
                    )
                    assessment["prompt"] = prompt
                    assessment["context"] = context
                    results.append(assessment)
                return results

            features = self.extract_features_batch(prompts)
            if features is None:
                return [
                    {
                        **fallback_template,
                        **compute_risk_assessment(
                            context=context,
                            raw_score=0.0,
                            converge_prob=fallback_template["converge_prob"],
                            predicted_voltage=fallback_template["predicted_voltage"],
                            supports_physics_heads=False,
                        ),
                        "prompt": prompt,
                        "context": context,
                    }
                    for context, prompt in zip(contexts, prompts)
                ]

            import torch

            features_device = features.to(self.device)
            batch_size = int(features_device.shape[0])
            converge_probs = np.full(batch_size, 0.5, dtype=float)
            predicted_voltages = np.full(batch_size, 0.95, dtype=float)
            raw_scores = np.zeros(batch_size, dtype=float)

            if self.classifier:
                with torch.no_grad():
                    converge_probs = self.classifier(features_device).detach().cpu().numpy()

            converged_mask = converge_probs > 0.5
            if self.regressor and self.regressor_likelihood and converged_mask.any():
                import gpytorch
                with torch.no_grad(), gpytorch.settings.fast_pred_var():
                    observed_pred = self.regressor_likelihood(self.regressor(features_device[converged_mask]))
                    pred_norm = observed_pred.mean.detach().cpu().numpy()
                    denorm = pred_norm * self.y_std + self.y_mean
                    clipped = np.clip(denorm, 0.9, 1.05)
                    predicted_voltages[converged_mask] = clipped

            results = []
            for idx, (context, prompt, converge_prob, predicted_voltage) in enumerate(
                zip(contexts, prompts, converge_probs, predicted_voltages)
            ):
                voltage_risk = max(abs(float(predicted_voltage) - 1.0) - 0.01, 0.0) / 0.06
                raw_scores[idx] = float(converge_prob) - float(voltage_risk)
                assessment = compute_risk_assessment(
                    context=context,
                    raw_score=float(raw_scores[idx]),
                    converge_prob=float(converge_prob),
                    predicted_voltage=float(predicted_voltage),
                    supports_physics_heads=True,
                )
                assessment["prompt"] = prompt
                assessment["context"] = context
                results.append(assessment)
            return results
        except Exception as e:
            logging.error(f"批量预测失败: {str(e)}")
            results = []
            for request in requests:
                normalized = self._normalize_request(request)
                context = self._build_context(normalized)
                prompt = render_risk_prompt(context)
                assessment = compute_risk_assessment(
                    context=context,
                    raw_score=0.0,
                    converge_prob=0.5,
                    predicted_voltage=1.0,
                    supports_physics_heads=False,
                )
                assessment["prompt"] = prompt
                assessment["context"] = context
                results.append(assessment)
            return results

    def predict_grid_states(self, requests: Sequence[Tuple[dict, int, int]]):
        """Backward-compatible wrapper returning (converged, voltage, safety_score)."""
        assessments = self.assess_candidates(requests)
        return [
            (
                bool(item["converge_prob"] >= 0.5),
                float(item["predicted_voltage"]),
                float(item["safety_score"]),
            )
            for item in assessments
        ]
    
    def predict_grid_state(self, task, time_slot, transfer_option):
        """
        预测电网状态
        
        Args:
            task: 任务信息
            time_slot: 时间槽
            transfer_option: 转供方案
        
        Returns:
            预测结果: (是否收敛, 预测电压, 综合评分)
        """
        try:
            return self.predict_grid_states([(task, time_slot, transfer_option)])[0]
        except Exception as e:
            logging.error(f"预测失败: {str(e)}")
            logging.error(f"Task信息: {task}")
            logging.error(f"Time slot: {time_slot}, Transfer option: {transfer_option}")
            import traceback
            traceback_str = traceback.format_exc()
            logging.error(f"堆栈跟踪:\n{traceback_str}")
            return False, 1.0, 0.5

# 配置日志
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/main_application.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

LLM_RISK_BONUS_SCALE = 0.18
LLM_VETO_PENALTY = 0.4
LEGACY_CRITIC_CONFIDENCE_THRESHOLD = 0.62
LEGACY_CRITIC_VETO_CONFIDENCE_THRESHOLD = 0.78
CRITIC_V2_CONFIDENCE_THRESHOLD = 0.108
CRITIC_V2_VETO_CONFIDENCE_THRESHOLD = 0.88
CRITIC_PHYSICAL_RISK_THRESHOLD = 0.489
CRITIC_CONFLICT_ONLY_THRESHOLD = 0.70

class MaintenanceTaskSystem:
    """配电网检修任务编排系统"""
    
    def __init__(
        self,
        data_dir,
        use_lora_finetuned=False,
        lora_model_path="../LLM_GP_Project/checkpoints/contrastive_discriminator/best_model",
        enable_llm=True,
    ):
        """
        初始化系统
        
        Args:
            data_dir: 数据目录路径
            use_lora_finetuned: 是否使用LoRA微调后的模型
            lora_model_path: LoRA微调模型路径
            enable_llm: 是否启用LLM预测服务；批量测验时可关闭以避免重复加载大模型
        """
        self.data_dir = data_dir
        self.task_library = None
        self.env = None
        self.net = None
        self.feeders = None
        self.feeder_map = None
        self.inter_feeder_switch_map = None
        self.load_data = None
        self.llm_service = None
        self.enable_llm = enable_llm
        self.use_lora_finetuned = use_lora_finetuned
        self.lora_model_path = lora_model_path
        
        # 确保日志目录存在
        os.makedirs(os.path.join(data_dir, 'logs'), exist_ok=True)
        
        logger.info("初始化配电网检修任务编排系统")
        self._initialize_system()
        
        # 初始化LLM预测服务
        if self.enable_llm:
            try:
                self.llm_service = LLMForecastService(
                    use_lora_finetuned=use_lora_finetuned,
                    lora_model_path=lora_model_path,
                )
                self.llm_service.set_load_data(self.load_data)
                if not self.llm_service.is_available():
                    logger.warning("LLM/LoRA 后端不可用，自动退回纯规则/局部搜索模式")
                    self.llm_service = None
                else:
                    logger.info("LLM预测服务初始化成功")
            except Exception as e:
                logger.error(f"LLM预测服务初始化失败: {str(e)}")
                self.llm_service = None
        else:
            logger.info("LLM预测服务已禁用，当前使用纯规则/潮流批量测验模式")

    def _build_task_definition_metadata(self, eval_window_days=None, planning_horizon_days=None):
        return build_task_definition_metadata(
            eval_window_days=resolve_eval_window_days(eval_window_days=eval_window_days),
            planning_horizon_days=resolve_planning_horizon_days(
                planning_horizon_days=planning_horizon_days
            ),
        )

    def _task_planning_start_date(self, tasks):
        start_times = []
        for task in tasks or []:
            start_time = task.get("start_time")
            if not isinstance(start_time, str):
                continue
            try:
                start_times.append(datetime.strptime(start_time, "%Y-%m-%d %H:%M"))
            except ValueError:
                try:
                    start_times.append(datetime.strptime(start_time, "%Y-%m-%d"))
                except ValueError:
                    continue
        if not start_times:
            return "2025-05-01"
        return min(start_times).strftime("%Y-%m-%d")

    def _map_task_start_to_calendar_slot(self, task, env, preserve_day_only=False):
        original_start_time = task.get("start_time")
        base_slot = datetime_to_calendar_slot(
            original_start_time,
            planning_start_date=env.planning_start_date,
            eval_window_days=env.eval_window_days,
        )
        if preserve_day_only:
            day_idx = base_slot // env.slots_per_day
            day_start = day_idx * env.slots_per_day
            return day_start + random.randint(0, env.slots_per_day - 1)
        return base_slot

    def _build_overlap_intervals(self, other_tasks_times, assigned_time_slots):
        intervals = []
        for start, duration in other_tasks_times:
            if start is not None and duration is not None:
                intervals.append((int(start), int(duration)))
        for start, duration in assigned_time_slots.values():
            if start is not None and duration is not None:
                intervals.append((int(start), int(duration)))
        return intervals

    def _candidate_is_valid(self, task, start, duration, transfer, env, overlap_intervals):
        is_valid, _ = validate_candidate_action(
            task=task,
            start_slot=int(start),
            duration_h=int(duration),
            transfer_idx=int(transfer),
            total_slots=env.time_slots,
            overlap_intervals=overlap_intervals,
            net=self.net,
        )
        return bool(is_valid)

    def _assess_candidate_risk(self, task, start, duration, transfer, env, overlap_intervals):
        if not self.llm_service:
            return None
        validator_ok, validator_reasons = validate_candidate_action(
            task=task,
            start_slot=int(start),
            duration_h=int(duration),
            transfer_idx=int(transfer),
            total_slots=env.time_slots if env else None,
            overlap_intervals=list(overlap_intervals or []),
            net=self.net,
        )
        request = {
            "task": task,
            "time_slot": int(start),
            "transfer_option": int(transfer),
            "scheduled_tasks": [],
            "overlap_intervals": list(overlap_intervals),
            "last_risk_summary": env.last_reward_summary if env else {},
            "planning_start_date": env.planning_start_date if env else None,
            "validator_ok": validator_ok,
            "validator_reasons": validator_reasons,
        }
        assessment = self.llm_service.assess_candidates([request])[0]
        return assessment

    def _llm_risk_adjustment(self, assessment):
        if not assessment:
            return 0.0
        confidence = float(assessment.get("critic_confidence", abs(float(assessment.get("safety_score", 0.5)) - 0.5) * 2.0))
        score_semantics = str(assessment.get("score_semantics", "legacy"))
        if score_semantics == "critic_v2_multitask":
            if confidence < CRITIC_V2_CONFIDENCE_THRESHOLD:
                return 0.0
            converge_prob = float(assessment.get("converge_prob", 0.5))
            voltage_risk = float(assessment.get("predicted_voltage_risk", 0.0))
            overload_risk = float(assessment.get("overload_risk", 0.0))
            schedule_conflict_risk = float(assessment.get("schedule_conflict_risk", 0.0))
            physical_risk_max = float(
                assessment.get(
                    "physical_risk_max",
                    max(1.0 - converge_prob, voltage_risk, overload_risk),
                )
            )

            non_convergence_pressure = max(0.0, 0.515 - converge_prob)
            voltage_pressure = max(0.0, voltage_risk - 0.475)
            overload_pressure = max(0.0, overload_risk - 0.46)
            schedule_pressure = max(0.0, schedule_conflict_risk - CRITIC_CONFLICT_ONLY_THRESHOLD)
            risk_pressure = (
                1.10 * non_convergence_pressure
                + 0.95 * voltage_pressure
                + 1.00 * overload_pressure
                + 0.10 * schedule_pressure
            )
            should_intervene = (
                risk_pressure > 0.010
                and (
                    physical_risk_max >= CRITIC_PHYSICAL_RISK_THRESHOLD
                    or assessment.get("severe_risk", False)
                    or schedule_pressure > 0.0
                )
            )
            if not should_intervene:
                return 0.0

            adjustment = -confidence * (
                0.18 * non_convergence_pressure
                + 0.14 * voltage_pressure
                + 0.16 * overload_pressure
                + 0.02 * schedule_pressure
            )
            if (
                assessment.get("severe_risk", False)
                and confidence >= CRITIC_V2_VETO_CONFIDENCE_THRESHOLD
                and physical_risk_max >= 0.78
            ):
                adjustment -= LLM_VETO_PENALTY * (0.7 + 0.3 * confidence)
            return adjustment
        if confidence < LEGACY_CRITIC_CONFIDENCE_THRESHOLD:
            return 0.0
        if assessment.get("severe_risk", False) and confidence >= LEGACY_CRITIC_VETO_CONFIDENCE_THRESHOLD:
            return -LLM_VETO_PENALTY
        return (
            LLM_RISK_BONUS_SCALE * float(assessment.get("safety_score", 0.5) - 0.5)
            - 0.08 * float(assessment.get("predicted_voltage_risk", 0.0))
            - 0.10 * float(assessment.get("overload_risk", 0.0))
            - 0.04 * float(assessment.get("schedule_conflict_risk", 0.0))
        )

    def _write_run_summary_artifacts(self, summary_payload):
        json_path = os.path.join(self.data_dir, "planning_run_summary.json")
        markdown_path = os.path.join(self.data_dir, "planning_run_summary.md")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, ensure_ascii=False, indent=2)

        lines = [
            "# Planning Run Summary",
            "",
            f"- task_definition: `{summary_payload['task_definition']}`",
            f"- benchmark_mode: `{summary_payload['benchmark_mode']}`",
            f"- target_horizon_days: {summary_payload['target_horizon_days']}",
            f"- eval_window_days: {summary_payload['eval_window_days']}",
            f"- planning_horizon_days: {summary_payload['planning_horizon_days']}",
            f"- slots_per_day: {summary_payload['slots_per_day']}",
            f"- target_total_slots: {summary_payload['target_total_slots']}",
            f"- eval_total_slots: {summary_payload['eval_total_slots']}",
            f"- search_steps: {summary_payload['search_steps']}",
            f"- search_step_semantics: `{summary_payload['search_step_semantics']}`",
            f"- calendar_time_semantics: `{summary_payload['calendar_time_semantics']}`",
            f"- total_reward: {summary_payload['total_reward']:.4f}",
            f"- best_reward: {summary_payload['best_reward']:.4f}",
        ]
        if summary_payload.get("reward_summary"):
            reward_summary = summary_payload["reward_summary"]
            lines.extend(
                [
                    "",
                    "## Power Flow Summary",
                    "",
                    f"- successful_slots: {reward_summary.get('successful_slots')}",
                    f"- failed_slots: {reward_summary.get('failed_slots')}",
                    f"- total_voltage_violations: {reward_summary.get('total_voltage_violations')}",
                    f"- total_line_overloads: {reward_summary.get('total_line_overloads')}",
                    f"- max_line_loading: {reward_summary.get('max_line_loading')}",
                ]
            )
        with open(markdown_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        return json_path, markdown_path
    
    @monitored_task("系统初始化")
    def _initialize_system(self):
        """初始化系统组件"""
        try:
            # 加载网络数据
            logger.info("加载网络数据...")
            self.net, self.feeders, self.feeder_map, self.inter_feeder_switch_map, self.load_data = load_network_data(self.data_dir)
            
            if self.net is None:
                logger.error("网络数据加载失败，系统初始化失败")
                raise Exception("网络数据加载失败")
            
            logger.info(f"网络数据加载成功: {len(self.feeders)} 个馈线")
            
            # 初始化任务库
            logger.info("初始化任务库...")
            self.task_library = TaskLibrary(self.data_dir)
            logger.info(f"任务库初始化成功: {len(self.task_library.tasks)} 个任务")
            
        except Exception as e:
            logger.error(f"系统初始化失败: {str(e)}")
            log_security_event('ERROR', '系统初始化失败', {'error': str(e)})
            raise
    
    @monitored_task("生成检修任务")
    def generate_tasks(
        self,
        n_nodes=15,
        n_lines=30,
        n_switches=20,
        start_date="2025-05-01",
        planning_horizon_days=None,
        days_span=None,
    ):
        """
        生成检修任务
        
        Args:
            n_nodes: 节点检修任务数量
            n_lines: 线路检修任务数量
            n_switches: 开关检修任务数量
            start_date: 开始日期
            planning_horizon_days: 正式计划时间范围（天）
            days_span: planning_horizon_days 的兼容别名
        
        Returns:
            生成的任务列表
        """
        try:
            planning_days = resolve_planning_horizon_days(
                planning_horizon_days=planning_horizon_days,
                days_span=days_span,
            )
            logger.info(f"生成检修任务: {n_nodes}个节点, {n_lines}个线路, {n_switches}个开关")
            tasks = self.task_library.generate_tasks(
                n_nodes=n_nodes,
                n_lines=n_lines,
                n_switches=n_switches,
                start_date=start_date,
                planning_horizon_days=planning_days,
            )
            logger.info(f"任务生成完成: {len(tasks)} 个任务")
            return tasks
        except Exception as e:
            logger.error(f"任务生成失败: {str(e)}")
            log_security_event('ERROR', '任务生成失败', {'error': str(e)})
            return []
    
    def create_environment(self, tasks=None, eval_window_days=DEFAULT_EVAL_WINDOW_DAYS, planning_horizon_days=TARGET_HORIZON_DAYS):
        """
        创建检修任务环境
        
        Args:
            tasks: 初始任务列表，默认为任务库中的所有任务
        
        Returns:
            环境实例
        """
        try:
            if tasks is None:
                tasks = self.task_library.tasks
            
            logger.info(f"创建检修任务环境: {len(tasks)} 个任务")
            self.env = GridMaintenanceEnvYantian(
                data_dir=self.data_dir,
                initial_tasks=tasks,
                eval_window_days=eval_window_days,
                planning_horizon_days=planning_horizon_days,
                target_horizon_days=TARGET_HORIZON_DAYS,
            )
            logger.info(f"环境创建成功: {self.env.agent_num} 个智能体")
            return self.env
        except Exception as e:
            logger.error(f"环境创建失败: {str(e)}")
            log_security_event('ERROR', '环境创建失败', {'error': str(e)})
            return None
    
    def get_tasks(self, filters=None):
        """
        获取任务列表
        
        Args:
            filters: 过滤条件
        
        Returns:
            过滤后的任务列表
        """
        try:
            tasks = self.task_library.get_tasks(filters)
            logger.info(f"获取任务列表: {len(tasks)} 个任务")
            return tasks
        except Exception as e:
            logger.error(f"获取任务失败: {str(e)}")
            return []
    
    def update_task(self, task_id, updates):
        """
        更新任务
        
        Args:
            task_id: 任务ID
            updates: 更新内容
        
        Returns:
            是否更新成功
        """
        try:
            result = self.task_library.update_task(task_id, updates)
            if result:
                logger.info(f"任务更新成功: {task_id}")
            else:
                logger.warning(f"任务更新失败: {task_id}")
            return result
        except Exception as e:
            logger.error(f"任务更新失败: {str(e)}")
            return False
    
    def delete_task(self, task_id):
        """
        删除任务
        
        Args:
            task_id: 任务ID
        
        Returns:
            是否删除成功
        """
        try:
            result = self.task_library.delete_task(task_id)
            if result:
                logger.info(f"任务删除成功: {task_id}")
            else:
                logger.warning(f"任务删除失败: {task_id}")
            return result
        except Exception as e:
            logger.error(f"任务删除失败: {str(e)}")
            return False
    
    def export_tasks(self, output_path='task_library.csv'):
        """
        导出任务库
        
        Args:
            output_path: 输出文件路径
        
        Returns:
            是否导出成功
        """
        try:
            result = self.task_library.export_to_csv(output_path)
            if result:
                logger.info(f"任务库导出成功: {output_path}")
            else:
                logger.error("任务库导出失败")
            return result
        except Exception as e:
            logger.error(f"任务库导出失败: {str(e)}")
            return False
    
    def import_tasks(self, input_path):
        """
        导入任务库
        
        Args:
            input_path: 输入文件路径
        
        Returns:
            是否导入成功
        """
        try:
            result = self.task_library.import_from_csv(input_path)
            if result:
                logger.info(f"任务库导入成功: {input_path}")
            else:
                logger.error("任务库导入失败")
            return result
        except Exception as e:
            logger.error(f"任务库导入失败: {str(e)}")
            return False
    
    def get_statistics(self):
        """
        获取系统统计信息
        
        Returns:
            统计信息字典
        """
        try:
            stats = self.task_library.get_statistics()
            stats['feeders'] = len(self.feeders) if self.feeders else 0
            stats['nodes'] = len(self.net.bus) if self.net else 0
            stats['lines'] = len(self.net.line) if self.net else 0
            stats['switches'] = len(self.net.switch) if self.net else 0
            logger.info("获取系统统计信息成功")
            return stats
        except Exception as e:
            logger.error(f"获取统计信息失败: {str(e)}")
            return {}
    
    def _generate_maintenance_plan(self, tasks, planning_start_date="2025-05-01"):
        """
        生成检修任务清单
        
        Args:
            tasks: 任务列表
        """
        if not tasks:
            logger.error("没有任务数据，无法生成检修计划")
            return
        
        try:
            # 整理任务数据
            plan_data = []
            for task in tasks:
                plan_item = {
                    '任务ID': task.get('task_id'),
                    '任务类型': task.get('task_type'),
                    '设备ID': task.get('node_id') or task.get('line_id') or task.get('switch_id'),
                    '馈线ID': task.get('feeder_id'),
                    '区域ID': task.get('region_id'),
                    '优先级': task.get('priority'),
                    '原始开始时间': task.get('start_time'),
                    '计划日历槽位': task.get('assigned_time_idx'),
                    '计划开始时间': calendar_slot_to_datetime_label(
                        task.get('assigned_time_idx'),
                        planning_start_date=planning_start_date,
                    ) or task.get('start_time'),
                    '持续时间(小时)': task.get('duration') or task.get('duration_h'),
                    '转供方案': task.get('transfer_idx'),
                    '状态': task.get('status'),
                    '描述': task.get('desc')
                }
                plan_data.append(plan_item)
            
            # 导出为CSV
            import pandas as pd
            df = pd.DataFrame(plan_data)
            output_path = os.path.join(self.data_dir, 'maintenance_plan.csv')
            df.to_csv(output_path, index=False, encoding='utf-8-sig')
            
            # 按优先级排序并显示前10个任务
            df_sorted = df.sort_values('优先级')
            print("\n=== 检修任务清单（前10个任务）===")
            print(df_sorted.head(10).to_string(index=False))
            
            logger.info(f"检修任务清单生成成功: {output_path}")
            print(f"\n完整检修任务清单已导出至: {output_path}")
            
        except Exception as e:
            logger.error(f"生成检修任务清单失败: {str(e)}")
            print(f"生成检修任务清单失败: {str(e)}")
    
    @monitored_task("运行模拟")
    def run_simulation(
        self,
        tasks=None,
        search_steps=1000,
        steps=None,
        eval_window_days=DEFAULT_EVAL_WINDOW_DAYS,
        planning_horizon_days=TARGET_HORIZON_DAYS,
    ):
        """
        运行旧版检修计划搜索。

        LEGACY:
            该入口不是当前 canonical primary chain。当前冻结主链路请使用
            DN_Maintenance/benchmark/evaluate_framework_upgrade.py ->
            DN_Maintenance/planner/local_execution_planner.py。
            本函数中 action tuple 保留 (start, duration, transfer) 形态，
            其中 duration 是固定 task parameter，不是优化变量。
        
        Args:
            tasks: 任务列表
            search_steps: 搜索/优化迭代次数
            steps: search_steps 的兼容别名
            eval_window_days: 当前代理 benchmark 的评测窗口
            planning_horizon_days: 正式计划时间范围
        
        Returns:
            模拟结果
        """
        try:
            if steps is not None:
                search_steps = steps

            env = self.create_environment(
                tasks,
                eval_window_days=eval_window_days,
                planning_horizon_days=planning_horizon_days,
            )
            if env is None:
                return None
            
            logger.info(
                "开始旧版候选搜索: %s 次搜索迭代, 评测窗口=%s天",
                search_steps,
                env.eval_window_days,
            )
            obs, state = env.reset()
            total_reward = 0
            best_reward = float('-inf')
            best_tasks = None
            
            # 记录奖励变化
            reward_history = []
            cumulative_reward_history = []
            
            # 初始化Q-table用于简单的Q-learning
            q_table = {}
            learning_rate = 0.1
            discount_factor = 0.9
            exploration_rate = 1.0
            max_exploration_rate = 1.0
            min_exploration_rate = 0.01
            exploration_decay_rate = 0.001  # 减缓衰减速度，适应更多步数
            
            for search_step_idx in range(search_steps):
                # 生成动作（使用Q-learning算法）
                actions = []
                # 记录已分配的时间槽，用于冲突检测
                assigned_time_slots = {}
                
                for agent_id in range(env.agent_num):
                    region_tasks = [t for t in env.tasks if t.get('region_id') == agent_id]
                    agent_actions = []
                    
                    for task in region_tasks:
                        # 获取当前状态，包括其他任务的时间安排
                        # 收集其他任务的时间信息
                        other_tasks_times = []
                        for other_task in env.tasks:
                            if other_task.get('task_id') != task.get('task_id'):
                                assigned_time = other_task.get('assigned_time_idx')
                                assigned_duration = other_task.get('duration')
                                if assigned_time is not None and assigned_duration is not None:
                                    other_tasks_times.append((assigned_time, assigned_duration))
                        
                        # 构建状态表示，包括其他任务的时间安排
                        task_state = (task.get('task_id'), task.get('priority'), task.get('region_id'), tuple(sorted(other_tasks_times)))
                        
                        # 获取可用的转供方案数量
                        transfer_options = task.get('transfer_options', [])
                        num_transfer_options = len(transfer_options)
                        
                        # 获取任务优先级
                        priority = task.get('priority', 1)
                        # 获取任务原始计划时间
                        original_start_time = task.get('start_time')
                        
                        # 根据优先级确定时间槽选择范围
                        if priority == 1:
                            start = self._map_task_start_to_calendar_slot(task, env)
                        elif priority == 2:
                            start = self._map_task_start_to_calendar_slot(task, env, preserve_day_only=True)
                        else:
                            start = random.randint(0, env.time_slots - 1)
                        
                        # 探索与利用
                        if random.uniform(0, 1) < exploration_rate:
                            # 探索由RL自身负责，不再让LLM承担探索噪声排序。
                            candidate_actions = []
                            for _ in range(10):
                                # 根据优先级调整时间槽选择
                                if priority == 1:
                                    current_start = self._map_task_start_to_calendar_slot(task, env)
                                elif priority == 2:
                                    current_start = self._map_task_start_to_calendar_slot(
                                        task,
                                        env,
                                        preserve_day_only=True,
                                    )
                                else:
                                    current_start = random.randint(0, env.time_slots - 1)

                                # Legacy action tuple keeps duration for env compatibility.
                                # duration is fixed task input, not an optimized variable.
                                # Legacy action tuple keeps duration for env compatibility.
                                # duration is fixed task input, not an optimized variable.
                                duration = task.get('duration_h', 4)
                                transfer = random.randint(0, max(0, num_transfer_options - 1))

                                overlap_intervals = self._build_overlap_intervals(other_tasks_times, assigned_time_slots)
                                if self._candidate_is_valid(task, current_start, duration, transfer, env, overlap_intervals):
                                    candidate_actions.append((current_start, duration, transfer))

                            if candidate_actions:
                                start, duration, transfer = random.choice(candidate_actions)
                            else:
                                if priority == 1 and original_start_time:
                                    start = self._map_task_start_to_calendar_slot(task, env)
                                elif priority == 2 and original_start_time:
                                    start = self._map_task_start_to_calendar_slot(
                                        task,
                                        env,
                                        preserve_day_only=True,
                                    )
                                else:
                                    start = random.randint(0, env.time_slots - 1)
                                duration = task.get('duration_h', 4)
                                transfer = random.randint(0, max(0, num_transfer_options - 1))
                        else:
                            # 利用：选择Q值最高的动作，优先选择无冲突的
                            if task_state not in q_table:
                                q_table[task_state] = {}
                            
                            best_action = None
                            best_q = float('-inf')
                            best_conflict_free_action = None
                            best_conflict_free_q = float('-inf')
                            
                            # 尝试多个可能的动作
                            for _ in range(10):  # 尝试更多动作以找到无冲突的
                                # 根据优先级调整时间槽选择
                                if priority == 1:
                                    current_start = self._map_task_start_to_calendar_slot(task, env)
                                elif priority == 2:
                                    current_start = self._map_task_start_to_calendar_slot(
                                        task,
                                        env,
                                        preserve_day_only=True,
                                    )
                                else:
                                    current_start = random.randint(0, env.time_slots - 1)
                                
                                # Legacy action tuple keeps duration for env compatibility.
                                # duration is fixed task input, not an optimized variable.
                                duration = task.get('duration_h', 4)
                                transfer = random.randint(0, max(0, num_transfer_options - 1))
                                action_key = (current_start, duration, transfer)
                                
                                if action_key not in q_table[task_state]:
                                    q_table[task_state][action_key] = 0
                                
                                q_value = q_table[task_state][action_key]

                                overlap_intervals = self._build_overlap_intervals(other_tasks_times, assigned_time_slots)
                                has_conflict = not self._candidate_is_valid(
                                    task,
                                    current_start,
                                    duration,
                                    transfer,
                                    env,
                                    overlap_intervals,
                                )
                                if self.llm_service and not has_conflict:
                                    assessment = self._assess_candidate_risk(
                                        task=task,
                                        start=current_start,
                                        duration=duration,
                                        transfer=transfer,
                                        env=env,
                                        overlap_intervals=overlap_intervals,
                                    )
                                    q_value += self._llm_risk_adjustment(assessment)

                                if q_value > best_q:
                                    best_q = q_value
                                    best_action = (current_start, duration, transfer)
                                
                                if not has_conflict and q_value > best_conflict_free_q:
                                    best_conflict_free_q = q_value
                                    best_conflict_free_action = (current_start, duration, transfer)
                            
                            # 优先选择无冲突的动作
                            if best_conflict_free_action:
                                start, duration, transfer = best_conflict_free_action
                            elif best_action:
                                start, duration, transfer = best_action
                            else:
                                if priority == 1 and original_start_time:
                                    start = self._map_task_start_to_calendar_slot(task, env)
                                elif priority == 2 and original_start_time:
                                    start = self._map_task_start_to_calendar_slot(
                                        task,
                                        env,
                                        preserve_day_only=True,
                                    )
                                else:
                                    start = random.randint(0, env.time_slots - 1)
                                duration = task.get('duration_h', 4)
                                transfer = random.randint(0, max(0, num_transfer_options - 1))
                        
                        # 记录已分配的时间槽
                        assigned_time_slots[task.get('task_id')] = (start, duration)
                        agent_actions.append((start, duration, transfer))
                    actions.append(agent_actions)
                
                print(f"\n=== 搜索迭代 {search_step_idx + 1}/{search_steps} ===")
                print(f"执行动作: 为 {len(actions)} 个智能体分配任务")
                print(f"探索率: {exploration_rate:.4f}")
                
                try:
                    reward, done, info = env.step(actions)
                    total_reward += reward
                    
                    # 更新Q-table
                    for agent_id in range(env.agent_num):
                        region_tasks = [t for t in env.tasks if t.get('region_id') == agent_id]
                        if len(region_tasks) > 0 and len(actions) > agent_id:
                            agent_actions = actions[agent_id]
                            for i, task in enumerate(region_tasks):
                                if i < len(agent_actions):
                                    start, duration, transfer = agent_actions[i]
                                    
                                    # 构建与动作生成时相同的状态表示
                                    other_tasks_times = []
                                    for other_task in env.tasks:
                                        if other_task.get('task_id') != task.get('task_id'):
                                            assigned_time = other_task.get('assigned_time_idx')
                                            assigned_duration = other_task.get('duration')
                                            if assigned_time is not None and assigned_duration is not None:
                                                other_tasks_times.append((assigned_time, assigned_duration))
                                    
                                    task_state = (task.get('task_id'), task.get('priority'), task.get('region_id'), tuple(sorted(other_tasks_times)))
                                    # Legacy q-like key includes duration only because the env API
                                    # accepts (start, duration, transfer). The duration value is fixed
                                    # from task input and is not optimized by the current main problem.
                                    action_key = (start, duration, transfer)
                                    
                                    if task_state not in q_table:
                                        q_table[task_state] = {}
                                    if action_key not in q_table[task_state]:
                                        q_table[task_state][action_key] = 0
                                    
                                    # 更新Q值
                                    old_q = q_table[task_state][action_key]
                                    # 这里简化处理，使用当前奖励作为未来奖励的估计
                                    new_q = old_q + learning_rate * (reward - old_q)
                                    q_table[task_state][action_key] = new_q
                    
                    # 记录最佳结果
                    if reward > best_reward:
                        best_reward = reward
                        best_tasks = [dict(t) for t in env.tasks]
                        print(f"🎉 发现更好的方案！奖励: {reward:.2f}")
                    
                    # 记录奖励
                    reward_history.append(reward)
                    cumulative_reward_history.append(total_reward)
                    
                    # 每一步都显示奖励信息
                    logger.info(
                        "搜索迭代: %s, 当前奖励: %s, 累计奖励: %s",
                        search_step_idx + 1,
                        reward,
                        total_reward,
                    )
                    print(
                        f"搜索迭代 {search_step_idx + 1} 完成，奖励: {reward:.2f}, 累计奖励: {total_reward:.2f}"
                    )
                    
                    # 衰减探索率
                    exploration_rate = min_exploration_rate + \
                        (max_exploration_rate - min_exploration_rate) * \
                        np.exp(-exploration_decay_rate * search_step_idx)
                    
                except Exception as e:
                    print(f"搜索迭代 {search_step_idx + 1} 执行失败: {str(e)}")
                    logger.error(f"搜索迭代 {search_step_idx + 1} 执行失败: {str(e)}")
                    continue
            
            # 生成检修任务清单
            print("\n=== 生成检修任务清单 ===")
            self._generate_maintenance_plan(best_tasks, planning_start_date=env.planning_start_date)
            
            # 记录奖励历史到CSV文件
            import pandas as pd
            run_metadata = {
                **self._build_task_definition_metadata(
                    eval_window_days=env.eval_window_days,
                    planning_horizon_days=env.planning_horizon_days,
                ),
                **describe_search_iterations(search_steps),
                "planning_start_date": env.planning_start_date,
            }
            reward_df = pd.DataFrame({
                'search_step': range(1, len(reward_history) + 1),
                'reward': reward_history,
                'cumulative_reward': cumulative_reward_history,
                'eval_window_days': env.eval_window_days,
                'planning_horizon_days': env.planning_horizon_days,
                'search_step_semantics': SEARCH_STEP_SEMANTICS,
                'calendar_time_semantics': CALENDAR_TIME_SEMANTICS,
            })
            reward_file = os.path.join(self.data_dir, 'reward_history.csv')
            reward_df.to_csv(reward_file, index=False, encoding='utf-8-sig')
            print(f"\n奖励历史已保存至: {reward_file}")
            
            # 记录详细的任务安排和奖励信息
            detailed_records = []
            for i, (search_step, reward) in enumerate(zip(range(1, len(reward_history) + 1), reward_history)):
                if not pd.isna(reward):
                    task_assignments = []
                    for task in env.tasks:
                        task_info = {
                            'task_id': task.get('task_id'),
                            'task_type': task.get('task_type'),
                            'element_id': task.get('node_id') or task.get('line_id') or task.get('switch_id'),
                            'feeder_id': task.get('feeder_id'),
                            'priority': task.get('priority'),
                            'original_start_time': task.get('start_time'),
                            'assigned_calendar_slot': task.get('assigned_time_idx'),
                            'assigned_start_time': calendar_slot_to_datetime_label(
                                task.get('assigned_time_idx'),
                                planning_start_date=env.planning_start_date,
                            ),
                            'duration': task.get('duration') or task.get('duration_h'),
                            'transfer_option': task.get('transfer_idx'),
                            'status': task.get('status')
                        }
                        task_assignments.append(task_info)
                    
                    record = {
                        'search_step': search_step,
                        'reward': reward,
                        'cumulative_reward': cumulative_reward_history[i] if i < len(cumulative_reward_history) else None,
                        'search_step_semantics': SEARCH_STEP_SEMANTICS,
                        'calendar_time_semantics': CALENDAR_TIME_SEMANTICS,
                        'tasks': str(task_assignments)
                    }
                    detailed_records.append(record)
            
            # 保存详细记录
            if detailed_records:
                detailed_df = pd.DataFrame(detailed_records)
                detailed_file = os.path.join(self.data_dir, 'detailed_reward_records.csv')
                detailed_df.to_csv(detailed_file, index=False, encoding='utf-8-sig')
                print(f"详细奖励记录已保存至: {detailed_file}")
            
            logger.info(f"模拟完成，总奖励: {total_reward}, 最佳奖励: {best_reward}")
            print(f"\n=== 模拟完成 ===")
            print(f"总奖励: {total_reward:.2f}")
            print(f"最佳奖励: {best_reward:.2f}")
            print(f"搜索迭代步数: {search_steps}")
            print(f"最终探索率: {exploration_rate:.4f}")

            summary_payload = {
                **run_metadata,
                "total_reward": float(total_reward),
                "best_reward": float(best_reward),
                "done": True,
                "reward_summary": env.last_reward_summary,
            }
            summary_json, summary_markdown = self._write_run_summary_artifacts(summary_payload)
            print(f"规划结果摘要已保存至: {summary_json}")
            print(f"规划结果报告已保存至: {summary_markdown}")
            
            return {
                **summary_payload,
                'total_reward': total_reward,
                'best_reward': best_reward,
                'steps': search_steps,
                'search_steps': search_steps,
                'done': True,
                'reward_history': reward_history,
                'cumulative_reward_history': cumulative_reward_history,
                'best_tasks': best_tasks,
                'reward_history_path': reward_file,
                'summary_json_path': summary_json,
                'summary_markdown_path': summary_markdown,
            }
        except Exception as e:
            logger.error(f"模拟运行失败: {str(e)}")
            print(f"模拟运行失败: {str(e)}")
            return None

def main():
    """主函数"""
    data_dir = os.path.dirname(os.path.abspath(__file__))
    
    try:
        # 记录系统状态
        monitor.log_system_status()
        monitor.log_health_check()
        
        # 初始化系统
        system = MaintenanceTaskSystem(data_dir)
        
        # 生成任务
        print("\n=== 生成检修任务 ===")
        tasks = system.generate_tasks(
            n_nodes=1,
            n_lines=1,
            n_switches=0,
            start_date="2025-05-01",
            planning_horizon_days=TARGET_HORIZON_DAYS,
        )
        print(f"生成了 {len(tasks)} 个检修任务")
        
        # 查看统计信息
        print("\n=== 系统统计信息 ===")
        stats = system.get_statistics()
        for key, value in stats.items():
            if isinstance(value, dict):
                print(f"{key}:")
                for sub_key, sub_value in value.items():
                    print(f"  {sub_key}: {sub_value}")
            else:
                print(f"{key}: {value}")
        
        # 运行模拟
        print("\n=== 运行模拟 ===")
        result = system.run_simulation(search_steps=100)
        if result:
            print(
                f"模拟结果: 总奖励={result['total_reward']}, 搜索迭代={result['search_steps']}, 完成={result['done']}"
            )
        
        # 导出任务库
        print("\n=== 导出任务库 ===")
        output_path = os.path.join(data_dir, 'task_library.csv')
        success = system.export_tasks(output_path)
        if success:
            print(f"任务库导出成功: {output_path}")
        
        # 再次记录系统状态
        monitor.log_system_status()
        monitor.log_health_check()
        
        print("\n系统运行完成！")
        
    except Exception as e:
        logger.error(f"系统运行失败: {str(e)}")
        print(f"系统运行失败: {str(e)}")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
