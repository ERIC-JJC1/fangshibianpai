#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLM 推理桥接脚本 - 在 LLM 环境中运行（numpy 1.x）
"""

import sys
import os
import json
import time
from datetime import datetime

# 添加路径
llm_gp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'LLM_GP_Project')
llm_gp_dir = os.path.abspath(llm_gp_dir)
sys.path.insert(0, llm_gp_dir)

# 全局服务实例（启动时加载一次）
_llm_service = None


def load_llm_service(model_path=None):
    """加载 LLM 服务（全局单例）"""
    global _llm_service
    
    if _llm_service is not None:
        return _llm_service
    
    from lora_discriminator_service import LoraDiscriminatorService
    
    if model_path is None:
        model_path = os.path.join(llm_gp_dir, 'checkpoints', 'contrastive_discriminator', 'best_model')
    
    print(f"[{datetime.now()}] 正在加载 LLM 服务...", file=sys.stderr)
    _llm_service = LoraDiscriminatorService(model_path)
    print(f"[{datetime.now()}] LLM 服务加载成功", file=sys.stderr)
    
    return _llm_service


def main():
    if len(sys.argv) < 3:
        print("用法: python llm_bridge_infer.py <request.json> <response.json>", file=sys.stderr)
        sys.exit(1)
    
    request_path = sys.argv[1]
    response_path = sys.argv[2]
    
    try:
        # 读取请求
        with open(request_path, 'r', encoding='utf-8') as f:
            request = json.load(f)
        
        prompts = request.get('prompts', [])
        model_path = request.get('model_path')
        max_len = request.get('max_len', 128)
        
        if not prompts:
            response = {
                'success': False,
                'error': 'prompts 不能为空',
                'scores': [],
                'converged_probs': [],
                'voltages': [],
                'inference_time_ms': 0
            }
        else:
            # 加载 LLM 服务
            start_time = time.time()
            service = load_llm_service(model_path)
            
            # 执行推理
            scores, converged_probs, voltages = service.predict(prompts, max_len=max_len)
            inference_time_ms = (time.time() - start_time) * 1000
            
            response = {
                'success': True,
                'error': None,
                'scores': [float(s) for s in scores],
                'converged_probs': [float(c) for c in converged_probs],
                'voltages': [float(v) for v in voltages],
                'device': str(service.device),
                'inference_time_ms': inference_time_ms
            }
        
        # 写入响应
        with open(response_path, 'w', encoding='utf-8') as f:
            json.dump(response, f, ensure_ascii=False, indent=2)
        
        print(f"[{datetime.now()}] 推理完成，结果已写入 {response_path}", file=sys.stderr)
        
    except Exception as e:
        error_msg = str(e)
        print(f"[{datetime.now()}] 错误: {error_msg}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
        
        response = {
            'success': False,
            'error': error_msg,
            'scores': [],
            'converged_probs': [],
            'voltages': [],
            'inference_time_ms': 0
        }
        
        with open(response_path, 'w', encoding='utf-8') as f:
            json.dump(response, f, ensure_ascii=False, indent=2)
        
        sys.exit(1)


if __name__ == "__main__":
    main()
