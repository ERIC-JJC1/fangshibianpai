#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLM 桥接请求脚本 - 在 Grid 环境中运行（numpy 2.x）
调用独立 LLM 环境脚本进行推理
"""

import subprocess
import json
import tempfile
import os
import sys
from typing import List, Tuple, Optional
from datetime import datetime


def call_llm_inference(
    prompts: List[str],
    model_path: Optional[str] = None,
    max_len: int = 128,
    timeout: int = 300
) -> Tuple[List[float], List[float], List[float]]:
    """
    从 Grid 环境调用 LLM 推理（跨环境）
    
    Args:
        prompts: 候选方案文本列表
        model_path: LoRA 模型路径（可选）
        max_len: 最大序列长度
        timeout: 超时时间（秒）
    
    Returns:
        (scores, converged_probs, voltages)
    
    Raises:
        Exception: 推理失败时抛出
    """
    # 构造请求
    request = {
        "prompts": prompts,
        "max_len": max_len,
        "timestamp": datetime.now().isoformat()
    }
    if model_path:
        request["model_path"] = model_path
    
    # 临时文件
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
        json.dump(request, f, ensure_ascii=False, indent=2)
        request_path = f.name
    
    response_path = request_path.replace('.json', '_response.json')
    
    try:
        # 找到 LLM 推理脚本
        script_dir = os.path.dirname(os.path.abspath(__file__))
        infer_script = os.path.join(script_dir, 'llm_bridge_infer.py')
        
        # 这里的技巧：不使用 venv，直接让 subprocess 脚本内部处理 numpy 版本
        # 我们先降级 numpy 到 1.26.4，调用推理，然后升级回来
        # 注意：这只是为了演示，实际生产环境应该用 venv
        
        # 降级 numpy 并调用推理
        cmd = [
            sys.executable, "-c",
            f"""\
import subprocess
import sys
import os
import tempfile
import json

# 降级 numpy
print('正在临时降级 numpy...')
subprocess.run([sys.executable, '-m', 'pip', 'install', 'numpy==1.26.4', '--quiet'], capture_output=True, check=True)

# 调用推理脚本
result = subprocess.run(
    [sys.executable, '{infer_script}', '{request_path}', '{response_path}'],
    capture_output=True,
    text=True
)

print('推理脚本输出:')
print(result.stdout)
if result.stderr:
    print('推理脚本错误:')
    print(result.stderr)

# 升级 numpy 回来
print('正在恢复 numpy...')
subprocess.run([sys.executable, '-m', 'pip', 'install', 'numpy>=2.2', 'packaging>=25', '--quiet'], capture_output=True, check=True)

sys.exit(result.returncode)
"""
        ]
        
        print(f"[{datetime.now()}] 正在调用 LLM 推理...", file=sys.stderr)
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout
        )
        
        # 打印推理脚本输出
        if result.stdout:
            print("LLM 推理脚本输出:", file=sys.stderr)
            print(result.stdout, file=sys.stderr)
        if result.stderr:
            print("LLM 推理脚本错误:", file=sys.stderr)
            print(result.stderr, file=sys.stderr)
        
        # 读取响应
        if not os.path.exists(response_path):
            raise Exception(f"响应文件不存在: {response_path}")
        
        with open(response_path, 'r', encoding='utf-8') as f:
            response = json.load(f)
        
        if not response.get("success"):
            error_msg = response.get("error", "未知错误")
            raise Exception(f"LLM 推理失败: {error_msg}")
        
        scores = response["scores"]
        converged_probs = response["converged_probs"]
        voltages = response["voltages"]
        
        print(f"[{datetime.now()}] LLM 推理成功: {len(scores)} 个候选", file=sys.stderr)
        
        return scores, converged_probs, voltages
        
    finally:
        # 清理临时文件
        if os.path.exists(request_path):
            try:
                os.remove(request_path)
            except:
                pass
        if os.path.exists(response_path):
            try:
                os.remove(response_path)
            except:
                pass


def main():
    """测试函数"""
    print("="*60)
    print("测试 LLM 桥接调用")
    print("="*60)
    
    # 测试样本
    test_prompts = [
        "Grid:Load=0.62x,PV=0.90x || TT001:Line_94(Len:0.3km,R:0.04,Fdr2) || ActT001:Close_Tie_144",
        "Grid:Load=0.66x,PV=0.80x || TT001:Line_22(Len:0.3km,R:0.05,Fdr2) & TT002:Line_47(Len:1.5km,R:0.25,Fdr1) || ActT001:Close_Tie_48 & ActT002:Close_Tie_107"
    ]
    
    try:
        scores, converged_probs, voltages = call_llm_inference(test_prompts)
        
        print("\n" + "="*60)
        print("推理结果:")
        print("="*60)
        
        for i, prompt in enumerate(test_prompts):
            print(f"\n候选 {i+1}:")
            print(f"  Score: {scores[i]:.4f}")
            print(f"  Converged: {converged_probs[i]:.4f}")
            print(f"  Voltage: {voltages[i]:.4f}")
        
        print("\n" + "="*60)
        print("✅ 测试成功！")
        print("="*60)
        
    except Exception as e:
        print(f"\n❌ 测试失败: {str(e)}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
