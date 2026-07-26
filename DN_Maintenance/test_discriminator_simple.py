#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单测试：验证LLM判别器功能
"""

import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def test_llm_discriminator():
    """测试LLM判别器"""
    print("=" * 80)
    print("   测试LLM判别器基本功能")
    print("=" * 80)
    
    sys.path.insert(0, '/tmp/user_pip/lib/python3.12/site-packages')
    
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import torch
    
    model_path = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"
    
    print("\n[1/3] 加载Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("  ✅ Tokenizer加载成功")
    
    print("\n[2/3] 加载Model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        trust_remote_code=True
    )
    
    if torch.cuda.is_available():
        model = model.to("cuda")
        print("  使用GPU")
    else:
        print("  使用CPU")
    
    model.eval()
    print("  ✅ Model加载成功")
    
    print("\n[3/3] 测试推理...")
    
    task = {
        'task_id': 1,
        'task_type': 'node',
        'node_id': 10,
        'feeder_id': 3,
        'priority': 2
    }
    time_slot = 5
    transfer_option = 0
    
    prompt = f"""电网状态评估:
任务: T{task['task_id']} ({task['task_type']} {task['node_id']}, 馈线{task['feeder_id']}, 优先级{'高' if task['priority']==1 else '中' if task['priority']==2 else '低'})
时间槽: {time_slot}
动作: 转供方案{transfer_option}

请评估这个候选方案的质量，以JSON格式输出：
{{"converge_prob": 0.0-1.0, "voltage_deviation": 0.0-0.1}}"""
    
    print(f"\nPrompt:")
    print(prompt)
    
    try:
        with torch.no_grad():
            messages = [
                {"role": "system", "content": "你是一个电网检修计划评估专家，需要评估候选方案的质量。"},
                {"role": "user", "content": prompt}
            ]
            
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            
            inputs = tokenizer(
                [text],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            )
            
            if torch.cuda.is_available():
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
            
            print("\n正在生成...")
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
            
            generated_text = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            
            print(f"\n生成结果:")
            print(generated_text)
            
            json_start = generated_text.find('{')
            json_end = generated_text.rfind('}')
            if json_start != -1 and json_end != -1:
                json_str = generated_text[json_start:json_end+1]
                result = json.loads(json_str)
                converge_prob = float(result.get('converge_prob', 0.7))
                voltage_dev = float(result.get('voltage_deviation', 0.05))
                converge_prob = max(0.0, min(1.0, converge_prob))
                voltage_dev = max(0.0, min(0.1, voltage_dev))
                
                print(f"\n✅ 解析成功!")
                print(f"  收敛概率: {converge_prob:.4f}")
                print(f"  电压偏差: {voltage_dev:.4f}")
            else:
                print("\n❌ 无法找到JSON输出")
                
    except Exception as e:
        print(f"\n❌ 推理失败: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("测试完成!")
    print("=" * 80)


if __name__ == "__main__":
    test_llm_discriminator()
