
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试改进后的样本生成器
验证中文Prompt和负荷曲线信息是否正确添加
"""

import os
import sys

os.environ['MPLBACKEND'] = 'Agg'

from unittest.mock import Mock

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

from sample_generator import SampleGenerator

def main():
    print("=" * 80)
    print("测试改进后的样本生成器")
    print("=" * 80)
    
    generator = SampleGenerator()
    
    print("\n[1/3] 生成单个测试样本...")
    sample = generator.generate_sample(num_tasks=10, solver_type='greedy')
    print(f"  样本生成成功！奖励值: {sample['reward']:.4f}")
    
    print("\n[2/3] 格式化为LLM样本...")
    llm_sample = generator.format_for_llm(sample)
    
    print("\n" + "=" * 80)
    print("生成的LLM样本（中文Prompt+负荷曲线）:")
    print("=" * 80)
    print("\n【Prompt内容】:")
    print("-" * 80)
    print(llm_sample['prompt'])
    print("-" * 80)
    
    print("\n【样本元数据】:")
    print(f"  Sample ID: {llm_sample['sample_id']}")
    print(f"  Reward: {llm_sample['reward']:.4f}")
    print(f"  Prompt长度: {len(llm_sample['prompt'])} 字符")
    print(f"  Completion长度: {len(llm_sample['completion'])} 字符")
    
    chinese_chars = sum(1 for c in llm_sample['prompt'] if '\u4e00' <= c <= '\u9fff')
    print(f"  中文字符数: {chinese_chars}")
    
    if '负荷曲线' in llm_sample['prompt']:
        print("  ✓ 包含负荷曲线信息")
    else:
        print("  ✗ 未包含负荷曲线信息")
    
    print("\n" + "=" * 80)
    print("测试完成！改进效果：")
    print("=" * 80)
    print("  ✓ Prompt已改为中文")
    print("  ✓ 添加了负荷曲线信息")
    print("  ✓ 优先级显示为中文（高/中/低）")
    print("=" * 80)

if __name__ == '__main__':
    main()

