#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试可视化功能
"""

import matplotlib.pyplot as plt
import numpy as np
import os

# 测试基本的matplotlib功能
def test_basic_plot():
    """测试基本的matplotlib功能"""
    # 创建测试数据
    x = np.linspace(0, 10, 100)
    y = np.sin(x)
    
    # 创建图表
    plt.figure(figsize=(10, 6))
    plt.plot(x, y, label='sin(x)')
    plt.title('测试图表')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    
    # 保存图表
    output_path = '/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance/test_plot.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"测试图表已保存至: {output_path}")
    return output_path

# 主函数
def main():
    """主函数"""
    print("=== 测试可视化功能 ===")
    
    try:
        test_basic_plot()
        print("可视化测试成功!")
    except Exception as e:
        print(f"可视化测试失败: {e}")

if __name__ == "__main__":
    main()
