#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用pandapower生成网络拓扑图
"""

import pandapower as pp
import json
import os

# 加载网络数据
def load_network_data():
    """加载网络数据"""
    net_path = '/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance/yantian_402_net.json'
    net = pp.from_json(net_path)
    return net

# 生成拓扑图
def generate_topology(net):
    """生成拓扑图"""
    # 尝试使用pandapower的简单绘图功能
    try:
        # 由于matplotlib可能存在问题，我们先尝试导入
        import matplotlib
        matplotlib.use('Agg')  # 使用非交互式后端
        import matplotlib.pyplot as plt
        
        # 生成拓扑图
        pp.plotting.simple_plot(net, show=False)
        
        # 保存图片
        output_path = '/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance/visualizations/pandapower_topology.png'
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"拓扑图已保存至: {output_path}")
        return output_path
    except Exception as e:
        print(f"使用matplotlib生成拓扑图失败: {e}")
        return None

# 主函数
def main():
    """主函数"""
    print("=== 使用pandapower生成网络拓扑图 ===")
    
    # 加载网络数据
    try:
        net = load_network_data()
        print("  - 加载网络数据完成")
        
        # 生成拓扑图
        topology_path = generate_topology(net)
        if topology_path:
            print(f"  - 生成拓扑图完成，保存至: {topology_path}")
        else:
            print("  - 生成拓扑图失败")
    except Exception as e:
        print(f"  - 错误: {e}")
    
    print("=== 拓扑图生成完成 ===")

if __name__ == "__main__":
    main()
