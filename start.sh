#!/bin/bash
# 402节点系统启动脚本

set -e

echo "=== 启动402节点系统 ==="

# 运行核心功能测试
echo "运行核心功能测试..."
python3 test_402_system.py

# 启动可视化生成
echo "生成网络拓扑可视化..."
python3 DN_Maintenance/generate_d3_topology.py
echo "生成网络数据可视化..."
python3 DN_Maintenance/generate_html_visualizations.py

echo "=== 系统启动完成 ==="
echo "可视化文件已生成在 DN_Maintenance/visualizations/ 目录"
