#!/bin/bash
# 402节点系统部署脚本

set -e

echo "=== 402节点系统部署脚本 ==="

# 定义变量
PROJECT_DIR="$(pwd)"
ENV_NAME="traeai-402"
REQUIREMENTS_FILE="requirements.txt"
LOG_DIR="logs"

# 检查Python环境
echo "1. 检查Python环境"
if ! command -v python3 &> /dev/null; then
    echo "错误: Python 3 未安装"
    exit 1
fi

if ! command -v pip3 &> /dev/null; then
    echo "错误: pip 未安装"
    exit 1
fi

# 创建日志目录
echo "2. 创建日志目录"
mkdir -p $LOG_DIR
mkdir -p DN_Maintenance/logs

# 安装依赖
echo "3. 安装项目依赖"
# 移除multiprocessing依赖（标准库）
sed -i '/multiprocessing/d' $REQUIREMENTS_FILE
pip3 install -r $REQUIREMENTS_FILE

# 验证安装
echo "4. 验证依赖安装"
pip3 list | grep -E "pandas|numpy|pandapower|networkx|joblib"

# 测试系统功能
echo "5. 测试系统功能"
python3 test_402_system.py

# 性能测试
echo "6. 运行性能测试"
python3 performance_test.py

# 创建启动脚本
echo "7. 创建启动脚本"
cat > start.sh << 'EOF'
#!/bin/bash
# 402节点系统启动脚本

set -e

echo "=== 启动402节点系统 ==="

# 运行核心功能测试
python3 test_402_system.py

# 启动可视化生成
echo "生成网络拓扑可视化..."
python3 DN_Maintenance/generate_d3_topology.py
echo "生成网络数据可视化..."
python3 DN_Maintenance/generate_html_visualizations.py

echo "=== 系统启动完成 ==="
echo "可视化文件已生成在 DN_Maintenance/visualizations/ 目录"
EOF

chmod +x start.sh

# 创建监控配置
echo "8. 创建监控配置"
cat > monitoring.conf << 'EOF'
# 402节点系统监控配置

# 日志监控
log_dir = "logs"
log_files = ["security.log", "app.log"]

# 性能监控
monitor_metrics = ["cpu", "memory", "disk"]
check_interval = 60  # 秒

# 告警配置
alert_thresholds = {
    "cpu": 80,  # 百分比
    "memory": 85,  # 百分比
    "disk": 90  # 百分比
}
EOF

# 创建环境变量配置
echo "9. 创建环境变量配置"
cat > .env << 'EOF'
# 402节点系统环境变量

# 数据目录
DATA_DIR=DN_Maintenance

# 日志级别
LOG_LEVEL=INFO

# 并行计算
PARALLEL_JOBS=-1

# 缓存设置
CACHE_SIZE=1
EOF

echo "=== 部署完成 ==="
echo "使用以下命令启动系统:"
echo "  ./start.sh"
echo ""
echo "系统状态:"
echo "- 依赖已安装"
echo "- 功能已测试"
echo "- 性能已验证"
echo "- 启动脚本已创建"
echo "- 监控配置已设置"
