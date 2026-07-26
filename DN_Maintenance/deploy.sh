#!/bin/bash
# 配电网检修任务编排系统部署脚本

set -e

echo "=== 配电网检修任务编排系统部署脚本 ==="
echo ""

# 检查Python版本
echo "1. 检查Python版本..."
python3 --version
if [ $? -ne 0 ]; then
    echo "错误: Python 3 未安装"
    exit 1
fi

# 创建虚拟环境
echo ""
echo "2. 创建虚拟环境..."
if [ -d "venv" ]; then
    echo "虚拟环境已存在，删除旧环境..."
    rm -rf venv
fi

python3 -m venv venv
echo "虚拟环境创建成功"

# 激活虚拟环境
echo ""
echo "3. 激活虚拟环境..."
source venv/bin/activate

# 升级pip
echo ""
echo "4. 升级pip..."
pip install --upgrade pip

# 安装依赖
echo ""
echo "5. 安装依赖..."
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
else
    echo "创建默认requirements.txt文件..."
    cat > requirements.txt << EOF
pandapower
networkx
pandas
numpy
joblib
EOF
    pip install -r requirements.txt
fi

# 确保目录结构
echo ""
echo "6. 确保目录结构..."
mkdir -p logs
mkdir -p config
mkdir -p visualizations

# 检查网络数据文件
echo ""
echo "7. 检查网络数据文件..."
required_files=("yantian_402_net.json" "yantian_402_feeders.json" "yantian_402_inter_feeder_switch_map.json" "yantian_402_loads.json")

for file in "${required_files[@]}"; do
    if [ ! -f "$file" ]; then
        echo "警告: $file 不存在"
        echo "请确保网络数据文件已准备就绪"
    else
        echo "✓ $file 存在"
    fi
done

# 创建配置文件
echo ""
echo "8. 创建配置文件..."
cat > config/config.json << EOF
{
    "data_dir": ".",
    "log_level": "INFO",
    "parallel_jobs": -1,
    "cache_enabled": true,
    "task_library_path": "task_library.json",
    "simulation_steps": 100
}
EOF

echo "配置文件创建成功: config/config.json"

# 设置执行权限
echo ""
echo "9. 设置执行权限..."
chmod +x deploy.sh
chmod +x start.sh
chmod +x main_application.py

# 测试系统
echo ""
echo "10. 测试系统..."
echo "运行系统测试..."
python main_application.py --test

if [ $? -eq 0 ]; then
    echo "✓ 系统测试成功"
else
    echo "✗ 系统测试失败"
    echo "请检查错误信息并修复问题"
fi

echo ""
echo "=== 部署完成 ==="
echo "系统已成功部署，您可以通过运行 ./start.sh 启动系统"
echo ""
