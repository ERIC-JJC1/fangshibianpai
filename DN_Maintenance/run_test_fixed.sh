#!/bin/bash
# 修复 GLIBCXX 版本问题并运行综合测试

echo "======================================"
echo "设置正确的库路径..."
echo "======================================"

# 设置 LD_LIBRARY_PATH 优先使用 conda 环境的库
export LD_LIBRARY_PATH=/home/wzseu/anaconda3/envs/LLM_DN/lib:$LD_LIBRARY_PATH

echo "LD_LIBRARY_PATH: $LD_LIBRARY_PATH"
echo ""

# 验证库版本
echo "检查 libstdc++ 版本..."
strings /home/wzseu/anaconda3/envs/LLM_DN/lib/libstdc++.so.6 | grep GLIBCXX | tail -5
echo ""

# 激活 conda 环境
source /home/wzseu/anaconda3/etc/profile.d/conda.sh
conda activate LLM_DN

echo "======================================"
echo "运行综合对比测试..."
echo "======================================"
echo ""

cd /home/wzseu/JJC_project/fangshibianpai/DN_Maintenance
python comprehensive_comparison_test.py
