#!/bin/bash
# 快速运行测试脚本的便捷脚本

echo "======================================"
echo "配电网检修任务编排 - 测试运行器"
echo "======================================"
echo ""

# 设置环境变量
export LD_LIBRARY_PATH=/home/wzseu/anaconda3/envs/LLM_DN/lib:$LD_LIBRARY_PATH
export SOURCE_DIR=/home/wzseu/anaconda3/etc/profile.d/conda.sh

# 检查 conda 环境
if [ ! -f "$SOURCE_DIR" ]; then
    echo "❌ 错误：找不到 conda 配置文件"
    exit 1
fi

# 激活 conda 环境
source $SOURCE_DIR
conda activate LLM_DN 2>/dev/null
if [ $? -ne 0 ]; then
    echo "❌ 错误：无法激活 LLM_DN 环境"
    exit 1
fi

echo "✅ 环境激活成功"
echo "   Python 版本：$(python --version 2>&1)"
echo "   pandas 版本：$(python -c 'import pandas; print(pandas.__version__)' 2>&1)"
echo ""

# 切换到工作目录
cd /home/wzseu/JJC_project/fangshibianpai/DN_Maintenance

# 显示菜单
echo "请选择要运行的测试："
echo "1. 纯 RL 方法测试（快速，~5 分钟）"
echo "2. LoRA 微调混合方法测试（快速，~10 分钟）"
echo "3. 综合对比测试（10 次运行，~30-60 分钟）"
echo "4. 案例分析"
echo "5. 验证环境配置"
echo "0. 退出"
echo ""

read -p "请输入选项 (0-5): " choice

case $choice in
    1)
        echo ""
        echo "======================================"
        echo "运行纯 RL 方法测试..."
        echo "======================================"
        python test_comparison_rl_only.py
        ;;
    2)
        echo ""
        echo "======================================"
        echo "运行 LoRA 微调混合方法测试..."
        echo "======================================"
        python test_comparison_hybrid_lora.py
        ;;
    3)
        echo ""
        echo "======================================"
        echo "运行综合对比测试（10 次运行）..."
        echo "======================================"
        python comprehensive_comparison_test.py
        ;;
    4)
        echo ""
        echo "======================================"
        echo "运行案例分析..."
        echo "======================================"
        python case_study_analysis.py
        ;;
    5)
        echo ""
        echo "======================================"
        echo "验证环境配置..."
        echo "======================================"
        python test_import.py
        ;;
    0)
        echo "退出"
        exit 0
        ;;
    *)
        echo "❌ 无效选项"
        exit 1
        ;;
esac

echo ""
echo "======================================"
echo "测试完成！"
echo "======================================"
echo ""
echo "结果文件保存在："
echo "  /home/wzseu/JJC_project/fangshibianpai/DN_Maintenance/evaluation_results/"
echo ""
