#!/bin/bash
# 配电网检修任务编排系统启动脚本

set -e

echo "=== 配电网检修任务编排系统启动脚本 ==="
echo ""

# 检查虚拟环境
if [ ! -d "venv" ]; then
    echo "错误: 虚拟环境不存在，请先运行 ./deploy.sh 进行部署"
    exit 1
fi

# 激活虚拟环境
echo "1. 激活虚拟环境..."
source venv/bin/activate

# 显示帮助信息
show_help() {
    echo "使用方法: ./start.sh [选项]"
    echo ""
    echo "选项:"
    echo "  --help        显示帮助信息"
    echo "  --run         运行完整系统（默认）"
    echo "  --generate    仅生成任务"
    echo "  --simulate    仅运行模拟"
    echo "  --export      导出任务库"
    echo "  --test        运行系统测试"
    echo ""
}

# 运行系统测试
run_test() {
    echo "2. 运行系统测试..."
    echo "测试网络数据加载..."
    python -c "from utils.data_utils import load_network_data; net, feeders, feeder_map, switch_map, load_data = load_network_data('.'); print(f'网络数据加载成功: {len(feeders) if feeders else 0} 个馈线')"
    
    echo "测试任务库初始化..."
    python -c "from utils.task_library import TaskLibrary; lib = TaskLibrary('.'); print(f'任务库初始化成功: {len(lib.tasks)} 个任务')"
    
    echo "测试环境创建..."
    python -c "from task_env_yantian import GridMaintenanceEnvYantian; env = GridMaintenanceEnvYantian(initial_tasks=[]); print(f'环境创建成功: {env.agent_num} 个智能体')"
    
    echo "✓ 所有测试通过"
}

# 运行完整系统
run_system() {
    echo "2. 运行完整系统..."
    python main_application.py
}

# 仅生成任务
generate_tasks() {
    echo "2. 仅生成任务..."
    python -c "from main_application import MaintenanceTaskSystem; system = MaintenanceTaskSystem('.'); tasks = system.generate_tasks(n_nodes=15, n_lines=30, n_switches=20); print(f'生成了 {len(tasks)} 个任务')"
}

# 仅运行模拟
simulate_system() {
    echo "2. 仅运行模拟..."
    python -c "from main_application import MaintenanceTaskSystem; system = MaintenanceTaskSystem('.'); result = system.run_simulation(steps=50); print(f'模拟结果: 总奖励={result[\'total_reward\'] if result else \'N/A\'}')"
}

# 导出任务库
export_tasks() {
    echo "2. 导出任务库..."
    python -c "from main_application import MaintenanceTaskSystem; system = MaintenanceTaskSystem('.'); success = system.export_tasks('task_library_export.csv'); print(f'导出成功: {success}')"
}

# 处理命令行参数
case "$1" in
    --help)
        show_help
        ;;
    --test)
        run_test
        ;;
    --generate)
        generate_tasks
        ;;
    --simulate)
        simulate_system
        ;;
    --export)
        export_tasks
        ;;
    --run | *)
        run_system
        ;;
esac

echo ""
echo "=== 操作完成 ==="
echo ""
