# 配电网检修任务编排系统

## 系统概述

配电网检修任务编排系统是一个基于多智能体强化学习的电网检修任务管理与优化系统，专为盐田区402节点电网设计。系统能够自动生成检修任务、优化任务调度、验证潮流安全性，并提供可视化功能。

### 核心功能

- **任务库管理**：自动生成、存储、管理检修任务
- **多智能体调度**：基于馈线分组的分布式任务调度
- **潮流验证**：确保检修方案的安全性
- **可视化**：网络拓扑可视化和任务状态展示
- **性能优化**：并行计算和缓存机制
- **安全加固**：输入验证和安全事件日志

## 系统架构

```
DN_Maintenance/
├── main_application.py      # 主应用程序
├── task_env_yantian.py      # 检修任务环境
├── multiagentenv.py         # 多智能体环境基类
├── generate_d3_topology.py  # D3.js拓扑可视化
├── utils/
│   ├── task_library.py      # 任务库管理
│   ├── data_utils.py        # 数据处理工具
│   └── security_utils.py    # 安全工具
├── logs/                    # 日志目录
├── config/                  # 配置目录
├── visualizations/          # 可视化输出
├── deploy.sh                # 部署脚本
└── start.sh                 # 启动脚本
```

## 安装与部署

### 环境要求

- Python 3.7+
- pip 20.0+

### 部署步骤

1. **克隆代码库**

2. **运行部署脚本**
   ```bash
   cd DN_Maintenance
   ./deploy.sh
   ```

   部署脚本会自动：
   - 创建虚拟环境
   - 安装依赖
   - 检查网络数据文件
   - 创建配置文件
   - 运行系统测试

3. **验证部署**
   ```bash
   ./start.sh --test
   ```

## 使用方法

### 启动系统

```bash
# 运行完整系统
./start.sh

# 仅生成任务
./start.sh --generate

# 仅运行模拟
./start.sh --simulate

# 导出任务库
./start.sh --export

# 运行系统测试
./start.sh --test

# 显示帮助信息
./start.sh --help
```

### 主要模块使用示例

#### 1. 初始化系统

```python
from main_application import MaintenanceTaskSystem

# 初始化系统
system = MaintenanceTaskSystem('.')
```

#### 2. 生成检修任务

```python
# 生成15个节点、30个线路、20个开关的检修任务
tasks = system.generate_tasks(
    n_nodes=15,
    n_lines=30,
    n_switches=20,
    start_date="2025-05-01",
    days_span=30
)
print(f"生成了 {len(tasks)} 个检修任务")
```

#### 3. 运行模拟

```python
# 运行50步模拟
result = system.run_simulation(steps=50)
print(f"模拟结果: 总奖励={result['total_reward']}, 步数={result['steps']}")
```

#### 4. 管理任务

```python
# 获取任务列表
tasks = system.get_tasks()

# 更新任务
success = system.update_task(1, {'status': 'completed'})

# 删除任务
success = system.delete_task(1)

# 导出任务库
success = system.export_tasks('task_library.csv')
```

#### 5. 获取统计信息

```python
# 获取系统统计信息
stats = system.get_statistics()
print(stats)
```

## 配置文件

系统配置文件位于 `config/config.json`：

```json
{
    "data_dir": ".",
    "log_level": "INFO",
    "parallel_jobs": -1,
    "cache_enabled": true,
    "task_library_path": "task_library.json",
    "simulation_steps": 100
}
```

## 网络数据文件

系统需要以下网络数据文件：

- `yantian_402_net.json` - Pandapower网络模型
- `yantian_402_feeders.json` - 馈线信息
- `yantian_402_inter_feeder_switch_map.json` - 联络开关映射
- `yantian_402_loads.json` - 负荷数据

## 日志系统

系统日志位于 `logs/` 目录：

- `main_application.log` - 应用程序日志
- `security.log` - 安全事件日志

## 性能优化

- **并行计算**：使用joblib进行并行奖励计算
- **缓存机制**：使用lru_cache缓存网络数据
- **延迟加载**：按需加载数据

## 安全措施

- **输入验证**：验证所有用户输入
- **文件权限检查**：确保文件访问安全
- **安全事件日志**：记录所有安全相关事件
- **数据验证**：验证网络数据的完整性

## 故障排除

### 常见问题

1. **网络数据加载失败**
   - 检查网络数据文件是否存在
   - 验证文件格式是否正确

2. **任务生成失败**
   - 确保网络数据加载成功
   - 检查网络拓扑是否完整

3. **模拟运行失败**
   - 检查任务数据是否有效
   - 验证网络模型是否正确

### 日志查看

```bash
# 查看应用程序日志
tail -f logs/main_application.log

# 查看安全事件日志
tail -f logs/security.log
```

## 示例输出

### 系统启动输出

```
=== 配电网检修任务编排系统 ===

=== 加载网络数据 ===
  - 加载网络: 402 母线, 500 线路, 100 开关
  - 加载馈线信息: 5 条馈线
  - 加载联络开关映射
  - 加载负荷数据

=== 生成检修任务 ===
生成了 65 个检修任务

=== 系统统计信息 ===
total_tasks: 65
tasks_by_type:
  node: 15
  line: 30
  switch: 20
tasks_by_priority:
  1: 22
  2: 21
  3: 22
tasks_by_status:
  pending: 65
tasks_by_feeder:
  0: 13
  1: 13
  2: 13
  3: 13
  4: 13
feeders: 5
nodes: 402
lines: 500
switches: 100

=== 运行模拟 ===
模拟结果: 总奖励=-12345.67, 步数=50, 完成=True

=== 导出任务库 ===
task_library.csv
任务库导出成功: task_library.csv

系统运行完成！
```

## 生产环境部署建议

1. **数据备份**：定期备份网络数据和任务库
2. **监控**：设置系统监控，及时发现异常
3. **权限管理**：限制文件访问权限
4. **日志轮转**：配置日志轮转，避免日志文件过大
5. **定期维护**：定期检查系统状态和性能

## 技术支持

如有问题，请联系技术支持团队。

---

**版本**: 1.0.0
**更新日期**: 2025-05-01
