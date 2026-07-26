#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试同时执行多个检修任务的情况
"""

import os
import sys
import json
import random
from datetime import datetime, timedelta

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.task_library import TaskLibrary
from task_env_yantian import GridMaintenanceEnvYantian
from utils.data_utils import load_network_data

class SimultaneousTasksTest:
    """测试同时执行多个检修任务"""
    
    def __init__(self, data_dir):
        """
        初始化测试
        
        Args:
            data_dir: 数据目录路径
        """
        self.data_dir = data_dir
        self.net = None
        self.feeders = None
        self.feeder_map = None
        self.inter_feeder_switch_map = None
        self.load_data = None
        
        # 加载网络数据
        self._load_network_data()
    
    def _load_network_data(self):
        """加载网络数据"""
        from utils.data_utils import load_network_data
        self.net, self.feeders, self.feeder_map, self.inter_feeder_switch_map, self.load_data = load_network_data(self.data_dir)
        if self.net is None:
            raise Exception("网络数据加载失败")
        print(f"网络数据加载成功: {len(self.feeders)} 个馈线, {len(self.net.bus)} 个母线, {len(self.net.line)} 个线路, {len(self.net.switch)} 个开关")
    
    def create_simultaneous_tasks(self):
        """创建同时执行的检修任务"""
        tasks = []
        task_id = 1
        
        # 创建两个需要同时执行的线路检修任务
        # 选择两条不同馈线的线路
        feeder_ids = list(range(len(self.feeders)))
        if len(feeder_ids) < 2:
            feeder_ids = [0, 0]  # 如果只有一个馈线，使用同一个
        
        # 从第一个馈线选择一条线路
        feeder_1 = feeder_ids[0]
        feeder_1_buses = self.feeders[feeder_1]
        feeder_1_lines = []
        for idx, line in self.net.line.iterrows():
            if line['from_bus'] in feeder_1_buses and line['to_bus'] in feeder_1_buses:
                feeder_1_lines.append(idx)
        
        # 从第二个馈线选择一条线路
        feeder_2 = feeder_ids[-1]
        feeder_2_buses = self.feeders[feeder_2]
        feeder_2_lines = []
        for idx, line in self.net.line.iterrows():
            if line['from_bus'] in feeder_2_buses and line['to_bus'] in feeder_2_buses:
                feeder_2_lines.append(idx)
        
        if not feeder_1_lines or not feeder_2_lines:
            raise Exception("无法找到合适的线路进行测试")
        
        # 选择两条线路
        line_id_1 = random.choice(feeder_1_lines)
        line_id_2 = random.choice(feeder_2_lines)
        
        # 创建第一个任务
        line_1 = self.net.line.loc[line_id_1]
        tasks.append({
            "task_id": task_id,
            "task_type": "line",
            "feeder_id": feeder_1,
            "line_id": line_id_1,
            "action": "检修",
            "start_time": "2025-05-01 09:00",  # 相同的开始时间
            "duration_h": 8,
            "priority": 1,
            "affected_buses": [line_1['from_bus'], line_1['to_bus']],
            "needs_transfer": True,
            "desc": f"线路{line_id_1}检修计划"
        })
        task_id += 1
        
        # 创建第二个任务，与第一个任务同时开始
        line_2 = self.net.line.loc[line_id_2]
        tasks.append({
            "task_id": task_id,
            "task_type": "line",
            "feeder_id": feeder_2,
            "line_id": line_id_2,
            "action": "检修",
            "start_time": "2025-05-01 09:00",  # 相同的开始时间
            "duration_h": 8,
            "priority": 1,
            "affected_buses": [line_2['from_bus'], line_2['to_bus']],
            "needs_transfer": True,
            "desc": f"线路{line_id_2}检修计划"
        })
        
        print(f"创建了 {len(tasks)} 个同时执行的检修任务")
        print(f"任务1: 线路{line_id_1} (馈线{feeder_1})")
        print(f"任务2: 线路{line_id_2} (馈线{feeder_2})")
        print(f"开始时间: 2025-05-01 09:00")
        print(f"持续时间: 8小时")
        
        return tasks
    
    def run_test(self):
        """运行测试"""
        try:
            # 创建同时执行的任务
            tasks = self.create_simultaneous_tasks()
            
            # 创建环境
            print("\n创建检修任务环境...")
            env = GridMaintenanceEnvYantian(
                data_dir=self.data_dir,
                initial_tasks=tasks
            )
            print(f"环境创建成功: {env.agent_num} 个智能体")
            
            # 重置环境
            print("\n重置环境...")
            obs, state = env.reset()
            
            # 为两个任务分配相同的时间槽
            print("\n为任务分配时间槽...")
            actions = []
            for agent_id in range(env.agent_num):
                region_tasks = [t for t in env.tasks if t.get('region_id') == agent_id]
                agent_actions = []
                for task in region_tasks:
                    # 分配到同一个时间槽
                    start = 0  # 第一个时间槽
                    duration = task.get('duration_h', 8)
                    # 获取可用的转供方案数量
                    transfer_options = task.get('transfer_options', [])
                    num_transfer_options = len(transfer_options)
                    transfer = random.randint(0, max(0, num_transfer_options - 1))
                    agent_actions.append((start, duration, transfer))
                actions.append(agent_actions)
            
            # 执行步骤
            print("\n执行步骤...")
            reward, done, info = env.step(actions)
            print(f"执行结果: 奖励={reward}, 完成={done}")
            
            # 计算奖励
            print("\n计算总奖励...")
            total_reward = env.calc_total_reward()
            print(f"总奖励: {total_reward}")
            
            # 检查任务状态
            print("\n任务状态:")
            for task in env.tasks:
                print(f"任务 {task['task_id']}: 状态={task.get('status')}, 开始时间={task.get('start_time')}, 持续时间={task.get('duration')}, 转供方案={task.get('transfer_idx')}")
            
            print("\n测试完成！")
            
        except Exception as e:
            print(f"测试失败: {str(e)}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    data_dir = os.path.dirname(os.path.abspath(__file__))
    test = SimultaneousTasksTest(data_dir)
    test.run_test()
