#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
任务环境测试用例
"""

import os
import sys
import unittest
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from task_env_yantian import GridMaintenanceEnvYantian, generate_yantian_maintenance_tasks
from utils.data_utils import load_network_data

class TestTaskEnv(unittest.TestCase):
    """任务环境测试类"""
    
    def setUp(self):
        """设置测试环境"""
        self.data_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        # 加载网络数据
        self.net, self.feeders, self.feeder_map, self.inter_feeder_switch_map, self.load_data = load_network_data(self.data_dir)
    
    def test_generate_yantian_maintenance_tasks(self):
        """测试生成盐田区检修任务"""
        if self.net and self.feeders:
            # 生成测试任务
            tasks = generate_yantian_maintenance_tasks(self.net, self.feeders, self.feeder_map, n_nodes=2)
            
            # 验证任务生成
            self.assertIsInstance(tasks, list)
            self.assertEqual(len(tasks), 2)
            
            # 验证任务结构
            for task in tasks:
                self.assertIn('task_id', task)
                self.assertIn('task_type', task)
                self.assertIn('feeder_id', task)
                self.assertIn('start_time', task)
                self.assertIn('duration_h', task)
                self.assertIn('priority', task)
    
    def test_grid_maintenance_env_yantian_init(self):
        """测试GridMaintenanceEnvYantian初始化"""
        if self.net and self.feeders:
            # 生成测试任务
            tasks = generate_yantian_maintenance_tasks(self.net, self.feeders, self.feeder_map, n_nodes=2)
            
            # 初始化环境
            env = GridMaintenanceEnvYantian(data_dir=self.data_dir, initial_tasks=tasks)
            
            # 验证环境初始化
            self.assertIsInstance(env, GridMaintenanceEnvYantian)
            self.assertEqual(env.agent_num, len(self.feeders))
            self.assertEqual(len(env.tasks), len(tasks))
    
    def test_grid_maintenance_env_yantian_reset(self):
        """测试GridMaintenanceEnvYantian重置"""
        if self.net and self.feeders:
            # 生成测试任务
            tasks = generate_yantian_maintenance_tasks(self.net, self.feeders, self.feeder_map, n_nodes=2)
            
            # 初始化环境
            env = GridMaintenanceEnvYantian(data_dir=self.data_dir, initial_tasks=tasks)
            
            # 重置环境
            obs, state = env.reset()
            
            # 验证重置结果
            self.assertIsInstance(obs, list)
            self.assertEqual(len(obs), env.agent_num)
            import numpy as np
            self.assertIsInstance(state, (list, tuple, np.ndarray))
    
    def test_grid_maintenance_env_yantian_step(self):
        """测试GridMaintenanceEnvYantian步骤"""
        if self.net and self.feeders:
            # 生成测试任务
            tasks = generate_yantian_maintenance_tasks(self.net, self.feeders, self.feeder_map, n_nodes=2)
            
            # 初始化环境
            env = GridMaintenanceEnvYantian(data_dir=self.data_dir, initial_tasks=tasks)
            env.reset()
            
            # 生成动作
            actions = []
            for agent_id in range(env.agent_num):
                region_tasks = [t for t in env.tasks if t.get('region_id') == agent_id]
                agent_actions = []
                for task in region_tasks:
                    start = env.time_slots // 2
                    duration = task.get('duration_h', 4)
                    transfer = 0
                    agent_actions.append((start, duration, transfer))
                actions.append(agent_actions)
            
            # 执行步骤
            reward, done, info = env.step(actions)
            
            # 验证步骤结果
            self.assertIsInstance(reward, (int, float))
            self.assertIsInstance(done, bool)
            self.assertIsInstance(info, dict)
    
    def test_grid_maintenance_env_yantian_get_obs(self):
        """测试GridMaintenanceEnvYantian获取观测"""
        if self.net and self.feeders:
            # 生成测试任务
            tasks = generate_yantian_maintenance_tasks(self.net, self.feeders, self.feeder_map, n_nodes=2)
            
            # 初始化环境
            env = GridMaintenanceEnvYantian(data_dir=self.data_dir, initial_tasks=tasks)
            env.reset()
            
            # 获取观测
            obs = env.get_obs()
            
            # 验证观测
            self.assertIsInstance(obs, list)
            self.assertEqual(len(obs), env.agent_num)
    
    def test_grid_maintenance_env_yantian_get_state(self):
        """测试GridMaintenanceEnvYantian获取状态"""
        if self.net and self.feeders:
            # 生成测试任务
            tasks = generate_yantian_maintenance_tasks(self.net, self.feeders, self.feeder_map, n_nodes=2)
            
            # 初始化环境
            env = GridMaintenanceEnvYantian(data_dir=self.data_dir, initial_tasks=tasks)
            env.reset()
            
            # 获取状态
            state = env.get_state()
            
            # 验证状态
            import numpy as np
            self.assertIsInstance(state, (list, tuple, np.ndarray))
    
    def test_grid_maintenance_env_yantian_get_env_info(self):
        """测试GridMaintenanceEnvYantian获取环境信息"""
        if self.net and self.feeders:
            # 生成测试任务
            tasks = generate_yantian_maintenance_tasks(self.net, self.feeders, self.feeder_map, n_nodes=2)
            
            # 初始化环境
            env = GridMaintenanceEnvYantian(data_dir=self.data_dir, initial_tasks=tasks)
            
            # 获取环境信息
            env_info = env.get_env_info()
            
            # 验证环境信息
            self.assertIsInstance(env_info, dict)
            self.assertIn('state_shape', env_info)
            self.assertIn('obs_shape', env_info)
            self.assertIn('n_actions', env_info)
            self.assertIn('n_agents', env_info)
            self.assertIn('episode_limit', env_info)

if __name__ == '__main__':
    unittest.main()
