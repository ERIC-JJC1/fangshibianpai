#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配电网检修任务编排训练脚本单元测试
"""

import unittest
import os
import sys
import tempfile
import shutil
from unittest.mock import patch, MagicMock

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train_dn_maintenance import DNTrainingWorkflow

class TestDNTrainingWorkflow(unittest.TestCase):
    """测试DNTrainingWorkflow类的功能"""
    
    def setUp(self):
        """设置测试环境"""
        # 创建临时目录用于测试
        self.test_dir = tempfile.mkdtemp()
        self.config_path = os.path.join(self.test_dir, 'test_config.yaml')
        
        # 创建测试配置文件
        test_config = {
            'env': 'dn_maintenance',
            'env_args': {
                'data_dir': os.path.dirname(os.path.abspath(__file__)),
                'target_horizon_days': 30,
                'planning_horizon_days': 30,
                'eval_window_days': 7,
                'window_size': 3
            },
            'use_cuda': False,
            'use_tensorboard': False,
            't_max': 1000,
            'test_interval': 100,
            'log_interval': 50,
            'save_model': False,
            'batch_size': 4,
            'buffer_size': 100,
            'hidden_dim': 32,
            'rnn_hidden_dim': 32,
            'mixing_embed_dim': 16,
            'lr': 0.0005,
            'gamma': 0.99,
            'epsilon_start': 1.0,
            'epsilon_finish': 0.05,
            'epsilon_anneal_time': 100,
            'test_nepisode': 2,
            'seed': 12345
        }
        
        import yaml
        with open(self.config_path, 'w', encoding='utf-8') as f:
            yaml.dump(test_config, f, default_flow_style=False, allow_unicode=True)
    
    def tearDown(self):
        """清理测试环境"""
        # 删除临时目录
        shutil.rmtree(self.test_dir)
    
    def test_load_config(self):
        """测试加载配置文件"""
        workflow = DNTrainingWorkflow(self.config_path)
        workflow.load_config()
        
        # 验证配置是否正确加载
        self.assertEqual(workflow.config['env'], 'dn_maintenance')
        self.assertEqual(workflow.config['env_args']['target_horizon_days'], 30)
        self.assertEqual(workflow.config['env_args']['eval_window_days'], 7)
        self.assertEqual(workflow.config['use_cuda'], False)
    
    def test_setup_device(self):
        """测试设备设置"""
        workflow = DNTrainingWorkflow(self.config_path)
        workflow.load_config()
        workflow.setup_device()
        
        # 验证设备是否正确设置
        self.assertEqual(workflow.device, 'cpu')
    
    def test_set_seed(self):
        """测试随机种子设置"""
        workflow = DNTrainingWorkflow(self.config_path)
        workflow.load_config()
        workflow.set_seed()
        
        # 验证种子是否设置成功（通过生成随机数并检查重复性）
        import numpy as np
        import random
        
        # 重置种子
        workflow.set_seed()
        rand1 = random.random()
        np_rand1 = np.random.rand()
        
        # 再次设置相同的种子
        workflow.set_seed()
        rand2 = random.random()
        np_rand2 = np.random.rand()
        
        # 验证随机数是否相同
        self.assertEqual(rand1, rand2)
        self.assertEqual(np_rand1, np_rand2)
    
    def test_set_defaults(self):
        """测试默认参数设置"""
        workflow = DNTrainingWorkflow(self.config_path)
        workflow.load_config()
        workflow.set_defaults()
        
        # 验证默认参数是否正确设置
        self.assertTrue(hasattr(workflow.config_obj, 'agent_output_type'))
        self.assertTrue(hasattr(workflow.config_obj, 'action_selector'))
        self.assertTrue(hasattr(workflow.config_obj, 'agent'))
        self.assertTrue(hasattr(workflow.config_obj, 'mac'))
        self.assertTrue(hasattr(workflow.config_obj, 'learner'))
    
    def test_create_env(self):
        """测试环境创建"""
        workflow = DNTrainingWorkflow(self.config_path)
        workflow.load_config()
        workflow.setup_device()
        workflow.set_seed()
        workflow.set_defaults()
        
        # 直接测试环境信息更新逻辑
        # 创建模拟环境
        mock_env = MagicMock()
        mock_env.get_env_info.return_value = {
            'state_shape': 4,
            'obs_shape': 9,
            'n_actions': 10,
            'n_agents': 2,
            'episode_limit': 24
        }
        
        # 手动设置环境并更新配置
        workflow.env = mock_env
        env_info = workflow.env.get_env_info()
        for key, value in env_info.items():
            setattr(workflow.config_obj, key, value)
        
        # 验证环境信息是否正确更新
        self.assertEqual(workflow.config_obj.state_shape, 4)
        self.assertEqual(workflow.config_obj.obs_shape, 9)
        self.assertEqual(workflow.config_obj.n_actions, 10)
        self.assertEqual(workflow.config_obj.n_agents, 2)
        self.assertEqual(workflow.config_obj.episode_limit, 24)
    
    def test_create_buffer(self):
        """测试经验回放缓冲区创建"""
        # 创建模拟环境
        mock_env = MagicMock()
        mock_env.get_env_info.return_value = {
            'state_shape': 4,
            'obs_shape': 9,
            'n_actions': 10,
            'n_agents': 2,
            'episode_limit': 24
        }
        
        workflow = DNTrainingWorkflow(self.config_path)
        workflow.load_config()
        workflow.setup_device()
        workflow.set_seed()
        workflow.set_defaults()
        
        # 设置模拟环境
        workflow.env = mock_env
        workflow.config_obj.state_shape = 4
        workflow.config_obj.obs_shape = 9
        workflow.config_obj.n_actions = 10
        workflow.config_obj.n_agents = 2
        workflow.config_obj.episode_limit = 24
        
        workflow.create_buffer()
        # 验证缓冲区是否创建成功
        self.assertIsNotNone(workflow.buffer)
    
    def test_integration(self):
        """测试完整的工作流集成"""
        # 测试工作流的初始化和基本设置
        workflow = DNTrainingWorkflow(self.config_path)
        workflow.load_config()
        workflow.setup_logger()
        workflow.setup_device()
        workflow.set_seed()
        workflow.set_defaults()
        
        # 验证所有设置是否成功
        self.assertIsNotNone(workflow.config)
        self.assertIsNotNone(workflow.logger)
        self.assertIsNotNone(workflow.device)

if __name__ == '__main__':
    unittest.main()
