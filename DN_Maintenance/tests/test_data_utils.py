#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据工具测试用例
"""

import os
import sys
import unittest
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_utils import load_network_data, build_region_assets, get_feeder_transfer_schemes

class TestDataUtils(unittest.TestCase):
    """数据工具测试类"""
    
    def setUp(self):
        """设置测试环境"""
        self.data_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    def test_load_network_data(self):
        """测试加载网络数据"""
        # 加载网络数据
        net, feeders, feeder_map, inter_feeder_switch_map, load_data = load_network_data(self.data_dir)
        
        # 验证数据加载
        self.assertIsNotNone(net)
        self.assertIsInstance(feeders, list)
        self.assertIsInstance(feeder_map, dict)
        self.assertIsInstance(inter_feeder_switch_map, dict)
        self.assertIsInstance(load_data, dict)
        
        # 验证网络属性
        self.assertTrue(hasattr(net, 'bus'))
        self.assertTrue(hasattr(net, 'line'))
        self.assertTrue(hasattr(net, 'switch'))
    
    def test_build_region_assets(self):
        """测试构建区域资产"""
        # 加载网络数据
        net, feeders, feeder_map, inter_feeder_switch_map, load_data = load_network_data(self.data_dir)
        
        if net and feeders:
            # 构建区域资产
            region_assets = build_region_assets(net, feeders)
            
            # 验证资产构建
            self.assertIsInstance(region_assets, dict)
            self.assertEqual(len(region_assets), len(feeders))
            
            # 验证资产结构
            for region_id, assets in region_assets.items():
                self.assertIn('buses', assets)
                self.assertIn('lines', assets)
                self.assertIn('switches', assets)
                self.assertIn('trafos', assets)
    
    def test_get_feeder_transfer_schemes(self):
        """测试获取馈线转供方案"""
        # 加载网络数据
        net, feeders, feeder_map, inter_feeder_switch_map, load_data = load_network_data(self.data_dir)
        
        if inter_feeder_switch_map:
            # 测试获取转供方案
            for feeder_id in inter_feeder_switch_map:
                transfer_schemes = get_feeder_transfer_schemes(feeder_id, inter_feeder_switch_map)
                self.assertIsInstance(transfer_schemes, list)
                self.assertGreaterEqual(len(transfer_schemes), 1)
                
                # 验证转供方案结构
                for scheme in transfer_schemes:
                    self.assertIn('id', scheme)
                    self.assertIn('desc', scheme)
                    self.assertIn('switch_ops', scheme)
    
    def test_load_network_data_invalid_dir(self):
        """测试加载无效目录的网络数据"""
        # 测试无效目录
        invalid_dir = '/invalid/path'
        net, feeders, feeder_map, inter_feeder_switch_map, load_data = load_network_data(invalid_dir)
        
        # 验证返回值
        self.assertIsNone(net)
        self.assertIsNone(feeders)
        self.assertIsNone(feeder_map)
        self.assertIsNone(inter_feeder_switch_map)
        self.assertIsNone(load_data)

if __name__ == '__main__':
    unittest.main()
