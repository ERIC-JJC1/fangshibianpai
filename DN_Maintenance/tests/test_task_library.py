#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
任务库测试用例
"""

import os
import sys
import unittest
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.task_library import TaskLibrary

class TestTaskLibrary(unittest.TestCase):
    """任务库测试类"""
    
    def setUp(self):
        """设置测试环境"""
        self.data_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.test_library_path = os.path.join(self.data_dir, 'test_task_library.json')
        
        # 清理测试文件
        if os.path.exists(self.test_library_path):
            os.remove(self.test_library_path)
        
        # 初始化任务库
        self.task_library = TaskLibrary(self.data_dir, self.test_library_path)
    
    def tearDown(self):
        """清理测试环境"""
        if os.path.exists(self.test_library_path):
            os.remove(self.test_library_path)
    
    def test_init(self):
        """测试任务库初始化"""
        self.assertIsInstance(self.task_library, TaskLibrary)
        self.assertEqual(len(self.task_library.tasks), 0)
    
    def test_generate_tasks(self):
        """测试任务生成"""
        # 生成测试任务
        tasks = self.task_library.generate_tasks(n_nodes=2, n_lines=2, n_switches=2)
        self.assertEqual(len(tasks), 6)
        self.assertEqual(len(self.task_library.tasks), 6)
        
        # 验证任务类型
        task_types = [task['task_type'] for task in tasks]
        self.assertIn('node', task_types)
        self.assertIn('line', task_types)
        self.assertIn('switch', task_types)
    
    def test_get_tasks(self):
        """测试获取任务列表"""
        # 生成测试任务
        self.task_library.generate_tasks(n_nodes=1, n_lines=1, n_switches=1)
        
        # 获取所有任务
        all_tasks = self.task_library.get_tasks()
        self.assertEqual(len(all_tasks), 3)
        
        # 按类型过滤
        node_tasks = self.task_library.get_tasks({'task_type': 'node'})
        self.assertEqual(len(node_tasks), 1)
        
        # 按优先级过滤
        high_priority_tasks = self.task_library.get_tasks({'priority': 3})
        self.assertGreaterEqual(len(high_priority_tasks), 0)
    
    def test_get_task_by_id(self):
        """测试根据ID获取任务"""
        # 生成测试任务
        tasks = self.task_library.generate_tasks(n_nodes=1, n_lines=0, n_switches=0)
        task_id = tasks[0]['task_id']
        
        # 获取任务
        task = self.task_library.get_task_by_id(task_id)
        self.assertIsNotNone(task)
        self.assertEqual(task['task_id'], task_id)
        
        # 获取不存在的任务
        non_existent_task = self.task_library.get_task_by_id(9999)
        self.assertIsNone(non_existent_task)
    
    def test_update_task(self):
        """测试更新任务"""
        # 生成测试任务
        tasks = self.task_library.generate_tasks(n_nodes=1, n_lines=0, n_switches=0)
        task_id = tasks[0]['task_id']
        
        # 更新任务
        updates = {'status': 'completed', 'priority': 2}
        success = self.task_library.update_task(task_id, updates)
        self.assertTrue(success)
        
        # 验证更新
        task = self.task_library.get_task_by_id(task_id)
        self.assertEqual(task['status'], 'completed')
        self.assertEqual(task['priority'], 2)
        self.assertIn('updated_at', task)
    
    def test_delete_task(self):
        """测试删除任务"""
        # 生成测试任务
        tasks = self.task_library.generate_tasks(n_nodes=2, n_lines=0, n_switches=0)
        task_id = tasks[0]['task_id']
        
        # 删除任务
        success = self.task_library.delete_task(task_id)
        self.assertTrue(success)
        
        # 验证删除
        task = self.task_library.get_task_by_id(task_id)
        self.assertIsNone(task)
        self.assertEqual(len(self.task_library.tasks), 1)
    
    def test_export_to_csv(self):
        """测试导出任务库到CSV"""
        # 生成测试任务
        self.task_library.generate_tasks(n_nodes=2, n_lines=2, n_switches=2)
        
        # 导出到CSV
        output_path = os.path.join(self.data_dir, 'test_task_library.csv')
        success = self.task_library.export_to_csv(output_path)
        self.assertTrue(success)
        self.assertTrue(os.path.exists(output_path))
        
        # 清理测试文件
        if os.path.exists(output_path):
            os.remove(output_path)
    
    def test_import_from_csv(self):
        """测试从CSV导入任务库"""
        # 生成测试任务并导出
        self.task_library.generate_tasks(n_nodes=1, n_lines=1, n_switches=1)
        output_path = os.path.join(self.data_dir, 'test_import.csv')
        self.task_library.export_to_csv(output_path)
        
        # 清空任务库
        self.task_library.tasks = []
        self.task_library.save_library()
        
        # 导入任务
        success = self.task_library.import_from_csv(output_path)
        self.assertTrue(success)
        self.assertEqual(len(self.task_library.tasks), 3)
        
        # 清理测试文件
        if os.path.exists(output_path):
            os.remove(output_path)
    
    def test_get_statistics(self):
        """测试获取统计信息"""
        # 生成测试任务
        self.task_library.generate_tasks(n_nodes=2, n_lines=3, n_switches=1)
        
        # 获取统计信息
        stats = self.task_library.get_statistics()
        
        # 验证统计信息
        self.assertEqual(stats['total_tasks'], 6)
        self.assertEqual(stats['tasks_by_type']['node'], 2)
        self.assertEqual(stats['tasks_by_type']['line'], 3)
        self.assertEqual(stats['tasks_by_type']['switch'], 1)

if __name__ == '__main__':
    unittest.main()
