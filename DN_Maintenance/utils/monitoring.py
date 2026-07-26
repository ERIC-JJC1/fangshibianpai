#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
系统监控模块
"""

import os
import time
import psutil
import logging
from datetime import datetime

# 配置监控日志
monitoring_logger = logging.getLogger('monitoring')
monitoring_logger.setLevel(logging.INFO)

# 创建文件处理器
log_file = os.path.join(os.path.dirname(__file__), '..', 'logs', 'monitoring.log')
file_handler = logging.FileHandler(log_file)
file_handler.setLevel(logging.INFO)

# 创建格式化器
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
file_handler.setFormatter(formatter)

# 添加处理器
monitoring_logger.addHandler(file_handler)

class SystemMonitor:
    """系统监控类"""
    
    def __init__(self):
        """初始化监控器"""
        self.start_time = time.time()
        self.process = psutil.Process()
        monitoring_logger.info('系统监控器初始化成功')
    
    def get_system_status(self):
        """
        获取系统状态
        
        Returns:
            系统状态字典
        """
        try:
            # 系统信息
            cpu_percent = psutil.cpu_percent(interval=0.1)
            memory = psutil.virtual_memory()
            disk = psutil.disk_usage('/')
            
            # 进程信息
            process_memory = self.process.memory_info()
            process_cpu = self.process.cpu_percent(interval=0.1)
            
            status = {
                'timestamp': datetime.now().isoformat(),
                'uptime': time.time() - self.start_time,
                'system': {
                    'cpu_percent': cpu_percent,
                    'memory_percent': memory.percent,
                    'memory_used': memory.used / (1024 * 1024 * 1024),  # GB
                    'memory_total': memory.total / (1024 * 1024 * 1024),  # GB
                    'disk_percent': disk.percent,
                    'disk_used': disk.used / (1024 * 1024 * 1024),  # GB
                    'disk_total': disk.total / (1024 * 1024 * 1024)  # GB
                },
                'process': {
                    'cpu_percent': process_cpu,
                    'memory_used': process_memory.rss / (1024 * 1024),  # MB
                    'memory_percent': process_memory.rss / (psutil.virtual_memory().total) * 100,
                    'threads': self.process.num_threads()
                }
            }
            
            return status
        except Exception as e:
            monitoring_logger.error(f"获取系统状态失败: {e}")
            return {
                'timestamp': datetime.now().isoformat(),
                'error': str(e)
            }
    
    def log_system_status(self):
        """记录系统状态"""
        status = self.get_system_status()
        if 'error' in status:
            monitoring_logger.error(f"系统状态异常: {status['error']}")
        else:
            monitoring_logger.info(f"系统状态: CPU={status['system']['cpu_percent']}%, 内存={status['system']['memory_percent']}%, 进程CPU={status['process']['cpu_percent']}%, 进程内存={status['process']['memory_used']:.2f}MB")
    
    def monitor_task_execution(self, task_name, func, *args, **kwargs):
        """
        监控任务执行
        
        Args:
            task_name: 任务名称
            func: 任务函数
            *args: 函数参数
            **kwargs: 函数关键字参数
        
        Returns:
            函数执行结果
        """
        start_time = time.time()
        start_memory = self.process.memory_info().rss
        
        monitoring_logger.info(f"开始执行任务: {task_name}")
        
        try:
            result = func(*args, **kwargs)
            execution_time = time.time() - start_time
            end_memory = self.process.memory_info().rss
            memory_used = (end_memory - start_memory) / (1024 * 1024)  # MB
            
            monitoring_logger.info(f"任务执行完成: {task_name}, 耗时={execution_time:.2f}秒, 内存变化={memory_used:.2f}MB")
            
            return result
        except Exception as e:
            execution_time = time.time() - start_time
            monitoring_logger.error(f"任务执行失败: {task_name}, 耗时={execution_time:.2f}秒, 错误={str(e)}")
            raise
    
    def check_health(self):
        """
        检查系统健康状态
        
        Returns:
            健康状态字典
        """
        status = self.get_system_status()
        
        if 'error' in status:
            return {
                'status': 'error',
                'message': status['error']
            }
        
        # 检查CPU使用率
        if status['system']['cpu_percent'] > 90:
            return {
                'status': 'warning',
                'message': f'CPU使用率过高: {status["system"]["cpu_percent"]}%'
            }
        
        # 检查内存使用率
        if status['system']['memory_percent'] > 90:
            return {
                'status': 'warning',
                'message': f'内存使用率过高: {status["system"]["memory_percent"]}%'
            }
        
        # 检查磁盘使用率
        if status['system']['disk_percent'] > 90:
            return {
                'status': 'warning',
                'message': f'磁盘使用率过高: {status["system"]["disk_percent"]}%'
            }
        
        # 检查进程CPU使用率
        if status['process']['cpu_percent'] > 90:
            return {
                'status': 'warning',
                'message': f'进程CPU使用率过高: {status["process"]["cpu_percent"]}%'
            }
        
        # 检查进程内存使用率
        if status['process']['memory_percent'] > 50:
            return {
                'status': 'warning',
                'message': f'进程内存使用率过高: {status["process"]["memory_percent"]}%'
            }
        
        return {
            'status': 'healthy',
            'message': '系统运行正常'
        }
    
    def log_health_check(self):
        """记录健康检查结果"""
        health = self.check_health()
        if health['status'] == 'healthy':
            monitoring_logger.info(f"健康检查: {health['message']}")
        else:
            monitoring_logger.warning(f"健康检查: {health['status']} - {health['message']}")

# 全局监控器实例
monitor = SystemMonitor()

# 监控装饰器
def monitored_task(task_name):
    """
    监控任务装饰器
    
    Args:
        task_name: 任务名称
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            return monitor.monitor_task_execution(task_name, func, *args, **kwargs)
        return wrapper
    return decorator
