#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
安全工具函数
"""

import os
import hashlib
import logging
from datetime import datetime

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    filename=os.path.join(os.path.dirname(__file__), '..', 'logs', 'security.log'),
    filemode='a'
)

security_logger = logging.getLogger('security')


def validate_input(input_data, expected_type=None, max_length=None):
    """验证输入数据"""
    if input_data is None:
        security_logger.warning("输入数据为None")
        return False
    
    if expected_type and not isinstance(input_data, expected_type):
        security_logger.warning(f"输入类型错误，期望{expected_type}，实际{type(input_data)}")
        return False
    
    if max_length and len(str(input_data)) > max_length:
        security_logger.warning(f"输入长度超过限制: {len(str(input_data))} > {max_length}")
        return False
    
    return True


def hash_data(data):
    """对数据进行哈希处理"""
    if not data:
        return None
    
    try:
        data_str = str(data).encode('utf-8')
        return hashlib.sha256(data_str).hexdigest()
    except Exception as e:
        security_logger.error(f"哈希处理失败: {e}")
        return None


def check_file_permissions(file_path):
    """检查文件权限"""
    if not os.path.exists(file_path):
        security_logger.warning(f"文件不存在: {file_path}")
        return False
    
    try:
        # 检查文件是否可读
        if not os.access(file_path, os.R_OK):
            security_logger.warning(f"文件不可读: {file_path}")
            return False
        
        # 检查文件是否可写（如果需要）
        if not os.access(file_path, os.W_OK):
            security_logger.info(f"文件不可写: {file_path}")
        
        return True
    except Exception as e:
        security_logger.error(f"检查文件权限失败: {e}")
        return False


def log_security_event(event_type, message, details=None):
    """记录安全事件"""
    event_data = {
        'timestamp': datetime.now().isoformat(),
        'event_type': event_type,
        'message': message,
        'details': details
    }
    
    if event_type == 'ERROR':
        security_logger.error(f"{message} - 详情: {details}")
    elif event_type == 'WARNING':
        security_logger.warning(f"{message} - 详情: {details}")
    else:
        security_logger.info(f"{message} - 详情: {details}")


def validate_network_data(net):
    """验证网络数据的安全性"""
    if net is None:
        security_logger.error("网络数据为None")
        return False
    
    try:
        # 检查网络基本属性
        required_attributes = ['bus', 'line', 'switch']
        for attr in required_attributes:
            if not hasattr(net, attr):
                security_logger.error(f"网络缺少必要属性: {attr}")
                return False
        
        # 检查数据类型
        if not hasattr(net.bus, 'shape'):
            security_logger.error("网络母线数据格式错误")
            return False
        
        security_logger.info("网络数据验证通过")
        return True
    except Exception as e:
        security_logger.error(f"验证网络数据失败: {e}")
        return False


def secure_file_operations(func):
    """安全文件操作装饰器"""
    def wrapper(*args, **kwargs):
        try:
            result = func(*args, **kwargs)
            security_logger.info(f"文件操作成功: {func.__name__}")
            return result
        except Exception as e:
            security_logger.error(f"文件操作失败: {func.__name__} - {e}")
            raise
    return wrapper
