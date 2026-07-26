#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检修任务库管理模块
"""

import json
import os
import random
from datetime import datetime, timedelta
import pandas as pd
from .data_utils import load_network_data
from .security_utils import validate_input, log_security_event, secure_file_operations
try:
    from task_definition import (
        DEFAULT_EVAL_WINDOW_DAYS,
        build_task_definition_metadata,
        resolve_planning_horizon_days,
    )
except ImportError:
    from DN_Maintenance.task_definition import (
        DEFAULT_EVAL_WINDOW_DAYS,
        build_task_definition_metadata,
        resolve_planning_horizon_days,
    )


class TaskLibrary:
    """检修任务库管理类"""
    
    def __init__(self, data_dir, library_path='task_library.json'):
        """
        初始化任务库
        
        Args:
            data_dir: 数据目录路径
            library_path: 任务库文件路径
        """
        self.data_dir = data_dir
        self.library_path = os.path.join(data_dir, library_path)
        self.tasks = []
        self.net = None
        self.feeders = None
        self.feeder_map = None
        self._load_network_data()
        self._load_library()
    
    def _load_network_data(self):
        """加载网络数据"""
        try:
            net, feeders, feeder_map, _, _ = load_network_data(self.data_dir)
            if net is not None:
                self.net = net
                self.feeders = feeders
                self.feeder_map = feeder_map
                log_security_event('INFO', '网络数据加载成功，用于任务生成')
            else:
                log_security_event('ERROR', '网络数据加载失败，任务生成功能将不可用')
        except Exception as e:
            log_security_event('ERROR', '加载网络数据失败', {'error': str(e)})
    
    @secure_file_operations
    def _load_library(self):
        """加载任务库"""
        if os.path.exists(self.library_path):
            try:
                with open(self.library_path, 'r', encoding='utf-8') as f:
                    self.tasks = json.load(f)
                log_security_event('INFO', '任务库加载成功', {'task_count': len(self.tasks)})
            except Exception as e:
                log_security_event('ERROR', '加载任务库失败', {'error': str(e)})
                self.tasks = []
        else:
            log_security_event('INFO', '任务库文件不存在，创建新的任务库')
            self.tasks = []
    
    @secure_file_operations
    def save_library(self):
        """保存任务库"""
        try:
            with open(self.library_path, 'w', encoding='utf-8') as f:
                json.dump(self.tasks, f, ensure_ascii=False, indent=2)
            log_security_event('INFO', '任务库保存成功', {'task_count': len(self.tasks)})
            return True
        except Exception as e:
            log_security_event('ERROR', '保存任务库失败', {'error': str(e)})
            return False
    
    def generate_tasks(
        self,
        n_nodes=10,
        n_lines=20,
        n_switches=10,
        start_date="2025-05-01",
        planning_horizon_days=None,
        days_span=None,
    ):
        """
        生成检修任务
        
        Args:
            n_nodes: 节点检修任务数量
            n_lines: 线路检修任务数量
            n_switches: 开关检修任务数量
            start_date: 开始日期
            planning_horizon_days: 正式计划时间范围（天）
            days_span: planning_horizon_days 的兼容别名
        
        Returns:
            生成的任务列表
        """
        if self.net is None:
            log_security_event('ERROR', '网络数据未加载，无法生成任务')
            return []
        
        planning_days = resolve_planning_horizon_days(
            planning_horizon_days=planning_horizon_days,
            days_span=days_span,
        )
        generated_tasks = []
        task_id = len(self.tasks) + 1
        
        # 生成节点检修任务
        if n_nodes > 0:
            all_buses = list(self.net.bus.index)
            selected_buses = random.sample(all_buses, min(n_nodes, len(all_buses)))
            for bus_id in selected_buses:
                task = self._create_node_task(bus_id, task_id, start_date, planning_days)
                generated_tasks.append(task)
                self.tasks.append(task)
                task_id += 1
        
        # 生成线路检修任务
        if n_lines > 0:
            all_lines = list(self.net.line.index)
            selected_lines = random.sample(all_lines, min(n_lines, len(all_lines)))
            for line_id in selected_lines:
                task = self._create_line_task(line_id, task_id, start_date, planning_days)
                generated_tasks.append(task)
                self.tasks.append(task)
                task_id += 1
        
        # 生成开关检修任务
        if n_switches > 0:
            all_switches = list(self.net.switch.index)
            selected_switches = random.sample(all_switches, min(n_switches, len(all_switches)))
            for switch_id in selected_switches:
                task = self._create_switch_task(switch_id, task_id, start_date, planning_days)
                generated_tasks.append(task)
                self.tasks.append(task)
                task_id += 1
        
        log_security_event('INFO', '任务生成完成', {'generated_count': len(generated_tasks)})
        self.save_library()
        return generated_tasks
    
    def _create_node_task(self, bus_id, task_id, start_date, days_span):
        """创建节点检修任务"""
        # 尝试不同类型的键查找馈线ID
        feeder_id = self.feeder_map.get(bus_id, 0)
        if feeder_id == 0:
            # 尝试字符串类型的键
            feeder_id = self.feeder_map.get(str(bus_id), 0)
        related_equipment = {
            "lines": [],
            "switches": [],
            "trafos": []
        }
        
        # 查找相关设备
        for idx, line in self.net.line.iterrows():
            if line["from_bus"] == bus_id or line["to_bus"] == bus_id:
                related_equipment["lines"].append(int(idx))
        
        for idx, switch in self.net.switch.iterrows():
            if switch["bus"] == bus_id:
                related_equipment["switches"].append(int(idx))
        
        if hasattr(self.net, 'trafo'):
            for idx, trafo in self.net.trafo.iterrows():
                if trafo["hv_bus"] == bus_id or trafo["lv_bus"] == bus_id:
                    related_equipment["trafos"].append(int(idx))
        
        node_name = self.net.bus.at[bus_id, "name"] if "name" in self.net.bus.columns else f"bus{bus_id}"
        
        return {
            "task_id": task_id,
            "task_type": "node",
            "feeder_id": feeder_id,
            "node_id": bus_id,
            "node_name": node_name,
            "action": "检修",
            "start_time": self._get_random_datetime(start_date, days_span),
            "duration_h": random.choice([4, 6, 8]),
            "priority": random.randint(1, 3),
            "equipment": related_equipment,
            "equipment_counts": {k: len(v) for k, v in related_equipment.items()},
            "affected_buses": [bus_id],
            "needs_transfer": True,
            "desc": f"节点{node_name}({bus_id})检修计划",
            "created_at": datetime.now().isoformat(),
            "status": "pending",
            **build_task_definition_metadata(
                eval_window_days=DEFAULT_EVAL_WINDOW_DAYS,
                planning_horizon_days=days_span,
            ),
        }
    
    def _create_line_task(self, line_id, task_id, start_date, days_span):
        """创建线路检修任务"""
        line = self.net.line.loc[line_id]
        from_bus = line["from_bus"]
        to_bus = line["to_bus"]
        # 尝试不同类型的键查找馈线ID
        feeder_id = self.feeder_map.get(from_bus, 0)
        if feeder_id == 0:
            # 尝试字符串类型的键
            feeder_id = self.feeder_map.get(str(from_bus), 0)
        
        return {
            "task_id": task_id,
            "task_type": "line",
            "feeder_id": feeder_id,
            "line_id": line_id,
            "from_bus": from_bus,
            "to_bus": to_bus,
            "action": "检修",
            "start_time": self._get_random_datetime(start_date, days_span),
            "duration_h": random.choice([6, 8, 10]),
            "priority": random.randint(1, 3),
            "affected_buses": [from_bus, to_bus],
            "needs_transfer": True,
            "desc": f"线路{line_id}检修计划",
            "created_at": datetime.now().isoformat(),
            "status": "pending",
            **build_task_definition_metadata(
                eval_window_days=DEFAULT_EVAL_WINDOW_DAYS,
                planning_horizon_days=days_span,
            ),
        }
    
    def _create_switch_task(self, switch_id, task_id, start_date, days_span):
        """创建开关检修任务"""
        switch = self.net.switch.loc[switch_id]
        bus = switch["bus"]
        # 尝试不同类型的键查找馈线ID
        feeder_id = self.feeder_map.get(bus, 0)
        if feeder_id == 0:
            # 尝试字符串类型的键
            feeder_id = self.feeder_map.get(str(bus), 0)
        
        return {
            "task_id": task_id,
            "task_type": "switch",
            "feeder_id": feeder_id,
            "switch_id": switch_id,
            "bus": bus,
            "action": "检修",
            "start_time": self._get_random_datetime(start_date, days_span),
            "duration_h": random.choice([2, 4, 6]),
            "priority": random.randint(1, 3),
            "affected_buses": [bus],
            "needs_transfer": True,
            "desc": f"开关{switch_id}检修计划",
            "created_at": datetime.now().isoformat(),
            "status": "pending",
            **build_task_definition_metadata(
                eval_window_days=DEFAULT_EVAL_WINDOW_DAYS,
                planning_horizon_days=days_span,
            ),
        }
    
    def _get_random_datetime(self, start_date, days_span):
        """获取随机日期时间"""
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        random_day = random.randint(0, days_span - 1)
        random_hour = random.randint(7, 17)
        dt = start_dt + timedelta(days=random_day)
        return f"{dt.strftime('%Y-%m-%d')} {random_hour:02d}:00"
    
    def get_tasks(self, filters=None):
        """
        获取任务列表
        
        Args:
            filters: 过滤条件
        
        Returns:
            过滤后的任务列表
        """
        if filters is None:
            return self.tasks
        
        filtered_tasks = []
        for task in self.tasks:
            match = True
            for key, value in filters.items():
                if key not in task or task[key] != value:
                    match = False
                    break
            if match:
                filtered_tasks.append(task)
        
        return filtered_tasks
    
    def get_task_by_id(self, task_id):
        """
        根据任务ID获取任务
        
        Args:
            task_id: 任务ID
        
        Returns:
            任务对象或None
        """
        for task in self.tasks:
            if task.get('task_id') == task_id:
                return task
        return None
    
    def update_task(self, task_id, updates):
        """
        更新任务
        
        Args:
            task_id: 任务ID
            updates: 更新内容
        
        Returns:
            是否更新成功
        """
        for i, task in enumerate(self.tasks):
            if task.get('task_id') == task_id:
                self.tasks[i].update(updates)
                self.tasks[i]['updated_at'] = datetime.now().isoformat()
                self.save_library()
                log_security_event('INFO', '任务更新成功', {'task_id': task_id})
                return True
        log_security_event('WARNING', '任务更新失败，任务不存在', {'task_id': task_id})
        return False
    
    def delete_task(self, task_id):
        """
        删除任务
        
        Args:
            task_id: 任务ID
        
        Returns:
            是否删除成功
        """
        for i, task in enumerate(self.tasks):
            if task.get('task_id') == task_id:
                del self.tasks[i]
                self.save_library()
                log_security_event('INFO', '任务删除成功', {'task_id': task_id})
                return True
        log_security_event('WARNING', '任务删除失败，任务不存在', {'task_id': task_id})
        return False
    
    def export_to_csv(self, output_path='task_library.csv'):
        """
        导出任务库到CSV文件
        
        Args:
            output_path: 输出文件路径
        
        Returns:
            是否导出成功
        """
        try:
            df = pd.DataFrame(self.tasks)
            df.to_csv(output_path, index=False, encoding='utf-8-sig')
            log_security_event('INFO', '任务库导出成功', {'output_path': output_path})
            return True
        except Exception as e:
            log_security_event('ERROR', '任务库导出失败', {'error': str(e)})
            return False
    
    def import_from_csv(self, input_path):
        """
        从CSV文件导入任务库
        
        Args:
            input_path: 输入文件路径
        
        Returns:
            是否导入成功
        """
        try:
            df = pd.read_csv(input_path)
            new_tasks = df.to_dict('records')
            
            # 处理数据类型
            for task in new_tasks:
                if 'task_id' in task:
                    task['task_id'] = int(task['task_id'])
                if 'priority' in task:
                    task['priority'] = int(task['priority'])
                if 'duration_h' in task:
                    task['duration_h'] = int(task['duration_h'])
            
            self.tasks.extend(new_tasks)
            self.save_library()
            log_security_event('INFO', '任务库导入成功', {'imported_count': len(new_tasks)})
            return True
        except Exception as e:
            log_security_event('ERROR', '任务库导入失败', {'error': str(e)})
            return False
    
    def get_statistics(self):
        """
        获取任务库统计信息
        
        Returns:
            统计信息字典
        """
        stats = {
            'total_tasks': len(self.tasks),
            'tasks_by_type': {},
            'tasks_by_priority': {},
            'tasks_by_status': {},
            'tasks_by_feeder': {}
        }
        
        for task in self.tasks:
            # 按类型统计
            task_type = task.get('task_type', 'unknown')
            stats['tasks_by_type'][task_type] = stats['tasks_by_type'].get(task_type, 0) + 1
            
            # 按优先级统计
            priority = task.get('priority', 0)
            stats['tasks_by_priority'][priority] = stats['tasks_by_priority'].get(priority, 0) + 1
            
            # 按状态统计
            status = task.get('status', 'pending')
            stats['tasks_by_status'][status] = stats['tasks_by_status'].get(status, 0) + 1
            
            # 按馈线统计
            feeder_id = task.get('feeder_id', 0)
            stats['tasks_by_feeder'][feeder_id] = stats['tasks_by_feeder'].get(feeder_id, 0) + 1
        
        return stats
