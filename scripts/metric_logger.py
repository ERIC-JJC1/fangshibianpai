#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
逐步潮流指标记录器
用于在真实运行中采集并保存每一步的潮流计算指标
"""

import os
import csv
from datetime import datetime
from typing import List, Dict, Any, Optional


class StepMetricLogger:
    """逐步指标记录器"""
    
    def __init__(self, output_dir: str, run_id: str, method: str):
        """
        初始化记录器
        
        Args:
            output_dir: 输出目录
            run_id: 运行标识
            method: 方法类型（rl_only / hybrid_lora）
        """
        self.output_dir = output_dir
        self.run_id = run_id
        self.method = method
        self.csv_file = os.path.join(output_dir, f'{method}_step_metrics.csv')
        self.step_data = []
        
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)
    
    def record_step(self, 
                    step: int,
                    total_reward: float,
                    min_voltage: float,
                    max_voltage: float,
                    avg_voltage: float,
                    voltage_violations: int,
                    avg_loading: float,
                    max_loading: float,
                    line_overloads: int,
                    power_loss: Optional[float] = None,
                    convergence_flag: bool = True,
                    slot_reward: Optional[float] = None):
        """
        记录一步的数据
        
        Args:
            step: 步数
            total_reward: 总奖励
            min_voltage: 最小电压 (p.u.)
            max_voltage: 最大电压 (p.u.)
            avg_voltage: 平均电压 (p.u.)
            voltage_violations: 电压越限次数
            avg_loading: 平均线路负载率 (%)
            max_loading: 最大线路负载率 (%)
            line_overloads: 线路过载次数
            power_loss: 网损 (MW)
            convergence_flag: 收敛标志
            slot_reward: 时间槽奖励
        """
        record = {
            'run_id': self.run_id,
            'method': self.method,
            'step': step,
            'total_reward': total_reward,
            'slot_reward': slot_reward if slot_reward is not None else '',
            'min_voltage': min_voltage,
            'max_voltage': max_voltage,
            'avg_voltage': avg_voltage,
            'voltage_violations': voltage_violations,
            'avg_loading': avg_loading,
            'max_loading': max_loading,
            'line_overloads': line_overloads,
            'power_loss': power_loss if power_loss is not None else '',
            'convergence_flag': 1 if convergence_flag else 0,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        self.step_data.append(record)
    
    def save(self):
        """保存数据到 CSV 文件"""
        if not self.step_data:
            print(f"警告：没有数据需要保存")
            return
        
        fieldnames = [
            'run_id', 'method', 'step', 'total_reward', 'slot_reward',
            'min_voltage', 'max_voltage', 'avg_voltage',
            'voltage_violations', 'avg_loading', 'max_loading', 'line_overloads',
            'power_loss', 'convergence_flag', 'timestamp'
        ]
        
        with open(self.csv_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.step_data)
        
        print(f"数据已保存至：{self.csv_file}")
        print(f"共记录 {len(self.step_data)} 步")
    
    def get_summary(self) -> Dict[str, Any]:
        """获取汇总统计"""
        if not self.step_data:
            return {}
        
        # 提取数值字段
        min_voltages = [d['min_voltage'] for d in self.step_data if d['min_voltage'] is not None]
        max_loadings = [d['max_loading'] for d in self.step_data if d['max_loading'] is not None]
        voltage_violations_total = sum(d['voltage_violations'] for d in self.step_data)
        line_overloads_total = sum(d['line_overloads'] for d in self.step_data)
        power_losses = [d['power_loss'] for d in self.step_data if d['power_loss'] is not None and d['power_loss'] != '']
        total_rewards = [d['total_reward'] for d in self.step_data]
        
        summary = {
            'min_voltage_min': min(min_voltages) if min_voltages else None,
            'max_loading_max': max(max_loadings) if max_loadings else None,
            'voltage_violations_total': voltage_violations_total,
            'line_overloads_total': line_overloads_total,
            'power_loss_avg': sum(power_losses) / len(power_losses) if power_losses else None,
            'total_reward_sum': sum(total_rewards),
            'total_reward_avg': sum(total_rewards) / len(total_rewards) if total_rewards else None,
            'steps': len(self.step_data)
        }
        
        return summary


def create_metric_callback(logger: StepMetricLogger):
    """
    创建回调函数用于环境调用
    
    Args:
        logger: 记录器实例
    
    Returns:
        回调函数
    """
    def metric_callback(step: int, 
                       total_reward: float, 
                       test_results: List[Dict[str, Any]]):
        """
        回调函数，用于从环境采集指标
        
        Args:
            step: 当前步数
            total_reward: 总奖励
            test_results: 所有时间槽的测试结果
        """
        # 从 test_results 中提取汇总指标
        valid_results = [r for r in test_results if r.get('power_flow_success', False)]
        
        if valid_results:
            # 电压统计
            all_voltages = []
            voltage_violations = 0
            for r in valid_results:
                if 'voltages' in r:
                    all_voltages.extend(r['voltages'])
                if 'voltage_violations' in r:
                    voltage_violations += r['voltage_violations']
            
            min_voltage = min(all_voltages) if all_voltages else 1.0
            max_voltage = max(all_voltages) if all_voltages else 1.0
            avg_voltage = sum(all_voltages) / len(all_voltages) if all_voltages else 1.0
            
            # 线路负载统计
            all_loadings = []
            line_overloads = 0
            for r in valid_results:
                if 'line_loading' in r:
                    all_loadings.extend(r['line_loading'])
                if 'line_overloads' in r:
                    line_overloads += r['line_overloads']
            
            avg_loading = sum(all_loadings) / len(all_loadings) if all_loadings else 0.0
            max_loading = max(all_loadings) if all_loadings else 0.0
            
            # 网损（如果有）
            power_loss = None
            if 'power_loss' in valid_results[0]:
                power_loss = sum(r.get('power_loss', 0) for r in valid_results)
            
            # 收敛标志
            convergence_flag = all(r.get('power_flow_success', False) for r in valid_results)
            
            # 记录数据
            logger.record_step(
                step=step,
                total_reward=total_reward,
                min_voltage=min_voltage,
                max_voltage=max_voltage,
                avg_voltage=avg_voltage,
                voltage_violations=voltage_violations,
                avg_loading=avg_loading,
                max_loading=max_loading,
                line_overloads=line_overloads,
                power_loss=power_loss,
                convergence_flag=convergence_flag
            )
        else:
            # 如果没有成功结果，记录失败数据
            logger.record_step(
                step=step,
                total_reward=total_reward,
                min_voltage=0.0,
                max_voltage=0.0,
                avg_voltage=0.0,
                voltage_violations=999,
                avg_loading=0.0,
                max_loading=0.0,
                line_overloads=999,
                power_loss=None,
                convergence_flag=False
            )
    
    return metric_callback
