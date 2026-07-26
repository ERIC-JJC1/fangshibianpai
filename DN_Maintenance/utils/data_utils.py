#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据处理工具函数
"""

import json
import os
import networkx as nx
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

# 禁用matplotlib导入以避免numpy 2.x兼容性问题
os.environ['MPLBACKEND'] = 'Agg'

# 阻止pandapower导入plotting模块
import sys
from unittest.mock import Mock

# 创建假的matplotlib和相关模块
sys.modules['matplotlib'] = Mock()
sys.modules['matplotlib.pyplot'] = Mock()
sys.modules['matplotlib.rcsetup'] = Mock()
sys.modules['matplotlib.colors'] = Mock()
sys.modules['matplotlib.scale'] = Mock()
sys.modules['matplotlib.ticker'] = Mock()
sys.modules['matplotlib.transforms'] = Mock()
sys.modules['matplotlib._path'] = Mock()
sys.modules['matplotlib.backend_bases'] = Mock()
sys.modules['seaborn'] = Mock()

# 现在导入pandapower
import pandapower as pp

# 导入安全工具函数
from .security_utils import validate_input, check_file_permissions, log_security_event, validate_network_data, secure_file_operations

def _resolve_bundle_file(data_dir, candidate_names):
    """按候选文件名顺序查找数据 bundle 文件。"""
    for name in candidate_names:
        path = os.path.join(data_dir, name)
        if os.path.exists(path):
            return path
    return os.path.join(data_dir, candidate_names[0])

@lru_cache(maxsize=4)
def load_network_data(data_dir):
    """加载网络数据（带缓存）"""
    print("=== 加载网络数据 ===")
    log_security_event('INFO', '开始加载网络数据', {'data_dir': data_dir})
    
    # 验证输入
    if not validate_input(data_dir, str):
        log_security_event('ERROR', '数据目录路径无效', {'data_dir': data_dir})
        return None, None, None, None, None
    
    # 1. 加载pandapower网络
    net_path = _resolve_bundle_file(
        data_dir,
        ['network.json', 'yantian_402_net_with_impedance_and_loads.json', 'yantian_402_net.json']
    )
    if check_file_permissions(net_path):
        try:
            net = pp.from_json(net_path)
            if validate_network_data(net):
                print(f"  - 加载网络: {len(net.bus)} 母线, {len(net.line)} 线路, {len(net.switch)} 开关")
                log_security_event('INFO', '网络数据加载成功', {'bus_count': len(net.bus), 'line_count': len(net.line), 'switch_count': len(net.switch)})
            else:
                log_security_event('ERROR', '网络数据验证失败', {'net_path': net_path})
                return None, None, None, None, None
        except Exception as e:
            log_security_event('ERROR', '加载网络数据失败', {'error': str(e), 'net_path': net_path})
            print(f"  - 错误: 加载网络数据失败 {e}")
            return None, None, None, None, None
    else:
        log_security_event('WARNING', '网络文件不存在或不可访问', {'net_path': net_path})
        print(f"  - 警告: 网络文件不存在 {net_path}")
        return None, None, None, None, None
    
    # 2. 加载馈线信息
    feeder_path = _resolve_bundle_file(
        data_dir,
        ['feeders.json', 'yantian_402_feeders.json']
    )
    if check_file_permissions(feeder_path):
        try:
            with open(feeder_path, 'r', encoding='utf-8') as f:
                feeder_info = json.load(f)
            feeders = feeder_info.get('feeders', [])
            feeder_map = feeder_info.get('feeder_map', {})
            root_nodes = feeder_info.get('root_nodes', [])
            print(f"  - 加载馈线信息: {len(feeders)} 条馈线")
            log_security_event('INFO', '馈线信息加载成功', {'feeder_count': len(feeders)})
        except Exception as e:
            log_security_event('ERROR', '加载馈线信息失败', {'error': str(e), 'feeder_path': feeder_path})
            print(f"  - 错误: 加载馈线信息失败 {e}")
            feeders = []
            feeder_map = {}
            root_nodes = []
    else:
        log_security_event('WARNING', '馈线文件不存在或不可访问', {'feeder_path': feeder_path})
        print(f"  - 警告: 馈线文件不存在 {feeder_path}")
        feeders = []
        feeder_map = {}
        root_nodes = []
    
    # 3. 加载联络开关映射
    switch_map_path = _resolve_bundle_file(
        data_dir,
        ['inter_feeder_switch_map.json', 'yantian_402_inter_feeder_switch_map.json']
    )
    if check_file_permissions(switch_map_path):
        try:
            with open(switch_map_path, 'r', encoding='utf-8') as f:
                inter_feeder_switch_map = json.load(f)
            print(f"  - 加载联络开关映射")
            log_security_event('INFO', '联络开关映射加载成功', {'switch_map_size': len(inter_feeder_switch_map)})
        except Exception as e:
            log_security_event('ERROR', '加载联络开关映射失败', {'error': str(e), 'switch_map_path': switch_map_path})
            print(f"  - 错误: 加载联络开关映射失败 {e}")
            inter_feeder_switch_map = {}
    else:
        log_security_event('WARNING', '联络开关映射文件不存在或不可访问', {'switch_map_path': switch_map_path})
        print(f"  - 警告: 联络开关映射文件不存在 {switch_map_path}")
        inter_feeder_switch_map = {}
    
    # 4. 加载负荷数据
    load_path = _resolve_bundle_file(
        data_dir,
        ['loads.json', 'yantian_402_loads.json']
    )
    if check_file_permissions(load_path):
        try:
            with open(load_path, 'r', encoding='utf-8') as f:
                load_data = json.load(f)
            print(f"  - 加载负荷数据")
            log_security_event('INFO', '负荷数据加载成功', {'load_data_size': len(load_data)})
        except Exception as e:
            log_security_event('ERROR', '加载负荷数据失败', {'error': str(e), 'load_path': load_path})
            print(f"  - 错误: 加载负荷数据失败 {e}")
            load_data = {}
    else:
        log_security_event('WARNING', '负荷数据文件不存在或不可访问', {'load_path': load_path})
        print(f"  - 警告: 负荷数据文件不存在 {load_path}")
        load_data = {}
    
    log_security_event('INFO', '网络数据加载完成')
    return net, feeders, feeder_map, inter_feeder_switch_map, load_data

def check_network_connectivity(net):
    """检查网络连通性，确保所有节点都能连接到外部电源"""
    try:
        # 构建网络拓扑图
        G = nx.Graph()
        
        # 添加母线节点
        for bus in net.bus.index:
            G.add_node(bus)
        
        # 添加线路连接
        for idx, line in net.line.iterrows():
            if line['in_service']:
                G.add_edge(line['from_bus'], line['to_bus'])
        
        # 添加闭合开关连接
        for idx, switch in net.switch.iterrows():
            if switch['closed']:
                if switch['et'] == 'l':
                    # 对于线路开关，添加对应的线路连接
                    if switch['element'] in net.line.index:
                        line = net.line.loc[switch['element']]
                        G.add_edge(line['from_bus'], line['to_bus'])
                elif switch['et'] == 'b':
                    # 对于母线开关，直接连接母线
                    G.add_edge(switch['bus'], switch['element'])
        
        # 获取外部电源节点
        slack_buses = list(net.ext_grid['bus'])
        
        # 检查每个节点是否连接到至少一个外部电源
        connected_nodes = set()
        for slack_bus in slack_buses:
            if slack_bus in G.nodes():
                connected_nodes.update(nx.node_connected_component(G, slack_bus))
        
        # 计算未连接的节点
        all_nodes = set(net.bus.index)
        isolated_nodes = all_nodes - connected_nodes
        
        # 分析连通性详情
        connectivity_info = {
            'total_nodes': len(all_nodes),
            'connected_nodes': len(connected_nodes),
            'isolated_nodes': len(isolated_nodes),
            'isolated_node_list': list(isolated_nodes),
            'slack_buses': slack_buses
        }
        
        return len(isolated_nodes) == 0, isolated_nodes, connectivity_info
    except Exception as e:
        print(f"检查网络连通性时出错: {e}")
        return False, set(), {'error': str(e)}


def validate_candidate_action(
    task: Dict[str, Any],
    start_slot: int,
    duration_h: int,
    transfer_idx: int,
    total_slots: Optional[int] = None,
    overlap_intervals: Optional[Sequence[Tuple[int, int]]] = None,
    net: Any = None,
) -> Tuple[bool, List[str]]:
    """Lightweight structural validation before sending a candidate to RL/LLM."""
    reasons: List[str] = []
    start_slot = int(start_slot)
    duration_h = int(duration_h)
    transfer_idx = int(transfer_idx)

    if duration_h <= 0:
        reasons.append("non_positive_duration")
    if start_slot < 0:
        reasons.append("negative_start_slot")
    if total_slots is not None and start_slot + max(duration_h, 0) > int(total_slots):
        reasons.append("out_of_eval_window")

    transfer_options = task.get("transfer_options") or []
    if transfer_idx < 0 or transfer_idx >= len(transfer_options):
        reasons.append("invalid_transfer_idx")
        return len(reasons) == 0, reasons

    selected_transfer = transfer_options[transfer_idx] or {}
    switch_ops = selected_transfer.get("switch_ops") or []
    seen_switch_states: Dict[int, bool] = {}
    for op in switch_ops:
        switch_id = op.get("switch_id")
        closed_state = bool(op.get("closed", True))
        if switch_id is None:
            reasons.append("missing_switch_id")
            continue
        try:
            switch_id = int(switch_id)
        except (TypeError, ValueError):
            reasons.append("invalid_switch_id")
            continue
        if net is not None and hasattr(net, "switch") and switch_id not in net.switch.index:
            reasons.append("switch_not_in_network")
        if switch_id in seen_switch_states and seen_switch_states[switch_id] != closed_state:
            reasons.append("contradictory_switch_state")
        seen_switch_states[switch_id] = closed_state

    for other_start, other_duration in overlap_intervals or []:
        other_start = int(other_start)
        other_duration = int(other_duration)
        if start_slot < other_start + other_duration and start_slot + duration_h > other_start:
            reasons.append("schedule_overlap")
            break

    return len(reasons) == 0, reasons


def filter_candidate_records(
    task: Dict[str, Any],
    candidates: Sequence[Dict[str, Any]],
    total_slots: Optional[int] = None,
    overlap_intervals: Optional[Sequence[Tuple[int, int]]] = None,
    net: Any = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (kept, rejected) candidate records with rejection reasons attached."""
    kept: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for candidate in candidates:
        if candidate.get("is_skip", False):
            kept.append(candidate)
            continue
        is_valid, reasons = validate_candidate_action(
            task=task,
            start_slot=int(candidate.get("start_slot", 0)),
            duration_h=int(candidate.get("duration_h", task.get("duration_h", 4))),
            transfer_idx=int(candidate.get("transfer_idx", 0)),
            total_slots=total_slots,
            overlap_intervals=overlap_intervals,
            net=net,
        )
        if is_valid:
            kept.append(candidate)
        else:
            rejected_item = dict(candidate)
            rejected_item["rejection_reasons"] = list(reasons)
            rejected.append(rejected_item)
    return kept, rejected

# def check_n_minus_1_security(net):
#     """执行N-1安全校验，检查单个设备故障时网络是否仍能正常运行"""
#     try:
#         print("=== 执行N-1安全校验 ===")
#         
#         # 存储校验结果
#         n1_results = {
#             'line_checks': [],
#             'switch_checks': [],
#             'overall_status': 'PASS',
#             'failure_count': 0
#         }
#         
#         # 1. 检查线路N-1
#         print("  - 检查线路N-1安全...")
#         for line_idx, line in net.line.iterrows():
#             if not line['in_service']:
#                 continue
#             
#             # 创建网络副本
#             net_copy = pp.from_json(pp.to_json(net))
#             
#             # 模拟线路故障（停用）
#             net_copy.line.loc[line_idx, 'in_service'] = False
#             
#             # 检查连通性
#             is_connected, isolated_nodes, _ = check_network_connectivity(net_copy)
#             
#             # 检查潮流计算
#             power_flow_feasible = True
#             try:
#                 pp.runpp(net_copy, numba=False)
#                 # 检查电压越限
#                 voltage_violations = sum(1 for v in net_copy.res_bus.vm_pu.values if v < 0.95 or v > 1.05)
#                 # 检查线路过载
#                 line_overloads = sum(1 for l in net_copy.res_line.loading_percent.values if l > 100)
#             except:
#                 power_flow_feasible = False
#                 voltage_violations = 999
#                 line_overloads = 999
#             
#             # 记录结果
#             line_result = {
#                 'line_id': line_idx,
#                 'connected': is_connected,
#                 'power_flow_feasible': power_flow_feasible,
#                 'voltage_violations': voltage_violations,
#                 'line_overloads': line_overloads,
#                 'status': 'PASS' if is_connected and power_flow_feasible and voltage_violations == 0 and line_overloads == 0 else 'FAIL'
#             }
#             
#             n1_results['line_checks'].append(line_result)
#             if line_result['status'] == 'FAIL':
#                 n1_results['failure_count'] += 1
#                 n1_results['overall_status'] = 'FAIL'
#                 print(f"    - 线路 {line_idx} N-1校验失败")
#         
#         # 2. 检查开关N-1
#         print("  - 检查开关N-1安全...")
#         for switch_idx, switch in net.switch.iterrows():
#             if not switch['closed']:
#                 continue
#             
#             # 创建网络副本
#             net_copy = pp.from_json(pp.to_json(net))
#             
#             # 模拟开关故障（打开）
#             net_copy.switch.loc[switch_idx, 'closed'] = False
#             
#             # 检查连通性
#             is_connected, isolated_nodes, _ = check_network_connectivity(net_copy)
#             
#             # 检查潮流计算
#             power_flow_feasible = True
#             try:
#                 pp.runpp(net_copy, numba=False)
#                 # 检查电压越限
#                 voltage_violations = sum(1 for v in net_copy.res_bus.vm_pu.values if v < 0.95 or v > 1.05)
#                 # 检查线路过载
#                 line_overloads = sum(1 for l in net_copy.res_line.loading_percent.values if l > 100)
#             except:
#                 power_flow_feasible = False
#                 voltage_violations = 999
#                 line_overloads = 999
#             
#             # 记录结果
#             switch_result = {
#                 'switch_id': switch_idx,
#                 'connected': is_connected,
#                 'power_flow_feasible': power_flow_feasible,
#                 'voltage_violations': voltage_violations,
#                 'line_overloads': line_overloads,
#                 'status': 'PASS' if is_connected and power_flow_feasible and voltage_violations == 0 and line_overloads == 0 else 'FAIL'
#             }
#             
#             n1_results['switch_checks'].append(switch_result)
#             if switch_result['status'] == 'FAIL':
#                 n1_results['failure_count'] += 1
#                 n1_results['overall_status'] = 'FAIL'
#                 print(f"    - 开关 {switch_idx} N-1校验失败")
#         
#         # 3. 总结结果
#         print(f"=== N-1安全校验结果 ===")
#         print(f"总体状态: {n1_results['overall_status']}")
#         print(f"失败数量: {n1_results['failure_count']}")
#         print(f"线路检查: {len(n1_results['line_checks'])} 条")
#         print(f"开关检查: {len(n1_results['switch_checks'])} 个")
#         
#         return n1_results
#     except Exception as e:
#         print(f"执行N-1安全校验时出错: {e}")
#         return {'error': str(e), 'overall_status': 'ERROR'}

def get_feeder_transfer_schemes(feeder_id, inter_feeder_switch_map, net=None, task=None):
    """获取指定馈线的转供方案"""
    # 馈线ID映射：我们的区域ID是0-based（0,1,2,3），但联络开关映射中的键是1-based（1,2,3,4）
    # 所以需要将 0→1, 1→2, 2→3, 3→4
    mapped_feeder_id = feeder_id + 1
    feeder_id_str = str(mapped_feeder_id)
    
    print(f"  - 查找馈线转供方案: 区域ID={feeder_id} → 映射馈线ID={mapped_feeder_id}")
    
    if feeder_id_str not in inter_feeder_switch_map:
        print(f"警告: 馈线 {feeder_id} (映射到{mapped_feeder_id}) 没有联络开关映射，无法生成转供方案")
        print(f"  - 可用的馈线ID: {list(inter_feeder_switch_map.keys())}")
        return []
    
    selected_feeder_id = feeder_id_str
    
    candidate_lines = inter_feeder_switch_map[selected_feeder_id]
    n = len(candidate_lines)
    transfer_list = []
    valid_transfer_list = []
    
    import itertools
    
    # 生成并验证转供方案
    for k in range(1, n+1):
        for combo in itertools.combinations(candidate_lines, k):
            switch_ops = []
            desc_items = []
            transfer_feeders = []
            
            for link in combo:
                transfer_feeder = link['with_feeder']
                switch_id = link['switch_pair'][0]
                line_id = link['line']
                desc_items.append(f"馈线{transfer_feeder} (开关{switch_id}, 线路{line_id})")
                transfer_feeders.append(transfer_feeder)
                for sw_id in link['switch_pair']:
                    switch_ops.append({'switch_id': sw_id, 'closed': True})
            
            # 生成方案ID和描述
            scheme_id = len(valid_transfer_list) + 1
            scheme_desc = f"方案{scheme_id}: " + ", ".join(desc_items)
            
            # 添加所有方案，不做验证
            valid_transfer_list.append({
                'id': scheme_id,
                'desc': scheme_desc,
                'switch_ops': switch_ops,
                'transfer_feeders': transfer_feeders,
                'transfer_lines': [link['line'] for link in combo],
                'switch_ids': [link['switch_pair'][0] for link in combo]
            })
            print(f"  - 添加转供方案: {scheme_desc}")
    
    # 添加所有有效的转供方案
    transfer_list.extend(valid_transfer_list)
    
    # 如果没有有效的转供方案，返回空列表
    if len(transfer_list) == 0:
        print(f"警告: 馈线 {feeder_id} 没有有效的转供方案")
    
    return transfer_list

def build_region_assets(net, feeders):
    """构建区域资产分配"""
    try:
        # 验证输入
        if net is None or feeders is None:
            log_security_event('ERROR', '构建区域资产失败：输入参数无效', {'net': net is not None, 'feeders': feeders is not None})
            return {}
        
        if not hasattr(net, 'line') or not hasattr(net, 'switch'):
            log_security_event('ERROR', '构建区域资产失败：网络缺少必要属性', {'has_line': hasattr(net, 'line'), 'has_switch': hasattr(net, 'switch')})
            return {}
        
        log_security_event('INFO', '开始构建区域资产', {'feeder_count': len(feeders), 'bus_count': len(net.bus), 'line_count': len(net.line), 'switch_count': len(net.switch)})
        
        region_buses = {i: feeders[i] for i in range(len(feeders))}
        region_lines = {i: [] for i in range(len(feeders))}
        region_switches = {i: [] for i in range(len(feeders))}
        region_trafos = {i: [] for i in range(len(feeders))}
        
        feeders_bus_sets = [set(feeder) for feeder in feeders]
        log_security_event('INFO', '馈线母线集构建成功', {'feeder_bus_sets_count': len(feeders_bus_sets)})
        
        # 分配线路
        try:
            for idx, line in net.line.iterrows():
                for agent_id, feeder_set in enumerate(feeders_bus_sets):
                    if line["from_bus"] in feeder_set and line["to_bus"] in feeder_set:
                        region_lines[agent_id].append(idx)
                        break
            log_security_event('INFO', '线路分配完成', {'total_lines': len(net.line)})
        except Exception as e:
            log_security_event('ERROR', '分配线路资产失败', {'error': str(e)})
        
        # 分配开关
        try:
            for idx, switch in net.switch.iterrows():
                for agent_id, feeder_set in enumerate(feeders_bus_sets):
                    if switch["bus"] in feeder_set:
                        region_switches[agent_id].append(idx)
                        break
            log_security_event('INFO', '开关分配完成', {'total_switches': len(net.switch)})
        except Exception as e:
            log_security_event('ERROR', '分配开关资产失败', {'error': str(e)})
        
        # 分配变压器
        try:
            if hasattr(net, 'trafo'):
                for idx, trafo in net.trafo.iterrows():
                    for agent_id, feeder_set in enumerate(feeders_bus_sets):
                        if trafo["hv_bus"] in feeder_set or trafo["lv_bus"] in feeder_set:
                            region_trafos[agent_id].append(idx)
                            break
                log_security_event('INFO', '变压器分配完成', {'total_trafos': len(net.trafo)})
            else:
                log_security_event('INFO', '无变压器数据，跳过变压器分配')
        except Exception as e:
            log_security_event('ERROR', '分配变压器资产失败', {'error': str(e)})
        
        region_assets = {
            i: {
                "buses": region_buses[i],
                "lines": region_lines[i],
                "switches": region_switches[i],
                "trafos": region_trafos[i],
            } for i in range(len(feeders))
        }
        
        # 验证区域资产
        for i in range(len(feeders)):
            log_security_event('INFO', f'区域 {i} 资产', {
                'buses': len(region_assets[i]['buses']),
                'lines': len(region_assets[i]['lines']),
                'switches': len(region_assets[i]['switches']),
                'trafos': len(region_assets[i]['trafos'])
            })
        
        log_security_event('INFO', '区域资产构建成功', {'feeder_count': len(feeders)})
        return region_assets
    except Exception as e:
        log_security_event('ERROR', '构建区域资产失败', {'error': str(e)})
        print(f"构建区域资产失败: {str(e)}")
        return {}
