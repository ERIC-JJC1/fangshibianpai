#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成基于HTML和JavaScript的可视化图片
"""

import json
import os
from collections import defaultdict

# 加载网络数据
def load_network_data():
    """加载网络数据"""
    # 使用相对路径，提高兼容性
    net_path = os.path.join(os.path.dirname(__file__), 'yantian_402_net.json')
    try:
        with open(net_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data
    except FileNotFoundError:
        print(f"错误：网络数据文件不存在: {net_path}")
        return None
    except json.JSONDecodeError as e:
        print(f"错误：JSON解析失败: {e}")
        return None

# 解析网络数据
def parse_network_data(data):
    """解析网络数据"""
    # 提取母线数据
    bus_data = json.loads(data['_object']['bus']['_object'])
    buses = {}
    for idx, bus_info in zip(bus_data['index'], bus_data['data']):
        bus_id = int(idx)
        bus_name = bus_info[0]
        vn_kv = bus_info[1]
        bus_type = bus_info[2]
        zone = bus_info[3]
        in_service = bus_info[4]
        buses[bus_id] = {
            'name': bus_name,
            'vn_kv': vn_kv,
            'type': bus_type,
            'zone': zone,
            'in_service': in_service
        }
    
    # 提取线路数据
    line_data = json.loads(data['_object']['line']['_object'])
    lines = []
    for idx, line_info in zip(line_data['index'], line_data['data']):
        from_bus = line_info[2]  # from_bus
        to_bus = line_info[3]    # to_bus
        length = line_info[4]     # length
        r_ohm_per_km = line_info[5]  # resistance
        x_ohm_per_km = line_info[6]  # reactance
        c_nf_per_km = line_info[7]   # capacitance
        lines.append({
            'from_bus': from_bus,
            'to_bus': to_bus,
            'length': length,
            'r_ohm_per_km': r_ohm_per_km,
            'x_ohm_per_km': x_ohm_per_km,
            'c_nf_per_km': c_nf_per_km
        })
    
    # 提取开关数据
    switch_data = json.loads(data['_object']['switch']['_object'])
    switches = {}
    for idx, switch_info in zip(switch_data['index'], switch_data['data']):
        bus = switch_info[0]
        element = switch_info[1]
        et = switch_info[2]
        switch_type = switch_info[3]
        closed = switch_info[4]
        switches[idx] = {
            'bus': bus,
            'element': element,
            'type': switch_type,
            'closed': closed
        }
    
    # 提取外部电网数据
    ext_grid_data = json.loads(data['_object']['ext_grid']['_object'])
    # 处理ext_grid_data['data']的不同格式
    if isinstance(ext_grid_data['data'], list):
        # 如果data是列表，直接使用其中的元素
        ext_grids = []
        for item in ext_grid_data['data']:
            if isinstance(item, list):
                # 如果是嵌套列表，取第一个元素
                ext_grids.extend([int(bus) for bus in item if isinstance(bus, (int, str))])
            else:
                # 如果是单个元素
                ext_grids.append(int(item))
    else:
        # 否则按原方式处理
        ext_grids = [int(bus) for bus in ext_grid_data['data']]
    
    return buses, lines, switches, ext_grids

# 划分网络区域
def partition_network_zones(buses, ext_grids):
    """划分网络区域"""
    zones = {}
    zone_names = ['北区', '南区', '东区', '西区']
    
    # 为每个外部电网及其连接的节点分配区域
    for i, ext_grid in enumerate(ext_grids):
        # 循环使用区域名称
        zone_index = i % len(zone_names)
        zones[ext_grid] = zone_names[zone_index]
    
    # 为其他节点分配区域（基于节点ID范围）
    for bus_id in buses:
        if bus_id not in zones:
            if 1 <= bus_id <= 100:
                zones[bus_id] = '北区'
            elif 101 <= bus_id <= 200:
                zones[bus_id] = '南区'
            elif 201 <= bus_id <= 300:
                zones[bus_id] = '东区'
            else:
                zones[bus_id] = '西区'
    
    return zones

# 生成HTML可视化页面
def generate_html_visualization(buses, lines, switches, ext_grids, zones):
    """生成HTML可视化页面"""
    # 统计区域节点数量
    zone_counts = defaultdict(int)
    for bus_id, zone in zones.items():
        zone_counts[zone] += 1
    
    # 统计开关状态
    closed_count = sum(1 for switch in switches.values() if switch['closed'])
    open_count = len(switches) - closed_count
    
    # 统计节点连接数
    node_connections = defaultdict(int)
    for line in lines:
        node_connections[line['from_bus']] += 1
        node_connections[line['to_bus']] += 1
    
    # 准备连接密度数据
    connection_counts = defaultdict(int)
    for count in node_connections.values():
        connection_counts[count] += 1
    
    # 构建HTML内容
    html_content = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>盐田区402节点网络可视化</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        body {
            font-family: Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
        }
        h1 {
            text-align: center;
            color: #333;
        }
        .chart-container {
            background-color: white;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            padding: 20px;
            margin-bottom: 20px;
        }
        .chart-wrapper {
            position: relative;
            height: 400px;
        }
        .grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(500px, 1fr));
            gap: 20px;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>盐田区402节点网络可视化</h1>
        
        <div class="grid">
            <!-- 网络结构概览 -->
            <div class="chart-container">
                <h2>网络结构概览</h2>
                <div class="chart-wrapper">
                    <canvas id="networkSummary"></canvas>
                </div>
            </div>
            
            <!-- 区域分布 -->
            <div class="chart-container">
                <h2>区域分布</h2>
                <div class="chart-wrapper">
                    <canvas id="zoneDistribution"></canvas>
                </div>
            </div>
            
            <!-- 开关状态 -->
            <div class="chart-container">
                <h2>开关状态分布</h2>
                <div class="chart-wrapper">
                    <canvas id="switchStatus"></canvas>
                </div>
            </div>
            
            <!-- 连接密度 -->
            <div class="chart-container">
                <h2>节点连接密度分布</h2>
                <div class="chart-wrapper">
                    <canvas id="connectionDensity"></canvas>
                </div>
            </div>
        </div>
    </div>
    
    <script>
        // 网络结构概览数据
        const networkSummaryData = {
            labels: ['节点数', '线路数', '开关数', '外部电网数'],
            datasets: [{
                label: '数量',
                data: [__NODE_COUNT__, __LINE_COUNT__, __SWITCH_COUNT__, __EXT_GRID_COUNT__],
                backgroundColor: ['#3498db', '#2ecc71', '#f39c12', '#e74c3c'],
                borderColor: ['#2980b9', '#27ae60', '#e67e22', '#c0392b'],
                borderWidth: 1
            }]
        };
        
        // 区域分布数据
        const zoneDistributionData = {
            labels: __ZONE_LABELS__,
            datasets: [{
                label: '节点数量',
                data: __ZONE_DATA__,
                backgroundColor: ['#FF9999', '#99FF99', '#9999FF', '#FFFF99'],
                borderColor: ['#FF6666', '#66FF66', '#6666FF', '#FFFF66'],
                borderWidth: 1
            }]
        };
        
        // 开关状态数据
        const switchStatusData = {
            labels: ['闭合', '断开'],
            datasets: [{
                label: '数量',
                data: [__CLOSED_COUNT__, __OPEN_COUNT__],
                backgroundColor: ['#4CAF50', '#F44336'],
                borderColor: ['#388E3C', '#D32F2F'],
                borderWidth: 1
            }]
        };
        
        // 连接密度数据
        const connectionDensityData = {
            labels: __CONNECTION_LABELS__,
            datasets: [{
                label: '节点数量',
                data: __CONNECTION_DATA__,
                backgroundColor: '#3498db',
                borderColor: '#2980b9',
                borderWidth: 1
            }]
        };
        
        // 初始化图表
        document.addEventListener('DOMContentLoaded', function() {
            // 网络结构概览
            const networkSummaryCtx = document.getElementById('networkSummary').getContext('2d');
            new Chart(networkSummaryCtx, {
                type: 'bar',
                data: networkSummaryData,
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        y: {
                            beginAtZero: true,
                            ticks: {
                                precision: 0
                            }
                        }
                    }
                }
            });
            
            // 区域分布
            const zoneDistributionCtx = document.getElementById('zoneDistribution').getContext('2d');
            new Chart(zoneDistributionCtx, {
                type: 'pie',
                data: zoneDistributionData,
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        legend: {
                            position: 'bottom'
                        }
                    }
                }
            });
            
            // 开关状态
            const switchStatusCtx = document.getElementById('switchStatus').getContext('2d');
            new Chart(switchStatusCtx, {
                type: 'bar',
                data: switchStatusData,
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        y: {
                            beginAtZero: true,
                            ticks: {
                                precision: 0
                            }
                        }
                    }
                }
            });
            
            // 连接密度
            const connectionDensityCtx = document.getElementById('connectionDensity').getContext('2d');
            new Chart(connectionDensityCtx, {
                type: 'bar',
                data: connectionDensityData,
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        y: {
                            beginAtZero: true,
                            ticks: {
                                precision: 0
                            }
                        },
                        x: {
                            title: {
                                display: true,
                                text: '连接数'
                            }
                        }
                    }
                }
            });
        });
    </script>
</body>
</html>
"""
    
    # 替换模板中的数据
    html_content = html_content.replace('__NODE_COUNT__', str(len(buses)))
    html_content = html_content.replace('__LINE_COUNT__', str(len(lines)))
    html_content = html_content.replace('__SWITCH_COUNT__', str(len(switches)))
    html_content = html_content.replace('__EXT_GRID_COUNT__', str(len(ext_grids)))
    html_content = html_content.replace('__ZONE_LABELS__', json.dumps(list(zone_counts.keys())))
    html_content = html_content.replace('__ZONE_DATA__', json.dumps(list(zone_counts.values())))
    html_content = html_content.replace('__CLOSED_COUNT__', str(closed_count))
    html_content = html_content.replace('__OPEN_COUNT__', str(open_count))
    html_content = html_content.replace('__CONNECTION_LABELS__', json.dumps(list(connection_counts.keys())))
    html_content = html_content.replace('__CONNECTION_DATA__', json.dumps(list(connection_counts.values())))
    
    # 保存HTML文件
    output_path = '/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance/visualizations/network_visualization.html'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    return output_path

# 主函数
def main():
    """主函数"""
    print("=== 生成HTML可视化页面 ===")
    
    # 加载网络数据
    data = load_network_data()
    if data is None:
        print("  - 加载网络数据失败，退出程序")
        return
    print("  - 加载网络数据完成")
    
    # 解析网络数据
    try:
        buses, lines, switches, ext_grids = parse_network_data(data)
        print(f"  - 解析网络数据完成: {len(buses)}个节点, {len(lines)}条线路, {len(switches)}个开关, {len(ext_grids)}个外部电网")
    except Exception as e:
        print(f"  - 解析网络数据失败: {e}")
        return
    
    # 划分网络区域
    try:
        zones = partition_network_zones(buses, ext_grids)
        print("  - 划分网络区域完成")
    except Exception as e:
        print(f"  - 划分网络区域失败: {e}")
        return
    
    # 生成HTML可视化页面
    try:
        html_path = generate_html_visualization(buses, lines, switches, ext_grids, zones)
        print(f"  - 生成HTML可视化页面完成，保存至: {html_path}")
    except Exception as e:
        print(f"  - 生成HTML可视化页面失败: {e}")
        return
    
    print("=== HTML可视化页面生成完成 ===")

if __name__ == "__main__":
    main()
