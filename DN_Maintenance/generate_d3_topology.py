#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用D3.js生成网络拓扑图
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
        lines.append({
            'from_bus': from_bus,
            'to_bus': to_bus,
            'length': length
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

# 生成D3.js拓扑图
def generate_d3_topology(buses, lines, switches, ext_grids):
    """生成D3.js拓扑图"""
    # 准备节点数据
    nodes = []
    for bus_id, bus_info in buses.items():
        node = {
            'id': bus_id,
            'name': bus_info['name'],
            'type': 'ext_grid' if bus_id in ext_grids else 'bus',
            'is_switch': any(switch['bus'] == bus_id for switch in switches.values()),
            'vn_kv': bus_info['vn_kv']
        }
        nodes.append(node)
    
    # 准备边数据
    edges = []
    for i, line in enumerate(lines):
        edge = {
            'id': i+1,
            'source': line['from_bus'],
            'target': line['to_bus'],
            'length': line['length']
        }
        edges.append(edge)
    
    # 构建HTML内容
    html_content = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>盐田区402节点网络拓扑图</title>
    <script src="https://d3js.org/d3.v7.min.js"></script>
    <style>
        body {
            font-family: Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }
        .container {
            max-width: 1400px;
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
            height: 800px;
            position: relative;
        }
        .node {
            stroke: #fff;
            stroke-width: 1.5px;
            transition: all 0.3s ease;
        }
        .node.ext_grid {
            fill: #e74c3c;
        }
        .node.bus {
            fill: #3498db;
        }
        .node.switch {
            fill: #f39c12;
        }
        .node:hover {
            stroke: #333;
            stroke-width: 2.5px;
            r: 15;
        }
        .link {
            stroke: #999;
            stroke-opacity: 0.6;
            transition: all 0.3s ease;
        }
        .link:hover {
            stroke: #3498db;
            stroke-opacity: 0.9;
            stroke-width: 3;
        }
        .tooltip {
            position: absolute;
            padding: 15px;
            background: rgba(255, 255, 255, 0.95);
            border: 1px solid #ddd;
            border-radius: 8px;
            pointer-events: none;
            font-size: 13px;
            box-shadow: 0 3px 6px rgba(0,0,0,0.15);
            z-index: 1000;
        }
        .legend {
            position: absolute;
            top: 30px;
            right: 30px;
            background: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            z-index: 100;
        }
        .legend h3 {
            margin-top: 0;
            color: #333;
            font-size: 14px;
            border-bottom: 1px solid #eee;
            padding-bottom: 10px;
            margin-bottom: 15px;
        }
        .legend-item {
            display: flex;
            align-items: center;
            margin-bottom: 10px;
            font-size: 12px;
        }
        .legend-color {
            width: 20px;
            height: 20px;
            border-radius: 50%;
            margin-right: 10px;
            border: 1px solid #ddd;
        }
        .legend-color.ext_grid {
            background-color: #e74c3c;
        }
        .legend-color.bus {
            background-color: #3498db;
        }
        .legend-color.switch {
            background-color: #f39c12;
        }
        .controls {
            position: absolute;
            top: 30px;
            left: 30px;
            background: white;
            padding: 15px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            z-index: 100;
        }
        .control-button {
            background-color: #3498db;
            color: white;
            border: none;
            padding: 8px 12px;
            margin: 5px;
            border-radius: 4px;
            cursor: pointer;
            font-size: 12px;
            transition: background-color 0.3s ease;
        }
        .control-button:hover {
            background-color: #2980b9;
        }
        .info-panel {
            position: absolute;
            bottom: 30px;
            left: 30px;
            background: white;
            padding: 15px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            z-index: 100;
            font-size: 12px;
            color: #666;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>盐田区402节点网络拓扑图</h1>
        <div class="chart-container">
            <svg width="100%" height="100%"></svg>
            <div class="controls">
                <button class="control-button" onclick="resetZoom()">重置视图</button>
                <button class="control-button" onclick="toggleLabels()">显示/隐藏标签</button>
                <button class="control-button" onclick="toggleForce()">暂停/继续布局</button>
            </div>
            <div class="info-panel">
                <div>节点数: <span id="node-count">0</span></div>
                <div>线路数: <span id="link-count">0</span></div>
                <div>外部电网: <span id="ext-grid-count">0</span></div>
            </div>
            <div class="legend">
                <h3>图例</h3>
                <div class="legend-item">
                    <div class="legend-color ext_grid"></div>
                    <span>外部电网</span>
                </div>
                <div class="legend-item">
                    <div class="legend-color bus"></div>
                    <span>普通节点</span>
                </div>
                <div class="legend-item">
                    <div class="legend-color switch"></div>
                    <span>开关节点</span>
                </div>
            </div>
        </div>
    </div>
    
    <script>
        // 网络数据
        const nodes = __NODES__;
        const links = __LINKS__;
        
        // 更新信息面板
        document.getElementById('node-count').textContent = nodes.length;
        document.getElementById('link-count').textContent = links.length;
        document.getElementById('ext-grid-count').textContent = nodes.filter(d => d.type === 'ext_grid').length;
        
        // 创建SVG容器
        const svg = d3.select("svg");
        const width = svg.attr("width");
        const height = svg.attr("height");
        
        // 创建力导向图
        const simulation = d3.forceSimulation(nodes)
            .force("link", d3.forceLink(links).id(d => d.id).distance(100))
            .force("charge", d3.forceManyBody().strength(-300))
            .force("center", d3.forceCenter(width / 2, height / 2))
            .force("collision", d3.forceCollide().radius(25));
        
        // 创建连接线
        const link = svg.append("g")
            .selectAll("line")
            .data(links)
            .enter().append("line")
            .attr("class", "link")
            .attr("stroke-width", 2);
        
        // 创建节点
        const node = svg.append("g")
            .selectAll("circle")
            .data(nodes)
            .enter().append("circle")
            .attr("class", d => `node ${d.type} ${d.is_switch ? 'switch' : ''}`)
            .attr("r", d => d.type === 'ext_grid' ? 15 : d.is_switch ? 12 : 10)
            .call(d3.drag()
                .on("start", dragstarted)
                .on("drag", dragged)
                .on("end", dragended));
        
        // 创建节点标签
        const label = svg.append("g")
            .selectAll("text")
            .data(nodes)
            .enter().append("text")
            .attr("dx", 12)
            .attr("dy", 4)
            .text(d => d.name)
            .style("font-size", "10px")
            .style("fill", "#333")
            .style("pointer-events", "none");
        
        // 创建工具提示
        const tooltip = d3.select("body").append("div")
            .attr("class", "tooltip")
            .style("opacity", 0);
        
        // 鼠标事件
        node.on("mouseover", function(event, d) {
            tooltip.transition()
                .duration(200)
                .style("opacity", .9);
            tooltip.html(
                '<strong>节点 ' + d.id + '</strong><br>' +
                '名称: ' + d.name + '<br>' +
                '类型: ' + (d.type === 'ext_grid' ? '外部电网' : d.is_switch ? '开关' : '普通节点') + '<br>' +
                '电压等级: ' + d.vn_kv + 'kV'
            )
                .style("left", (event.pageX + 10) + "px")
                .style("top", (event.pageY - 28) + "px");
        })
        .on("mouseout", function() {
            tooltip.transition()
                .duration(500)
                .style("opacity", 0);
        });
        
        // 力导向图更新
        simulation.on("tick", () => {
            link
                .attr("x1", d => d.source.x)
                .attr("y1", d => d.source.y)
                .attr("x2", d => d.target.x)
                .attr("y2", d => d.target.y);
            
            node
                .attr("cx", d => d.x)
                .attr("cy", d => d.y);
            
            label
                .attr("x", d => d.x)
                .attr("y", d => d.y);
        });
        
        // 拖拽函数
        function dragstarted(event) {
            if (!event.active) simulation.alphaTarget(0.3).restart();
            event.subject.fx = event.subject.x;
            event.subject.fy = event.subject.y;
        }
        
        function dragged(event) {
            event.subject.fx = event.x;
            event.subject.fy = event.y;
        }
        
        function dragended(event) {
            if (!event.active) simulation.alphaTarget(0);
            event.subject.fx = null;
            event.subject.fy = null;
        }
        
        // 控制函数
        function resetZoom() {
            simulation.force("center", d3.forceCenter(width / 2, height / 2));
            simulation.alpha(1).restart();
        }
        
        let labelsVisible = true;
        function toggleLabels() {
            labelsVisible = !labelsVisible;
            label.style("display", labelsVisible ? "block" : "none");
        }
        
        let forceRunning = true;
        function toggleForce() {
            forceRunning = !forceRunning;
            if (forceRunning) {
                simulation.alpha(0.3).restart();
            } else {
                simulation.stop();
            }
        }
    </script>
</body>
</html>
"""
    
    # 替换模板中的数据
    html_content = html_content.replace('__NODES__', json.dumps(nodes, ensure_ascii=False))
    html_content = html_content.replace('__LINKS__', json.dumps(edges, ensure_ascii=False))
    
    # 保存HTML文件
    output_path = '/home/wzseu/JJC_project/fangshibianpai/DN_Maintenance/visualizations/d3_topology.html'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    return output_path

# 主函数
def main():
    """主函数"""
    print("=== 使用D3.js生成网络拓扑图 ===")
    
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
    
    # 生成D3.js拓扑图
    try:
        topology_path = generate_d3_topology(buses, lines, switches, ext_grids)
        print(f"  - 生成D3.js拓扑图完成，保存至: {topology_path}")
    except Exception as e:
        print(f"  - 生成拓扑图失败: {e}")
        return
    
    print("=== 拓扑图生成完成 ===")

if __name__ == "__main__":
    main()
