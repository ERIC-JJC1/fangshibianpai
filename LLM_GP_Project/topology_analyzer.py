import pandapower as pp
import pandapower.topology as ppt
import networkx as nx
import numpy as np
import sys
import os

# 尝试导入你的拓扑定义
# 这种写法兼容从根目录运行或从子目录运行的情况
try:
    from topology.tie_map import FEEDER_BUS_SETS
except ImportError:
    # 如果从 LLM_GP_Project 目录外运行，可能需要调整 path
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from topology.tie_map import FEEDER_BUS_SETS

class TopologyAnalyzer:
    def __init__(self, net):
        self.net = net
        # 1. 创建物理连接图 (不考虑开关，视为全连通物理层)
        self.mg = ppt.create_nxgraph(net, respect_switches=False)
        
        # 2. 建立 节点->馈线 的反向索引 (O(1) 查询)
        # 这确保了 AI 认知的馈线和你定义的一模一样
        self.bus_to_feeder = {}
        self._build_feeder_map()
        
        # 3. 识别物理电源点 (Roots)
        # 在 mv_oberrhein 中，电源来自 HV/MV 变压器的低压侧 (lv_bus)
        self.roots = list(net.trafo.lv_bus.values)
        if len(self.roots) == 0:
            self.roots = list(net.ext_grid.bus.values)
        
        # 4. 预计算负荷缓存
        self.bus_loads = {}
        for idx, row in self.net.load.iterrows():
            b = row['bus']
            self.bus_loads[b] = self.bus_loads.get(b, 0) + row['p_mw']
            
        # 5. 预计算拓扑深度 (距离电源点的跳数)
        self.node_depths = {}
        self._precompute_depths()

    def _build_feeder_map(self):
        """解析用户提供的 FEEDER_BUS_SETS"""
        if not FEEDER_BUS_SETS:
            print("⚠️ [警告] FEEDER_BUS_SETS 为空！拓扑分析器将无法识别馈线归属。")
            return
            
        for fid, buses in FEEDER_BUS_SETS.items():
            for bus in buses:
                self.bus_to_feeder[bus] = fid
        
        print(f"✅ [TopologyAnalyzer] 已加载馈线映射，覆盖 {len(self.bus_to_feeder)} 个节点。")

    def _precompute_depths(self):
        """计算全网节点到最近电源点的电气距离"""
        # 添加虚拟超级源点，连接所有物理电源
        temp_graph = self.mg.copy()
        temp_graph.add_node("super_root")
        for r in self.roots:
            if r in temp_graph:
                temp_graph.add_edge("super_root", r)
        
        try:
            # 计算最短路径长度
            lengths = nx.shortest_path_length(temp_graph, source="super_root")
            # 减1是因为多了一跳虚拟边
            self.node_depths = {k: v-1 for k, v in lengths.items() if k != "super_root"}
        except:
            pass

    def get_line_topology_info(self, line_id):
        """
        生成线路的【拓扑身份画像】
        输出格式示例: "Feeder:1,Type:Trunk,Depth:3,LoadDown:12.5MW"
        """
        try:
            # 获取两端节点
            f_bus = self.net.line.at[line_id, 'from_bus']
            t_bus = self.net.line.at[line_id, 'to_bus']
            
            # 1. 确定馈线归属 (Feeder ID)
            # 优先查 from_bus，如果没有查 to_bus，还没有就标 0
            fid = self.bus_to_feeder.get(f_bus, self.bus_to_feeder.get(t_bus, 0))
            
            # 2. 确定层级深度 (Depth)
            d_f = self.node_depths.get(f_bus, 999)
            d_t = self.node_depths.get(t_bus, 999)
            depth = min(d_f, d_t)
            
            # 3. 确定上下游关系 (用于计算断线后的影响)
            if d_f < d_t:
                downstream = t_bus
            else:
                downstream = f_bus # 默认情况
                
            # 4. 计算下游总负荷 (Downstream Load) - 模拟断线
            sub_load = 0.0
            
            # 临时断边
            if self.mg.has_edge(f_bus, t_bus):
                self.mg.remove_edge(f_bus, t_bus)
                
            # 仅在下游方向搜索 (BFS)
            # 停止条件：搜完子图 或 遇到电源点(环网)
            queue = [downstream]
            visited = {downstream}
            is_loop = False
            
            while queue:
                curr = queue.pop(0)
                sub_load += self.bus_loads.get(curr, 0)
                
                # 如果顺藤摸瓜摸到了电源点，说明是环网结构
                if curr in self.roots:
                    is_loop = True
                
                for neighbor in self.mg.neighbors(curr):
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)
            
            # 恢复边
            self.mg.add_edge(f_bus, t_bus)
            
            # 5. 生成语义标签
            # 深度标签
            if depth < 2: type_tag = "Root"
            elif depth < 6: type_tag = "Trunk" # 主干
            else: type_tag = "Branch" # 分支
            
            # 结构标签
            struct_tag = "Loop" if is_loop else "Radial"
            
            # 组合成 Prompt 友好的字符串
            # 重点：把 Feeder ID 显式放进去，让模型建立区域概念
            return f"Fdr:{fid},{type_tag},{struct_tag},D:{depth},LdDw:{sub_load:.1f}MW"

        except Exception as e:
            # 容错
            return "Topo:Unknown"

if __name__ == "__main__":
    # 测试代码
    import toy_network_jjc_179 as tn
    analyzer = TopologyAnalyzer(tn.net)
    print("Testing Line 15:", analyzer.get_line_topology_info(15))