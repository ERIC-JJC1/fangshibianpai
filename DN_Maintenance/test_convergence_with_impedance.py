import pandapower as pp
import json
import pandas as pd
from io import StringIO

# 读取修改后的网络文件
with open('yantian_402_net_with_impedance.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# 提取负载数据（如果没有，添加一些默认负载）
load_data = data['_object']['load']['_object']
load_df = pd.read_json(StringIO(load_data), orient='split')

# 如果没有负载数据，添加一些默认负载
if len(load_df) == 0:
    print("网络中没有负载数据，添加默认负载...")
    # 为部分节点添加负载
    load_data = []
    for i in range(1, 403, 10):  # 每10个节点添加一个负载
        load_data.append({
            'name': f'load_{i}',
            'bus': i,
            'p_mw': 0.05,  # 50kW
            'q_mvar': 0.02,  # 20kVar
            'const_z_p_percent': 0,
            'const_i_p_percent': 0,
            'const_z_q_percent': 0,
            'const_i_q_percent': 0,
            'sn_mva': 0.1,
            'scaling': 1.0,
            'in_service': True,
            'type': 'wye'
        })
    
    # 创建新的负载DataFrame
    new_load_df = pd.DataFrame(load_data)
    # 更新数据结构
    data['_object']['load']['_object'] = new_load_df.to_json(orient='split')
    print(f"已添加 {len(new_load_df)} 个默认负载")

# 保存带有负载的网络文件
with open('yantian_402_net_with_impedance_and_loads.json', 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

# 尝试加载网络
print("尝试加载网络...")
try:
    net = pp.from_json('yantian_402_net_with_impedance_and_loads.json')
    print("网络加载成功！")
    
    # 检查网络基本信息
    print(f"\n网络基本信息:")
    print(f"节点数: {len(net.bus)}")
    print(f"线路数: {len(net.line)}")
    print(f"负载数: {len(net.load)}")
    print(f"外部电源数: {len(net.ext_grid)}")
    
    # 尝试运行潮流计算
    print("\n运行潮流计算...")
    pp.runpp(net, algorithm='nr')  # 使用牛顿-拉夫逊法
    
    if net.converged:
        print("✅ 潮流计算收敛成功！")
        
        # 查看一些关键节点的电压
        print("\n关键节点电压 (p.u.):")
        key_buses = [1, 100, 200, 300, 400]
        for bus in key_buses:
            if bus in net.bus.index:
                print(f"节点 {bus}: {net.res_bus.loc[bus, 'vm_pu']:.4f}")
                
        # 查看线路潮流
        print("\n线路潮流情况:")
        print(f"有功功率范围: {net.res_line['p_from_mw'].min():.4f} 到 {net.res_line['p_from_mw'].max():.4f} MW")
        print(f"无功功率范围: {net.res_line['q_from_mvar'].min():.4f} 到 {net.res_line['q_from_mvar'].max():.4f} MVar")
        print(f"电流范围: {net.res_line['i_from_ka'].min():.4f} 到 {net.res_line['i_from_ka'].max():.4f} kA")
        
    else:
        print("❌ 潮流计算未收敛！")
        
except Exception as e:
    print(f"❌ 运行过程中出现错误: {e}")
