import json

# 读取JSON文件
with open('yantian_402_net.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# 提取线路数据
line_data = data['_object']['line']['_object']

# 解析线路数据
import pandas as pd
import json

# 解析JSON字符串
line_df = pd.read_json(line_data, orient='split')

# 找出阻抗为零的线路
zero_impedance_lines = line_df[(line_df['r_ohm_per_km'] == 0) & (line_df['x_ohm_per_km'] == 0)]

print("=== 没有阻抗的线路 ===")
print(f"总共有 {len(zero_impedance_lines)} 条线路没有阻抗")
print()
print(zero_impedance_lines[['name', 'from_bus', 'to_bus', 'r_ohm_per_km', 'x_ohm_per_km']])

# 计算有阻抗的线路数量
non_zero_impedance_lines = line_df[(line_df['r_ohm_per_km'] != 0) | (line_df['x_ohm_per_km'] != 0)]
print(f"\n有阻抗的线路数量: {len(non_zero_impedance_lines)}")
print(f"总线路数量: {len(line_df)}")
