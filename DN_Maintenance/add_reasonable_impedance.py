import json
import pandas as pd
from io import StringIO

# 读取JSON文件
with open('yantian_402_net.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# 提取线路数据
line_data = data['_object']['line']['_object']

# 解析线路数据
line_df = pd.read_json(StringIO(line_data), orient='split')

# 定义合理的阻抗值（基于10kV线路的典型值）
reasonable_r = 0.161  # 欧姆/公里，参考NA2XS2Y 1x185 RM/25 6/10 kV
reasonable_x = 0.11   # 欧姆/公里，参考NA2XS2Y 1x185 RM/25 6/10 kV
reasonable_c = 406    # 纳法/公里，参考NA2XS2Y 1x185 RM/25 6/10 kV
reasonable_max_i = 0.358  # 千安，参考NA2XS2Y 1x185 RM/25 6/10 kV

# 为零阻抗线路添加合理的阻抗值
zero_impedance_count = 0
for index, row in line_df.iterrows():
    if row['r_ohm_per_km'] == 0 and row['x_ohm_per_km'] == 0:
        line_df.at[index, 'r_ohm_per_km'] = reasonable_r
        line_df.at[index, 'x_ohm_per_km'] = reasonable_x
        line_df.at[index, 'c_nf_per_km'] = reasonable_c
        line_df.at[index, 'max_i_ka'] = reasonable_max_i
        zero_impedance_count += 1

print(f"已为 {zero_impedance_count} 条零阻抗线路添加合理的阻抗值")

# 将修改后的数据转换回JSON字符串
updated_line_data = line_df.to_json(orient='split')

# 更新数据结构
data['_object']['line']['_object'] = updated_line_data

# 保存修改后的文件
with open('yantian_402_net_with_impedance.json', 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

print("修改后的文件已保存为 yantian_402_net_with_impedance.json")

# 验证修改结果
with open('yantian_402_net_with_impedance.json', 'r', encoding='utf-8') as f:
    updated_data = json.load(f)

updated_line_data = updated_data['_object']['line']['_object']
updated_line_df = pd.read_json(StringIO(updated_line_data), orient='split')

# 检查是否还有零阻抗线路
remaining_zero_impedance = updated_line_df[(updated_line_df['r_ohm_per_km'] == 0) & (updated_line_df['x_ohm_per_km'] == 0)]
print(f"\n修改后剩余的零阻抗线路数量: {len(remaining_zero_impedance)}")
print(f"修改后有阻抗的线路数量: {len(updated_line_df) - len(remaining_zero_impedance)}")
