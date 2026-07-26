import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 读取奖励历史数据
reward_df = pd.read_csv('reward_history.csv')

# 清理数据
reward_df = reward_df.dropna(subset=['reward'])

print("=== 奖励历史分析 ===")
print(f"总数据点: {len(reward_df)}")
print(f"有奖励值的步骤: {list(reward_df['step'])}")
print(f"奖励范围: {reward_df['reward'].min():.2f} 到 {reward_df['reward'].max():.2f}")
print(f"平均奖励: {reward_df['reward'].mean():.2f}")
print(f"最佳奖励: {reward_df['reward'].max():.2f} (步骤 {reward_df.loc[reward_df['reward'].idxmax(), 'step']})")

# 计算累计奖励
reward_df['cumulative_reward'] = reward_df['reward'].cumsum()

# 生成奖励变化图表
plt.figure(figsize=(12, 6))

# 奖励变化曲线
plt.subplot(1, 2, 1)
plt.plot(reward_df['step'], reward_df['reward'], 'o-', color='blue', markersize=6)
plt.title('奖励值变化趋势')
plt.xlabel('步骤')
plt.ylabel('奖励值')
plt.grid(True)

# 累计奖励曲线
plt.subplot(1, 2, 2)
plt.plot(reward_df['step'], reward_df['cumulative_reward'], 's-', color='green', markersize=6)
plt.title('累计奖励变化趋势')
plt.xlabel('步骤')
plt.ylabel('累计奖励')
plt.grid(True)

plt.tight_layout()
plt.savefig('reward_analysis.png', dpi=150)
print("\n图表已保存为 reward_analysis.png")

# 分析奖励改进情况
print("\n=== 奖励改进分析 ===")
for i in range(1, len(reward_df)):
    prev_reward = reward_df.iloc[i-1]['reward']
    curr_reward = reward_df.iloc[i]['reward']
    improvement = curr_reward - prev_reward
    improvement_pct = (improvement / abs(prev_reward)) * 100 if prev_reward != 0 else 0
    print(f"步骤 {reward_df.iloc[i-1]['step']} → {reward_df.iloc[i]['step']}: 奖励从 {prev_reward:.2f} 到 {curr_reward:.2f}, 改进 {improvement:.2f} ({improvement_pct:.1f}%)")

# 分析奖励分布
print("\n=== 奖励分布分析 ===")
positive_rewards = reward_df[reward_df['reward'] > 0]
negative_rewards = reward_df[reward_df['reward'] < 0]
print(f"正奖励数量: {len(positive_rewards)} ({len(positive_rewards)/len(reward_df)*100:.1f}%)")
print(f"负奖励数量: {len(negative_rewards)} ({len(negative_rewards)/len(reward_df)*100:.1f}%)")

if len(positive_rewards) > 0:
    print(f"正奖励平均值: {positive_rewards['reward'].mean():.2f}")
if len(negative_rewards) > 0:
    print(f"负奖励平均值: {negative_rewards['reward'].mean():.2f}")

# 分析训练收敛情况
print("\n=== 训练收敛分析 ===")
if len(reward_df) >= 3:
    last_three_rewards = reward_df['reward'].tail(3).values
    print(f"最后三次奖励: {last_three_rewards}")
    std_dev = np.std(last_three_rewards)
    print(f"最后三次奖励的标准差: {std_dev:.2f}")
    if std_dev < 10000:
        print("训练可能已经收敛")
    else:
        print("训练仍在探索中")
