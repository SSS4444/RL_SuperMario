import numpy as np
import os
import glob
import pandas as pd
import matplotlib.pyplot as plt

# --- 配置 ---
# 确保这个路径正确指向 EvalCallback 保存日志的文件夹
LOG_FOLDER = "./callback_logs1/"


def load_npz_logs(log_path: str):
    """
    加载并解析 EvalCallback 生成的所有 .npz 文件
    返回展平的一维 NumPy 数组
    """
    episode_rewards = []
    episode_lengths = []

    # 查找 log_path 文件夹中所有 .npz 文件
    # EvalCallback 通常在每次评估时创建一个新的 .npz 文件
    npz_files = glob.glob(os.path.join(log_path, '*.npz'))

    print(f"找到 {len(npz_files)} 个 .npz 日志文件。")

    for file_path in npz_files:
        try:
            # 使用 np.load 读取 .npz 文件
            data = np.load(file_path)

            # 'results' (回报) 和 'ep_lengths' (步数) 是 .npz 文件中的键
            rewards = data['results'].flatten()  # 使用 .flatten() 确保一维
            lengths = data['ep_lengths'].flatten()  # 使用 .flatten() 确保一维

            # 将每个 Episode 的回报和步数添加到总列表中
            episode_rewards.extend(rewards)
            episode_lengths.extend(lengths)

        except Exception as e:
            print(f"读取文件 {file_path} 时出错: {e}")
            continue

    # 将列表转换为 NumPy 数组
    return np.array(episode_rewards), np.array(episode_lengths)


# --- 主程序执行 ---
if __name__ == '__main__':
    all_rewards, all_lengths = load_npz_logs(LOG_FOLDER)

    if len(all_rewards) == 0:
        print("未找到有效数据进行分析。请检查日志路径。")
    else:
        print("\n--- 原始数据统计 ---")
        print(f"总共评估了 {len(all_rewards)} 个 Episode。")
        print(f"平均 Episode 回报: {np.mean(all_rewards):.2f}")
        print(f"平均 Episode 步数: {np.mean(all_lengths):.2f}")

        # 将数据整理成 DataFrame
        df = pd.DataFrame({
            'reward': all_rewards,
            'length': all_lengths
        })

        print("\n--- 评估数据摘要 ---")
        print(df.tail())  # 显示最后几个评估结果

        # --- 数据可视化 ---
        # plt.figure(figsize=(14, 6))
        #
        # # 绘制 Episode 步数 (l)
        # plt.subplot(1, 2, 1)
        # # 使用滚动平均线可以平滑曲线，更好地展示趋势
        # plt.plot(df['length'].rolling(window=10).mean(), label='Average Episode Length (Steps)', color='blue')
        # plt.title('模型评估：平均步数 (l) 趋势')
        # plt.xlabel('评估 Episode 索引')
        # plt.ylabel('平均步数')
        # plt.grid(True)
        #
        # # 绘制 Episode 回报 (r)
        # plt.subplot(1, 2, 2)
        # plt.plot(df['reward'].rolling(window=10).mean(), label='Average Episode Reward (r)', color='red')
        # plt.title('模型评估：平均总奖励 (r) 趋势')
        # plt.xlabel('评估 Episode 索引')
        # plt.ylabel('平均总奖励')
        # plt.grid(True)

        # plt.tight_layout()
        # plt.show()