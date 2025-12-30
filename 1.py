import os
import numpy as np
import gym
import matplotlib.pyplot as plt
from nes_py.wrappers import JoypadSpace
import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from gym.wrappers import GrayScaleObservation, ResizeObservation
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack  # 改用 DummyVecEnv

import numpy as np
import gym
from collections import deque

from stable_baselines3.common.monitor import Monitor  # 必须引入这个


# --- 1. 解决 NES 闪烁问题的 Wrapper ---
class MaxAndSkipEnv(gym.Wrapper):
    def __init__(self, env, skip=4):
        """每隔 skip 帧返回一次，并对最后两帧做最大化处理（解决 NES 闪烁问题）"""
        super(MaxAndSkipEnv, self).__init__(env)
        self._obs_buffer = deque(maxlen=2)
        self._skip = skip

    def step(self, action):
        total_reward = 0.0
        done = None
        info = {}
        for _ in range(self._skip):
            obs, reward, done, info = self.env.step(action)
            self._obs_buffer.append(obs)
            total_reward += reward
            if done:
                break

        # 取最近两帧的最大值，防止敌人闪烁看不见
        max_frame = np.max(np.stack(self._obs_buffer), axis=0)
        return max_frame, total_reward, done, info

    def reset(self, **kwargs):
        self._obs_buffer.clear()
        obs = self.env.reset(**kwargs)
        self._obs_buffer.append(obs)
        return obs


import gym
import numpy as np


class CustomRewardWrapper(gym.Wrapper):
    def __init__(self, env):
        super(CustomRewardWrapper, self).__init__(env)
        # 初始化状态变量为 None，避免第一帧数据异常
        self.curr_score = None
        self.max_x = None
        self.no_progress_steps = 0
        self.prev_x = None  # 记录前一步的位置，用于检测徘徊

        # --- 参数设置 ---
        self.patience = 30  # 宽限期：允许 30 步内没有新进展而不受罚
        self.scale = 1.0  # 调整为1.0，让奖励更密集
        self.max_stuck_steps = 250  # 最大停滞步数

    def step(self, action):
        state, _original_reward, done, info = self.env.step(action)

        # --- 初始化 ---
        if self.max_x is None:
            self.max_x = info['x_pos']
            self.curr_score = info.get('score', 0)
            self.prev_x = info['x_pos']
            return state, 0.0, done, info

        current_x = info['x_pos']
        prev_x = self.prev_x

        # --- 奖励计算 ---
        step_reward = 0.0

        # 1. 进度奖励 (核心驱动力) - 更密集的奖励
        if current_x > self.max_x:
            step_reward += (current_x - self.max_x) / self.scale
            self.max_x = current_x
            self.no_progress_steps = 0
        else:
            self.no_progress_steps += 1

        # 2. 检测徘徊行为（来回移动但未前进）
        if abs(current_x - prev_x) < 1e-6:  # 几乎没移动
            step_reward -= 0.01  # 微小惩罚
        # elif current_x < prev_x:  # 向左移动
        #     step_reward -= 0.005  # 轻微惩罚，鼓励向右

        # 3. 时间微惩罚 (鼓励快跑) - 降低惩罚强度
        step_reward -= 0.005

        # 4. 死亡惩罚
        if done and not info.get('flag_get', False):
            step_reward -= 10.0  # 减少死亡惩罚

        # 5. 通关奖励
        if info.get('flag_get', False):
            step_reward += 100.0  # 增加通关奖励

        # --- 关键修改：处理卡死，防止负分无限累积 ---
        if self.no_progress_steps > self.max_stuck_steps:  # 如果长时间没有前进
            done = True  # 强制结束
            step_reward -= 10.0  # 一次性惩罚
            info['forced_termination'] = True
            info['stuck_termination'] = True

        # 6. 奖励截断 (Clip) - 防止梯度爆炸
        step_reward = np.clip(step_reward, -15, 15)

        # 更新前一步位置
        self.prev_x = current_x

        return state, step_reward, done, info

    def reset(self, **kwargs):
        self.curr_score = None
        self.max_x = None
        self.no_progress_steps = 0
        self.prev_x = None
        return self.env.reset(**kwargs)


# --- 3. 随机起始 Wrapper (解决确定性问题) ---
class RandomStartWrapper(gym.Wrapper):
    def __init__(self, env, max_steps=30):
        """在每次重置时随机执行0到max_steps步的空操作(no-op)，增加随机性"""
        super(RandomStartWrapper, self).__init__(env)
        self.max_steps = max_steps

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        # 随机执行0到max_steps步的空操作
        no_op_steps = np.random.randint(0, self.max_steps + 1)
        for _ in range(no_op_steps):
            # 发送NOOP动作 (通常是动作0)
            obs, _, done, _ = self.env.step(0)
            if done:
                obs = self.env.reset(**kwargs)
                break
        return obs


class SkipFrameWrapper(gym.Wrapper):
    def __init__(self, env, skip):
        super().__init__(env)
        self._skip = skip

    def step(self, action):
        obs, reward_total, done, info = None, 0, False, None
        for _ in range(self._skip):
            obs, reward, done, info = self.env.step(action)
            reward_total += reward
            if done:
                break

        return obs, reward_total, done, info

def make_env():
    # 这里的 render_mode 如果 gym 版本较高，可能需要在这里指定，但通常在 render() 时指定即可
    env = gym_super_mario_bros.make('SuperMarioBros-1-2-v0')
    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    env = SkipFrameWrapper(env, skip=4)
    env = GrayScaleObservation(env, keep_dim=True)
    env = ResizeObservation(env, shape=(84, 84))
    return env


if __name__ == '__main__':
    # --- 配置参数 ---
    MAX_EPISODES = 1
    MAX_TOTAL_STEPS = 10000

    # 1. 移除 pyvirtualdisplay (本地不需要)
    # ------------------------------------

    # 2. 初始化环境 (本地观看建议用 DummyVecEnv)
    vec_env = DummyVecEnv([make_env for _ in range(1)])
    vec_env = VecFrameStack(vec_env, 4, channels_order='last')

    print("📥 加载模型...")
    # 请根据你的路径调整
    model = PPO.load('output/2best_model.zip', env=vec_env)

    obs = vec_env.reset()
    total_steps_run = 0
    current_episode = 1
    episode_reward = 0
    last_lives = 2

    print(f"🚀 开始本地实时渲染...")

    try:
        while total_steps_run < MAX_TOTAL_STEPS and current_episode <= MAX_EPISODES:
            # 1. 模型预测
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info_list = vec_env.step(action)

            # 2. 核心修改：实时渲染窗口
            vec_env.render(mode='human')

            total_steps_run += 1
            episode_reward += reward[0]
            game_info = info_list[0]

            if done[0]:
                print(f"第 {current_episode} 局结束，得分: {game_info.get('score')}, Reward: {episode_reward:.1f}")
                current_episode += 1
                episode_reward = 0
                # 注意：VecEnv 会自动 reset，无需手动操作

    except KeyboardInterrupt:
        print("\n\n⚠️ 已手动停止。")
    finally:
        vec_env.close()
        print("✅ 环境已关闭。")