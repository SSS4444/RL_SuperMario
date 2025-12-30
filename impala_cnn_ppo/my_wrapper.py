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


# --- 2. 自定义奖励 Wrapper (补全了防挂机逻辑) ---
class CustomRewardWrapper(gym.Wrapper):
    def __init__(self, env):
        super(CustomRewardWrapper, self).__init__(env)
        self.curr_score = 0
        self.x_pos = 0
        self.stuck_counter = 0  # 卡顿计数器

    def step(self, action):
        state, reward, done, info = self.env.step(action)

        # 更新 X 坐标和卡顿检测
        # 如果当前 X 坐标 和 上一次 差不多 (意味着没动)
        if info['x_pos'] <= self.x_pos:
            self.stuck_counter += 1
        else:
            self.stuck_counter = 0  # 动了就重置计数器
            self.x_pos = info['x_pos']

        # --- 巧思 0: 防挂机惩罚 (你漏掉的逻辑) ---
        if self.stuck_counter > 50:  # 如果原地停了 50 帧 (约 3 秒)
            reward -= 2.0  # 扣分逼他动
            # self.stuck_counter = 0 # 可选：重置或持续扣分

        # --- 巧思 1: 稍微放大奖励，让 AI 对分数更敏感 ---
        reward /= 10.0

        # --- 巧思 2: 死亡惩罚 ---
        if done and info['flag_get'] == False:
            reward -= 5.0

            # --- 巧思 3: 通关奖励 ---
        if info['flag_get']:
            reward += 50.0

            # --- 巧思 4: 只要获得分数(比如踩死怪、顶砖块)就给额外奖励 ---
        # 这样能鼓励它多去互动，而不是单纯跑路
        if info['score'] > self.curr_score:
            reward += (info['score'] - self.curr_score) / 40.0
            self.curr_score = info['score']

        return state, reward, done, info

    def reset(self, **kwargs):
        self.curr_score = 0
        self.x_pos = 0
        self.stuck_counter = 0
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
            obs, _, done, _ = self.env.step(0)  # 0通常是无操作
            if done:
                obs = self.env.reset(**kwargs)
        return obs


class SkipFrameWrapper(gym.Wrapper):
    def __init__(self, env, skip):

        super().__init__(env)
        self._skip = skip

    def step(self, action):
        obs, reward_total, done, info = None, 0, False, None
        for _ in range(self._skip):
            obs, reward, done, info = self.env.step(action)
            reward_total+=reward
            if done:
                break

        return obs, reward_total, done, info

#
# class MaxAndSkipEnv(gym.Wrapper):
#     def __init__(self, env, skip=4):
#         """每隔 skip 帧返回一次，并对最后两帧做最大化处理（解决 NES 闪烁问题）"""
#         super(MaxAndSkipEnv, self).__init__(env)
#         self._obs_buffer = deque(maxlen=2)
#         self._skip = skip
#
#     def step(self, action):
#         total_reward = 0.0
#         done = None
#         for _ in range(self._skip):
#             obs, reward, done, info = self.env.step(action)
#             self._obs_buffer.append(obs)
#             total_reward += reward
#             if done:
#                 break
#
#         # 取最近两帧的最大值，防止敌人闪烁看不见
#         max_frame = np.max(np.stack(self._obs_buffer), axis=0)
#         return max_frame, total_reward, done, info
#
#     def reset(self):
#         self._obs_buffer.clear()
#         obs = self.env.reset()
#         self._obs_buffer.append(obs)
#         return obs
#
#
# class CustomRewardWrapper(gym.Wrapper):
#     def __init__(self, env):
#         super(CustomRewardWrapper, self).__init__(env)
#         self.curr_score = 0
#         self.x_pos = 0
#         self.stuck_counter = 0  # 卡顿计数器
#
#     def step(self, action):
#         state, reward, done, info = self.env.step(action)
#
#         # --- 巧思 1: 稍微放大奖励，让 AI 对分数更敏感 ---
#         reward /= 10.0
#
#         # --- 巧思 2: 死亡惩罚 (默认可能不够大) ---
#         if done and info['flag_get'] == False:
#             reward -= 5.0  # 死一次扣大分，让他长记性
#
#         # --- 巧思 3: 通关奖励 ---
#         if info['flag_get']:
#             reward += 50.0  # 拿到旗子给巨额奖励
#
#         return state, reward, done, info
#
#     def reset(self):
#         self.curr_score = 0
#         self.x_pos = 0
#         self.stuck_counter = 0
#         return self.env.reset()



