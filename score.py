import os
import imageio
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack
from pyvirtualdisplay import Display

import gym
from numpy import shape
from stable_baselines3 import PPO
import matplotlib.pyplot as plt
from nes_py.wrappers import JoypadSpace
import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from gym.wrappers import GrayScaleObservation,ResizeObservation
from my_wrapper import SkipFrameWrapper

def make_env():
    env = gym_super_mario_bros.make('SuperMarioBros-3-2-v0')
    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    env = SkipFrameWrapper(env, skip=4)
    env = GrayScaleObservation(env, keep_dim=True)
    env = ResizeObservation(env, shape=(84,84))
    return env

if __name__ == '__main__':
    # --- 配置参数 ---
    MAX_EPISODES = 1  # 要跑的最大游戏局数
    MAX_TOTAL_STEPS = 5000  # 最大总步数限制
    VIDEO_FILENAME = "result_mario_multi_run-1_1_2.mp4"
    # ----------------

    # 1. 启动虚拟显示器
    try:
        display = Display(visible=0, size=(800, 600))
        display.start()
    except Exception:
        pass

    # 2. 初始化环境
    # 使用 SubprocVecEnv 的目的是为了兼容 Stable-Baselines3 的模型加载，
    # 即使只用一个环境，也建议保持 VecEnv 格式。
    vec_env = SubprocVecEnv([make_env for _ in range(1)])
    vec_env = VecFrameStack(vec_env, 4, channels_order='last')


    print("📥 加载模型...")
    # 请确保路径正确
    model = PPO.load('best_model1/best_model.zip', env=vec_env)
    # model = PPO.load('best_model1/best_model.zip', env=vec_env)
    model = PPO.load('best_models/mario_run_3_gamma95/best_model.zip', env=vec_env)
    model = PPO.load('best_models/mario_mix_1234_0_48_weighted/best_model.zip', env=vec_env)
    # model = PPO.load('best_models/mario_mix_2_2/best_model.zip', env=vec_env)

    # 3. 变量初始化
    obs = vec_env.reset()
    frames = []
    total_steps_run = 0

    current_episode = 1
    episode_reward = 0
    has_reached_flag = False
    last_lives = 2

    print(f"🚀 开始推理 (目标: {MAX_EPISODES} 局或 {MAX_TOTAL_STEPS} 步)...")
    print(f"{'=' * 90}")
    print(f"{'局数':<6} | {'关卡':<6} | {'分数':<8} | {'最终位置':<10} | {'原因诊断':<30} | {'Reward':<10}")
    print(f"{'=' * 90}")

    try:
        # 主循环改为基于步数和局数限制的 while 循环
        while total_steps_run < MAX_TOTAL_STEPS and current_episode <= MAX_EPISODES:
            # 1. 模型预测和环境交互
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info_list = vec_env.step(action)

            total_steps_run += 1
            episode_reward += reward[0]
            game_info = info_list[0]

            # 2. 通关检测
            if game_info.get('flag_get', False):
                has_reached_flag = True
            if game_info.get('x_pos', 0) > 3100:
                has_reached_flag = True

            current_lives = game_info.get('life', 2)

            # 3. 存图 (确保只在 done==False 时才存图，或者只存一小段视频)
            # 为了视频不太长，可以考虑只在最后一局或前几局存图
            if current_episode <= MAX_EPISODES and current_episode <= MAX_EPISODES:  # 仅记录前3局的视频
                frame = vec_env.render(mode='rgb_array')
                if frame is not None:
                    # 将环境渲染的图像转换为正确的颜色顺序（SB3/Gym可能返回RGB，但有时需要调整）
                    frames.append(frame)

                    # 4. 局结束处理
            if done[0]:
                score = game_info.get('score', 0)
                world = game_info.get('world')
                stage = game_info.get('stage')
                time_left = game_info.get('time', 0)
                final_x = game_info.get('x_pos', 0)

                # 诊断逻辑
                if has_reached_flag:
                    status = "🚩 通关成功!"
                elif current_lives < last_lives:
                    status = "💀 死亡 (掉坑/被怪杀)"
                elif time_left == 0:
                    status = "⌛ 真正的超时 (Time=0)"
                else:
                    status = "🛑 异常终止/达到最大步数"

                # 打印单局结果
                print(
                    f"\r第 {current_episode:<4} | {world}-{stage:<4} | {score:<8} | {final_x:<10} | {status:<30} | {episode_reward:.1f}")

                # 重置局内变量，准备下一局
                current_episode += 1
                episode_reward = 0
                has_reached_flag = False
                last_lives = 2

                # 环境已在 done=True 时自动重置，不需要手动 env.reset()

            else:
                last_lives = current_lives

            # 5. 进度条/信息显示
            if total_steps_run % 100 == 0:
                print(
                    f"\r总步数: {total_steps_run}/{MAX_TOTAL_STEPS} | 当前局: {current_episode - 1}/{MAX_EPISODES} | X_Pos: {game_info.get('x_pos')} | Flag: {has_reached_flag}",
                    end="",
                    flush=True)

        # 退出循环时的提示
        print(f"\n\n推理结束。已达到步数限制 ({total_steps_run} 步) 或局数限制 ({current_episode - 1} 局)。")


    except KeyboardInterrupt:
        print("\n\n⚠️ 推理被用户中断。")
    finally:
        # 5. 清理和保存
        vec_env.close()
        try:
            display.stop()
        except:
            pass

        if len(frames) > 0:
            imageio.mimsave(VIDEO_FILENAME, frames, fps=60, macro_block_size=None)
            print(f"\n✅ 视频已保存为 {VIDEO_FILENAME} (记录了前 {min(MAX_EPISODES, 3)} 局)。")
        else:
            print("\n⚠️ 未保存视频，因为没有收集到帧。")