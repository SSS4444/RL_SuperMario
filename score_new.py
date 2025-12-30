import os
import imageio
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack
from nes_py.wrappers import JoypadSpace
from pyvirtualdisplay import Display
import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from gym.wrappers import GrayScaleObservation, ResizeObservation
from my_wrapper import SkipFrameWrapper, MaxAndSkipEnv, CustomRewardWrapper
from stable_baselines3.common.monitor import Monitor

def make_env(level='SuperMarioBros-1-1-v2'):
    """
    创建一个环境，包含与训练时相同的预处理，适用于推理和渲染
    """
    def _make():
        env = gym_super_mario_bros.make(level)
        env = JoypadSpace(env, SIMPLE_MOVEMENT)  # 使用7个动作
        env = CustomRewardWrapper(env)
        env = Monitor(env)
        # 评估时跳过随机起始以获得可复现的结果
        env = MaxAndSkipEnv(env, skip=4)
        env = GrayScaleObservation(env, keep_dim=True)
        env = ResizeObservation(env, shape=(84,84))
        return env
    return _make

if __name__ == '__main__':
    # --- 配置参数 ---
    LEVEL = 'SuperMarioBros-1-1-v2'  # 指定要玩的关卡
    VIDEO_FILENAME = f"result_mario_{LEVEL.replace('-', '_')}.mp4"
    MAX_STEPS_PER_EPISODE = 100000  # 增加最大步数以允许完成整个关卡
    # ----------------

    # 启动虚拟显示器
    try:
        display = Display(visible=0, size=(800, 600))
        display.start()
    except Exception:
        print("⚠️ 无法启动虚拟显示器，可能在有显示器的环境中运行")
        pass

    print(f"📥 创建关卡环境: {LEVEL}")

    # 初始化环境
    # 使用 SubprocVecEnv 的目的是为了兼容 Stable-Baselines3 的模型加载，
    # 即使只用一个环境，也建议保持 VecEnv 格式。
    vec_env = SubprocVecEnv([make_env(LEVEL)])
    vec_env = VecFrameStack(vec_env, 4, channels_order='last')

    print("📥 加载模型...")
    # 支持多个可能的模型路径
    model_paths = [
        './best_model2/best_model.zip',  # 为IMPALA模型更新路径
        # './best_model1/best_model.zip',
        # './best_model/best_model.zip',
        # 'best_model.zip'
    ]

    model = None
    for path in model_paths:
        if os.path.exists(path):
            try:
                from impala_cnn import ImpalaCNNExtractor
                # 定义策略网络参数，使用IMPALA CNN架构
                policy_kwargs = dict(
                    features_extractor_class=ImpalaCNNExtractor,
                    features_extractor_kwargs=dict(features_dim=512),
                    net_arch=[256, 128]  # 标准的网络架构定义
                )

                model = PPO.load(path, env=vec_env, custom_objects={"policy_kwargs": policy_kwargs})
                print(f"✅ 从 {path} 成功加载模型")
                break
            except Exception as e:
                print(f"⚠️ 从 {path} 加载模型失败: {str(e)}")
                continue

    if model is None:
        print("❌ 未找到任何可用的模型文件")
        exit(1)

    # 初始化
    obs = vec_env.reset()
    frames = []
    step_count = 0
    episode_reward = 0
    has_reached_flag = False
    initial_x_pos = 0
    max_x_pos = 0

    print(f"🚀 开始通关 {LEVEL} ...")
    print(f"{'=' * 80}")
    print(f"{'步骤':<8} | {'X位置':<8} | {'得分':<8} | {'生命':<6} | {'状态':<15} | {'奖励':<10}")
    print(f"{'=' * 80}")

    try:
        # 通关游戏主循环
        while step_count < MAX_STEPS_PER_EPISODE and not has_reached_flag:
            # 模型预测和环境交互
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info_list = vec_env.step(action)

            step_count += 1
            episode_reward += reward[0]
            game_info = info_list[0]

            # 记录最大X位置
            current_x_pos = game_info.get('x_pos', 0)
            if current_x_pos > max_x_pos:
                max_x_pos = current_x_pos

            # 记录初始位置
            if initial_x_pos == 0:
                initial_x_pos = current_x_pos

            # 通关检测
            if game_info.get('flag_get', False):
                has_reached_flag = True

            # 获取当前状态信息
            score = game_info.get('score', 0)
            lives = game_info.get('life', 2)
            world = game_info.get('world')
            stage = game_info.get('stage')

            # 从环境中获取帧用于视频录制
            frame = vec_env.render(mode='rgb_array')
            if frame is not None:
                frames.append(frame)

            # 每隔一定步数打印一次状态
            if step_count % 200 == 0:
                status = "🚩 通关!" if has_reached_flag else f"🏃 前进至 {max_x_pos}"
                print(
                    f"{step_count:<8} | {max_x_pos:<8} | {score:<8} | {lives:<6} | {status:<15} | {episode_reward:<10.1f}")

            # 如果关卡完成或死亡则退出
            if done[0] or has_reached_flag:
                break

        # 打印最终结果
        final_status = "🚩 通关成功!" if has_reached_flag else "💀 游戏结束"
        print(f"\n{'=' * 80}")
        print(f"最终结果:")
        print(f"  关卡: {world}-{stage}")
        print(f"  总奖励: {episode_reward:.1f}")
        print(f"  最终位置: {max_x_pos}")
        print(f"  最终得分: {score}")
        print(f"  最终生命: {lives}")
        print(f"  状态: {final_status}")
        print(f"  总步数: {step_count}")
        print(f"{'=' * 80}")

    except KeyboardInterrupt:
        print("\n\n⚠️ 推理被用户中断。")
    finally:
        # 清理和保存
        vec_env.close()
        try:
            display.stop()
        except:
            pass

        if len(frames) > 0:
            imageio.mimsave(VIDEO_FILENAME, frames, fps=25, macro_block_size=None)  # 调整fps为更合适的值
            print(f"\n✅ 视频已保存为 {VIDEO_FILENAME}")
        else:
            print("\n⚠️ 未保存视频，因为没有收集到帧。")

        print(f"🏁 完成对 {LEVEL} 的挑战!")