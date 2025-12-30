# 3.py
import torch
import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecMonitor
from stable_baselines3.common.callbacks import EvalCallback
# 引入刚才修改后的 make_env_with_rank
from test_obs import make_env_with_rank


def linear_schedule(initial_value: float, final_value: float = 0.):
    def func(progress_remaining: float) -> float:
        return final_value + (initial_value - final_value) * progress_remaining

    return func


def main():
    # --- 1. 修复环境创建逻辑 ---
    # 使用 rank 确保 1-1 和 1-2 被正确分配
    num_envs = 48
    env_fns = [make_env_with_rank(i) for i in range(num_envs)]

    vec_env = SubprocVecEnv(env_fns)
    vec_env = VecFrameStack(vec_env, 4, channels_order='last')
    # 关键：添加 VecMonitor 记录真实的游戏得分和时长
    vec_env = VecMonitor(vec_env, filename="../mario_logs/train_monitor.csv")

    # --- 2. 创建独立的评估环境 ---
    # 只开 2 个进程用于评估（一个1-1，一个1-2），避免占用太多资源
    eval_env_fns = [make_env_with_rank(0), make_env_with_rank(26)]
    eval_env = SubprocVecEnv(eval_env_fns)
    eval_env = VecFrameStack(eval_env, 4, channels_order='last')
    eval_env = VecMonitor(eval_env, filename="../mario_logs/eval_monitor.csv")

    eval_callback = EvalCallback(
        eval_env=eval_env,
        best_model_save_path="../best_model1/",
        log_path="../callback_logs1/",
        eval_freq=50000 // 48,  # 约每 1000 次 update 评估一次
        deterministic=True,  # 评估时动作要稳定
        render=False
    )

    model_params = {
        # --- 核心训练参数 ---
        'learning_rate': linear_schedule(3e-4, 1e-5),  # 初始稍微提高，收敛加快


        'n_steps': 512,
        'batch_size': 512,
        'n_epochs': 10,

        'gamma': 0.95,  # 保持 0.99，不要改低，否则目光短浅
        'gae_lambda': 0.92,

        # --- 探索与稳定性 ---
        'ent_coef': 0.1,

        'clip_range': linear_schedule(0.25, 0.1),  # 稍微保守一点，防止训练崩盘
        'target_kl': None,
        'max_grad_norm': 0.5,

        # --- 网络与优化 ---
        'vf_coef': 0.75,

        # --- 环境与日志 ---
        'policy': "CnnPolicy",
        'device': 'cuda',
        'tensorboard_log': '../mario_logs/',
        'verbose': 1
    }

    # 如果是从头训练：
    # model = PPO(env=vec_env, **model_params)

    # 如果是加载之前的模型继续训 (推荐)：
    model_path = "../best_model1/best_model1-9242.zip"
    if os.path.exists(model_path):
        print(f"Loading model from {model_path}...")
        model = PPO.load(model_path, env=vec_env, **model_params)

    print("Start training...")
    # 50e7 太大了，通常 500万-1000万步 (5e6 - 1e7) 足够
    model.learn(total_timesteps=20e7, callback=[eval_callback])


if __name__ == '__main__':
    main()