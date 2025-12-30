import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecMonitor
from stable_baselines3.common.callbacks import EvalCallback
from test_obs import make_env_with_rank
import os

# --- 1. 定义实验名称 (每次开新tmux改这个名字即可) ---
EXP_NAME = "mario_run_3"  # <--- 改这里！比如 run_3, run_4, run_ent001 等


def linear_schedule(initial_value: float, final_value: float = 0.):
    def func(progress_remaining: float) -> float:
        return final_value + (initial_value - final_value) * progress_remaining

    return func


def main():
    # 路径配置 (自动根据 EXP_NAME 生成)
    log_dir = f"../mario_logs/{EXP_NAME}/"
    monitor_path = os.path.join(log_dir, "monitor.csv")
    best_model_path = f"../best_models1/{EXP_NAME}/"
    callback_log_path = f"../callback_logs1/{EXP_NAME}/"

    # 确保目录存在
    os.makedirs(log_dir, exist_ok=True)

    # 1. 创建训练环境
    env_fns = [make_env_with_rank(i) for i in range(48)]
    vec_env = SubprocVecEnv(env_fns)
    vec_env = VecFrameStack(vec_env, 4, channels_order='last')

    # [修复冲突点 1]：Monitor 文件名加上路径
    vec_env = VecMonitor(vec_env, filename=monitor_path)

    # 2. 创建评估环境
    eval_env_fns = [make_env_with_rank(0), make_env_with_rank(26)]
    eval_env = SubprocVecEnv(eval_env_fns)
    eval_env = VecFrameStack(eval_env, 4, channels_order='last')
    eval_env = VecMonitor(eval_env)  # 评估环境不需要保存monitor文件到硬盘，或者也可以指定独立路径

    # [修复冲突点 2]：保存路径独立
    eval_callback = EvalCallback(
        eval_env=eval_env,
        best_model_save_path=best_model_path,
        log_path=callback_log_path,
        eval_freq=50000 // 48,
        deterministic=True,
        render=False
    )

    model_params = {
        'learning_rate': linear_schedule(3e-4, 1e-5),
        'n_steps': 512,
        'batch_size': 512,
        'n_epochs': 10,

        # [严重建议修正] 既然重头训，为了过 1-2，请用这组参数：
        'gamma': 0.99,  # 不要用 0.95，0.99 才能看长远
        'gae_lambda': 0.95,

        # [严重建议修正] 1-2 关卡必须低熵，0.1
        'ent_coef': 0.1,

        'clip_range': 0.15,
        'target_kl': None,
        'max_grad_norm': 0.5,
        'vf_coef': 0.5,

        'policy': "CnnPolicy",
        'device': 'cuda',
        'tensorboard_log': '../mario_logs/',  # Tensorboard 总目录
        'verbose': 1
    }

    # [修复冲突点 3]: Tensorboard run name
    model = PPO(env=vec_env, **model_params)

    print(f"Start training Experiment: {EXP_NAME}")
    print(f"Monitor logs: {monitor_path}")
    print(f"Best model will be saved to: {best_model_path}")

    # tb_log_name 确保在 Tensorboard 里也能分清是哪个 run
    model.learn(total_timesteps=50e7, callback=[eval_callback], tb_log_name=EXP_NAME)


if __name__ == '__main__':
    main()