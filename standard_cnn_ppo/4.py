import torch
import os
from collections import Counter
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecMonitor
from stable_baselines3.common.callbacks import EvalCallback
from test_obs import make_env_with_rank, get_level_distribution, get_unique_levels

# --- 实验设置 ---
EXP_NAME = "mario_mix_2_2"


def linear_schedule(initial_value: float, final_value: float = 0.):
    def func(progress_remaining: float) -> float:
        return final_value + (initial_value - final_value) * progress_remaining

    return func


def main():
    # --- 1. 设置进程数 ---
    current_num_envs = 48  # 你想跑 48 个

    # 打印一下当前的关卡分配情况，心里有数
    full_dist = get_level_distribution()

    # 如果列表不够长，就循环补充逻辑上的显示
    actual_run_levels = [full_dist[i % len(full_dist)] for i in range(current_num_envs)]

    print("-" * 30)
    print(f"Total Processes: {current_num_envs}")
    print("Level Distribution:")
    counts = Counter(actual_run_levels)
    for level, count in counts.items():
        print(f"  {level}: {count} processes")
    print("-" * 30)

    # 路径配置
    base_dir = "../mario_logs/"
    log_dir = os.path.join(base_dir, EXP_NAME)
    monitor_path = os.path.join(log_dir, "monitor.csv")
    best_model_path = f"../best_models/{EXP_NAME}/"
    callback_log_path = f"../callback_logs/{EXP_NAME}/"
    os.makedirs(log_dir, exist_ok=True)

    # 2. 创建训练环境 (48进程)
    print(f"Creating training environments...")
    env_fns = [make_env_with_rank(i) for i in range(current_num_envs)]
    vec_env = SubprocVecEnv(env_fns)
    vec_env = VecFrameStack(vec_env, 4, channels_order='last')
    vec_env = VecMonitor(vec_env, filename=monitor_path)

    # 3. 创建评估环境
    # 注意：评估环境不需要48个，我们只需要保证【每一类】关卡至少有一个在测就行
    # 这样能准确知道 AI 在 1-1 多少分，在 1-4 多少分
    unique_levels = get_unique_levels()
    num_eval_envs = len(unique_levels)  # 比如你有4种关卡，就开4个评估进程

    print(f"Creating {num_eval_envs} eval environments (one for each unique level)...")

    # 这里我们复用 make_env_with_rank，但是我们要欺骗它一下
    # 我们希望 eval_rank 0 对应 unique_levels[0], eval_rank 1 对应 unique_levels[1]...
    # 所以我们需要在 test_obs 里加个逻辑，或者我们手动指定 level_name
    # 为了简单，我们这里假设 test_obs.py 里的列表包含了所有关卡，
    # 我们直接用 make_env_with_rank 其实也可以，但为了严谨，
    # 评估环境建议均匀分布（每关测一次），所以这里最好手动指定一下（稍微高级点的写法）：

    from test_obs import create_wrapped_env

    # 临时定义一个针对 eval 的构造函数
    def make_eval_env(level_name, seed):
        def _init():
            e = create_wrapped_env(level_name)
            e.action_space.seed(seed)
            return e

        return _init

    eval_env_fns = [make_eval_env(lvl, 100 + i) for i, lvl in enumerate(unique_levels)]

    eval_env = SubprocVecEnv(eval_env_fns)
    eval_env = VecFrameStack(eval_env, 4, channels_order='last')
    eval_monitor_path = os.path.join(log_dir, "eval_monitor.csv")
    eval_env = VecMonitor(eval_env, filename=eval_monitor_path)

    eval_callback = EvalCallback(
        eval_env=eval_env,
        best_model_save_path=best_model_path,
        log_path=callback_log_path,
        eval_freq=100000 // current_num_envs,
        deterministic=True,
        render=False
    )

    # --- 模型参数 ---
    model_params = {
        # --- 核心训练参数 ---
        'learning_rate': linear_schedule(5e-4, 1e-5),  # 初始稍微提高，收敛加快

        'n_steps': 512,
        'batch_size': 1024,
        'n_epochs': 10,

        'gamma': 0.96,  # 短视
        'gae_lambda': 0.92,

        # --- 探索与稳定性 ---
        'ent_coef': 0.10,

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

    model_path = "../best_model1/best_model.zip"

    if os.path.exists(model_path):

        print(f"Loading model from {model_path}...")

    model = PPO.load(model_path, env=vec_env, **model_params)
    print(f"star training")

    model.learn(total_timesteps=60e7, callback=[eval_callback], tb_log_name=EXP_NAME)


if __name__ == '__main__':
    main()