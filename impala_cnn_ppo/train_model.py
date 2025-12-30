from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecNormalize
from stable_baselines3.common.callbacks import EvalCallback
from test_obs import make_env
from stable_baselines3.common.monitor import Monitor # 必须引入这个
from impala_cnn import ImpalaCNNExtractor

# 在模型的训练代码中启用混合精度

def linear_schedule(initial_value: float, final_value: float = 0.) :
    """
    创建线性衰减学习率调度器
    :param initial_value: 初始学习率
    :param final_value: 最终学习率（默认0）
    :return: 调度函数
    """
    def func(progress_remaining: float) -> float:
        """
        progress_remaining从1（开始）到0（结束）
        """
        return final_value + (initial_value - final_value) * progress_remaining
    return func

def main():
    # 为训练和评估创建完全相同的环境
    def make_training_env():
        return make_env()  # 使用test_obs.py中的统一环境创建函数

    def make_evaluation_env():
        return make_env()  # 使用与训练完全相同的环境创建函数

    vec_env = SubprocVecEnv([make_training_env for _ in range(48)])
    vec_env = VecFrameStack(vec_env, 4, channels_order='last')  # 帧叠加

    # !!! 核心巧思: 奖励归一化 !!!
    # 这会让 PPO 训练极其稳定，收敛速度快一倍
    vec_env = VecNormalize(vec_env, training=True, norm_obs=False, norm_reward=True, clip_reward=10.0)

    # 为EvalCallback创建单独的评估环境，使用与训练环境相同的包装器
    eval_env = SubprocVecEnv([make_evaluation_env for _ in range(1)])
    eval_env = VecFrameStack(eval_env, 4, channels_order='last')
    eval_env = VecNormalize(eval_env, training=False, norm_obs=False, norm_reward=True, clip_reward=10.0)

    eval_callback = EvalCallback(eval_env,
                                 best_model_save_path="./best_model2/",
                                 log_path="./callback_logs2/",
                                 eval_freq=10000//12,
                                 deterministic=True,
                                 render=False)

    # 定义策略网络参数，使用IMPALA CNN架构
    policy_kwargs = dict(
        features_extractor_class=ImpalaCNNExtractor,
        features_extractor_kwargs=dict(features_dim=512),
        net_arch=[256, 128]  # 标准的网络架构定义
    )

    model_params = {
        # --- 核心训练参数 ---
        'learning_rate': linear_schedule(2e-4, 1e-5),  # 学习率线性衰减（初始3e-4 → 最终1e-5）
        'n_steps': 512,  # 每个环境收集n步数据
        'batch_size': 1024,  # 小批次提升更新频率
        'n_epochs': 8,  # 折中数据利用与训练速度
        'gamma': 0.95,  # 稍低的折扣因子应对稀疏奖励
        'gae_lambda': 0.92,  # 平衡优势估计的偏差与方差

        # --- 探索与稳定性 ---
        'ent_coef': 0.15,  # 更高的熵系数鼓励探索，提升泛化能力！！！
        'clip_range': linear_schedule(0.25, 0.1),  # 剪切范围衰减（初始0.25 → 最终0.1）
        'target_kl': None,  # 禁用KL早停（避免过早收敛）
        'max_grad_norm': 0.5,  # 更严格的梯度裁剪

        # --- 网络与优化 ---
        'vf_coef': 0.75,  # 加强价值函数学习（应对稀疏奖励）


        # --- 环境与日志 ---
        'policy': "CnnPolicy",
        'policy_kwargs': policy_kwargs,
        'device': 'cuda',
        'tensorboard_log': './mario_logs2/',
        'verbose': 1
    }
    # model = PPO(env=vec_env, **model_params)
    model=PPO.load('./best_model2/best_model.zip', env=vec_env,**model_params)
    # model.learn(total_timesteps=10e7,callback=[eval_callback])

    TOTAL_TIMESTEPS = 40e6


    # with autocast():
    model.learn(total_timesteps=TOTAL_TIMESTEPS,callback=[eval_callback])



if __name__ == '__main__':
    main()



