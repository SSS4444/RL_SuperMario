import gym
from stable_baselines3 import PPO
from nes_py.wrappers import JoypadSpace
import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from gym.wrappers import GrayScaleObservation, ResizeObservation
from my_wrapper import SkipFrameWrapper, CustomRewardWrapper, RandomStartWrapper

# ================= 自定义关卡分布配置 =================
# 这里我们构建一个巨大的列表，列表的第 i 个元素，就决定了第 i 个 CPU 核心跑哪一关
# 目标：总共凑够 48 个 (或者你想要的任何数量)

LEVEL_DISTRIBUTION = []

# --- 简单关卡：少给点进程 ---
# 1-1 很简单，给 6 个进程够了
LEVEL_DISTRIBUTION.extend(['SuperMarioBros-1-1-v0'] * 9)

# 1-2 需要练跳跃，给 8 个
LEVEL_DISTRIBUTION.extend(['SuperMarioBros-1-2-v0'] * 9)

# --- 困难关卡：重兵投入 ---
# 1-3 很容易掉下去，给 16 个进程疯狂试错
LEVEL_DISTRIBUTION.extend(['SuperMarioBros-2-2-v0'] * 20)

# 1-4 是城堡和火条，最难，给 18 个进程
LEVEL_DISTRIBUTION.extend(['SuperMarioBros-1-4-v0'] * 10)


# 如果你想加 World 2，可以随时追加：
# LEVEL_DISTRIBUTION.extend(['SuperMarioBros-2-1-v0'] * 10)

# ===================================================

def get_level_distribution():
    return LEVEL_DISTRIBUTION


def get_unique_levels():
    """返回去重后的关卡列表，用于评估环境确保每关都测到"""
    return sorted(list(set(LEVEL_DISTRIBUTION)))


def create_wrapped_env(level_name):
    try:
        env = gym_super_mario_bros.make(level_name)
    except Exception as e:
        print(f"Error creating env {level_name}: {e}")
        raise e

    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    env = SkipFrameWrapper(env, skip=4)
    env = GrayScaleObservation(env, keep_dim=True)
    env = ResizeObservation(env, shape=(84, 84))
    # env = CustomRewardWrapper(env)
    return env


def make_env_with_rank(rank, seed=0):
    """
    现在的逻辑：直接查 LEVEL_DISTRIBUTION 表
    rank 0 -> 拿列表第0个关卡
    rank 47 -> 拿列表第47个关卡
    """

    def _init():
        # 取模是为了防止 rank 超过列表长度（比如你开了96个进程但列表只有48个）
        level_name = LEVEL_DISTRIBUTION[rank % len(LEVEL_DISTRIBUTION)]

        env = create_wrapped_env(level_name)
        env.action_space.seed(seed + rank)
        return env

    return _init