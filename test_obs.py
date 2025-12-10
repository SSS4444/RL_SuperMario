import matplotlib.pyplot as plt
from nes_py.wrappers import JoypadSpace
from stable_baselines3.common.monitor import Monitor
import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from gym.wrappers import GrayScaleObservation,ResizeObservation
from my_wrapper import SkipFrameWrapper,MaxAndSkipEnv,CustomRewardWrapper

def make_env():
    env = gym_super_mario_bros.make('SuperMarioBros-v2')
    env = JoypadSpace(env, SIMPLE_MOVEMENT) # 使用7个动作
    # 2. 自定义奖励处理 (修改为 CustomRewardWrapper)
    # env = CustomRewardWrapper(env)
    #
    # # 1. Monitor 包装 (保持不变)
    # env = Monitor(env)

    # 3. 跳帧处理 (修改为 MaxAndSkipEnv)
    env = SkipFrameWrapper(env, skip=4)
    # env = MaxAndSkipEnv(env, skip=4)

    # 4. 视觉处理 (保持不变)
    env = GrayScaleObservation(env, keep_dim=True)
    env = ResizeObservation(env, shape=(84,84))

    # # [修正3] 设置随机种子
    # env.seed(seed + rank)
    return env


if __name__ == '__main__':
    env = make_env()
    done = True
    for step in range(4):
        if done:
            state = env.reset()
        state, reward, done, info = env.step(env.action_space.sample())
        plt.imshow(state,cmap='gray')
        plt.show()
        # env.render()

    env.close()

