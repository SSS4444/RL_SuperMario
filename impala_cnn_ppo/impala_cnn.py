# 文件名: impala_cnn.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import gym
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
#
# - 输入层：接收预处理后的游戏画面（通常是84x84像素的灰度图像）
# - 三个卷积序列：每个序列包含：
# - 一个3x3卷积层
# - 最大池化层（kernel_size = 3, stride = 2, padding = 1）
# - 两个连续的残差块
# - 全连接层：将卷积特征展平后映射到512维特征向量
# - 输出：提取出的特征表示传递给策略网络
# 深层残差卷积 + 多层感知机
#总深度：大约 15 层卷积运算 + 3 层全连接运算。


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv0 = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=3, padding=1)
        self.conv1 = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=3, padding=1)

    def forward(self, x):
        inputs = x
        x = F.relu(x)
        x = self.conv0(x)
        x = F.relu(x)
        x = self.conv1(x)
        return x + inputs

class ConvSequence(nn.Module):
    def __init__(self, input_shape, out_channels):
        super(ConvSequence, self).__init__()
        self._input_shape = input_shape
        self._out_channels = out_channels
        
        # 这里的卷积核通常也是 IMPALA 提升效果的关键
        self.conv = nn.Conv2d(in_channels=self._input_shape[0], out_channels=self._out_channels, kernel_size=3, padding=1)
        
        self.res_block0 = ResidualBlock(self._out_channels)
        self.res_block1 = ResidualBlock(self._out_channels)

    def forward(self, x):
        x = self.conv(x)
        x = F.max_pool2d(x, kernel_size=3, stride=2, padding=1)
        x = self.res_block0(x)
        x = self.res_block1(x)
        return x

class ImpalaCNNExtractor(BaseFeaturesExtractor):
    """
    这是你要找的：专门用于 SB3 的 IMPALA CNN 特征提取器
    """
    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 512):
        super(ImpalaCNNExtractor, self).__init__(observation_space, features_dim)

        n_input_channels = observation_space.shape[0]
        # 使用固定的深度 [16, 32, 32]，这是 IMPALA 论文中的标准配置
        depths = [16, 32, 32]

        self.conv_sequences = nn.ModuleList()

        current_channels = n_input_channels

        # 构建 3 层深度残差网络
        for depth in depths:
            self.conv_sequences.append(ConvSequence((current_channels, 0, 0), depth))
            current_channels = depth

        # 这里的计算是为了自动适配 Flatten 后的大小
        # 用 dummy input 跑一下来确定最终尺寸
        with torch.no_grad():
            dummy_input = torch.zeros(1, n_input_channels, 84, 84) # 假设输入是 84x84
            x = dummy_input
            for seq in self.conv_sequences:
                x = seq(x)
            self.n_flatten = x.flatten(1).shape[1]

        self.linear = nn.Linear(self.n_flatten, features_dim)
        self.relu = nn.ReLU()

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        x = observations
        for seq in self.conv_sequences:
            x = seq(x)
        x = torch.flatten(x, start_dim=1)
        x = self.relu(x)
        x = self.linear(x)
        return x