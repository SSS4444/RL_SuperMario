# RL Super Mario - Reinforcement Learning Project

This project demonstrates how to train an AI agent to play Super Mario Bros using reinforcement learning. Using the Stable Baselines3 framework with the PPO algorithm, the agent learns to navigate levels, avoid enemies, collect coins, and reach the flag pole.

## 🎮 Project Demo

![RL Super Mario Demo](https://raw.githubusercontent.com/jusway/RL_SuperMario/refs/heads/main/readme_file/record.gif)

## 📋 Table of Contents
- [Overview](#overview)
- [Installation](#installation)
- [Usage](#usage)
- [Architecture](#architecture)
- [Training Details](#training-details)
- [Results](#results)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

## 📖 Overview

This reinforcement learning project uses Proximal Policy Optimization (PPO) to train an AI agent to play Super Mario Bros. The agent learns through trial and error, receiving rewards for positive behaviors such as:
- Collecting coins (+200 reward)
- Reaching the flag (+200 reward)
- Advancing in the game (score-based rewards)
- Avoiding death (-500 penalty)

The project utilizes the gym-super-mario-bros environment with various preprocessing steps to optimize training efficiency.

## 🔧 Installation

### Prerequisites
- Python 3.8 or higher
- CUDA-compatible GPU (recommended for faster training)

### Setup Instructions

1. **Clone the repository:**
```bash
git clone https://github.com/jusway/RL_SuperMario.git
cd RL_SuperMario
```

2. **Install dependencies using uv (recommended):**
```bash
uv sync --python 3.8
pip install -r requirements.txt
```

**Note:** After running `uv sync`, you may need to reinstall requirements.txt dependencies. Also, adjust the CUDA version in pyproject.toml according to your system setup.

3. **Alternative: Manual installation with pip:**
```bash
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu117
```

## 🚀 Usage

### Training
To start training the model:
```bash
python train.py
```

The training process includes:
- 40 million total timesteps
- Frame skipping (4 frames per action)
- Grayscale and resize observations to 84x84
- Stack 4 frames to provide temporal information
- Save best models based on training rewards
- Log progress to TensorBoard

### Testing/Playing
To test a trained model:
```bash
python test_model.py
```

This will load the best saved model and run it in the game environment, displaying gameplay in real-time.

### Monitoring Training Progress
You can monitor training progress using TensorBoard:
```bash
tensorboard --logdir tensorboard_log
```

## 🏗️ Architecture

### Project Structure
```
RL_SuperMario/
├── main.py                 # Entry point (basic script)
├── train.py               # Training script with PPO implementation
├── test_model.py          # Testing script for trained models
├── util_class.py          # Custom classes and wrappers
├── pyproject.toml         # Project configuration and dependencies
├── requirements.txt       # Python dependencies
├── tensorboard_log/       # Training logs for TensorBoard
├── monitor_log/           # Model checkpoints and monitoring data
└── test/                  # Test scripts
```

### Key Components

#### train.py
- Implements PPO training loop
- Sets up the Mario environment with preprocessing
- Configures hyperparameters
- Implements callbacks for saving best models
- Handles environment preprocessing (frame skipping, grayscaling, resizing)

#### util_class.py
- `SaveOnBestTrainingRewardCallback`: Saves best model based on training rewards
- `SkipFrame`: Skips frames to improve computational efficiency
- `RewardWrapper`: Custom reward shaping for better learning

#### test_model.py
- Loads and runs trained models
- Displays real-time gameplay

### Environment Preprocessing
1. **Frame Skipping**: Reduces computational load by processing every 4th frame
2. **Grayscale Conversion**: Reduces input dimensionality
3. **Resizing**: Normalizes input to 84x84 pixels
4. **Frame Stacking**: Combines 4 consecutive frames for temporal information

## 📊 Training Details

### Algorithm: PPO (Proximal Policy Optimization)
- **Policy**: CNN-based (CnnPolicy)
- **Total Timesteps**: 40 million
- **Learning Rate**: 3e-4
- **Batch Size**: 8192
- **Gamma (Discount Factor)**: 0.95
- **GAE Lambda**: 0.95
- **Entropy Coefficient**: 0.1 (encourages exploration)
- **N Epochs**: 10 (training epochs per update)
- **Clip Range**: 0.1
- **Max Gradient Norm**: 0.8 (for gradient clipping)

### Environment Configuration
- **Action Space**: Simple movement (limited actions for easier learning)
- **Observation Space**: 84x84 grayscale images stacked 4 frames
- **Reward Shaping**: Custom rewards for coins, flags, progress, and penalties for death

## 📈 Results

The trained model learns to:
- Navigate through levels successfully
- Jump over obstacles and enemies
- Collect coins and items
- Reach the flag pole consistently
- Avoid getting killed by enemies or falling into pits

Training typically takes several hours to days depending on hardware, with visible improvements over time.

## 🛠️ Troubleshooting

### Common Issues

1. **Dependency Installation Problems**:
   - Make sure you have the correct Python version (3.8+)
   - Update pip: `pip install --upgrade pip`
   - For CUDA issues, check your GPU compatibility and install the correct PyTorch version

2. **Memory Issues**:
   - Reduce the batch size in train.py if running out of memory
   - Use fewer parallel environments (reduce num_envs)

3. **Performance Issues**:
   - Ensure CUDA is properly installed and PyTorch is using GPU
   - Close other GPU-intensive applications

4. **Environment Errors**:
   - If you encounter issues with gym-super-mario-bros, try reinstalling it
   - Make sure you have the required system libraries for OpenCV

### Video Tutorial
For detailed installation and setup instructions, check out the video tutorial series:
[强化学习训练超级马里奥（stablebaseline3框架）](https://www.bilibili.com/video/BV1CERYY3EjA/?p=2&share_source=copy_web&vd_source=dbb60edcfbcee053b3e3e7aa16ec24be)

## 🤝 Contributing

Contributions are welcome! Here are some ways you can contribute:
- Report bugs and issues
- Suggest new features
- Improve documentation
- Add new environment configurations
- Optimize training algorithms

To contribute:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📚 Learning Resources

### Prerequisites Knowledge
![Prerequisites](https://github.com/jusway/RL_SuperMario/blob/main/readme_file/%E8%AF%BE%E7%A8%8B%E5%89%8D%E7%BD%AE%E7%9F%A5%E8%AF%86.png?raw=true)

### Video Series
![Video List](https://github.com/jusway/RL_SuperMario/blob/main/readme_file/%E8%A7%86%E9%A2%91%E9%80%89%E9%9B%86.png?raw=true)

## 📄 License

This project is available for educational purposes. See the original repository for specific licensing information.

## 🙏 Acknowledgments

Special thanks to the creators of:
- Stable Baselines3 for the reinforcement learning framework
- gym-super-mario-bros for the game environment
- The reinforcement learning community for their resources and tutorials

## 📞 Contact

For questions or support, please open an issue in the repository or refer to the video tutorial series for additional guidance.