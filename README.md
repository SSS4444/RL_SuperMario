# RL Super Mario - Reinforcement Learning for Super Mario Bros

This project implements a reinforcement learning agent to play Super Mario Bros using the Stable Baselines3 framework with the PPO (Proximal Policy Optimization) algorithm. The agent learns to navigate and complete levels in the classic Nintendo game through trial and error, receiving rewards for positive behaviors.

## Table of Contents
- [Project Overview](#project-overview)
- [Architecture](#architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Training](#training)
- [Testing](#testing)
- [Evaluation](#evaluation)
- [Dependencies](#dependencies)
- [Project Structure](#project-structure)
- [Custom Components](#custom-components)
- [Results](#results)

## Project Overview

The RL Super Mario project uses reinforcement learning to train an AI agent that can play Super Mario Bros. The agent learns through interaction with the gym-super-mario-bros environment, receiving rewards for positive behaviors such as:
- Collecting coins
- Reaching the flag
- Advancing in the game
- Avoiding death

Key features include:
- Frame skipping to reduce computational load (4 frames per action)
- Grayscale and resizing of game observations to 84x84 for efficiency
- Frame stacking to give the agent temporal information (4 consecutive frames)
- Custom reward system to encourage desired behaviors
- Multiple environment training with 48 parallel environments
- Checkpoint saving for resuming training and model evaluation

## Architecture

### Core Components
- `train_model.py` - Main training script implementing the PPO training loop
- `test_model.py` - Script for testing/playing with a trained model
- `test_obs.py` - Contains environment setup function with preprocessing steps
- `my_wrapper.py` - Custom wrappers for environment preprocessing
- `my_callback.py` - Custom callbacks for training
- `score.py` - Script for scoring model performance and generating videos

### Training Pipeline
1. Environment preprocessing (frame skipping, grayscaling, resizing)
2. Frame stacking for temporal information
3. Custom reward shaping
4. PPO algorithm training with multiple parallel environments
5. Model checkpointing based on performance

## Installation

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended for training)

### Setup
```bash
# Clone the repository
git clone <repository-url>
cd RL_SuperMario

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

Note: After running `uv sync`, you may need to reinstall requirements.txt dependencies. Also, adjust the CUDA version in pyproject.toml according to your system setup.

## Usage

### Training
To start training the model:
```bash
python train_model.py
```

This will begin the PPO training process with the following parameters:
- Total timesteps: 40 million
- Learning rate: Linear schedule from 2e-4 to 1e-5
- Batch size: 1024
- Gamma (discount factor): 0.95
- Entropy coefficient: 0.1
- Device: CUDA (if available)

Models are saved during training based on performance.

### Testing/Playing
To test a trained model:
```bash
python test_model.py
```

This will load the best saved model and run it in the game environment, showing the gameplay in real-time.

### Evaluation
To evaluate the model across multiple episodes and generate a video:
```bash
python score.py
```

This runs the agent for multiple episodes and records the gameplay as an MP4 video.

## Training Configuration

The training uses PPO with the following key hyperparameters:
- Policy: CnnPolicy (Convolutional Neural Network)
- Learning rate: Linear schedule from 2e-4 to 1e-5
- Entropy coefficient: 0.1 (to encourage exploration)
- GAE lambda: 0.92
- N epochs: 8 (number of training epochs per update)
- Clip range: Linear schedule from 0.25 to 0.1
- Maximum gradient norm: 0.5 (for gradient clipping)
- Value function coefficient: 0.75
- Number of parallel environments: 48
- Frames stacked: 4 consecutive frames to provide temporal information

## Custom Components

### Wrappers
- `MaxAndSkipEnv` - Solves NES flickering issues by taking the max of recent frames
- `CustomRewardWrapper` - Custom reward shaping to encourage desired behaviors
- `SkipFrameWrapper` - Wrapper to skip frames to reduce computational load

### Callbacks
Custom callbacks for training that handle:
- Model checkpointing based on performance
- Logging training metrics
- Early stopping if needed

## Project Structure

```
RL_SuperMario/
├── train_model.py          # Main training script
├── test_model.py           # Testing/playing script
├── test_obs.py             # Environment setup
├── my_wrapper.py           # Custom environment wrappers
├── my_callback.py          # Custom training callbacks
├── score.py                # Model evaluation and video generation
├── main.py                 # Basic placeholder script
├── requirements.txt        # Python dependencies
├── best_model1/            # Directory for storing best models
├── callback_logs1/         # Directory for callback logs
├── mario_logs/             # Directory for training logs
└── readme_file/            # Documentation images and files
```

## Dependencies

- gym-super-mario-bros - Nintendo Super Mario Bros environment for Gym
- stable_baselines3 - Reinforcement learning library
- torch - PyTorch deep learning framework
- OpenCV - For image processing
- nes_py - NES emulator
- numpy - Numerical computing
- matplotlib - For plotting and visualization

## Results

The trained agent learns to:
- Navigate levels efficiently
- Avoid enemies and obstacles
- Collect coins and power-ups
- Reach the flag consistently
- Handle complex platforming challenges

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Thanks to the Stable Baselines3 team for providing the RL framework
- Thanks to the gym-super-mario-bros creators for the environment
- Thanks to the OpenAI team for the original PPO algorithm