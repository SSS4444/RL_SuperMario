# RL Super Mario Project Context

## Project Overview
This is a reinforcement learning project for training an AI agent to play Super Mario Bros using the Stable Baselines3 framework. The project uses PPO (Proximal Policy Optimization) algorithm to train an agent that can navigate and complete levels in the classic Nintendo game.

The project is based on the gym-super-mario-bros environment which provides a Gym-compatible interface for the Nintendo Entertainment System (NES) Super Mario Bros game. The agent learns through trial and error, receiving rewards for positive behaviors like collecting coins, reaching the flag, and advancing in the game.

## Architecture and Components

### Core Files
- `train_model.py` - Main training script that implements the PPO training loop with environment preprocessing and callbacks for saving the best model
- `test_model.py` - Script for testing/playing with a trained model
- `test_obs.py` - Contains environment setup function with preprocessing steps
- `my_wrapper.py` - Contains custom wrappers including:
  - `MaxAndSkipEnv` - Solves NES flickering issues by taking the max of recent frames
  - `CustomRewardWrapper` - Custom reward shaping to encourage desired behaviors
  - `SkipFrameWrapper` - Wrapper to skip frames to reduce computational load
- `my_callback.py` - Contains custom callbacks for training
- `score.py` - Script for scoring the model performance across multiple episodes and generating videos
- `main.py` - Basic placeholder script
- `requirements.txt` - Python dependencies

### Key Features
- Frame skipping to reduce computational load (4 frames per action)
- Grayscale and resizing of game observations to 84x84 for efficiency
- Frame stacking to give the agent temporal information (4 consecutive frames)
- Custom reward system to encourage coin collection, flag reaching, and avoiding death
- Multiple environment training with 48 parallel environments
- Checkpoint saving for resuming training and model evaluation
- Anti-stuck mechanism to prevent the agent from remaining idle

## Dependencies and Setup
The project requires Python 3.8+ and uses PyTorch backend with CUDA support. Key dependencies include:
- gym-super-mario-bros - Nintendo Super Mario Bros environment for Gym
- stable_baselines3 - Reinforcement learning library
- torch - PyTorch deep learning framework
- OpenCV - For image processing
- nes_py - NES emulator

## Building and Running

### Installation
```bash
uv sync --python 3.8
pip install -r requirements.txt
```

Note: After running `uv sync`, you may need to reinstall requirements.txt dependencies. Also, adjust the CUDA version in pyproject.toml according to your system setup.

### Training
Run the training script:
```bash
python train_model.py
```

This will start the PPO training process with the following parameters:
- Total timesteps: 40 million
- Learning rate: Linear schedule from 2e-4 to 1e-5
- Batch size: 1024
- Gamma (discount factor): 0.95
- Entropy coefficient: 0.1
- Device: CUDA

Models are saved during training based on performance.

### Testing/Playing
To test a trained model:
```bash
python test_model.py
```

This will load the best saved model and run it in the game environment, showing the gameplay in real-time.

### Scoring and Evaluation
To evaluate the model across multiple episodes and generate a video:
```bash
python score.py
```

This runs the agent for multiple episodes and records the gameplay as an MP4 video.

## Development Conventions
- The project uses the Stable Baselines3 framework for reinforcement learning algorithms
- Environment preprocessing includes frame skipping, grayscaling, resizing, and frame stacking
- Custom reward shaping is implemented to guide learning toward desired behaviors
- Multiple parallel environments are used to accelerate training
- Models are saved periodically based on performance metrics
- Training parameters are configured in the `train_model.py` file

## Project Structure
- `./` - Main project files (train_model.py, test_model.py, my_wrapper.py, etc.)
- `./best_model1/` - Directory for storing best models
- `./callback_logs1/` - Directory for callback logs
- `./mario_logs/` - Directory for training logs
- `./readme_file/` - Documentation images and files referenced in README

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