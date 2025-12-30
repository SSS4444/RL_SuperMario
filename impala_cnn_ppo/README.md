# IMPALA CNN+PPO Approach

This directory contains the advanced approach using a custom IMPALA CNN extractor with deeper residual architecture.

## Features
- Custom IMPALA CNN with residual blocks
- Reward normalization using VecNormalize
- Enhanced environment preprocessing
- Advanced training parameters for stability

## Files
- `train_model.py` - Main training script with VecNormalize
- `train_impala_model.py` - Alternative training script with IMPALA architecture
- `score_new.py` - Enhanced model evaluation with IMPALA-specific wrappers
- `impala_cnn.py` - Custom IMPALA CNN architecture
- `my_wrapper.py` - Enhanced custom environment wrappers
- `test_obs.py` - Environment setup

## Architecture
The IMPALA CNN uses:
- Three convolutional sequences with residual blocks
- Each sequence contains: 3x3 conv, max pooling, two residual blocks
- Total: ~15 conv layers + 3 FC layers
- Output: 512-dimensional feature vector

## Training
Run `python train_model.py` to start training with reward normalization or `python train_impala_model.py` for the alternative setup.

## Evaluation
Run `python score_new.py` to evaluate an IMPALA-trained model and generate performance videos.