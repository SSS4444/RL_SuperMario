"""
Quick test to verify that the environment creation works correctly
"""
from test_obs import make_env, LEVEL_DISTRIBUTION
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack
import numpy as np

print("Testing environment creation...")

# Test the level distribution
print(f"Total environments: {len(LEVEL_DISTRIBUTION)}")
level_counts = {}
for level in LEVEL_DISTRIBUTION:
    level_counts[level] = level_counts.get(level, 0) + 1

print("Level distribution:")
for level, count in level_counts.items():
    print(f"  {level}: {count}")

# Test creating a single environment
print("\nTesting single environment creation...")
env = make_env()
obs = env.reset()
print(f"Environment created successfully with observation shape: {obs.shape}")
env.close()

# Test creating vectorized environments
print("\nTesting vectorized environment creation...")
vec_env = SubprocVecEnv([make_env for _ in range(24)])  # Test with 24 envs as in training
vec_env = VecFrameStack(vec_env, 4, channels_order='last')

obs = vec_env.reset()
print(f"Vectorized environment created successfully with observation shape: {obs.shape}")
print(f"Expected shape for 24 envs: (24, 4, 84, 84), got: {obs.shape}")

# Test a single step
actions = [vec_env.action_space.sample() for _ in range(24)]
obs, rewards, dones, infos = vec_env.step(actions)
print(f"Vectorized step completed - Shape: {obs.shape}")
print(f"First few rewards: {rewards[:5]}")
vec_env.close()

print("\nEnvironment test completed successfully!")