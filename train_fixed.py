import gymnasium as gym
from stable_baselines3 import PPO
from wrappers import ImprovementWrapper

env = ImprovementWrapper(gym.make("LunarLander-v3"), scale=10.0, fee=0.02)

model = PPO("MlpPolicy", env, verbose=1, device="cpu")
model.learn(total_timesteps=1_000_000)
model.save("ppo_fixed")

env.close()
print("Training done. Model saved as ppo_fixed.zip")
