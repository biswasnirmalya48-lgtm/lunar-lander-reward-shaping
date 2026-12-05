import gymnasium as gym
from stable_baselines3 import PPO
from wrappers import HoverBonusWrapper

env = HoverBonusWrapper(gym.make("LunarLander-v3"), bonus=1.0)

model = PPO("MlpPolicy", env, verbose=1, device="cpu")
model.learn(total_timesteps=1_000_000)
model.save("ppo_hover")

env.close()
print("Training done. Model saved as ppo_hover.zip")
