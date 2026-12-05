import gymnasium as gym
from stable_baselines3 import PPO

env = gym.make("LunarLander-v3")  # no window, so training is fast

model = PPO("MlpPolicy", env, verbose=1, device="cpu")
model.learn(total_timesteps=1_000_000)
model.save("ppo_lander")

env.close()
print("Training done. Model saved as ppo_lander.zip")
