import gymnasium as gym
from stable_baselines3 import PPO
from wrappers import TimePenaltyWrapper

env = TimePenaltyWrapper(gym.make("LunarLander-v3"), penalty=0.02)

model = PPO("MlpPolicy", env, verbose=1, device="cpu")
model.learn(total_timesteps=1_000_000)
model.save("ppo_time_penalty")

env.close()
print("Training done. Model saved as ppo_time_penalty.zip")
