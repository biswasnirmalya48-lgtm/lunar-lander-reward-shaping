import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

env = gym.make("LunarLander-v3")
model = PPO.load("ppo_lander")

scores = []
for episode in range(20):
    obs, info = env.reset()
    total_reward = 0.0
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
    scores.append(total_reward)

print("Scores:", np.round(scores, 1))
print(f"Average: {np.mean(scores):.1f}  (std {np.std(scores):.1f})")
env.close()
