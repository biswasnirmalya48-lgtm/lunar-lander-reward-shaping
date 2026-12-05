import sys
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

name = sys.argv[1]
env = gym.make("LunarLander-v3")  # plain environment, no custom reward
model = PPO.load(name)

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

print("Model:", name)
print("Scores:", np.round(scores, 1))
print(f"Average: {np.mean(scores):.1f}  (std {np.std(scores):.1f})")
env.close()
