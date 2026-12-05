import sys
import gymnasium as gym
from stable_baselines3 import PPO

name = sys.argv[1]
env = gym.make("LunarLander-v3", render_mode="human")
model = PPO.load(name)

for episode in range(3):
    obs, info = env.reset()
    total_reward = 0.0
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
    print(f"Episode {episode + 1}: score {total_reward:.1f}")

env.close()
