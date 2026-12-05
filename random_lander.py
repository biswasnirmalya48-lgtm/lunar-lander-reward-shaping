import gymnasium as gym

env = gym.make("LunarLander-v3", render_mode="human")

obs, info = env.reset(seed=42)
print("Observation (8 numbers):", obs)

episode = 1
total_reward = 0.0

for step in range(1000):
    action = env.action_space.sample()  # random action: 0 nothing, 1 left, 2 main, 3 right
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward

    if step % 20 == 0:
        print(f"step {step}: obs={obs.round(2)} reward={reward:.2f}")

    if terminated or truncated:
        print(f"Episode {episode} ended. Total score: {total_reward:.1f}")
        episode += 1
        total_reward = 0.0
        obs, info = env.reset()

env.close()
