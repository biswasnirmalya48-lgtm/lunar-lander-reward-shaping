import gymnasium as gym

class TimePenaltyWrapper(gym.Wrapper):
    def __init__(self, env, penalty=0.02):
        super().__init__(env)
        self.penalty = penalty

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        reward = reward - self.penalty
        return obs, reward, terminated, truncated, info


class HoverBonusWrapper(gym.Wrapper):
    def __init__(self, env, bonus=1.0):
        super().__init__(env)
        self.bonus = bonus

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        upright = abs(obs[4]) < 0.2
        slow = abs(obs[2]) < 0.3 and abs(obs[3]) < 0.3
        if upright and slow:
            reward = reward + self.bonus
        return obs, reward, terminated, truncated, info


class ImprovementWrapper(gym.Wrapper):
    def __init__(self, env, scale=10.0, fee=0.02):
        super().__init__(env)
        self.scale = scale
        self.fee = fee
        self.last = 0.0

    def potential(self, obs):
        speed = (obs[2] ** 2 + obs[3] ** 2) ** 0.5
        return -(abs(obs[4]) + speed)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last = self.potential(obs)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        now = self.potential(obs)
        reward = reward + self.scale * (now - self.last) - self.fee
        self.last = now
        return obs, reward, terminated, truncated, info
