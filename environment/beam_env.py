import gymnasium as gym
from gymnasium import spaces
import numpy as np

from physics.engine import PhysicsEngine
import constants


class CarOnBeamEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32
        )
        self.target = 0.2
        self.physics_engine = None
        self.elapsed_steps = 0
        self.max_episode_steps = 4000
        self.prev_action = 0.0

    def _get_obs(self, position, velocity, angle):
        error = self.target - position
        return np.array([
            position,
            velocity,
            angle / constants.max_angle,
            error
        ], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if options is not None:
            self.target = options.get("target", self.np_random.uniform(-0.4, 0.4))
            position = options.get("position", self.np_random.uniform(-0.3, 0.3))
            velocity = options.get("velocity", self.np_random.uniform(-0.2, 0.2))
            angle = options.get("angle", self.np_random.uniform(-5, 5))
        else:
            self.target = self.np_random.uniform(-0.4, 0.4)
            position = self.np_random.uniform(-0.3, 0.3)
            velocity = self.np_random.uniform(-0.2, 0.2)
            angle = self.np_random.uniform(-5, 5)

        self.physics_engine = PhysicsEngine(position, velocity, angle)
        self.elapsed_steps = 0

        self.prev_action = angle / constants.max_angle

        observation = self._get_obs(position, velocity, angle)
        return observation, {}

    def step(self, action):
        action_val = float(np.clip(action[0], -1.0, 1.0))
        requested_angle = action_val * constants.max_angle

        position, velocity, angle, terminated = self.physics_engine.step(requested_angle)
        self.elapsed_steps += 1

        error = self.target - position
        observation = self._get_obs(position, velocity, angle)

        action_diff = action_val - self.prev_action
        self.prev_action = action_val

        reward = -(2 * error ** 2 + 0.5 * velocity ** 2 + 0.01 * action_diff ** 2)

        reward += 0.5 * np.exp(-5 * abs(error))

        precision_bonus = 2.0 * np.exp(-((error / 0.005) ** 2)) * np.exp(-((velocity / 0.02) ** 2))
        reward += precision_bonus

        mid_bonus = 2.0 * np.exp(-((error / 0.01) ** 2)) * np.exp(-((velocity / 0.05) ** 2))
        reward += mid_bonus

        if terminated:
            reward -= 100

        truncated = self.elapsed_steps >= self.max_episode_steps
        info = {
            "position": position,
            "velocity": velocity,
            "angle": angle,
            "error": error
        }

        return observation, float(reward), terminated, truncated, info