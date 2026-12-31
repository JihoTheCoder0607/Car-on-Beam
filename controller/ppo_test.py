import numpy as np
from stable_baselines3 import PPO
from environment.beam_env import CarOnBeamEnv

controller = PPO.load("logs/best_model/best_model")
env = CarOnBeamEnv()

final_errors = []

for i in range(100):
  obs, info = env.reset()

  for _ in range(4000):
    action, _states = controller.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
      if terminated:
        print(f"{env.target:.3f}: Terminated")
      break

  final_errors.append(abs(env.target - obs[0]))

print(np.mean(final_errors))
