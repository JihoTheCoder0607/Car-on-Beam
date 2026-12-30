import numpy as np
from stable_baselines3 import PPO
from environment.beam_env import CarOnBeamEnv

controller = PPO.load("ppo_model")
env = CarOnBeamEnv()

target_values = np.linspace(-0.5, 0.5, 100)
final_errors = []

for target in target_values:
  obs, info = env.reset(options={"target": target})

  for _ in range(4000):
    action, _states = controller.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
      if terminated:
        print(f"{target:.3f}: Terminated")
      break

  final_errors.append(abs(target - obs[0]))

print(np.mean(final_errors))
