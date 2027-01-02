import numpy as np
from stable_baselines3 import PPO

from controller.pidf import PIDFController
from environment.beam_env import CarOnBeamEnv
from physics.engine import PhysicsEngine

np.random.seed(42)

ppo_model = PPO.load("logs/best_model/best_model")
env = CarOnBeamEnv()

targets = np.random.uniform(-0.4, 0.4, (1000,))
positions = np.random.uniform(-0.3, 0.3, (1000,))
velocities = np.random.uniform(-0.2, 0.2, (1000,))
angles = np.random.uniform(-5, 5, (1000,))

pidf_final_errors = []
ppo_final_errors = []

pidf_terminations = 0
pidf_terminated = False
ppo_terminations = 0
for i in range(1000):
  obs, info = env.reset(options={"target": targets[i], "position": positions[i], "velocity": velocities[i], "angle": angles[i]})
  for _ in range(4000):
    action, _states = ppo_model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
      if terminated:
        print(f"{env.target:.3f}: Terminated (PPO)")
        ppo_terminations += 1
        break
  if not terminated:
    ppo_final_errors.append(abs(env.target - obs[0]))

  engine = PhysicsEngine(positions[i], velocities[i], angles[i])
  pidf_model = PIDFController(targets[i], engine, 210, 15, 80, 0.2)
  pidf_terminated = False

  for _ in range(4000):
    engine.step(pidf_model.control())
    state = engine.get_state()
    if state[-1]:
        print(f"{targets[i]:.3f}: Terminated (PIDF)")
        pidf_terminations+=1
        pidf_terminated = True
        break
  if not pidf_terminated:
    pidf_final_errors.append(abs(targets[i] - state[0]))

print(f"PIDF Avg Final Errors: {np.mean(pidf_final_errors)}")
print(f"PIDF Success Rate: {(1000-pidf_terminations)/1000}")
print(f"PPO Avg Final Errors: {np.mean(ppo_final_errors)}")
print(f"PPO Success Rate: {(1000-ppo_terminations)/1000}")
