import gymnasium as gym
from stable_baselines3 import PPO
from environment.beam_env import CarOnBeamEnv

env = CarOnBeamEnv()
model = PPO(
    policy="MlpPolicy",
    env=env,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    gamma=0.99,
    verbose=1
)

model.learn(total_timesteps=4000000)

model.save("ppo_model")
env.close()

eval_env = CarOnBeamEnv()
model = PPO.load("ppo_model")

obs, info = eval_env.reset()
for _ in range(500):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = eval_env.step(action)
    if terminated or truncated:
        obs, info = eval_env.reset()

eval_env.close()