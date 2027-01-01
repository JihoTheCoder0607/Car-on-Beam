from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from environment.beam_env import CarOnBeamEnv

env = CarOnBeamEnv()
eval_env = Monitor(CarOnBeamEnv())

eval_callback = EvalCallback(
    eval_env,
    best_model_save_path="logs/best_model/",
    log_path="logs/",
    eval_freq=10000,
    n_eval_episodes=50,
    deterministic=True,
    render=False
)

model = PPO(
    policy="MlpPolicy",
    env=env,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    gamma=0.99,
    verbose=1
)

model.learn(total_timesteps=15000000, callback=eval_callback)
env.close()

best_model = PPO.load("logs/best_model/best_model")

obs, info = eval_env.reset()
for _ in range(500):
    action, _states = best_model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = eval_env.step(action)
    if terminated or truncated:
        obs, info = eval_env.reset()

eval_env.close()