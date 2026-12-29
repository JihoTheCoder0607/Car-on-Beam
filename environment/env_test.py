from gymnasium.utils.env_checker import check_env

from environment.beam_env import CarOnBeamEnv

env = CarOnBeamEnv()

check_env(env, skip_render_check=True)

print("Environment validation passed!")

observation, info = env.reset(seed=42)

print("Initial observation: ", observation)

for i in range(100):
    action = env.action_space.sample()

    observation, reward, terminated, truncated, info = env.step(action)

    print(observation, reward)

    if terminated or truncated:
        print("Episode ended")
        break

env.close()