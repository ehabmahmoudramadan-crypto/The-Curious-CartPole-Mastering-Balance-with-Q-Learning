"""Member 1: random-action baseline."""
from .environment import make_environment

def run_random_agent(episodes=5, seed=42):
    env = make_environment()
    rewards = []
    for episode in range(episodes):
        observation, info = env.reset(seed=seed + episode)
        terminated = truncated = False
        total_reward = 0.0
        while not (terminated or truncated):
            action = env.action_space.sample()
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
        rewards.append(total_reward)
        print(f"Episode {episode + 1}: reward={total_reward:.1f}")
    env.close()
    return rewards

if __name__ == "__main__":
    run_random_agent()
