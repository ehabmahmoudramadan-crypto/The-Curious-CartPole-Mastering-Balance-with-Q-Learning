"""Member 5: evaluate a trained agent without exploration."""
from .environment import make_environment

def validate(agent, episodes=5, seed=10_000):
    env = make_environment()
    rewards = []
    for episode in range(episodes):
        state, info = env.reset(seed=seed + episode)
        terminated = truncated = False
        total_reward = 0.0
        while not (terminated or truncated):
            action = agent.select_action(state, epsilon=0.0)
            state, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
        rewards.append(total_reward)
    env.close()
    return rewards
