"""Member 5: end-to-end DQN training loop."""
import random
import numpy as np
import torch
from torch.optim import Adam

from .environment import make_environment
from .replay_buffer import ReplayBuffer
from .dqn import DQN
from .agent import DQNAgent
from .trainer import train_batch
from .validation import validate

def train_dqn(
    episodes=500, capacity=10_000, batch_size=64, gamma=0.99,
    learning_rate=1e-3, epsilon_start=1.0, epsilon_end=0.05,
    epsilon_decay=0.995, target_update_episodes=10, hidden_dim=128,
    seed=42, device=None
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    env = make_environment()
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    policy_net = DQN(state_size, action_size, hidden_dim).to(device)
    target_net = DQN(state_size, action_size, hidden_dim).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = Adam(policy_net.parameters(), lr=learning_rate)
    memory = ReplayBuffer(capacity)
    agent = DQNAgent(policy_net, action_size, device)
    epsilon = epsilon_start
    rewards_history, losses_history = [], []

    for episode in range(episodes):
        state, info = env.reset(seed=seed + episode)
        terminated = truncated = False
        episode_reward = 0.0
        while not (terminated or truncated):
            action = agent.select_action(state, epsilon)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            memory.push(state, action, reward, next_state, done)
            state = next_state
            episode_reward += reward

            if len(memory) >= batch_size:
                batch = memory.sample(batch_size)
                losses_history.append(train_batch(
                    policy_net, target_net, optimizer, batch, gamma, device
                ))

        rewards_history.append(episode_reward)
        epsilon = max(epsilon_end, epsilon * epsilon_decay)
        if (episode + 1) % target_update_episodes == 0:
            target_net.load_state_dict(policy_net.state_dict())

        if (episode + 1) % 50 == 0:
            val_rewards = validate(agent, episodes=5, seed=seed + 100_000 + episode)
            print(
                f"Episode {episode + 1}/{episodes} | "
                f"Reward mean (last 50): {np.mean(rewards_history[-50:]):.1f} | "
                f"Validation mean: {np.mean(val_rewards):.1f} | epsilon={epsilon:.3f}"
            )

    env.close()
    return {
        "policy_net": policy_net,
        "target_net": target_net,
        "rewards": rewards_history,
        "losses": losses_history,
        "agent": agent,
    }

if __name__ == "__main__":
    output = train_dqn()
    print("Training finished. Last 20 episode mean:",
          np.mean(output["rewards"][-20:]))
