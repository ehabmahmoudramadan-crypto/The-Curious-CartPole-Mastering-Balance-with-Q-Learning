"""Member 4: one DQN optimization step."""
import torch
import torch.nn.functional as F

def train_batch(policy_net, target_net, optimizer, batch, gamma=0.99, device="cpu"):
    """Compute the Bellman target and update policy_net using one sampled batch.

    batch: sequence of (state, action, reward, next_state, done) transitions.
    Returns the scalar loss.
    """
    states, actions, rewards, next_states, dones = zip(*batch)
    states = torch.as_tensor(states, dtype=torch.float32, device=device)
    actions = torch.as_tensor(actions, dtype=torch.int64, device=device).unsqueeze(1)
    rewards = torch.as_tensor(rewards, dtype=torch.float32, device=device)
    next_states = torch.as_tensor(next_states, dtype=torch.float32, device=device)
    dones = torch.as_tensor(dones, dtype=torch.float32, device=device)

    current_q = policy_net(states).gather(1, actions).squeeze(1)
    with torch.no_grad():
        next_q = target_net(next_states).max(dim=1).values
        targets = rewards + gamma * next_q * (1.0 - dones)

    loss = F.smooth_l1_loss(current_q, targets)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=10.0)
    optimizer.step()
    return float(loss.item())
