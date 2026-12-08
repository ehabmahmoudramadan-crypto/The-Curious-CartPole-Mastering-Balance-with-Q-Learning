"""Member 3: epsilon-greedy action selection."""
import random
import torch

class DQNAgent:
    def __init__(self, q_network, action_size, device="cpu"):
        self.q_network = q_network
        self.action_size = action_size
        self.device = torch.device(device)

    def select_action(self, state, epsilon=0.0):
        if random.random() < epsilon:
            return random.randrange(self.action_size)
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_network(state_tensor)
        return int(q_values.argmax(dim=1).item())
