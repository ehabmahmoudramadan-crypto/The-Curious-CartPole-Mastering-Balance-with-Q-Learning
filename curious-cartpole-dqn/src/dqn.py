"""Member 3: neural network used to estimate action-value Q(s, a)."""
import torch
from torch import nn

class DQN(nn.Module):
    def __init__(self, state_size=4, action_size=2, hidden_dim=128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_size, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_size),
        )

    def forward(self, state):
        return self.network(state)
