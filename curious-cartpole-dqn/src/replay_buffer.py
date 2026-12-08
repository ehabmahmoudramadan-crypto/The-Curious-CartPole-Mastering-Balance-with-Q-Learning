"""Member 2: Experience Replay Buffer."""
from collections import deque
import random

class ReplayBuffer:
    def __init__(self, capacity):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.memory = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        """Store one transition."""
        self.memory.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        """Return a random batch of transitions."""
        if batch_size > len(self.memory):
            raise ValueError("batch_size exceeds the number of stored transitions")
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)
