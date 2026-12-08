"""Member 6: save and load model weights."""
import torch
from .dqn import DQN

def save_model(model, path="models/cartpole_dqn.pth"):
    torch.save(model.state_dict(), path)

def load_model(path="models/cartpole_dqn.pth", state_size=4, action_size=2,
               hidden_dim=128, device="cpu"):
    model = DQN(state_size, action_size, hidden_dim).to(device)
    state_dict = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model
