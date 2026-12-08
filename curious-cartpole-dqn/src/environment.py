"""Member 1: CartPole environment setup and helpers."""
import gymnasium as gym

ENV_ID = "CartPole-v1"

def make_environment(render_mode=None):
    """Create and return a CartPole environment."""
    return gym.make(ENV_ID, render_mode=render_mode)

def describe_spaces(env):
    """Return a small description of the state and action spaces."""
    return {
        "observation_space": env.observation_space,
        "action_space": env.action_space,
        "state_size": env.observation_space.shape[0],
        "action_size": env.action_space.n,
    }
