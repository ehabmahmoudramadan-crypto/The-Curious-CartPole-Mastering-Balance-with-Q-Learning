"""Member 6: plots for rewards, moving average, validation, and loss."""
import numpy as np
import matplotlib.pyplot as plt

def plot_training_rewards(rewards, window=50):
    rewards = np.asarray(rewards, dtype=float)
    plt.figure(figsize=(10, 5))
    plt.plot(rewards, alpha=0.45, label="Episode reward")
    if len(rewards) >= window:
        moving = np.convolve(rewards, np.ones(window) / window, mode="valid")
        plt.plot(np.arange(window - 1, len(rewards)), moving, label=f"{window}-episode moving average")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("DQN Training Rewards")
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_losses(losses):
    plt.figure(figsize=(10, 5))
    plt.plot(losses)
    plt.xlabel("Optimization step")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.tight_layout()
    plt.show()

def plot_validation(validation_rewards):
    plt.figure(figsize=(8, 5))
    plt.plot(validation_rewards, marker="o")
    plt.xlabel("Validation checkpoint")
    plt.ylabel("Mean reward")
    plt.title("Validation Performance")
    plt.tight_layout()
    plt.show()
