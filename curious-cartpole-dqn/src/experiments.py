"""Member 7: experiment configurations and comparison helpers."""

DEFAULT_EXPERIMENTS = [
    {"name": "lr_1e-2", "learning_rate": 1e-2, "hidden_dim": 128, "capacity": 10_000},
    {"name": "lr_1e-3", "learning_rate": 1e-3, "hidden_dim": 128, "capacity": 10_000},
    {"name": "lr_1e-4", "learning_rate": 1e-4, "hidden_dim": 128, "capacity": 10_000},
    {"name": "hidden_64", "learning_rate": 1e-3, "hidden_dim": 64, "capacity": 10_000},
    {"name": "hidden_256", "learning_rate": 1e-3, "hidden_dim": 256, "capacity": 10_000},
    {"name": "buffer_1000", "learning_rate": 1e-3, "hidden_dim": 128, "capacity": 1_000},
    {"name": "buffer_50000", "learning_rate": 1e-3, "hidden_dim": 128, "capacity": 50_000},
]

def run_experiments(configurations=None, episodes=500, seed=42):
    """Run configurations and return raw results; record actual output, don't fabricate."""
    from .train import train_dqn
    from .model_io import save_model

    results = []
    for index, config in enumerate(configurations or DEFAULT_EXPERIMENTS):
        print(f"Running experiment: {config['name']}")
        output = train_dqn(
            episodes=episodes,
            capacity=config["capacity"],
            learning_rate=config["learning_rate"],
            hidden_dim=config["hidden_dim"],
            seed=seed + index,
        )
        results.append({
            "name": config["name"],
            "config": config,
            "mean_last_20": sum(output["rewards"][-20:]) / min(20, len(output["rewards"])),
            "rewards": output["rewards"],
            "losses": output["losses"],
        })
    return results
