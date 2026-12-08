# The Curious CartPole — Mastering Balance with Q-Learning

A team project implementing a Deep Q-Network (DQN) agent for Gymnasium's `CartPole-v1`.

## Team workflow

The project is divided into seven member-owned modules. Each member should implement and document their assigned part, then the team integrates the modules into the final notebook and report.

| Member | Responsibility | Main files |
|---|---|---|
| 1 | Introduction, environment, random baseline | `src/environment.py`, `src/random_agent.py` |
| 2 | Experience replay | `src/replay_buffer.py` |
| 3 | DQN architecture and action selection | `src/dqn.py`, `src/agent.py` |
| 4 | Bellman target and batch update | `src/trainer.py` |
| 5 | Full training and validation | `src/train.py`, `src/validation.py` |
| 6 | Visualization and model saving/loading | `src/visualization.py`, `src/model_io.py` |
| 7 | Experiments, cognitive science discussion, report | `src/experiments.py`, `report/` |

## Project structure

```text
curious-cartpole-dqn/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── final_project.ipynb
├── src/
│   ├── __init__.py
│   ├── environment.py
│   ├── random_agent.py
│   ├── replay_buffer.py
│   ├── dqn.py
│   ├── agent.py
│   ├── trainer.py
│   ├── train.py
│   ├── validation.py
│   ├── visualization.py
│   ├── model_io.py
│   └── experiments.py
├── tests/
│   └── test_replay_buffer.py
├── results/
│   └── .gitkeep
├── models/
│   └── .gitkeep
└── report/
    ├── report_template.md
    └── member_contributions.md
```

## Setup (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Run the starter modules

```powershell
python -m src.random_agent
```

The files are starter modules with clear interfaces and TODO markers. Complete each member's implementation before running the full DQN training pipeline.

## Collaboration rules

1. `main` contains the stable version.
2. Create `dev` for integration.
3. Each member creates a feature branch, e.g. `feature/member-2-replay-buffer`.
4. Commit and push only the files assigned to that member.
5. Open a Pull Request into `dev`; another member reviews it.
6. Merge the tested `dev` branch into `main` when the team agrees.

Avoid editing `notebooks/final_project.ipynb` simultaneously. Implement reusable code in `src/` first; one integration owner can update the notebook.

## Important

- Do not commit `.venv/`, secrets, or large model files.
- Generated metrics and plots belong in `results/`.
- Model checkpoints belong in `models/`; the default `.gitignore` excludes model weights.
- Do not invent experiment results. Record actual runs, settings, and random seeds in the report.
