"""Headless training script for RL Traffic Lab.

Edit the configuration block below and run:

    uv run python train.py

The script trains a tabular Q-learning agent, evaluates it against the
rule-based controllers on identical held-out traffic, and saves everything to
experiments/<timestamp>_<name>_s<seed>/.
Every value maps onto a field of rl_traffic_lab.config (documented there).
"""

# ==========================================
# RL TRAFFIC LAB - CONFIGURATION
# ==========================================

EXPERIMENT_NAME = "baseline-congestion"
RANDOM_SEED = 42

# Reinforcement learning
NUM_EPISODES = 300
AGENT_SEES = "halted"  # "halted" (only standing cars) or "all_cars" (also moving ones)
LEARNING_RATE = 0.2  # α (with the "visits" schedule: the largest α, 0.5 works well)
LEARNING_RATE_SCHEDULE = "constant"  # "constant" or "visits" (shrinks as a state is revisited)
DISCOUNT_FACTOR = 0.95  # γ per simulated second (≈ 0.77 per 5 s decision)
EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_SCHEDULE = "linear"  # "linear" or "exponential"
EPSILON_DECAY_FRACTION = 0.6  # linear: fraction of episodes over which ε decays
EPSILON_DECAY = 0.99  # exponential: ε ← ε · decay after every episode

# Reward: "congestion" (A), "throughput" (B) or "balanced" (C)
REWARD_FUNCTION = "congestion"
REWARD_W_QUEUE = 1.0
REWARD_W_THROUGHPUT = 0.5
REWARD_W_FAIRNESS = 0.5
SWITCH_PENALTY = 0.0

# Traffic: "balanced", "uneven" or "rush_hour"
TRAFFIC_SCENARIO = "balanced"
TRAFFIC_ARRIVAL_RATE = 0.12  # vehicles per second per approach

# Simulation
EPISODE_DURATION = 600  # simulated seconds per episode
MIN_GREEN_DURATION = 10
YELLOW_DURATION = 3
ALL_RED_DURATION = 2
DECISION_INTERVAL = 5

# Evaluation
EVAL_EVERY = 25  # greedy evaluation every N training episodes
EVAL_EPISODES = 20  # held-out episodes for the final comparison

# ==========================================

from rl_traffic_lab.cli import run_training  # noqa: E402
from rl_traffic_lab.config import ExperimentConfig  # noqa: E402


def build_config() -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "name": EXPERIMENT_NAME,
            "traffic": {"scenario": TRAFFIC_SCENARIO, "intensity": TRAFFIC_ARRIVAL_RATE},
            "sim": {
                "episode_duration": EPISODE_DURATION,
                "min_green": MIN_GREEN_DURATION,
                "yellow": YELLOW_DURATION,
                "all_red": ALL_RED_DURATION,
                "decision_interval": DECISION_INTERVAL,
            },
            "reward": {
                "kind": REWARD_FUNCTION,
                "w_queue": REWARD_W_QUEUE,
                "w_throughput": REWARD_W_THROUGHPUT,
                "w_fairness": REWARD_W_FAIRNESS,
                "switch_penalty": SWITCH_PENALTY,
            },
            "agent": {
                "sees": AGENT_SEES,
                "learning_rate": LEARNING_RATE,
                "learning_rate_schedule": LEARNING_RATE_SCHEDULE,
                "discount_factor": DISCOUNT_FACTOR,
                "epsilon_start": EPSILON_START,
                "epsilon_min": EPSILON_MIN,
                "epsilon_schedule": EPSILON_SCHEDULE,
                "epsilon_decay_fraction": EPSILON_DECAY_FRACTION,
                "epsilon_decay": EPSILON_DECAY,
            },
            "train": {
                "num_episodes": NUM_EPISODES,
                "seed": RANDOM_SEED,
                "eval_every": EVAL_EVERY,
                "eval_episodes": EVAL_EPISODES,
            },
        }
    )


if __name__ == "__main__":
    run_training(build_config())
