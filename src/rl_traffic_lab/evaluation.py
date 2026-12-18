"""Fair, greedy evaluation of controllers.

* Exploration is disabled (``explore=False``) and nothing is learned.
* Every controller is evaluated on the *same* list of evaluation seeds, drawn
  from a stream (``Stream.EVAL``) that never overlaps the training traffic.
* Results are reported over several episodes, with the standard deviation and a
  95 % confidence interval of the mean (normal approximation).
"""

from __future__ import annotations

import math

import numpy as np

from rl_traffic_lab.agents.base import Controller
from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.sim.arrivals import Stream, make_rng
from rl_traffic_lab.sim.env import TrafficEnv
from rl_traffic_lab.sim.metrics import EpisodeMetrics

# Metrics shown in comparisons. "lower" means lower is better.
COMPARISON_METRICS: dict[str, str] = {
    "mean_wait": "lower",
    "median_wait": "lower",
    "p95_wait": "lower",
    "max_wait": "lower",
    "throughput": "higher",
    "mean_queue": "lower",
    "max_queue": "lower",
    "starvation": "lower",
    "switches_per_hour": "lower",
    "total_reward": "higher",
}

METRIC_LABELS: dict[str, str] = {
    "mean_wait": "Mean wait (s)",
    "median_wait": "Median wait (s)",
    "p95_wait": "95th pct wait (s)",
    "max_wait": "Max wait (s)",
    "throughput": "Throughput (veh)",
    "mean_queue": "Mean queue (veh)",
    "max_queue": "Max queue (veh)",
    "starvation": "Longest red with queue (s)",
    "switches_per_hour": "Switches / hour",
    "total_reward": "Episode reward",
}


def evaluate(
    controller: Controller,
    cfg: ExperimentConfig,
    episodes: int,
    *,
    seed: int | None = None,
) -> list[EpisodeMetrics]:
    """Run ``episodes`` greedy evaluation episodes on evaluation seeds 0..episodes-1."""
    # Imported here to avoid a circular import (training imports evaluation).
    from rl_traffic_lab.training import run_episode

    base = cfg.train.seed if seed is None else seed
    env = TrafficEnv(cfg)
    results = []
    for j in range(episodes):
        out = run_episode(
            env, controller, make_rng(base, Stream.EVAL, j), learn=False, explore=False, episode=j
        )
        results.append(out.metrics)
    return results


def summarize(results: list[EpisodeMetrics]) -> dict[str, dict[str, float]]:
    """Mean, std, 95 % CI half-width, min and max for each comparison metric."""
    out: dict[str, dict[str, float]] = {}
    n = len(results)
    for key in COMPARISON_METRICS:
        values = np.array([getattr(m, key) for m in results], dtype=float)
        std = float(values.std(ddof=1)) if n > 1 else 0.0
        out[key] = {
            "mean": float(values.mean()),
            "std": std,
            "ci95": 1.96 * std / math.sqrt(n) if n > 1 else 0.0,
            "min": float(values.min()),
            "max": float(values.max()),
            "n": n,
        }
    return out


def compare(
    controllers: dict[str, Controller], cfg: ExperimentConfig, episodes: int | None = None
) -> list[dict]:
    """Evaluate several controllers on identical traffic. Returns one row per episode."""
    episodes = episodes or cfg.train.eval_episodes
    rows = []
    for name, controller in controllers.items():
        for j, metrics in enumerate(evaluate(controller, cfg, episodes)):
            rows.append({"controller": name, "eval_episode": j, **metrics.as_dict()})
    return rows
