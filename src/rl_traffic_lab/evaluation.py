"""Fair, greedy evaluation of controllers.

* Exploration is disabled (``explore=False``) and nothing is learned.
* Every controller is evaluated on the *same* list of evaluation seeds, drawn
  from a stream (``Stream.EVAL``) that never overlaps the training traffic.
* Results are reported over several episodes, with the standard deviation and a
  95 % confidence interval of the mean (Student-t, since n is small).
"""

from __future__ import annotations

import math

import numpy as np

from rl_traffic_lab.agents.base import Controller
from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.sim.arrivals import Stream, make_rng
from rl_traffic_lab.sim.metrics import EpisodeMetrics
from rl_traffic_lab.sim.network import RoadNetwork

# Two-sided 95 % Student-t critical values t_{0.975, df} for df = 1..30.
_T95 = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)  # fmt: skip


def t_critical_95(n: int) -> float:
    """Critical value for a 95 % CI of a mean estimated from ``n`` samples."""
    if n < 2:
        return 0.0
    df = n - 1
    if df <= len(_T95):
        return _T95[df - 1]
    z = 1.959964  # Cornish-Fisher expansion around the normal quantile (error < 1e-4 here)
    return z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)


def ci95(std: float, n: int) -> float:
    """Half-width of the 95 % confidence interval of a mean (0 when n < 2)."""
    return t_critical_95(n) * std / math.sqrt(n) if n > 1 else 0.0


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

# Only at junctions with a pedestrian crossing (the first two) or with links (the last one).
# Summaries leave them out elsewhere.
OPTIONAL_METRICS: dict[str, str] = {
    "pedestrian_mean_wait": "lower",
    "pedestrian_max_wait": "lower",
    "second_light_wait": "lower",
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
    "pedestrian_mean_wait": "Pedestrians' mean wait (s)",
    "pedestrian_max_wait": "Pedestrians' max wait (s)",
    "second_light_wait": "Mean wait at the second light (s)",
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
    env = RoadNetwork(cfg)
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
    optional = [key for key in OPTIONAL_METRICS if results and getattr(results[0], key) is not None]
    for key in (*COMPARISON_METRICS, *optional):
        values = np.array([getattr(m, key) for m in results], dtype=float)
        std = float(values.std(ddof=1)) if n > 1 else 0.0
        out[key] = {
            "mean": float(values.mean()),
            "std": std,
            "ci95": ci95(std, n),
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
