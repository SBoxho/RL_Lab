"""Reproducible vehicle arrival schedules.

Arrivals for a whole episode are drawn up front from a dedicated random
generator. The traffic in an episode therefore depends only on the
configuration and the seed, never on what the controller does. That is what
makes comparisons between controllers fair.
"""

from __future__ import annotations

from enum import IntEnum

import numpy as np

from rl_traffic_lab.config import Scenario, TrafficConfig
from rl_traffic_lab.junction import Junction


class Stream(IntEnum):
    """Independent random streams derived from one master seed."""

    TRAIN = 0  # traffic of training episode i
    EVAL = 1  # traffic of evaluation episode j (never overlaps training)
    EXPLORATION = 2  # the agent's ε-greedy coin flips
    LIVE = 3  # traffic of episodes played in the live view


def make_rng(seed: int, stream: Stream, index: int = 0) -> np.random.Generator:
    """A generator for ``(seed, stream, index)``, statistically independent of all others."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, int(stream), index])))


def arrival_rates(traffic: TrafficConfig, duration: int, junction: Junction) -> np.ndarray:
    """Expected arrivals per second, shape (duration, lanes + crossings).

    The columns are the lanes (cars), then the crossings (pedestrians)."""
    base = traffic.intensity
    share = np.array([lane.share for lane in junction.lanes])
    main = np.array([lane.main for lane in junction.lanes])
    rates = np.full((duration, len(junction.lanes)), base, dtype=float)
    if traffic.scenario is Scenario.UNEVEN:
        r = traffic.uneven_ratio
        # All arms together get as much traffic as in the balanced case. A road without side
        # arms keeps the balanced rate.
        n_main = len({lane.start for lane in junction.lanes if lane.main})
        n_side = len({lane.start for lane in junction.lanes if not lane.main})
        if n_side:
            side = base * (n_main + n_side) / (n_main * r + n_side)
            rates[:, main] = side * r
            rates[:, ~main] = side
    elif traffic.scenario is Scenario.RUSH_HOUR:
        t = np.arange(duration, dtype=float)
        centre, width = duration / 2.0, traffic.rush_peak_width * duration
        peak = np.exp(-0.5 * ((t - centre) / width) ** 2)
        rates[:, main] = base * (1.0 + (traffic.rush_peak_multiplier - 1.0) * peak)[:, None]
    elif traffic.scenario is Scenario.DRAWN:
        t = np.linspace(0.0, 1.0, duration)
        for lanes, curve in ((main, traffic.main_curve), (~main, traffic.side_curve)):
            level = np.interp(t, np.linspace(0.0, 1.0, len(curve)), curve)
            rates[:, lanes] = base * level[:, None]
    rates = np.clip(rates * share, 0.0, 1.0)
    if junction.crossings:
        walkers = np.full((duration, len(junction.crossings)), traffic.pedestrian_rate)
        rates = np.hstack([rates, walkers])
    return rates


def generate_arrivals(
    traffic: TrafficConfig, duration: int, rng: np.random.Generator, junction: Junction
) -> np.ndarray:
    """Bernoulli arrivals (0 or 1 per second), shape (duration, lanes + crossings)."""
    rates = arrival_rates(traffic, duration, junction)
    return (rng.random(rates.shape) < rates).astype(np.int8)
