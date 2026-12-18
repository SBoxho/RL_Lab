from __future__ import annotations

import numpy as np
import pytest

from rl_traffic_lab.config import ExperimentConfig, SimConfig
from rl_traffic_lab.sim.intersection import Intersection


@pytest.fixture
def cfg() -> ExperimentConfig:
    return ExperimentConfig()


@pytest.fixture
def sim_cfg() -> SimConfig:
    return SimConfig()


def make_intersection(
    sim_cfg: SimConfig, duration: int = 200, arrivals: dict[tuple[int, int], int] | None = None
) -> Intersection:
    """Intersection with hand-placed arrivals: {(second, approach): count}."""
    arr = np.zeros((duration, 4), dtype=np.int8)
    for (t, a), k in (arrivals or {}).items():
        arr[t, a] = k
    return Intersection(sim_cfg, arr)
