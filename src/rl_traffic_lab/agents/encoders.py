"""Discretisation of observations into a small number of tabular states.

State = (North–South count bin, East–West count bin, green axis, green-age bin)

With the defaults this is 6 × 6 × 2 × 3 = 216 states. The count of an axis is the sum of
its two approaches. ``AgentConfig.sees`` decides which cars are counted:

* HALTED (default): halted vehicles before the stop line plus the entry backlog;
* ALL_CARS: every vehicle before the stop line, moving or not, plus the entry backlog.

Green age is the time since a switch became allowed (``min_green``).

Limitations (deliberately visible in the UI):
* bins hide exact counts, and summing N+S hides an imbalance between them;
* with HALTED, vehicles that are approaching but not yet halted are invisible;
* the arrival rate / time of day is not part of the state, so time-varying
  demand (rush hour) makes the problem non-stationary from the agent's view.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

from rl_traffic_lab.config import AgentConfig, Sight
from rl_traffic_lab.sim.env import Observation
from rl_traffic_lab.sim.signal import AXIS_NAMES


def _range_labels(edges: tuple[int, ...], unit: str = "") -> list[str]:
    labels = []
    for i, lo in enumerate(edges):
        if i + 1 < len(edges):
            hi = edges[i + 1] - 1
            labels.append(f"{lo}{unit}" if hi == lo else f"{lo}–{hi}{unit}")
        else:
            labels.append(f"{lo}+{unit}")
    return labels


@dataclass(frozen=True, slots=True)
class StateComponents:
    ns_bin: int
    ew_bin: int
    axis: int
    age_bin: int


class TabularEncoder:
    """Observation → integer in ``range(n_states)`` (mixed-radix packing)."""

    def __init__(self, cfg: AgentConfig) -> None:
        self.sees = cfg.sees
        self.count_name = "queue" if cfg.sees is Sight.HALTED else "cars"
        self.queue_edges = tuple(cfg.queue_bins)
        self.age_edges = tuple(cfg.green_age_bins)
        self.n_queue = len(self.queue_edges)
        self.n_age = len(self.age_edges)
        self.n_states = self.n_queue * self.n_queue * 2 * self.n_age
        self.queue_labels = _range_labels(self.queue_edges)
        self.age_labels = _range_labels(self.age_edges, " s")

    def queue_bin(self, n: int) -> int:
        return bisect_right(self.queue_edges, n) - 1

    def age_bin(self, seconds: int) -> int:
        return bisect_right(self.age_edges, seconds) - 1

    def index(self, ns_bin: int, ew_bin: int, axis: int, age_bin: int) -> int:
        return ((ns_bin * self.n_queue + ew_bin) * 2 + axis) * self.n_age + age_bin

    def counts(self, obs: Observation) -> tuple[int, int, int, int]:
        """The cars the agent can see on each approach (N, S, E, W)."""
        return obs.queues if self.sees is Sight.HALTED else obs.on_road

    def count_bins(self, obs: Observation) -> tuple[int, int]:
        """(North–South bin, East–West bin) of the cars the agent can see."""
        n, s, e, w = self.counts(obs)
        return self.queue_bin(n + s), self.queue_bin(e + w)

    def encode(self, obs: Observation) -> int:
        return self.index(
            *self.count_bins(obs),
            obs.green_axis,
            self.age_bin(obs.green_age),
        )

    def decode(self, state: int) -> StateComponents:
        if not 0 <= state < self.n_states:
            raise ValueError(f"state {state} out of range")
        state, age_bin = divmod(state, self.n_age)
        state, axis = divmod(state, 2)
        ns_bin, ew_bin = divmod(state, self.n_queue)
        return StateComponents(ns_bin, ew_bin, axis, age_bin)

    def describe(self, state: int) -> str:
        c = self.decode(state)
        return (
            f"NS {self.count_name} {self.queue_labels[c.ns_bin]}"
            f" · EW {self.count_name} {self.queue_labels[c.ew_bin]}"
            f" · {AXIS_NAMES[c.axis]} green · age {self.age_labels[c.age_bin]}"
        )

    def spec(self) -> dict:
        return {
            "sees": str(self.sees),
            "queue_bins": list(self.queue_edges),
            "green_age_bins": list(self.age_edges),
        }
