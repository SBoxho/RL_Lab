"""Discretisation of observations into a small number of tabular states.

State = (one car-count bin per green phase, current phase, green-age bin)

The count of a phase is the sum over the lanes that it gives green to. At the default
crossroads the phases are North–South and East–West, so with the default bins there are
6 × 6 × 2 × 3 = 216 states. ``AgentConfig.sees`` decides which cars are counted:

* HALTED (default): halted vehicles before the stop line plus the entry backlog;
* ALL_CARS: every vehicle before the stop line, moving or not, plus the entry backlog.

Pedestrians waiting at a crossing count for the phase that lets them cross.

Green age is the time since a switch became allowed (``min_green``).

Limitations (deliberately visible in the UI):
* bins hide exact counts, and summing lanes (N+S) hides an imbalance between them;
* with HALTED, vehicles that are approaching but not yet halted are invisible;
* the arrival rate / time of day is not part of the state, so time-varying
  demand (rush hour) makes the problem non-stationary from the agent's view.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

from rl_traffic_lab.config import AgentConfig, Sight
from rl_traffic_lab.junction import CROSSROADS, Junction
from rl_traffic_lab.sim.env import Observation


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
    bins: tuple[int, ...]  # one per phase
    phase: int
    age_bin: int


class TabularEncoder:
    """Observation → integer in ``range(n_states)`` (mixed-radix packing)."""

    def __init__(self, cfg: AgentConfig, junction: Junction = CROSSROADS) -> None:
        self.junction = junction
        self.n_phases = len(junction.phases)
        self.sees = cfg.sees
        self.count_name = "queue" if cfg.sees is Sight.HALTED else "cars"
        self.queue_edges = tuple(cfg.queue_bins)
        self.age_edges = tuple(cfg.green_age_bins)
        self.n_queue = len(self.queue_edges)
        self.n_age = len(self.age_edges)
        self.n_states = self.n_queue**self.n_phases * self.n_phases * self.n_age
        self.queue_labels = _range_labels(self.queue_edges)
        self.age_labels = _range_labels(self.age_edges, " s")

    def queue_bin(self, n: int) -> int:
        return bisect_right(self.queue_edges, n) - 1

    def age_bin(self, seconds: int) -> int:
        return bisect_right(self.age_edges, seconds) - 1

    def index(self, bins: tuple[int, ...], phase: int, age_bin: int) -> int:
        packed = 0
        for b in bins:
            packed = packed * self.n_queue + b
        return (packed * self.n_phases + phase) * self.n_age + age_bin

    def counts(self, obs: Observation) -> tuple[int, ...]:
        """The cars the agent can see on each lane, then the pedestrians waiting to cross."""
        cars = obs.queues if self.sees is Sight.HALTED else obs.on_road
        return cars + obs.waiting

    def count_bins(self, obs: Observation) -> tuple[int, ...]:
        """One bin per phase for the cars the agent can see."""
        return tuple(self.queue_bin(n) for n in self.junction.per_phase(self.counts(obs)))

    def encode(self, obs: Observation) -> int:
        return self.index(self.count_bins(obs), obs.phase, self.age_bin(obs.green_age))

    def decode(self, state: int) -> StateComponents:
        if not 0 <= state < self.n_states:
            raise ValueError(f"state {state} out of range")
        state, age_bin = divmod(state, self.n_age)
        state, phase = divmod(state, self.n_phases)
        bins = []
        for _ in range(self.n_phases):
            state, b = divmod(state, self.n_queue)
            bins.append(b)
        return StateComponents(tuple(reversed(bins)), phase, age_bin)

    def describe(self, state: int) -> str:
        c = self.decode(state)
        phases = self.junction.phases
        parts = [
            f"{phase.short} {self.count_name if phase.lanes else 'waiting'} {self.queue_labels[b]}"
            for phase, b in zip(phases, c.bins, strict=True)
        ]
        parts += [f"{phases[c.phase].name} green", f"age {self.age_labels[c.age_bin]}"]
        return " · ".join(parts)

    def spec(self) -> dict:
        return {
            "sees": str(self.sees),
            "queue_bins": list(self.queue_edges),
            "green_age_bins": list(self.age_edges),
        }
