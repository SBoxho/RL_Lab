"""Traffic performance metrics, collected per second and summarised per episode.

Waiting time is the number of seconds a vehicle spent halted (speed below
``halt_speed``) before the stop line, plus any time spent in the entry backlog.
Vehicles still in the system at the end of an episode are *included* with the
wait accumulated so far. Otherwise a starved approach would simply disappear
from the statistics.

A pedestrian's wait runs from arrival at the kerb to stepping onto the crossing. The
pedestrian metrics are None at junctions without a crossing.

Where junctions are linked, network.py combines the metrics of the junctions: a car's wait then
covers its whole trip.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from rl_traffic_lab.junction import Junction
from rl_traffic_lab.sim.intersection import Intersection, TickStats
from rl_traffic_lab.sim.signal import Light


@dataclass(frozen=True, slots=True)
class EpisodeMetrics:
    duration: int
    vehicles_arrived: int
    throughput: int  # vehicles that crossed the stop line
    vehicles_completed: int  # vehicles that left the simulated area
    vehicles_in_system: int
    mean_wait: float
    median_wait: float
    p95_wait: float
    max_wait: float
    mean_queue: float  # vehicles queued (all lanes), averaged over time
    max_queue: int
    mean_queue_by_phase: dict[str, float]  # keyed by the short phase name, e.g. "ns"
    starvation: int  # longest red seen by a lane with a non-empty queue (s)
    switches: int
    switches_per_hour: float
    ignored_switch_requests: int
    blocked_arrivals: int
    total_reward: float
    pedestrians_arrived: int | None = None
    pedestrian_mean_wait: float | None = None
    pedestrian_max_wait: float | None = None
    second_light_wait: float | None = None  # linked junctions: mean wait at the second light

    def as_dict(self) -> dict:
        """Flat: ``mean_queue_by_phase`` becomes ``mean_queue_ns``, ``mean_queue_ew``, …

        Metrics that do not exist at this junction (None) are left out."""
        out = {}
        for key, value in asdict(self).items():
            if key == "mean_queue_by_phase":
                out |= {f"mean_queue_{phase}": q for phase, q in value.items()}
            elif value is not None:
                out[key] = value
        return out


def wait_statistics(waits: list[float]) -> dict[str, float]:
    w = np.asarray(waits, dtype=float) if waits else np.zeros(1)
    return {
        "mean_wait": float(w.mean()),
        "median_wait": float(np.median(w)),
        "p95_wait": float(np.percentile(w, 95)),
        "max_wait": float(w.max()),
    }


class MetricsTracker:
    """Accumulates per-second statistics during an episode."""

    __slots__ = (
        "_junction",
        "_max_queue",
        "_queue_sum",
        "_queue_sum_by",
        "_red_streak",
        "_starvation",
        "_ticks",
    )

    def __init__(self, junction: Junction) -> None:
        self._junction = junction
        self._ticks = 0
        self._queue_sum = 0
        n = len(junction.lanes) + len(junction.crossings)
        self._queue_sum_by = [0] * n  # lanes, then crossings
        self._max_queue = 0
        self._red_streak = [0] * n
        self._starvation = 0

    def record(self, stats: TickStats) -> None:
        self._ticks += 1
        total = 0
        for a, q in enumerate(stats.queues):
            total += q
            self._count(a, q, stats.lights[a])
        n = len(stats.queues)
        for k, q in enumerate(stats.waiting):
            self._count(n + k, q, stats.walk_lights[k])
        self._queue_sum += total
        if total > self._max_queue:
            self._max_queue = total

    def _count(self, a: int, queue: int, light: Light) -> None:
        self._queue_sum_by[a] += queue
        if light is not Light.GREEN and queue > 0:
            self._red_streak[a] += 1
            if self._red_streak[a] > self._starvation:
                self._starvation = self._red_streak[a]
        else:
            self._red_streak[a] = 0

    def summary(
        self, sim: Intersection, *, ignored_requests: int, total_reward: float
    ) -> EpisodeMetrics:
        waits = [cv.wait for cv in sim.completed]
        waits += [veh.wait for veh in sim.vehicles()]
        waits += [float(sim.t - arrival) for backlog in sim.backlog for arrival in backlog]
        ticks = max(self._ticks, 1)
        hours = max(sim.t, 1) / 3600.0
        walkers: dict = {}
        if sim.junction.crossings:
            pw = [float(p.wait) for p in sim.walked]
            pw += [float(sim.t - p.arrival_time) for group in sim.waiting for p in group]
            walkers = {
                "pedestrians_arrived": sim.n_pedestrians,
                "pedestrian_mean_wait": float(np.mean(pw)) if pw else 0.0,
                "pedestrian_max_wait": max(pw, default=0.0),
            }
        return EpisodeMetrics(
            duration=sim.t,
            vehicles_arrived=sim.n_arrived,
            throughput=sim.n_departed,
            vehicles_completed=sim.n_exited,
            vehicles_in_system=sim.in_system(),
            **wait_statistics(waits),
            mean_queue=self._queue_sum / ticks,
            max_queue=self._max_queue,
            mean_queue_by_phase={
                phase.short.lower().replace(" ", "_"): q / ticks
                for phase, q in zip(
                    self._junction.phases,
                    self._junction.per_phase(self._queue_sum_by),
                    strict=True,
                )
            },
            starvation=self._starvation,
            switches=sim.signal.switches,
            switches_per_hour=sim.signal.switches / hours,
            ignored_switch_requests=ignored_requests,
            blocked_arrivals=sim.n_blocked,
            total_reward=float(total_reward),
            **walkers,
        )
