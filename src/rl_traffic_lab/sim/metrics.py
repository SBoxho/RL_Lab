"""Traffic performance metrics, collected per second and summarised per episode.

Waiting time is the number of seconds a vehicle spent halted (speed below
``halt_speed``) before the stop line, plus any time spent in the entry backlog.
Vehicles still in the system at the end of an episode are *included* with the
wait accumulated so far. Otherwise a starved approach would simply disappear
from the statistics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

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
    mean_queue: float  # vehicles queued (all approaches), averaged over time
    max_queue: int
    mean_queue_ns: float
    mean_queue_ew: float
    starvation: int  # longest red seen by an approach with a non-empty queue (s)
    switches: int
    switches_per_hour: float
    ignored_switch_requests: int
    blocked_arrivals: int
    total_reward: float

    def as_dict(self) -> dict:
        return asdict(self)


class MetricsTracker:
    """Accumulates per-second statistics during an episode."""

    __slots__ = (
        "_max_queue",
        "_queue_sum",
        "_queue_sum_by",
        "_red_streak",
        "_starvation",
        "_ticks",
    )

    def __init__(self) -> None:
        self._ticks = 0
        self._queue_sum = 0
        self._queue_sum_by = [0, 0, 0, 0]
        self._max_queue = 0
        self._red_streak = [0, 0, 0, 0]
        self._starvation = 0

    def record(self, stats: TickStats) -> None:
        self._ticks += 1
        total = 0
        for a in range(4):
            q = stats.queues[a]
            total += q
            self._queue_sum_by[a] += q
            if stats.lights[a] is not Light.GREEN and q > 0:
                self._red_streak[a] += 1
                if self._red_streak[a] > self._starvation:
                    self._starvation = self._red_streak[a]
            else:
                self._red_streak[a] = 0
        self._queue_sum += total
        if total > self._max_queue:
            self._max_queue = total

    def summary(
        self, sim: Intersection, *, ignored_requests: int, total_reward: float
    ) -> EpisodeMetrics:
        waits = [cv.wait for cv in sim.completed]
        waits += [veh.wait for veh in sim.vehicles()]
        waits += [float(sim.t - arrival) for backlog in sim.backlog for arrival in backlog]
        w = np.asarray(waits, dtype=float) if waits else np.zeros(1)
        ticks = max(self._ticks, 1)
        hours = max(sim.t, 1) / 3600.0
        return EpisodeMetrics(
            duration=sim.t,
            vehicles_arrived=sim.n_arrived,
            throughput=sim.n_departed,
            vehicles_completed=sim.n_exited,
            vehicles_in_system=sim.in_system(),
            mean_wait=float(w.mean()),
            median_wait=float(np.median(w)),
            p95_wait=float(np.percentile(w, 95)),
            max_wait=float(w.max()),
            mean_queue=self._queue_sum / ticks,
            max_queue=self._max_queue,
            mean_queue_ns=(self._queue_sum_by[0] + self._queue_sum_by[1]) / ticks,
            mean_queue_ew=(self._queue_sum_by[2] + self._queue_sum_by[3]) / ticks,
            starvation=self._starvation,
            switches=sim.signal.switches,
            switches_per_hour=sim.signal.switches / hours,
            ignored_switch_requests=ignored_requests,
            blocked_arrivals=sim.n_blocked,
            total_reward=float(total_reward),
        )
