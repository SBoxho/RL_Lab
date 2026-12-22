"""Reward functions. The reward is computed for every simulated second.

The environment returns the list of per-second rewards between two decisions,
and the agent discounts them (see ``agents/q_learning.py``).

Notation:
    q      total number of queued vehicles (all lanes), plus w_p times the pedestrians waiting
           to cross, where there is a crossing
    d      vehicles that crossed the stop line during this second
    w_max  longest time any vehicle still before the stop line has spent halted (s).
           A car that is rolling again keeps its accumulated wait until it crosses.
    sw     1 if the signal switched at this decision, else 0

A — congestion   r = −w_q·q/Q_N − c_sw·sw
B — throughput   r =  w_d·d/D_N − c_sw·sw
C — balanced     r =  w_d·d/D_N − w_q·q/Q_N − w_f·min(w_max/W_N, 2) − c_sw·sw

Known limitations, which the lab sets out to expose:
* B is almost blind to *who* is waiting. Switching costs yellow and all-red
  seconds in which nobody crosses, so a throughput-maximiser tends to hold
  the busy road green and starve the quiet one.
* A counts vehicles, not their waiting time. A single car waiting 3 minutes
  costs the same as one that just arrived.
* C's fairness term only sees the single worst wait. It is capped at 2 to keep
  Q-values bounded.
"""

from __future__ import annotations

from dataclasses import dataclass

from rl_traffic_lab.config import RewardConfig, RewardKind
from rl_traffic_lab.sim.intersection import TickStats

REWARD_LABELS = {
    RewardKind.CONGESTION: "A — Minimise congestion",
    RewardKind.THROUGHPUT: "B — Maximise throughput",
    RewardKind.BALANCED: "C — Balanced (throughput, queues, fairness)",
}


@dataclass(frozen=True, slots=True)
class RewardBreakdown:
    throughput: float
    queue: float
    fairness: float
    switch: float

    @property
    def total(self) -> float:
        return self.throughput + self.queue + self.fairness + self.switch


class RewardFunction:
    """Callable computing the per-second reward from simulator statistics."""

    def __init__(self, cfg: RewardConfig, *, pedestrians: bool = False) -> None:
        self.cfg = cfg
        self.pedestrians = pedestrians  # only changes the formula shown

    def breakdown(self, stats: TickStats, switched: bool) -> RewardBreakdown:
        c = self.cfg
        kind = c.kind
        throughput = queue = fairness = 0.0
        if kind in (RewardKind.THROUGHPUT, RewardKind.BALANCED):
            throughput = c.w_throughput * stats.departures / c.departure_norm
        if kind in (RewardKind.CONGESTION, RewardKind.BALANCED):
            waiting = stats.queue_total + c.w_pedestrian * sum(stats.waiting)
            queue = -c.w_queue * waiting / c.queue_norm
        if kind is RewardKind.BALANCED:
            fairness = -c.w_fairness * min(stats.max_wait / c.wait_norm, 2.0)
        switch = -c.switch_penalty if switched else 0.0
        return RewardBreakdown(throughput, queue, fairness, switch)

    def __call__(self, stats: TickStats, switched: bool) -> float:
        return self.breakdown(stats, switched).total

    def formula(self) -> str:
        """Human-readable formula with the current weights substituted."""
        c = self.cfg
        sw = f" − {c.switch_penalty:g}·switch" if c.switch_penalty > 0 else ""
        queued = "queued"
        if self.pedestrians:
            queued = f"(queued + {c.w_pedestrian:g} · pedestrians)"
        if c.kind is RewardKind.CONGESTION:
            body = f"r = −{c.w_queue:g} · {queued} / {c.queue_norm:g}"
        elif c.kind is RewardKind.THROUGHPUT:
            body = f"r = {c.w_throughput:g} · departed / {c.departure_norm:g}"
        else:
            body = (
                f"r = {c.w_throughput:g} · departed / {c.departure_norm:g}"
                f" − {c.w_queue:g} · {queued} / {c.queue_norm:g}"
                f" − {c.w_fairness:g} · min(longest_wait / {c.wait_norm:g}, 2)"
            )
        return body + sw + "   (per simulated second)"
