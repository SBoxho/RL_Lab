"""Decision-level environment (a semi-Markov decision process).

The controller is consulted only at *decision points*, when the current green
has lasted at least ``min_green`` and then every ``decision_interval`` seconds. If the signal has
a ``max_green``, a KEEP can run into it: the step then also covers the forced switch.
``step(action)`` applies KEEP or SWITCH and runs the simulator, one second at a
time, until the next decision point or the end of the episode.

The interface mirrors Gymnasium (``reset`` → ``(obs, info)``; ``step`` → result
with ``terminated``/``truncated``) without depending on it. Episodes always end
by time-limit *truncation*. There is no true terminal state.

For animation, :meth:`TrafficEnv.step_frames` is a generator that yields once per
simulated second, so the UI can render every second of the *same* dynamics that
training uses.
"""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.junction import Junction
from rl_traffic_lab.rewards import RewardFunction
from rl_traffic_lab.sim.arrivals import generate_arrivals
from rl_traffic_lab.sim.intersection import Intersection, TickStats
from rl_traffic_lab.sim.metrics import EpisodeMetrics, MetricsTracker


class Action(IntEnum):
    KEEP = 0
    SWITCH = 1


ACTION_NAMES = ("KEEP", "SWITCH")


@dataclass(frozen=True, slots=True)
class Observation:
    """Everything a controller may look at. Tabular agents discretise it further.

    ``queues`` only counts halted cars, ``on_road`` also the moving ones. The max-pressure
    baseline uses the latter, the Q-learning agent whichever ``AgentConfig.sees`` selects.
    Both have one value per lane; ``junction.per_phase`` adds them up per green phase.
    """

    junction: Junction

    time: int
    queues: tuple[int, ...]  # halted before the line + entry backlog
    max_waits: tuple[float, ...]
    phase: int  # index of the green phase that is served now, or next during all-red
    phase_elapsed: int
    switch_allowed: bool
    green_age: int  # seconds since a switch became allowed
    on_road: tuple[int, ...]  # all cars before the line + entry backlog
    waiting: tuple[int, ...] = ()  # pedestrians waiting at each crossing
    site: int = 0  # which junction this is, where a layout has several

    def to_array(self) -> np.ndarray:
        """Flat float vector for function approximators (future DQN/PPO)."""
        return np.array(
            [
                *self.queues,
                *self.waiting,
                *self.max_waits,
                float(self.phase),
                float(self.green_age),
                float(self.switch_allowed),
            ],
            dtype=np.float32,
        )


@dataclass(frozen=True, slots=True)
class StepResult:
    obs: Observation
    reward: float  # undiscounted sum of the per-second rewards
    rewards: tuple[float, ...]  # one reward per simulated second since the decision
    terminated: bool
    truncated: bool
    info: dict = field(default_factory=dict)

    @property
    def elapsed(self) -> int:
        """τ: simulated seconds between this decision and the next."""
        return len(self.rewards)


class TrafficEnv:
    """One intersection, one episode at a time.

    A layout with several linked junctions has one of these per ``site``. They must advance
    together, which :class:`~rl_traffic_lab.sim.network.RoadNetwork` takes care of.
    """

    def __init__(self, config: ExperimentConfig, site: int | None = None) -> None:
        if site is None and len(config.sim.layout.sites) > 1:
            raise ValueError(f"{config.sim.layout.title}: use RoadNetwork for linked junctions")
        self.config = config
        self.site = site or 0
        self.reward_fn = RewardFunction(
            config.reward, pedestrians=bool(config.sim.layout.crossings)
        )
        self.sim: Intersection | None = None
        self._tracker = MetricsTracker(config.sim.layout)
        self._ignored = 0
        self._total_reward = 0.0
        self.last_tick: TickStats | None = None

    # ------------------------------------------------------------------ API
    def reset(
        self, rng: np.random.Generator | int | None = None, *, arrivals: np.ndarray | None = None
    ) -> tuple[Observation, dict]:
        """Start a new episode. Traffic is drawn from ``rng`` (a Generator or an int seed)
        unless an explicit ``arrivals`` array of shape (duration, lanes) is given."""
        if arrivals is None:
            gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
            sim = self.config.sim
            arrivals = generate_arrivals(self.config.traffic, sim.episode_duration, gen, sim.layout)
        self.sim = Intersection(self.config.sim, arrivals)
        self._tracker = MetricsTracker(self.config.sim.layout)
        self._ignored = 0
        self._total_reward = 0.0
        self.last_tick = None
        return self.observe(), {"arrivals_total": int(arrivals.sum())}

    def step(self, action: Action | int) -> StepResult:
        gen = self.step_frames(action)
        while True:
            try:
                next(gen)
            except StopIteration as stop:
                return stop.value

    def step_frames(self, action: Action | int) -> Generator[TickStats, None, StepResult]:
        """Like :meth:`step`, but yields the TickStats of every simulated second."""
        sim = self._require_sim()
        if self.done:
            raise RuntimeError("episode is over; call reset()")
        switched = False
        ignored = False
        if int(action) == Action.SWITCH:
            switched = sim.request_switch()
            ignored = not switched
            self._ignored += int(ignored)
        rewards: list[float] = []
        departures = 0
        while True:
            stats = sim.tick()
            self._tracker.record(stats)
            r = self.reward_fn(stats, switched and not rewards)
            rewards.append(r)
            departures += stats.departures
            self.last_tick = stats
            yield stats
            if self.done or sim.signal.is_decision_point():
                break
        self._total_reward += sum(rewards)
        return StepResult(
            obs=self.observe(),
            reward=float(sum(rewards)),
            rewards=tuple(rewards),
            terminated=False,
            truncated=self.done,
            info={"switched": switched, "ignored": ignored, "departures": departures},
        )

    # ------------------------------------------------------------------ helpers
    @property
    def done(self) -> bool:
        sim = self._require_sim()
        return sim.t >= self.config.sim.episode_duration

    def observe(self) -> Observation:
        sim = self._require_sim()
        sig = sim.signal
        return Observation(
            junction=sim.junction,
            time=sim.t,
            queues=sim.queues(),
            max_waits=sim.max_waits(),
            phase=sig.served,
            phase_elapsed=sig.elapsed,
            switch_allowed=sig.can_switch,
            green_age=sig.green_age,
            on_road=sim.on_road(),
            waiting=sim.pedestrians_waiting(),
            site=self.site,
        )

    def episode_metrics(self) -> EpisodeMetrics:
        return self._tracker.summary(
            self._require_sim(), ignored_requests=self._ignored, total_reward=self._total_reward
        )

    def snapshot(self) -> dict:
        return self._require_sim().snapshot()

    def _require_sim(self) -> Intersection:
        if self.sim is None:
            raise RuntimeError("call reset() first")
        return self.sim
