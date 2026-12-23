"""One or more junctions that advance together, second by second.

A :class:`RoadNetwork` holds one :class:`TrafficEnv` per site of the layout. Each junction has
its own signal and its own decision points, so their decisions do not fall together:

    observations, _ = network.reset(rng)
    while not network.done:
        for site in network.undecided():
            network.act(site, controller.act(observations[site]).action)
        for site, result in network.tick().results.items():
            observations[site] = result.obs

With a single junction this gives exactly the same episode as :meth:`TrafficEnv.step`.

Links. Every second, each junction is told where the last car on the road ahead was at the
start of the second and how many cars still fit there. Then all junctions move, and the cars
that left one are handed to the next. No junction moves "first", so both directions of a road
are treated alike.
"""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass, replace

import numpy as np

from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.sim.arrivals import generate_arrivals
from rl_traffic_lab.sim.env import Action, Observation, StepResult, TrafficEnv
from rl_traffic_lab.sim.intersection import Intersection, TickStats
from rl_traffic_lab.sim.metrics import EpisodeMetrics, wait_statistics

Arrivals = tuple[np.ndarray, ...]  # one schedule per site


def draw_arrivals(config: ExperimentConfig, rng: np.random.Generator) -> Arrivals:
    """The traffic of one episode. Nobody arrives from outside on a lane fed by a link."""
    sim = config.sim
    schedules = []
    for site in range(len(sim.layout.sites)):
        arrivals = generate_arrivals(config.traffic, sim.episode_duration, rng, sim.layout)
        arrivals[:, list(sim.layout.links_in(site))] = 0
        schedules.append(arrivals)
    return tuple(schedules)


@dataclass(frozen=True, slots=True)
class NetworkTick:
    """What happened at every junction during one simulated second."""

    stats: tuple[TickStats, ...]
    results: dict[int, StepResult]  # sites whose decision ended with this second

    @property
    def queue_total(self) -> int:
        return sum(stats.queue_total for stats in self.stats)

    @property
    def departures(self) -> int:
        return sum(stats.departures for stats in self.stats)


class RoadNetwork:
    """All junctions of a layout, one episode at a time."""

    def __init__(self, config: ExperimentConfig, envs: tuple[TrafficEnv, ...] = ()) -> None:
        self.config = config
        self.layout = config.sim.layout
        sites = range(len(self.layout.sites))
        self.envs = envs or tuple(TrafficEnv(config, site) for site in sites)
        self._frames: list[Generator[TickStats, None, StepResult] | None] = [None for _ in sites]
        self._max_queue = 0
        self._through = 0

    @classmethod
    def around(cls, env: TrafficEnv | RoadNetwork) -> RoadNetwork:
        """``env`` itself, or a network with ``env`` as its only junction."""
        return env if isinstance(env, RoadNetwork) else cls(env.config, (env,))

    # ------------------------------------------------------------------ API
    def reset(
        self, rng: np.random.Generator | int | None = None, *, arrivals: Arrivals | None = None
    ) -> tuple[tuple[Observation, ...], dict]:
        """Start a new episode with traffic from ``rng``, or with the given ``arrivals``."""
        if arrivals is None:
            gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
            arrivals = draw_arrivals(self.config, gen)
        for env, schedule in zip(self.envs, arrivals, strict=True):
            env.reset(arrivals=schedule)
            env.sim.ids = self.envs[0].sim.ids
        for link in self.layout.links:
            self.envs[link.source].sim.connect(link.lane)
        self._frames = [None for _ in self.envs]
        self._max_queue = 0
        self._through = 0
        observations = tuple(env.observe() for env in self.envs)
        return observations, {"arrivals_total": int(sum(a.sum() for a in arrivals))}

    def undecided(self) -> tuple[int, ...]:
        """The sites that need an action before the next second can be simulated."""
        if self.done:
            return ()
        return tuple(site for site, frames in enumerate(self._frames) if frames is None)

    def act(self, site: int, action: Action | int) -> None:
        self._frames[site] = self.envs[site].step_frames(action)

    def tick(self) -> NetworkTick:
        """Simulate one second everywhere."""
        if self.done:
            raise RuntimeError("episode is over; call reset()")
        self._look_ahead()
        stats = tuple(next(frames) for frames in self._frames)
        self._hand_over()
        results = {}
        for site, env in enumerate(self.envs):
            if env.done or env.sim.signal.is_decision_point():
                results[site] = self._finish(site)
        tick = NetworkTick(stats, results)
        self._max_queue = max(self._max_queue, tick.queue_total)
        for site, s in enumerate(stats):
            onward = self.layout.links_out(site)
            self._through += sum(n for i, n in enumerate(s.departures_by_lane) if i not in onward)
        return tick

    def _finish(self, site: int) -> StepResult:
        frames, self._frames[site] = self._frames[site], None
        try:
            next(frames)
        except StopIteration as stop:
            return stop.value
        raise AssertionError("the decision should have ended")  # pragma: no cover

    # ------------------------------------------------------------------ links
    def _look_ahead(self) -> None:
        c = self.config.sim
        capacity = int((c.exit_length + c.approach_length) / (c.vehicle_length + c.min_gap))
        for link in self.layout.links:
            source, target = self.envs[link.source].sim, self.envs[link.target].sim
            ahead = [veh for veh in target.lanes[link.target_lane] if not veh.crossed]
            crossed = sum(1 for veh in source.lanes[link.lane] if veh.crossed)
            source.room[link.lane] = capacity - len(ahead) - crossed
            last = target.lanes[link.target_lane][-1:]
            source.next_rear[link.lane] = (
                last[0].s + c.lane_end - c.vehicle_length if last else float("inf")
            )

    def _hand_over(self) -> None:
        for link in self.layout.links:
            source = self.envs[link.source].sim
            for veh in [veh for veh in source.outbox if veh.lane == link.lane]:
                source.outbox.remove(veh)
                self.envs[link.target].sim.receive(link.target_lane, veh)

    # ------------------------------------------------------------------ queries
    @property
    def sims(self) -> tuple[Intersection, ...]:
        return tuple(env.sim for env in self.envs)

    @property
    def sim(self) -> Intersection | None:
        """The first (usually the only) junction."""
        return self.envs[0].sim

    @property
    def time(self) -> int:
        return self.sim.t if self.sim else 0

    @property
    def done(self) -> bool:
        return self.envs[0].done

    def snapshot(self) -> dict:
        """One junction: its own frame. Several: ``{"t": …, "junctions": [frame, …]}``."""
        frames = [env.snapshot() for env in self.envs]
        return frames[0] if len(frames) == 1 else {"t": self.time, "junctions": frames}

    def episode_metrics(self) -> EpisodeMetrics:
        """The metrics of the whole network.

        Waiting times cover a car's whole trip, so they add up over the lights it passes. Cars
        count as arrived and as passed once, not once per junction. Queues and the reward are
        sums over the junctions, and switches are the average of one light.
        """
        parts = [env.episode_metrics() for env in self.envs]
        if len(parts) == 1:
            return parts[0]
        n = len(parts)
        trips: list[float] = []
        later: list[float] = []  # waits at a light that is not the first of the trip
        for site, sim in enumerate(self.sims):
            onward, fed = self.layout.links_out(site), self.layout.links_in(site)
            gone = [car for car in sim.completed if car.lane not in onward]
            trips += [car.earlier_wait + car.wait for car in (*gone, *sim.vehicles())]
            trips += [float(sim.t - arrival) for backlog in sim.backlog for arrival in backlog]
            later += [car.wait for car in (*sim.completed, *sim.vehicles()) if car.lane in fed]
        received = sum(sim.n_received for sim in self.sims)
        return replace(
            parts[0],
            **wait_statistics(trips),
            vehicles_arrived=sum(m.vehicles_arrived for m in parts) - received,
            throughput=self._through,
            vehicles_completed=sum(m.vehicles_completed for m in parts) - received,
            vehicles_in_system=sum(m.vehicles_in_system for m in parts),
            mean_queue=sum(m.mean_queue for m in parts),
            max_queue=self._max_queue,
            mean_queue_by_phase={
                key: sum(m.mean_queue_by_phase[key] for m in parts)
                for key in parts[0].mean_queue_by_phase
            },
            starvation=max(m.starvation for m in parts),
            switches=sum(m.switches for m in parts),
            switches_per_hour=sum(m.switches_per_hour for m in parts) / n,
            ignored_switch_requests=sum(m.ignored_switch_requests for m in parts),
            blocked_arrivals=sum(m.blocked_arrivals for m in parts),
            total_reward=sum(m.total_reward for m in parts),
            second_light_wait=float(np.mean(later)) if later else 0.0,
        )
