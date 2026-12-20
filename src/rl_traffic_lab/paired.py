"""Two controllers on identical traffic, second by second.

Both sides get their own simulator but the *same* arrivals: in every second, the same number
of cars reaches each road on the left and on the right. Nothing is learned and nothing is
explored, so every difference between the sides comes from the controllers' decisions.

The traffic is evaluation episode ``traffic`` of the experiment. A finished side therefore
has exactly the metrics that :func:`rl_traffic_lab.evaluation.evaluate` reports for it.
"""

from __future__ import annotations

from collections.abc import Generator

from rl_traffic_lab.agents.base import Controller, Decision
from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.sim.arrivals import Stream, generate_arrivals, make_rng
from rl_traffic_lab.sim.env import Observation, StepResult, TrafficEnv
from rl_traffic_lab.sim.intersection import TickStats


class Side:
    """One controller running one junction."""

    def __init__(self, cfg: ExperimentConfig, controller: Controller, arrivals, episode: int):
        self.controller = controller
        self.env = TrafficEnv(cfg)
        self._obs: Observation = self.env.reset(arrivals=arrivals)[0]
        self._frames: Generator[TickStats, None, StepResult] | None = None
        controller.begin_episode(episode)
        self.decision: Decision | None = None
        self.decisions = 0
        self.waiting = [0]  # cars waiting after each simulated second
        self.waited = [0]  # total waiting time of all cars so far (car-seconds)

    def tick(self) -> None:
        """Simulate one second."""
        if self._frames is None:
            self.decision = self.controller.act(self._obs, explore=False)
            self.decisions += 1
            self._frames = self.env.step_frames(self.decision.action)
        waiting = sum(next(self._frames).queues)
        self.waiting.append(waiting)
        self.waited.append(self.waited[-1] + waiting)  # each waiting car waits one second more
        if self.env.done or self.env.sim.signal.is_decision_point():
            try:
                next(self._frames)
            except StopIteration as stop:
                self._obs = stop.value.obs
            self._frames = None


class PairedEpisode:
    """One evaluation episode, played by two controllers at the same time."""

    def __init__(
        self, cfg: ExperimentConfig, left: Controller, right: Controller, traffic: int = 0
    ) -> None:
        if left is right:
            raise ValueError("each side needs its own controller object")
        self.duration = cfg.sim.episode_duration
        self.traffic = traffic
        arrivals = generate_arrivals(
            cfg.traffic,
            self.duration,
            make_rng(cfg.train.seed, Stream.EVAL, traffic),
            cfg.sim.layout,
        )
        self.sides = tuple(Side(cfg, c, arrivals, traffic) for c in (left, right))

    @property
    def time(self) -> int:
        return len(self.sides[0].waited) - 1

    @property
    def done(self) -> bool:
        return self.time >= self.duration

    def tick(self) -> bool:
        """Simulate one second on both sides. Returns False if the episode is over."""
        if self.done:
            return False
        for side in self.sides:
            side.tick()
        return True

    def waiting_saved(self) -> int:
        """Waiting time avoided by the right side so far (car-seconds, negative if it is worse)."""
        left, right = self.sides
        return left.waited[-1] - right.waited[-1]
