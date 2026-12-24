"""Two controllers on identical traffic, second by second.

Both sides get their own simulator but the *same* arrivals: in every second, the same number
of cars reaches each road on the left and on the right. Nothing is learned and nothing is
explored, so every difference between the sides comes from the controllers' decisions.

The traffic is evaluation episode ``traffic`` of the experiment. A finished side therefore
has exactly the metrics that :func:`rl_traffic_lab.evaluation.evaluate` reports for it.
"""

from __future__ import annotations

from rl_traffic_lab.agents.base import Controller, Decision
from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.sim.arrivals import Stream, make_rng
from rl_traffic_lab.sim.env import Observation
from rl_traffic_lab.sim.network import Arrivals, RoadNetwork, draw_arrivals


class Side:
    """One controller running one junction, or all the linked junctions of a layout."""

    def __init__(
        self, cfg: ExperimentConfig, controller: Controller, arrivals: Arrivals, episode: int
    ) -> None:
        self.controller = controller
        self.env = RoadNetwork(cfg)
        self._obs = list(self.env.reset(arrivals=arrivals)[0])
        controller.begin_episode(episode)
        # Per junction: the decision in progress and how many there have been.
        self.decision: list[Decision | None] = [None for _ in self._obs]
        self.decisions = [0 for _ in self._obs]
        self.waiting = [0]  # cars waiting after each simulated second
        self.waited = [0]  # total waiting time of all cars so far (car-seconds)

    @property
    def observations(self) -> tuple[Observation, ...]:
        """What the controller saw at its latest decision point, per junction."""
        return tuple(self._obs)

    def tick(self) -> None:
        """Simulate one second."""
        for site in self.env.undecided():
            decision = self.decision[site] = self.controller.act(self._obs[site], explore=False)
            self.decisions[site] += 1
            self.env.act(site, decision.action)
        tick = self.env.tick()
        waiting = tick.queue_total
        self.waiting.append(waiting)
        self.waited.append(self.waited[-1] + waiting)  # each waiting car waits one second more
        for site, result in tick.results.items():
            self._obs[site] = result.obs


class PairedEpisode:
    """One evaluation episode, played by two controllers at the same time."""

    def __init__(
        self, cfg: ExperimentConfig, left: Controller, right: Controller, traffic: int = 0
    ) -> None:
        if left is right:
            raise ValueError("each side needs its own controller object")
        self.duration = cfg.sim.episode_duration
        self.traffic = traffic
        arrivals = draw_arrivals(cfg, make_rng(cfg.train.seed, Stream.EVAL, traffic))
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
