"""A championship: several controllers, many rounds, one ranking.

One episode is partly luck, so a single race does not show who is better. In a championship,
every round is another evaluation episode, and in each round all controllers face the same cars.
Round ``j`` is evaluation episode ``j``, so a controller's result here is exactly what
:func:`rl_traffic_lab.evaluation.evaluate` reports for it.

The ranking goes by the average waiting time of the cars. Because the rounds are shared,
controllers are compared round by round: the difference to the leader has a much smaller margin
of error than two separate averages. If that margin includes zero, the ranking calls it too
close to tell instead of claiming a winner.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from rl_traffic_lab.agents.base import Controller
from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.evaluation import ci95
from rl_traffic_lab.sim.arrivals import Stream, make_rng
from rl_traffic_lab.sim.metrics import EpisodeMetrics
from rl_traffic_lab.sim.network import RoadNetwork
from rl_traffic_lab.training import run_episode


@dataclass(frozen=True)
class Standing:
    """How one controller has done so far. Times are in seconds, averaged over the rounds."""

    entrant: int  # its position in the list of controllers
    place: int  # 1 = shortest average wait. Equal averages share a place
    mean_wait: float
    mean_wait_ci: float  # half-width of the 95 % confidence interval
    longest_wait: float  # the longest wait of any car in a round
    pedestrian_wait: float | None  # only where there is a crossing. It does not count for places
    wins: int  # rounds with the shortest wait. A shared win counts for everyone who shares it
    behind: float  # extra wait compared with the leader
    behind_ci: float
    rounds: int

    @property
    def level(self) -> bool:
        """Not the leader, but too close to it to tell who is better."""
        return self.place > 1 and (self.rounds < 2 or self.behind <= self.behind_ci)


def _mean_ci(values: np.ndarray) -> tuple[float, float]:
    n = len(values)
    return float(values.mean()), ci95(float(values.std(ddof=1)), n) if n > 1 else 0.0


class Championship:
    """Plays one round at a time, so that the ranking can be watched while it settles."""

    def __init__(
        self, cfg: ExperimentConfig, controllers: Sequence[Controller], rounds: int
    ) -> None:
        if len({id(c) for c in controllers}) != len(controllers):
            raise ValueError("each entrant needs its own controller object")
        self.cfg = cfg
        self.controllers = tuple(controllers)
        self.rounds = rounds
        self.results: list[tuple[EpisodeMetrics, ...]] = []  # per round, one for each controller
        self._env = RoadNetwork(cfg)

    @property
    def played(self) -> int:
        return len(self.results)

    @property
    def done(self) -> bool:
        return self.played >= self.rounds

    def play_round(self) -> bool:
        """Play the next round with every controller. Returns False if all have been played."""
        if self.done:
            return False
        j, seed = self.played, self.cfg.train.seed
        self.results.append(
            tuple(
                run_episode(
                    self._env,
                    controller,
                    make_rng(seed, Stream.EVAL, j),
                    learn=False,
                    explore=False,
                    episode=j,
                ).metrics
                for controller in self.controllers
            )
        )
        return True

    def _waits(self) -> np.ndarray:
        """Mean wait, one row per round and one column per controller."""
        return np.array([[m.mean_wait for m in row] for row in self.results], dtype=float)

    def standings(self) -> list[Standing]:
        """The ranking after the rounds played so far, best first."""
        if not self.results:
            return []
        waits = self._waits()
        averages = waits.mean(axis=0)
        leader = int(averages.argmin())
        wins = (waits == waits.min(axis=1, keepdims=True)).sum(axis=0)
        rows = []
        for i, average in enumerate(averages):
            metrics = [row[i] for row in self.results]
            behind, behind_ci = _mean_ci(waits[:, i] - waits[:, leader])
            on_foot = [m.pedestrian_mean_wait for m in metrics]
            rows.append(
                Standing(
                    entrant=i,
                    place=1 + int((averages < average).sum()),
                    mean_wait=float(average),
                    mean_wait_ci=_mean_ci(waits[:, i])[1],
                    longest_wait=float(np.mean([m.max_wait for m in metrics])),
                    pedestrian_wait=None if None in on_foot else float(np.mean(on_foot)),
                    wins=int(wins[i]),
                    behind=behind,
                    behind_ci=behind_ci,
                    rounds=len(metrics),
                )
            )
        return sorted(rows, key=lambda s: s.place)

    def running_averages(self) -> list[list[float]]:
        """For each controller, its average wait after 1, 2, 3 … rounds."""
        if not self.results:
            return [[] for _ in self.controllers]
        waits = self._waits()
        counts = np.arange(1, len(waits) + 1)[:, None]
        return (waits.cumsum(axis=0) / counts).T.tolist()
