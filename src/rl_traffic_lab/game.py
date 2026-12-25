"""A game: a person and a controller run the same junction with the same cars.

The person plays by the controllers' rules. They can only switch at a decision point, and the
minimum green, yellow and all-red times apply to them as well. The traffic is an evaluation
episode or the start of one, so it is the same for both sides and can be played again.
"""

from __future__ import annotations

from dataclasses import dataclass

from rl_traffic_lab.agents.base import Controller
from rl_traffic_lab.agents.manual import ManualController
from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.paired import Race

LEVEL = 100  # points for doing exactly as well as the opponent
MAX_SCORE = 999


def score(yours: int, theirs: int) -> int:
    """Points for waiting times of ``yours`` and ``theirs``: 100 is level, 200 is half the wait.

    Rounding never hides who won: 100 points always mean an exact tie.
    """
    if yours == theirs:
        return LEVEL
    if yours == 0:
        return MAX_SCORE
    points = round(LEVEL * theirs / yours)
    return min(points, LEVEL - 1) if yours > theirs else min(max(points, LEVEL + 1), MAX_SCORE)


@dataclass(frozen=True)
class Agreement:
    """How often the opponent would have decided the same in the player's place."""

    same: int
    decisions: int  # those that the opponent has an opinion on


class Game(Race):
    """The first ``length`` seconds of evaluation episode ``traffic``, with a person on the left."""

    def __init__(
        self, cfg: ExperimentConfig, opponent: Controller, traffic: int = 0, length: int = 0
    ) -> None:
        self.player = ManualController()
        super().__init__(cfg, (self.player, opponent), traffic)
        if length:
            self.duration = min(length, self.duration)
        self._cfg = cfg.sim
        self._forced = [False for _ in self.you.env.sims]

    @property
    def you(self):
        return self.sides[0]

    @property
    def opponent(self):
        return self.sides[1]

    @property
    def score(self) -> int:
        return score(self.you.waited[-1], self.opponent.waited[-1])

    def tick(self) -> bool:
        ticked = super().tick()
        for site, sim in enumerate(self.you.env.sims):
            if sim.signal.forced and not self._forced[site]:
                # The maximum green just made the switch that was asked for. Without this, the
                # request would also cut the next green short.
                self.player.requested.discard(site)
            self._forced[site] = sim.signal.forced
        return ticked

    def seconds_to_chance(self, site: int = 0) -> int | None:
        """How long until a request takes effect. None while the light is changing."""
        signal = self.you.env.sims[site].signal
        if not signal.is_green:
            return None
        if not signal.can_switch:
            return self._cfg.min_green - signal.elapsed
        return -signal.green_age % self._cfg.decision_interval

    def agreement(self, advisor: Controller) -> Agreement:
        """Ask ``advisor`` about every situation the player has decided in.

        It must be a separate copy of the opponent, because asking can use up random numbers.
        An agent has no opinion where both of its Q-values are equal, for example in a state it
        has never visited.
        """
        same = total = 0
        for obs, action in self.player.log:
            advice = advisor.act(obs, explore=False)
            if advice.q_values and len(set(advice.q_values)) == 1:
                continue
            total += 1
            same += advice.action == action
        return Agreement(same, total)


@dataclass(frozen=True)
class GameResult:
    """One finished game, as listed under the junctions."""

    traffic: int
    opponent: str
    place: str  # the junction and its traffic
    length: int
    your_wait: float  # mean wait of a car, in seconds
    their_wait: float
    score: int

    @classmethod
    def of(cls, game: Game, opponent: str, place: str) -> GameResult:
        yours, theirs = (side.env.episode_metrics().mean_wait for side in game.sides)
        return cls(game.traffic, opponent, place, game.duration, yours, theirs, game.score)
