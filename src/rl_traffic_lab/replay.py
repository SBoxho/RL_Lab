"""Looking back at training: copies of the agent at several stages, and what each one does.

Training overwrites the Q-table, so an agent only knows its newest version. A
:class:`Checkpoint` keeps an earlier one. :func:`checkpoint_episodes` chooses which episodes to
keep: closely spaced at the start, where the policy changes most, then at a round step. Their
number does not grow with the length of the training.

A stage is never estimated or interpolated. :func:`play_until` runs the real simulator with the
Q-table of that stage, and :func:`compare_stages` counts what changed between two Q-tables.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rl_traffic_lab.agents.q_learning import UNVISITED, QLearningAgent
from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.paired import Side
from rl_traffic_lab.sim.arrivals import Stream, make_rng
from rl_traffic_lab.sim.network import draw_arrivals

MAX_REGULAR_CHECKPOINTS = 60
EARLY_EPISODES = (0, 1, 2, 3, 5, 10, 15)


def checkpoint_step(num_episodes: int) -> int:
    """The smallest round step (1, 2, 5, 10, 25, 50, 100, 250 …) that keeps the number small."""
    scale = 1
    while True:
        for base in (1, 2, 5) if scale == 1 else (1, 2.5, 5):
            step = int(base * scale)
            if num_episodes <= step * MAX_REGULAR_CHECKPOINTS:
                return step
        scale *= 10


def checkpoint_episodes(num_episodes: int) -> tuple[int, ...]:
    """After how many training episodes to keep a copy, from 0 (untrained) to the last one."""
    step = checkpoint_step(num_episodes)
    early = {n for n in EARLY_EPISODES if n < min(step, num_episodes)}
    return tuple(sorted({0, *early, *range(0, num_episodes, step), num_episodes}))


@dataclass(frozen=True, eq=False)
class Checkpoint:
    """What the agent knew after ``episode`` training episodes. The arrays are never changed."""

    episode: int
    epsilon: float
    q: np.ndarray
    visits: np.ndarray

    @classmethod
    def of(cls, agent: QLearningAgent) -> Checkpoint:
        return cls(agent.episodes_trained, agent.epsilon, agent.q.copy(), agent.visits.copy())

    @property
    def states_visited(self) -> int:
        return int((self.visits.sum(axis=1) > 0).sum())

    def agent(self, like: QLearningAgent) -> QLearningAgent:
        """An independent agent with this Q-table, otherwise built like ``like``."""
        agent = QLearningAgent(like.cfg, num_episodes=like.num_episodes, junction=like.junction)
        agent.load_snapshot(
            {
                "q": self.q,
                "visits": self.visits,
                "epsilon": self.epsilon,
                "episodes_trained": self.episode,
                "updates": self.visits.sum(),  # every update counts one visit
            }
        )
        return agent


class CheckpointRecorder:
    """Copies the agent whenever it has been trained for one of the chosen episodes."""

    def __init__(self, num_episodes: int) -> None:
        self._due = frozenset(checkpoint_episodes(num_episodes))

    def record(self, agent: QLearningAgent) -> Checkpoint | None:
        """Call this after every episode. Returns None if this one is not to be kept."""
        return Checkpoint.of(agent) if agent.episodes_trained in self._due else None


@dataclass(frozen=True)
class StageChange:
    """The difference between the policies of two stages, in numbers of states."""

    new: int  # visited for the first time
    flipped: int  # visited before, and now prefer the other action


def compare_stages(before: QLearningAgent, after: QLearningAgent) -> StageChange:
    old, now = before.greedy_policy(), after.greedy_policy()
    known = old != UNVISITED
    return StageChange(
        new=int(np.sum(~known & (now != UNVISITED))), flipped=int(np.sum(known & (old != now)))
    )


def play_until(cfg: ExperimentConfig, agent: QLearningAgent, traffic: int, time: int) -> Side:
    """The first ``time`` seconds of evaluation episode ``traffic``, driven greedily by ``agent``.

    The traffic does not depend on the agent, so the same second can be compared across stages.
    """
    arrivals = draw_arrivals(cfg, make_rng(cfg.train.seed, Stream.EVAL, traffic))
    side = Side(cfg, agent, arrivals, traffic)
    for _ in range(min(time, cfg.sim.episode_duration)):
        side.tick()
    return side


# --------------------------------------------------------------------------- persistence
def save_checkpoints(path: str | Path, checkpoints: list[Checkpoint]) -> None:
    np.savez_compressed(
        path,
        episodes=np.array([c.episode for c in checkpoints], dtype=np.int64),
        epsilon=np.array([c.epsilon for c in checkpoints], dtype=float),
        q=np.stack([c.q for c in checkpoints]),
        visits=np.stack([c.visits for c in checkpoints]),
    )


def load_checkpoints(path: str | Path) -> list[Checkpoint]:
    with np.load(Path(path), allow_pickle=False) as data:
        rows = zip(data["episodes"], data["epsilon"], data["q"], data["visits"], strict=True)
        return [Checkpoint(int(n), float(eps), q, visits) for n, eps, q, visits in rows]
