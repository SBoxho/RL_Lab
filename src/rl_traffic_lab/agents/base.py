"""Interfaces shared by every controller.

A *controller* maps an observation to KEEP/SWITCH. A *learning* controller also
receives the outcome of each decision. Future algorithms (SARSA, DQN, PPO) plug
in by implementing the same two methods, so the training loop, evaluation and
UI stay unchanged.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Protocol, runtime_checkable

from rl_traffic_lab.config import Sight
from rl_traffic_lab.sim.env import Action, Observation, StepResult


@dataclass(frozen=True, slots=True)
class Decision:
    """What a controller chose and, when applicable, why."""

    action: Action
    explored: bool = False  # True if chosen by the ε-greedy coin flip (not greedy)
    state: int | None = None  # discrete state index (tabular agents only)
    q_values: tuple[float, ...] | None = None  # Q(s, ·) at decision time
    epsilon: float = 0.0


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    """A complete, *computed* explanation of one Q-learning update.

    Every number here comes from the update that was actually applied, so the
    UI can show the real arithmetic:
        G         = Σ_k γ^k r_k                      (discounted reward over τ seconds)
        target    = G + γ^τ · max_a' Q(s', a')       (bootstrap; 0 if terminal)
        td_error  = target − Q(s, a)
        Q(s, a)  ← Q(s, a) + α · td_error
    """

    time: int
    state: int
    state_label: str
    sees: Sight
    counts: tuple[int, int, int, int]  # N, S, E, W: the cars the agent could see
    q_before: tuple[float, ...]
    action: int
    explored: bool
    epsilon: float
    reward_sum: float  # undiscounted Σ r_k
    discounted_return: float  # G
    elapsed: int  # τ
    next_state: int
    next_state_label: str
    next_q: tuple[float, ...]
    bootstrap: float  # γ^τ · max Q(s', ·)
    td_target: float
    td_error: float
    q_after: tuple[float, ...]
    learning_rate: float
    discount_factor: float
    terminated: bool
    truncated: bool

    def as_dict(self) -> dict:
        return asdict(self)


@runtime_checkable
class Controller(Protocol):
    name: str
    sees: Sight | None  # which cars it reacts to; None = it ignores traffic

    def act(self, obs: Observation, explore: bool = True) -> Decision: ...

    def begin_episode(self, episode: int | None = None) -> None: ...


@runtime_checkable
class LearningController(Controller, Protocol):
    def learn(self, obs: Observation, decision: Decision, result: StepResult) -> DecisionRecord: ...
