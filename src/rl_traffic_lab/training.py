"""Training loop shared by the CLI, the notebook and the UI.

:func:`iter_training` is a generator. It yields an event after every episode
(and after every periodic evaluation), so each consumer decides what to do with
progress: print it, plot it, or stream it to a browser. Pausing and
cancellation go through a :class:`RunControl`.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from typing import Protocol

import numpy as np

from rl_traffic_lab.agents.base import Controller, Decision, DecisionRecord
from rl_traffic_lab.agents.q_learning import UNVISITED, QLearningAgent
from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.evaluation import evaluate, summarize
from rl_traffic_lab.sim.arrivals import Stream, make_rng
from rl_traffic_lab.sim.env import Observation, StepResult, TrafficEnv
from rl_traffic_lab.sim.metrics import EpisodeMetrics
from rl_traffic_lab.sim.network import RoadNetwork


class _Flag(Protocol):
    def is_set(self) -> bool: ...


class RunControl:
    """Pause/cancel flags. Works with ``threading.Event`` or ``multiprocessing.Event``."""

    def __init__(self, pause: _Flag | None = None, cancel: _Flag | None = None) -> None:
        import threading

        self.pause = pause if pause is not None else threading.Event()
        self.cancel = cancel if cancel is not None else threading.Event()

    def wait_while_paused(self, poll: float = 0.05) -> None:
        while self.pause.is_set() and not self.cancel.is_set():
            time.sleep(poll)


@dataclass(frozen=True, slots=True)
class EpisodeSummary:
    episode: int  # 0-based index of the training episode
    epsilon: float
    metrics: EpisodeMetrics
    decisions: int
    explored: int  # decisions taken by the random branch of ε-greedy
    mean_abs_td: float
    policy_changes: int  # states whose greedy action changed during this episode
    states_visited: int  # distinct states updated at least once (cumulative)
    wall_time: float

    def as_row(self) -> dict:
        row = {k: v for k, v in asdict(self).items() if k != "metrics"}
        row.update(self.metrics.as_dict())
        return row


@dataclass(frozen=True, slots=True)
class EpisodeEvent:
    summary: EpisodeSummary


@dataclass(frozen=True, slots=True)
class EvalEvent:
    episode: int  # number of training episodes completed
    summary: dict  # metric -> {"mean", "std", "ci95", ...}


@dataclass(frozen=True, slots=True)
class DoneEvent:
    episodes_completed: int
    cancelled: bool


TrainEvent = EpisodeEvent | EvalEvent | DoneEvent


@dataclass
class EpisodeOutcome:
    metrics: EpisodeMetrics
    decisions: int = 0
    explored: int = 0
    td_errors: list[float] = field(default_factory=list)
    records: list[DecisionRecord] = field(default_factory=list)


def run_episode(
    env: TrafficEnv | RoadNetwork,
    controller: Controller,
    rng: np.random.Generator | int | None,
    *,
    learn: bool,
    explore: bool,
    keep_records: bool = False,
    episode: int | None = None,
    on_decision: Callable[[Observation, Decision, StepResult], None] | None = None,
) -> EpisodeOutcome:
    """Play one full episode. If ``learn``, the controller is updated after each decision.

    Linked junctions all ask the same controller, each with its own observation. A learning
    agent therefore collects the experience of every junction in one Q-table.
    """
    network = RoadNetwork.around(env)
    obs = list(network.reset(rng)[0])
    decisions: list[Decision] = [None] * len(obs)  # type: ignore[list-item]
    controller.begin_episode(episode)
    out = EpisodeOutcome(metrics=None)  # type: ignore[arg-type]
    while not network.done:
        for site in network.undecided():
            decision = decisions[site] = controller.act(obs[site], explore=explore)
            network.act(site, decision.action)
            out.decisions += 1
            out.explored += int(decision.explored)
        for site, result in network.tick().results.items():
            before, decision = obs[site], decisions[site]
            if learn:
                record = controller.learn(before, decision, result)  # type: ignore[attr-defined]
                out.td_errors.append(record.td_error)
                if keep_records:
                    out.records.append(record)
            if on_decision is not None:
                on_decision(before, decision, result)
            obs[site] = result.obs
    out.metrics = network.episode_metrics()
    return out


def make_agent(cfg: ExperimentConfig) -> QLearningAgent:
    return QLearningAgent(
        cfg.agent,
        rng=make_rng(cfg.train.seed, Stream.EXPLORATION),
        num_episodes=cfg.train.num_episodes,
        junction=cfg.sim.layout,
    )


def iter_training(
    cfg: ExperimentConfig,
    agent: QLearningAgent | None = None,
    *,
    control: RunControl | None = None,
    start_episode: int | None = None,
) -> Iterator[TrainEvent]:
    """Train ``agent`` (a fresh one by default) and yield progress events.

    Training episode ``i`` always uses the traffic of ``(seed, TRAIN, i)``, so a
    run is reproducible and can be resumed from ``start_episode``.
    """
    agent = agent if agent is not None else make_agent(cfg)
    env = RoadNetwork(cfg)
    n = cfg.train.num_episodes
    first = agent.episodes_trained if start_episode is None else start_episode
    completed = first
    for ep in range(first, n):
        if control is not None:
            control.wait_while_paused()
            if control.cancel.is_set():
                yield DoneEvent(episodes_completed=completed, cancelled=True)
                return
        t0 = time.perf_counter()
        agent.start_training_episode(ep)
        before = agent.greedy_policy()
        outcome = run_episode(
            env,
            agent,
            make_rng(cfg.train.seed, Stream.TRAIN, ep),
            learn=True,
            explore=True,
            episode=ep,
        )
        agent.end_episode()
        after = agent.greedy_policy()
        changed = int(np.sum((before != after) & (before != UNVISITED)))
        completed = ep + 1
        yield EpisodeEvent(
            EpisodeSummary(
                episode=ep,
                epsilon=agent.epsilon,
                metrics=outcome.metrics,
                decisions=outcome.decisions,
                explored=outcome.explored,
                mean_abs_td=float(np.mean(np.abs(outcome.td_errors))) if outcome.td_errors else 0,
                policy_changes=changed,
                states_visited=int(np.sum(after != UNVISITED)),
                wall_time=time.perf_counter() - t0,
            )
        )
        every = cfg.train.eval_every
        if every and (completed % every == 0 or completed == n):
            results = evaluate(agent, cfg, cfg.train.eval_episodes_during_training)
            yield EvalEvent(episode=completed, summary=summarize(results))
    yield DoneEvent(episodes_completed=completed, cancelled=False)


@dataclass
class TrainingResult:
    agent: QLearningAgent
    episodes: list[EpisodeSummary]
    evals: list[EvalEvent]
    cancelled: bool


def train(
    cfg: ExperimentConfig,
    agent: QLearningAgent | None = None,
    *,
    on_event: Callable[[TrainEvent], None] | None = None,
    control: RunControl | None = None,
) -> TrainingResult:
    """Consume :func:`iter_training` and collect the history."""
    agent = agent if agent is not None else make_agent(cfg)
    episodes: list[EpisodeSummary] = []
    evals: list[EvalEvent] = []
    cancelled = False
    for event in iter_training(cfg, agent, control=control):
        if on_event is not None:
            on_event(event)
        if isinstance(event, EpisodeEvent):
            episodes.append(event.summary)
        elif isinstance(event, EvalEvent):
            evals.append(event)
        else:
            cancelled = event.cancelled
    return TrainingResult(agent, episodes, evals, cancelled)
