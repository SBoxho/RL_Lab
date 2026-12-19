"""Per-browser-session state for the dashboard, independent of NiceGUI.

One :class:`LabSession` is created inside each page function, so sessions never
share an agent, a history or a training job. Everything here is plain Python
and can be unit-tested without a browser.

:class:`LiveRunner` drives the *visible* episode one simulated second at a time.
In LEARN mode, the visible episode is a real training episode. It uses the same
traffic seed, exploration stream and update rule as :func:`iter_training`, so
watching an episode and fast-training it produce identical Q-tables. An episode
that is abandoned half-way (restart, mode change, fast training) is rolled back,
so the agent only ever keeps whole episodes and a run stays reproducible.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Generator
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import numpy as np

from rl_traffic_lab.agents.base import Controller, Decision, DecisionRecord
from rl_traffic_lab.agents.baselines import (
    FixedTimeController,
    QueueBasedController,
    RandomController,
)
from rl_traffic_lab.agents.q_learning import UNVISITED, QLearningAgent
from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.evaluation import compare, evaluate, summarize
from rl_traffic_lab.experiments import DEFAULT_ROOT, LoadedRun, eval_summary_to_row, save_run
from rl_traffic_lab.sim.arrivals import Stream, make_rng
from rl_traffic_lab.sim.env import ACTION_NAMES, Observation, StepResult, TrafficEnv
from rl_traffic_lab.sim.intersection import TickStats
from rl_traffic_lab.training import EpisodeSummary, make_agent
from rl_traffic_lab.ui.worker import TrainingJob


class Mode(StrEnum):
    LEARN = "learn"  # Q-agent explores and learns: the visible episode is a training episode
    GREEDY = "greedy"  # Q-agent acts greedily on its current Q-table, no learning
    FIXED = "fixed"
    QUEUE = "queue"
    RANDOM = "random"


MODE_LABELS = {
    Mode.LEARN: "Q-agent · learn live",
    Mode.GREEDY: "Q-agent · greedy (watch)",
    Mode.FIXED: "Fixed-time",
    Mode.QUEUE: "Queue-based",
    Mode.RANDOM: "Random",
}


@dataclass
class LiveDecision:
    """One decision taken in the live view, plus its outcome once known."""

    seq: int
    episode_label: str
    mode: Mode
    episode: int | None  # 0-based training episode; None in the watch modes
    time: int
    queues: tuple[int, int, int, int]
    state: int | None
    state_label: str
    q_values: tuple[float, ...] | None
    action: int
    explored: bool
    epsilon: float
    reward_sum: float | None = None
    elapsed: int | None = None
    record: DecisionRecord | None = None
    undone: bool = False  # its training episode was abandoned, so its update was rolled back

    @property
    def action_name(self) -> str:
        return ACTION_NAMES[self.action]

    def as_table_row(self) -> dict:
        return {
            "seq": self.seq,
            "episode": self.episode_label + (" (undone)" if self.undone else ""),
            "t": self.time,
            "state": self.state_label,
            "action": self.action_name,
            "how": "explore" if self.explored else ("greedy" if self.q_values else "rule"),
            "reward": None if self.reward_sum is None else round(self.reward_sum, 3),
            "td_error": None if self.record is None else round(self.record.td_error, 3),
        }


@dataclass
class EpisodeProgress:
    reward: float = 0.0
    departures: int = 0
    decisions: int = 0
    explored: int = 0
    switches: int = 0
    td_errors: list[float] = field(default_factory=list)


class LiveRunner:
    """Runs the visible episode second by second for one session."""

    def __init__(self, session: LabSession) -> None:
        self.session = session
        self.mode: Mode = Mode.LEARN
        self.watch_seed_index = 0  # evaluation-traffic index used by watch modes
        self.env = TrafficEnv(session.config)
        self._gen: Generator[TickStats, None, StepResult] | None = None
        self._obs: Observation | None = None
        self._decision: Decision | None = None
        self._current: LiveDecision | None = None
        self._policy_before: np.ndarray | None = None
        # The agent as it was before the training episode in progress (None otherwise).
        self._before_episode: dict | None = None
        self.progress = EpisodeProgress()
        self.episode_done = False
        self.training_episode: int | None = None
        self.last_record: DecisionRecord | None = None
        self.last_tick: TickStats | None = None
        self._baselines: dict[Mode, Controller] = {}
        self.reset_episode()

    # ------------------------------------------------------------------ setup
    @property
    def controller(self) -> Controller:
        if self.mode in (Mode.LEARN, Mode.GREEDY):
            return self.session.agent
        if self.mode not in self._baselines:
            self._baselines[self.mode] = {
                Mode.FIXED: FixedTimeController,
                Mode.QUEUE: QueueBasedController,
                Mode.RANDOM: RandomController,
            }[self.mode]()
        return self._baselines[self.mode]

    @property
    def learning(self) -> bool:
        return self.mode is Mode.LEARN

    @property
    def episode_label(self) -> str:
        if self.training_episode is not None:
            return f"train #{self.training_episode + 1}"
        return f"eval traffic #{self.watch_seed_index + 1}"

    def set_mode(self, mode: Mode | str) -> None:
        self.mode = Mode(mode)
        self.reset_episode()

    @property
    def agent_before_episode(self) -> dict | None:
        """Agent snapshot without the unfinished training episode, if one is in progress."""
        return self._before_episode

    def rollback_episode(self) -> bool:
        """Undo the updates of an unfinished training episode. Returns True if there were any."""
        before, self._before_episode = self._before_episode, None
        if before is None:
            return False
        session = self.session
        changed = session.agent.updates != before["updates"]
        session.agent.load_snapshot(before)
        if changed:
            for d in session.decisions:
                if d.mode is Mode.LEARN and d.episode == self.training_episode:
                    d.undone = True
            session.agent_version += 1
        return changed

    def forget_episode(self) -> None:
        """The agent was replaced: drop the old one's rollback point and baselines."""
        self._before_episode = None
        self._baselines.clear()

    def reset_episode(self, next_traffic: bool = False) -> None:
        """Start (or restart) the visible episode. Unfinished learning is rolled back."""
        self.rollback_episode()
        cfg = self.session.config
        self.env = TrafficEnv(cfg)
        if next_traffic and not self.learning:
            self.watch_seed_index += 1
        if self.learning:
            agent = self.session.agent
            ep = agent.episodes_trained
            self.training_episode = ep
            self._before_episode = agent.snapshot()
            agent.start_training_episode(ep)
            rng = make_rng(cfg.train.seed, Stream.TRAIN, ep)
            self._policy_before = agent.greedy_policy()
            episode = ep
        else:
            self.training_episode = None
            rng = make_rng(cfg.train.seed, Stream.EVAL, self.watch_seed_index)
            self._policy_before = None
            episode = self.watch_seed_index
        self._obs, _ = self.env.reset(rng)
        self.controller.begin_episode(episode)
        self._gen = None
        self._decision = None
        self._current = None
        self.progress = EpisodeProgress()
        self.episode_done = False
        self.last_tick = None
        self.last_record = None

    # ------------------------------------------------------------------ stepping
    @property
    def time(self) -> int:
        return self.env.sim.t if self.env.sim else 0

    @property
    def current_decision(self) -> LiveDecision | None:
        return self._current

    def _decide(self) -> None:
        assert self._obs is not None
        decision = self.controller.act(self._obs, explore=self.learning)
        self._decision = decision
        agent = self.session.agent
        is_q = self.mode in (Mode.LEARN, Mode.GREEDY)
        self._current = LiveDecision(
            seq=self.session.next_decision_seq(),
            episode_label=self.episode_label,
            mode=self.mode,
            episode=self.training_episode,
            time=self._obs.time,
            queues=self._obs.queues,
            state=decision.state if is_q else agent.encoder.encode(self._obs),
            state_label=agent.encoder.describe(agent.encoder.encode(self._obs)),
            q_values=decision.q_values if is_q else None,
            action=int(decision.action),
            explored=decision.explored,
            epsilon=decision.epsilon,
        )
        self.session.decisions.append(self._current)
        self.progress.decisions += 1
        self.progress.explored += int(decision.explored)
        self._gen = self.env.step_frames(decision.action)

    def tick(self) -> TickStats | None:
        """Simulate exactly one second. Returns None if the episode is over."""
        if self.episode_done:
            return None
        if self._gen is None:
            self._decide()
        assert self._gen is not None
        try:
            stats = next(self._gen)
        except StopIteration as stop:  # pragma: no cover - generator always yields first
            self._finish_decision(stop.value)
            return self.tick()
        self.last_tick = stats
        self.progress.departures += stats.departures
        # Peek: if the decision interval ended with this tick, finish it now so the
        # next tick starts with a fresh decision (and the UI can show the update).
        if self.env.done or self.env.sim.signal.is_decision_point():
            try:
                next(self._gen)
            except StopIteration as stop:
                self._finish_decision(stop.value)
        return stats

    def run_until_decision(self) -> int:
        """Advance until the next decision has been taken and resolved. Returns #ticks."""
        ticks = 0
        if self.episode_done:
            return ticks
        if self._gen is None:
            self.tick()
            ticks += 1
        while self._gen is not None and not self.episode_done:
            self.tick()
            ticks += 1
        return ticks

    def _finish_decision(self, result: StepResult) -> None:
        assert self._obs is not None and self._decision is not None
        current = self._current
        self.progress.reward += result.reward
        self.progress.switches += int(result.info.get("switched", False))
        if current is not None:
            current.reward_sum = result.reward
            current.elapsed = result.elapsed
        if self.learning:
            record = self.session.agent.learn(self._obs, self._decision, result)
            self.last_record = record
            self.progress.td_errors.append(record.td_error)
            if current is not None:
                current.record = record
            self.session.agent_version += 1
        self._obs = result.obs
        self._gen = None
        if result.truncated or result.terminated:
            self.episode_done = True
            self._end_episode()

    def _end_episode(self) -> None:
        if not self.learning:
            return
        self._before_episode = None  # the episode is complete: keep what it taught
        agent = self.session.agent
        agent.end_episode()
        after = agent.greedy_policy()
        before = self._policy_before if self._policy_before is not None else after
        summary = EpisodeSummary(
            episode=self.training_episode or 0,
            epsilon=agent.epsilon,
            metrics=self.env.episode_metrics(),
            decisions=self.progress.decisions,
            explored=self.progress.explored,
            mean_abs_td=float(np.mean(np.abs(self.progress.td_errors)))
            if self.progress.td_errors
            else 0.0,
            policy_changes=int(np.sum((before != after) & (before != UNVISITED))),
            states_visited=int(np.sum(after != UNVISITED)),
            wall_time=0.0,
        )
        self.session.add_episode_row(summary.as_row() | {"source": "live"})
        self.session.maybe_periodic_eval()


class LabSession:
    """All state belonging to one browser tab."""

    def __init__(
        self,
        config: ExperimentConfig | None = None,
        *,
        root: str | Path = DEFAULT_ROOT,
        job_backend: str = "process",
    ) -> None:
        self.config = config or ExperimentConfig()
        self.root = Path(root)
        self.job_backend = job_backend
        self.agent: QLearningAgent = make_agent(self.config)
        self.history: list[dict] = []
        self.evals: list[dict] = []
        self.comparison_rows: list[dict] | None = None
        self.comparison_outdated = False  # an evaluation was dropped: the agent has changed
        self.decisions: deque[LiveDecision] = deque(maxlen=400)
        self.job: TrainingJob | None = None
        self.job_error: str | None = None
        self.agent_version = 0  # bumps whenever the Q-table changes
        self.history_version = 0  # bumps whenever history/evals change
        self._decision_seq = 0
        self.live = LiveRunner(self)

    # ------------------------------------------------------------------ bookkeeping
    def next_decision_seq(self) -> int:
        self._decision_seq += 1
        return self._decision_seq

    def add_episode_row(self, row: dict) -> None:
        self.history.append(row)
        if self.comparison_rows is not None:
            # It described the agent before this episode.
            self.comparison_rows = None
            self.comparison_outdated = True
        self.history_version += 1

    def maybe_periodic_eval(self) -> None:
        every = self.config.train.eval_every
        n = self.agent.episodes_trained
        if every and (n % every == 0 or n == self.config.train.num_episodes):
            summary = summarize(
                evaluate(
                    self.agent_copy(), self.config, self.config.train.eval_episodes_during_training
                )
            )
            self.evals.append(eval_summary_to_row(n, summary))
            self.history_version += 1

    def agent_copy(self) -> QLearningAgent:
        """An independent copy (evaluation must never touch the live agent's RNGs).

        It leaves out a training episode that is still in progress, so evaluations and
        saved runs always describe an agent after a whole number of episodes.
        """
        copy = QLearningAgent(self.agent.cfg, num_episodes=self.agent.num_episodes)
        copy.load_snapshot(self.live.agent_before_episode or self.agent.snapshot())
        return copy

    # ------------------------------------------------------------------ configuration
    def apply_config(self, config: ExperimentConfig) -> None:
        """Adopt a new experiment configuration. Always restarts training from scratch."""
        self.stop_training()
        self.config = config
        self.reset_agent()

    def reset_agent(self) -> None:
        self.stop_training()
        self.agent = make_agent(self.config)
        self.live.forget_episode()
        self.history = []
        self.evals = []
        self.comparison_rows = None
        self.comparison_outdated = False
        self.decisions.clear()
        self.agent_version += 1
        self.history_version += 1
        self.live.reset_episode()

    def load_run(self, run: LoadedRun) -> None:
        """Adopt a saved run and watch it. Greedy mode, so pressing Play never trains it."""
        self.apply_config(run.config)
        self.live.set_mode(Mode.GREEDY)
        self.agent.load_snapshot(run.load_agent().snapshot())
        self.history = [row | {"source": "saved"} for row in run.episodes.to_dict(orient="records")]
        self.evals = run.evals.to_dict(orient="records")
        self.comparison_rows = run.comparison.to_dict(orient="records") or None
        self.agent_version += 1
        self.history_version += 1
        self.live.reset_episode()

    # ------------------------------------------------------------------ fast training
    @property
    def training(self) -> bool:
        return self.job is not None and not self.job.finished

    @property
    def episodes_remaining(self) -> int:
        return max(0, self.config.train.num_episodes - self.agent.episodes_trained)

    def start_training(self) -> None:
        if self.training:
            raise RuntimeError("training is already running")
        if self.episodes_remaining == 0:
            raise RuntimeError("the configured number of episodes has already been trained")
        self.job_error = None
        if self.live.mode is Mode.LEARN:
            self.live.mode = Mode.GREEDY
        self.live.reset_episode()
        self.job = TrainingJob(self.config, self.agent.snapshot(), backend=self.job_backend)
        self.job.start()

    def pause_training(self) -> None:
        if self.training:
            self.job.pause()  # type: ignore[union-attr]

    def resume_training(self) -> None:
        if self.training:
            self.job.resume()  # type: ignore[union-attr]

    def stop_training(self) -> None:
        if self.job is not None:
            if not self.job.finished:
                self.job.stop()
            self.poll_training()
            self.job = None
            self._drop_unsaved_rows()

    def poll_training(self) -> int:
        """Pull progress from the worker into this session. Returns #messages handled."""
        if self.job is None:
            return 0
        messages = self.job.poll()
        for kind, payload in messages:
            if kind == "episode":
                self.add_episode_row(payload | {"source": "fast"})
            elif kind == "eval":
                self.evals.append(payload)
                self.history_version += 1
            elif kind == "snapshot":
                self.agent.load_snapshot(payload)
                self.agent_version += 1
            elif kind == "error":
                self.job_error = payload
                self._drop_unsaved_rows()
        return len(messages)

    def _drop_unsaved_rows(self) -> None:
        """After a worker was killed: forget episodes newer than its last agent snapshot."""
        n = self.agent.episodes_trained
        history = [r for r in self.history if r["episode"] < n]
        evals = [e for e in self.evals if e["episode"] <= n]
        if len(history) != len(self.history) or len(evals) != len(self.evals):
            self.history, self.evals = history, evals
            self.history_version += 1

    # ------------------------------------------------------------------ evaluation & saving
    def run_comparison(self, episodes: int | None = None) -> list[dict] | None:
        """Greedy evaluation of the agent and the baselines on identical traffic (blocking).

        Returns None, and stores nothing, if the agent was trained further, reset or
        replaced in the meantime: the result would describe an agent that is gone.
        """
        agent, trained = self.agent, self.agent.episodes_trained
        controllers = {
            "Q-learning": self.agent_copy(),
            "Fixed-time": FixedTimeController(),
            "Queue-based": QueueBasedController(),
        }
        rows = compare(controllers, self.config, episodes)
        if self.agent is not agent or agent.episodes_trained != trained:
            return None
        self.comparison_rows = rows
        self.comparison_outdated = False
        self.history_version += 1
        return rows

    def save(self, name: str | None = None, notes: str = "") -> Path:
        cfg = self.config if not name else self.config.model_copy(update={"name": name})
        rows = [{k: v for k, v in r.items()} for r in self.history]
        return save_run(
            cfg,
            self.agent_copy(),
            rows,
            self.evals,
            self.comparison_rows,
            root=self.root,
            notes=notes,
        )

    def close(self) -> None:
        self.stop_training()
