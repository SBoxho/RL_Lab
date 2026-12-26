"""Learning race: two to four agents learn at the same time, each with its own settings.

Plain Python, no NiceGUI. Every racer is trained by a :class:`TrainingJob`, so each one has a
process of its own. All of them train on the same cars for the same number of episodes. What a
racer changes is how it learns (``agent``), what it is rewarded for (``reward``) or only its luck.

Rewards cannot be compared between agents that are rewarded for different things. So the race goes
by the waiting time in *test drives*: from time to time every agent drives the same held-out
traffic, without exploring or learning. When all have finished, an :class:`Exam` with more rounds
decides (see tournament.py), because a single test drive is partly luck.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from rl_traffic_lab.agents.baselines import make_baselines
from rl_traffic_lab.agents.q_learning import QLearningAgent
from rl_traffic_lab.config import ExperimentConfig, LearningRateSchedule, Sight
from rl_traffic_lab.evaluation import evaluate
from rl_traffic_lab.replay import Checkpoint
from rl_traffic_lab.sim.arrivals import Stream, make_rng
from rl_traffic_lab.tournament import Championship
from rl_traffic_lab.training import make_agent
from rl_traffic_lab.ui.worker import TrainingJob

MIN_RACERS, MAX_RACERS = 2, 4
TEST_DRIVES = 20  # how many tests are spread over the training
TEST_EPISODES = 5  # episodes in each test
RULE = "Max-pressure"  # the simple rule that the agents are measured against


@dataclass(frozen=True)
class Racer:
    """One entrant: what it changes, compared with the Experiment Lab."""

    name: str
    agent: dict[str, Any] = field(default_factory=dict)
    reward: dict[str, Any] = field(default_factory=dict)
    luck: int = 0  # which coin flips it explores with. 0 = those of a normal training

    def config(self, base: ExperimentConfig, episodes: int) -> ExperimentConfig:
        """Its full settings. Raises ValueError if they do not fit together."""
        return base.with_updates(
            name=f"race {self.name}",
            agent=self.agent,
            reward=self.reward,
            train={
                "num_episodes": episodes,
                "eval_every": max(1, round(episodes / TEST_DRIVES)),
                "eval_episodes_during_training": TEST_EPISODES,
            },
        )


_CONSTANT = {"learning_rate_schedule": "constant"}
_EXPLORE = {"epsilon_schedule": "linear", "epsilon_decay_fraction": 0.6}
_SHRINKING = {
    "learning_rate": 0.5,
    "learning_rate_schedule": "visits",
    "learning_rate_decay": 0.8,
    "learning_rate_min": 0.01,
}

# Question -> the racers that answer it. Each sets everything that its question is about.
LINEUPS: dict[str, tuple[Racer, ...]] = {
    "How big should the learning steps be?": (
        Racer("Small steps", {"learning_rate": 0.03} | _CONSTANT),
        Racer("Medium steps", {"learning_rate": 0.2} | _CONSTANT),
        Racer("Big steps", {"learning_rate": 0.6} | _CONSTANT),
    ),
    "How much should an agent explore?": (
        Racer("Hardly explores", {"epsilon_start": 0.2, "epsilon_min": 0.01} | _EXPLORE),
        Racer("Explores less and less", {"epsilon_start": 1.0, "epsilon_min": 0.05} | _EXPLORE),
        Racer("Never stops exploring", {"epsilon_start": 1.0, "epsilon_min": 0.3} | _EXPLORE),
    ),
    "What should an agent see?": (
        Racer("Sees halted cars", {"sees": "halted", "learning_rate": 0.2} | _CONSTANT),
        Racer("Sees all cars", {"sees": "all_cars", "learning_rate": 0.2} | _CONSTANT),
        Racer("Sees all, steps shrink", {"sees": "all_cars"} | _SHRINKING),
    ),
    "How far should an agent look ahead?": (
        Racer("Lives in the moment", {"discount_factor": 0.5}),
        Racer("Looks 20 s ahead", {"discount_factor": 0.95}),
        Racer("Looks 100 s ahead", {"discount_factor": 0.99}),
    ),
    "What should an agent be rewarded for?": (
        Racer("Short queues", reward={"kind": "congestion"}),
        Racer("Many cars through", reward={"kind": "throughput"}),
        Racer("A bit of everything", reward={"kind": "balanced"}),
    ),
    "How much is luck? (four equal agents)": tuple(
        Racer(f"Twin {k + 1}", luck=k) for k in range(4)
    ),
}

SIGHT_TEXT = {Sight.HALTED: "sees halted cars", Sight.ALL_CARS: "sees all cars"}


def traits(cfg: ExperimentConfig) -> dict[str, str]:
    """The settings a racer can change, in words."""
    a = cfg.agent
    shrinks = a.learning_rate_schedule is LearningRateSchedule.VISITS
    return {
        "sees": SIGHT_TEXT[a.sees],
        "steps": f"learning rate α {a.learning_rate:g}" + (", shrinking" if shrinks else ""),
        "explores": f"exploration ε {a.epsilon_start:g} → {a.epsilon_min:g}",
        "ahead": f"look-ahead γ {a.discount_factor:g}",
        "reward": f"rewarded for {cfg.reward.kind.value}",
    }


def differences(configs: Sequence[ExperimentConfig]) -> list[str]:
    """For each racer, the settings in which the field is not all the same."""
    all_traits = [traits(cfg) for cfg in configs]
    varied = [key for key in all_traits[0] if len({t[key] for t in all_traits}) > 1]
    return [
        " · ".join(t[key] for key in varied) or "same settings, only its luck differs"
        for t in all_traits
    ]


@dataclass
class Entry:
    """One racer on the track, with everything its training has reported."""

    racer: Racer
    config: ExperimentConfig
    slot: int  # its colour: a slot of theme.SERIES
    agent: QLearningAgent = field(init=False)
    job: TrainingJob | None = None
    history: list[dict] = field(default_factory=list)  # one row per training episode
    evals: list[dict] = field(default_factory=list)  # one row per test drive
    checkpoints: list[Checkpoint] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.agent = make_agent(self.config)
        if self.racer.luck:
            seed = self.config.train.seed
            self.agent.rng = make_rng(seed, Stream.EXPLORATION, self.racer.luck)
        self.checkpoints.append(Checkpoint.of(self.agent))

    @property
    def episodes(self) -> int:
        return len(self.history)

    @property
    def training(self) -> bool:
        return self.job is not None and not self.job.finished

    @property
    def finished(self) -> bool:
        return not self.training and self.agent.episodes_trained >= self.config.train.num_episodes


class Exam:
    """The final: many rounds for all trained agents and the rule, played in a thread."""

    def __init__(self, cfg: ExperimentConfig, controllers: Sequence[Any], rounds: int) -> None:
        self.cup = Championship(cfg, controllers, rounds)
        self.error: Exception | None = None
        self._cancel = threading.Event()
        self._thread = threading.Thread(target=self._play, daemon=True, name="rl-traffic-exam")

    def start(self) -> None:
        self._thread.start()

    def _play(self) -> None:
        try:
            while not self._cancel.is_set() and self.cup.play_round():
                pass
        except Exception as err:  # pragma: no cover - surfaced to the UI instead
            self.error = err

    def cancel(self) -> None:
        self._cancel.set()

    @property
    def done(self) -> bool:
        return self.cup.done


class LearningRace:
    """Trains all racers at the same time and collects what they report."""

    def __init__(
        self,
        base: ExperimentConfig,
        racers: Sequence[Racer],
        episodes: int,
        *,
        slots: Sequence[int] | None = None,
        backend: str = "process",
    ) -> None:
        if not MIN_RACERS <= len(racers) <= MAX_RACERS:
            raise ValueError(f"a learning race needs {MIN_RACERS} to {MAX_RACERS} agents")
        if len({r.name.casefold() for r in racers}) != len(racers):
            raise ValueError("every agent needs a name of its own")
        self.base = base
        self.episodes = episodes
        self.entries = [
            Entry(racer, racer.config(base, episodes), slot)
            for racer, slot in zip(racers, slots or range(len(racers)), strict=True)
        ]
        self.backend = backend
        self.untrained_wait = 0.0  # the common starting point: before training, all are equal
        self.rule_wait = 0.0  # what the rule achieves in the same test drives
        self.prepared = False
        self.stopped = False
        self.error: str | None = None
        self.exam: Exam | None = None
        self.version = 0  # bumps whenever there is something new to show

    # ------------------------------------------------------------------ control
    def prepare(self) -> None:
        """Measure where the agents start and what the rule achieves. Takes a moment."""
        cfg = self.entries[0].config

        def test_wait(controller: Any) -> float:
            results = evaluate(controller, cfg, TEST_EPISODES)
            return sum(m.mean_wait for m in results) / len(results)

        self.untrained_wait = test_wait(make_agent(cfg))
        self.rule_wait = test_wait(make_baselines(cfg)[RULE])
        self.prepared = True

    def start(self) -> None:
        if self.stopped:  # closed while it was being prepared
            return
        for entry in self.entries:
            entry.job = TrainingJob(entry.config, entry.agent.snapshot(), backend=self.backend)
            entry.job.start()

    def pause(self) -> None:
        for entry in self.entries:
            if entry.job is not None:
                entry.job.pause()

    def resume(self) -> None:
        for entry in self.entries:
            if entry.job is not None:
                entry.job.resume()

    def stop(self) -> None:
        """End the race early. What has been learned so far stays visible."""
        self.stopped = self.stopped or not self.complete
        jobs = [entry.job for entry in self.entries if entry.job is not None]
        for job in jobs:
            job.cancel_flag.set()  # all at once, so that nobody waits for the others
        for job in jobs:
            if not job.finished:
                job.stop()
        for entry in self.entries:
            self._collect(entry)
        self.version += 1

    def close(self) -> None:
        self.stop()
        if self.exam is not None:
            self.exam.cancel()

    # ------------------------------------------------------------------ state
    @property
    def training(self) -> bool:
        return any(entry.training for entry in self.entries)

    @property
    def paused(self) -> bool:
        return any(e.training and e.job.paused for e in self.entries)

    @property
    def complete(self) -> bool:
        """Every agent has been trained to the end."""
        return all(entry.finished for entry in self.entries)

    @property
    def common_episodes(self) -> int:
        """How far the slowest racer is. Up to here everybody can be compared."""
        n = min(entry.episodes for entry in self.entries)
        due = n // self.test_every * self.test_every if n < self.episodes else n
        tested = min((e.evals[-1]["episode"] if e.evals else 0) for e in self.entries)
        return n if tested >= due else max(tested, due - 1)  # its test drive is still under way

    @property
    def test_every(self) -> int:
        return self.entries[0].config.train.eval_every

    def tests(self, i: int, until: float) -> list[tuple[int, float]]:
        """(episode, mean wait) of racer ``i``'s test drives up to episode ``until``."""
        rows = self.entries[i].evals
        return [(0, self.untrained_wait)] + [
            (int(r["episode"]), float(r["mean_wait"])) for r in rows if r["episode"] <= until
        ]

    # ------------------------------------------------------------------ progress
    def poll(self) -> None:
        """Collect what the workers have reported. Starts the exam when all are ready."""
        for entry in self.entries:
            self._collect(entry)
        if self.error and self.training:
            self.stop()
        if self.exam is None and self.complete and not self.error:
            cfg = self.entries[0].config
            controllers = [*self.agents(), make_baselines(cfg)[RULE]]
            self.exam = Exam(cfg, controllers, max(2, cfg.train.eval_episodes))
            self.exam.start()
            self.version += 1

    def _collect(self, entry: Entry) -> None:
        for kind, payload in entry.job.poll() if entry.job is not None else ():
            if kind == "episode":
                entry.history.append(payload)
            elif kind == "eval":
                entry.evals.append(payload)
            elif kind == "checkpoint":
                entry.checkpoints.append(payload)
            elif kind == "snapshot":
                entry.agent.load_snapshot(payload)
            elif kind == "error":
                self.error = payload
            self.version += 1

    def agents(self) -> list[QLearningAgent]:
        """Independent copies of the agents as they are now."""
        copies = []
        for entry in self.entries:
            agent = make_agent(entry.config)
            agent.load_snapshot(entry.agent.snapshot())
            copies.append(agent)
        return copies
