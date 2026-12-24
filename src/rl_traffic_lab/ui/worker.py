"""Background training job: runs :func:`iter_training` in a separate process.

Pure-Python training holds the GIL. Running it in a thread would make the
animation and charts stutter, so a separate process is used instead (spawn
start method, which also works on Windows). The worker never touches the UI. It
sends plain messages through a queue:

    ("ready", None)        the worker is up and about to train
    ("episode", row)       one training episode (EpisodeSummary.as_row())
    ("eval", row)          a periodic greedy evaluation
    ("checkpoint", cp)     the agent at a stage that the learning replay keeps (Checkpoint)
    ("snapshot", snap)     a copy of the agent (Q-table, visits, ε, RNG state)
    ("done", info)         {"episodes_completed": int, "cancelled": bool}
    ("error", traceback)   unexpected exception

This module deliberately does not import NiceGUI, so it stays cheap to import in
the child process. A thread backend exists for tests.

A worker never outlives the app: it exits by itself when its parent process is gone.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue as queue_mod
import threading
import time
import traceback
from typing import Any

from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.experiments import eval_summary_to_row
from rl_traffic_lab.replay import CheckpointRecorder
from rl_traffic_lab.training import (
    DoneEvent,
    EpisodeEvent,
    EvalEvent,
    RunControl,
    iter_training,
    make_agent,
)

SNAPSHOT_INTERVAL_S = 0.3


def _exit_with_parent() -> None:
    """Kill this process as soon as the app is gone, even if it crashed or was killed."""
    parent = mp.parent_process()
    if parent is not None:
        parent.join()
        os._exit(1)


def _process_main(*args: Any) -> None:
    threading.Thread(target=_exit_with_parent, daemon=True).start()
    training_worker(*args)


def training_worker(
    cfg_json: str,
    snapshot: dict | None,
    out: Any,
    pause: Any,
    cancel: Any,
    snapshot_interval: float = SNAPSHOT_INTERVAL_S,
) -> None:
    """Entry point of the worker (process or thread)."""
    try:
        cfg = ExperimentConfig.model_validate_json(cfg_json)
        agent = make_agent(cfg)
        if snapshot is not None:
            agent.load_snapshot(snapshot)
        recorder = CheckpointRecorder(cfg.train.num_episodes)
        control = RunControl(pause=pause, cancel=cancel)
        last_snapshot = time.perf_counter()
        out.put(("ready", None))
        for event in iter_training(cfg, agent, control=control):
            if isinstance(event, EpisodeEvent):
                out.put(("episode", event.summary.as_row()))
                if (checkpoint := recorder.record(agent)) is not None:
                    out.put(("checkpoint", checkpoint))
                now = time.perf_counter()
                if now - last_snapshot >= snapshot_interval:
                    out.put(("snapshot", agent.snapshot()))
                    last_snapshot = now
            elif isinstance(event, EvalEvent):
                out.put(("eval", eval_summary_to_row(event.episode, event.summary)))
            elif isinstance(event, DoneEvent):
                out.put(("snapshot", agent.snapshot()))
                out.put(
                    (
                        "done",
                        {
                            "episodes_completed": event.episodes_completed,
                            "cancelled": event.cancelled,
                        },
                    )
                )
    except Exception:  # pragma: no cover - surfaced to the UI instead
        out.put(("error", traceback.format_exc()))


class TrainingJob:
    """Owns one training run. ``backend`` is "process" (default) or "thread"."""

    def __init__(
        self, cfg: ExperimentConfig, snapshot: dict | None = None, backend: str = "process"
    ) -> None:
        self.backend = backend
        if backend == "process":
            ctx = mp.get_context("spawn")
            self.queue: Any = ctx.Queue()
            self.pause_flag: Any = ctx.Event()
            self.cancel_flag: Any = ctx.Event()
            self._runner: Any = ctx.Process(
                target=_process_main,
                args=(
                    cfg.model_dump_json(),
                    snapshot,
                    self.queue,
                    self.pause_flag,
                    self.cancel_flag,
                ),
                daemon=True,
                name="rl-traffic-training",
            )
        elif backend == "thread":
            self.queue = queue_mod.Queue()
            self.pause_flag = threading.Event()
            self.cancel_flag = threading.Event()
            self._runner = threading.Thread(
                target=training_worker,
                args=(
                    cfg.model_dump_json(),
                    snapshot,
                    self.queue,
                    self.pause_flag,
                    self.cancel_flag,
                ),
                daemon=True,
            )
        else:
            raise ValueError(f"unknown backend {backend!r}")
        self.finished = False
        self.cancelled = False
        self.error: str | None = None
        self._ready = False
        self._started = False
        self._backlog: list[tuple[str, Any]] = []  # received, not yet returned by poll()

    def start(self) -> None:
        self._runner.start()
        self._started = True

    @property
    def paused(self) -> bool:
        return self.pause_flag.is_set()

    def pause(self) -> None:
        self.pause_flag.set()

    def resume(self) -> None:
        self.pause_flag.clear()

    def stop(self, timeout: float = 3.0) -> None:
        """Request cancellation and wait for the worker to finish (terminate if needed).

        Messages are drained while waiting: a process cannot exit while its queue is full.
        """
        self.cancel_flag.set()
        self.pause_flag.clear()
        deadline = time.monotonic() + timeout
        while not self.finished and self.alive and time.monotonic() < deadline:
            self._drain()
            if self.backend == "process" and not self._ready:
                break  # still importing: nothing has been trained, so nothing is lost
            time.sleep(0.01)
        self._drain()
        if self.backend == "process" and not self.finished and self.alive:
            self._runner.terminate()
        if not self.finished:
            self.finished = self.cancelled = True

    @property
    def alive(self) -> bool:
        return self._runner.is_alive()

    def poll(self, max_items: int = 10_000) -> list[tuple[str, Any]]:
        """Return up to ``max_items`` new messages without blocking.

        If the worker died without a word, the last message is an "error".
        """
        dead = self._started and not self.alive  # checked first: what it sent is in the queue
        drained = self._drain(max_items)
        if dead and drained and not self.finished:
            code = getattr(self._runner, "exitcode", None)
            self.finished = True
            self.error = f"The training process stopped unexpectedly (exit code {code})."
            self._backlog.append(("error", self.error))
        messages, self._backlog = self._backlog, []
        return messages

    def _drain(self, max_items: int = 10_000) -> bool:
        """Move messages from the queue to the backlog. True if the queue is now empty."""
        for _ in range(max_items):
            try:
                msg = self.queue.get_nowait()
            except queue_mod.Empty:
                return True
            except (EOFError, OSError):  # pragma: no cover - queue closed
                return True
            self._ready = True
            self._backlog.append(msg)
            if msg[0] == "done":
                self.finished = True
                self.cancelled = bool(msg[1]["cancelled"])
            elif msg[0] == "error":
                self.finished = True
                self.error = msg[1]
        return False
