"""Background training job: runs :func:`iter_training` in a separate process.

Pure-Python training holds the GIL. Running it in a thread would make the
animation and charts stutter, so a separate process is used instead (spawn
start method, which also works on Windows). The worker never touches the UI. It
sends plain messages through a queue:

    ("episode", row)       one training episode (EpisodeSummary.as_row())
    ("eval", row)          a periodic greedy evaluation
    ("snapshot", snap)     a copy of the agent (Q-table, visits, ε, RNG state)
    ("done", info)         {"episodes_completed": int, "cancelled": bool}
    ("error", traceback)   unexpected exception

This module deliberately does not import NiceGUI, so it stays cheap to import in
the child process. A thread backend exists for tests.
"""

from __future__ import annotations

import multiprocessing as mp
import queue as queue_mod
import threading
import time
import traceback
from typing import Any

from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.experiments import eval_summary_to_row
from rl_traffic_lab.training import (
    DoneEvent,
    EpisodeEvent,
    EvalEvent,
    RunControl,
    iter_training,
    make_agent,
)

SNAPSHOT_INTERVAL_S = 0.3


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
        control = RunControl(pause=pause, cancel=cancel)
        last_snapshot = time.perf_counter()
        for event in iter_training(cfg, agent, control=control):
            if isinstance(event, EpisodeEvent):
                out.put(("episode", event.summary.as_row()))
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
                target=training_worker,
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

    def start(self) -> None:
        self._runner.start()

    @property
    def paused(self) -> bool:
        return self.pause_flag.is_set()

    def pause(self) -> None:
        self.pause_flag.set()

    def resume(self) -> None:
        self.pause_flag.clear()

    def stop(self, timeout: float = 3.0) -> None:
        """Request cancellation and wait for the worker to exit (terminate if needed)."""
        self.cancel_flag.set()
        self.pause_flag.clear()
        self._runner.join(timeout)
        if self.backend == "process" and self._runner.is_alive():
            self._runner.terminate()

    @property
    def alive(self) -> bool:
        return self._runner.is_alive()

    def poll(self, max_items: int = 10_000) -> list[tuple[str, Any]]:
        """Drain up to ``max_items`` messages without blocking."""
        messages = []
        for _ in range(max_items):
            try:
                msg = self.queue.get_nowait()
            except queue_mod.Empty:
                break
            except (EOFError, OSError):  # pragma: no cover - queue closed
                break
            messages.append(msg)
            if msg[0] == "done":
                self.finished = True
                self.cancelled = bool(msg[1]["cancelled"])
            elif msg[0] == "error":
                self.finished = True
                self.error = msg[1]
        return messages
