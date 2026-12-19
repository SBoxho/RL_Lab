"""The background training job as a real process: it must stop fast and never be orphaned."""

from __future__ import annotations

import subprocess
import sys
import time

import pytest

from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.ui.session import LabSession
from rl_traffic_lab.ui.worker import TrainingJob

LONG = ExperimentConfig().with_updates(train={"num_episodes": 50_000, "eval_every": 0})


def wait_for(condition, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def session(tmp_path):
    s = LabSession(LONG, root=tmp_path)
    yield s
    s.close()


def test_stop_keeps_all_episodes_and_is_quick(session):
    session.start_training()
    assert wait_for(lambda: session.poll_training() and len(session.history) > 5)
    time.sleep(1.0)  # let messages pile up in the queue
    t0 = time.monotonic()
    session.stop_training()
    assert time.monotonic() - t0 < 1.5
    assert not session.training
    assert session.agent.episodes_trained == len(session.history) > 5


def test_stop_during_startup_does_not_wait():
    job = TrainingJob(LONG)
    job.start()
    t0 = time.monotonic()
    job.stop()
    assert time.monotonic() - t0 < 1.0
    assert job.finished and job.cancelled
    assert wait_for(lambda: not job.alive, 5)


def test_crashed_worker_is_reported(session):
    session.start_training()
    assert wait_for(lambda: session.poll_training() and len(session.history) > 2)
    session.job._runner.kill()
    assert wait_for(lambda: session.poll_training() >= 0 and session.job_error is not None, 10)
    assert "stopped unexpectedly" in session.job_error
    assert not session.training
    # Episodes that the last received Q-table does not contain are forgotten again.
    assert len(session.history) == session.agent.episodes_trained


APP = """
import sys, time
from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.ui.worker import TrainingJob

if __name__ == "__main__":
    job = TrainingJob(ExperimentConfig().with_updates(train={"num_episodes": 50_000}))
    job.start()
    while not job.poll():
        time.sleep(0.05)
    if sys.argv[1] == "paused":
        job.pause()
    print(job._runner.pid, flush=True)
    time.sleep(60)
"""


def is_running(pid: int) -> bool:
    if sys.platform == "win32":
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True
        )
        return str(pid) in out.stdout
    import os

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.parametrize("state", ["training", "paused"])
def test_worker_dies_with_a_killed_app(tmp_path, state):
    script = tmp_path / "app.py"
    script.write_text(APP, encoding="utf-8")
    app = subprocess.Popen([sys.executable, str(script), state], stdout=subprocess.PIPE, text=True)
    pid = int(app.stdout.readline())
    assert is_running(pid)
    app.kill()
    app.wait(10)
    assert wait_for(lambda: not is_running(pid), 10)
