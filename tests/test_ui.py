"""The NiceGUI page, driven in-process by NiceGUI's simulated user (no browser).

These tests build the real page with a small, fast experiment and check that the
controls drive the real simulator and agent.
"""

from __future__ import annotations

import asyncio

import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.ui import app as app_module
from rl_traffic_lab.ui.session import LabSession

pytestmark = pytest.mark.ui


@pytest.fixture
def small_cfg() -> ExperimentConfig:
    return ExperimentConfig().with_updates(
        sim={"episode_duration": 120},
        train={
            "num_episodes": 4,
            "eval_every": 2,
            "eval_episodes_during_training": 1,
            "eval_episodes": 2,
        },
    )


@pytest.fixture
def sessions(monkeypatch, tmp_path, small_cfg) -> list[LabSession]:
    """Make the page build its LabSession on a temp folder with a thread backend."""
    created: list[LabSession] = []

    def factory() -> LabSession:
        s = LabSession(small_cfg, root=tmp_path, job_backend="thread")
        created.append(s)
        return s

    monkeypatch.setattr(app_module, "LabSession", factory)
    return created


async def test_page_renders_all_tabs(sessions):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        await user.should_see("RL Traffic Lab")
        for tab in ("Live Lab", "Training", "Policy & decisions", "Experiment Lab", "Compare runs"):
            await user.should_see(tab)
        await user.should_see("waiting for first decision")
    assert len(sessions) == 1


async def test_decision_button_runs_one_real_q_learning_decision(sessions):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        session = sessions[0]
        assert session.live.time == 0
        user.find(kind=ui.button, content="Decision").click()
        await asyncio.sleep(0.05)
        # A full decision interval was simulated and learnt from.
        assert len(session.decisions) == 1
        assert session.live.time >= session.config.sim.decision_interval
        assert session.agent.updates == 1
        await user.should_not_see("waiting for first decision")


async def test_fast_training_runs_to_completion(sessions):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        session = sessions[0]
        user.find(kind=ui.button, content="Start training").click()
        for _ in range(200):
            await asyncio.sleep(0.05)
            session.poll_training()
            if session.job is not None and session.job.finished:
                break
        session.poll_training()
        assert session.agent.episodes_trained == session.config.train.num_episodes
        assert len(session.history) == session.config.train.num_episodes
