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


@pytest.fixture
def contexts(monkeypatch, sessions) -> list[app_module.PageContext]:
    created: list[app_module.PageContext] = []

    class Recorded(app_module.PageContext):
        def __init__(self, session) -> None:
            super().__init__(session)
            created.append(self)

    monkeypatch.setattr(app_module, "PageContext", Recorded)
    return created


async def test_choosing_a_policy_slice_stops_following_the_live_state(contexts):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        policy = contexts[0].policy
        assert policy.follow
        policy.axis_toggle.set_value(1)  # the live state is NS green
        policy.refresh(force=True)
        assert policy.axis == 1 and policy.axis_toggle.value == 1
        assert not policy.follow and not policy.follow_switch.value
        policy.follow_switch.set_value(True)
        assert policy.axis == 0 and policy.axis_toggle.value == 0 and policy.follow


async def test_policy_view_adapts_to_an_agent_with_other_bins(contexts, small_cfg):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        ctx.policy.selected = (5, 5)
        ctx.policy.age_toggle.set_value(2)
        cfg = small_cfg.with_updates(agent={"queue_bins": (0, 1, 4), "green_age_bins": (0, 10)})
        ctx.session.apply_config(cfg)
        ctx.on_config_applied()
        assert ctx.policy.selected is None
        assert list(ctx.policy.age_toggle.options) == [0, 1]
        assert ctx.policy.age_bin == 0


async def test_cleared_field_is_reported_not_ignored(contexts):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        lab = contexts[0].lab
        lab.inputs[("agent", "learning_rate")].set_value(None)
        assert lab.pending.text == "Invalid: agent.learning_rate: enter a value"
        assert not lab.apply_btn.enabled
        lab.revert()
        assert "No pending changes" in lab.pending.text


async def test_loading_a_run_shows_greedy_mode(contexts):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        while ctx.session.live.tick() is not None:
            pass
        path = ctx.session.save("demo")
        ctx.compare.refresh_runs()
        ctx.compare.table.selected = [{"run": path.name}]
        with ctx.compare.table:
            ctx.compare.load_into_session()
        assert ctx.session.live.mode.value == ctx.live.mode_select.value == "greedy"
        assert ctx.session.agent.episodes_trained == 1
