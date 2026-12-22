"""Dashboard session logic (no browser needed)."""

from __future__ import annotations

import time

import numpy as np
import pytest

from rl_traffic_lab.agents.baselines import make_baselines
from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.experiments import load_run
from rl_traffic_lab.training import EpisodeEvent, iter_training, make_agent, train
from rl_traffic_lab.ui import session as session_module
from rl_traffic_lab.ui.session import LabSession, Mode, available_modes


@pytest.fixture
def cfg() -> ExperimentConfig:
    return ExperimentConfig().with_updates(
        sim={"episode_duration": 200},
        train={
            "num_episodes": 6,
            "eval_every": 3,
            "eval_episodes_during_training": 1,
            "eval_episodes": 2,
        },
    )


def play_episode(session: LabSession) -> int:
    ticks = 0
    while session.live.tick() is not None:
        ticks += 1
    return ticks


def test_live_tick_advances_one_second(cfg, tmp_path):
    s = LabSession(cfg, root=tmp_path, job_backend="thread")
    for t in range(1, 12):
        s.live.tick()
        assert s.live.time == t
    assert s.live.current_decision is not None
    assert play_episode(s) == cfg.sim.episode_duration - 11
    assert s.live.episode_done and s.live.tick() is None


def test_learn_live_equals_fast_training(cfg, tmp_path):
    """Watching episodes in LEARN mode must update the agent exactly like iter_training."""
    s = LabSession(cfg, root=tmp_path, job_backend="thread")
    for _ in range(2):
        play_episode(s)
        s.live.reset_episode()
    assert s.agent.episodes_trained == 2
    assert [r["source"] for r in s.history] == ["live", "live"]
    # Reference: the same configuration trained headlessly, stopped after two episodes.
    agent = make_agent(cfg)
    reference = []
    for event in iter_training(cfg, agent):
        if isinstance(event, EpisodeEvent):
            reference.append(event.summary)
            if len(reference) == 2:
                break
    assert np.array_equal(s.agent.q, agent.q)
    assert [r["mean_wait"] for r in s.history] == [e.metrics.mean_wait for e in reference]
    assert [r["policy_changes"] for r in s.history] == [e.policy_changes for e in reference]


def test_decision_records_match_agent_updates(cfg, tmp_path):
    s = LabSession(cfg, root=tmp_path, job_backend="thread")
    s.live.run_until_decision()
    d = s.live.current_decision
    assert d is not None and d.record is not None
    rec = d.record
    assert s.agent.q[rec.state, rec.action] == pytest.approx(rec.q_after[rec.action])
    assert rec.q_after[rec.action] - rec.q_before[rec.action] == pytest.approx(
        rec.learning_rate * rec.td_error
    )
    assert d.reward_sum == pytest.approx(rec.reward_sum)
    assert d.as_table_row()["td_error"] == round(rec.td_error, 3)


def test_watch_modes_do_not_learn(cfg, tmp_path):
    s = LabSession(cfg, root=tmp_path, job_backend="thread")
    for mode in (m for m in available_modes(s.config) if m is not Mode.LEARN):
        s.live.set_mode(mode)
        q = s.agent.q.copy()
        play_episode(s)
        assert np.array_equal(q, s.agent.q)
        assert s.agent.episodes_trained == 0
    assert s.history == []


def test_watch_mode_replays_evaluation_traffic(cfg, tmp_path):
    s = LabSession(cfg, root=tmp_path, job_backend="thread")
    s.live.set_mode(Mode.FIXED)
    play_episode(s)
    first = s.live.env.episode_metrics()
    s.live.reset_episode()
    play_episode(s)
    assert s.live.env.episode_metrics() == first
    s.live.reset_episode(next_traffic=True)
    assert s.live.watch_seed_index == 1


def test_fast_training_job_thread_backend(cfg, tmp_path):
    s = LabSession(cfg, root=tmp_path, job_backend="thread")
    s.start_training()
    assert s.live.mode is Mode.GREEDY
    deadline = time.time() + 30
    while s.training and time.time() < deadline:
        s.poll_training()
        time.sleep(0.02)
    s.poll_training()
    assert not s.training
    assert s.agent.episodes_trained == 6
    assert [r["episode"] for r in s.history] == list(range(6))
    assert [e["episode"] for e in s.evals] == [3, 6]
    reference = train(cfg)
    assert np.array_equal(s.agent.q, reference.agent.q)
    with pytest.raises(RuntimeError):
        s.start_training()  # all configured episodes are done


def test_pause_and_stop_training(cfg, tmp_path):
    s = LabSession(
        cfg.with_updates(train={"num_episodes": 500}), root=tmp_path, job_backend="thread"
    )
    s.start_training()
    s.pause_training()
    time.sleep(0.2)
    s.poll_training()
    n = len(s.history)
    time.sleep(0.3)
    s.poll_training()
    assert len(s.history) <= n + 1  # at most the episode in flight finishes
    s.resume_training()
    time.sleep(0.2)
    s.stop_training()
    assert s.job is None and not s.training
    assert s.agent.episodes_trained == len(s.history) < 500


def test_apply_config_resets_everything(cfg, tmp_path):
    s = LabSession(cfg, root=tmp_path, job_backend="thread")
    play_episode(s)
    assert s.history
    s.apply_config(cfg.with_updates(agent={"learning_rate": 0.5}))
    assert s.history == [] and s.agent.episodes_trained == 0
    assert s.agent.cfg.learning_rate == 0.5
    assert np.all(s.agent.q == 0)


def test_sessions_are_isolated(cfg, tmp_path):
    a = LabSession(cfg, root=tmp_path, job_backend="thread")
    b = LabSession(cfg, root=tmp_path, job_backend="thread")
    play_episode(a)
    assert b.agent.episodes_trained == 0 and b.history == []
    assert a.agent is not b.agent and a.decisions is not b.decisions


def test_comparison_and_save(cfg, tmp_path):
    s = LabSession(cfg, root=tmp_path, job_backend="thread")
    play_episode(s)
    q = s.agent.q.copy()
    rows = s.run_comparison(2)
    assert {r["controller"] for r in rows} == {"Q-learning", *make_baselines(cfg)}
    assert np.array_equal(q, s.agent.q)
    path = s.save("ui run", notes="hello")
    assert (path / "comparison.csv").exists() and (path / "agent.npz").exists()


# ----------------------------------------------------------------- whole episodes only
@pytest.mark.parametrize("leave", ["restart", "mode", "fast", "save"])
def test_abandoned_training_episode_leaves_no_trace(cfg, tmp_path, leave):
    """Only complete episodes may change the agent, whichever way an episode is left."""
    s = LabSession(cfg, root=tmp_path, job_backend="thread")
    play_episode(s)
    s.live.reset_episode()
    for _ in range(60):
        s.live.tick()
    assert s.agent.updates > s.agent_copy().updates  # the partial episode did teach something
    if leave == "restart":
        s.live.reset_episode()
    elif leave == "mode":
        s.live.set_mode(Mode.GREEDY)
    elif leave == "fast":
        s.start_training()
        deadline = time.time() + 30
        while s.training and time.time() < deadline:
            s.poll_training()
            time.sleep(0.02)
        assert np.array_equal(s.agent.q, train(cfg).agent.q)
        return
    else:
        saved = load_run(s.save("partial")).load_agent()
        assert saved.episodes_trained == 1 and saved.updates < s.agent.updates
        return
    assert s.decisions[0].undone is False and s.decisions[-1].undone is True
    s.live.set_mode(Mode.LEARN)
    play_episode(s)
    agent = make_agent(cfg)
    for i, _ in enumerate(e for e in iter_training(cfg, agent) if isinstance(e, EpisodeEvent)):
        if i == 1:
            break
    assert s.agent.episodes_trained == 2
    assert np.array_equal(s.agent.q, agent.q)


def test_live_training_ends_with_a_final_evaluation(cfg, tmp_path):
    cfg = cfg.with_updates(train={"num_episodes": 2, "eval_every": 10})
    s = LabSession(cfg, root=tmp_path, job_backend="thread")
    play_episode(s)
    assert s.evals == []
    s.live.reset_episode()
    play_episode(s)
    assert [e["episode"] for e in s.evals] == [2]


# ----------------------------------------------------------------- evaluation results
def test_comparison_is_dropped_once_the_agent_learns_more(cfg, tmp_path):
    s = LabSession(cfg, root=tmp_path, job_backend="thread")
    play_episode(s)
    s.run_comparison(2)
    s.live.reset_episode()
    play_episode(s)
    assert s.comparison_rows is None and s.comparison_outdated
    assert not (s.save() / "comparison.csv").exists()
    s.run_comparison(2)
    assert s.comparison_rows and not s.comparison_outdated


def test_comparison_of_a_replaced_agent_is_discarded(cfg, tmp_path, monkeypatch):
    s = LabSession(cfg, root=tmp_path, job_backend="thread")

    def compare_while_user_resets(*args):
        s.reset_agent()
        return [{"controller": "Q-learning"}]

    monkeypatch.setattr(session_module, "compare", compare_while_user_resets)
    assert s.run_comparison(2) is None
    assert s.comparison_rows is None


def test_loaded_run_is_watched_not_trained(cfg, tmp_path):
    s = LabSession(cfg, root=tmp_path, job_backend="thread")
    play_episode(s)
    s.run_comparison(2)
    run = load_run(s.save("first"))
    other = LabSession(root=tmp_path, job_backend="thread")
    for _ in range(40):
        other.live.tick()  # a half-finished episode of another agent must not leak in
    other.load_run(run)
    assert other.live.mode is Mode.GREEDY
    play_episode(other)
    assert np.array_equal(other.agent.q, s.agent.q)
    assert other.agent.episodes_trained == 1 and len(other.history) == 1
    assert other.comparison_rows
    # Learning on from a loaded run continues exactly where the original left off.
    for session in (s, other):
        session.live.set_mode(Mode.LEARN)
        play_episode(session)
    assert np.array_equal(other.agent.q, s.agent.q)
