"""Learning replay: which stages are kept, that they are real, and that they can be replayed."""

from __future__ import annotations

import time

import numpy as np
import pytest

from rl_traffic_lab.cli import run_training
from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.evaluation import evaluate
from rl_traffic_lab.experiments import load_run
from rl_traffic_lab.replay import (
    Checkpoint,
    checkpoint_episodes,
    checkpoint_step,
    compare_stages,
    load_checkpoints,
    play_until,
    save_checkpoints,
)
from rl_traffic_lab.training import EpisodeEvent, iter_training, make_agent
from rl_traffic_lab.ui.charts import stage_chart
from rl_traffic_lab.ui.session import LabSession, Mode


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


def play_episode(session: LabSession) -> None:
    while session.live.tick() is not None:
        pass


def train_fast(session: LabSession) -> None:
    session.start_training()
    deadline = time.time() + 30
    while session.training and time.time() < deadline:
        session.poll_training()
        time.sleep(0.02)
    session.poll_training()
    assert not session.training


def stages_of(session: LabSession) -> list[int]:
    return [c.episode for c in session.learning_stages()]


def reference_agents(cfg: ExperimentConfig) -> dict[int, np.ndarray]:
    """The Q-table after every single episode, from plain training."""
    agent = make_agent(cfg)
    tables = {0: agent.q.copy()}
    for event in iter_training(cfg, agent):
        if isinstance(event, EpisodeEvent):
            tables[agent.episodes_trained] = agent.q.copy()
    return tables


# ----------------------------------------------------------------- which stages are kept
@pytest.mark.parametrize("n", [1, 2, 7, 60, 61, 137, 300, 1000, 5000, 100_000])
def test_kept_stages_are_few_and_cover_the_training(n):
    stages = checkpoint_episodes(n)
    assert stages[0] == 0 and stages[-1] == n
    assert list(stages) == sorted(set(stages))
    assert len(stages) <= 70


def test_kept_stages_are_dense_at_the_start_and_then_round():
    assert checkpoint_step(300) == 5 and checkpoint_step(1000) == 25
    assert checkpoint_episodes(300)[:7] == (0, 1, 2, 3, 5, 10, 15)
    assert checkpoint_episodes(1000)[:9] == (0, 1, 2, 3, 5, 10, 15, 25, 50)
    # The default periodic evaluations fall on kept stages.
    assert set(range(25, 1001, 25)) <= set(checkpoint_episodes(1000))


# ----------------------------------------------------------------- they are the real agent
def test_fast_training_keeps_the_real_q_tables(cfg, tmp_path):
    s = LabSession(cfg, root=tmp_path, job_backend="thread")
    assert stages_of(s) == [0]
    train_fast(s)
    assert stages_of(s) == list(range(7))
    tables = reference_agents(cfg)
    for stage in s.learning_stages():
        assert np.array_equal(stage.q, tables[stage.episode])


def test_live_learning_keeps_the_same_stages(cfg, tmp_path):
    s = LabSession(cfg, root=tmp_path, job_backend="thread")
    tables = reference_agents(cfg)
    for _ in range(2):
        play_episode(s)
        s.live.reset_episode()
    s.live.tick()  # an unfinished episode is not a stage
    assert stages_of(s) == [0, 1, 2]
    train_fast(s)  # continue in the background
    assert stages_of(s) == list(range(7))
    assert all(np.array_equal(c.q, tables[c.episode]) for c in s.learning_stages())


def test_the_newest_agent_is_always_the_last_stage(cfg, tmp_path):
    cfg = cfg.with_updates(train={"num_episodes": 300, "eval_every": 0})
    s = LabSession(cfg, root=tmp_path, job_backend="thread")
    for _ in range(4):
        play_episode(s)
        s.live.reset_episode()
    s.live.run_until_decision()
    assert [c.episode for c in s.checkpoints] == [0, 1, 2, 3]
    newest = s.learning_stages()[-1]
    assert newest.episode == 4  # not one of the regular stages, and without the open episode
    assert np.array_equal(newest.q, s.agent_copy().q)


def test_stages_are_forgotten_with_the_agent(cfg, tmp_path):
    s = LabSession(cfg, root=tmp_path, job_backend="thread")
    train_fast(s)
    s.agent.episodes_trained = 3  # as after a worker that died: the later episodes are lost
    s._drop_unsaved_rows()
    assert [c.episode for c in s.checkpoints] == [0, 1, 2, 3]
    s.reset_agent()
    assert stages_of(s) == [0] and not s.checkpoints[0].visits.any()


def test_a_stage_is_independent_of_later_learning(cfg):
    agent = make_agent(cfg)
    stage = Checkpoint.of(agent)
    for _ in iter_training(cfg, agent):
        pass
    assert agent.visits.any() and not stage.visits.any()
    copy = stage.agent(like=agent)
    copy.q[0, 0] = 99
    assert stage.q[0, 0] != 99


# ----------------------------------------------------------------- replaying
def test_replayed_episode_has_the_metrics_of_the_evaluation(cfg):
    agent = make_agent(cfg)
    for _ in iter_training(cfg, agent):
        pass
    stage = Checkpoint.of(agent).agent(like=agent)
    results = evaluate(agent, cfg, 2)
    for traffic, expected in enumerate(results):
        side = play_until(cfg, stage, traffic, 10_000)  # stops at the end of the episode
        assert side.env.episode_metrics() == expected
    assert np.array_equal(stage.q, agent.q)  # watching teaches nothing


def test_every_stage_meets_the_same_cars(cfg):
    agent = make_agent(cfg)
    first = Checkpoint.of(agent).agent(like=agent)
    for _ in iter_training(cfg, agent):
        pass
    a, b = play_until(cfg, first, 0, 90), play_until(cfg, agent, 0, 90)
    assert a.env.time == b.env.time == 90
    assert (a.env.sim.arrivals == b.env.sim.arrivals).all()
    again = play_until(cfg, first, 0, 90)
    assert again.env.snapshot() == a.env.snapshot()


def test_compare_stages_counts_new_and_changed_states(cfg):
    before, after = make_agent(cfg), make_agent(cfg)
    before.visits[[0, 1], 0] = 1
    after.visits[[0, 1, 2, 3], 0] = 1
    before.q[0], after.q[0] = (1, 0), (0, 1)  # known, changed
    after.q[2] = (0, 1)  # new
    change = compare_stages(before, after)
    assert (change.new, change.flipped) == (2, 1)


# ----------------------------------------------------------------- saved runs
def test_stages_survive_saving_and_loading(cfg, tmp_path):
    s = LabSession(cfg, root=tmp_path, job_backend="thread")
    train_fast(s)
    path = s.save("replay")
    other = LabSession(root=tmp_path, job_backend="thread")
    other.load_run(load_run(path))
    assert stages_of(other) == list(range(7))
    for a, b in zip(s.checkpoints, other.checkpoints, strict=True):
        assert np.array_equal(a.q, b.q) and np.array_equal(a.visits, b.visits)
        assert a.epsilon == b.epsilon

    (path / "checkpoints.npz").unlink()  # a run from before the stages were kept
    other.load_run(load_run(path))
    assert stages_of(other) == [0, 6]
    assert other.live.mode is Mode.GREEDY


def test_command_line_runs_can_be_replayed(cfg, tmp_path):
    path = run_training(cfg, out=tmp_path, quiet=True)
    stages = load_run(path).load_checkpoints()
    assert [c.episode for c in stages] == list(range(7))
    assert np.array_equal(stages[-1].q, load_run(path).load_agent().q)


def test_checkpoint_file_round_trip(cfg, tmp_path):
    stages = [Checkpoint.of(make_agent(cfg))]
    save_checkpoints(tmp_path / "c.npz", stages)
    (loaded,) = load_checkpoints(tmp_path / "c.npz")
    assert loaded.episode == 0 and loaded.epsilon == stages[0].epsilon
    assert np.array_equal(loaded.q, stages[0].q)


def test_stage_chart_marks_the_replayed_episode():
    history = [{"episode": i, "mean_wait": 10.0 - i} for i in range(4)]
    opt = stage_chart(history, [{"episode": 2, "mean_wait": 7.0}], 3, 20)
    assert opt["series"][-1]["markLine"]["data"] == [{"xAxis": 3}]
    assert (opt["xAxis"]["min"], opt["xAxis"]["max"]) == (0, 20)
    assert stage_chart([], [], 0, 20)["series"][-1]["markLine"]["data"] == [{"xAxis": 0}]
