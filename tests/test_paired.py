"""Two controllers on identical traffic: the paired episode and who can take part in it."""

from __future__ import annotations

import shutil

import numpy as np
import pytest

from rl_traffic_lab.agents.baselines import make_baselines
from rl_traffic_lab.agents.q_learning import QLearningAgent
from rl_traffic_lab.config import ExperimentConfig, Sight
from rl_traffic_lab.evaluation import evaluate
from rl_traffic_lab.paired import PairedEpisode
from rl_traffic_lab.training import make_agent, train
from rl_traffic_lab.ui.contenders import AGENT, RUN, UNTRAINED
from rl_traffic_lab.ui.contenders import contender_options as options
from rl_traffic_lab.ui.contenders import make_contender as contender
from rl_traffic_lab.ui.duel_panel import verdict
from rl_traffic_lab.ui.session import LabSession


@pytest.fixture
def cfg() -> ExperimentConfig:
    return ExperimentConfig().with_updates(
        sim={"episode_duration": 200},
        traffic={"scenario": "uneven"},
        train={"num_episodes": 3, "eval_every": 0},
    )


def play(pair: PairedEpisode) -> PairedEpisode:
    while pair.tick():
        pass
    return pair


def test_both_sides_get_the_same_cars_every_second(cfg):
    rules = make_baselines(cfg)
    pair = PairedEpisode(cfg, rules["Fixed-time"], rules["Max-pressure"], traffic=2)
    left, right = (side.env.sim for side in pair.sides)
    assert left is not right
    while pair.tick():
        assert left.t == right.t == pair.time
        assert left.n_arrived == right.n_arrived
    assert np.array_equal(left.arrivals, right.arrivals)
    assert pair.time == cfg.sim.episode_duration
    assert not pair.tick() and pair.time == cfg.sim.episode_duration  # nothing after the end
    assert left.signal.switches != right.signal.switches  # the decisions do differ


def test_each_side_matches_the_normal_evaluation(cfg):
    """Playing next to another controller must not change a result."""
    agent = train(cfg).agent
    rules = make_baselines(cfg)
    pair = play(PairedEpisode(cfg, agent, rules["Queue-based"], traffic=1))
    for side, controller in zip(pair.sides, (agent, rules["Queue-based"]), strict=True):
        assert side.env.episode_metrics() == evaluate(controller, cfg, 2)[1]


def test_waiting_curves_are_the_real_waiting_times(cfg):
    rules = make_baselines(cfg)
    pair = play(PairedEpisode(cfg, rules["Fixed-time"], rules["Max-pressure"]))
    for side in pair.sides:
        m = side.env.episode_metrics()
        assert len(side.waiting) == len(side.waited) == cfg.sim.episode_duration + 1
        assert side.waited[-1] == pytest.approx(m.mean_wait * m.vehicles_arrived)
        assert max(side.waiting) == m.max_queue
    left, right = pair.sides
    assert pair.waiting_saved() == left.waited[-1] - right.waited[-1] > 0


def test_nothing_is_learned_or_explored(cfg):
    agent = train(cfg).agent
    before = agent.snapshot()
    play(PairedEpisode(cfg, make_agent(cfg), agent))
    assert np.array_equal(agent.q, before["q"]) and agent.updates == before["updates"]


def test_the_same_controller_object_cannot_play_both_sides(cfg):
    agent = make_agent(cfg)
    with pytest.raises(ValueError, match="own controller"):
        PairedEpisode(cfg, agent, agent)


def test_identical_controllers_tie(cfg):
    pair = play(PairedEpisode(cfg, *(make_baselines(cfg)["Max-pressure"] for _ in range(2))))
    assert pair.waiting_saved() == 0
    assert verdict(pair, ["a", "b"]).startswith("A tie")


# ------------------------------------------------------------------ contenders
@pytest.fixture
def session(cfg, tmp_path) -> LabSession:
    return LabSession(cfg, root=tmp_path, job_backend="thread")


def test_every_option_can_be_built(session):
    path = session.save("demo")
    keys = list(options(session))
    assert keys[:2] == [UNTRAINED, AGENT] and keys[-1] == RUN + path.name
    assert len(keys) == 2 + len(make_baselines(session.config)) + 1
    for key in keys:
        a, b = contender(session, key), contender(session, key)
        assert a.key == key and a.note
        assert a.controller is not b.controller and a.controller is not session.agent


def test_agent_side_is_a_copy_without_the_unfinished_episode(session):
    live = session.live
    while live.tick() is not None:
        pass
    live.reset_episode(next_traffic=True)
    for _ in range(60):
        live.tick()  # half-way through training episode 2
    c = contender(session, AGENT)
    assert c.episodes == 1 and "1 episode," in c.note
    assert c.controller.updates < session.agent.updates


def test_saved_run_with_another_sight_and_other_traffic(session, cfg):
    path = session.save("halted")
    session.apply_config(
        cfg.with_updates(agent={"sees": "all_cars"}, traffic={"scenario": "balanced"})
    )
    old, new = contender(session, RUN + path.name), contender(session, AGENT)
    assert isinstance(old.controller, QLearningAgent)
    assert (old.controller.sees, new.controller.sees) == (Sight.HALTED, Sight.ALL_CARS)
    assert "Trained on uneven traffic" in old.note
    play(PairedEpisode(session.config, old.controller, new.controller))


def test_untrained_note_explains_balanced_traffic(session, cfg):
    assert "already works" not in contender(session, UNTRAINED).note  # uneven
    session.apply_config(cfg.with_updates(traffic={"scenario": "balanced"}))
    assert "already works fairly well" in contender(session, UNTRAINED).note


def test_missing_run_is_reported(session):
    path = session.save("gone")
    shutil.rmtree(path)
    with pytest.raises(ValueError, match="Cannot load"):
        contender(session, RUN + path.name)
    with pytest.raises(ValueError, match="Unknown"):
        contender(session, "nonsense")


def test_verdict_names_the_side_that_waited_less(cfg):
    rules = make_baselines(cfg)
    pair = PairedEpisode(cfg, rules["Max-pressure"], rules["Fixed-time"])
    labels = ["Max-pressure", "Fixed-time"]
    assert verdict(pair, labels) == "Press Play to start."
    for _ in range(150):
        pair.tick()
    assert verdict(pair, labels).startswith("Left (Max-pressure) is ahead: its cars have waited")
    play(pair)
    left, right = (side.waited[-1] for side in pair.sides)
    text = verdict(pair, labels)
    assert text.startswith("Left (Max-pressure) did better: its cars waited")
    assert f"{100 * (right - left) / right:.0f} % less" in text


def test_a_run_from_another_junction_cannot_take_part(cfg, tmp_path):
    session = LabSession(cfg, root=tmp_path, job_backend="thread")
    path = session.save("plain")
    balanced = {"scenario": "balanced"}
    session.apply_config(cfg.with_updates(sim={"junction": "left_turns"}, traffic=balanced))
    assert "already works" not in contender(session, UNTRAINED).note
    with pytest.raises(ValueError, match="another junction"):
        contender(session, RUN + path.name)
