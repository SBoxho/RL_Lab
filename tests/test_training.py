"""Training loop, run control and evaluation fairness."""

from __future__ import annotations

import itertools
import threading

import numpy as np
import pytest

from rl_traffic_lab.agents.baselines import FixedTimeController, QueueBasedController
from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.evaluation import compare, evaluate, summarize, t_critical_95
from rl_traffic_lab.sim.arrivals import Stream, generate_arrivals, make_rng
from rl_traffic_lab.training import (
    DoneEvent,
    EpisodeEvent,
    EvalEvent,
    RunControl,
    iter_training,
    make_agent,
    train,
)


@pytest.fixture
def small_cfg() -> ExperimentConfig:
    return ExperimentConfig().with_updates(
        sim={"episode_duration": 300},
        train={
            "num_episodes": 12,
            "eval_every": 4,
            "eval_episodes_during_training": 2,
            "eval_episodes": 3,
        },
    )


def test_event_stream_structure(small_cfg):
    events = list(iter_training(small_cfg))
    episodes = [e for e in events if isinstance(e, EpisodeEvent)]
    evals = [e for e in events if isinstance(e, EvalEvent)]
    assert [e.summary.episode for e in episodes] == list(range(12))
    assert [e.episode for e in evals] == [4, 8, 12]
    assert isinstance(events[-1], DoneEvent) and not events[-1].cancelled
    eps = [e.summary.epsilon for e in episodes]
    assert eps[0] == 1.0 and all(a >= b for a, b in itertools.pairwise(eps))
    assert episodes[-1].summary.states_visited > 0


def test_training_is_deterministic_for_a_seed(small_cfg):
    a, b = train(small_cfg), train(small_cfg)
    assert np.array_equal(a.agent.q, b.agent.q)
    assert [e.metrics for e in a.episodes] == [e.metrics for e in b.episodes]
    c = train(small_cfg.with_updates(train={"seed": 7}))
    assert not np.array_equal(a.agent.q, c.agent.q)


def test_cancel_stops_before_next_episode(small_cfg):
    control = RunControl()
    seen = []
    for event in iter_training(small_cfg, control=control):
        seen.append(event)
        if isinstance(event, EpisodeEvent) and event.summary.episode == 2:
            control.cancel.set()
    assert isinstance(seen[-1], DoneEvent)
    assert seen[-1].cancelled and seen[-1].episodes_completed == 3


def test_pause_blocks_and_resume_continues(small_cfg):
    control = RunControl()
    control.pause.set()
    progress = []

    def worker():
        for event in iter_training(small_cfg, control=control):
            progress.append(event)

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join(timeout=0.3)
    assert thread.is_alive() and progress == []  # paused before the first episode
    control.pause.clear()
    thread.join(timeout=30)
    assert not thread.is_alive()
    assert isinstance(progress[-1], DoneEvent) and not progress[-1].cancelled


def test_resume_from_partially_trained_agent(small_cfg):
    full = train(small_cfg)
    agent = make_agent(small_cfg)
    first_half = small_cfg.with_updates(train={"num_episodes": 6})
    # Same epsilon schedule horizon: the agent keeps num_episodes from the full config.
    train(first_half, agent)
    assert agent.episodes_trained == 6
    train(small_cfg, agent)
    assert np.array_equal(agent.q, full.agent.q)


def test_learning_beats_untrained_agent():
    cfg = ExperimentConfig().with_updates(train={"num_episodes": 120, "eval_every": 0})
    untrained = summarize(evaluate(make_agent(cfg), cfg, 5))
    trained = summarize(evaluate(train(cfg).agent, cfg, 5))
    fixed = summarize(evaluate(FixedTimeController(), cfg, 5))
    # An untrained agent breaks Q-value ties at random, i.e. behaves like a random controller.
    assert trained["mean_wait"]["mean"] < 0.8 * untrained["mean_wait"]["mean"]
    assert trained["mean_wait"]["mean"] < fixed["mean_wait"]["mean"]
    assert trained["total_reward"]["mean"] > untrained["total_reward"]["mean"]


# ----------------------------------------------------------------- evaluation
def test_evaluation_uses_eval_stream_not_training_traffic(small_cfg):
    layout = small_cfg.sim.layout
    env_arrivals = generate_arrivals(
        small_cfg.traffic, small_cfg.sim.episode_duration, make_rng(42, Stream.EVAL, 0), layout
    )
    train_arrivals = generate_arrivals(
        small_cfg.traffic, small_cfg.sim.episode_duration, make_rng(42, Stream.TRAIN, 0), layout
    )
    assert not np.array_equal(env_arrivals, train_arrivals)
    m1 = evaluate(FixedTimeController(), small_cfg, 1)[0]
    assert m1.vehicles_arrived == int(env_arrivals.sum())


def test_evaluation_does_not_modify_agent(small_cfg):
    agent = train(small_cfg).agent
    q, visits, eps = agent.q.copy(), agent.visits.copy(), agent.epsilon
    state = agent.rng.bit_generator.state
    evaluate(agent, small_cfg, 3)
    assert np.array_equal(agent.q, q) and np.array_equal(agent.visits, visits)
    assert agent.epsilon == eps
    assert agent.rng.bit_generator.state == state  # exploration stream untouched


def test_evaluation_is_reproducible_and_matched_across_controllers(small_cfg):
    rows = compare({"fixed": FixedTimeController(), "queue": QueueBasedController()}, small_cfg, 3)
    arrived = {}
    for row in rows:
        arrived.setdefault(row["eval_episode"], set()).add(row["vehicles_arrived"])
    assert all(len(v) == 1 for v in arrived.values())  # identical traffic per episode
    assert rows == compare(
        {"fixed": FixedTimeController(), "queue": QueueBasedController()}, small_cfg, 3
    )


def test_summarize_statistics(small_cfg):
    results = evaluate(FixedTimeController(), small_cfg, 4)
    s = summarize(results)
    waits = np.array([m.mean_wait for m in results])
    assert s["mean_wait"]["mean"] == pytest.approx(waits.mean())
    assert s["mean_wait"]["std"] == pytest.approx(waits.std(ddof=1))
    assert s["mean_wait"]["ci95"] == pytest.approx(3.182 * waits.std(ddof=1) / 2)  # t, df=3
    assert s["mean_wait"]["n"] == 4


@pytest.mark.parametrize(
    ("n", "expected"),
    [(1, 0.0), (5, 2.776), (31, 2.042), (32, 2.0395), (41, 2.0211), (121, 1.9799)],
)
def test_t_critical_values(n, expected):
    assert t_critical_95(n) == pytest.approx(expected, abs=5e-4)
