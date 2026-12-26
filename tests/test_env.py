"""Decision-level environment, arrivals, rewards and metrics."""

from __future__ import annotations

import numpy as np
import pytest

from rl_traffic_lab.config import (
    ExperimentConfig,
    RewardConfig,
    RewardKind,
    Scenario,
    TrafficConfig,
)
from rl_traffic_lab.junction import CROSSROADS
from rl_traffic_lab.rewards import RewardFunction
from rl_traffic_lab.sim.arrivals import Stream, arrival_rates, generate_arrivals, make_rng
from rl_traffic_lab.sim.env import Action, TrafficEnv
from rl_traffic_lab.sim.intersection import TickStats
from rl_traffic_lab.sim.signal import Light


def rollout(env: TrafficEnv, seed: int, policy) -> list:
    obs, _ = env.reset(seed)
    trace = []
    while True:
        res = env.step(policy(obs))
        trace.append((res.obs, res.rewards, res.truncated))
        obs = res.obs
        if res.truncated:
            return trace


# ----------------------------------------------------------------- arrivals
def test_same_seed_same_arrivals_and_streams_independent():
    traffic = TrafficConfig()
    a = generate_arrivals(traffic, 600, make_rng(42, Stream.TRAIN, 3), CROSSROADS)
    b = generate_arrivals(traffic, 600, make_rng(42, Stream.TRAIN, 3), CROSSROADS)
    c = generate_arrivals(traffic, 600, make_rng(42, Stream.EVAL, 3), CROSSROADS)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


@pytest.mark.parametrize("scenario", list(Scenario))
def test_empirical_arrival_rate_matches_target(scenario):
    traffic = TrafficConfig(scenario=scenario)
    duration = 600
    rates = arrival_rates(traffic, duration, CROSSROADS)
    rng = np.random.default_rng(0)
    counts = sum(
        generate_arrivals(traffic, duration, rng, CROSSROADS).sum(axis=0) for _ in range(200)
    )
    expected = rates.sum(axis=0) * 200
    sigma = np.sqrt(expected)
    assert np.all(np.abs(counts - expected) < 4 * sigma)


def test_uneven_preserves_total_demand_and_rush_peaks_in_middle():
    base = arrival_rates(TrafficConfig(), 600, CROSSROADS).sum()
    uneven = arrival_rates(TrafficConfig(scenario=Scenario.UNEVEN), 600, CROSSROADS)
    assert uneven.sum() == pytest.approx(base)
    assert uneven[0, 0] == pytest.approx(3 * uneven[0, 2])
    rush = arrival_rates(TrafficConfig(scenario=Scenario.RUSH_HOUR), 600, CROSSROADS)
    assert int(np.argmax(rush[:, 0])) == 300
    assert np.allclose(rush[:, 2], TrafficConfig().intensity)


# ----------------------------------------------------------------- environment
def test_reproducible_episode_for_same_seed_and_actions(cfg):
    def policy(obs):
        return Action.SWITCH if obs.green_age >= 15 else Action.KEEP

    a = rollout(TrafficEnv(cfg), 5, policy)
    b = rollout(TrafficEnv(cfg), 5, policy)
    assert a == b
    c = rollout(TrafficEnv(cfg), 6, policy)
    assert a != c


def test_traffic_does_not_depend_on_actions(cfg):
    env1, env2 = TrafficEnv(cfg), TrafficEnv(cfg)
    env1.reset(3)
    env2.reset(3)
    assert np.array_equal(env1.sim.arrivals, env2.sim.arrivals)


def test_decision_timing(cfg):
    env = TrafficEnv(cfg)
    obs, _ = env.reset(0)
    assert obs.switch_allowed and obs.time == 0
    keep = env.step(Action.KEEP)
    assert keep.elapsed == cfg.sim.decision_interval
    switch = env.step(Action.SWITCH)
    assert switch.info["switched"]
    s = cfg.sim
    assert switch.elapsed >= s.yellow + s.all_red + s.min_green
    assert switch.obs.phase == 1
    assert switch.obs.switch_allowed and switch.obs.green_age == 0


def test_keep_runs_into_the_maximum_green(cfg):
    env = TrafficEnv(cfg.with_updates(sim={"max_green": 20}, reward={"switch_penalty": 5.0}))
    env.reset(0)
    assert env.step(Action.KEEP).elapsed == 5
    forced = env.step(Action.KEEP)  # 15 s of green are over, the limit comes 5 s later
    s = cfg.sim
    assert forced.elapsed >= 5 + s.yellow + s.all_red + s.min_green
    assert forced.obs.phase == 1 and forced.obs.switch_allowed
    assert not forced.info["switched"]  # not the agent's choice, so it pays no penalty
    assert min(forced.rewards) > -5
    assert env.episode_metrics().switches == 1


def test_episode_truncates_exactly_at_duration(cfg):
    env = TrafficEnv(cfg)
    trace = rollout(env, 1, lambda obs: Action.KEEP)
    total = sum(len(r) for _, r, _ in trace)
    assert total == cfg.sim.episode_duration
    assert [t for *_, t in trace].count(True) == 1
    with pytest.raises(RuntimeError):
        env.step(Action.KEEP)


def test_step_frames_matches_step(cfg):
    env_a, env_b = TrafficEnv(cfg), TrafficEnv(cfg)
    env_a.reset(9)
    env_b.reset(9)
    gen = env_b.step_frames(Action.SWITCH)
    frames = []
    try:
        while True:
            frames.append(next(gen))
    except StopIteration as stop:
        res_b = stop.value
    res_a = env_a.step(Action.SWITCH)
    assert res_a == res_b
    assert len(frames) == res_a.elapsed


def test_observation_vector_shape(cfg):
    obs, _ = TrafficEnv(cfg).reset(0)
    assert obs.to_array().shape == (11,)


# ----------------------------------------------------------------- rewards
def _stats(queues=(0, 0, 0, 0), departures=0, max_waits=(0.0, 0.0, 0.0, 0.0)) -> TickStats:
    return TickStats(
        time=0,
        arrivals=0,
        departures=departures,
        departures_by_lane=(departures, 0, 0, 0),
        exits=0,
        queues=queues,
        max_waits=max_waits,
        lights=(Light.GREEN, Light.GREEN, Light.RED, Light.RED),
    )


def test_reward_functions():
    st = _stats(queues=(2, 2, 4, 2), departures=1, max_waits=(0, 0, 90.0, 0))
    a = RewardFunction(RewardConfig(kind=RewardKind.CONGESTION))
    assert a(st, False) == pytest.approx(-10 / 20)
    b = RewardFunction(RewardConfig(kind=RewardKind.THROUGHPUT))
    assert b(st, False) == pytest.approx(0.5)
    c = RewardFunction(RewardConfig(kind=RewardKind.BALANCED))
    assert c(st, False) == pytest.approx(0.5 - 0.5 - 0.5 * 1.5)
    # Fairness term is capped at 2.
    st_long = _stats(max_waits=(1000.0, 0, 0, 0))
    assert c(st_long, False) == pytest.approx(-1.0)


def test_switch_penalty_only_when_switched():
    fn = RewardFunction(RewardConfig(switch_penalty=0.3))
    st = _stats()
    assert fn(st, False) == 0.0
    assert fn(st, True) == pytest.approx(-0.3)
    assert "switch" in fn.formula()


def test_switch_penalty_applied_once_per_decision():
    cfg = ExperimentConfig(reward=RewardConfig(switch_penalty=1.0, w_queue=0.0))
    env = TrafficEnv(cfg)
    env.reset(arrivals=np.zeros((600, 4), dtype=np.int8))
    res = env.step(Action.SWITCH)
    assert res.rewards[0] == pytest.approx(-1.0)
    assert all(r == 0.0 for r in res.rewards[1:])


# ----------------------------------------------------------------- metrics
def test_metrics_on_hand_crafted_episode():
    cfg = ExperimentConfig(sim={"episode_duration": 120})
    arr = np.zeros((120, 4), dtype=np.int8)
    arr[0, 0] = 1  # North (green): passes without waiting
    arr[0, 2] = 1  # East (red forever): waits until the end
    env = TrafficEnv(cfg)
    env.reset(arrivals=arr)
    while not env.step(Action.KEEP).truncated:
        pass
    m = env.episode_metrics()
    assert m.vehicles_arrived == 2
    assert m.throughput == 1
    assert m.vehicles_in_system == 1
    assert m.switches == 0
    assert m.max_wait > 90  # the East vehicle
    assert m.median_wait == pytest.approx(m.max_wait / 2)
    assert m.starvation > 90
    assert m.mean_queue_by_phase["ns"] == 0 and m.as_dict()["mean_queue_ew"] > 0


def test_zero_traffic_metrics(cfg):
    env = TrafficEnv(cfg)
    env.reset(arrivals=np.zeros((cfg.sim.episode_duration, 4), dtype=np.int8))
    while not env.step(Action.KEEP).truncated:
        pass
    m = env.episode_metrics()
    assert m.throughput == 0 and m.mean_queue == 0 and m.total_reward == 0


# ------------------------------------------------------------------ traffic drawn by hand
def drawn(**curves) -> TrafficConfig:
    return TrafficConfig(scenario=Scenario.DRAWN, intensity=0.1, **curves)


def test_drawn_traffic_follows_both_curves():
    rates = arrival_rates(drawn(main_curve=(0, 2, 1), side_curve=(1, 1)), 601, CROSSROADS)
    main = [i for i, lane in enumerate(CROSSROADS.lanes) if lane.main]
    side = [i for i, lane in enumerate(CROSSROADS.lanes) if not lane.main]
    assert np.allclose(rates[[0, 150, 300, 450, 600]][:, main], [[0], [0.1], [0.2], [0.15], [0.1]])
    assert np.allclose(rates[:, side], 0.1)


@pytest.mark.parametrize(
    "curves",
    [
        {"main_curve": (1,)},
        {"main_curve": (0, 0, 0)},
        {"main_curve": (1, 4.1)},
        {"side_curve": (-0.1, 1)},
        {"side_curve": (float("nan"), 1)},
        {"side_curve": (1,) * 62},
    ],
)
def test_impossible_drawings_are_refused(curves):
    with pytest.raises(ValueError):
        drawn(**curves)
