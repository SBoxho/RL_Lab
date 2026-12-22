"""The pedestrian crossing: from the junction description to a trained agent."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rl_traffic_lab.agents.baselines import make_baselines, webster_greens
from rl_traffic_lab.config import ExperimentConfig, RewardConfig, TrafficConfig
from rl_traffic_lab.evaluation import evaluate
from rl_traffic_lab.junction import (
    CROSSROADS,
    PEDESTRIAN_CROSSING,
    Crossing,
    GreenPhase,
    Junction,
)
from rl_traffic_lab.rewards import RewardFunction
from rl_traffic_lab.sim.arrivals import arrival_rates, generate_arrivals
from rl_traffic_lab.sim.env import TrafficEnv
from rl_traffic_lab.sim.intersection import Intersection
from rl_traffic_lab.sim.signal import Light
from rl_traffic_lab.training import train


@pytest.fixture
def crossing() -> ExperimentConfig:
    return ExperimentConfig().with_updates(
        sim={"junction": "pedestrian_crossing", "episode_duration": 300},
        traffic={"pedestrian_rate": 0.1},
        train={"num_episodes": 4, "eval_every": 2, "eval_episodes_during_training": 1},
    )


def _arrivals(duration: int, cars: int = 0, walkers: int = 0) -> np.ndarray:
    """Arrival schedule of the crossing: given numbers in the first second, then nobody."""
    a = np.zeros((duration, 3), dtype=np.int8)
    a[0, :2] = cars
    a[0, 2] = walkers
    return a


# ----------------------------------------------------------------- the description
def test_the_crossing_is_two_phases_and_216_states():
    j = PEDESTRIAN_CROSSING
    assert j.names == ("N", "S", "Pedestrians")
    assert [(p.lanes, p.crossings) for p in j.phases] == [((0, 1), ()), ((), (0,))]
    # Lanes first, then crossings: the pedestrians count for the second phase.
    assert j.per_phase((2, 3, 4)) == (5, 4)
    assert j.per_phase((2, 3)) == (5, 0)


def test_pedestrians_cannot_share_a_green_with_cars_that_cross_their_path():
    lanes = PEDESTRIAN_CROSSING.lanes
    walk = (Crossing("Walk", arms=("N", "S")),)
    with pytest.raises(ValueError, match="to pedestrians on Walk"):
        phases = (GreenPhase("a", "A", (0, 1), (0,)), GreenPhase("b", "B", (), (0,)))
        Junction("bad", "Bad", lanes, phases, walk)
    with pytest.raises(ValueError, match="every crossing needs a green"):
        Junction(
            "bad", "Bad", lanes, (GreenPhase("a", "A", (0,)), GreenPhase("b", "B", (1,))), walk
        )
    with pytest.raises(ValueError, match="needs a lane or a crossing"):
        phases = (GreenPhase("a", "A", (0, 1)), GreenPhase("b", "B", ()))
        Junction("bad", "Bad", lanes, phases)
    with pytest.raises(ValueError, match="must cross arms"):
        Crossing("Walk", arms=("X",))


def test_pedestrians_arrive_in_their_own_column():
    traffic = TrafficConfig(pedestrian_rate=0.07)
    rates = arrival_rates(traffic, 60, PEDESTRIAN_CROSSING)
    assert rates.shape == (60, 3)
    assert np.allclose(rates[:, 2], 0.07)
    assert np.allclose(rates[:, :2], traffic.intensity)
    assert arrival_rates(traffic, 60, CROSSROADS).shape == (60, 4)  # no column without a crossing


# ----------------------------------------------------------------- the simulator
def test_pedestrians_wait_for_their_green_then_walk_across(crossing):
    cfg = crossing.sim
    sim = Intersection(cfg, _arrivals(60, walkers=1))
    sim.tick()
    assert sim.pedestrians_waiting() == (1,)
    assert sim.request_switch()
    walk_time = int(np.ceil(PEDESTRIAN_CROSSING.crossings[0].length / cfg.walking_speed))
    while not sim.walked:
        sim.tick()
    started = sim.t - 1
    assert sim.walked[0].wait == started  # arrived at t = 0
    for _ in range(walk_time):
        assert sim.walking[0] and not sim.conflict_area_clear()
        sim.tick()
    assert not sim.walking[0] and sim.pedestrians_waiting() == (0,)


def test_cars_never_meet_pedestrians_on_the_crossing(crossing):
    cfg = crossing.sim
    rng = np.random.default_rng(4)
    sim = Intersection(cfg, generate_arrivals(crossing.traffic, 1500, rng, cfg.layout))
    for _ in range(1500):
        if rng.random() < 0.3:
            sim.request_switch()
        stats = sim.tick()
        cars_go = any(light is not Light.RED for light in stats.lights)
        walk_go = stats.walk_lights[0] is not Light.RED
        assert not (cars_go and walk_go)
        if sim.walking[0]:
            assert not cars_go and sim.vehicles_in_box() == 0
        # Nobody starts to cross on a yellow (blinking) light.
        if stats.walk_lights[0] is Light.YELLOW:
            assert all(p.start_time < stats.time for p in sim.walking[0])
    assert len(sim.walked) + sum(sim.pedestrians_waiting()) == sim.n_pedestrians > 100


def test_snapshot_shows_waiting_and_walking_pedestrians(crossing):
    sim = Intersection(crossing.sim, _arrivals(60, walkers=1))
    sim.tick()
    frame = sim.snapshot()
    assert frame["walk"] == ["R"] and frame["waiting"] == [1]
    assert frame["pedestrians"] == [[0, 0, 0, -1, 1]]
    sim.request_switch()
    while not sim.walking[0]:
        sim.tick()
    (row,) = sim.snapshot()["pedestrians"]
    assert 0 < row[3] <= 1


# ----------------------------------------------------------------- reward, state, rules
def test_waiting_pedestrians_count_in_the_reward(crossing):
    sim = Intersection(crossing.sim, _arrivals(60, walkers=1))
    stats = sim.tick()
    assert stats.queue_total == 0 and stats.waiting == (1,)
    for weight in (1.0, 3.0):
        reward = RewardFunction(RewardConfig(w_pedestrian=weight), pedestrians=True)
        assert reward(stats, False) == pytest.approx(-weight / 20)
    assert "(queued + 3 · pedestrians)" in reward.formula()
    assert "pedestrians" not in RewardFunction(RewardConfig()).formula()


def test_agent_sees_waiting_pedestrians_and_trains(crossing, tmp_path):
    agent = train(crossing).agent
    enc = agent.encoder
    assert enc.n_states == 216
    assert enc.describe(0) == "NS queue 0 · Walk waiting 0 · North–South green · age 0–9 s"
    env = TrafficEnv(crossing)
    env.reset(arrivals=_arrivals(300, walkers=4))
    obs = env.step(0).obs
    assert obs.waiting == (4,)
    assert enc.decode(enc.encode(obs)).bins == (0, enc.queue_bin(4))

    assert webster_greens(crossing)[1] == crossing.sim.min_green
    for controller in (agent, *make_baselines(crossing).values()):
        (m,) = evaluate(controller, crossing, 1)
        assert m.pedestrians_arrived > 0 and m.pedestrian_mean_wait >= 0
        assert "pedestrian_mean_wait" in m.as_dict() and "mean_queue_walk" in m.as_dict()


def test_other_junctions_report_no_pedestrian_metrics():
    (m,) = evaluate(make_baselines(ExperimentConfig())["Fixed-time"], ExperimentConfig(), 1)
    assert m.pedestrian_mean_wait is None
    assert not any("pedestrian" in key for key in m.as_dict())


def test_results_tables_add_the_pedestrians_only_where_there_are_some(crossing):
    from rl_traffic_lab.evaluation import compare, summarize
    from rl_traffic_lab.experiments import comparison_summary

    for cfg, walkers in ((crossing, True), (ExperimentConfig(), False)):
        rules = make_baselines(cfg)
        summary = comparison_summary(pd.DataFrame(compare(rules, cfg, 2)))
        assert ("pedestrian_mean_wait" in summary) is walkers
        assert (
            "pedestrian_max_wait" in summarize(evaluate(rules["Fixed-time"], cfg, 2))
        ) is walkers


def test_policy_map_names_the_pedestrian_axis(crossing):
    from rl_traffic_lab.ui.charts import _axis_name

    enc = train(crossing.with_updates(train={"num_episodes": 1})).agent.encoder
    assert _axis_name(enc, 0) == "North–South queue"
    assert _axis_name(enc, -1, unit=True) == "Pedestrians waiting (people)"


def test_gym_adapter_sees_the_pedestrians(crossing):
    pytest.importorskip("gymnasium")
    from gymnasium.utils.env_checker import check_env

    from rl_traffic_lab.gym_env import TrafficGymEnv

    env = TrafficGymEnv(crossing.with_updates(sim={"episode_duration": 120}))
    check_env(env, skip_render_check=True)
    assert env.observation_space.shape == (2 * 2 + 1 + 3,)
