"""The junction descriptions, and the left-turn junction from simulator to trained agent."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError

from rl_traffic_lab.agents.baselines import make_baselines, webster_greens
from rl_traffic_lab.agents.q_learning import QLearningAgent
from rl_traffic_lab.config import ExperimentConfig, Scenario, SimConfig, TrafficConfig
from rl_traffic_lab.evaluation import evaluate
from rl_traffic_lab.gym_env import TrafficGymEnv
from rl_traffic_lab.junction import (
    CROSSROADS,
    LEFT_TURNS,
    T_JUNCTION,
    GreenPhase,
    Junction,
    Lane,
    paths_conflict,
)
from rl_traffic_lab.sim.arrivals import arrival_rates, generate_arrivals
from rl_traffic_lab.sim.intersection import Intersection
from rl_traffic_lab.sim.signal import Light, SignalController, Stage
from rl_traffic_lab.training import train
from rl_traffic_lab.ui.components import phase_text


@pytest.fixture
def left_turns() -> ExperimentConfig:
    return ExperimentConfig().with_updates(
        sim={"junction": "left_turns", "episode_duration": 300},
        traffic={"intensity": 0.06},
        train={"num_episodes": 4, "eval_every": 2, "eval_episodes_during_training": 1},
    )


@pytest.fixture(params=["left_turns", "t_junction"])
def three_phases(request, left_turns) -> ExperimentConfig:
    """The settings above, once for each junction with three phases."""
    return left_turns.with_updates(sim={"junction": request.param})


# ----------------------------------------------------------------- the description
def test_default_junction_is_the_published_crossroads():
    assert SimConfig().layout is CROSSROADS
    assert CROSSROADS.lane_names == ("N", "S", "E", "W")
    assert [p.lanes for p in CROSSROADS.phases] == [(0, 1), (2, 3)]
    assert CROSSROADS.per_phase((1, 2, 3, 4)) == (3, 7)


@pytest.mark.parametrize(
    ("a", "b", "conflict"),
    [
        ("NS", "SN", False),  # opposite directions on one road
        ("NS", "EW", True),  # crossing roads
        ("NE", "SN", True),  # left turn across oncoming cars
        ("NE", "SW", False),  # two opposite left turns
        ("NW", "SN", False),  # right turn
        ("NW", "EW", True),  # right turn into a busy lane
        ("NS", "NE", False),  # neighbouring lanes of one road
    ],
)
def test_paths_conflict(a, b, conflict):
    first, second = (Lane(x, x[0], x[1], main=True) for x in (a, b))
    assert paths_conflict(first, second) is conflict
    assert paths_conflict(second, first) is conflict


def test_unsafe_or_incomplete_junctions_are_rejected():
    lanes = CROSSROADS.lanes
    with pytest.raises(ValueError, match="paths conflict"):
        Junction("bad", "Bad", lanes, (GreenPhase("a", "A", (0, 2)), GreenPhase("b", "B", (1, 3))))
    with pytest.raises(ValueError, match="every lane needs a green"):
        Junction("bad", "Bad", lanes, (GreenPhase("a", "A", (0, 1)), GreenPhase("b", "B", (2,))))
    with pytest.raises(ValueError, match="at least two"):
        Junction("bad", "Bad", lanes[:2], (GreenPhase("a", "A", (0, 1)),))
    with pytest.raises(ValueError, match="two different arms"):
        Lane("N", "N", "N", main=True)
    with pytest.raises(ValueError, match="add up to 1"):
        half = (replace(lanes[0], share=0.5), *lanes[1:])
        Junction("bad", "Bad", half, CROSSROADS.phases)
    with pytest.raises(ValidationError, match="unknown junction"):
        SimConfig(junction="roundabout")


# ----------------------------------------------------------------- left turns, end to end
def test_lanes_know_their_turn_and_position():
    assert [lane.turn for lane in LEFT_TURNS.lanes] == ["straight", "left"] * 2 + ["straight"] * 2
    # The left-turn lane is the one next to the centre line.
    assert [LEFT_TURNS.slot(i) for i in range(6)] == [1, 0, 1, 0, 0, 0]
    assert Lane("x", "N", "W", main=True).turn == "right"


@pytest.mark.parametrize("scenario", list(Scenario))
def test_left_turns_get_a_quarter_of_the_same_demand(scenario):
    traffic = TrafficConfig(scenario=scenario)
    simple = arrival_rates(traffic, 600, CROSSROADS)
    rates = arrival_rates(traffic, 600, LEFT_TURNS)
    assert np.allclose(rates[:, 0] + rates[:, 1], simple[:, 0])
    assert np.allclose(rates[:, 1], simple[:, 0] / 4)
    assert np.allclose(rates[:, 4:], simple[:, 2:])


def test_t_junction_has_three_arms_and_every_turn():
    lanes = T_JUNCTION.lanes
    assert {arm for lane in lanes for arm in (lane.start, lane.end)} == {"N", "E", "S"}
    turns = ["straight", "left", "straight", "right", "left", "right"]
    assert [lane.turn for lane in lanes] == turns
    assert [T_JUNCTION.slot(i) for i in range(6)] == [1, 0, 0, 1, 0, 1]
    # Every lane has green in exactly one phase, so the queues per phase add up to the total.
    assert sorted(i for phase in T_JUNCTION.phases for i in phase.lanes) == list(range(6))


def test_uneven_traffic_keeps_the_total_and_the_ratio_with_three_arms():
    balanced, uneven = (
        arrival_rates(TrafficConfig(scenario=s, uneven_ratio=4.0), 60, T_JUNCTION)[0]
        for s in (Scenario.BALANCED, Scenario.UNEVEN)
    )
    assert uneven.sum() == pytest.approx(balanced.sum())
    north, south, east = uneven[:2].sum(), uneven[2:4].sum(), uneven[4:].sum()
    assert north == pytest.approx(south) == pytest.approx(4 * east)


def test_signal_serves_every_phase_in_order(left_turns):
    sig = SignalController(left_turns.sim)
    served = []
    for _ in range(4):
        served.append((sig.served, "".join(sig.lights)))
        assert sig.request_switch()
        while sig.stage is not Stage.GREEN or not sig.can_switch:
            sig.advance(True)
    assert served == [(0, "GRGRRR"), (1, "RGRGRR"), (2, "RRRRGG"), (0, "GRGRRR")]


def test_only_one_phase_moves_and_the_box_is_clear_at_green(three_phases):
    cfg = three_phases.sim
    rng = np.random.default_rng(3)
    sim = Intersection(cfg, generate_arrivals(three_phases.traffic, 900, rng, cfg.layout))
    phase_of_lane = {lane: p for p, ph in enumerate(cfg.layout.phases) for lane in ph.lanes}
    for _ in range(900):
        if rng.random() < 0.25:
            sim.request_switch()
        stats = sim.tick()
        moving = {phase_of_lane[i] for i, x in enumerate(stats.lights) if x is not Light.RED}
        assert len(moving) <= 1
        in_box = {
            phase_of_lane[v.lane]
            for v in sim.vehicles()
            if v.crossed and v.s - cfg.vehicle_length < cfg.box_end
        }
        assert len(in_box) <= 1
    assert sim.n_exited > 80


def test_agent_rules_and_metrics_run_on_another_junction(three_phases, tmp_path):
    agent = train(three_phases).agent
    enc = agent.encoder
    assert enc.n_states == 6**3 * 3 * 3
    assert len({enc.index(*_parts(enc.decode(s))) for s in range(enc.n_states)}) == enc.n_states
    junction = three_phases.sim.layout
    assert all(f"{phase.short} queue 0" in enc.describe(0) for phase in junction.phases)
    assert len(webster_greens(three_phases)) == 3
    names = {"mean_queue_" + p.short.lower().replace(" ", "_") for p in junction.phases}

    for controller in (agent, *make_baselines(three_phases).values()):
        (metrics,) = evaluate(controller, three_phases, 1)
        assert metrics.throughput > 0 and metrics.switches > 0
        row = metrics.as_dict()
        by_phase = sum(row[name] for name in names)
        assert by_phase == pytest.approx(metrics.mean_queue)

    loaded = QLearningAgent.load(agent.save(tmp_path / "agent.npz"))
    assert loaded.junction is junction
    assert np.array_equal(loaded.q, agent.q)

    obs, _ = TrafficGymEnv(three_phases).reset(seed=0)
    assert obs.shape == (15,)


def _parts(c):
    return c.bins, c.phase, c.age_bin


def test_phase_text_says_when_the_limit_ended_the_green(left_turns):
    cfg = left_turns.with_updates(sim={"max_green": 12}).sim
    sim = Intersection(cfg, np.zeros((60, 6), dtype=np.int8))
    texts = []
    for _ in range(2 + cfg.yellow + cfg.all_red):
        sim.tick()
        texts.append(phase_text(LEFT_TURNS, sim.snapshot()))
    assert texts == [
        "North–South green",
        *["North–South yellow (maximum green reached)"] * 3,
        *["All red → North–South left turn (maximum green reached)"] * 2,
        "North–South left turn green",
    ]


# ----------------------------------------------------------------- older files
def test_files_from_before_the_junction_setting_still_load(tmp_path):
    config = ExperimentConfig().model_dump(mode="json")
    del config["sim"]["junction"]
    assert ExperimentConfig.model_validate(config) == ExperimentConfig()

    path = QLearningAgent(ExperimentConfig().agent).save(tmp_path / "agent.npz")
    with np.load(path) as data:
        arrays = dict(data)
    meta = json.loads(str(arrays["meta"]))
    del meta["junction"]
    np.savez_compressed(path, **arrays | {"meta": np.array(json.dumps(meta))})
    assert QLearningAgent.load(path).junction is CROSSROADS
