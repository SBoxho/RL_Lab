"""Vehicle dynamics, queues, conservation and safety of the intersection."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from rl_traffic_lab.config import ExperimentConfig, Scenario, SimConfig
from rl_traffic_lab.sim.arrivals import generate_arrivals
from rl_traffic_lab.sim.intersection import Intersection
from rl_traffic_lab.sim.signal import AXIS_OF_APPROACH, GREEN_PHASES, Light, Phase

from .conftest import make_intersection

N, S, E, W = 0, 1, 2, 3


def run(sim: Intersection, ticks: int):
    return [sim.tick() for _ in range(ticks)]


def test_free_flow_vehicle_reaches_max_speed_and_exits(sim_cfg):
    sim = make_intersection(sim_cfg, arrivals={(0, N): 1})
    run(sim, 40)
    assert len(sim.completed) == 1
    done = sim.completed[0]
    assert done.wait == 0
    free_flow = sim_cfg.lane_end / sim_cfg.max_speed
    assert free_flow <= done.travel_time <= free_flow + 4


def test_vehicle_stops_at_red_and_waits(sim_cfg):
    sim = make_intersection(sim_cfg, arrivals={(0, E): 1})  # NS green ⇒ East is red
    run(sim, 60)
    veh = sim.lanes[E][0]
    assert not veh.crossed
    assert 0.0 <= sim_cfg.stop_line - veh.s < 1.0
    assert veh.v == 0.0
    assert veh.wait > 30
    assert sim.queues()[E] == 1


def test_queue_discharges_at_saturation_flow(sim_cfg):
    # Build a queue of 12 cars on East (red), then give East a green.
    arrivals = {(t * 3, E): 1 for t in range(12)}
    sim = make_intersection(sim_cfg, duration=400, arrivals=arrivals)
    run(sim, 120)
    assert sim.queues()[E] == 12
    sim.request_switch()
    cross_times = []
    for _ in range(80):
        before = {v.id for v in sim.lanes[E] if v.crossed}
        sim.tick()
        cross_times += [sim.t for v in sim.lanes[E] if v.crossed and v.id not in before]
    assert len(cross_times) >= 10
    headways = np.diff(cross_times[4:])
    assert 1.5 <= headways.mean() <= 2.6  # ≈ 1800 veh/h per lane


def test_no_overlap_and_conservation_under_random_control(sim_cfg):
    traffic = ExperimentConfig().traffic.model_copy(update={"intensity": 0.3})
    for seed in range(5):
        rng = np.random.default_rng(seed)
        sim = Intersection(sim_cfg, generate_arrivals(traffic, 600, rng))
        for _ in range(600):
            if rng.random() < 0.2:
                sim.request_switch()
            sim.tick()
            # No overlap: bumper-to-bumper gap is never negative.
            for lane in sim.lanes:
                for leader, follower in itertools.pairwise(lane):
                    gap = leader.s - sim_cfg.vehicle_length - follower.s
                    assert gap >= sim_cfg.min_gap - 1e-6
                    assert leader.s >= follower.s
            # Conservation of vehicles.
            backlog = sum(len(b) for b in sim.backlog)
            in_lanes = sum(len(lane) for lane in sim.lanes)
            assert sim.n_arrived == sim.n_spawned + backlog
            assert sim.n_spawned == sim.n_exited + in_lanes
            assert all(v.v >= 0 for v in sim.vehicles())


@pytest.mark.parametrize("scenario", list(Scenario))
def test_safety_no_crossing_on_red_and_clear_box_at_green(sim_cfg, scenario):
    traffic = ExperimentConfig().traffic.model_copy(update={"scenario": scenario})
    rng = np.random.default_rng(7)
    sim = Intersection(sim_cfg, generate_arrivals(traffic, 900, rng))
    for _ in range(900):
        if rng.random() < 0.25:
            sim.request_switch()
        crossed_before = {v.id for v in sim.vehicles() if v.crossed}
        committed = {v.id for v in sim.vehicles() if v.committed}
        phase_before = sim.signal.phase
        stats = sim.tick()
        for veh in sim.vehicles():
            if veh.crossed and veh.id not in crossed_before:
                light = stats.lights[veh.approach]
                # Crossing is legal on green/yellow, or on red only for committed vehicles.
                assert light is not Light.RED or veh.id in committed
        # When a green begins, no vehicle of the other axis may be in the box.
        if sim.signal.phase in GREEN_PHASES and sim.signal.phase != phase_before:
            served = 0 if sim.signal.phase is Phase.NS_GREEN else 1
            for veh in sim.vehicles():
                in_box = veh.crossed and veh.s - sim_cfg.vehicle_length < sim_cfg.box_end
                assert not (in_box and AXIS_OF_APPROACH[veh.approach] != served)
        # Vehicles from both axes are never inside the box together.
        axes_in_box = {
            AXIS_OF_APPROACH[v.approach]
            for v in sim.vehicles()
            if v.crossed and v.s - sim_cfg.vehicle_length < sim_cfg.box_end
        }
        assert len(axes_in_box) <= 1


def test_committed_vehicle_crosses_on_yellow(sim_cfg):
    sim = make_intersection(sim_cfg, arrivals={(0, N): 1})
    sim.tick()  # spawn
    # Advance until the vehicle is close to the line at speed.
    while sim.lanes[N] and sim.cfg.stop_line - sim.lanes[N][0].s > 20:
        sim.tick()
    sim.request_switch()
    veh = sim.lanes[N][0]
    assert veh.committed
    run(sim, sim_cfg.yellow)
    assert veh.crossed


def test_far_vehicle_stops_on_yellow(sim_cfg):
    sim = make_intersection(sim_cfg, arrivals={(0, N): 1})
    run(sim, 3)  # vehicle is far from the stop line
    sim.request_switch()
    assert not sim.lanes[N][0].committed
    run(sim, 60)
    assert not sim.lanes[N][0].crossed


def test_spawn_blocking_keeps_demand_in_backlog():
    cfg = SimConfig()
    arr = np.zeros((100, 4), dtype=np.int8)
    arr[:, E] = 1  # one car per second on a red approach: the lane fills up
    sim = Intersection(cfg, arr)
    run(sim, 100)
    assert sim.n_blocked > 0
    assert len(sim.backlog[E]) > 0
    assert sim.n_arrived == 100
    assert sim.queues()[E] == sum(1 for v in sim.lanes[E] if v.halted) + len(sim.backlog[E])


def test_snapshot_is_json_friendly(sim_cfg):
    import json

    sim = make_intersection(sim_cfg, arrivals={(0, N): 1, (0, E): 1})
    run(sim, 5)
    snap = sim.snapshot()
    json.dumps(snap)
    assert snap["t"] == 5
    assert len(snap["cars"]) == 2
    assert snap["lights"] == ["G", "G", "R", "R"]


def test_on_road_counts_every_car_before_the_line(sim_cfg):
    sim = make_intersection(sim_cfg, arrivals={(0, 0): 1, (0, 2): 1, (4, 2): 1})
    sim.tick()
    assert sim.queues() == (0, 0, 0, 0)  # both cars are still rolling
    assert sim.on_road() == (1, 0, 1, 0)
    for _ in range(25):
        sim.tick()
    assert sim.on_road() == (0, 0, 2, 0)  # N crossed on green, E waits at red
    assert sim.queues() == (0, 0, 2, 0)
