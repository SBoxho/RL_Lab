"""Signal state machine: timing and safety rules."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from rl_traffic_lab.config import SimConfig
from rl_traffic_lab.sim.intersection import Intersection
from rl_traffic_lab.sim.signal import Light, SignalController, Stage

NS, EW = 0, 1  # phases of the default junction


def test_starts_in_ns_green_with_switch_allowed(sim_cfg):
    sig = SignalController(sim_cfg)
    assert (sig.stage, sig.served) == (Stage.GREEN, NS)
    assert sig.can_switch and sig.is_decision_point()
    assert sig.lights == (Light.GREEN, Light.GREEN, Light.RED, Light.RED)


def test_switch_rejected_before_min_green(sim_cfg):
    sig = SignalController(sim_cfg)
    sig.reset(EW, elapsed=0)
    for _ in range(sim_cfg.min_green - 1):
        assert not sig.request_switch()
        sig.advance(True)
    sig.advance(True)
    assert sig.request_switch()
    assert (sig.stage, sig.served) == (Stage.YELLOW, EW)


def test_full_cycle_timing(sim_cfg):
    sig = SignalController(sim_cfg)
    assert sig.request_switch()
    phases = []
    for _ in range(sim_cfg.yellow + sim_cfg.all_red + 1):
        phases.append((sig.stage, sig.served))
        sig.advance(True)
    assert phases[: sim_cfg.yellow] == [(Stage.YELLOW, NS)] * sim_cfg.yellow
    assert phases[sim_cfg.yellow : sim_cfg.yellow + sim_cfg.all_red] == (
        [(Stage.ALL_RED, EW)] * sim_cfg.all_red
    )
    assert phases[-1] == (Stage.GREEN, EW)
    assert sig.elapsed == 1


def test_all_red_extended_until_conflict_area_clear(sim_cfg):
    sig = SignalController(sim_cfg)
    sig.request_switch()
    for _ in range(sim_cfg.yellow + sim_cfg.all_red + 5):
        sig.advance(False)
    assert (sig.stage, sig.served) == (Stage.ALL_RED, EW)
    sig.advance(True)
    assert (sig.stage, sig.served) == (Stage.GREEN, EW)


def test_zero_all_red_goes_straight_to_green():
    cfg = SimConfig(all_red=0)
    sig = SignalController(cfg)
    sig.request_switch()
    for _ in range(cfg.yellow):
        sig.advance(True)
    assert (sig.stage, sig.served) == (Stage.GREEN, EW)


def test_decision_points_every_interval(sim_cfg):
    sig = SignalController(sim_cfg)
    sig.reset(NS, elapsed=0)
    points = []
    for _ in range(40):
        points.append(sig.is_decision_point())
        sig.advance(True)
    expected = [
        e >= sim_cfg.min_green and (e - sim_cfg.min_green) % sim_cfg.decision_interval == 0
        for e in range(40)
    ]
    assert points == expected


def test_no_green_outlasts_the_maximum():
    cfg = SimConfig(max_green=30)
    sim = Intersection(cfg, np.zeros((600, 4), dtype=np.int8))
    longest = forced = 0
    for _ in range(600):  # nobody ever asks for a switch
        sim.tick()
        longest = max(longest, sim.signal.elapsed if sim.signal.is_green else 0)
        forced += sim.signal.forced and sim.signal.stage is Stage.YELLOW
    # The light turns yellow once 30 s of green are over, so 29 is the last age seen.
    assert longest == 29
    assert sim.signal.switches == 1 + (600 - 20) // (30 + cfg.yellow + cfg.all_red)
    assert forced >= (sim.signal.switches - 1) * cfg.yellow


def test_a_requested_switch_is_not_marked_as_forced():
    sig = SignalController(SimConfig(max_green=30))
    assert sig.request_switch() and not sig.forced


def test_maximum_green_is_off_by_default_and_must_exceed_the_minimum():
    sim = Intersection(SimConfig(), np.zeros((600, 4), dtype=np.int8))
    for _ in range(600):
        sim.tick()
    assert sim.signal.switches == 0
    with pytest.raises(ValidationError, match="longer than min_green"):
        SimConfig(min_green=20, max_green=20)


def test_never_two_phases_with_right_of_way_under_random_requests(sim_cfg):
    rng = np.random.default_rng(0)
    sig = SignalController(sim_cfg)
    prev = sig.stage
    for _ in range(5000):
        if rng.random() < 0.3:
            sig.request_switch()
        lights = sig.lights
        ns_go = any(lights[a] is not Light.RED for a in (0, 1))
        ew_go = any(lights[a] is not Light.RED for a in (2, 3))
        assert not (ns_go and ew_go)
        sig.advance(bool(rng.random() < 0.8))
        # a green may only be entered from all-red
        if sig.stage is Stage.GREEN and prev is not Stage.GREEN:
            assert prev is Stage.ALL_RED
        prev = sig.stage


def test_served_phase_and_green_age(sim_cfg):
    sig = SignalController(sim_cfg)
    assert sig.served == NS
    assert sig.green_age == 0
    sig.advance(True)
    assert sig.green_age == 1
    sig.request_switch()
    assert sig.green_age == 0
