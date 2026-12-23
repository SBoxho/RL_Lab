"""Two linked junctions: cars drive from one light to the next, and one agent runs both."""

from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np
import pytest

from rl_traffic_lab.agents.baselines import GreenWaveController, green_wave, make_baselines
from rl_traffic_lab.agents.q_learning import QLearningAgent
from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.evaluation import evaluate, summarize
from rl_traffic_lab.experiments import comparison_summary, load_run
from rl_traffic_lab.junction import CROSSROADS, LINKED_CROSSROADS, Link
from rl_traffic_lab.paired import PairedEpisode
from rl_traffic_lab.sim.env import Action, TrafficEnv
from rl_traffic_lab.sim.network import RoadNetwork, draw_arrivals
from rl_traffic_lab.sim.signal import Stage
from rl_traffic_lab.training import iter_training, make_agent, run_episode, train
from rl_traffic_lab.ui.session import LabSession, Mode, available_modes

E, W, N, S = range(4)  # lanes of the linked crossroads
WEST, EAST = 0, 1  # its two lights


@pytest.fixture
def cfg() -> ExperimentConfig:
    return ExperimentConfig().with_updates(
        sim={"junction": "linked_crossroads", "episode_duration": 300},
        train={"num_episodes": 3, "eval_every": 0},
    )


def quiet(cfg: ExperimentConfig, *cars: tuple[int, int, int]) -> RoadNetwork:
    """A network with only the given cars: (second, site, lane)."""
    arrivals = tuple(np.zeros((cfg.sim.episode_duration, 4), dtype=np.int8) for _ in range(2))
    for t, site, lane in cars:
        arrivals[site][t, lane] = 1
    network = RoadNetwork(cfg)
    network.reset(arrivals=arrivals)
    return network


def advance(network: RoadNetwork, choose) -> None:
    for site in network.undecided():
        network.act(site, choose(site))
    network.tick()


# ------------------------------------------------------------------ description
def test_links_are_checked():
    for bad, message in [
        ((Link(0, W, 2, W),), "existing"),
        ((Link(0, W, 1, W), Link(0, W, 1, E)), "only one link"),
        ((Link(0, W, 1, W), Link(0, E, 1, W)), "only one link"),
        ((Link(0, W, 1, W), Link(1, W, 0, W)), "circle"),
    ]:
        with pytest.raises(ValueError, match=message):
            replace(LINKED_CROSSROADS, links=bad)


def test_a_single_environment_refuses_linked_junctions(cfg):
    with pytest.raises(ValueError, match="RoadNetwork"):
        TrafficEnv(cfg)


def test_nobody_arrives_from_outside_on_a_link(cfg):
    west, east = draw_arrivals(cfg, np.random.default_rng(1))
    assert west[:, E].sum() == 0 and east[:, W].sum() == 0
    assert all(west[:, lane].sum() > 0 for lane in (W, N, S))
    assert all(east[:, lane].sum() > 0 for lane in (E, N, S))


# ------------------------------------------------------------------ driving
def test_a_car_drives_through_both_lights_without_a_jump(cfg):
    network = quiet(cfg, (0, WEST, W), (0, EAST, E))
    c = cfg.sim
    path: dict[int, list[float]] = {}
    while not network.done:
        advance(network, lambda _: Action.KEEP)
        for site, sim in enumerate(network.sims):
            for car in sim.vehicles():
                second = car.lane in network.layout.links_in(site)
                path.setdefault(car.id, []).append(car.s + second * c.lane_end)
    m = network.episode_metrics()
    assert (m.vehicles_arrived, m.throughput, m.vehicles_completed) == (2, 2, 2)
    assert m.mean_wait == m.second_light_wait == 0
    first, second = path.values()
    assert first == second  # both directions are treated alike
    steps = np.diff(first)
    assert steps.min() > 0 and steps.max() <= c.max_speed + 1e-9
    assert first[-1] > 2 * c.lane_end - 2 * c.max_speed


def test_the_wait_of_a_trip_adds_up_over_both_lights(cfg):
    network = quiet(cfg, (0, WEST, W))
    switched = set()

    def choose(site):  # each light turns red once, just before the car reaches it, then stays
        phase = network.sims[site].signal.served
        due = network.time >= (0 if site == WEST else 25)
        if due and (site not in switched or phase == 1):
            switched.add(site)
            return Action.SWITCH
        return Action.KEEP

    while not network.done:
        advance(network, choose)
    west, east = network.sims
    waits = [sim.completed[0].wait for sim in (west, east)]
    assert min(waits) > 0
    m = network.episode_metrics()
    assert m.mean_wait == m.max_wait == sum(waits)
    assert m.second_light_wait == waits[1]
    assert east.completed[0].earlier_wait == waits[0]


@pytest.mark.parametrize("intensity", [0.12, 0.5])
def test_nothing_collides_or_gets_lost_and_no_jam_lasts_forever(cfg, intensity):
    cfg = cfg.with_updates(traffic={"intensity": intensity}, sim={"episode_duration": 900})
    network = RoadNetwork(cfg)
    network.reset(3)
    rng = np.random.default_rng(3)
    c = cfg.sim
    red = [0, 0]
    fullest = 0
    while not network.done:
        # The East light rarely lets the main road go, so the link fills up.
        advance(network, lambda site: rng.random() < (0.5 if site == WEST else 0.1))
        for link in network.layout.links:
            source, target = network.sims[link.source], network.sims[link.target]
            ahead = [car.s + c.lane_end for car in target.lanes[link.target_lane]]
            road = ahead + [car.s for car in source.lanes[link.lane]]
            assert all(a - c.vehicle_length - b > 0 for a, b in itertools.pairwise(road))
            fullest = max(fullest, sum(not v.crossed for v in target.lanes[link.target_lane]))
        for site, sim in enumerate(network.sims):
            assert sim.n_arrived == sim.in_system() + sim.n_exited
            red[site] = red[site] + 1 if sim.signal.stage is Stage.ALL_RED else 0
            assert red[site] < 60
    assert fullest <= 28  # what fits on 200 m of road
    if intensity == 0.5:
        assert fullest > 20
    m = network.episode_metrics()
    assert m.vehicles_arrived == sum(int(sim.arrivals.sum()) for sim in network.sims)
    assert m.vehicles_arrived == m.vehicles_completed + m.vehicles_in_system


def test_a_full_road_ahead_holds_cars_at_a_green_light(cfg):
    network = RoadNetwork(cfg.with_updates(traffic={"intensity": 0.5}))
    network.reset(1)

    def choose(site):  # West keeps the main road green, East keeps it red
        return Action.SWITCH if site == EAST and network.sims[EAST].signal.served == 0 else 0

    while not network.done:
        advance(network, choose)
    west = network.sims[WEST]
    assert west.lanes[W][0].s == pytest.approx(cfg.sim.stop_line, abs=0.5)
    assert west.vehicles_in_box() == 0 and west.queues()[W] > 10


def test_controllers_see_moving_cars_from_the_usual_distance_only(cfg):
    network = quiet(cfg, (0, WEST, W))
    seen = []
    while not network.done:
        advance(network, lambda _: Action.KEEP)
        east = network.sims[EAST]
        seen += [(car.s >= 0, east.on_road()[W]) for car in east.lanes[W] if not car.crossed]
    assert (False, 0) in seen and (True, 1) in seen
    assert (False, 1) not in seen and (True, 0) not in seen


# ------------------------------------------------------------------ controllers and learning
def test_a_network_of_one_junction_changes_nothing():
    cfg = ExperimentConfig().with_updates(sim={"episode_duration": 200})
    controller = make_baselines(cfg)["Max-pressure"]
    env = TrafficEnv(cfg)
    obs, _ = env.reset(7)
    while not env.done:
        obs = env.step(controller.act(obs).action).obs
    out = run_episode(RoadNetwork(cfg), controller, 7, learn=False, explore=False)
    assert out.metrics == env.episode_metrics()
    assert out.metrics.second_light_wait is None
    assert "second_light_wait" not in out.metrics.as_dict()


def test_green_wave_lets_cars_pass_the_second_light(cfg):
    assert "Green wave" not in make_baselines(ExperimentConfig())
    rules = make_baselines(cfg)
    wave = rules["Green wave"]
    assert (wave.greens, wave.cycle, wave.offset) == ((15, 15), 40, 20)
    waits = {name: summarize(evaluate(c, cfg, 5))["second_light_wait"] for name, c in rules.items()}
    assert waits["Green wave"]["mean"] < 1.0
    assert waits["Fixed-time (Webster)"]["mean"] > 5.0


def test_green_wave_starts_all_lights_together_if_they_are_close(cfg):
    near = cfg.with_updates(sim={"approach_length": 50.0, "exit_length": 20.0})
    assert green_wave(near).offset == 0


def test_green_wave_follows_the_clock(cfg):
    network = RoadNetwork(cfg)
    obs = list(network.reset(0)[0])
    wave = GreenWaveController((15, 15), 5, 20)
    starts: list[list[int]] = [[], []]
    while not network.done:
        for site in network.undecided():
            network.act(site, wave.act(obs[site]).action)
        for site, result in network.tick().results.items():
            obs[site] = result.obs
        for site, sim in enumerate(network.sims):
            if sim.signal.is_green and sim.signal.elapsed == 0 and sim.signal.served == 0:
                starts[site].append(network.time % wave.cycle)
    # A green may start a few seconds late (after a long all-red), but it never drifts away.
    assert all(late <= 5 for late in starts[WEST])
    assert all(20 <= late <= 25 for late in starts[EAST])


def test_one_agent_learns_from_both_lights(cfg):
    seen = []
    agent = make_agent(cfg)
    out = run_episode(
        RoadNetwork(cfg),
        agent,
        1,
        learn=True,
        explore=True,
        on_decision=lambda obs, decision, result: seen.append(obs.site),
    )
    assert out.decisions == agent.updates == len(seen)
    assert set(seen) == {WEST, EAST}
    assert agent.encoder.n_states == 216
    assert agent.encoder.describe(0).startswith("EW queue 0 · NS queue 0")


def test_training_beats_an_untrained_agent(cfg):
    cfg = cfg.with_updates(
        sim={"episode_duration": 600},
        traffic={"scenario": "uneven"},
        agent={"sees": "all_cars", "learning_rate": 0.5, "learning_rate_schedule": "visits"},
        train={"num_episodes": 40},
    )
    wait = [
        summarize(evaluate(agent, cfg, 5))["mean_wait"]["mean"]
        for agent in (make_agent(cfg), train(cfg).agent)
    ]
    assert wait[1] < 0.7 * wait[0]


def test_side_by_side_matches_the_evaluation(cfg):
    rules = make_baselines(cfg)
    pair = PairedEpisode(cfg, rules["Green wave"], rules["Max-pressure"], traffic=1)
    while pair.tick():
        pass
    for side, name in zip(pair.sides, ("Green wave", "Max-pressure"), strict=True):
        m = side.env.episode_metrics()
        assert m == evaluate(rules[name], cfg, 2)[1]
        assert side.waited[-1] == pytest.approx(m.mean_wait * m.vehicles_arrived)
        assert max(side.waiting) == m.max_queue


# ------------------------------------------------------------------ session
def test_learning_live_equals_fast_training(cfg, tmp_path):
    session = LabSession(cfg, root=tmp_path)
    for _ in range(3):
        while session.live.tick() is not None:
            pass
        session.live.reset_episode()
    reference = make_agent(cfg)
    list(iter_training(cfg, reference))
    assert np.array_equal(session.agent.q, reference.q)
    assert np.array_equal(session.agent.visits, reference.visits)


def test_the_panels_follow_the_selected_light(cfg, tmp_path):
    live = LabSession(cfg, root=tmp_path).live
    live.site = EAST
    live.run_until_decision()
    assert live.observation.site == EAST
    assert live.current_decision.episode_label.endswith("East light")
    assert live.current_decision.record is live.last_record is not None
    frame = live.env.snapshot()
    assert len(frame["junctions"]) == 2 and frame["t"] == live.time


def test_the_green_wave_is_only_offered_for_linked_lights(cfg, tmp_path):
    session = LabSession(cfg, root=tmp_path)
    assert Mode.GREEN_WAVE in available_modes(cfg)
    session.live.set_mode(Mode.GREEN_WAVE)
    session.live.site = EAST
    assert session.live.tick() is not None
    session.apply_config(ExperimentConfig())
    assert Mode.GREEN_WAVE not in available_modes(session.config)
    assert session.live.mode is Mode.WEBSTER and session.live.site == 0
    assert session.live.tick() is not None


def test_a_saved_run_keeps_its_layout_and_metric(cfg, tmp_path):
    session = LabSession(cfg, root=tmp_path)
    while session.live.tick() is not None:
        pass
    session.run_comparison(2)
    run = load_run(session.save("linked"))
    assert run.config.sim.layout is LINKED_CROSSROADS is not CROSSROADS
    assert isinstance(run.load_agent(), QLearningAgent)
    summary = comparison_summary(run.comparison)
    assert "second_light_wait" in summary and "Green wave" in summary.index
