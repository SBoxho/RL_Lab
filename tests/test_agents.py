"""Q-learning agent, state encoder and baseline controllers."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from rl_traffic_lab.agents.base import Controller, Decision, LearningController
from rl_traffic_lab.agents.baselines import (
    FixedTimeController,
    MaxPressureController,
    QueueBasedController,
    RandomController,
    make_baselines,
    webster_greens,
)
from rl_traffic_lab.agents.encoders import StateComponents, TabularEncoder
from rl_traffic_lab.agents.q_learning import UNVISITED, QLearningAgent, epsilon_for_episode
from rl_traffic_lab.config import AgentConfig, EpsilonSchedule, ExperimentConfig, Sight
from rl_traffic_lab.sim.env import Action, Observation, StepResult
from rl_traffic_lab.sim.signal import Phase


def obs(ns=0, ew=0, axis=0, age=0, elapsed=None, t=0, moving=(0, 0)) -> Observation:
    return Observation(
        time=t,
        queues=(ns, 0, ew, 0),
        max_waits=(0.0, 0.0, 0.0, 0.0),
        phase=Phase.NS_GREEN if axis == 0 else Phase.EW_GREEN,
        phase_elapsed=10 + age if elapsed is None else elapsed,
        green_axis=axis,
        switch_allowed=True,
        green_age=age,
        on_road=(ns + moving[0], 0, ew + moving[1], 0),
    )


def result(next_obs, rewards, terminated=False, truncated=False) -> StepResult:
    return StepResult(next_obs, float(sum(rewards)), tuple(rewards), terminated, truncated)


# ----------------------------------------------------------------- encoder
def test_encoder_is_a_bijection():
    enc = TabularEncoder(AgentConfig())
    assert enc.n_states == 6 * 6 * 2 * 3
    seen = set()
    for ns in range(6):
        for ew in range(6):
            for axis in range(2):
                for age in range(3):
                    s = enc.index(ns, ew, axis, age)
                    assert enc.decode(s) == StateComponents(ns, ew, axis, age)
                    seen.add(s)
    assert seen == set(range(enc.n_states))


@pytest.mark.parametrize(
    ("n", "expected"), [(0, 0), (1, 1), (2, 1), (3, 2), (5, 2), (6, 3), (14, 4), (15, 5), (99, 5)]
)
def test_queue_bins(n, expected):
    assert TabularEncoder(AgentConfig()).queue_bin(n) == expected


def test_encode_uses_axis_sums_and_age():
    enc = TabularEncoder(AgentConfig())
    s = enc.encode(obs(ns=4, ew=12, axis=1, age=35))
    c = enc.decode(s)
    assert (c.ns_bin, c.ew_bin, c.axis, c.age_bin) == (2, 4, 1, 2)
    assert "EW queue 10–14" in enc.describe(s)


# ----------------------------------------------------------------- Q-learning
def test_q_table_initialisation():
    agent = QLearningAgent(AgentConfig(q_init=-1.5))
    assert agent.q.shape == (216, 2)
    assert np.all(agent.q == -1.5)
    assert np.all(agent.visits == 0)
    assert np.all(agent.greedy_policy() == UNVISITED)


def test_q_update_matches_hand_computation():
    cfg = AgentConfig(learning_rate=0.5, discount_factor=0.9)
    agent = QLearningAgent(cfg, rng=np.random.default_rng(0))
    s_obs, n_obs = obs(ns=3, ew=0), obs(ns=0, ew=7, axis=1)
    s, s2 = agent.encoder.encode(s_obs), agent.encoder.encode(n_obs)
    agent.q[s] = [1.0, 2.0]
    agent.q[s2] = [4.0, -3.0]
    decision = Decision(Action.SWITCH, state=s)
    rewards = (-1.0, -2.0, -3.0)
    rec = agent.learn(s_obs, decision, result(n_obs, rewards))
    G = -1.0 + 0.9 * -2.0 + 0.81 * -3.0
    target = G + 0.9**3 * 4.0
    assert rec.discounted_return == pytest.approx(G)
    assert rec.td_target == pytest.approx(target)
    assert rec.td_error == pytest.approx(target - 2.0)
    assert agent.q[s, 1] == pytest.approx(2.0 + 0.5 * (target - 2.0))
    assert agent.q[s, 0] == 1.0  # other action untouched
    # The record is internally consistent with the applied update.
    assert rec.q_after[1] - rec.q_before[1] == pytest.approx(rec.learning_rate * rec.td_error)
    assert agent.visits[s, 1] == 1


def test_single_step_reduces_to_textbook_update():
    cfg = AgentConfig(learning_rate=0.1, discount_factor=0.95)
    agent = QLearningAgent(cfg)
    o = obs()
    s = agent.encoder.encode(o)
    agent.q[s] = [0.5, 0.0]
    agent.learn(o, Decision(Action.KEEP, state=s), result(o, (1.0,)))
    assert agent.q[s, 0] == pytest.approx(0.5 + 0.1 * (1.0 + 0.95 * 0.5 - 0.5))


def test_terminal_does_not_bootstrap_but_truncation_does():
    agent = QLearningAgent(AgentConfig(learning_rate=1.0, discount_factor=0.9))
    o, o2 = obs(ns=0), obs(ns=8)
    s, s2 = agent.encoder.encode(o), agent.encoder.encode(o2)
    agent.q[s2] = [10.0, 0.0]
    rec_term = agent.learn(o, Decision(Action.KEEP, state=s), result(o2, (1.0,), terminated=True))
    assert rec_term.bootstrap == 0.0 and agent.q[s, 0] == pytest.approx(1.0)
    rec_trunc = agent.learn(o, Decision(Action.KEEP, state=s), result(o2, (1.0,), truncated=True))
    assert rec_trunc.bootstrap == pytest.approx(9.0)
    assert agent.q[s, 0] == pytest.approx(10.0)


def test_greedy_never_explores_and_picks_argmax():
    agent = QLearningAgent(AgentConfig(epsilon_start=1.0), rng=np.random.default_rng(0))
    o = obs(ns=2)
    s = agent.encoder.encode(o)
    agent.q[s] = [-5.0, -1.0]
    for _ in range(200):
        d = agent.act(o, explore=False)
        assert d.action == Action.SWITCH and not d.explored
        assert d.q_values == (-5.0, -1.0)


def test_epsilon_greedy_exploration_rate():
    agent = QLearningAgent(AgentConfig(), rng=np.random.default_rng(1))
    agent.epsilon = 0.3
    o = obs()
    agent.q[agent.encoder.encode(o)] = [1.0, 0.0]
    n = 20_000
    decisions = [agent.act(o) for _ in range(n)]
    explored = sum(d.explored for d in decisions)
    switch = sum(d.action == Action.SWITCH for d in decisions)
    sigma = np.sqrt(n * 0.3 * 0.7)
    assert abs(explored - 0.3 * n) < 4 * sigma
    # Random branch picks SWITCH half of the time; greedy branch never does.
    assert abs(switch - 0.15 * n) < 4 * np.sqrt(n * 0.15 * 0.85)


def test_same_seed_same_decisions():
    def run(seed):
        agent = QLearningAgent(AgentConfig(), rng=np.random.default_rng(seed))
        agent.epsilon = 0.5
        return [agent.act(obs(ns=i % 7)).action for i in range(300)]

    assert run(3) == run(3)
    assert run(3) != run(4)


def test_epsilon_schedules():
    lin = AgentConfig(epsilon_start=1.0, epsilon_min=0.1, epsilon_decay_fraction=0.5)
    values = [epsilon_for_episode(lin, e, 100) for e in range(100)]
    assert values[0] == 1.0 and values[50] == pytest.approx(0.1) and values[-1] == 0.1
    assert all(a >= b for a, b in itertools.pairwise(values))
    exp = AgentConfig(epsilon_schedule=EpsilonSchedule.EXPONENTIAL, epsilon_decay=0.9)
    assert epsilon_for_episode(exp, 2, 100) == pytest.approx(0.81)
    assert epsilon_for_episode(exp, 1000, 100) == exp.epsilon_min


def test_save_load_round_trip(tmp_path):
    agent = QLearningAgent(AgentConfig(learning_rate=0.3), rng=np.random.default_rng(0))
    agent.q[:] = np.random.default_rng(1).normal(size=agent.q.shape)
    agent.visits[5, 1] = 7
    agent.epsilon, agent.episodes_trained = 0.42, 17
    path = agent.save(tmp_path / "agent.npz")
    loaded = QLearningAgent.load(path)
    assert np.array_equal(loaded.q, agent.q)
    assert np.array_equal(loaded.visits, agent.visits)
    assert loaded.epsilon == 0.42 and loaded.episodes_trained == 17
    assert loaded.cfg == agent.cfg


def test_load_snapshot_rejects_wrong_shape():
    agent = QLearningAgent(AgentConfig())
    other = QLearningAgent(AgentConfig(queue_bins=(0, 5)))
    with pytest.raises(ValueError):
        agent.load_snapshot(other.snapshot())


def test_protocols():
    assert isinstance(QLearningAgent(AgentConfig()), LearningController)
    for c in (*make_baselines(ExperimentConfig()).values(), RandomController()):
        assert isinstance(c, Controller)


# ----------------------------------------------------------------- baselines
def test_fixed_time_switches_after_green_time():
    c = FixedTimeController(green_time=30)
    assert c.act(obs(elapsed=25)).action == Action.KEEP
    assert c.act(obs(elapsed=30)).action == Action.SWITCH


def test_fixed_time_can_use_one_green_time_per_axis():
    c = FixedTimeController((20, 10))
    assert c.act(obs(axis=0, elapsed=15)).action == Action.KEEP
    assert c.act(obs(axis=0, elapsed=20)).action == Action.SWITCH
    assert c.act(obs(axis=1, elapsed=10)).action == Action.SWITCH


def test_webster_greens():
    """Balanced: y = 0.12 * 2.004 s per axis, so C = 20 / (1 - 0.481) = 38.5 s and
    each axis gets (38.5 - 10) / 2 = 14.3 s, rounded to the decision point at 15 s."""

    def greens(**traffic):
        return webster_greens(ExperimentConfig().with_updates(traffic=traffic))

    assert greens() == (15, 15)
    ns, ew = greens(scenario="uneven")
    assert ns == 2 * ew == 20  # 3x the demand, but the minimum green is 10 s
    ns, ew = greens(scenario="rush_hour")
    assert ns > ew
    assert greens(intensity=0.01) == (10, 10)  # never below the minimum green
    assert sum(greens(intensity=0.5)) == pytest.approx(110, abs=5)  # capped 120 s cycle


def test_max_pressure_counts_moving_cars():
    c = MaxPressureController(margin=1)
    assert c.act(obs(ew=3)).action == Action.SWITCH
    # Three halted cars on red, but two are still rolling towards the green light.
    assert c.act(obs(ew=3, moving=(2, 0))).action == Action.KEEP
    assert c.act(obs(ns=2, ew=1, axis=1)).action == Action.KEEP  # within the margin
    assert c.act(obs(ew=1)).action == Action.SWITCH  # nobody left to serve
    assert c.act(obs()).action == Action.KEEP  # empty junction


def test_queue_based_rules():
    c = QueueBasedController(threshold=2, max_green=60)
    assert c.act(obs(ns=5, ew=6)).action == Action.KEEP  # within threshold
    assert c.act(obs(ns=1, ew=6)).action == Action.SWITCH  # other axis much longer
    assert c.act(obs(ns=0, ew=1)).action == Action.SWITCH  # served axis empty
    assert c.act(obs(ns=0, ew=0)).action == Action.KEEP  # nobody waiting
    assert c.act(obs(ns=9, ew=1, elapsed=60)).action == Action.SWITCH  # max green
    assert c.act(obs(ns=1, ew=6, axis=1)).action == Action.KEEP  # serving EW already


# ----------------------------------------------------------------- what the agent sees
def test_sight_decides_which_cars_are_in_the_state():
    """One halted car on NS plus four moving ones; on EW only moving cars."""
    o = obs(ns=1, moving=(4, 2))
    halted = TabularEncoder(AgentConfig())
    everything = TabularEncoder(AgentConfig(sees=Sight.ALL_CARS))
    assert halted.count_bins(o) == (1, 0)  # 1 car | 0 cars: EW looks empty
    assert everything.count_bins(o) == (2, 1)  # 5 cars | 2 cars
    assert halted.n_states == everything.n_states == 216
    assert halted.describe(halted.encode(o)).startswith("NS queue 1–2 · EW queue 0")
    assert everything.describe(everything.encode(o)).startswith("NS cars 3–5 · EW cars 1–2")


def test_update_record_shows_what_the_agent_saw():
    agent = QLearningAgent(AgentConfig(sees="all_cars"))
    o = obs(ns=1, moving=(4, 2))
    rec = agent.learn(o, agent.act(o), result(obs(), [-0.1] * 5))
    assert rec.sees is agent.sees is Sight.ALL_CARS
    assert rec.counts == (5, 0, 2, 0)


def test_learning_rate_shrinks_with_visits():
    cfg = AgentConfig(learning_rate=0.5, learning_rate_schedule="visits")
    agent = QLearningAgent(cfg)
    o = obs(ns=2, ew=3)
    decision = Decision(Action.KEEP, state=agent.encoder.encode(o))
    used = [agent.learn(o, decision, result(obs(), [-1.0])).learning_rate for _ in range(4)]
    assert used == pytest.approx([0.5, 0.5, 3**-0.8, 4**-0.8])  # 1 and 2^-0.8 are capped
    assert agent.learning_rate(decision.state, Action.SWITCH) == 0.5  # counted per action
    agent.visits[:] = 100_000
    assert agent.learning_rate(decision.state, Action.KEEP) == cfg.learning_rate_min
    assert QLearningAgent(AgentConfig()).learning_rate(0, 0) == 0.2  # constant by default


def test_learning_rate_bounds_are_checked():
    with pytest.raises(ValueError, match="learning_rate_min"):
        AgentConfig(learning_rate=0.005, learning_rate_schedule="visits")
    AgentConfig(learning_rate=0.005)  # the minimum is irrelevant for a constant rate


def test_configs_from_before_these_settings_mean_the_same_agent():
    data = AgentConfig().model_dump(mode="json")
    for key in list(data):
        if key == "sees" or key.startswith("learning_rate_"):
            del data[key]
    assert AgentConfig.model_validate(data) == AgentConfig()


def test_agent_that_sees_all_cars_survives_saving(tmp_path):
    cfg = AgentConfig(sees="all_cars", learning_rate=0.5, learning_rate_schedule="visits")
    agent = QLearningAgent(cfg)
    loaded = QLearningAgent.load(agent.save(tmp_path / "agent.npz"))
    assert loaded.cfg == cfg and loaded.encoder.sees is Sight.ALL_CARS
