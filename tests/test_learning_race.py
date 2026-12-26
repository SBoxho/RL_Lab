"""Learning races: real training of several agents at once, compared on the same traffic."""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest

from rl_traffic_lab.agents.baselines import make_baselines
from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.evaluation import evaluate
from rl_traffic_lab.experiments import list_runs, load_run
from rl_traffic_lab.junction import JUNCTIONS
from rl_traffic_lab.training import train
from rl_traffic_lab.ui.charts import race_chart
from rl_traffic_lab.ui.learning_race import (
    LINEUPS,
    MAX_RACERS,
    MIN_RACERS,
    RULE,
    TEST_EPISODES,
    LearningRace,
    Racer,
    differences,
)
from rl_traffic_lab.ui.race_panel import GOAL, final_verdict, leader_text, track_position
from rl_traffic_lab.ui.session import LabSession, Mode

TWO = (
    Racer("Small steps", {"learning_rate": 0.03}),
    Racer("Big steps", {"learning_rate": 0.6}),
)


@pytest.fixture
def base() -> ExperimentConfig:
    return ExperimentConfig().with_updates(
        sim={"episode_duration": 120}, train={"eval_episodes": 3}
    )


def drive(race: LearningRace, until=lambda race: race.exam is not None and race.exam.done) -> None:
    deadline = time.monotonic() + 30
    while not until(race):
        assert time.monotonic() < deadline and race.error is None, race.error
        race.poll()
        time.sleep(0.01)


def run_race(base, racers=TWO, episodes=12, **kwargs) -> LearningRace:
    race = LearningRace(base, racers, episodes, backend="thread", **kwargs)
    race.prepare()
    race.start()
    return race


# ------------------------------------------------------------------ the line-ups
@pytest.mark.parametrize("junction", JUNCTIONS)
def test_every_lineup_fits_every_junction(junction):
    base = ExperimentConfig().with_updates(sim={"junction": junction})
    for racers in LINEUPS.values():
        assert MIN_RACERS <= len(racers) <= MAX_RACERS
        assert len({r.name for r in racers}) == len(racers)
        assert all(len(r.name) <= 24 for r in racers)
        configs = [r.config(base, 300) for r in racers]
        assert all(cfg.sim == base.sim and cfg.traffic == base.traffic for cfg in configs)
        # A line-up answers its own question, whatever the Experiment Lab is set to.
        odd = base.with_updates(
            agent={
                "learning_rate_schedule": "visits",
                "learning_rate": 0.5,
                "learning_rate_min": 0.02,
                "epsilon_schedule": "exponential",
                "epsilon_start": 0.4,
            }
        )
        texts = differences([r.config(odd, 300) for r in racers])
        assert len(set(texts)) == (1 if any(r.luck for r in racers) else len(racers))


def test_differences_name_only_what_varies(base):
    configs = [r.config(base, 10) for r in TWO]
    assert differences(configs) == ["learning rate α 0.03", "learning rate α 0.6"]
    assert "luck" in differences([configs[0], configs[0]])[0]


def test_impossible_fields_are_refused(base):
    with pytest.raises(ValueError, match="2 to 4"):
        LearningRace(base, TWO[:1], 10)
    with pytest.raises(ValueError, match="name"):
        LearningRace(base, [Racer("A"), Racer("a")], 10)
    with pytest.raises(ValueError, match="epsilon_min"):
        LearningRace(base, [Racer("A"), Racer("B", {"epsilon_start": 0, "epsilon_min": 1})], 10)


# ------------------------------------------------------------------ racing
def test_a_race_trains_exactly_like_training_alone(base):
    race = run_race(base)
    drive(race)
    for entry in race.entries:
        alone = train(entry.config)
        assert np.array_equal(entry.agent.q, alone.agent.q)
        assert [row["mean_wait"] for row in entry.history] == [
            e.metrics.mean_wait for e in alone.episodes
        ]
    assert not np.array_equal(race.entries[0].agent.q, race.entries[1].agent.q)
    race.close()


def test_the_exam_and_the_starting_point_are_real_evaluations(base):
    race = run_race(base)
    drive(race)
    cfg = race.entries[0].config
    rule = make_baselines(cfg)[RULE]

    def mean(controller, n) -> float:
        return float(np.mean([m.mean_wait for m in evaluate(controller, cfg, n)]))

    assert race.rule_wait == pytest.approx(mean(rule, TEST_EPISODES))
    standings = {s.entrant: s for s in race.exam.cup.standings()}
    assert standings[2].mean_wait == pytest.approx(mean(rule, 3))
    for i, entry in enumerate(race.entries):
        assert standings[i].mean_wait == pytest.approx(mean(entry.agent, 3))
        tests = race.tests(i, race.episodes)
        assert tests[0] == (0, race.untrained_wait)
        assert tests[-1][0] == race.episodes
        assert tests[-1][1] == pytest.approx(mean(entry.agent, TEST_EPISODES))
        assert race.tests(i, 0) == tests[:1]
    race.close()


def test_twins_differ_only_in_their_luck(base):
    race = run_race(base, [Racer("Twin 1"), Racer("Twin 2", luck=1)])
    drive(race)
    first, second = race.entries
    assert np.array_equal(first.agent.q, train(first.config).agent.q)
    assert not np.array_equal(first.agent.q, second.agent.q)
    assert [r["vehicles_arrived"] for r in first.history] == [
        r["vehicles_arrived"] for r in second.history
    ]
    race.close()


def test_nobody_is_shown_ahead_of_the_slowest(base):
    race = LearningRace(base, TWO, 40, backend="thread")
    assert race.test_every == 2 and race.common_episodes == 0
    fast, slow = race.entries
    fast.history = [{}] * 9
    fast.evals = [{"episode": n} for n in (2, 4, 6, 8)]
    slow.history, slow.evals = [{}] * 5, [{"episode": 2}, {"episode": 4}]
    assert race.common_episodes == 5
    slow.history = [{}] * 6  # its test drive after 6 episodes is still under way
    assert race.common_episodes == 5
    slow.evals.append({"episode": 6})
    assert race.common_episodes == 6


def test_stopping_early_ends_without_a_final(base):
    race = run_race(base, episodes=3000)
    drive(race, lambda r: r.common_episodes > 0)
    race.stop()
    assert race.stopped and not race.training and not race.complete
    race.poll()
    assert race.exam is None and 0 < race.common_episodes < 3000


def test_closed_while_it_was_being_prepared(base):
    race = LearningRace(base, TWO, 10, backend="thread")
    race.close()
    race.prepare()
    race.start()
    assert not race.training and all(e.job is None for e in race.entries)


def test_a_failing_racer_ends_the_race(base):
    race = LearningRace(base, TWO, 3000, backend="thread")
    race.start()
    race.entries[0].job.queue.put(("error", "boom"))
    deadline = time.monotonic() + 10
    while race.training and time.monotonic() < deadline:
        race.poll()
    assert race.error == "boom" and not race.training and race.exam is None


def test_real_processes(base):
    race = LearningRace(base, TWO, 10)
    race.prepare()
    race.start()
    drive(race)
    assert race.complete and all(len(race.tests(i, 10)) > 2 for i in range(2))
    race.close()


# ------------------------------------------------------------------ afterwards
def test_a_racer_can_be_adopted_and_saved(base, tmp_path):
    session = LabSession(base, root=tmp_path, job_backend="thread")
    race = session.start_learning_race(TWO, 12, [4, 6])
    race.prepare()
    race.start()
    drive(race)
    before = session.agent
    entry = race.entries[1]
    path = session.save_racer(entry)
    assert session.agent is before  # saving leaves your agent alone
    run = load_run(path)
    assert list_runs(tmp_path) == [path]
    assert (run.agent_name, run.agent_color, run.config) == ("Big steps", 6, entry.config)
    assert np.array_equal(run.load_agent().q, entry.agent.q)

    session.adopt_racer(entry)
    assert session.config == entry.config and session.live.mode is Mode.GREEDY
    assert np.array_equal(session.agent.q, entry.agent.q)
    assert len(session.history) == 12 and session.evals == entry.evals
    assert session.learning_stages()[0].episode == 0
    assert session.learning_race is race
    session.close()


def test_a_new_race_replaces_the_old_one(base):
    session = LabSession(base, job_backend="thread")
    first = session.start_learning_race(TWO, 3000)
    first.start()
    second = session.start_learning_race(TWO, 3000)
    assert not first.training and session.learning_race is second
    second.start()
    session.close()
    assert not second.training


# ------------------------------------------------------------------ how it is shown
def test_cars_move_towards_the_goal():
    assert track_position(20, 20, 5) == 0 and track_position(5, 20, 5) == GOAL
    assert track_position(12.5, 20, 5) == GOAL / 2
    assert track_position(99, 20, 5) == 0  # worse than untrained
    assert track_position(0, 20, 5) == 97  # never off the track
    assert track_position(3, 5, 5) == 0


def test_leader_text():
    assert "equally" in leader_text(["A", "B"], [9, 9], 0, 100)
    assert leader_text(["A", "B"], [9, 5], 15, 100).startswith("B is in front after 15 of 100")
    assert leader_text(["A", "B"], [5, 5], 15, 100).startswith("A and B are in front")


def test_race_chart_keeps_true_values_above_its_edge():
    curves = {"A": ([0, 5], [9.0, 144.0])}
    colors = {"A": "#338ced"}
    rule = (RULE, 4.0, "#e24d8b")
    option = race_chart(curves, colors, rule, 10, ceiling=22.4, markers=True)
    assert option["yAxis"]["max"] == 25 and option["series"][0]["data"][1] == [5, 144.0]
    assert option["series"][1]["data"] == [[0, 4.0], [10, 4.0]]
    calm = race_chart({"A": ([0], [9.0])}, colors, rule, 10, ceiling=22.4, markers=True)
    assert calm["yAxis"]["max"] is None


def test_final_verdict_compares_agents_round_by_round():
    def verdict(*waits) -> str:
        rounds = [[SimpleNamespace(mean_wait=w) for w in row] for row in zip(*waits, strict=True)]
        return final_verdict(SimpleNamespace(results=rounds), ["A", "B", "C", RULE][-len(waits) :])

    steady, rule = [5.0, 7.0, 6.0, 5.5], [4.0, 6.1, 5.0, 4.4]
    jammed = [5.0, 7.0, 6.0, 60.0]
    worse = [w + 1 + k / 10 for k, w in enumerate(steady)]
    text = verdict(jammed, steady, worse, rule)
    assert text.startswith("B is the best agent: its cars wait 5.9 s")
    assert "Not clearly worse: A (+13.6 s, but its rounds differ a lot)." in text
    assert "C" not in text and f"{RULE}, a simple rule, is still better: 4.9 s." in text
    text = verdict(steady, worse, [w + 0.1 for w in reversed(steady)])
    assert "The other agent is clearly worse." in text and "level with" in text
    assert "is beaten" in verdict(steady, worse, [w + 3 + k for k, w in enumerate(steady)])
