"""Races between several controllers, and the championship that ranks them."""

from __future__ import annotations

import numpy as np
import pytest

from rl_traffic_lab.agents.baselines import FixedTimeController, make_baselines
from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.evaluation import evaluate, summarize
from rl_traffic_lab.paired import PairedEpisode, Race
from rl_traffic_lab.tournament import Championship
from rl_traffic_lab.training import make_agent, train
from rl_traffic_lab.ui.contenders import Contender
from rl_traffic_lab.ui.theme import CONTROLLER_COLORS
from rl_traffic_lab.ui.tournament_panel import (
    MAX_ENTRANTS,
    assign_colors,
    championship_verdict,
    ordinal,
    race_verdict,
    short_labels,
)


@pytest.fixture
def cfg() -> ExperimentConfig:
    return ExperimentConfig().with_updates(
        sim={"episode_duration": 200},
        traffic={"scenario": "uneven"},
        train={"num_episodes": 3, "eval_every": 0},
    )


def play(event: Race | Championship) -> None:
    step = event.tick if isinstance(event, Race) else event.play_round
    while step():
        pass


def test_every_racer_gets_the_same_cars_and_its_normal_result(cfg):
    controllers = [train(cfg).agent, *make_baselines(cfg).values()]
    race = Race(cfg, controllers, traffic=1)
    while race.tick():
        assert len({side.env.sim.n_arrived for side in race.sides}) == 1
    for side, controller in zip(race.sides, controllers, strict=True):
        assert side.env.episode_metrics() == evaluate(controller, cfg, 2)[1]


def test_a_race_of_two_is_the_side_by_side_episode(cfg):
    a, b = (make_baselines(cfg) for _ in range(2))
    race = Race(cfg, [a["Fixed-time"], a["Max-pressure"]])
    pair = PairedEpisode(cfg, b["Fixed-time"], b["Max-pressure"])
    play(race)
    play(pair)
    assert [s.waited for s in race.sides] == [s.waited for s in pair.sides]


def test_places_follow_the_waiting_time_and_ties_share_a_place(cfg):
    controllers = [FixedTimeController(30), FixedTimeController(10), FixedTimeController(30)]
    race = Race(cfg, controllers)
    assert race.places() == [1, 1, 1]  # nobody has waited yet
    play(race)
    slow, fast, same = (side.waited[-1] for side in race.sides)
    assert slow == same > fast
    assert race.places() == [2, 1, 2]


def test_championship_results_are_the_normal_evaluation(cfg):
    controllers = [make_agent(cfg), train(cfg).agent, *make_baselines(cfg).values()]
    cup = Championship(cfg, controllers, rounds=4)
    play(cup)
    assert cup.done and cup.played == 4 and not cup.play_round()
    standings = cup.standings()
    for row in standings:
        results = evaluate(controllers[row.entrant], cfg, 4)
        assert [r[row.entrant] for r in cup.results] == results
        summary = summarize(results)
        assert row.mean_wait == pytest.approx(summary["mean_wait"]["mean"])
        assert row.mean_wait_ci == pytest.approx(summary["mean_wait"]["ci95"])
        assert row.longest_wait == pytest.approx(summary["max_wait"]["mean"])
        assert row.pedestrian_wait is None
    waits = [row.mean_wait for row in standings]
    assert waits == sorted(waits) and standings[0].place == 1
    assert sorted(row.entrant for row in standings) == list(range(len(controllers)))


def test_difference_to_the_leader_is_measured_round_by_round(cfg):
    controllers = [FixedTimeController(60), FixedTimeController(15), FixedTimeController(60)]
    cup = Championship(cfg, controllers, rounds=5)
    assert cup.standings() == [] and cup.running_averages() == [[], [], []]
    play(cup)
    first, *others = cup.standings()
    assert first.entrant == 1 and first.behind == first.behind_ci == 0 and not first.level
    assert [row.place for row in others] == [2, 2]  # the same plan twice: a shared place
    waits = np.array([[m.mean_wait for m in row] for row in cup.results])
    assert others[0].behind == pytest.approx((waits[:, 0] - waits[:, 1]).mean())
    assert not others[0].level
    averages = cup.running_averages()
    assert averages[1][-1] == pytest.approx(first.mean_wait)
    assert averages[0][0] == pytest.approx(waits[0, 0]) and len(averages[0]) == 5


def test_a_shared_win_counts_for_both(cfg):
    cup = Championship(cfg, [FixedTimeController(20), FixedTimeController(20)], rounds=3)
    play(cup)
    assert [(row.place, row.wins, row.behind) for row in cup.standings()] == [(1, 3, 0), (1, 3, 0)]


def test_one_round_is_never_enough_to_name_a_winner(cfg):
    cup = Championship(cfg, [FixedTimeController(60), FixedTimeController(15)], rounds=5)
    cup.play_round()
    leader, other = cup.standings()
    assert other.behind > 0 and other.level and not leader.level


def test_pedestrians_are_reported_next_to_the_ranking():
    cfg = ExperimentConfig().with_updates(
        sim={"junction": "pedestrian_crossing", "episode_duration": 200}
    )
    cup = Championship(cfg, list(make_baselines(cfg).values()), rounds=2)
    play(cup)
    assert all(row.pedestrian_wait > 0 for row in cup.standings())


def test_nothing_is_learned_and_entrants_must_be_separate(cfg):
    agent = train(cfg).agent
    before = agent.snapshot()
    play(Championship(cfg, [agent, make_agent(cfg)], rounds=2))
    assert np.array_equal(agent.q, before["q"]) and agent.updates == before["updates"]
    for event in (lambda c: Race(cfg, c), lambda c: Championship(cfg, c, 2)):
        with pytest.raises(ValueError, match="own controller"):
            event([agent, agent])


# ------------------------------------------------------------------ what the page says
def test_colours_stay_with_their_controller():
    keys = ["run:a", "agent", "rule:Max-pressure", "run:b", "run:c"]
    colors = assign_colors(keys, {})
    assert list(colors) == keys and len(set(colors.values())) == len(keys)
    assert colors["agent"] == CONTROLLER_COLORS["Q-learning"]
    assert colors["rule:Max-pressure"] == CONTROLLER_COLORS["Max-pressure"]
    fewer = assign_colors(["run:c", "agent"], colors)
    assert fewer == {"run:c": colors["run:c"], "agent": colors["agent"]}
    runs = [f"run:{i}" for i in range(MAX_ENTRANTS)]
    everybody = assign_colors(runs, {})
    assert len(set(everybody.values())) == MAX_ENTRANTS


def test_saved_runs_lose_their_timestamp_unless_that_is_ambiguous():
    def entrant(key: str, label: str) -> Contender:
        return Contender(key, label, "", None)

    a, b = "20260101-101010_fast_s1", "20260102-101010_fast_s1"
    c = "20260102-101010_slow_s1"
    field = [entrant("agent", "Your agent"), entrant("run:c", c)]
    assert short_labels(field) == ["Your agent", "slow_s1"]
    field += [entrant("run:a", a), entrant("run:b", b)]
    assert short_labels(field) == ["Your agent", "slow_s1", a, b]


def test_race_verdict(cfg):
    race = Race(cfg, [FixedTimeController(30), FixedTimeController(10), FixedTimeController(10)])
    names = ["Slow", "A", "B"]
    assert race_verdict(race, names) == "Press Play to start the race."
    race.tick()
    assert race_verdict(race, names) == "Equal so far."
    play(race)
    assert race_verdict(race, names).startswith("A and B win this race: their cars waited")
    assert race_verdict(race, ["x", "x", "x"]).endswith("less than the next.")


def test_championship_verdict_does_not_overclaim(cfg):
    cup = Championship(cfg, [FixedTimeController(60), FixedTimeController(15)], rounds=5)
    assert championship_verdict(cup.standings(), ["Slow", "Fast"]) == ""
    cup.play_round()
    assert "Too close to it to tell who is better: Slow." in championship_verdict(
        cup.standings(), ["Slow", "Fast"]
    )
    play(cup)
    text = championship_verdict(cup.standings(), ["Slow", "Fast"])
    assert text.startswith("Fast has the shortest average wait")
    assert text.endswith("Everybody else is clearly behind.")


def test_ordinals():
    assert [ordinal(n) for n in (1, 2, 3, 4, 11)] == ["1st", "2nd", "3rd", "4th", "11th"]
