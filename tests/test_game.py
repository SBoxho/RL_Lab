"""The game: a person against a controller, under the same rules."""

from __future__ import annotations

import numpy as np
import pytest

from rl_traffic_lab.agents.base import Controller
from rl_traffic_lab.agents.baselines import make_baselines
from rl_traffic_lab.agents.manual import ManualController
from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.evaluation import evaluate
from rl_traffic_lab.game import Game, GameResult, score
from rl_traffic_lab.sim.env import Action
from rl_traffic_lab.training import make_agent, train


@pytest.fixture
def cfg() -> ExperimentConfig:
    return ExperimentConfig().with_updates(
        sim={"episode_duration": 200}, train={"num_episodes": 3, "eval_every": 0}
    )


def rule(cfg: ExperimentConfig, name: str = "Max-pressure") -> Controller:
    return make_baselines(cfg)[name]


def play(game: Game) -> Game:
    while game.tick():
        pass
    return game


def signal(game: Game, site: int = 0):
    return game.you.env.sims[site].signal


def test_the_player_follows_the_controller_protocol():
    assert isinstance(ManualController(), Controller)


def test_a_request_waits_for_the_next_decision_point(cfg):
    game = Game(cfg, rule(cfg))
    assert game.seconds_to_chance() == 0
    game.tick()  # the decision at t = 0 was to keep: the next one is 5 s later
    assert game.seconds_to_chance() == cfg.sim.decision_interval - 1
    assert game.player.toggle()
    for left in (3, 2, 1, 0):
        game.tick()
        assert signal(game).is_green and game.seconds_to_chance() == left
    game.tick()
    assert not signal(game).is_green and game.seconds_to_chance() is None
    assert signal(game).switches == 1 and not game.player.requested


def test_a_request_can_be_withdrawn(cfg):
    game = Game(cfg, rule(cfg))
    game.tick()
    assert game.player.toggle() and not game.player.toggle()
    play(game)
    assert signal(game).switches == 0


def test_the_minimum_green_holds_for_the_player_too(cfg):
    """Asking all the time is the fastest possible switching, not faster than allowed."""
    game = Game(cfg, rule(cfg))
    greens = []
    while True:
        game.player.requested.add(0)
        before = signal(game).elapsed if signal(game).is_green else None
        chance = game.seconds_to_chance()
        if not game.tick():
            break
        if before is not None and not signal(game).is_green:
            greens.append(before)
            assert chance == 0
    assert len(greens) > 5 and set(greens) == {cfg.sim.min_green}


def test_a_request_is_used_up_by_the_maximum_green(cfg):
    cfg = cfg.with_updates(sim={"max_green": 22})
    game = Game(cfg, rule(cfg))
    while signal(game).elapsed < 21:
        game.tick()
    game.player.toggle()
    while signal(game).is_green:
        game.tick()
    assert signal(game).forced and not game.player.requested
    assert game.player.toggle()  # asked for during the yellow: meant for the next green
    game.tick()
    assert game.player.requested == {0}


def test_both_sides_get_the_same_cars_and_the_opponent_its_normal_result(cfg):
    agent = train(cfg).agent
    game = play(Game(cfg, agent, traffic=1))
    you, opponent = (side.env.sim for side in game.sides)
    assert np.array_equal(you.arrivals, opponent.arrivals)
    assert game.opponent.env.episode_metrics() == evaluate(agent, cfg, 2)[1]


def test_a_short_game_is_the_start_of_the_same_episode(cfg):
    short = play(Game(cfg, rule(cfg), length=80))
    whole = play(Game(cfg, rule(cfg), length=999))
    assert short.time == short.duration == 80 and whole.duration == 200
    assert whole.opponent.waited[:81] == short.opponent.waited
    result = GameResult.of(short, "Max-pressure", "Crossroads")
    m = short.you.env.episode_metrics()
    assert result.your_wait == m.mean_wait and result.length == 80
    assert short.you.waited[-1] == pytest.approx(m.mean_wait * m.vehicles_arrived)


def test_copying_the_opponent_is_a_tie(cfg):
    game, model = Game(cfg, rule(cfg)), rule(cfg)
    while not game.done:
        for site in game.you.env.undecided():
            if model.act(game.you.observations[site]).action is Action.SWITCH:
                game.player.toggle(site)
        game.tick()
    assert game.score == 100 and game.you.waited == game.opponent.waited
    agreement = game.agreement(rule(cfg))
    assert agreement.same == agreement.decisions == len(game.player.log) > 0


def test_score():
    assert score(50, 100) == 200 and score(100, 50) == 50
    assert score(0, 0) == score(7, 7) == 100
    assert score(0, 5) == 999 and score(1, 5000) == 999
    assert score(10_001, 10_000) == 99 and score(10_000, 10_001) == 101  # never a false tie


def test_an_agent_without_experience_has_no_opinion(cfg):
    game = play(Game(cfg, make_agent(cfg)))
    assert game.agreement(make_agent(cfg)).decisions == 0
    trained = game.agreement(train(cfg).agent)
    assert 0 < trained.decisions <= len(game.player.log)


def test_each_linked_light_has_its_own_requests(cfg):
    cfg = cfg.with_updates(sim={"junction": "linked_crossroads"})
    game = Game(cfg, rule(cfg))
    game.tick()
    game.player.toggle(1)
    for _ in range(6):
        game.tick()
    assert [signal(game, site).switches for site in (0, 1)] == [0, 1]
