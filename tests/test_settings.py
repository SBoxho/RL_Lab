"""What the lab remembers, the agent's look and the two themes."""

from __future__ import annotations

import json

import pytest

from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.experiments import list_runs, load_run, read_meta
from rl_traffic_lab.game import GameResult
from rl_traffic_lab.ui import charts
from rl_traffic_lab.ui.contenders import AGENT, RUN, contender_options, make_contender
from rl_traffic_lab.ui.session import LabSession
from rl_traffic_lab.ui.settings import (
    MAX_GAMES,
    Settings,
    add_game_js,
    clean_name,
    parse_settings,
    remember_js,
)
from rl_traffic_lab.ui.theme import (
    BLUE_RAMP,
    CONTROLLER_COLORS,
    LIGHT,
    SERIES,
    SIDE_COLORS,
    controller_colors,
    recolor,
    side_colors,
)

GAME = GameResult(3, "Speedy (300 episodes)", "Crossroads, drawn traffic", 120, 5.5, 4.4, 80)


# ------------------------------------------------------------------ remembering
def test_settings_survive_the_way_through_the_browser():
    cfg = ExperimentConfig().with_updates(
        traffic={"scenario": "drawn", "main_curve": (0.5, 3.0, 1.0)}
    )
    before = Settings(
        light=True,
        agent_name="Speedy",
        agent_color=4,
        config=cfg,
        advanced=True,
        tour_seen=True,
        games=[GAME],
    )
    after = parse_settings(json.loads(before.model_dump_json()))
    assert after == before and after.config == cfg and after.games == [GAME]
    assert LabSession(settings=after).config == cfg


@pytest.mark.parametrize("data", [None, 3, [], "x", {}, {"unknown": 1}])
def test_nothing_useful_gives_the_defaults(data):
    assert parse_settings(data) == Settings()


def test_damaged_parts_fall_back_and_the_rest_is_kept():
    good = json.loads(Settings(games=[GAME]).model_dump_json())["games"][0]
    settings = parse_settings(
        {
            "light": True,
            "agent_name": "max-PRESSURE",  # the name of a rule
            "agent_color": 8,
            "config": {"sim": {"no_such_field": 1}},
            "game_speed": "fast",
            "advanced": "perhaps",
            "tour_seen": None,
            "games": [good, {"traffic": 1}, None, good],
        }
    )
    assert settings == Settings(light=True, games=[GAME, GAME])
    many = parse_settings({"games": [good] * (MAX_GAMES + 5)})
    assert len(many.games) == MAX_GAMES


def test_only_changes_are_written():
    settings = Settings(light=True, agent_name="</script>")
    assert json.dumps({"light": True}) in remember_js(settings, ["light"])
    assert "agent_name" not in remember_js(settings, ["light"])
    assert "</script>" not in remember_js(settings, ["agent_name"])
    settings.games.append(GAME)
    assert GAME.opponent in add_game_js(settings)


def test_names():
    assert clean_name("  Speedy   the  2nd ") == "Speedy the 2nd"
    assert clean_name("your AGENT") == clean_name(None) == clean_name(" ") == ""
    assert len(clean_name("x" * 99)) == 24
    for taken in ("you", "Untrained agent", "Green wave", "fixed-time"):
        with pytest.raises(ValueError, match="already"):
            clean_name(taken)


# ------------------------------------------------------------------ the agent's look
def test_a_saved_run_keeps_its_name_and_colour(tmp_path):
    settings = Settings(agent_name="Speedy", agent_color=5)
    session = LabSession(root=tmp_path, settings=settings)
    path = session.save("fast")
    settings.agent_name, settings.agent_color = "Rocket", 2
    assert read_meta(path)["agent"] == {"name": "Speedy", "color": 5}

    options = contender_options(session)
    assert options[AGENT] == "Rocket"
    assert options[RUN + path.name] == f"Saved run · Speedy · {path.name}"
    saved, yours = (make_contender(session, key) for key in (RUN + path.name, AGENT))
    assert (saved.short, saved.color) == ("Speedy", SERIES[5])
    assert (yours.label, yours.color) == ("Rocket", SERIES[2])

    session.load_run(load_run(path))  # now it is your agent, with its own look
    assert (settings.agent_name, settings.agent_color) == ("Speedy", 5)


@pytest.mark.parametrize(
    "look", [None, "x", {"name": 3, "color": "red"}, {"name": "Max-pressure", "color": 99}]
)
def test_older_or_edited_runs_still_load(tmp_path, look):
    session = LabSession(root=tmp_path)
    path = session.save("old")
    meta = read_meta(path)
    meta["agent"] = look
    (path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert list_runs(tmp_path) == [path]
    contender_options(session)
    session.load_run(load_run(path))
    assert session.settings.agent_label == "Your agent"


# ------------------------------------------------------------------ colours
@pytest.mark.parametrize("slot", [None, *range(8)])
def test_no_two_controllers_share_a_colour(slot):
    colors = controller_colors(slot)
    assert colors.keys() == CONTROLLER_COLORS.keys()
    assert len(set(colors.values())) == len(colors)
    assert colors["Q-learning"] == SERIES[slot or 0]


def test_the_two_sides_always_differ():
    assert side_colors() == SIDE_COLORS
    for own in SERIES:
        for left, right in (side_colors((own, None)), side_colors((None, own))):
            assert left != right and own in (left, right)
        assert len(set(side_colors((own, own)))) == 2


def test_every_colour_of_a_chart_has_a_light_counterpart():
    history = [
        {"episode": i, "reward": 1.0, "mean_wait": 2.0, "epsilon": 0.5, "explored": 1}
        | {"decisions": 2}
        for i in range(3)
    ]
    session = LabSession()
    options = [
        charts.stage_chart(history, [{"episode": 2, "mean_wait": 1.0}], 1, 3),
        charts.exploration_chart(history),
        charts.paired_chart([[1, 2], [2, 3]], ["a", "b"], 2, "Cars"),
        charts.comparison_bars({"Q-learning": {"x": 1.0}}, [("x", "X")], "Seconds"),
        *(charts.policy_heatmap(session.agent, 0, 0, view) for view in charts.POLICY_VIEWS),
    ]

    def colors(value) -> set[str]:
        if isinstance(value, dict):
            return set().union(*map(colors, value.values()))
        if isinstance(value, list | tuple):
            return set().union(*map(colors, value))
        return {value} if isinstance(value, str) and value.startswith("#") else set()

    used = colors(options)
    assert used and used <= LIGHT.keys()
    assert colors(recolor(options, True)) == {LIGHT[c] for c in used}
    assert recolor(options, False) is options
    assert LIGHT[BLUE_RAMP[0]] == BLUE_RAMP[-1]  # "more" is dark on white
