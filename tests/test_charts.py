"""Chart builders: pure functions from real data to ECharts options (no browser needed)."""

from __future__ import annotations

import numpy as np
import pytest

from rl_traffic_lab.agents.q_learning import QLearningAgent
from rl_traffic_lab.config import AgentConfig
from rl_traffic_lab.junction import LEFT_TURNS
from rl_traffic_lab.ui.charts import (
    POLICY_VIEWS,
    comparison_bars,
    exploration_chart,
    metric_chart,
    moving_average,
    overlay_chart,
    paired_chart,
    policy_grid,
    policy_heatmap,
)
from rl_traffic_lab.ui.components import q_bars_html


def test_moving_average_is_trailing_and_partial_at_start():
    assert moving_average([2.0, 4.0, 6.0, 8.0], window=2) == [2.0, 3.0, 5.0, 7.0]
    assert moving_average([], window=5) == []


def make_agent() -> QLearningAgent:
    return QLearningAgent(AgentConfig(), np.random.default_rng(0), num_episodes=10)


@pytest.mark.parametrize("view", list(POLICY_VIEWS))
def test_policy_grid_shape_and_unvisited_cells(view):
    agent = make_agent()
    grid = policy_grid(agent, phase=0, age_bin=1, view=view)
    n = agent.encoder.n_queue
    assert grid.shape == (n, n)
    if view == "visits":
        assert np.all(grid == 0)
    else:
        # nothing has been learnt yet, so every cell must read as "never visited"
        assert np.all(np.isnan(grid))


def test_policy_heatmap_reflects_the_q_table():
    agent = make_agent()
    enc = agent.encoder
    ns_bin, ew_bin, phase, age_bin = 3, 0, 0, 1
    state = enc.index((ns_bin, ew_bin), phase, age_bin)
    agent.q[state] = [-5.0, -1.0]  # SWITCH is better
    agent.visits[state] = [2, 3]

    opt = policy_heatmap(agent, phase, age_bin, view="policy")
    cells = {(d["value"][0], d["value"][1]): d for d in opt["series"][0]["data"]}
    assert len(cells) == enc.n_queue**2
    assert cells[(ew_bin, ns_bin)]["value"][2] == 1  # argmax = SWITCH

    adv = policy_heatmap(agent, phase, age_bin, view="advantage")
    cells = {(d["value"][0], d["value"][1]): d for d in adv["series"][0]["data"]}
    assert cells[(ew_bin, ns_bin)]["value"][2] == pytest.approx(4.0)


def test_metric_and_exploration_charts_use_given_history():
    history = [
        {
            "episode": i,
            "total_reward": -float(i),
            "epsilon": 1 - i / 10,
            "explored": i,
            "decisions": 10,
            "mean_wait": 5.0,
        }
        for i in range(1, 6)
    ]
    evals = [{"episode": 5, "mean_wait": 4.0}]
    opt = metric_chart(
        history, evals, "Reward", [("total_reward", "Reward")], eval_metric="mean_wait"
    )
    names = [s["name"] for s in opt["series"]]
    assert names[0].endswith("(raw)") and "avg" in names[1] and names[2] == "Greedy eval"
    assert len(opt["series"][0]["data"]) == len(history)
    exp = exploration_chart(history)
    assert exp["series"]


def test_comparison_bars_and_overlay_keep_entity_colours():
    rows = {"Q-learning": {"mean_wait": 5.0}, "Fixed-time": {"mean_wait": 9.0}}
    opt = comparison_bars(rows, [("mean_wait", "Mean wait")], "Seconds")
    assert [s["name"] for s in opt["series"]] == ["Q-learning", "Fixed-time"]
    assert opt["series"][0]["data"] == [5.0]
    assert opt["series"][0]["itemStyle"]["color"] != opt["series"][1]["itemStyle"]["color"]

    curves = {"a": ([1, 2], [0.0, 1.0]), "b": ([1, 2], [1.0, 2.0])}
    ov = overlay_chart(curves, "Reward", {"a": "#338ced", "b": "#e76624"})
    assert len(ov["series"]) == 2


def test_q_bars_mark_the_chosen_action():
    html = q_bars_html((-3.5, -3.2), 1)
    assert "KEEP" in html and "SWITCH" in html
    assert "-3.200" in html or "-3.2" in html


def test_q_bar_points_to_the_better_action():
    """With negative rewards the better action has the smaller |Q|; it must still win."""
    keep_better = q_bars_html((-1.0, -4.0), None)
    assert "right:50%" in keep_better and "width:37.5%" in keep_better
    assert "KEEP looks better by 3.000" in keep_better
    assert "left:50%;top:0" in q_bars_html((-4.0, -1.0), None)
    assert "never updated" in q_bars_html((0.0, 0.0), None)


def test_paired_chart_keeps_the_last_second_and_a_fixed_time_axis():
    values = (list(range(0, 1001)), list(range(0, 2002, 2)))
    opt = paired_chart(values, ["Left: a", "Right: b"], 1500, "Minutes", scale=0.5, digits=1)
    assert (opt["xAxis"]["min"], opt["xAxis"]["max"]) == (0, 1500)
    assert [s["name"] for s in opt["series"]] == ["Left: a", "Right: b"]
    assert [s["data"][-1] for s in opt["series"]] == [[1000, 500.0], [1000, 1000.0]]
    assert all(len(s["data"]) < 220 for s in opt["series"])
    start = paired_chart(([0], [0]), ["a", "b"], 600, "Cars")
    assert [s["data"] for s in start["series"]] == [[[0, 0.0]]] * 2


def test_policy_map_of_three_phases_shows_one_slice():
    agent = QLearningAgent(AgentConfig(), np.random.default_rng(0), junction=LEFT_TURNS)
    state = agent.encoder.index((3, 2, 1), 0, 0)  # NS 3, left turn 2, EW 1
    agent.q[state] = [-5.0, -1.0]
    agent.visits[state] = [2, 3]
    assert policy_grid(agent, 0, 0, "policy", others=(2,))[3, 1] == 1
    assert np.isnan(policy_grid(agent, 0, 0, "policy", others=(0,))).all()
    opt = policy_heatmap(agent, 0, 0, others=(2,))
    assert opt["xAxis"]["name"].startswith("East–West")
    assert opt["yAxis"]["name"].startswith("North–South")
    with pytest.raises(ValueError, match="other phases"):
        policy_grid(agent, 0, 0, "policy")
