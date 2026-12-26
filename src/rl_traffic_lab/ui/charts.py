"""ECharts option builders. Pure functions: data in, options dict out (unit-testable).

Conventions:
* one y-axis per chart; quantities with different units get separate charts;
* raw per-episode values are drawn faint, the moving average solid (2 px);
* greedy evaluations (exploration off) appear as separate markers, so training and
  evaluation performance are never confused;
* every chart has an axis-crosshair tooltip and a legend when it has ≥ 2 series.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from rl_traffic_lab.agents.encoders import TabularEncoder
from rl_traffic_lab.agents.q_learning import QLearningAgent
from rl_traffic_lab.ui.theme import (
    AXIS,
    BLUE_RAMP,
    CONTROLLER_COLORS,
    FONT,
    GRID,
    INK,
    INK_2,
    KEEP_COLOR,
    MARK,
    NEUTRAL,
    SERIES,
    SIDE_COLORS,
    SURFACE,
    SWITCH_COLOR,
    TOOLTIP,
    TOOLTIP_BORDER,
)

MA_WINDOW = 20


def moving_average(values: list[float], window: int = MA_WINDOW) -> list[float | None]:
    """Trailing moving average; the first points average what is available."""
    out: list[float | None] = []
    acc = 0.0
    finite: list[float] = []
    for i, v in enumerate(values):
        finite.append(v)
        acc += v
        if i >= window:
            acc -= finite[i - window]
        out.append(acc / min(i + 1, window))
    return out


def _base(y_name: str, x_name: str = "Episode") -> dict:
    return {
        "backgroundColor": "transparent",
        "animation": False,
        "textStyle": {"fontFamily": FONT, "color": INK_2},
        "grid": {"left": 56, "right": 18, "top": 40, "bottom": 40},
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "line", "lineStyle": {"color": AXIS}},
            "backgroundColor": TOOLTIP,
            "borderColor": TOOLTIP_BORDER,
            "textStyle": {"color": INK},
        },
        "legend": {
            "top": 4,
            "right": 8,
            "textStyle": {"color": INK_2},
            "itemWidth": 14,
            "itemHeight": 8,
        },
        "xAxis": {
            "type": "value",
            "name": x_name,
            "nameLocation": "middle",
            "nameGap": 26,
            "minInterval": 1,
            "axisLine": {"lineStyle": {"color": AXIS}},
            "axisLabel": {"color": INK_2},
            "splitLine": {"show": False},
        },
        "yAxis": {
            "type": "value",
            "name": y_name,
            "nameTextStyle": {"color": INK_2, "align": "left"},
            "axisLine": {"show": False},
            "axisLabel": {"color": INK_2},
            "splitLine": {"lineStyle": {"color": GRID}},
            "scale": True,
        },
        "series": [],
    }


def make_room_for_controller_legend(opt: dict) -> None:
    """Five controller names wrap onto up to three rows in a narrow card."""
    opt["legend"] |= {"left": 8, "itemGap": 12}
    opt["grid"]["top"] = 88


def _line(
    name: str, xs, ys, color: str, *, width: float = 2, opacity: float = 1.0, dashed: bool = False
) -> dict:
    return {
        "name": name,
        "type": "line",
        "showSymbol": False,
        "symbol": "circle",
        "sampling": "lttb",
        "data": [
            [x, None if y is None else round(float(y), 4)] for x, y in zip(xs, ys, strict=True)
        ],
        "lineStyle": {
            "width": width,
            "color": color,
            "opacity": opacity,
            "type": "dashed" if dashed else "solid",
        },
        "itemStyle": {"color": color, "opacity": opacity},
        "emphasis": {"disabled": True},
    }


def _points(name: str, xs, ys, color: str) -> dict:
    return {
        "name": name,
        "type": "scatter",
        "symbolSize": 9,
        "data": [[x, round(float(y), 4)] for x, y in zip(xs, ys, strict=True)],
        "itemStyle": {"color": color, "borderColor": SURFACE, "borderWidth": 2},
        "z": 5,
    }


def _xs(history: list[dict]) -> list[int]:
    return [int(r["episode"]) + 1 for r in history]


def metric_chart(
    history: list[dict],
    evals: list[dict],
    y_name: str,
    metrics: list[tuple[str, str]],
    *,
    eval_metric: str | None = None,
    eval_label: str = "Greedy eval",
    raw_first: bool = True,
) -> dict:
    """Moving averages of ``metrics`` ([(key, label)]) + faint raw values of the first one."""
    opt = _base(y_name)
    xs = _xs(history)
    for i, (key, label) in enumerate(metrics):
        values = [float(r[key]) for r in history]
        color = SERIES[i]
        if i == 0 and raw_first:
            opt["series"].append(_line(f"{label} (raw)", xs, values, color, width=1, opacity=0.3))
        opt["series"].append(_line(f"{label} (avg {MA_WINDOW})", xs, moving_average(values), color))
    if eval_metric and evals:
        opt["series"].append(
            _points(
                eval_label,
                [int(e["episode"]) for e in evals],
                [float(e[eval_metric]) for e in evals],
                SERIES[len(metrics)],
            )
        )
    return opt


def stage_chart(history: list[dict], evals: list[dict], episode: int, num_episodes: int) -> dict:
    """Waiting time over the whole training, with a vertical line at the replayed stage."""
    opt = metric_chart(
        history,
        evals,
        "Seconds",
        [("mean_wait", "Mean wait")],
        eval_metric="mean_wait",
        eval_label="Greedy eval · mean wait",
    )
    opt["xAxis"] |= {"min": 0, "max": num_episodes}
    opt["series"].append(
        {
            "name": "Replayed stage",
            "type": "line",
            "data": [],
            "tooltip": {"show": False},
            "itemStyle": {"color": INK},
            "markLine": {
                "symbol": "none",
                "silent": True,
                "animation": False,
                "lineStyle": {"color": INK, "width": 2, "type": "solid"},
                "label": {"show": False},
                "data": [{"xAxis": episode}],
            },
        }
    )
    return opt


def exploration_chart(history: list[dict]) -> dict:
    opt = _base("Fraction")
    xs = _xs(history)
    opt["yAxis"] |= {"min": 0, "max": 1, "scale": False}
    opt["series"] = [
        _line("ε (exploration rate)", xs, [r["epsilon"] for r in history], SERIES[0]),
        _line(
            "Explored decisions",
            xs,
            [r["explored"] / max(r["decisions"], 1) for r in history],
            SERIES[1],
            width=1.5,
            opacity=0.8,
        ),
    ]
    return opt


def paired_chart(
    values: Sequence[list[int]],
    names: list[str],
    duration: int,
    y_name: str,
    *,
    colors: Sequence[str] = SIDE_COLORS,
    scale: float = 1.0,
    digits: int = 0,
) -> dict:
    """One value per simulated second for each side, on a fixed time axis."""
    opt = _base(y_name, "Time (s)")
    opt["xAxis"] |= {"min": 0, "max": duration}
    opt["yAxis"] |= {"min": 0, "scale": False, "minInterval": 0 if digits else 1}
    opt["legend"] |= {"left": 8, "type": "scroll"}
    opt["grid"]["top"] = 56
    step = max(1, duration // 200)  # 200 points are enough for the width of the chart
    for name, side, color in zip(names, values, colors, strict=True):
        xs = sorted({*range(0, len(side), step), len(side) - 1})
        ys = [round(side[x] * scale, digits) for x in xs]
        opt["series"].append(_line(name, xs, ys, color))
    return opt


# --------------------------------------------------------------------------- policy maps
POLICY_VIEWS = {
    "policy": "Greedy action",
    "advantage": "Q(SWITCH) − Q(KEEP)",
    "q_keep": "Q(s, KEEP)",
    "q_switch": "Q(s, SWITCH)",
    "visits": "Visits",
}


def policy_grid(
    agent: QLearningAgent, phase: int, age_bin: int, view: str, others: tuple[int, ...] = ()
) -> np.ndarray:
    """The requested quantity for every pair of car-count bins (NaN = never visited).

    Rows are the bins of the first phase (North–South), columns those of the last (East–West).
    ``others`` holds the bins of the phases in between, if there are any.
    """
    enc: TabularEncoder = agent.encoder
    if len(others) != enc.n_phases - 2:
        raise ValueError(f"expected the bins of {enc.n_phases - 2} other phases, got {others}")
    n = enc.n_queue
    grid = np.full((n, n), np.nan)
    for row in range(n):
        for col in range(n):
            s = enc.index((row, *others, col), phase, age_bin)
            visits = int(agent.visits[s].sum())
            q = agent.q[s]
            if view == "visits":
                grid[row, col] = visits
            elif visits == 0:
                continue
            elif view == "policy":
                grid[row, col] = float(np.argmax(q))
            elif view == "advantage":
                grid[row, col] = float(q[1] - q[0])
            elif view == "q_keep":
                grid[row, col] = float(q[0])
            elif view == "q_switch":
                grid[row, col] = float(q[1])
            else:
                raise ValueError(view)
    return grid


def _axis_name(enc, phase: int, *, unit: bool = False) -> str:
    """What one axis of the policy map counts, e.g. "North–South queue (vehicles)"."""
    p = enc.junction.phases[phase]
    if not p.lanes:
        return f"{p.name} waiting" + (" (people)" if unit else "")
    if enc.count_name == "queue":
        return f"{p.name} queue" + (" (vehicles)" if unit else "")
    return f"{p.name} {enc.count_name} seen"


def policy_heatmap(
    agent: QLearningAgent,
    phase: int,
    age_bin: int,
    view: str = "policy",
    highlight: tuple[int, int] | None = None,
    selected: tuple[int, int] | None = None,
    others: tuple[int, ...] = (),
) -> dict:
    """Heat map: x = count bin of the last phase (East–West), y = first (North–South)."""
    enc = agent.encoder
    grid = policy_grid(agent, phase, age_bin, view, others)
    labels = enc.queue_labels
    data = []
    for row in range(enc.n_queue):
        for col in range(enc.n_queue):
            s = enc.index((row, *others, col), phase, age_bin)
            visits = int(agent.visits[s].sum())
            v = grid[row, col]
            item: dict = {"value": [col, row, None if math.isnan(v) else round(float(v), 3)]}
            if view == "policy":
                text = "?" if visits == 0 else ("SWITCH" if v == 1 else "KEEP")
                conf = (
                    0.0
                    if visits == 0
                    else min(1.0, 0.35 + 0.65 * math.log1p(visits) / math.log1p(40))
                )
                item["value"][2] = -1 if visits == 0 else int(v)
                item["itemStyle"] = {"opacity": 1.0 if visits == 0 else round(conf, 3)}
                plural = "visit" if visits == 1 else "visits"
                item["label"] = {"formatter": f"{text}\n{visits} {plural}"}
            elif view == "visits":
                item["value"][2] = round(math.log10(1 + visits), 3)
                item["label"] = {"formatter": str(visits)}
            else:
                item["label"] = {"formatter": "?" if math.isnan(v) else f"{v:.2f}"}
            border = None
            if selected == (row, col):
                border = {"borderColor": INK_2, "borderWidth": 3}
            if highlight == (row, col):
                border = {"borderColor": MARK, "borderWidth": 4}
            if border:
                item.setdefault("itemStyle", {}).update(border)
            data.append(item)

    if view == "policy":
        visual = {
            "type": "piecewise",
            "show": False,
            "dimension": 2,
            "pieces": [
                {"value": -1, "label": "never visited", "color": NEUTRAL},
                {"value": 0, "label": "KEEP", "color": KEEP_COLOR},
                {"value": 1, "label": "SWITCH", "color": SWITCH_COLOR},
            ],
        }
    elif view == "advantage":
        m = float(np.nanmax(np.abs(grid))) if np.isfinite(grid).any() else 1.0
        m = max(m, 1e-6)
        visual = {
            "type": "continuous",
            "min": -m,
            "max": m,
            "dimension": 2,
            "calculable": False,
            "orient": "horizontal",
            "left": "center",
            "bottom": 0,
            "itemHeight": 160,
            "text": ["SWITCH better", "KEEP better"],
            "textStyle": {"color": INK_2},
            "inRange": {"color": [KEEP_COLOR, NEUTRAL, SWITCH_COLOR]},
            "outOfRange": {"color": NEUTRAL},
        }
    else:
        finite = grid[np.isfinite(grid)]
        if view == "visits":
            lo, hi = 0.0, max(1.0, float(np.log10(1 + np.nanmax(grid))) if finite.size else 1.0)
            text = ["many visits", "few"]
        else:
            lo = float(finite.min()) if finite.size else -1.0
            hi = float(finite.max()) if finite.size else 0.0
            if hi - lo < 1e-6:
                lo -= 1.0
            text = ["higher Q (better)", "lower Q"]
        visual = {
            "type": "continuous",
            "min": lo,
            "max": hi,
            "dimension": 2,
            "calculable": False,
            "orient": "horizontal",
            "left": "center",
            "bottom": 0,
            "itemHeight": 160,
            "text": text,
            "textStyle": {"color": INK_2},
            "inRange": {"color": BLUE_RAMP},
        }

    label = {"show": True, "color": INK, "fontSize": 11, "lineHeight": 14}
    if view not in ("policy", "advantage"):
        # The ramp runs through light and dark blues: an outline keeps the numbers readable.
        label |= {"textBorderColor": SURFACE, "textBorderWidth": 3}
    return {
        "backgroundColor": "transparent",
        "animation": False,
        "textStyle": {"fontFamily": FONT, "color": INK_2},
        "tooltip": {"show": False},
        "grid": {"left": 70, "right": 16, "top": 16, "bottom": 84 if view != "policy" else 46},
        "xAxis": {
            "type": "category",
            "data": labels,
            "name": _axis_name(enc, -1, unit=True),
            "nameLocation": "middle",
            "nameGap": 28,
            "axisLabel": {"color": INK_2},
            "axisLine": {"lineStyle": {"color": AXIS}},
            "splitArea": {"show": False},
        },
        "yAxis": {
            "type": "category",
            "data": labels,
            "name": _axis_name(enc, 0),
            "nameLocation": "middle",
            "nameGap": 46,
            "axisLabel": {"color": INK_2},
            "axisLine": {"lineStyle": {"color": AXIS}},
        },
        "visualMap": visual,
        "series": [
            {
                "type": "heatmap",
                "data": data,
                "label": label,
                "itemStyle": {"borderColor": SURFACE, "borderWidth": 2, "borderRadius": 6},
                "emphasis": {"itemStyle": {"borderColor": MARK, "borderWidth": 2}},
            }
        ],
    }


# --------------------------------------------------------------------------- comparisons
def comparison_bars(
    summary_rows: dict[str, dict[str, float]],
    metrics: list[tuple[str, str]],
    y_name: str,
    colors: dict[str, str] = CONTROLLER_COLORS,
) -> dict:
    """Grouped bars: metric groups on x, one bar per controller (same unit only)."""
    opt = _base(y_name, x_name="")
    opt["xAxis"] = {
        "type": "category",
        "data": [label for _, label in metrics],
        "axisLabel": {
            "color": INK_2,
            "interval": 0,
            "width": 78,
            "overflow": "break",
            "lineHeight": 14,
        },
        "axisLine": {"lineStyle": {"color": AXIS}},
    }
    opt["yAxis"] |= {"scale": False, "min": 0}
    make_room_for_controller_legend(opt)
    opt["tooltip"] = {
        "trigger": "axis",
        "axisPointer": {"type": "shadow"},
        "backgroundColor": TOOLTIP,
        "borderColor": TOOLTIP_BORDER,
        "textStyle": {"color": INK},
    }
    for i, (controller, stats) in enumerate(summary_rows.items()):
        color = colors.get(controller, SERIES[i % len(SERIES)])
        opt["series"].append(
            {
                "name": controller,
                "type": "bar",
                "barGap": "12%",
                "barMaxWidth": 34,
                "data": [round(float(stats[key]), 2) for key, _ in metrics],
                "itemStyle": {"color": color, "borderRadius": [4, 4, 0, 0]},
            }
        )
    return opt


def overlay_chart(
    curves: dict[str, tuple[list[float], list[float]]],
    y_name: str,
    colors: dict[str, str],
    *,
    x_name: str = "Episode",
    markers: bool = False,
) -> dict:
    """One line per run, e.g. learning curves of several saved experiments."""
    opt = _base(y_name, x_name)
    for name, (xs, ys) in curves.items():
        series = _line(name, xs, ys, colors[name])
        if markers:
            series["showSymbol"] = True
            series["symbolSize"] = 7
        opt["series"].append(series)
    return opt


def race_chart(
    curves: dict[str, tuple[list[int], list[float]]],
    colors: dict[str, str],
    rule: tuple[str, float, str],
    episodes: int,
    *,
    ceiling: float,
    markers: bool,
) -> dict:
    """The learning curves of a race on fixed axes, with a rule (name, wait, colour) as the goal.

    One traffic jam can be twenty times as long as a normal wait. The axis therefore ends at
    ``ceiling``, and a line that leaves the chart keeps its true values.
    """
    opt = overlay_chart(curves, "Seconds", colors, x_name="Training episodes", markers=markers)
    name, wait, color = rule
    opt["series"].append(_line(name, [0, episodes], [wait, wait], color, dashed=True))
    opt["xAxis"] |= {"min": 0, "max": episodes}
    too_high = any(y > ceiling for _, ys in curves.values() for y in ys)
    # None and not left out: ECharts would keep the limit of the options before.
    top = 5 * math.ceil(ceiling / 5) if too_high else None
    opt["yAxis"] |= {"min": 0, "max": top, "scale": False}
    opt["legend"] |= {"left": 8, "type": "scroll"}
    opt["grid"]["top"] = 56
    return opt
