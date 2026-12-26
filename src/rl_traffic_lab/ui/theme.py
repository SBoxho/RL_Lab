"""Colours and chart chrome of the dashboard, dark and light.

The categorical order, sequential ramp and status colours come from a palette that was
checked for colour-vision deficiency on both surfaces (#191919 and #ffffff). Python code
always uses the dark values. The light theme has a counterpart for each of them: charts are
translated by :func:`recolor`, and HTML uses the CSS variables behind :func:`css`.

Colours are assigned by *meaning* and never cycled:

* KEEP is always blue, SWITCH is always orange (actions);
* Q-learning and the baselines use the first six categorical slots, in the order in
  which they are always listed. If the agent gets another colour, it swaps with whoever had
  that colour, so no two controllers ever look the same;
* the two sides of the side-by-side view have their own pair, for whoever has no colour;
* traffic lights use the status colours (good / warning / critical).
"""

from __future__ import annotations

from typing import Any

SURFACE = "#191919"
PAGE = "#0b0b0b"
INK = "#efefef"
INK_2 = "#9c9c9c"
GRID = "#303030"
AXIS = "#474747"
NEUTRAL = "#383838"  # diverging midpoint / "unknown"

SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
KEEP_COLOR = SERIES[0]
SWITCH_COLOR = SERIES[1]
ACTION_COLORS = (KEEP_COLOR, SWITCH_COLOR)

CONTROLLER_COLORS = {
    "Q-learning": SERIES[0],
    "Fixed-time": SERIES[1],
    "Queue-based": SERIES[2],
    "Fixed-time (Webster)": SERIES[3],
    "Max-pressure": SERIES[4],
    "Green wave": SERIES[5],
    "Random": INK_2,
}

# Left and right in the side-by-side view. Any controller can be on either side, so these
# are the colours that no controller uses.
SIDE_COLORS = (SERIES[6], SERIES[7])

# Sequential blue ramp, dark → light (for a dark surface the bright end means "more").
BLUE_RAMP = ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"]

STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}
LIGHT_COLORS = {"G": STATUS["good"], "Y": STATUS["warning"], "R": STATUS["critical"]}

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

INSET = "#111111"  # wells inside a card: formulas, bars
TOOLTIP = "#222222"
TOOLTIP_BORDER = "#333333"
MARK = "#ffffff"  # the outline of what is current or chosen

COLOR_NAMES = ("Blue", "Orange", "Turquoise", "Yellow", "Pink", "Green", "Violet", "Red")

# Dark value -> light value of every colour that charts and HTML use.
LIGHT = {
    SURFACE: "#ffffff",
    PAGE: "#f4f5f6",
    INK: "#191919",
    INK_2: "#666666",
    GRID: "#e7e7e7",
    AXIS: "#c2c2c2",
    NEUTRAL: "#dcdcdc",
    INSET: "#f1f2f3",
    TOOLTIP: "#fefefe",
    TOOLTIP_BORDER: "#c3c3c3",
    MARK: "#000000",
    # On a white surface the dark end of the ramp means "more".
    **dict(zip(BLUE_RAMP, reversed(BLUE_RAMP), strict=True)),
    **dict(
        zip(
            SERIES,
            [
                "#257de0",
                "#f47230",
                "#00b894",
                "#f2a600",
                "#ee7fac",
                "#008a17",
                "#6a4ce2",
                "#ec4647",
            ],
            strict=True,
        )
    ),
}


def recolor(value: Any, light: bool) -> Any:
    """A chart option (or any part of it) in the colours of the chosen theme."""
    if not light:
        return value
    if isinstance(value, dict):
        return {k: recolor(v, light) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [recolor(v, light) for v in value]
    return LIGHT.get(value, value) if isinstance(value, str) else value


def css(color: str) -> str:
    """The CSS variable for one of the colours above. It follows the theme by itself."""
    return f"var(--c{color[1:]}, {color})"


def controller_colors(agent_slot: int | None = None) -> dict[str, str]:
    """The colour of every controller, with the agent in the colour of its owner's choice."""
    if agent_slot is None:
        return dict(CONTROLLER_COLORS)
    chosen, given_up = SERIES[agent_slot], CONTROLLER_COLORS["Q-learning"]
    colors = {k: given_up if c == chosen else c for k, c in CONTROLLER_COLORS.items()}
    return colors | {"Q-learning": chosen}


def side_colors(own: tuple[str | None, str | None] = (None, None)) -> tuple[str, str]:
    """The colours of left and right. ``own`` holds the colours that agents bring along.

    The other side gets whichever side colour is easier to tell apart from the agent's: violet
    is too close to blue for some colour-blind people, and red to most of the others.
    """

    def beside(color: str) -> str:
        return SIDE_COLORS[1] if color in (SERIES[0], SIDE_COLORS[0]) else SIDE_COLORS[0]

    left, right = own
    if left is None:
        left = SIDE_COLORS[0] if right is None else beside(right)
    if right is None or right == left:
        right = beside(left)
    return left, right


def _variables(light: bool) -> str:
    return " ".join(f"--c{dark[1:]}: {LIGHT[dark] if light else dark};" for dark in LIGHT)


CSS = f"""
body {{ {_variables(False)} --hairline: rgba(255,255,255,0.08); --quiet: #424242;
       --track: #212121; font-family: {FONT}; }}
body.body--light {{ {_variables(True)} --hairline: rgba(11,11,11,0.12); --quiet: #757575;
       --track: #dfe1e4; --q-primary: {LIGHT[KEEP_COLOR]} !important;
       --q-accent: #d95a17 !important; }}
body.body--dark {{ --q-negative: #ee5a5b !important; }}
body.body--dark, body.body--light {{ background: {css(PAGE)}; color: {css(INK)}; }}
.bg-quiet {{ background: var(--quiet) !important; }}
.text-track {{ color: var(--track) !important; }}
.lab-header {{ background: {css(SURFACE)} !important; color: {css(INK)} !important;
               border-bottom: 1px solid var(--hairline); }}
.lab-card {{ background: {css(SURFACE)}; border: 1px solid var(--hairline);
            border-radius: 14px; box-shadow: none; }}
.lab-muted {{ color: {css(INK_2)}; }}
.lab-kpi-value {{ font-size: 1.45rem; font-weight: 650; color: {css(INK)};
                  font-variant-numeric: tabular-nums; }}
.lab-kpi-label {{ font-size: 0.78rem; color: {css(INK_2)}; letter-spacing: 0.01em; }}
.lab-mono {{ font-family: ui-monospace, "Cascadia Code", Consolas, monospace;
             font-size: 0.85rem; }}
.lab-formula {{ font-family: ui-monospace, "Cascadia Code", Consolas, monospace;
                background: {css(INSET)}; border-radius: 10px; padding: 10px 12px;
                color: {css(INK)};
                white-space: pre-wrap; font-size: 0.85rem; line-height: 1.55; }}
.lab-section-title {{ font-size: 0.95rem; font-weight: 650; color: {css(INK)}; }}
.lab-help {{ color: {css(INK_2)}; font-size: 0.85rem; line-height: 1.45; }}
.lab-grid {{ display: grid; gap: 1rem; width: 100%; grid-template-columns: minmax(0, 1fr); }}
@media (min-width: 1024px) {{
  .lab-grid-side {{ grid-template-columns: minmax(0, 1fr) 410px; }}
  .lab-grid-half {{ grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); }}
}}
.lab-kpis {{ display: grid; gap: 0.5rem; width: 100%;
             grid-template-columns: repeat(auto-fit, minmax(84px, 1fr)); }}
.lab-kpis > * {{ min-width: 0; }}
.lab-tour {{ position: fixed; z-index: 5001; width: min(340px, calc(100vw - 24px));
             padding: 10px 16px 14px; box-shadow: 0 8px 30px rgba(0,0,0,0.45); }}
.lab-tour-offer {{ position: fixed; z-index: 1500; right: 12px; bottom: 12px;
                   max-width: calc(100vw - 24px); box-shadow: 0 4px 18px rgba(0,0,0,0.35); }}
.lab-tour-ring {{ position: fixed; z-index: 5000; border-radius: 17px; pointer-events: none;
                  box-shadow: 0 0 0 3px var(--q-primary), 0 0 0 200vmax rgba(0,0,0,0.45); }}
.q-btn-toggle {{ flex-wrap: wrap; }}
.q-tab-panels {{ background: transparent !important; }}
.nicegui-echart {{ height: 260px; }}
.nicegui-echart.lab-chart-tall {{ height: 320px; }}
"""
