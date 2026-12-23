"""Colours and chart chrome for the dark dashboard.

The categorical order, sequential ramp and status colours come from a validated
dark-mode palette, checked for colour-vision deficiency on the #191919 surface.
Colours are assigned by *meaning* and never cycled:

* KEEP is always blue, SWITCH is always orange (actions);
* Q-learning and the baselines use the first six categorical slots, in the order in
  which they are always listed;
* the two sides of the side-by-side view have their own pair;
* traffic lights use the status colours (good / warning / critical).
"""

from __future__ import annotations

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

CSS = f"""
:root {{ --surface: {SURFACE}; --page: {PAGE}; --ink: {INK}; --ink2: {INK_2}; }}
body {{ background: {PAGE}; font-family: {FONT}; }}
.lab-card {{ background: {SURFACE}; border: 1px solid rgba(255,255,255,0.08);
            border-radius: 14px; box-shadow: none; }}
.lab-muted {{ color: {INK_2}; }}
.lab-kpi-value {{ font-size: 1.45rem; font-weight: 650; color: {INK};
                  font-variant-numeric: tabular-nums; }}
.lab-kpi-label {{ font-size: 0.78rem; color: {INK_2}; letter-spacing: 0.01em; }}
.lab-mono {{ font-family: ui-monospace, "Cascadia Code", Consolas, monospace;
             font-size: 0.85rem; }}
.lab-formula {{ font-family: ui-monospace, "Cascadia Code", Consolas, monospace;
                background: #111; border-radius: 10px; padding: 10px 12px; color: {INK};
                white-space: pre-wrap; font-size: 0.85rem; line-height: 1.55; }}
.lab-section-title {{ font-size: 0.95rem; font-weight: 650; color: {INK}; }}
.lab-help {{ color: {INK_2}; font-size: 0.85rem; line-height: 1.45; }}
.lab-grid {{ display: grid; gap: 1rem; width: 100%; grid-template-columns: minmax(0, 1fr); }}
@media (min-width: 1024px) {{
  .lab-grid-side {{ grid-template-columns: minmax(0, 1fr) 410px; }}
  .lab-grid-half {{ grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); }}
}}
.lab-kpis {{ display: grid; gap: 0.5rem; width: 100%;
             grid-template-columns: repeat(auto-fit, minmax(84px, 1fr)); }}
.lab-kpis > * {{ min-width: 0; }}
.q-btn-toggle {{ flex-wrap: wrap; }}
.q-tab-panels {{ background: transparent !important; }}
.nicegui-echart {{ height: 260px; }}
.nicegui-echart.lab-chart-tall {{ height: 320px; }}
"""
