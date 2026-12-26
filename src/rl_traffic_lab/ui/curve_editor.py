"""Python side of the traffic drawing (see curve_editor.js)."""

from __future__ import annotations

from collections.abc import Callable

from nicegui import ui

from rl_traffic_lab.config import MAX_DRAWN
from rl_traffic_lab.ui.theme import SERIES, css


class CurveEditor(ui.element, component="curve_editor.js"):
    """One curve per road, drawn with the mouse, a finger or the arrow keys.

    ``on_draw(road, curve)`` is called after every stroke. Nothing changes on this side until
    then, so whoever owns the data decides what to do with it and calls :meth:`show`.
    """

    COLORS = (SERIES[0], SERIES[1])

    def __init__(self, names: list[str], on_draw: Callable[[int, list[float]], None]) -> None:
        super().__init__()
        self._props |= {
            "values": [[1.0, 1.0] for _ in names],
            "names": names,
            "colors": [css(color) for color in self.COLORS],
            "active": 0,
            "base": 1.0,
            "max": MAX_DRAWN,
            "duration": 60,
        }
        self.classes("w-full")
        self.on("draw", lambda e: on_draw(int(e.args["road"]), [float(v) for v in e.args["curve"]]))

    def show(self, values: list[list[float]], cars_per_minute: float, duration: int) -> None:
        """The curves, what the value 1 stands for, and the length of the episode."""
        self._props["values"] = values
        self._props["base"] = cars_per_minute
        self._props["duration"] = duration
        self.update()

    def choose(self, road: int) -> None:
        self._props["active"] = road
        self.update()
