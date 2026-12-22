"""Python side of the canvas intersection component (see intersection.js)."""

from __future__ import annotations

from nicegui import ui

from rl_traffic_lab.config import Sight, SimConfig


class IntersectionView(ui.element, component="intersection.js"):
    """Animated top-down intersection. Receives simulator frames and tweens between them."""

    def __init__(self, sim: SimConfig) -> None:
        super().__init__()
        self.set_geometry(sim)
        self.show_sight(False, None)
        self.classes("w-full")

    def set_geometry(self, sim: SimConfig) -> None:
        self._props["geometry"] = {
            "approach": sim.approach_length,
            "box": sim.box_length,
            "exit": sim.exit_length,
            "vehicle_length": sim.vehicle_length,
            "lanes": [
                {
                    "name": lane.name,
                    "start": lane.start,
                    "end": lane.end,
                    "turn": lane.turn,
                    "slot": sim.layout.slot(i),
                }
                for i, lane in enumerate(sim.layout.lanes)
            ],
            "crossings": [
                {"name": crossing.name, "arms": list(crossing.arms)}
                for crossing in sim.layout.crossings
            ],
        }
        self.update()

    def show_sight(self, enabled: bool, sees: Sight | None) -> None:
        """If enabled, dim every car that a controller with this sight cannot count."""
        value = "everything" if not enabled else ("nothing" if sees is None else str(sees))
        if self._props.get("sight") != value:
            self._props["sight"] = value
            self.update()

    def push(
        self, frame: dict, duration_ms: float, sim_seconds: int = 1, event: dict | None = None
    ) -> None:
        """Show ``frame`` and tween to it over ``duration_ms`` (covering ``sim_seconds``)."""
        self.run_method("pushFrame", frame, duration_ms, sim_seconds, event)

    def clear(self, frame: dict) -> None:
        self.run_method("clear", frame)
