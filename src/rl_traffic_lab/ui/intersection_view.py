"""Python side of the canvas intersection component (see intersection.js)."""

from __future__ import annotations

from nicegui import ui

from rl_traffic_lab.config import SimConfig


class IntersectionView(ui.element, component="intersection.js"):
    """Animated top-down intersection. Receives simulator frames and tweens between them."""

    def __init__(self, sim: SimConfig) -> None:
        super().__init__()
        self.set_geometry(sim)
        self.classes("w-full")

    def set_geometry(self, sim: SimConfig) -> None:
        self._props["geometry"] = {
            "approach": sim.approach_length,
            "box": sim.box_length,
            "exit": sim.exit_length,
            "vehicle_length": sim.vehicle_length,
        }
        self.update()

    def push(
        self, frame: dict, duration_ms: float, sim_seconds: int = 1, event: dict | None = None
    ) -> None:
        """Show ``frame`` and tween to it over ``duration_ms`` (covering ``sim_seconds``)."""
        self.run_method("pushFrame", frame, duration_ms, sim_seconds, event)

    def clear(self, frame: dict) -> None:
        self.run_method("clear", frame)
