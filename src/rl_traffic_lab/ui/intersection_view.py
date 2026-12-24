"""Python side of the canvas intersection component (see intersection.js)."""

from __future__ import annotations

from nicegui import ui

from rl_traffic_lab.config import Sight, SimConfig


class IntersectionView(ui.element, component="intersection.js"):
    """Animated top-down view. Receives simulator frames and tweens between them.

    Linked junctions are drawn next to each other, each in its own square.

    ``room_below_px`` keeps the view low enough for the controls under it: it is the height of
    everything in the window except the view (0 = use the full width).
    """

    def __init__(self, sim: SimConfig, room_below_px: int = 0) -> None:
        super().__init__()
        self._room = room_below_px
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
            "sites": list(sim.layout.sites),
            "links": [
                {"lane": link.lane, "target_lane": link.target_lane} for link in sim.layout.links
            ],
        }
        if self._room:
            n = len(sim.layout.sites)
            self.style(
                f"margin: 0 auto; max-width: min({760 if n == 1 else 1400}px, "
                f"max({340 * n}px, calc({n} * (100vh - {self._room}px))))"
            )
        self.update()

    def show_sight(self, enabled: bool, sees: Sight | None) -> None:
        """If enabled, dim every car that a controller with this sight cannot count."""
        value = "everything" if not enabled else ("nothing" if sees is None else str(sees))
        if self._props.get("sight") != value:
            self._props["sight"] = value
            self.update()

    def push(
        self,
        frame: dict,
        duration_ms: float,
        sim_seconds: int = 1,
        events: list[dict] | None = None,
    ) -> None:
        """Show ``frame`` and tween to it over ``duration_ms`` (covering ``sim_seconds``).

        ``events`` are new decisions to flash: ``{site, action, explored, hold}``."""
        self.run_method("pushFrame", frame, duration_ms, sim_seconds, events or [])

    def clear(self, frame: dict) -> None:
        self.run_method("clear", frame)
