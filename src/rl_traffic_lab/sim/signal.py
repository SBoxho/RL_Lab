"""Traffic-signal phase state machine.

The controller (RL agent or baseline) can never set lights directly. It can only
*request* a switch. This module turns that request into a safe sequence:

    NS_GREEN ─▶ NS_YELLOW ─▶ ALL_RED_TO_EW ─▶ EW_GREEN ─▶ EW_YELLOW ─▶ ALL_RED_TO_NS ─▶ NS_GREEN

Safety rules enforced here:
* exactly one axis (North–South or East–West) may be non-red at any time;
* a switch is only accepted during a green phase after ``min_green`` seconds;
* yellow lasts exactly ``yellow`` seconds;
* all-red lasts at least ``all_red`` seconds and is extended until the
  intersection reports that the conflict area is clear.
"""

from __future__ import annotations

from enum import IntEnum, StrEnum

from rl_traffic_lab.config import SimConfig

APPROACHES: tuple[str, ...] = ("N", "S", "E", "W")
NS, EW = 0, 1
AXIS_NAMES: tuple[str, str] = ("North–South", "East–West")
AXIS_OF_APPROACH: tuple[int, int, int, int] = (NS, NS, EW, EW)


class Phase(IntEnum):
    NS_GREEN = 0
    NS_YELLOW = 1
    ALL_RED_TO_EW = 2
    EW_GREEN = 3
    EW_YELLOW = 4
    ALL_RED_TO_NS = 5


class Light(StrEnum):
    GREEN = "G"
    YELLOW = "Y"
    RED = "R"


GREEN_PHASES = (Phase.NS_GREEN, Phase.EW_GREEN)
YELLOW_PHASES = (Phase.NS_YELLOW, Phase.EW_YELLOW)
ALL_RED_PHASES = (Phase.ALL_RED_TO_EW, Phase.ALL_RED_TO_NS)

_NEXT = {
    Phase.NS_GREEN: Phase.NS_YELLOW,
    Phase.NS_YELLOW: Phase.ALL_RED_TO_EW,
    Phase.ALL_RED_TO_EW: Phase.EW_GREEN,
    Phase.EW_GREEN: Phase.EW_YELLOW,
    Phase.EW_YELLOW: Phase.ALL_RED_TO_NS,
    Phase.ALL_RED_TO_NS: Phase.NS_GREEN,
}

# Which axis has right of way (green or yellow) in each phase; None during all-red.
_ACTIVE_AXIS = {
    Phase.NS_GREEN: NS,
    Phase.NS_YELLOW: NS,
    Phase.ALL_RED_TO_EW: None,
    Phase.EW_GREEN: EW,
    Phase.EW_YELLOW: EW,
    Phase.ALL_RED_TO_NS: None,
}

# Axis that is served by the current phase or will be served next (useful for display).
_SERVED_AXIS = {
    Phase.NS_GREEN: NS,
    Phase.NS_YELLOW: NS,
    Phase.ALL_RED_TO_EW: EW,
    Phase.EW_GREEN: EW,
    Phase.EW_YELLOW: EW,
    Phase.ALL_RED_TO_NS: NS,
}


class SignalController:
    """Phase timer plus safety logic. Time advances in whole seconds."""

    __slots__ = ("_cfg", "elapsed", "phase", "switches")

    def __init__(self, cfg: SimConfig) -> None:
        self._cfg = cfg
        self.reset()

    def reset(self, phase: Phase = Phase.NS_GREEN, elapsed: int | None = None) -> None:
        """Start in ``phase``. By default the green has already run ``min_green`` seconds,
        so the controller gets its first decision at t = 0."""
        self.phase = phase
        self.elapsed = self._cfg.min_green if elapsed is None else elapsed
        self.switches = 0

    # ------------------------------------------------------------------ queries
    @property
    def is_green(self) -> bool:
        return self.phase in GREEN_PHASES

    @property
    def active_axis(self) -> int | None:
        """Axis with right of way (green or yellow), ``None`` during all-red."""
        return _ACTIVE_AXIS[self.phase]

    @property
    def served_axis(self) -> int:
        """Axis currently served, or about to be served after the transition."""
        return _SERVED_AXIS[self.phase]

    def light(self, approach: int) -> Light:
        axis = AXIS_OF_APPROACH[approach]
        if _ACTIVE_AXIS[self.phase] != axis:
            return Light.RED
        return Light.GREEN if self.phase in GREEN_PHASES else Light.YELLOW

    def lights(self) -> tuple[Light, Light, Light, Light]:
        return tuple(self.light(a) for a in range(4))  # type: ignore[return-value]

    @property
    def can_switch(self) -> bool:
        return self.is_green and self.elapsed >= self._cfg.min_green

    @property
    def green_age(self) -> int:
        """Seconds since a switch became allowed (0 when not in an allowed green)."""
        return max(0, self.elapsed - self._cfg.min_green) if self.is_green else 0

    def is_decision_point(self) -> bool:
        """Controllers are consulted when a switch is allowed, then every decision_interval s."""
        return self.can_switch and self.green_age % self._cfg.decision_interval == 0

    # ------------------------------------------------------------------ commands
    def request_switch(self) -> bool:
        """Begin the green → yellow transition if allowed. Returns True if accepted."""
        if not self.can_switch:
            return False
        self.phase = _NEXT[self.phase]
        self.elapsed = 0
        self.switches += 1
        return True

    def advance(self, conflict_area_clear: bool) -> Phase | None:
        """Advance the timer by one second.

        ``conflict_area_clear`` must be True only when no vehicle is in the box
        and no committed vehicle still has to cross. Returns the new phase if a
        transition happened, else None.
        """
        self.elapsed += 1
        changed: Phase | None = None
        # A loop so that zero-length phases (all_red = 0) are handled correctly.
        while True:
            if self.phase in YELLOW_PHASES and self.elapsed >= self._cfg.yellow:
                self.phase, self.elapsed = _NEXT[self.phase], 0
                changed = self.phase
                continue
            if (
                self.phase in ALL_RED_PHASES
                and self.elapsed >= self._cfg.all_red
                and conflict_area_clear
            ):
                self.phase, self.elapsed = _NEXT[self.phase], 0
                changed = self.phase
            break
        return changed
