"""Traffic-signal state machine.

The controller (RL agent or baseline) can never set lights directly. It can only
*request* a switch. This module turns that request into a safe sequence:

    green of phase i ─▶ yellow of phase i ─▶ all red ─▶ green of phase i + 1 ─▶ …

The phases come from the junction description (see junction.py). After the last one, the
first follows again.

Safety rules enforced here:
* only the lanes and crossings of one phase may be non-red at any time;
* a switch is only accepted during a green after ``min_green`` seconds;
* a green ends by itself after ``max_green`` seconds, if that limit is set;
* yellow lasts exactly ``yellow`` seconds;
* all-red lasts at least ``all_red`` seconds and is extended until the
  intersection reports that the conflict area is clear.
"""

from __future__ import annotations

from enum import StrEnum

from rl_traffic_lab.config import SimConfig


class Stage(StrEnum):
    GREEN = "green"
    YELLOW = "yellow"
    ALL_RED = "all_red"


class Light(StrEnum):
    GREEN = "G"
    YELLOW = "Y"
    RED = "R"


_LIGHT = {Stage.GREEN: Light.GREEN, Stage.YELLOW: Light.YELLOW, Stage.ALL_RED: Light.RED}


class SignalController:
    """Phase timer plus safety logic. Time advances in whole seconds."""

    __slots__ = (
        "_cfg",
        "_lights",
        "_n_phases",
        "_walk",
        "elapsed",
        "forced",
        "served",
        "stage",
        "switches",
    )

    def __init__(self, cfg: SimConfig) -> None:
        self._cfg = cfg
        junction = cfg.layout
        self._n_phases = len(junction.phases)
        self._lights = {
            (stage, p): tuple(
                _LIGHT[stage] if lane in phase.lanes else Light.RED
                for lane in range(len(junction.lanes))
            )
            for stage in Stage
            for p, phase in enumerate(junction.phases)
        }
        self._walk = {
            (stage, p): tuple(
                _LIGHT[stage] if k in phase.crossings else Light.RED
                for k in range(len(junction.crossings))
            )
            for stage in Stage
            for p, phase in enumerate(junction.phases)
        }
        self.reset()

    def reset(self, served: int = 0, elapsed: int | None = None) -> None:
        """Start with phase ``served`` on green. By default the green has already run
        ``min_green`` seconds, so the controller gets its first decision at t = 0."""
        self.stage = Stage.GREEN
        self.served = served  # phase that is served now, or next during all-red
        self.elapsed = self._cfg.min_green if elapsed is None else elapsed
        self.switches = 0
        self.forced = False  # the current yellow or all-red was started by the time limit

    # ------------------------------------------------------------------ queries
    @property
    def is_green(self) -> bool:
        return self.stage is Stage.GREEN

    @property
    def lights(self) -> tuple[Light, ...]:
        """The light of every lane."""
        return self._lights[self.stage, self.served]

    @property
    def walk_lights(self) -> tuple[Light, ...]:
        """The light of every pedestrian crossing. Yellow means: do not start to cross."""
        return self._walk[self.stage, self.served]

    @property
    def can_switch(self) -> bool:
        return self.is_green and self.elapsed >= self._cfg.min_green

    @property
    def limit_reached(self) -> bool:
        return self.is_green and 0 < self._cfg.max_green <= self.elapsed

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
        self.forced = self.limit_reached
        self.stage, self.elapsed = Stage.YELLOW, 0
        self.switches += 1
        return True

    def advance(self, conflict_area_clear: bool) -> Stage | None:
        """Advance the timer by one second.

        ``conflict_area_clear`` must be True only when no vehicle is in the box
        and no committed vehicle still has to cross. Returns the new stage if a
        transition happened, else None.
        """
        self.elapsed += 1
        changed: Stage | None = None
        # Two separate checks, so that a zero-length all-red is passed within one second.
        if self.stage is Stage.YELLOW and self.elapsed >= self._cfg.yellow:
            self.served = (self.served + 1) % self._n_phases
            self.stage, self.elapsed = Stage.ALL_RED, 0
            changed = self.stage
        if (
            self.stage is Stage.ALL_RED
            and self.elapsed >= self._cfg.all_red
            and conflict_area_clear
        ):
            self.stage, self.elapsed = Stage.GREEN, 0
            self.forced = False
            changed = self.stage
        return changed
