"""A single four-way intersection with individually simulated vehicles.

Model summary (see docs/ARCHITECTURE.md for the rationale):

* Four single-lane approaches N, S, E, W; vehicles drive straight through.
* Each lane has its own 1-D coordinate ``s`` measured at the front bumper:
  0 = entry, ``stop_line`` = 100 m, conflict box up to 120 m, removal at 220 m.
* Every second each vehicle picks the largest speed allowed by
  (1) its acceleration limit and maximum speed,
  (2) a constant-time-gap rule behind its leader (collision-free by construction),
  (3) the stop line, if its light is red/yellow and it is not committed.
* At yellow onset a vehicle that cannot stop using ``max_deceleration`` is
  *committed* and may cross; every other vehicle stops at the line.
* Vehicles that find the lane entry occupied wait in an entry backlog, so no
  demand is ever lost and that waiting time is counted.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from rl_traffic_lab.config import SimConfig
from rl_traffic_lab.sim.signal import (
    AXIS_OF_APPROACH,
    GREEN_PHASES,
    YELLOW_PHASES,
    Light,
    Phase,
    SignalController,
)

_EPS = 1e-9


@dataclass(slots=True)
class Vehicle:
    id: int
    approach: int
    s: float  # front-bumper position along its lane (m)
    v: float  # speed (m/s)
    arrival_time: int  # second at which it arrived (possibly into the backlog)
    wait: float = 0.0  # seconds spent halted (including time in the entry backlog)
    committed: bool = False  # passed the yellow "point of no return"
    crossed: bool = False  # front has passed the stop line
    cross_time: int = -1
    halted: bool = False
    stops: int = 0


@dataclass(slots=True, frozen=True)
class CompletedVehicle:
    id: int
    approach: int
    wait: float
    travel_time: int
    stops: int


@dataclass(slots=True, frozen=True)
class TickStats:
    """Everything that happened during one simulated second."""

    time: int  # the second that was simulated (t before the tick)
    arrivals: int
    departures: int  # vehicles whose front crossed the stop line this second
    departures_by_approach: tuple[int, int, int, int]
    exits: int  # vehicles that left the simulated area
    queues: tuple[int, int, int, int]  # halted vehicles before the line + backlog
    max_waits: tuple[float, float, float, float]  # longest wait so far per approach
    lights: tuple[Light, Light, Light, Light]  # lights in force during this second
    phase_after: Phase

    @property
    def queue_total(self) -> int:
        return sum(self.queues)

    @property
    def max_wait(self) -> float:
        return max(self.max_waits)


class Intersection:
    """The physical world: vehicles, lanes, and the signal they obey."""

    def __init__(self, cfg: SimConfig, arrivals: np.ndarray) -> None:
        if arrivals.ndim != 2 or arrivals.shape[1] != 4:
            raise ValueError("arrivals must have shape (duration, 4)")
        self.cfg = cfg
        self.arrivals = arrivals
        self.signal = SignalController(cfg)
        self.t = 0
        self.lanes: list[list[Vehicle]] = [[] for _ in range(4)]  # front (largest s) first
        self.backlog: list[deque[int]] = [deque() for _ in range(4)]  # arrival times
        self.completed: list[CompletedVehicle] = []
        self._next_id = 0
        # Running counters (used by conservation tests and metrics)
        self.n_arrived = 0
        self.n_spawned = 0
        self.n_departed = 0
        self.n_exited = 0
        self.n_blocked = 0  # arrivals that could not enter immediately
        # Pre-computed constants
        self._sqrt_2b = math.sqrt(2.0 * cfg.comfortable_deceleration)
        # The leader has already moved this second, so to keep `min_gap + T·v` after both
        # moves the follower's speed is bounded by gap / (T + dt) with dt = 1 s.
        self._headway = cfg.time_headway + 1.0

    # ------------------------------------------------------------------ queries
    @property
    def duration(self) -> int:
        return int(self.arrivals.shape[0])

    def vehicles(self):
        for lane in self.lanes:
            yield from lane

    def vehicles_in_box(self) -> int:
        c = self.cfg
        return sum(
            1
            for veh in self.vehicles()
            if veh.crossed and veh.s - c.vehicle_length < c.box_end - _EPS
        )

    def committed_pending(self) -> int:
        return sum(1 for veh in self.vehicles() if veh.committed and not veh.crossed)

    def conflict_area_clear(self) -> bool:
        return self.vehicles_in_box() == 0 and self.committed_pending() == 0

    def queues(self) -> tuple[int, int, int, int]:
        return tuple(  # type: ignore[return-value]
            sum(1 for v in self.lanes[a] if v.halted and not v.crossed) + len(self.backlog[a])
            for a in range(4)
        )

    def on_road(self) -> tuple[int, int, int, int]:
        """All cars still before the stop line, moving or not, plus the entry backlog."""
        return tuple(  # type: ignore[return-value]
            sum(1 for v in self.lanes[a] if not v.crossed) + len(self.backlog[a]) for a in range(4)
        )

    def max_waits(self) -> tuple[float, float, float, float]:
        out = []
        for a in range(4):
            m = 0.0
            for veh in self.lanes[a]:
                if not veh.crossed and veh.wait > m:
                    m = veh.wait
            if self.backlog[a]:
                m = max(m, float(self.t - self.backlog[a][0]))
            out.append(m)
        return tuple(out)  # type: ignore[return-value]

    def in_system(self) -> int:
        return sum(len(lane) for lane in self.lanes) + sum(len(b) for b in self.backlog)

    # ------------------------------------------------------------------ dynamics
    def request_switch(self) -> bool:
        """Ask the signal to leave the current green. Marks committed vehicles on success."""
        axis = self.signal.active_axis
        if not self.signal.request_switch():
            return False
        self._mark_committed(axis)
        return True

    def _mark_committed(self, axis: int | None) -> None:
        c = self.cfg
        for a in range(4):
            if AXIS_OF_APPROACH[a] != axis:
                continue
            for veh in self.lanes[a]:
                if veh.crossed:
                    continue
                d = c.stop_line - veh.s
                stopping_distance = veh.v * veh.v / (2.0 * c.max_deceleration)
                veh.committed = stopping_distance > d + _EPS

    def tick(self) -> TickStats:
        """Simulate one second and return what happened."""
        c = self.cfg
        t = self.t
        lights = self.signal.lights()

        # 1. Move vehicles, lane by lane, front to back.
        departures = [0, 0, 0, 0]
        exits = 0
        for a in range(4):
            lane = self.lanes[a]
            must_stop = lights[a] is not Light.GREEN
            leader_rear = math.inf
            for veh in lane:
                v = min(veh.v + c.acceleration, c.max_speed)
                if leader_rear < math.inf:
                    gap = leader_rear - veh.s - c.min_gap
                    v = min(v, max(0.0, gap) / self._headway)
                if must_stop and not veh.crossed and not veh.committed:
                    d = max(0.0, c.stop_line - veh.s)
                    v = min(v, d, self._sqrt_2b * math.sqrt(d))
                v = max(0.0, v)
                veh.s += v
                veh.v = v
                if must_stop and not veh.crossed and not veh.committed:
                    veh.s = min(veh.s, c.stop_line)  # guard against float round-off
                if not veh.crossed and veh.s > c.stop_line + _EPS:
                    veh.crossed = True
                    veh.cross_time = t
                    departures[a] += 1
                leader_rear = veh.s - c.vehicle_length
            # 2. Remove vehicles that left the simulated area (only the front can).
            while lane and lane[0].s >= c.lane_end:
                veh = lane.pop(0)
                exits += 1
                self.completed.append(
                    CompletedVehicle(
                        veh.id, veh.approach, veh.wait, t + 1 - veh.arrival_time, veh.stops
                    )
                )

        # 3. New arrivals join the entry backlog; spawn while the entry is free.
        n_arrivals = 0
        if t < self.duration:
            for a in range(4):
                k = int(self.arrivals[t, a])
                for _ in range(k):
                    self.backlog[a].append(t)
                n_arrivals += k
        for a in range(4):
            lane, backlog = self.lanes[a], self.backlog[a]
            while backlog:
                last_rear = lane[-1].s - c.vehicle_length if lane else math.inf
                if last_rear < c.spawn_clearance:
                    break
                arrival = backlog.popleft()
                speed = c.entry_speed
                if lane:
                    speed = min(speed, max(0.0, last_rear - c.min_gap) / self._headway)
                lane.append(Vehicle(self._next_id, a, 0.0, speed, arrival, wait=float(t - arrival)))
                self._next_id += 1
                self.n_spawned += 1
            # Arrivals of this second that could not enter the lane are "blocked".
            self.n_blocked += sum(1 for arrival in backlog if arrival == t)
        self.n_arrived += n_arrivals

        # 4. Waiting-time bookkeeping (after movement, so a stopped car waits this second).
        for a in range(4):
            for veh in self.lanes[a]:
                halted = veh.v < c.halt_speed and not veh.crossed
                if halted:
                    veh.wait += 1.0
                    if not veh.halted:
                        veh.stops += 1
                    if veh.committed:
                        veh.committed = False  # a stopped car simply waits for the next green
                veh.halted = halted

        # 5. Advance the signal timer; react to phase changes.
        changed = self.signal.advance(self.conflict_area_clear())
        if changed is not None and changed not in YELLOW_PHASES:
            if changed in GREEN_PHASES:
                for veh in self.vehicles():
                    veh.committed = False
            else:  # entered all-red: vehicles that can still stop must stop
                self._mark_committed_strict()

        self.n_departed += sum(departures)
        self.n_exited += exits
        self.t = t + 1
        return TickStats(
            time=t,
            arrivals=n_arrivals,
            departures=sum(departures),
            departures_by_approach=tuple(departures),  # type: ignore[arg-type]
            exits=exits,
            queues=self.queues(),
            max_waits=self.max_waits(),
            lights=lights,
            phase_after=self.signal.phase,
        )

    def _mark_committed_strict(self) -> None:
        """At the start of all-red, only vehicles that truly cannot stop stay committed."""
        c = self.cfg
        for veh in self.vehicles():
            if veh.committed and not veh.crossed:
                d = c.stop_line - veh.s
                veh.committed = veh.v * veh.v / (2.0 * c.max_deceleration) > d + _EPS

    # ------------------------------------------------------------------ rendering
    def snapshot(self) -> dict:
        """Compact, JSON-serialisable frame for the UI (no pixel coordinates).

        ``cars`` rows are ``[id, approach, s (m), speed (m/s), halted (0/1), wait (s)]``.
        """
        return {
            "t": self.t,
            "phase": int(self.signal.phase),
            "phase_elapsed": self.signal.elapsed,
            "lights": [str(light) for light in self.signal.lights()],
            "cars": [
                [
                    veh.id,
                    veh.approach,
                    round(veh.s, 2),
                    round(veh.v, 2),
                    int(veh.halted),
                    int(veh.wait),
                ]
                for veh in self.vehicles()
            ],
            "queues": list(self.queues()),
            "on_road": list(self.on_road()),
            "backlog": [len(b) for b in self.backlog],
        }
