"""A single signal-controlled junction with individually simulated vehicles.

Model summary (see docs/ARCHITECTURE.md for the rationale):

* The lanes and the green phases come from the junction description (junction.py). In the
  default junction, four single lanes N, S, E, W go straight through.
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
* Pedestrians wait at a crossing until its light is green. Then they all walk across at
  ``walking_speed``. Nobody starts once the light has left green, and the all-red lasts until
  the last of them has reached the other side.
* At linked junctions (see network.py), a car drives on into the lane of the next junction as
  soon as it is out of the box. Its position there starts below 0: the road between the stop
  lines is longer than the approach. No car enters the box unless the road beyond has room for
  it, so a queue at one junction can block the other one but never lock it up.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from itertools import count

import numpy as np

from rl_traffic_lab.config import SimConfig
from rl_traffic_lab.sim.signal import Light, SignalController, Stage

_EPS = 1e-9


@dataclass(slots=True)
class Vehicle:
    id: int
    lane: int
    s: float  # front-bumper position along its lane (m)
    v: float  # speed (m/s)
    arrival_time: int  # second at which it arrived (possibly into the backlog)
    wait: float = 0.0  # seconds spent halted (including time in the entry backlog)
    committed: bool = False  # passed the yellow "point of no return"
    crossed: bool = False  # front has passed the stop line
    cross_time: int = -1
    halted: bool = False
    stops: int = 0
    earlier_wait: float = 0.0  # seconds spent halted at the junctions before this one


@dataclass(slots=True)
class Pedestrian:
    id: int
    crossing: int
    side: int  # 0 or 1: the side of the road they start from
    arrival_time: int
    start_time: int = -1  # second at which they stepped onto the crossing, -1 while waiting

    @property
    def wait(self) -> int:
        return self.start_time - self.arrival_time


@dataclass(slots=True, frozen=True)
class CompletedVehicle:
    id: int
    lane: int
    wait: float
    travel_time: int
    stops: int
    earlier_wait: float = 0.0


@dataclass(slots=True, frozen=True)
class TickStats:
    """Everything that happened during one simulated second."""

    time: int  # the second that was simulated (t before the tick)
    arrivals: int
    departures: int  # vehicles whose front crossed the stop line this second
    departures_by_lane: tuple[int, ...]
    exits: int  # vehicles that left the simulated area
    queues: tuple[int, ...]  # per lane: halted vehicles before the line + backlog
    max_waits: tuple[float, ...]  # longest wait so far per lane
    lights: tuple[Light, ...]  # per lane: the light in force during this second
    # Per crossing; empty where there is none.
    waiting: tuple[int, ...] = ()  # pedestrians waiting to cross
    walker_max_waits: tuple[float, ...] = ()  # longest wait of a pedestrian still waiting
    walk_lights: tuple[Light, ...] = ()

    @property
    def queue_total(self) -> int:
        """Queued cars (pedestrians are in ``waiting``)."""
        return sum(self.queues)

    @property
    def max_wait(self) -> float:
        return max(self.max_waits + self.walker_max_waits)


class Intersection:
    """The physical world: vehicles, lanes, and the signal they obey."""

    def __init__(self, cfg: SimConfig, arrivals: np.ndarray) -> None:
        self.junction = cfg.layout
        n = len(self.junction.lanes)
        columns = n + len(self.junction.crossings)
        if arrivals.ndim != 2 or arrivals.shape[1] != columns:
            raise ValueError(f"arrivals must have shape (duration, {columns})")
        self.cfg = cfg
        self.arrivals = arrivals
        self.signal = SignalController(cfg)
        self.t = 0
        self.lanes: list[list[Vehicle]] = [[] for _ in range(n)]  # front (largest s) first
        self.backlog: list[deque[int]] = [deque() for _ in range(n)]  # arrival times
        self.completed: list[CompletedVehicle] = []
        self.ids = count()  # shared between linked junctions, so that a car keeps its id
        # Running counters (used by conservation tests and metrics)
        self.n_arrived = 0
        self.n_spawned = 0
        self.n_departed = 0
        self.n_exited = 0
        self.n_blocked = 0  # arrivals that could not enter immediately
        self.n_received = 0  # cars that came from a linked junction
        # What lies beyond the junction, per lane. Without a link: nothing, and cars leave at the
        # end of the lane. The network updates the first two before every second.
        self.next_rear = [math.inf] * n  # rear of the last car on the road ahead
        self.room = [math.inf] * n  # cars that still fit on the road ahead
        self._leave_at = [cfg.lane_end] * n
        self.outbox: list[Vehicle] = []  # left during this second, on their way to the next one
        # Pedestrians, one list per crossing
        self.waiting: list[list[Pedestrian]] = [[] for _ in self.junction.crossings]
        self.walking: list[list[Pedestrian]] = [[] for _ in self.junction.crossings]
        self.walked: list[Pedestrian] = []  # everyone who has stepped onto a crossing
        self.n_pedestrians = 0
        self._walk_time = [
            math.ceil(crossing.length / cfg.walking_speed) for crossing in self.junction.crossings
        ]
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
        return (
            self.vehicles_in_box() == 0 and self.committed_pending() == 0 and not any(self.walking)
        )

    def pedestrians_waiting(self) -> tuple[int, ...]:
        return tuple(len(group) for group in self.waiting)

    def walker_max_waits(self) -> tuple[float, ...]:
        return tuple(
            float(self.t - group[0].arrival_time) if group else 0.0 for group in self.waiting
        )

    def queues(self) -> tuple[int, ...]:
        return tuple(
            sum(1 for v in lane if v.halted and not v.crossed) + len(backlog)
            for lane, backlog in zip(self.lanes, self.backlog, strict=True)
        )

    def on_road(self) -> tuple[int, ...]:
        """All cars still before the stop line, moving or not, plus the entry backlog.

        On a link, moving cars count from the usual entry point on (s = 0)."""
        return tuple(
            sum(1 for v in lane if not v.crossed and (v.s >= 0.0 or v.halted)) + len(backlog)
            for lane, backlog in zip(self.lanes, self.backlog, strict=True)
        )

    def max_waits(self) -> tuple[float, ...]:
        out = []
        for lane, backlog in zip(self.lanes, self.backlog, strict=True):
            m = 0.0
            for veh in lane:
                if not veh.crossed and veh.wait > m:
                    m = veh.wait
            if backlog:
                m = max(m, float(self.t - backlog[0]))
            out.append(m)
        return tuple(out)

    def in_system(self) -> int:
        return sum(len(lane) for lane in self.lanes) + sum(len(b) for b in self.backlog)

    # ------------------------------------------------------------------ links
    def connect(self, lane: int) -> None:
        """Cars on ``lane`` now go to the outbox as soon as their rear has left the box."""
        self._leave_at[lane] = self.cfg.box_end + self.cfg.vehicle_length

    def receive(self, lane: int, veh: Vehicle) -> None:
        """A car from a linked junction joins the end of ``lane``."""
        veh.lane = lane
        veh.s -= self.cfg.lane_end
        veh.arrival_time = self.t
        veh.earlier_wait += veh.wait
        veh.wait, veh.stops, veh.cross_time = 0.0, 0, -1
        veh.crossed = veh.committed = veh.halted = False
        self.lanes[lane].append(veh)
        self.n_arrived += 1
        self.n_spawned += 1
        self.n_received += 1

    # ------------------------------------------------------------------ dynamics
    def request_switch(self) -> bool:
        """Ask the signal to leave the current green. Marks committed vehicles on success."""
        if not self.signal.request_switch():
            return False
        self._mark_committed()
        return True

    def _mark_committed(self) -> None:
        """At the start of yellow: who is too close to the line to stop?"""
        c = self.cfg
        for i in self.junction.phases[self.signal.served].lanes:
            for veh in self.lanes[i]:
                if veh.crossed:
                    continue
                d = c.stop_line - veh.s
                stopping_distance = veh.v * veh.v / (2.0 * c.max_deceleration)
                veh.committed = stopping_distance > d + _EPS

    def tick(self) -> TickStats:
        """Simulate one second and return what happened."""
        c = self.cfg
        t = self.t
        lights = self.signal.lights

        # 1. Move vehicles, lane by lane, front to back.
        departures = [0] * len(self.lanes)
        exits = 0
        for i, lane in enumerate(self.lanes):
            red = lights[i] is not Light.GREEN
            leader_rear = self.next_rear[i]
            for veh in lane:
                must_stop = not veh.crossed and ((red and not veh.committed) or self.room[i] <= 0)
                v = min(veh.v + c.acceleration, c.max_speed)
                if leader_rear < math.inf:
                    gap = leader_rear - veh.s - c.min_gap
                    v = min(v, max(0.0, gap) / self._headway)
                if must_stop:
                    d = max(0.0, c.stop_line - veh.s)
                    v = min(v, d, self._sqrt_2b * math.sqrt(d))
                v = max(0.0, v)
                veh.s += v
                veh.v = v
                if must_stop:
                    veh.s = min(veh.s, c.stop_line)  # guard against float round-off
                if not veh.crossed and veh.s > c.stop_line + _EPS:
                    veh.crossed = True
                    veh.cross_time = t
                    departures[i] += 1
                    self.room[i] -= 1
                leader_rear = veh.s - c.vehicle_length
            # 2. Remove vehicles that left this junction (only the front can).
            linked = self._leave_at[i] < c.lane_end
            while lane and lane[0].s >= self._leave_at[i]:
                veh = lane.pop(0)
                exits += 1
                self.completed.append(
                    CompletedVehicle(
                        veh.id,
                        veh.lane,
                        veh.wait,
                        t + 1 - veh.arrival_time,
                        veh.stops,
                        veh.earlier_wait,
                    )
                )
                if linked:
                    self.outbox.append(veh)

        # 3. New arrivals join the entry backlog; spawn while the entry is free.
        n_arrivals = 0
        if t < self.duration:
            for i, backlog in enumerate(self.backlog):
                k = int(self.arrivals[t, i])
                for _ in range(k):
                    backlog.append(t)
                n_arrivals += k
        for i, (lane, backlog) in enumerate(zip(self.lanes, self.backlog, strict=True)):
            while backlog:
                last_rear = lane[-1].s - c.vehicle_length if lane else math.inf
                if last_rear < c.spawn_clearance:
                    break
                arrival = backlog.popleft()
                speed = c.entry_speed
                if lane:
                    speed = min(speed, max(0.0, last_rear - c.min_gap) / self._headway)
                lane.append(
                    Vehicle(next(self.ids), i, 0.0, speed, arrival, wait=float(t - arrival))
                )
                self.n_spawned += 1
            # Arrivals of this second that could not enter the lane are "blocked".
            self.n_blocked += sum(1 for arrival in backlog if arrival == t)
        self.n_arrived += n_arrivals

        # 4. Pedestrians: arrive, step onto a crossing with a green light, reach the other side.
        walk_lights = self.signal.walk_lights
        n = len(self.lanes)
        for k, (waiting, walking) in enumerate(zip(self.waiting, self.walking, strict=True)):
            walking[:] = [p for p in walking if t - p.start_time < self._walk_time[k]]
            if t < self.duration:
                for _ in range(int(self.arrivals[t, n + k])):
                    waiting.append(Pedestrian(self.n_pedestrians, k, self.n_pedestrians % 2, t))
                    self.n_pedestrians += 1
            if walk_lights[k] is Light.GREEN and waiting:
                for p in waiting:
                    p.start_time = t
                walking.extend(waiting)
                self.walked.extend(waiting)
                waiting.clear()

        # 5. Waiting-time bookkeeping (after movement, so a stopped car waits this second).
        for lane in self.lanes:
            for veh in lane:
                halted = veh.v < c.halt_speed and not veh.crossed
                if halted:
                    veh.wait += 1.0
                    if not veh.halted:
                        veh.stops += 1
                    if veh.committed:
                        veh.committed = False  # a stopped car simply waits for the next green
                veh.halted = halted

        # 6. Advance the signal timer; react to a new stage.
        changed = self.signal.advance(self.conflict_area_clear())
        if changed is Stage.GREEN:
            for veh in self.vehicles():
                veh.committed = False
        elif changed is Stage.ALL_RED:  # vehicles that can still stop must stop
            self._mark_committed_strict()
        elif self.signal.limit_reached:
            self.request_switch()

        self.n_departed += sum(departures)
        self.n_exited += exits
        self.t = t + 1
        return TickStats(
            time=t,
            arrivals=n_arrivals,
            departures=sum(departures),
            departures_by_lane=tuple(departures),
            exits=exits,
            queues=self.queues(),
            max_waits=self.max_waits(),
            lights=lights,
            waiting=self.pedestrians_waiting(),
            walker_max_waits=self.walker_max_waits(),
            walk_lights=walk_lights,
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

        ``cars`` rows are ``[id, lane, s (m), speed (m/s), halted (0/1), wait (s)]``.
        ``pedestrians`` rows are ``[id, crossing, side, progress, wait (s)]``; progress runs
        from 0 to 1 across the road and is -1 while they wait.
        """
        return {
            "t": self.t,
            "phase": self.signal.served,
            "stage": str(self.signal.stage),
            "phase_elapsed": self.signal.elapsed,
            "forced": self.signal.forced,
            "lights": [str(light) for light in self.signal.lights],
            "cars": [
                [
                    veh.id,
                    veh.lane,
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
            "walk": [str(light) for light in self.signal.walk_lights],
            "waiting": list(self.pedestrians_waiting()),
            "pedestrians": [
                [p.id, p.crossing, p.side, -1, self.t - p.arrival_time]
                for group in self.waiting
                for p in group
            ]
            + [
                [
                    p.id,
                    p.crossing,
                    p.side,
                    round((self.t - p.start_time) / self._walk_time[p.crossing], 3),
                    p.wait,
                ]
                for group in self.walking
                for p in group
            ],
        }
