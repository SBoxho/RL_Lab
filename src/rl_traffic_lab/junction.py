"""What a junction looks like: its incoming lanes and its green phases, as plain data.

The simulator, the traffic, the agent's state, the rule-based controllers and the drawing all
read this description. None of them knows how many lanes or phases there are.

* A :class:`Lane` is one queue of cars that all enter from one arm and leave by another.
* A :class:`Crossing` is a place where pedestrians cross the road, with its own light.
* A :class:`GreenPhase` is a set of lanes and crossings that have green together. The signal
  serves the phases in order and starts again after the last one; SWITCH means "go to the next
  phase".

Traffic drives on the right. A phase may only contain lanes whose paths neither cross nor
merge; :class:`Junction` checks this, so an unsafe junction cannot be built.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isclose

ARMS = ("N", "E", "S", "W")  # clockwise


@dataclass(frozen=True, slots=True)
class Lane:
    name: str
    start: str  # the arm the cars come from
    end: str  # the arm they leave by
    main: bool  # part of the main road, which is the busy one in uneven and rush-hour traffic
    share: float = 1.0  # part of its arm's traffic that uses this lane

    def __post_init__(self) -> None:
        if self.start not in ARMS or self.end not in ARMS or self.start == self.end:
            raise ValueError(f"lane {self.name!r} must connect two different arms of {ARMS}")

    @property
    def turn(self) -> str:
        """ "left", "straight" or "right", as seen by the driver."""
        quarter_turns = (ARMS.index(self.end) - ARMS.index(self.start)) % 4
        return {1: "left", 2: "straight", 3: "right"}[quarter_turns]


@dataclass(frozen=True, slots=True)
class Crossing:
    """Pedestrians cross the arms in ``arms``, from either side of the road."""

    name: str
    arms: tuple[str, ...]  # every car path that starts or ends at one of them crosses it
    length: float = 7.0  # metres to walk: two lanes of 3.5 m

    def __post_init__(self) -> None:
        if not self.arms or any(arm not in ARMS for arm in self.arms):
            raise ValueError(f"crossing {self.name!r} must cross arms of {ARMS}")

    def cuts(self, lane: Lane) -> bool:
        return lane.start in self.arms or lane.end in self.arms


@dataclass(frozen=True, slots=True)
class GreenPhase:
    name: str
    short: str
    lanes: tuple[int, ...]  # indices into Junction.lanes
    crossings: tuple[int, ...] = ()  # indices into Junction.crossings


def paths_conflict(a: Lane, b: Lane) -> bool:
    """Would cars from ``a`` and ``b`` meet inside the junction?

    Walking clockwise around the junction, each arm first has its incoming side and then its
    outgoing side. Two paths cross exactly when their end points alternate on that walk.
    """
    if a.start == b.start:
        return False  # neighbouring lanes of the same road
    if a.end == b.end:
        return True  # they merge
    first, last = sorted((2 * ARMS.index(a.start), 2 * ARMS.index(a.end) + 1))
    inside = [first < p < last for p in (2 * ARMS.index(b.start), 2 * ARMS.index(b.end) + 1)]
    return inside[0] != inside[1]


@dataclass(frozen=True, slots=True)
class Junction:
    name: str
    title: str
    lanes: tuple[Lane, ...]
    phases: tuple[GreenPhase, ...]
    crossings: tuple[Crossing, ...] = ()

    def __post_init__(self) -> None:
        if len(self.phases) < 2:
            raise ValueError("a junction needs at least two green phases to switch between")
        for phase in self.phases:
            for i in phase.lanes:
                for j in phase.lanes:
                    if i < j and paths_conflict(self.lanes[i], self.lanes[j]):
                        raise ValueError(
                            f"phase {phase.name!r} gives green to {self.lanes[i].name} and "
                            f"{self.lanes[j].name}, whose paths conflict"
                        )
            for k in phase.crossings:
                for i in phase.lanes:
                    if self.crossings[k].cuts(self.lanes[i]):
                        raise ValueError(
                            f"phase {phase.name!r} gives green to {self.lanes[i].name} and "
                            f"to pedestrians on {self.crossings[k].name}"
                        )
        if {i for phase in self.phases for i in phase.lanes} != set(range(len(self.lanes))):
            raise ValueError("every lane needs a green phase, and every phase existing lanes")
        served = {k for phase in self.phases for k in phase.crossings}
        if served != set(range(len(self.crossings))):
            raise ValueError("every crossing needs a green phase, and every phase existing ones")
        if any(not phase.lanes and not phase.crossings for phase in self.phases):
            raise ValueError("every phase needs a lane or a crossing")
        for arm in {lane.start for lane in self.lanes}:
            if not isclose(sum(lane.share for lane in self.lanes if lane.start == arm), 1.0):
                raise ValueError(f"the traffic shares of the lanes from {arm} must add up to 1")

    @property
    def lane_names(self) -> tuple[str, ...]:
        return tuple(lane.name for lane in self.lanes)

    @property
    def names(self) -> tuple[str, ...]:
        """The lanes, then the crossings: the order of every value that covers both."""
        return self.lane_names + tuple(crossing.name for crossing in self.crossings)

    def slot(self, lane: int) -> int:
        """Position of a lane on its road: 0 is next to the centre line.

        From there outwards: lanes that turn left, go straight and turn right.
        """
        order = ("left", "straight", "right")
        start = self.lanes[lane].start
        road = [i for i, other in enumerate(self.lanes) if other.start == start]
        return sorted(road, key=lambda i: order.index(self.lanes[i].turn)).index(lane)

    def per_phase(self, values: Sequence[int]) -> tuple[int, ...]:
        """Sum the values of the lanes (then crossings, if given) that each phase serves."""
        n = len(self.lanes)
        return tuple(
            sum(values[i] for i in phase.lanes)
            + sum(values[n + k] for k in phase.crossings if n + k < len(values))
            for phase in self.phases
        )


CROSSROADS = Junction(
    name="crossroads",
    title="Crossroads, straight traffic only",
    lanes=(
        Lane("N", start="N", end="S", main=True),
        Lane("S", start="S", end="N", main=True),
        Lane("E", start="E", end="W", main=False),
        Lane("W", start="W", end="E", main=False),
    ),
    phases=(
        GreenPhase("North–South", "NS", lanes=(0, 1)),
        GreenPhase("East–West", "EW", lanes=(2, 3)),
    ),
)

# The main road gets a lane for left turns. They would cross the oncoming cars, so they have
# their own green arrow. As many cars arrive as at the crossroads, and one in four of those on
# the main road turns left.
LEFT_TURNS = Junction(
    name="left_turns",
    title="Crossroads with left-turn lanes",
    lanes=(
        Lane("N", start="N", end="S", main=True, share=0.75),
        Lane("N left", start="N", end="E", main=True, share=0.25),
        Lane("S", start="S", end="N", main=True, share=0.75),
        Lane("S left", start="S", end="W", main=True, share=0.25),
        Lane("E", start="E", end="W", main=False),
        Lane("W", start="W", end="E", main=False),
    ),
    phases=(
        GreenPhase("North–South", "NS", lanes=(0, 2)),
        GreenPhase("North–South left turn", "NS left", lanes=(1, 3)),
        GreenPhase("East–West", "EW", lanes=(4, 5)),
    ),
)

# A side road from the East ends at the main road, so nobody can come from or leave to the West.
# Every arm has two lanes, one for each direction its cars can take. Cars that turn right go
# together with the cars next to them, and the left turn from the North has its own arrow.
T_JUNCTION = Junction(
    name="t_junction",
    title="T-junction with a side road",
    lanes=(
        Lane("N", start="N", end="S", main=True, share=0.75),
        Lane("N left", start="N", end="E", main=True, share=0.25),
        Lane("S", start="S", end="N", main=True, share=0.75),
        Lane("S right", start="S", end="E", main=True, share=0.25),
        Lane("E left", start="E", end="S", main=False, share=0.5),
        Lane("E right", start="E", end="N", main=False, share=0.5),
    ),
    phases=(
        GreenPhase("North–South", "NS", lanes=(0, 2, 3)),
        GreenPhase("North left turn", "N left", lanes=(1,)),
        GreenPhase("East", "E", lanes=(4, 5)),
    ),
)

# A straight road with a crossing for pedestrians. The cars and the pedestrians take turns.
PEDESTRIAN_CROSSING = Junction(
    name="pedestrian_crossing",
    title="Pedestrian crossing on a straight road",
    lanes=(
        Lane("N", start="N", end="S", main=True),
        Lane("S", start="S", end="N", main=True),
    ),
    phases=(
        GreenPhase("North–South", "NS", lanes=(0, 1)),
        GreenPhase("Pedestrians", "Walk", lanes=(), crossings=(0,)),
    ),
    crossings=(Crossing("Pedestrians", arms=("N", "S")),),
)

JUNCTIONS: dict[str, Junction] = {
    j.name: j for j in (CROSSROADS, LEFT_TURNS, T_JUNCTION, PEDESTRIAN_CROSSING)
}
