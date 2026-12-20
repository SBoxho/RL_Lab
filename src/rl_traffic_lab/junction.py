"""What a junction looks like: its incoming lanes and its green phases, as plain data.

The simulator, the traffic, the agent's state, the rule-based controllers and the drawing all
read this description. None of them knows how many lanes or phases there are.

* A :class:`Lane` is one queue of cars that all enter from one arm and leave by another.
* A :class:`GreenPhase` is a set of lanes that have green together. The signal serves the
  phases in order and starts again after the last one; SWITCH means "go to the next phase".

Traffic drives on the right. A phase may only contain lanes whose paths neither cross nor
merge; :class:`Junction` checks this, so an unsafe junction cannot be built.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

ARMS = ("N", "E", "S", "W")  # clockwise


@dataclass(frozen=True, slots=True)
class Lane:
    name: str
    start: str  # the arm the cars come from
    end: str  # the arm they leave by
    main: bool  # part of the main road, which is the busy one in uneven and rush-hour traffic

    def __post_init__(self) -> None:
        if self.start not in ARMS or self.end not in ARMS or self.start == self.end:
            raise ValueError(f"lane {self.name!r} must connect two different arms of {ARMS}")


@dataclass(frozen=True, slots=True)
class GreenPhase:
    name: str
    short: str
    lanes: tuple[int, ...]  # indices into Junction.lanes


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
    lanes: tuple[Lane, ...]
    phases: tuple[GreenPhase, ...]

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
        if {i for phase in self.phases for i in phase.lanes} != set(range(len(self.lanes))):
            raise ValueError("every lane needs a green phase, and every phase existing lanes")

    @property
    def lane_names(self) -> tuple[str, ...]:
        return tuple(lane.name for lane in self.lanes)

    def per_phase(self, values: Sequence[int]) -> tuple[int, ...]:
        """Sum one value per lane over the lanes of each phase."""
        return tuple(sum(values[i] for i in phase.lanes) for phase in self.phases)


CROSSROADS = Junction(
    name="crossroads",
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

JUNCTIONS: dict[str, Junction] = {CROSSROADS.name: CROSSROADS}
