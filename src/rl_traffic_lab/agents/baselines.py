"""Non-learning reference controllers.

They act through exactly the same decision points and safety rules as the RL
agent, so any difference in performance comes from the policy alone.
"""

from __future__ import annotations

import numpy as np

from rl_traffic_lab.agents.base import Controller, Decision
from rl_traffic_lab.config import ExperimentConfig, Sight
from rl_traffic_lab.sim.arrivals import arrival_rates
from rl_traffic_lab.sim.env import Action, Observation


class FixedTimeController:
    """Classic pre-timed signal. ``green_time`` (s) is one value, or one per axis (NS, EW)."""

    sees = None

    def __init__(self, green_time: int | tuple[int, int] = 30, name: str = "Fixed-time") -> None:
        self.greens = (green_time, green_time) if isinstance(green_time, int) else green_time
        self.name = name

    def begin_episode(self, episode: int | None = None) -> None:
        pass

    def act(self, obs: Observation, explore: bool = True) -> Decision:
        switch = obs.phase_elapsed >= self.greens[obs.green_axis]
        return Decision(Action.SWITCH if switch else Action.KEEP)


MAX_CYCLE = 120.0  # s, for demand so high that Webster's formula has no useful answer


def webster_greens(cfg: ExperimentConfig) -> tuple[int, int]:
    """Green times (NS, EW) from Webster's formula, the textbook fixed-time design.

    The cycle is C = (1.5·L + 5) / (1 − Y). L is the time lost to yellow and all-red per
    cycle and Y sums each axis' busiest demand / saturation flow ratio y. The green time
    C − L is shared in proportion to y, then moved to the nearest decision point.

    It uses the true arrival rates averaged over the episode, as if from a perfect
    traffic count. The learning agent is never given this information.
    """
    sim = cfg.sim
    headway = sim.time_headway + (sim.vehicle_length + sim.min_gap) / sim.max_speed
    rates = arrival_rates(cfg.traffic, sim.episode_duration).mean(axis=0)
    y = [max(rates[0], rates[1]) * headway, max(rates[2], rates[3]) * headway]
    total = sum(y)
    lost = 2 * (sim.yellow + sim.all_red)
    cycle = MAX_CYCLE
    if total < 1:
        cycle = min(cycle, (1.5 * lost + 5) / (1 - total))

    def at_decision_point(green: float) -> int:
        steps = round((green - sim.min_green) / sim.decision_interval)
        return sim.min_green + max(0, steps) * sim.decision_interval

    return (
        at_decision_point((cycle - lost) * y[0] / total),
        at_decision_point((cycle - lost) * y[1] / total),
    )


class QueueBasedController:
    """Greedy actuated control based on the visible queues.

    Switch when the waiting axis has a longer queue than the served axis by more
    than ``threshold`` vehicles, or when the served axis is empty and someone is
    waiting. ``max_green`` (s) forces a switch to avoid starving a short queue.
    """

    name = "Queue-based"
    sees = Sight.HALTED

    def __init__(self, threshold: int = 2, max_green: int = 60) -> None:
        self.threshold = threshold
        self.max_green = max_green

    def begin_episode(self, episode: int | None = None) -> None:
        pass

    def act(self, obs: Observation, explore: bool = True) -> Decision:
        own = obs.ns_queue if obs.green_axis == 0 else obs.ew_queue
        other = obs.ew_queue if obs.green_axis == 0 else obs.ns_queue
        switch = (
            other > own + self.threshold
            or (own == 0 and other > 0)
            or (obs.phase_elapsed >= self.max_green and other > 0)
        )
        return Decision(Action.SWITCH if switch else Action.KEEP)


class MaxPressureController:
    """Switch when more cars are *approaching or waiting* on the red axis than on the green.

    "Pressure" is the number of cars before the stop line, moving ones included. (The full
    max-pressure rule subtracts the cars beyond the junction; here the exits are always
    free.) ``margin`` avoids switching for a one-car difference. It sees more than the
    default Q-learning agent, whose state only counts halted cars.
    """

    name = "Max-pressure"
    sees = Sight.ALL_CARS

    def __init__(self, margin: int = 1) -> None:
        self.margin = margin

    def begin_episode(self, episode: int | None = None) -> None:
        pass

    def act(self, obs: Observation, explore: bool = True) -> Decision:
        pressure = (obs.on_road[0] + obs.on_road[1], obs.on_road[2] + obs.on_road[3])
        own, other = pressure[obs.green_axis], pressure[1 - obs.green_axis]
        switch = other > own + self.margin or (own == 0 and other > 0)
        return Decision(Action.SWITCH if switch else Action.KEEP)


class RandomController:
    """Switches with probability ``p_switch`` at every decision point (a floor)."""

    name = "Random"
    sees = None

    def __init__(self, p_switch: float = 0.5, seed: int = 0) -> None:
        self.p_switch = p_switch
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def begin_episode(self, episode: int | None = None) -> None:
        if episode is not None:
            self.rng = np.random.default_rng([self.seed, episode])

    def act(self, obs: Observation, explore: bool = True) -> Decision:
        switch = self.rng.random() < self.p_switch
        return Decision(Action.SWITCH if switch else Action.KEEP, explored=True)


def make_baselines(cfg: ExperimentConfig) -> dict[str, Controller]:
    """The reference controllers that every evaluation compares the agent with."""
    controllers: list[Controller] = [
        FixedTimeController(),
        QueueBasedController(),
        FixedTimeController(webster_greens(cfg), name="Fixed-time (Webster)"),
        MaxPressureController(),
    ]
    return {c.name: c for c in controllers}
