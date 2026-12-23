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
    """Classic pre-timed signal. ``green_time`` (s) is one value, or one per phase."""

    sees = None

    def __init__(self, green_time: int | tuple[int, ...] = 30, name: str = "Fixed-time") -> None:
        self.green_time = green_time
        self.name = name

    def begin_episode(self, episode: int | None = None) -> None:
        pass

    def act(self, obs: Observation, explore: bool = True) -> Decision:
        green = self.green_time
        if not isinstance(green, int):
            green = green[obs.phase]
        switch = obs.phase_elapsed >= green
        return Decision(Action.SWITCH if switch else Action.KEEP)


MAX_CYCLE = 120.0  # s, for demand so high that Webster's formula has no useful answer


def webster_greens(cfg: ExperimentConfig) -> tuple[int, ...]:
    """Green time of each phase from Webster's formula, the textbook fixed-time design.

    The cycle is C = (1.5·L + 5) / (1 − Y). L is the time lost to yellow and all-red per
    cycle and Y sums each phase's busiest demand / saturation flow ratio y. The green time
    C − L is shared in proportion to y, then moved to the nearest decision point.

    It uses the true arrival rates averaged over the episode, as if from a perfect
    traffic count. The learning agent is never given this information.
    """
    sim = cfg.sim
    headway = sim.time_headway + (sim.vehicle_length + sim.min_gap) / sim.max_speed
    rates = arrival_rates(cfg.traffic, sim.episode_duration, sim.layout).mean(axis=0)
    # A phase for pedestrians only has no queue of cars to clear, so it gets the minimum green.
    y = [max((rates[i] for i in phase.lanes), default=0.0) * headway for phase in sim.layout.phases]
    total = sum(y)
    lost = len(y) * (sim.yellow + sim.all_red)
    cycle = MAX_CYCLE
    if total < 1:
        cycle = min(cycle, (1.5 * lost + 5) / (1 - total))

    def at_decision_point(green: float) -> int:
        steps = round((green - sim.min_green) / sim.decision_interval)
        return sim.min_green + max(0, steps) * sim.decision_interval

    return tuple(at_decision_point((cycle - lost) * share / total) for share in y)


class GreenWaveController:
    """The same fixed-time plan at every light, shifted from one light to the next.

    All lights follow one clock. ``offset`` (s) is how much later the plan starts at the next
    site, chosen so that cars released by one light find the next one green.
    """

    name = "Green wave"
    sees = None

    def __init__(self, greens: tuple[int, ...], lost: int, offset: int) -> None:
        self.greens = greens
        self.lost = lost  # yellow + all-red after each green
        self.offset = offset
        self.cycle = sum(greens) + len(greens) * lost

    def begin_episode(self, episode: int | None = None) -> None:
        pass

    def act(self, obs: Observation, explore: bool = True) -> Decision:
        start = sum(self.greens[: obs.phase]) + obs.phase * self.lost
        since = (obs.time - obs.site * self.offset - start) % self.cycle
        switch = since >= self.greens[obs.phase]
        return Decision(Action.SWITCH if switch else Action.KEEP)


def green_wave(cfg: ExperimentConfig) -> GreenWaveController:
    """Webster's plan as a green wave that serves both directions alike.

    A wave for one direction would hinder the other. Two offsets treat them the same: all
    lights together, or every other light half a cycle later. The better one is closer to
    the travel time between the lights.
    """
    sim = cfg.sim
    greens = webster_greens(cfg)
    lost = sim.yellow + sim.all_red
    wave = GreenWaveController(greens, lost, 0)
    travel = (sim.exit_length + sim.box_length + sim.approach_length) / sim.max_speed
    phase = (travel % wave.cycle) / wave.cycle
    if 0.25 < phase < 0.75:
        wave.offset = wave.cycle // 2
    return wave


def served_and_waiting(obs: Observation, counts: tuple[int, ...]) -> tuple[int, int]:
    """Cars (and pedestrians) of the phase that is served, and of the busiest one that is not."""
    per_phase = obs.junction.per_phase(counts + obs.waiting)
    return per_phase[obs.phase], max(n for p, n in enumerate(per_phase) if p != obs.phase)


class QueueBasedController:
    """Greedy actuated control based on the visible queues.

    Switch when a waiting phase has a longer queue than the served one by more
    than ``threshold`` vehicles, or when the served one is empty and someone is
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
        own, other = served_and_waiting(obs, obs.queues)
        switch = (
            other > own + self.threshold
            or (own == 0 and other > 0)
            or (obs.phase_elapsed >= self.max_green and other > 0)
        )
        return Decision(Action.SWITCH if switch else Action.KEEP)


class MaxPressureController:
    """Switch when more cars are *approaching or waiting* at a red light than at the green one.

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
        own, other = served_and_waiting(obs, obs.on_road)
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
    if cfg.sim.layout.links:
        controllers.append(green_wave(cfg))
    return {c.name: c for c in controllers}
