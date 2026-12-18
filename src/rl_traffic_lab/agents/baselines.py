"""Non-learning reference controllers.

They act through exactly the same decision points and safety rules as the RL
agent, so any difference in performance comes from the policy alone.
"""

from __future__ import annotations

import numpy as np

from rl_traffic_lab.agents.base import Decision
from rl_traffic_lab.sim.env import Action, Observation


class FixedTimeController:
    """Classic pre-timed signal: each axis gets ``green_time`` seconds of green."""

    name = "Fixed-time"

    def __init__(self, green_time: int = 30) -> None:
        self.green_time = green_time

    def begin_episode(self, episode: int | None = None) -> None:
        pass

    def act(self, obs: Observation, explore: bool = True) -> Decision:
        switch = obs.phase_elapsed >= self.green_time
        return Decision(Action.SWITCH if switch else Action.KEEP)


class QueueBasedController:
    """Greedy actuated control based on the visible queues.

    Switch when the waiting axis has a longer queue than the served axis by more
    than ``threshold`` vehicles, or when the served axis is empty and someone is
    waiting. ``max_green`` (s) forces a switch to avoid starving a short queue.
    """

    name = "Queue-based"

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


class RandomController:
    """Switches with probability ``p_switch`` at every decision point (a floor)."""

    name = "Random"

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
