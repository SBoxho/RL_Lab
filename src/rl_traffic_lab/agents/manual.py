"""A person at the controls, behind the same interface as every other controller."""

from __future__ import annotations

from rl_traffic_lab.agents.base import Decision
from rl_traffic_lab.config import Sight
from rl_traffic_lab.sim.env import Action, Observation


class ManualController:
    """Switches when asked to, but only when any other controller could have switched too.

    A person can ask at any time. The request waits for the next decision point of that light,
    and can be withdrawn until then. Without a request, the light is kept.
    """

    name = "You"
    sees = Sight.ALL_CARS

    def __init__(self) -> None:
        self.requested: set[int] = set()  # the sites whose light should switch
        self.log: list[tuple[Observation, Action]] = []  # every decision, oldest first

    def begin_episode(self, episode: int | None = None) -> None:
        self.requested.clear()
        self.log.clear()

    def toggle(self, site: int = 0) -> bool:
        """Ask for a switch, or withdraw the request. Returns True if one is waiting now."""
        self.requested ^= {site}
        return site in self.requested

    def act(self, obs: Observation, explore: bool = True) -> Decision:
        action = Action.SWITCH if obs.site in self.requested else Action.KEEP
        self.requested.discard(obs.site)
        self.log.append((obs, action))
        return Decision(action)
