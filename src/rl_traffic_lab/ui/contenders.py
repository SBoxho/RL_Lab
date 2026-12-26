"""Who can be put on either side of the side-by-side view.

Plain Python, no NiceGUI. Every call to :func:`make_contender` returns a fresh controller, so
the visible episode can never change the agent being trained.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from rl_traffic_lab.agents.base import Controller
from rl_traffic_lab.agents.baselines import make_baselines
from rl_traffic_lab.agents.q_learning import QLearningAgent
from rl_traffic_lab.config import Scenario, Sight
from rl_traffic_lab.experiments import agent_look, list_runs, load_run, read_meta
from rl_traffic_lab.junction import CROSSROADS
from rl_traffic_lab.training import make_agent
from rl_traffic_lab.ui.session import LabSession
from rl_traffic_lab.ui.theme import SERIES

UNTRAINED = "untrained"
AGENT = "agent"
RULE = "rule:"
RUN = "run:"

RULE_NOTES = {
    "Fixed-time": "30 s of green for each phase, whatever the traffic.",
    "Queue-based": "Switches when clearly more halted cars wait at a red light.",
    "Fixed-time (Webster)": "Green times from a textbook formula and the true average demand.",
    "Max-pressure": "Switches when more cars, moving or halted, are at a red light.",
    "Green wave": "The Webster plan, shifted at the second light so that cars find it green.",
}


@dataclass(frozen=True)
class Contender:
    key: str
    label: str
    note: str
    controller: Controller
    episodes: int | None = None  # training episodes behind a Q-learning agent
    color: str | None = None  # the agent's own colour, if it has one
    short: str = ""  # a shorter label, which may not be unique


def own_color(slot: int | None) -> str | None:
    return None if slot is None else SERIES[slot]


def run_label(path: Path, name: str) -> str:
    """The folder is what makes a saved run unique, so it stays part of the label."""
    return f"{name} · {path.name}" if name else path.name


def relabel(session: LabSession, contender: Contender) -> Contender:
    """The same contender after its owner gave the agent another name or colour."""
    if contender.key != AGENT:
        return contender
    look = session.settings
    return replace(contender, label=look.agent_label, color=SERIES[look.agent_color or 0])


def contender_options(session: LabSession) -> dict[str, str]:
    """Key -> label of everything that can be chosen, saved runs last (newest first)."""
    options = {UNTRAINED: "Untrained agent", AGENT: session.settings.agent_label}
    options |= {RULE + name: name for name in make_baselines(session.config)}
    for path in list_runs(session.root):
        name, _ = agent_look(read_meta(path))
        options[RUN + path.name] = f"Saved run · {run_label(path, name)}"
    return options


def make_contender(session: LabSession, key: str) -> Contender:
    """Build the controller for ``key``. Raises ValueError if that is no longer possible."""
    if key == UNTRAINED:
        note = "Its Q-table is still empty, so it picks KEEP or SWITCH at random."
        cfg = session.config
        if cfg.traffic.scenario is Scenario.BALANCED and cfg.sim.layout is CROSSROADS:
            # See "Before and after training" in docs/RESULTS.md.
            note += (
                " With balanced traffic, that already works fairly well. Uneven traffic shows "
                "what learning is worth."
            )
        return Contender(key, "Untrained agent", note, make_agent(session.config), episodes=0)
    if key == AGENT:
        agent = session.agent_copy()
        contender = Contender(key, "", _agent_note(agent), agent, agent.episodes_trained)
        return relabel(session, contender)
    if key.startswith(RULE):
        name = key.removeprefix(RULE)
        rules = make_baselines(session.config)
        if name not in rules:
            raise ValueError(f"{name} needs linked junctions, so it cannot run this one.")
        return Contender(key, name, RULE_NOTES[name], rules[name])
    if key.startswith(RUN):
        name = key.removeprefix(RUN)
        try:
            run = load_run(session.root / name)
            agent = run.load_agent()
        except Exception as err:  # a deleted, half-written or incompatible folder
            raise ValueError(f"Cannot load the saved run {name}: {err}") from err
        if agent.junction != session.config.sim.layout:
            raise ValueError(
                f"{name} was trained on another junction ({agent.junction.title}), so it cannot "
                "run this one."
            )
        traffic = ""
        if run.config.traffic != session.config.traffic:
            traffic = f" Trained on {run.config.traffic.scenario.value.replace('_', ' ')} traffic"
            traffic += f" ({run.config.traffic.intensity:g} cars/s per road)."
        return Contender(
            key,
            run_label(run.path, run.agent_name),
            _agent_note(agent) + traffic,
            agent,
            agent.episodes_trained,
            color=own_color(run.agent_color),
            short=run.agent_name,
        )
    raise ValueError(f"Unknown controller {key!r}")


def _agent_note(agent: QLearningAgent) -> str:
    sees = "all cars" if agent.sees is Sight.ALL_CARS else "halted cars only"
    n = agent.episodes_trained
    return f"Trained for {n} episode{'' if n == 1 else 's'}, sees {sees}."
