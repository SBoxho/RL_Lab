"""Experiment Lab: edit the configuration, evaluate against baselines, save runs."""

from __future__ import annotations

import copy
import re
from typing import TYPE_CHECKING, Any

import pandas as pd
from nicegui import run, ui
from pydantic import ValidationError

from rl_traffic_lab.config import (
    EpsilonSchedule,
    ExperimentConfig,
    LearningRateSchedule,
    RewardConfig,
    RewardKind,
    Scenario,
    Sight,
    TrafficConfig,
)
from rl_traffic_lab.evaluation import METRIC_LABELS
from rl_traffic_lab.experiments import comparison_summary, slug
from rl_traffic_lab.junction import CROSSROADS, JUNCTIONS
from rl_traffic_lab.rewards import REWARD_LABELS, RewardFunction
from rl_traffic_lab.sim.arrivals import arrival_rates
from rl_traffic_lab.ui import charts
from rl_traffic_lab.ui.components import card, set_echart
from rl_traffic_lab.ui.curve_editor import CurveEditor
from rl_traffic_lab.ui.theme import controller_colors

if TYPE_CHECKING:
    from rl_traffic_lab.ui.app import PageContext

# Presets for the classic comparisons. Each maps section -> field updates, applied on
# top of the default configuration.
PRESETS: dict[str, dict[str, dict[str, Any]]] = {
    "Default · balanced traffic, congestion reward": {},
    "Agent sees all cars, moving ones too": {"agent": {"sees": "all_cars"}},
    "Agent sees all cars + shrinking α (strongest agent)": {
        "agent": {
            "sees": "all_cars",
            "learning_rate": 0.5,
            "learning_rate_schedule": "visits",
        }
    },
    "Left-turn lanes + strongest agent (1,000 episodes)": {
        "sim": {"junction": "left_turns"},
        "agent": {
            "sees": "all_cars",
            "learning_rate": 0.5,
            "learning_rate_schedule": "visits",
        },
        "train": {"num_episodes": 1000},
    },
    "T-junction + strongest agent, maximum green 45 s (1,000 episodes)": {
        "sim": {"junction": "t_junction", "max_green": 45},
        "agent": {
            "sees": "all_cars",
            "learning_rate": 0.5,
            "learning_rate_schedule": "visits",
        },
        "train": {"num_episodes": 1000},
    },
    "Pedestrian crossing + strongest agent, maximum green 45 s": {
        "sim": {"junction": "pedestrian_crossing", "max_green": 45},
        "agent": {
            "sees": "all_cars",
            "learning_rate": 0.5,
            "learning_rate_schedule": "visits",
        },
    },
    "Two linked crossroads + strongest agent, maximum green 45 s": {
        "sim": {"junction": "linked_crossroads", "max_green": 45},
        "agent": {
            "sees": "all_cars",
            "learning_rate": 0.5,
            "learning_rate_schedule": "visits",
        },
    },
    "High exploration (ε never below 0.3)": {"agent": {"epsilon_min": 0.3}},
    "Low exploration (ε from 0.2 down to 0.01)": {
        "agent": {"epsilon_start": 0.2, "epsilon_min": 0.01}
    },
    "Fast learning (α = 0.6)": {"agent": {"learning_rate": 0.6}},
    "Slow learning (α = 0.03)": {"agent": {"learning_rate": 0.03}},
    "Myopic agent (γ = 0.5 per second)": {"agent": {"discount_factor": 0.5}},
    "Reward B · throughput on uneven traffic (reward-hacking demo)": {
        "traffic": {"scenario": "uneven"},
        "reward": {"kind": "throughput"},
    },
    "Reward C · balanced on uneven traffic": {
        "traffic": {"scenario": "uneven"},
        "reward": {"kind": "balanced"},
    },
    "Reward A · congestion on uneven traffic": {"traffic": {"scenario": "uneven"}},
    "Rush hour (time-varying demand)": {"traffic": {"scenario": "rush_hour"}},
    "Drawn traffic, with two rush hours to start from": {"traffic": {"scenario": "drawn"}},
    "Heavy traffic (0.2 veh/s per approach)": {"traffic": {"intensity": 0.2}},
    "Large switch penalty (0.5)": {"reward": {"switch_penalty": 0.5}},
}

# What a newcomer needs. Every other field is an advanced setting.
BASIC = {
    ("sim", "junction"),
    ("agent", "sees"),
    ("train", "num_episodes"),
    ("reward", "kind"),
    ("traffic", "scenario"),
    ("traffic", "intensity"),
}
DEFAULTS = ExperimentConfig().model_dump(mode="json")

RESTART_NOTE = (
    "All of these settings define the experiment, so applying them resets the "
    "agent and its history. Playback speed and the live controller can be "
    "changed at any time in the Live Lab without affecting training."
)


class LabPanel:
    def __init__(self, ctx: PageContext) -> None:
        self.ctx = ctx
        self.session = ctx.session
        self.draft: dict = self.session.config.model_dump(mode="json")
        self.inputs: dict[tuple[str, str], Any] = {}
        self.labels: dict[tuple[str, str], str] = {}
        self.advanced_parts: list[ui.element] = []  # hidden as a whole
        self._shown_rows: list[dict] | None = None
        self._build()
        self._show_fields()
        self.update_pending()
        self.refresh_results()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        with ui.element("div").classes("lab-grid lab-grid-half"):
            with ui.column().classes("gap-3 min-w-0"):
                with card("Experiment configuration", RESTART_NOTE).props("data-tour=lab"):
                    with ui.row().classes("items-center gap-2 w-full"):
                        self.preset = ui.select(
                            list(PRESETS), label="Load a preset", on_change=self._on_preset
                        ).classes("grow")
                    self.pending = ui.label().classes("lab-help")
                    with ui.row().classes("gap-2"):
                        self.apply_btn = ui.button(
                            "Apply & reset agent", icon="check", on_click=self.apply
                        ).props("unelevated no-caps")
                        self.revert_btn = ui.button(
                            "Revert", icon="undo", on_click=self.revert
                        ).props("flat no-caps")
                    self.name = ui.input(
                        "Experiment name",
                        value=self.draft["name"],
                        on_change=lambda e: self._set("", "name", e.value),
                    ).classes("w-full")
                    self.advanced = ui.switch(
                        "Show advanced settings",
                        value=self.session.settings.advanced,
                        on_change=lambda e: self._on_advanced(e.value),
                    )
                    self.hidden_note = ui.label().classes("text-sm")
                self._section_junction()
                self._section_sight()
                self._section_rl()
                self._section_reward()
                self._section_traffic()
                self._section_sim()
            with ui.column().classes("gap-3 min-w-0"):
                self._section_results()

    def _number(
        self,
        section: str,
        key: str,
        label: str,
        *,
        step: float = 0.01,
        minimum: float | None = None,
        maximum: float | None = None,
        integer: bool = False,
        help_text: str = "",
    ) -> None:
        value = self.draft[section][key]
        el = ui.number(
            label,
            value=value,
            step=step,
            min=minimum,
            max=maximum,
            format="%d" if integer else None,
            on_change=lambda e: self._set(
                section,
                key,
                None if e.value is None else (int(e.value) if integer else float(e.value)),
            ),
        ).classes("w-full")
        if help_text:
            el.tooltip(help_text)
        self.inputs[(section, key)] = el
        self.labels[(section, key)] = label

    def _select(self, section: str, key: str, label: str, options: dict) -> None:
        el = ui.select(
            options,
            label=label,
            value=self.draft[section][key],
            on_change=lambda e: self._set(section, key, e.value),
        ).classes("w-full")
        self.inputs[(section, key)] = el
        self.labels[(section, key)] = label

    def _grid(self):
        return (
            ui.element("div")
            .classes("w-full grid gap-x-4 gap-y-1")
            .style("grid-template-columns: repeat(auto-fill, minmax(min(150px, 100%), 1fr))")
        )

    def _section_junction(self) -> None:
        with card(
            "Junction",
            "With left-turn lanes, one in four cars on the North–South road turns left and waits "
            "for its own green arrow. At the T-junction, a side road from the East ends at the "
            "main road, and cars also turn right. Both have three light phases in a fixed order, "
            "and SWITCH means the next one. The agent then has 1,944 states instead of 216, so "
            "give it about 1,000 training episodes. At the pedestrian crossing, cars and "
            "pedestrians take turns, and waiting pedestrians count in the reward. The linked "
            "crossroads share a main road, so cars released by one light arrive at the other. "
            "One agent runs both lights, and each light only sees its own roads.",
        ):
            self._select("sim", "junction", "Layout", {j.name: j.title for j in JUNCTIONS.values()})

    def _section_sight(self) -> None:
        with card(
            "What can the agent see?",
            "The agent only knows how many cars it counts on each road. If it counts halted "
            "cars only, a road full of moving cars looks empty, and it may switch just before "
            "they arrive. Train one agent with each setting, save both, and compare them in "
            "Compare runs, or watch them on the same traffic in Side by side.",
        ):
            self._select("agent", "sees", "The agent counts", SIGHT_LABELS)

    def _section_rl(self) -> None:
        with card("Learning"), self._grid():
            self._number(
                "train",
                "num_episodes",
                "Training episodes",
                step=10,
                minimum=1,
                maximum=100000,
                integer=True,
            )
            self._number(
                "agent",
                "learning_rate",
                "Learning rate α",
                step=0.01,
                minimum=0.001,
                maximum=1,
                help_text="Step size of each Q-update. With the shrinking schedule: the largest "
                "α, used for the first updates (0.5 works well)",
            )
            self._select("agent", "learning_rate_schedule", "α schedule", LR_LABELS)
            self._number(
                "agent",
                "learning_rate_decay",
                "Shrinking α: exponent ω",
                step=0.05,
                minimum=0.01,
                maximum=1,
                help_text="α = 1 / n^ω for the n-th update of the same state and action",
            )
            self._number(
                "agent",
                "learning_rate_min",
                "Shrinking α: minimum",
                step=0.005,
                minimum=0.0001,
                maximum=1,
            )
            self._number(
                "agent",
                "discount_factor",
                "Discount γ (per second)",
                step=0.01,
                minimum=0.01,
                maximum=1,
                help_text="0.95/s ≈ 0.77 per 5 s decision; horizon ≈ 20 s",
            )
            self._number("agent", "q_init", "Initial Q", step=0.5)
            self._number("agent", "epsilon_start", "ε start", minimum=0, maximum=1)
            self._number("agent", "epsilon_min", "ε minimum", minimum=0, maximum=1)
            self._select(
                "agent",
                "epsilon_schedule",
                "ε schedule",
                {s.value: s.value for s in EpsilonSchedule},
            )
            self._number(
                "agent",
                "epsilon_decay_fraction",
                "Linear: decay over fraction",
                minimum=0.01,
                maximum=1,
            )
            self._number(
                "agent",
                "epsilon_decay",
                "Exponential: decay / episode",
                step=0.001,
                minimum=0.5,
                maximum=1,
            )
            self._number("train", "seed", "Random seed", step=1, minimum=0, integer=True)
            self._number(
                "train",
                "eval_every",
                "Greedy eval every N episodes",
                step=5,
                minimum=0,
                integer=True,
            )
            self._number(
                "train",
                "eval_episodes",
                "Final eval episodes",
                step=5,
                minimum=1,
                maximum=1000,
                integer=True,
            )

    def _section_reward(self) -> None:
        with card(
            "Reward function",
            "Change what the agent is told to want, then watch what it actually learns.",
        ):
            self._select("reward", "kind", "Reward", {k.value: v for k, v in REWARD_LABELS.items()})
            with self._grid() as weights:
                self._number("reward", "w_queue", "w_q · queue weight", minimum=0)
                self._number("reward", "w_throughput", "w_d · throughput weight", minimum=0)
                self._number("reward", "w_fairness", "w_f · fairness weight", minimum=0)
                self._number("reward", "switch_penalty", "Switch penalty", minimum=0)
                self._number("reward", "w_pedestrian", "w_p · a pedestrian, in cars", minimum=0)
                self._number("reward", "queue_norm", "Q_N (queue normaliser)", step=1, minimum=1)
                self._number("reward", "wait_norm", "W_N (wait normaliser, s)", step=5, minimum=1)
            self.advanced_parts.append(weights)
            self.formula = ui.html("", sanitize=False).classes("lab-formula w-full")
            self.reward_note = ui.label().classes("lab-help")

    def _section_traffic(self) -> None:
        with card("Traffic"):
            self._traffic_fields()
            with ui.column().classes("w-full gap-2 mt-2") as self.drawing:
                self._drawing()

    def _traffic_fields(self) -> None:
        with self._grid():
            self._select(
                "traffic",
                "scenario",
                "Scenario",
                SCENARIO_LABELS,
            )
            self._number(
                "traffic",
                "intensity",
                "Arrivals per approach (veh/s)",
                step=0.01,
                minimum=0.01,
                maximum=0.5,
            )
            self._number(
                "traffic",
                "uneven_ratio",
                "Uneven: main/side ratio",
                step=0.5,
                minimum=1,
                maximum=10,
            )
            self._number(
                "traffic",
                "rush_peak_multiplier",
                "Rush: peak multiplier",
                step=0.1,
                minimum=1,
                maximum=4,
            )
            self._number(
                "traffic",
                "rush_peak_width",
                "Rush: peak width (fraction)",
                step=0.02,
                minimum=0.02,
                maximum=1,
            )
            self._number(
                "traffic",
                "pedestrian_rate",
                "Pedestrians per second (crossing only)",
                step=0.01,
                minimum=0,
                maximum=0.5,
            )

    def _drawing(self) -> None:
        """Only shown for drawn traffic."""
        ui.label("Draw your own rush hour").classes("lab-section-title")
        ui.label(
            "Drag across the picture to draw how many cars per minute arrive on each arm of a "
            "road. When the light is green, about 30 cars a minute can pass on one lane."
        ).classes("lab-help")
        with ui.row().classes("items-center gap-2 w-full"):
            self.road = ui.toggle(
                {0: "Main road", 1: "Side road"}, value=0, on_change=lambda e: self._on_road()
            ).props("dense unelevated no-caps toggle-color=primary")
            ui.space()
            for name, curve in SHAPES.items():
                ui.button(name, on_click=lambda c=curve: self._on_draw(self.road.value, c)).props(
                    "flat dense no-caps"
                )
        self.editor = CurveEditor(["main road", "side road"], self._on_draw)
        self.drawing_note = ui.label().classes("lab-help")

    def _on_road(self) -> None:
        self.editor.choose(self.road.value)

    def _on_draw(self, road: int, curve: list[float]) -> None:
        self._set("traffic", CURVES[road], [float(v) for v in curve])

    def _refresh_drawing(self, cfg: ExperimentConfig | None) -> None:
        traffic = self.draft["traffic"]
        self.drawing.set_visibility(traffic["scenario"] == Scenario.DRAWN.value)
        junction = JUNCTIONS.get(self.draft["sim"].get("junction"), CROSSROADS)
        side = any(not lane.main for lane in junction.lanes)
        self.road.set_visibility(side)  # nothing to choose without a side road
        if not side:
            self.road.value = 0
        self.editor.show(
            [list(traffic[key]) for key in CURVES[: 2 if side else 1]],
            60 * (traffic["intensity"] or 0.01),
            self.draft["sim"]["episode_duration"] or 60,
        )
        if cfg is None:
            self.drawing_note.text = ""
            return
        rates = arrival_rates(cfg.traffic, cfg.sim.episode_duration, cfg.sim.layout)
        cars = rates[:, : len(cfg.sim.layout.lanes)].sum()
        self.drawing_note.text = (
            f"About {cars:.0f} cars arrive in an episode, at random moments around your curve. "
            "They change from episode to episode."
        )

    def _section_sim(self) -> None:
        with (
            card(
                "Signal timing & episode",
                "With a maximum green time, the signal switches by itself when the time is up, "
                "whichever controller is running. It keeps an agent from getting stuck on one "
                "green in a traffic jam it hardly ever met in training. 45 s worked best "
                "with left-turn lanes.",
            ) as timing,
            self._grid(),
        ):
            self.advanced_parts.append(timing)
            for key, label in [
                ("episode_duration", "Episode length (s)"),
                ("min_green", "Minimum green (s)"),
                ("max_green", "Maximum green (s, 0 = off)"),
                ("yellow", "Yellow (s)"),
                ("all_red", "All-red (s)"),
                ("decision_interval", "Decision interval (s)"),
            ]:
                self._number("sim", key, label, step=1, minimum=0, integer=True)

    def _section_results(self) -> None:
        with card(
            "Evaluate against the baselines",
            "Greedy evaluation (exploration off, no learning) of the current agent and the "
            "rule-based controllers on identical held-out traffic. The Webster plan is timed "
            "with the true average demand, and max-pressure also counts moving cars. By "
            "default, the agent knows neither.",
        ):
            with ui.row().classes("items-center gap-2"):
                self.eval_episodes = ui.number(
                    "Episodes", value=20, min=2, max=500, step=5, format="%d"
                ).classes("w-28")
                self.eval_btn = ui.button(
                    "Run evaluation", icon="analytics", on_click=self.evaluate
                ).props("unelevated no-caps")
                self.eval_spinner = ui.spinner(size="md")
                self.eval_spinner.set_visibility(False)
            self.chart_wait = ui.echart(charts._base("")).classes("w-full lab-chart-tall")
            self.table = (
                ui.table(columns=[], rows=[], row_key="metric")
                .props("dense flat wrap-cells")
                .classes("w-full")
            )
            self.results_note = ui.label().classes("lab-help")
        with card(
            "Save this experiment",
            "Writes config, metadata, learning curves, evaluation and the Q-table to "
            "experiments/. Saved runs appear in the Compare tab and can be reproduced "
            "from their config.json.",
        ):
            self.save_name = ui.input("Run name", value=self.session.config.name).classes("w-full")
            self.save_notes = ui.textarea("Notes (what did you try / observe?)").classes("w-full")
            ui.button("Save run", icon="save", on_click=self.save).props("unelevated no-caps")

    # ------------------------------------------------------------------ basic and advanced
    def _on_advanced(self, show: bool) -> None:
        if show != self.session.settings.advanced:
            self.ctx.remember(advanced=show)
        self._show_fields()
        self.update_pending()

    def sync_advanced(self) -> None:
        self.advanced.value = self.session.settings.advanced

    def _show_fields(self) -> None:
        show = self.session.settings.advanced
        for field, el in self.inputs.items():
            el.set_visibility(show or field in BASIC)
        for part in self.advanced_parts:
            part.set_visibility(show)

    def _label(self, section: str, key: str) -> str:
        if key in CURVES:
            return "Traffic drawing"
        return self.labels.get((section, key), key.replace("_", " "))

    def _value_text(self, field: tuple[str, str], value: Any) -> str:
        if value is None:
            return "empty"
        options = getattr(self.inputs.get(field), "options", None)
        return str(options[value]) if options else str(value)

    def _refresh_hidden_note(self) -> None:
        """Name every setting that matters without being visible."""
        hidden, no_field = [], []
        for section, values in self.draft.items():
            if not isinstance(values, dict):
                continue
            for key, value in values.items():
                field, default = (section, key), DEFAULTS[section][key]
                if value == default or field in BASIC or key in CURVES:
                    continue
                text = (
                    f"{self._label(*field)}: {self._value_text(field, value)} "
                    f"(default {self._value_text(field, default)})"
                )
                (hidden if field in self.inputs else no_field).append(text)
        notes = []
        if hidden and not self.session.settings.advanced:
            notes.append("Hidden settings that differ from their default: " + "; ".join(hidden))
        if no_field:
            notes.append("Also changed, but without a field on this page: " + "; ".join(no_field))
        self.hidden_note.text = ". ".join(notes) + ("." if notes else "")
        self.hidden_note.set_visibility(bool(notes))

    # ------------------------------------------------------------------ draft handling
    def _set(self, section: str, key: str, value: Any) -> None:
        # A cleared field stays None: it is reported as invalid instead of silently
        # keeping the old value behind an empty box.
        if section:
            self.draft[section][key] = value
        else:
            self.draft[key] = value
        self.update_pending()

    def _validated(self) -> tuple[ExperimentConfig | None, str]:
        try:
            return ExperimentConfig.model_validate(self.draft), ""
        except ValidationError as err:
            return None, self._error_text(err.errors()[0])

    def _error_text(self, error: dict) -> str:
        """Name the fields as they are named on the page, and say so if they are hidden."""
        section, *rest = error["loc"]
        message = error["msg"].removeprefix("Value error, ").replace("<=", "at most")
        if error["input"] is None:
            message = "enter a value"
        if rest:
            keys = [str(rest[0])]
            message = f"{self._label(section, keys[0])}: {message}"
        else:  # a rule about several fields, which it calls by their names in the code
            keys = [key for key in self.draft[section] if re.search(rf"\b{key}\b", message)]
            for key in keys:
                message = re.sub(rf"\b{key}\b", f'"{self._label(section, key)}"', message)
        fields = {(section, key) for key in keys} & self.inputs.keys()
        if fields <= BASIC or self.session.settings.advanced:
            return message
        return f'{message}. Switch on "Show advanced settings" to correct it.'

    def update_pending(self) -> None:
        cfg, error = self._validated()
        self._refresh_drawing(cfg)
        self._refresh_hidden_note()
        active = self.session.config.model_dump(mode="json")
        changes = []
        for section, values in self.draft.items():
            if isinstance(values, dict):
                for key, v in values.items():
                    if active[section].get(key) != v and key in CURVES:
                        changes.append("a new traffic drawing")
                    elif active[section].get(key) != v:
                        old, new = (
                            self._value_text((section, key), value)
                            for value in (active[section].get(key), v)
                        )
                        changes.append(f"{self._label(section, key)}: {old} → {new}")
            elif active.get(section) != values:
                changes.append(f"Experiment {section}: {active.get(section)} → {values}")
        self.pending.classes(**{"add" if error else "remove": "text-negative"})
        if error:
            self.pending.text = f"Invalid: {error}"
            self.apply_btn.set_enabled(False)
        elif changes:
            self.pending.text = "Pending (not applied yet): " + "; ".join(changes)
            self.apply_btn.set_enabled(True)
        else:
            self.pending.text = "No pending changes: the configuration below is active."
            self.apply_btn.set_enabled(False)
        self.revert_btn.set_enabled(bool(changes) or bool(error))
        try:
            reward = RewardConfig.model_validate(self.draft["reward"])
            junction = JUNCTIONS.get(self.draft["sim"].get("junction"), CROSSROADS)
            walkers = bool(junction.crossings)
            self.formula.content = RewardFunction(reward, pedestrians=walkers).formula()
            self.reward_note.text = REWARD_NOTES[reward.kind]
        except ValidationError:
            pass

    def _load_draft(self, data: dict) -> None:
        self.draft = copy.deepcopy(data)
        self.road.value = 0
        for (section, key), el in self.inputs.items():
            el.set_value(self.draft[section][key])
        self.name.set_value(self.draft["name"])
        self.update_pending()

    def _on_preset(self, e) -> None:
        if not e.value:
            return
        cfg = ExperimentConfig().with_updates(**PRESETS[e.value])
        data = cfg.model_dump(mode="json")
        data["name"] = slug(re.split(r" \(| ·|, ", e.value)[0])[:40]
        seed = self.draft["train"]["seed"]
        data["train"]["seed"] = self.session.config.train.seed if seed is None else seed
        self._load_draft(data)

    def revert(self) -> None:
        self._load_draft(self.session.config.model_dump(mode="json"))

    def apply(self) -> None:
        cfg, error = self._validated()
        if cfg is None:
            ui.notify(error, type="negative")
            return
        self.session.apply_config(cfg)
        self.save_name.value = cfg.name
        self.ctx.on_config_applied()
        self.update_pending()
        ui.notify("Configuration applied: agent reset.", type="positive")

    def sync_from_session(self) -> None:
        self._load_draft(self.session.config.model_dump(mode="json"))
        self.save_name.value = self.session.config.name

    # ------------------------------------------------------------------ evaluation & saving
    async def evaluate(self) -> None:
        if self.session.training:
            ui.notify(
                "Wait for fast training to finish (or stop it) before evaluating.", type="warning"
            )
            return
        episodes = int(self.eval_episodes.value or 20)
        self.eval_btn.set_enabled(False)
        self.eval_spinner.set_visibility(True)
        try:
            rows = await run.io_bound(self.session.run_comparison, episodes)
        finally:
            self.eval_btn.set_enabled(True)
            self.eval_spinner.set_visibility(False)
        self.refresh_results()
        if rows is None:
            ui.notify(
                "The agent changed while it was being evaluated, so the result was dropped. "
                "Pause the Live Lab and run the evaluation again.",
                type="warning",
            )
            return
        ui.notify(f"Evaluated on {episodes} held-out episodes.", type="positive")

    def refresh_if_stale(self) -> None:
        if self.session.comparison_rows is not self._shown_rows:
            self.refresh_results()

    def refresh_results(self) -> None:
        rows = self._shown_rows = self.session.comparison_rows
        if not rows:
            self.results_note.text = (
                "The agent has been trained further since the last evaluation. Run a new one."
                if self.session.comparison_outdated
                else "No evaluation yet for this agent. Run one to compare it with the baselines."
            )
            self.table.rows = []
            self.table.update()
            set_echart(self.chart_wait, charts.comparison_bars({}, [], "Seconds"))
            return
        summary = comparison_summary(pd.DataFrame(rows))
        look = self.session.settings
        colors = controller_colors(look.agent_color)
        if look.agent_name:  # call the agent by its name
            summary = summary.rename(index={"Q-learning": look.agent_name})
            colors[look.agent_name] = colors["Q-learning"]
        controllers = list(summary.index)
        stats = {c: summary.loc[c].to_dict() for c in controllers}
        set_echart(
            self.chart_wait,
            charts.comparison_bars(
                stats,
                [
                    ("mean_wait", "Mean wait"),
                    ("median_wait", "Median"),
                    ("p95_wait", "95th pct"),
                    ("max_wait", "Max wait"),
                    ("starvation", "Longest red w/ queue"),
                ],
                "Seconds",
                colors,
            ),
        )
        columns = [{"name": "metric", "label": "Metric", "field": "metric", "align": "left"}]
        columns += [{"name": c, "label": c, "field": c} for c in controllers]
        table_rows = []
        for key, label in METRIC_LABELS.items():
            if key not in summary:
                continue  # pedestrian metrics where there are no pedestrians
            row = {"metric": label}
            for c in controllers:
                # The no-break space keeps "± x" together when a narrow column wraps.
                row[c] = f"{summary.loc[c, key]:.1f} ±\u00a0{summary.loc[c, key + '_ci95']:.1f}"
            table_rows.append(row)
        self.table.columns = columns
        self.table.rows = table_rows
        self.table.update()
        n = int(summary["episodes"].iloc[0])
        self.results_note.text = (
            f"Mean ± 95% CI over {n} evaluation episodes with identical traffic for every "
            f"controller. Agent trained for {self.session.agent.episodes_trained} episodes."
        )

    def save(self) -> None:
        s = self.session
        if not s.history:
            ui.notify("Nothing to save yet: train the agent first.", type="warning")
            return
        if s.training:
            ui.notify("Stop or finish training before saving.", type="warning")
            return
        if s.comparison_rows is None:
            ui.notify(
                "Tip: run an evaluation first so the saved run includes the comparison.",
                type="info",
            )
        path = s.save(self.save_name.value or s.config.name, self.save_notes.value or "")
        ui.notify(f"Saved to {path}", type="positive")
        self.ctx.compare.refresh_runs()


SCENARIO_LABELS = {s.value: s.value.replace("_", " ") for s in Scenario} | {
    Scenario.DRAWN.value: "drawn by you"
}

CURVES = ("main_curve", "side_curve")  # the curve of each road, as fields of TrafficConfig

# Starting points for a drawing, for either road.
SHAPES = {
    "Flat": [1.0] * 13,
    "One peak": [0.4, 0.4, 0.6, 1.0, 1.7, 2.3, 2.6, 2.3, 1.7, 1.0, 0.6, 0.4, 0.4],
    "Two peaks": list(TrafficConfig().main_curve),
}

SIGHT_LABELS = {
    Sight.HALTED.value: "Halted cars only",
    Sight.ALL_CARS.value: "All cars on the road, moving or halted",
}

LR_LABELS = {
    LearningRateSchedule.CONSTANT.value: "constant",
    LearningRateSchedule.VISITS.value: "shrinks with visits",
}

REWARD_NOTES = {
    RewardKind.CONGESTION: "Penalises every queued vehicle each second. Usually yields short "
    "queues on both roads. It counts vehicles, not how long each one has waited.",
    RewardKind.THROUGHPUT: "Rewards vehicles entering the intersection. Switching costs yellow + "
    "all-red seconds with no departures, so the agent may keep the busy road green and starve "
    "the quiet one: a classic case of reward hacking. Try it with uneven traffic.",
    RewardKind.BALANCED: "Combines throughput, queue length and the longest current wait, which "
    "protects quiet approaches from starvation. The fairness term is capped to keep Q bounded.",
}
