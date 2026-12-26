"""Learning race: agents with different settings learn side by side, and you watch them."""

from __future__ import annotations

import dataclasses
import re
import statistics
import time
from typing import TYPE_CHECKING

from nicegui import run, ui

from rl_traffic_lab.config import LearningRateSchedule, RewardKind
from rl_traffic_lab.evaluation import ci95
from rl_traffic_lab.rewards import REWARD_LABELS
from rl_traffic_lab.tournament import Championship, Standing
from rl_traffic_lab.ui import charts
from rl_traffic_lab.ui.components import card, color_dot, set_echart
from rl_traffic_lab.ui.learning_race import (
    LINEUPS,
    MAX_RACERS,
    MIN_RACERS,
    RULE,
    SIGHT_TEXT,
    TEST_EPISODES,
    Entry,
    LearningRace,
    Racer,
    differences,
)
from rl_traffic_lab.ui.settings import MAX_NAME
from rl_traffic_lab.ui.theme import CONTROLLER_COLORS, INK_2, INSET, SERIES, css

if TYPE_CHECKING:
    from rl_traffic_lab.ui.app import PageContext

OWN = "Your own line-up"
WATCH_S = 30.0  # how long a race takes at watching speed
GOAL = 80.0  # where the finishing line is, in % of the track
VIEWS = {"tests": "Test drives", "training": "While learning"}
RULE_COLOR = CONTROLLER_COLORS[RULE]


def goal_wait(race: LearningRace) -> tuple[float, str]:
    """The wait at the finishing line, and what it stands for."""
    if race.rule_wait < 0.9 * race.untrained_wait:
        return race.rule_wait, f"{RULE} (a simple rule)"
    return 0.5 * race.untrained_wait, "Half of the untrained wait"  # the rule is no goal here


def track_position(wait: float, start: float, goal: float) -> float:
    """Where a car stands, in % of the track: 0 at the start, GOAL at the goal's wait."""
    if start <= goal:
        return 0.0
    return min(97.0, max(0.0, GOAL * (start - wait) / (start - goal)))


def leader_text(names: list[str], waits: list[float], episode: int, episodes: int) -> str:
    """One sentence on who was best in the latest test drive."""
    if episode == 0:
        return "Everybody starts with an empty Q-table and drives equally badly."
    best = min(waits)
    first = [name for name, wait in zip(names, waits, strict=True) if wait == best]
    who = f"{first[0]} is" if len(first) == 1 else f"{' and '.join(first)} are"
    return f"{who} in front after {episode} of {episodes} episodes: {best:.1f} s of waiting."


def final_verdict(cup: Championship, names: list[str]) -> str:
    """Which agent learned best, who is not clearly worse, and how the best one does against the
    rule (the last entrant). All of it round by round, on the same traffic."""
    waits = [[m.mean_wait for m in row] for row in zip(*cup.results, strict=True)]
    averages = [statistics.fmean(w) for w in waits]
    *agents, rule = range(len(names))
    best = min(agents, key=lambda i: averages[i])

    def behind(i: int, j: int) -> tuple[float, bool]:
        """How much longer the cars of ``i`` wait than those of ``j``, and if that is clear."""
        extra = [a - b for a, b in zip(waits[i], waits[j], strict=True)]
        mean = statistics.fmean(extra)
        return mean, abs(mean) > ci95(statistics.stdev(extra), len(extra))

    level = []
    for i in agents:
        extra, clear = behind(i, best)
        if i != best and not clear:
            erratic = extra > 0.2 * averages[best]
            level.append(
                names[i] + (f" (+{extra:.1f} s, but its rounds differ a lot)" if erratic else "")
            )
    text = f"{names[best]} is the best agent: its cars wait {averages[best]:.1f} s on average. "
    if level:
        text += f"Not clearly worse: {', '.join(level)}. "
    else:
        text += (
            "The other agents are clearly worse. "
            if len(agents) > 2
            else ("The other agent is clearly worse. ")
        )
    extra, clear = behind(best, rule)
    if not clear:
        return text + f"It is level with {names[rule]}, a simple rule ({averages[rule]:.1f} s)."
    how = "still better" if extra > 0 else "beaten"
    return text + f"{names[rule]}, a simple rule, is {how}: {averages[rule]:.1f} s."


class RacePanel:
    def __init__(self, ctx: PageContext) -> None:
        self.ctx = ctx
        self.session = ctx.session
        self.racers: list[Racer] = []
        self.slots: list[int] = []  # the colour of each racer
        self.view = "tests"
        self.slow = True  # at watching speed; False = as fast as it learns
        self.paused = False  # both the learning and what is shown of it
        self._told = None  # the race whose error has been reported
        self._shown: tuple | None = None
        self._built: LearningRace | None = None
        race = self.race
        self.head = float(race.common_episodes) if race else 0.0  # the episode being shown
        self._last_poll = time.monotonic()
        self._build()
        if race is not None:
            self._set_field([e.racer for e in race.entries], [e.slot for e in race.entries])
            self.lineup.set_value(self._lineup_name())
        else:
            self._on_lineup(next(iter(LINEUPS)))
        self.refresh()

    @property
    def race(self) -> LearningRace | None:
        return self.session.learning_race

    @property
    def preparing(self) -> bool:
        return self.race is not None and not self.race.prepared

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        with card(
            "Who learns best?",
            "Two to four agents learn at the same time, on the same cars, each with its own "
            "settings. Everything else comes from the Experiment Lab. Your own agent is not "
            "involved.",
        ) as self.setup:
            with ui.row().classes("items-center gap-3 w-full"):
                self.lineup = (
                    ui.select(
                        [*LINEUPS, OWN],
                        value=next(iter(LINEUPS)),
                        label="What do you want to find out?",
                        on_change=lambda e: self._on_lineup(e.value),
                    )
                    .props("outlined dense")
                    .classes("grow min-w-[260px]")
                )
                self.episodes = (
                    ui.number(
                        "Training episodes",
                        value=self.session.config.train.num_episodes,
                        min=10,
                        max=5000,
                        step=50,
                        precision=0,
                    )
                    .props("dense outlined")
                    .classes("w-36")
                )
            self.field = ui.element("div").classes("w-full grid gap-3")
            with ui.row().classes("items-center gap-2 w-full").props("data-tour=race"):
                self.start_btn = ui.button("Start race", icon="flag", on_click=self.start).props(
                    "unelevated no-caps"
                )
                self.pause_btn = ui.button("Pause", on_click=self.toggle_pause).props(
                    "flat no-caps"
                )
                self.stop_btn = ui.button("Stop", icon="stop", on_click=self.stop).props(
                    "flat no-caps color=negative"
                )
                self.again_btn = (
                    ui.button("Watch again", icon="replay", on_click=self.watch_again)
                    .props("flat no-caps")
                    .tooltip("Show the same race from the start. Nothing is trained again")
                )
                self.add_btn = (
                    ui.button("Add an agent", icon="add", on_click=self.add)
                    .props("flat no-caps")
                    .tooltip("It starts with the settings of the Experiment Lab")
                )
                ui.space()
                self.slow_switch = ui.switch(
                    f"Slow enough to watch (about {WATCH_S:.0f} s)",
                    value=self.slow,
                    on_change=lambda e: setattr(self, "slow", bool(e.value)),
                )
            self.hint = ui.label().classes("lab-help")

        with card() as self.track_card:
            self.verdict = ui.label().classes("text-base font-medium").props("role=status")
            self.progress = ui.linear_progress(value=0, show_value=False).props(
                "rounded color=primary track-color=track"
            )
            self.status = ui.label().classes("lab-help")
            self.track = ui.element("div").classes("w-full relative")
            self.track_help = ui.label().classes("lab-help")

        with card(
            "How they learn", "Average waiting time of a car. Lower is better."
        ) as self.chart_card:
            ui.toggle(VIEWS, value=self.view, on_change=self._on_view).props(
                "dense unelevated no-caps toggle-color=primary"
            )
            self.chart = ui.echart(charts._base("")).classes("w-full lab-chart-tall")
            self.chart_help = ui.label().classes("lab-help")

        with card(
            "The final",
            "One test drive is partly luck. In the final, all trained agents and the rule drive "
            "the same rounds of traffic that nobody trained on, and the average decides.",
        ) as self.final_card:
            self.final_verdict = ui.label().classes("text-base font-medium").props("role=status")
            self.final_status = ui.label().classes("lab-help")
            self.results = ui.element("div").classes("w-full")
            ui.label(
                "± is the 95 % confidence interval over the rounds. It covers the luck of the "
                "traffic, not the luck of learning: trained again on other cars, the same "
                "settings may do better or worse. The four equal agents show how much."
            ).classes("lab-help")

    # ------------------------------------------------------------------ the field
    def _on_lineup(self, name: str) -> None:
        if name in LINEUPS and list(LINEUPS[name]) != self.racers:
            self._set_field(list(LINEUPS[name]))
            self.refresh()

    def _lineup_name(self) -> str:
        return next((n for n, racers in LINEUPS.items() if list(racers) == self.racers), OWN)

    def _set_field(self, racers: list[Racer], slots: list[int] | None = None) -> None:
        self.racers = racers
        self.slots = slots or list(range(len(racers)))
        self._show_field()

    def _changed(self) -> None:
        """The field was edited by hand."""
        self.lineup.set_value(self._lineup_name())
        self._show_field()
        self.refresh()

    def _show_field(self) -> None:
        self.field.clear()
        base = self.session.config
        texts = differences([self._full_config(racer) or base for racer in self.racers])
        with self.field.style(
            "grid-template-columns: repeat(auto-fit, minmax(min(210px, 100%), 1fr))"
        ):
            for i, (racer, slot, text) in enumerate(
                zip(self.racers, self.slots, texts, strict=True)
            ):
                with (
                    ui.element("div")
                    .classes("rounded-lg p-3 min-w-0")
                    .style(f"background:{css(INSET)};border-left:4px solid {css(SERIES[slot])}")
                ):
                    with ui.row().classes("items-center no-wrap gap-1 w-full"):
                        ui.label(racer.name).classes("font-medium truncate grow min-w-0")
                        ui.button(icon="tune", on_click=lambda i=i: self.edit(i)).props(
                            f'flat round dense size=sm aria-label="Change agent {i + 1}"'
                        ).tooltip("Change its name and settings")
                        if len(self.racers) > MIN_RACERS:
                            ui.button(icon="close", on_click=lambda i=i: self.remove(i)).props(
                                f'flat round dense size=sm aria-label="Remove agent {i + 1}"'
                            ).tooltip("Take it out of the race")
                    ui.label(text).classes("lab-help")

    def _full_config(self, racer: Racer):
        try:
            return racer.config(self.session.config, self._episodes())
        except ValueError:
            return None

    def _episodes(self) -> int:
        value = self.episodes.value or self.session.config.train.num_episodes
        return min(5000, max(10, int(value)))

    def add(self) -> None:
        if len(self.racers) >= MAX_RACERS:
            return
        names = {r.name for r in self.racers}
        k = next(k for k in range(1, 99) if f"Agent {k}" not in names)
        self.racers = [*self.racers, Racer(f"Agent {k}")]
        self.slots = [*self.slots, next(s for s in range(8) if s not in self.slots)]
        self._changed()
        self.edit(len(self.racers) - 1)

    def remove(self, i: int) -> None:
        if len(self.racers) > MIN_RACERS:
            self.racers = self.racers[:i] + self.racers[i + 1 :]
            self.slots = self.slots[:i] + self.slots[i + 1 :]
            self._changed()

    def edit(self, i: int) -> None:
        """A window with everything a racer can change."""
        racer = self.racers[i]
        cfg = self._full_config(racer) or self.session.config
        a = cfg.agent
        with self.setup, ui.dialog(value=True) as dialog:
            dialog.on_value_change(lambda e: dialog.delete() if not e.value else None)
            with ui.card().classes("lab-card w-[460px] max-w-full gap-3 p-5"):
                ui.label("Change this agent").classes("text-lg font-semibold")
                name = (
                    ui.input("Name", value=racer.name)
                    .props(f"outlined dense maxlength={MAX_NAME}")
                    .classes("w-full")
                )
                sees = ui.select(
                    {s.value: text for s, text in SIGHT_TEXT.items()},
                    value=a.sees.value,
                    label="What it sees",
                ).classes("w-full")
                with ui.element("div").classes("w-full grid grid-cols-2 gap-x-4 items-center"):
                    alpha = ui.number(
                        "Learning rate α", value=a.learning_rate, min=0.001, max=1, step=0.05
                    )
                    shrink = ui.switch(
                        "Steps shrink",
                        value=a.learning_rate_schedule is LearningRateSchedule.VISITS,
                    ).tooltip("The more often it has seen a situation, the smaller the step")
                    start = ui.number(
                        "Exploration at the start", value=a.epsilon_start, min=0, max=1, step=0.05
                    )
                    end = ui.number(
                        "Exploration at the end", value=a.epsilon_min, min=0, max=1, step=0.05
                    )
                    gamma = ui.number(
                        "Look-ahead γ", value=a.discount_factor, min=0.01, max=1, step=0.01
                    )
                reward = ui.select(
                    {k.value: REWARD_LABELS[k] for k in RewardKind},
                    value=cfg.reward.kind.value,
                    label="What it is rewarded for",
                ).classes("w-full")
                problem = ui.label().classes("text-negative text-sm").props("role=alert")

                def save() -> None:
                    fields = (alpha, start, end, gamma)
                    title = " ".join((name.value or "").split())[:MAX_NAME]
                    others = {r.name.casefold() for r in self.racers if r is not racer}
                    if any(f.value is None for f in fields):
                        problem.text = "Please fill in every number."
                        return
                    if not title or title.casefold() in others | {RULE.casefold()}:
                        problem.text = "Every agent needs a name of its own."
                        return
                    if end.value > start.value:
                        problem.text = "Exploration can only go down: lower the value at the end."
                        return
                    changed = dataclasses.replace(
                        racer,
                        name=title,
                        agent=racer.agent
                        | {
                            "sees": sees.value,
                            "learning_rate": alpha.value,
                            "learning_rate_schedule": "visits" if shrink.value else "constant",
                            "epsilon_start": start.value,
                            "epsilon_min": end.value,
                            "discount_factor": gamma.value,
                        },
                        reward=racer.reward | {"kind": reward.value},
                    )
                    try:
                        changed.config(self.session.config, self._episodes())
                    except ValueError as err:
                        problem.text = settings_error(err)
                        return
                    self.racers = [changed if r is racer else r for r in self.racers]
                    dialog.close()
                    self._changed()

                with ui.row().classes("w-full justify-end gap-2"):
                    ui.button("Cancel", on_click=dialog.close).props("flat no-caps")
                    ui.button("Use these settings", on_click=save).props("unelevated no-caps")

    # ------------------------------------------------------------------ controls
    async def start(self) -> None:
        if self.preparing or (self.race is not None and self.race.training):
            return  # a second click
        episodes = self._episodes()
        self.episodes.value = episodes
        try:
            race = self.session.start_learning_race(self.racers, episodes, self.slots)
        except ValueError as err:
            ui.notify(settings_error(err), type="negative")
            return
        self.head, self.paused = 0.0, False
        self.refresh()
        await run.io_bound(race.prepare)
        race.start()
        if not self.chart.is_deleted:
            self.refresh()

    def toggle_pause(self) -> None:
        if self.race is not None:
            self.paused = not self.paused
            (self.race.pause if self.paused else self.race.resume)()
            self.refresh()

    def stop(self) -> None:
        if self.race is not None:
            self.race.stop()
            self.paused = False
            self.head = float(self.race.common_episodes)
            self.refresh()

    def watch_again(self) -> None:
        self.head, self.paused = 0.0, False
        self.slow_switch.set_value(True)
        self.refresh()

    def sync(self) -> None:
        """The Experiment Lab has new settings. They count for the next race."""
        self.episodes.value = self.session.config.train.num_episodes
        self._show_field()
        self.refresh()

    def _on_view(self, e) -> None:
        self.view = e.value
        self.refresh()

    def adopt(self, entry: Entry) -> None:
        trained = self.session.agent.episodes_trained
        if not trained and not self.session.training:
            self._adopt(entry)
            return
        with self.setup, ui.dialog(value=True) as dialog:
            dialog.on_value_change(lambda e: dialog.delete() if not e.value else None)
            with ui.card().classes("lab-card max-w-[420px] gap-3 p-5"):
                ui.label(f"Make {entry.racer.name} your agent?").classes("text-lg font-semibold")
                ui.label(
                    f"It replaces the agent you have now, with its {trained} episodes of "
                    "training and its settings. If you want to keep that one, save it in the "
                    "Experiment Lab first."
                ).classes("lab-help")

                def confirm() -> None:
                    dialog.close()
                    self._adopt(entry)

                with ui.row().classes("w-full justify-end gap-2"):
                    ui.button("Cancel", on_click=dialog.close).props("flat no-caps")
                    ui.button("Replace my agent", on_click=confirm).props("unelevated no-caps")

    def _adopt(self, entry: Entry) -> None:
        self.session.adopt_racer(entry)
        self.ctx.on_config_applied()
        self._show_field()
        ui.notify(
            f"{entry.racer.name} is your agent now. Watch it in the Live Lab or play against it.",
            type="positive",
        )

    async def save(self, entry: Entry, button: ui.button) -> None:
        button.disable()
        path = await run.io_bound(self.session.save_racer, entry)
        if button.is_deleted:
            return
        button.text = "Saved"
        ui.notify(f"Saved as {path.name}. You find it in Compare runs and in the Tournament.")

    # ------------------------------------------------------------------ progress
    def on_poll(self, visible: bool) -> None:
        """Called by the page timer. The race goes on while another tab is open."""
        now = time.monotonic()
        elapsed, self._last_poll = min(now - self._last_poll, 1.0), now
        race = self.race
        if race is None:
            return
        race.poll()
        if race.error and self._told is not race:
            self._told = race
            print(race.error)
            ui.notify("The race failed; see the terminal for details.", type="negative")
        if not visible:
            return
        if not self.paused and not self.preparing:
            step = race.episodes * elapsed / WATCH_S if self.slow else race.episodes
            self.head = min(self.head + step, float(race.common_episodes))
        self.refresh()

    @property
    def at_the_end(self) -> bool:
        """Everything that has been learned is on screen."""
        race = self.race
        return race is not None and not race.training and self.head >= race.common_episodes

    def refresh(self) -> None:
        """Bring the page in line with the race. Cheap if nothing has changed."""
        race = self.race
        running = self.preparing or (race is not None and race.training)
        self.start_btn.set_enabled(not running)
        self.start_btn.text = "Preparing…" if self.preparing else "Start race"
        self.add_btn.set_enabled(len(self.racers) < MAX_RACERS)
        shown = race is not None and race.prepared
        self.pause_btn.set_visibility(shown and not self.at_the_end)
        self.pause_btn.text = "Continue" if self.paused else "Pause"
        self.pause_btn.props(f"icon={'play_arrow' if self.paused else 'pause'}")
        self.stop_btn.set_visibility(shown and race.training)
        self.again_btn.set_visibility(self.at_the_end and self.head > 0)
        self.hint.text = self._hint()
        self.track_card.set_visibility(shown)
        self.chart_card.set_visibility(shown)
        self.final_card.set_visibility(shown and race.exam is not None and self.at_the_end)
        if not shown:
            self._shown = None
            return
        if self._built is not race:
            self._build_track(race)
        state = (id(race), int(self.head), self.view, self.at_the_end, self.paused)
        if state != self._shown:
            self._shown = state
            self._refresh_track(race)
            self._refresh_chart(race)
        self._refresh_final(race)

    def _hint(self) -> str:
        race = self.race
        if race is None:
            return ""

        def key(configs) -> list:
            return [None if c is None else c.model_dump(exclude={"name"}) for c in configs]

        if key(map(self._full_config, self.racers)) == key(e.config for e in race.entries):
            return ""
        return "The race below has other settings than these. They count for the next race."

    # ------------------------------------------------------------------ the track
    def _build_track(self, race: LearningRace) -> None:
        self._built = race
        self._final_shown = -1
        self.cars: list[ui.element] = []
        self.trails: list[ui.element] = []
        self.values: list[ui.label] = []
        self.track.clear()
        goal, goal_name = goal_wait(race)
        with self.track:
            for entry in race.entries:
                color = css(SERIES[entry.slot])
                with ui.row().classes("w-full items-baseline justify-between no-wrap gap-2 mt-2"):
                    ui.label(entry.racer.name).classes("text-sm font-medium truncate")
                    self.values.append(ui.label().classes("lab-mono text-right flex-none"))
                with (
                    ui.element("div")
                    .classes("w-full relative rounded")
                    .style(f"height:30px;background:{css(INSET)}")
                ):
                    self.trails.append(
                        ui.element("div")
                        .classes("absolute")
                        .style(
                            f"left:0;top:13px;height:4px;width:0;border-radius:2px;"
                            f"background:{color};opacity:.55;transition:width .8s ease"
                        )
                    )
                    ui.element("div").classes("absolute").style(
                        f"left:calc(28px + (100% - 28px) * {GOAL / 100});top:0;bottom:0;width:0;"
                        f"border-left:2px dashed {css(INK_2)}"
                    )
                    with (
                        ui.element("div")
                        .classes("absolute")
                        .style("left:0;top:1px;transition:left .8s ease") as car
                    ):
                        ui.icon("directions_car", size="28px").style(f"color:{color}")
                    self.cars.append(car)
        self.track_help.text = (
            f"Left: the untrained agent, whose cars wait {race.untrained_wait:.1f} s. Dashed "
            f"line: {goal_name}, {goal:.1f} s. The cars only move after a test drive: "
            f"{TEST_EPISODES} episodes of traffic nobody trained on, without exploring."
        )

    def _refresh_track(self, race: LearningRace) -> None:
        goal, _ = goal_wait(race)
        latest = [race.tests(i, self.head)[-1] for i in range(len(race.entries))]
        for i, (_, wait) in enumerate(latest):
            share = track_position(wait, race.untrained_wait, goal) / 100
            self.cars[i].style(f"left:calc((100% - 28px) * {share:.4f})")
            self.trails[i].style(f"width:calc((100% - 28px) * {share:.4f})")
            worse = wait > race.untrained_wait
            self.values[i].text = f"{wait:.1f} s" + (" · worse than untrained" if worse else "")
        names = [e.racer.name for e in race.entries]
        self.verdict.text = leader_text(
            names, [wait for _, wait in latest], latest[0][0], race.episodes
        )
        self.progress.value = self.head / race.episodes
        done = min(e.episodes for e in race.entries)
        text = f"Episode {int(self.head)} of {race.episodes}"
        if self.paused:
            text += " · paused"
        elif race.training and done == 0:
            text += " · the agents are getting ready…"
        elif race.stopped:
            text += " · stopped"
        elif int(self.head) < done:
            text += " · they have learned further already; this is shown at watching speed"
        self.status.text = text

    # ------------------------------------------------------------------ the curves
    def _refresh_chart(self, race: LearningRace) -> None:
        names = [e.racer.name for e in race.entries]
        tests = self.view == "tests"
        curves = {}
        for i, entry in enumerate(race.entries):
            if tests:
                points = race.tests(i, self.head)
                curves[names[i]] = ([x for x, _ in points], [y for _, y in points])
            else:
                rows = entry.history[: int(self.head)]
                curves[names[i]] = (
                    list(range(1, len(rows) + 1)),
                    charts.moving_average([float(r["mean_wait"]) for r in rows]),
                )
        ceiling = 2.5 * max(race.untrained_wait, race.rule_wait)
        colors = {e.racer.name: SERIES[e.slot] for e in race.entries}
        set_echart(
            self.chart,
            charts.race_chart(
                curves,
                colors,
                (RULE, race.rule_wait, RULE_COLOR),
                race.episodes,
                ceiling=ceiling,
                markers=tests,
            ),
        )
        text = (
            f"Each point is a test drive: the average of {TEST_EPISODES} episodes on traffic "
            "nobody trained on, the same for all, without exploring."
            if tests
            else f"The training episodes themselves (average of the last {charts.MA_WINDOW}), "
            "with all their exploring. Who explores more looks worse here without being worse."
        )
        worst = [(max(ys), name) for name, (_, ys) in curves.items() if ys and max(ys) > ceiling]
        if worst:
            text += (
                " Lines that leave the chart at the top are traffic jams, up to "
                + ", ".join(f"{wait:.0f} s ({name})" for wait, name in sorted(worst, reverse=True))
                + "."
            )
        self.chart_help.text = text

    # ------------------------------------------------------------------ the final
    def _refresh_final(self, race: LearningRace) -> None:
        exam = race.exam
        if exam is None or not self.at_the_end or exam.cup.played == self._final_shown:
            return
        played = self._final_shown = exam.cup.played
        names = [*(e.racer.name for e in race.entries), RULE]
        standings = exam.cup.standings()
        self.final_status.text = f"{played} of {exam.cup.rounds} rounds"
        self.final_verdict.text = (
            final_verdict(exam.cup, names) if exam.done else "The final is being driven…"
        )
        self.results.clear()
        with self.results:
            for row in standings:
                entry = race.entries[row.entrant] if row.entrant < len(race.entries) else None
                self._result_row(row, names[row.entrant], entry, exam.done)

    def _result_row(self, row: Standing, name: str, entry: Entry | None, buttons: bool) -> None:
        color = SERIES[entry.slot] if entry else RULE_COLOR
        with (
            ui.row()
            .classes("w-full items-center gap-x-4 gap-y-1 py-2")
            .style("border-top:1px solid var(--hairline)")
        ):
            with ui.row().classes("items-center no-wrap gap-2 grow min-w-[190px]"):
                ui.label(f"{row.place}.").classes("lab-muted").style("width:1.6em")
                color_dot(color)
                ui.label(name).classes("font-medium truncate")
                if entry is None:
                    ui.label("not an agent").classes("lab-help")
            ui.label(f"{row.mean_wait:.1f} ± {row.mean_wait_ci:.1f} s").classes("lab-mono").tooltip(
                "Average waiting time of a car"
            )
            ui.label(f"longest wait {row.longest_wait:.0f} s").classes("lab-help")
            if row.pedestrian_wait is not None:
                ui.label(f"on foot {row.pedestrian_wait:.1f} s").classes("lab-help")
            with ui.row().classes("gap-1 min-w-[230px] justify-end"):
                if entry is not None and buttons:
                    ui.button("Make it my agent", on_click=lambda: self.adopt(entry)).props(
                        "flat dense no-caps"
                    ).classes("px-2")
                    save = ui.button("Save").props("flat dense no-caps").classes("px-2")
                    save.on_click(lambda: self.save(entry, save))


def settings_error(err: ValueError) -> str:
    """The first problem of a configuration, without pydantic's trimmings."""
    errors = getattr(err, "errors", None)
    if errors is None:
        return str(err)
    first = errors()[0]
    field = str(first["loc"][-1]).replace("_", " ") if first["loc"] else "settings"
    message = re.sub(r"^Value error, ", "", first["msg"])
    return f"{field.capitalize()}: {message}"
