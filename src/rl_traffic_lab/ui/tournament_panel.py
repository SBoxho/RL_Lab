"""Tournament: several controllers race on the same cars, and a championship ranks them."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from nicegui import run, ui

from rl_traffic_lab.paired import Race
from rl_traffic_lab.tournament import Championship, Standing
from rl_traffic_lab.ui import charts
from rl_traffic_lab.ui.components import card, color_dot, set_echart
from rl_traffic_lab.ui.contenders import (
    AGENT,
    RULE,
    RUN,
    UNTRAINED,
    Contender,
    contender_options,
    make_contender,
    relabel,
)
from rl_traffic_lab.ui.intersection_view import IntersectionView
from rl_traffic_lab.ui.live_panel import FRAME_INTERVAL, MAX_TICKS_PER_FRAME, SPEEDS
from rl_traffic_lab.ui.theme import SERIES, controller_colors, css

if TYPE_CHECKING:
    from rl_traffic_lab.ui.app import PageContext

CHART_EVERY = 5  # redraw the standings and the chart on every n-th frame (2 Hz)
MIN_ENTRANTS, MAX_ENTRANTS = 2, 8
MAX_ROUNDS = 200
ROW_HEIGHT = 38  # px, one row of the live standings


def default_field(options: dict[str, str]) -> list[str]:
    """Everybody who can always take part: both agents and every rule for this junction."""
    return [UNTRAINED, AGENT, *(key for key in options if key.startswith(RULE))]


def assign_colors(
    keys: list[str],
    current: dict[str, str],
    agent_slot: int | None = None,
    own: dict[str, str] | None = None,
) -> dict[str, str]:
    """A colour for each entrant. Whoever stays in the race keeps the colour it had.

    The agent and the rules have the same colours as everywhere else in the lab. Saved runs get
    their own colour (from ``own``) if it is free, or else one that no controller uses, or else
    whatever is left.
    """
    usual = controller_colors(agent_slot)
    colors = {key: current[key] for key in keys if key in current}
    for key in sorted(keys, key=lambda k: k.startswith(RUN)):  # saved runs choose last
        if key in colors:
            continue
        wanted = {
            UNTRAINED: usual["Random"],
            AGENT: usual["Q-learning"],
        }.get(key) or usual.get(key.removeprefix(RULE), (own or {}).get(key))
        if wanted is None or wanted in colors.values():
            wanted = next(c for c in (*SERIES[6:], *SERIES[:6]) if c not in colors.values())
        colors[key] = wanted
    return {key: colors[key] for key in keys}


def short_labels(contenders: list[Contender]) -> list[str]:
    """Labels that fit in a narrow list: saved runs without their timestamp, if still unique."""
    full = [c.label for c in contenders]
    short = [
        c.short or re.sub(r"^\d{8}-\d{6}_", "", c.label) if c.key.startswith(RUN) else c.label
        for c in contenders
    ]
    return [
        s if short.count(s) == 1 and s not in full[:i] + full[i + 1 :] else full[i]
        for i, s in enumerate(short)
    ]


def ordinal(place: int) -> str:
    ending = "th" if place in (11, 12, 13) else {1: "st", 2: "nd", 3: "rd"}.get(place % 10, "th")
    return f"{place}{ending}"


class TournamentPanel:
    def __init__(self, ctx: PageContext) -> None:
        self.ctx = ctx
        self.session = ctx.session
        self.playing = False
        self.speed: float = 8
        self.traffic = 0
        self._acc = 0.0
        self._frames = 0
        self._show_junctions = True
        self._seen_decisions: list[list[int]] = []
        self.options = contender_options(self.session)
        self._default = default_field(self.options)
        self.keys = list(self._default)
        self.colors: dict[str, str] = {}
        self.contenders: list[Contender] = []
        self.labels: list[str] = []
        self.views: list[IntersectionView] = []
        self.cup: Championship | None = None
        self._cup_field: list[tuple[str, str]] = []  # label and colour of each entrant
        self._cup_contenders: list[Contender] = []
        self._cup_episodes: int | None = None  # training of "Your agent", if it took part
        self.cup_running = False
        self._build()
        self.reset()
        self.refresh_championship()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        with card(
            "Everybody gets the same cars",
            "Each controller runs its own copy of the junction. In every second, the same number "
            "of cars arrives on each road for everyone. Nobody learns or explores here.",
        ):
            self.select = (
                ui.select(
                    self.options,
                    label=f"Who takes part ({MIN_ENTRANTS} to {MAX_ENTRANTS})",
                    value=self.keys,
                    multiple=True,
                    on_change=lambda e: self._on_select(list(e.value or [])),
                )
                .props(f"outlined dense options-dense use-chips max-values={MAX_ENTRANTS}")
                .classes("w-full")
            )
            with ui.row().classes("items-center gap-2 w-full"):
                self.play_btn = ui.button(
                    "Play", icon="play_arrow", on_click=self.toggle_play
                ).props("unelevated no-caps")
                ui.button("Restart", icon="replay", on_click=self.reset).props(
                    "flat no-caps"
                ).tooltip("Race again with the same cars and the newest version of your agent")
                ui.button("Next traffic", icon="shuffle", on_click=self.next_traffic).props(
                    "flat no-caps"
                ).tooltip("Start again with another set of cars")
                ui.button("Finish race", icon="last_page", on_click=self.finish).props(
                    "flat no-caps"
                ).tooltip("Simulate the rest of the episode instantly")
            with ui.row().classes("items-center gap-3 w-full"):
                ui.label("Speed").classes("lab-muted")
                ui.toggle(
                    SPEEDS, value=self.speed, on_change=lambda e: setattr(self, "speed", e.value)
                ).props("dense unelevated toggle-color=primary")
                ui.switch("Show the junctions", value=True, on_change=self._on_show_junctions)
            self.race_label = ui.label().classes("lab-muted")
            self.progress = ui.linear_progress(value=0, show_value=False).props(
                "rounded color=primary track-color=track"
            )
            self.verdict = ui.label().classes("text-base font-medium")
            self.hint = ui.label().classes("lab-help")

        with ui.element("div").classes("lab-grid lab-grid-half mt-4"):
            with card("Live standings", "Waiting time of all cars together. Shorter is better."):
                self.standings = ui.element("div").classes("w-full relative")
            with card(
                "The race so far",
                "Total waiting time in minutes. Click a name to hide or show its line.",
            ):
                self.c_race = ui.echart(charts._base("")).classes("w-full")
        self.junctions = ui.element("div").classes("w-full grid gap-3 mt-4")

        with card(
            "Championship",
            "One race is partly luck. Here everybody plays many rounds, each with other cars, and "
            "the average decides.",
        ).classes("mt-4"):
            with ui.row().classes("items-center gap-3 w-full"):
                self.rounds = (
                    ui.number(
                        "Rounds",
                        value=self.session.config.train.eval_episodes,
                        min=2,
                        max=MAX_ROUNDS,
                        step=1,
                        precision=0,
                    )
                    .props("dense outlined")
                    .classes("w-28")
                )
                self.cup_btn = ui.button(
                    "Run championship", icon="emoji_events", on_click=self.toggle_championship
                ).props("unelevated no-caps")
                self.cup_label = ui.label().classes("lab-muted")
            self.cup_progress = ui.linear_progress(value=0, show_value=False).props(
                "rounded color=primary track-color=track"
            )
            self.cup_verdict = ui.label().classes("text-base font-medium")
            self.cup_hint = ui.label().classes("lab-help")
            with ui.element("div").classes("lab-grid lab-grid-half") as self.cup_results:
                with ui.column().classes("w-full min-w-0 gap-2"):
                    self.table = (
                        ui.table(columns=[], rows=[], row_key="name")
                        .props("dense flat hide-pagination")
                        .classes("w-full")
                    )
                    self.table.add_slot(
                        "body-cell-name",
                        '<q-td :props="props"><span :style="{display: \'inline-block\', '
                        "width: '11px', height: '11px', borderRadius: '3px', "
                        "marginRight: '8px', background: props.row.color}\"></span>"
                        "{{ props.value }}</q-td>",
                    )
                    ui.label(
                        "± is the 95 % confidence interval. “Too close to tell” means that the "
                        "difference to the leader is smaller than its own margin."
                    ).classes("lab-help")
                with ui.column().classes("w-full min-w-0 gap-1"):
                    ui.label("How the ranking settles").classes("lab-section-title")
                    ui.label("Average wait over the rounds played so far.").classes("lab-help")
                    self.c_cup = ui.echart(charts._base("")).classes("w-full lab-chart-tall")

    def _build_field(self) -> None:
        """One row in the standings and one small junction for each entrant."""
        self.bars: list[ui.element] = []
        self.rows: list[ui.element] = []
        self.values: list[ui.label] = []
        self.places: list[ui.label] = []
        self.badges: list[ui.badge] = []
        self.stats: list[ui.label] = []
        self.views = []
        self.standings.clear()
        self.standings.style(f"height:{ROW_HEIGHT * len(self.contenders)}px")
        self.junctions.clear()
        for contender, label in zip(self.contenders, self.labels, strict=True):
            color = self.colors[contender.key]
            with (
                self.standings,
                ui.element("div")
                .classes("absolute w-full flex items-center no-wrap gap-2")
                .style(f"height:{ROW_HEIGHT}px;transition:top .5s ease") as row,
            ):
                self.places.append(ui.label().classes("lab-muted text-right").style("width:2.2em"))
                ui.label(label).classes("truncate text-sm").style("width:34%;flex:none").tooltip(
                    f"{contender.label}: {contender.note}"
                )
                with ui.element("div").classes("grow min-w-0"):
                    self.bars.append(
                        ui.element("div").style(
                            f"height:16px;width:0;background:{css(color)};"
                            "border-radius:0 4px 4px 0;"
                            "transition:width .5s linear"
                        )
                    )
                self.values.append(
                    ui.label().classes("lab-mono text-right").style("width:5.5em;flex:none")
                )
            self.rows.append(row)
            with self.junctions, card().classes("p-2 min-w-0 gap-1"):
                with ui.row().classes("items-center gap-2 w-full no-wrap"):
                    color_dot(color)
                    ui.label(label).classes("truncate text-sm grow min-w-0").tooltip(
                        f"{contender.label}: {contender.note}"
                    )
                    self.badges.append(ui.badge().props("color=quiet"))
                self.views.append(IntersectionView(self.session.config.sim))
                self.stats.append(ui.label().classes("lab-help"))

    # ------------------------------------------------------------------ controls
    def toggle_play(self) -> None:
        if not self.playing and self.race.done:
            self.reset()
        self._set_playing(not self.playing)

    def _set_playing(self, playing: bool) -> None:
        self.playing = playing
        self._acc = 0.0
        self.play_btn.props(f"icon={'pause' if playing else 'play_arrow'}")
        self.play_btn.text = "Pause" if playing else "Play"

    def next_traffic(self) -> None:
        self.traffic += 1
        self.reset()

    def finish(self) -> None:
        n = 0
        while self.race.tick():
            n += 1
        self._set_playing(False)
        self.show(sim_seconds=max(n, 1), duration_ms=300)
        self.refresh_standings()

    def _on_show_junctions(self, e) -> None:
        self._show_junctions = bool(e.value)
        self.junctions.set_visibility(self._show_junctions)
        self.show(reset=True)

    def _on_select(self, keys: list[str]) -> None:
        if keys == self.keys:
            return  # the selector was only brought in line with the panel
        if not MIN_ENTRANTS <= len(keys) <= MAX_ENTRANTS:
            ui.notify(f"A race needs {MIN_ENTRANTS} to {MAX_ENTRANTS} controllers.", type="warning")
            self.select.set_value(list(self.keys))
            return
        self.keys = keys
        self._drop_championship()
        self.reset()

    # ------------------------------------------------------------------ the race
    def _make_contenders(self) -> list[Contender]:
        """Fresh controllers. Whoever cannot take part any more is left out, with a message."""
        contenders = []
        for key in self.keys:
            try:
                contenders.append(make_contender(self.session, key))
            except ValueError as err:
                ui.notify(str(err), type="negative")
        present = {c.key for c in contenders}
        for key in (UNTRAINED, AGENT):
            if len(contenders) < MIN_ENTRANTS and key not in present:
                contenders.append(make_contender(self.session, key))
        return contenders

    def reset(self) -> None:
        """Back to t = 0 with fresh copies of all controllers."""
        shown = [c.key for c in self.contenders]
        self.contenders = self._make_contenders()
        self.labels = short_labels(self.contenders)
        keys = [c.key for c in self.contenders]
        if keys != self.keys:
            self.keys = keys
            self._drop_championship()
            self.select.set_value(list(keys))
        self._assign_colors(self.colors)
        self._agent = self.session.agent
        self._agent_episodes = self._agent.episodes_trained
        self.race = Race(self.session.config, [c.controller for c in self.contenders], self.traffic)
        self._seen_decisions = [list(side.decisions) for side in self.race.sides]
        if keys != shown:
            self._build_field()
        width = 280 if len(self.session.config.sim.layout.sites) == 1 else 480
        self.junctions.style(
            f"grid-template-columns: repeat(auto-fill, minmax(min({width}px, 100%), 1fr))"
        )
        self.show(reset=True)
        self.refresh_standings()

    def _assign_colors(self, current: dict[str, str]) -> None:
        own = {c.key: c.color for c in self.contenders if c.color}
        self.colors = assign_colors(
            [c.key for c in self.contenders], current, self.session.settings.agent_color, own
        )

    def restyle(self) -> None:
        """Your agent has another name or colour. The race and the championship go on."""
        self.contenders = [relabel(self.session, c) for c in self.contenders]
        self.labels = short_labels(self.contenders)
        self._assign_colors({})
        self._refresh_options()
        self._build_field()
        self.show(reset=True)
        self.refresh_standings()
        self._cup_contenders = [relabel(self.session, c) for c in self._cup_contenders]
        self._name_cup_field()
        self.refresh_championship()

    def _name_cup_field(self) -> None:
        self._cup_field = [
            (label, self.colors[c.key])
            for label, c in zip(
                short_labels(self._cup_contenders), self._cup_contenders, strict=True
            )
        ]

    def on_show(self) -> None:
        """The tab was opened: its canvases are new, and runs may have been saved meanwhile."""
        self._refresh_options()
        self.sync()
        self.show(reset=True)

    def _refresh_options(self) -> None:
        options = contender_options(self.session)
        for contender in self.contenders:
            options.setdefault(contender.key, contender.label)  # its folder is gone, it goes on
        if options != self.select.options:
            self.select.set_options(options)

    def sync(self) -> None:
        """Follow the session's agent: a new one always, a better trained one before the start."""
        agent = self.session.agent
        if agent is not self._agent:  # reset, or another configuration or run was loaded
            self._set_playing(False)
            self._drop_championship()
            options = contender_options(self.session)
            default = default_field(options)
            if set(self.keys) == set(self._default):  # not customised: the same for this junction
                self.keys = default
            else:  # a rule may only exist for some junctions
                self.keys = [k for k in self.keys if k in options]
            self._default = default
            self.select.set_options(options, value=list(self.keys))
            self.reset()
        elif self.race.time == 0 and agent.episodes_trained != self._agent_episodes:
            self.reset()
        self._refresh_hints()

    def on_timer(self) -> None:
        if not self.playing:
            return
        self._acc += self.speed * FRAME_INTERVAL
        n = min(int(self._acc), MAX_TICKS_PER_FRAME)
        if n == 0:
            return
        self._acc -= n
        ticks = sum(self.race.tick() for _ in range(n))
        self.show(sim_seconds=max(ticks, 1), duration_ms=1000.0 * max(ticks, 1) / self.speed)
        self._frames += 1
        if self.race.done:
            self._set_playing(False)
        if self.race.done or self._frames % CHART_EVERY == 0:
            self.refresh_standings()

    # ------------------------------------------------------------------ display of the race
    def show(self, *, sim_seconds: int = 1, duration_ms: float = 250, reset: bool = False) -> None:
        race = self.race
        self.race_label.text = (
            f"Eval traffic #{race.traffic + 1} · t = {race.time} / {race.duration} s"
            + (" · finished" if race.done else "")
        )
        self.progress.value = race.time / race.duration
        if not self._show_junctions:
            return
        for i, (side, view) in enumerate(zip(race.sides, self.views, strict=True)):
            frame = side.env.snapshot()
            if reset:
                view.set_geometry(self.session.config.sim)
                view.clear(frame)
            else:
                events = [
                    {"site": k, "action": decision.action.name, "explored": False, "hold": 1.2}
                    for k, decision in enumerate(side.decision)
                    if decision is not None and side.decisions[k] != self._seen_decisions[i][k]
                ]
                view.push(frame, duration_ms, sim_seconds, events)
            self._seen_decisions[i] = list(side.decisions)

    def refresh_standings(self) -> None:
        race = self.race
        places = race.places()
        waited = [side.waited[-1] for side in race.sides]
        most = max(max(waited), 1)
        order = sorted(range(len(waited)), key=lambda i: waited[i])
        for position, i in enumerate(order):
            place = str(places[i]) if race.time else "–"
            self.rows[i].style(f"top:{position * ROW_HEIGHT}px")
            self.bars[i].style(f"width:{100 * waited[i] / most:.1f}%")
            self.places[i].text = place
            self.values[i].text = f"{waited[i] / 60:.1f} min"
            self.badges[i].text = ordinal(places[i]) if race.time else "–"
            self.badges[i].props(f"color={'primary' if race.time and places[i] == 1 else 'quiet'}")
            m = race.sides[i].env.episode_metrics()
            self.stats[i].text = (
                f"{race.sides[i].waiting[-1]} waiting · mean {m.mean_wait:.1f} s · "
                f"longest {m.max_wait:.0f} s"
            )
        self.verdict.text = race_verdict(race, self.labels)
        set_echart(
            self.c_race,
            charts.paired_chart(
                [side.waited for side in race.sides],
                self.labels,
                race.duration,
                "Minutes",
                colors=[self.colors[c.key] for c in self.contenders],
                scale=1 / 60,
                digits=1,
            ),
        )
        self._refresh_hints()

    def _refresh_hints(self) -> None:
        now = self.session.agent.episodes_trained
        you = self.session.settings.agent_label
        used = next((c.episodes for c in self.contenders if c.key == AGENT), None)
        if used is None:
            text = ""
        elif now == 0:
            text = (
                f"{you} has not been trained yet, so it also picks at random. Press Start "
                "training in the Training tab, then come back."
            )
        elif now != used:
            text = (
                f"{you} was trained for {used} episodes when this race started and has "
                f"{now} now. Press Restart to use the newest version."
            )
        else:
            text = ""
        self.hint.text = text
        self.cup_hint.text = (
            f"{you} had {self._cup_episodes} episodes of training in this championship and "
            f"has {now} now. Run it again to use the newest version."
            if self.cup is not None and self._cup_episodes not in (None, now)
            else ""
        )

    # ------------------------------------------------------------------ the championship
    def _drop_championship(self) -> None:
        """Its entrants are gone. A round still being played is thrown away."""
        self.cup = None
        self.cup_running = False
        self.refresh_championship()

    async def toggle_championship(self) -> None:
        if self.cup_running:
            self.cup_running = False  # stops after the round being played, and keeps the results
            self.refresh_championship()
        else:
            await self.run_championship()

    async def run_championship(self) -> None:
        contenders = self._make_contenders()
        if [c.key for c in contenders] != self.keys:
            self.reset()  # somebody cannot take part any more
            contenders = self._make_contenders()
        rounds = min(MAX_ROUNDS, max(2, int(self.rounds.value or 20)))
        self.rounds.value = rounds
        cup = Championship(self.session.config, [c.controller for c in contenders], rounds)
        self.cup = cup
        self._cup_contenders = contenders
        self._name_cup_field()
        self._cup_episodes = next((c.episodes for c in contenders if c.key == AGENT), None)
        self.cup_running = True
        self.refresh_championship()
        try:
            while self.cup is cup and self.cup_running and not cup.done:
                await run.io_bound(cup.play_round)  # in a thread, so that the page stays alive
                if self.table.is_deleted:
                    return
                if self.cup is cup:
                    self.refresh_championship()
        finally:
            if self.cup is cup and not self.table.is_deleted:
                self.cup_running = False
                self.refresh_championship()

    def refresh_championship(self) -> None:
        cup, running = self.cup, self.cup_running
        self.cup_btn.text = "Stop" if running else "Run championship"
        self.cup_btn.props(f"icon={'stop' if running else 'emoji_events'}")
        self.rounds.set_enabled(not running)
        self.cup_progress.set_visibility(cup is not None)
        self.cup_results.set_visibility(cup is not None and cup.played > 0)
        if cup is None:
            self.cup_label.text = self.cup_verdict.text = self.cup_hint.text = ""
            return
        self.cup_progress.value = cup.played / cup.rounds
        self.cup_label.text = f"{cup.played} of {cup.rounds} rounds" + (
            "" if running or cup.done else " · stopped"
        )
        standings = cup.standings()
        names = [name for name, _ in self._cup_field]
        self.cup_verdict.text = "" if running else championship_verdict(standings, names)
        on_foot = any(row.pedestrian_wait is not None for row in standings)
        self.table.columns = _columns(on_foot)
        self.table.rows = [_table_row(row, *self._cup_field[row.entrant]) for row in standings]
        self.table.update()
        rounds = list(range(1, cup.played + 1))
        option = charts.overlay_chart(
            {
                name: (rounds, averages)
                for name, averages in zip(names, cup.running_averages(), strict=True)
            },
            "Seconds",
            dict(self._cup_field),
            x_name="Rounds played",
            markers=cup.played == 1,  # a single point has no line
        )
        option["xAxis"] |= {"min": 1, "max": cup.rounds}
        option["legend"] |= {"left": 8, "type": "scroll"}
        option["grid"]["top"] = 56
        set_echart(self.c_cup, option)
        self._refresh_hints()


# ---------------------------------------------------------------------- texts
def _names(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def race_verdict(race: Race, labels: list[str]) -> str:
    """One sentence on who is ahead. Everybody has the same cars, so totals compare."""
    if race.time == 0:
        return "Press Play to start the race."
    places = race.places()
    first = [label for label, place in zip(labels, places, strict=True) if place == 1]
    waited = sorted({side.waited[-1] for side in race.sides})
    if len(waited) == 1:
        return "A tie: everybody's cars waited equally long." if race.done else "Equal so far."
    names, several = _names(first), len(first) > 1
    if race.done:
        state = "win this race: their" if several else "wins this race: its"
        verb = "waited"
    else:
        state = "are in front: their" if several else "is in front: its"
        verb = "have waited"
    behind = (waited[1] - waited[0]) / 60
    return (
        f"{names} {state} cars {verb} {waited[0] / 60:.1f} min in total, "
        f"{behind:.1f} min less than the next."
    )


def championship_verdict(standings: list[Standing], names: list[str]) -> str:
    """Who won, and who is too close to the winner to call it beaten."""
    if not standings:
        return ""
    first = [row for row in standings if row.place == 1]
    level = [names[row.entrant] for row in standings if row.level]
    text = (
        f"{_names([names[row.entrant] for row in first])} "
        f"{'share' if len(first) > 1 else 'has'} the shortest average wait: "
        f"{first[0].mean_wait:.1f} s."
    )
    if level:
        text += f" Too close to it to tell who is better: {_names(level)}."
    elif len(first) < len(standings):
        text += " Everybody else is clearly behind."
    return text


def _columns(pedestrians: bool) -> list[dict]:
    columns = [
        ("place", "#", "left"),
        ("name", "Controller", "left"),
        ("wait", "Mean wait (s)", "right"),
        ("behind", "Behind the leader (s)", "right"),
        ("wins", "Rounds won", "right"),
        ("longest", "Longest wait (s)", "right"),
    ]
    if pedestrians:
        columns.append(("on_foot", "Pedestrians' mean wait (s, not ranked)", "right"))
    return [
        {"name": key, "field": key, "label": label, "align": align} for key, label, align in columns
    ]


def _table_row(row: Standing, name: str, color: str) -> dict:
    if row.place == 1:
        behind = "–"
    elif row.level:
        behind = "too close to tell"
    else:
        behind = f"+{row.behind:.1f} ± {row.behind_ci:.1f}"
    return {
        "place": row.place,
        "name": name,
        "color": css(color),
        "wait": f"{row.mean_wait:.1f} ± {row.mean_wait_ci:.1f}",
        "behind": behind,
        "wins": f"{row.wins} of {row.rounds}",
        "longest": f"{row.longest_wait:.0f}",
        "on_foot": None if row.pedestrian_wait is None else f"{row.pedestrian_wait:.1f}",
    }
