"""Side by side: two controllers face exactly the same cars (see paired.py)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from nicegui import ui

from rl_traffic_lab.paired import PairedEpisode
from rl_traffic_lab.ui import charts
from rl_traffic_lab.ui.components import card, color_dot, kpi, set_echart
from rl_traffic_lab.ui.contenders import (
    AGENT,
    UNTRAINED,
    contender_options,
    make_contender,
    relabel,
)
from rl_traffic_lab.ui.intersection_view import IntersectionView
from rl_traffic_lab.ui.live_panel import FRAME_INTERVAL, MAX_TICKS_PER_FRAME, SPEEDS
from rl_traffic_lab.ui.theme import css, side_colors

if TYPE_CHECKING:
    from rl_traffic_lab.ui.app import PageContext

CHART_EVERY = 5  # redraw the charts on every n-th frame (2 Hz): they are the heavy part
SIDE_NAMES = ("Left", "Right")


class DuelPanel:
    def __init__(self, ctx: PageContext) -> None:
        self.ctx = ctx
        self.session = ctx.session
        self.playing = False
        self.speed: float = 8
        self.traffic = 0
        self._acc = 0.0
        self._frames = 0
        self._show_sight = False
        self._seen_decisions: list[list[int]] = [[], []]
        self.keys = [UNTRAINED, AGENT]
        self.views: list[IntersectionView] = []
        self.colors = side_colors()
        self.dots: list[ui.element] = []
        self.selects: list[ui.select] = []
        self.notes: list[ui.label] = []
        self.kpis: list[dict[str, ui.label]] = []
        self._build()
        self.reset()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        with (
            ui.column().classes("gap-3 w-full"),
            card(
                "Same cars, two controllers",
                "In every second, the same number of cars arrives on each road on both sides. "
                "Only the decisions differ. Nobody learns or explores here.",
            ),
        ):
            with ui.row().classes("items-center gap-2 w-full"):
                self.play_btn = ui.button(
                    "Play", icon="play_arrow", on_click=self.toggle_play
                ).props("unelevated no-caps")
                ui.button("Restart", icon="replay", on_click=self.restart).props(
                    "flat no-caps"
                ).tooltip("Play the same cars again, with the newest version of your agent")
                ui.button("Next traffic", icon="shuffle", on_click=self.next_traffic).props(
                    "flat no-caps"
                ).tooltip("Start again with another set of cars")
                ui.button("Finish episode", icon="last_page", on_click=self.finish).props(
                    "flat no-caps"
                ).tooltip("Simulate the rest of the episode instantly")
            with ui.row().classes("items-center gap-3 w-full"):
                ui.label("Speed").classes("lab-muted")
                ui.toggle(
                    SPEEDS, value=self.speed, on_change=lambda e: setattr(self, "speed", e.value)
                ).props("dense unelevated toggle-color=primary")
                ui.switch(
                    "Show what each controller sees", value=False, on_change=self._on_show_sight
                )
            self.episode_label = ui.label().classes("lab-muted")
            self.progress = ui.linear_progress(value=0, show_value=False).props(
                "rounded color=primary track-color=track"
            )
            self.verdict = ui.label().classes("text-base font-medium")
            self.hint = ui.label().classes("lab-help")
        options = contender_options(self.session)
        with ui.element("div").classes("lab-grid lab-grid-half mt-4"):
            for i in range(2):
                with card().classes("p-3 min-w-0"):
                    with ui.row().classes("items-center gap-2 w-full no-wrap"):
                        self.dots.append(color_dot(self.colors[i]))
                        self.selects.append(
                            ui.select(
                                options,
                                label=SIDE_NAMES[i],
                                value=self.keys[i],
                                on_change=lambda e, i=i: self._on_select(i, e.value),
                            )
                            .props("dense outlined options-dense")
                            .classes("grow min-w-0")
                        )
                    # Room for three lines, so that both junctions start at the same height.
                    self.notes.append(ui.label().classes("lab-help").style("min-height:4.4em"))
                    self.views.append(IntersectionView(self.session.config.sim))
                    with ui.element("div").classes("lab-kpis mt-1"):
                        self.kpis.append(
                            {
                                "waiting": kpi("Waiting now"),
                                "mean": kpi("Mean wait"),
                                "longest": kpi("Longest wait"),
                                "departed": kpi("Departed"),
                            }
                        )
            with card("Cars waiting right now", "Halted on the road or held at the entry."):
                self.c_waiting = ui.echart(charts._base("")).classes("w-full")
            with card(
                "Waiting time so far, all cars together",
                "Every waiting car adds one second per second.",
            ):
                self.c_waited = ui.echart(charts._base("")).classes("w-full")

    # ------------------------------------------------------------------ controls
    def toggle_play(self) -> None:
        if not self.playing and self.pair.done:
            self.restart()
        self._set_playing(not self.playing)

    def _set_playing(self, playing: bool) -> None:
        self.playing = playing
        self._acc = 0.0
        self.play_btn.props(f"icon={'pause' if playing else 'play_arrow'}")
        self.play_btn.text = "Pause" if playing else "Play"

    def restart(self) -> None:
        self.reset()

    def next_traffic(self) -> None:
        self.traffic += 1
        self.reset()

    def finish(self) -> None:
        n = 0
        while self.pair.tick():
            n += 1
        self._set_playing(False)
        self.show(sim_seconds=max(n, 1), duration_ms=300)
        self.refresh_charts()

    def _on_select(self, side: int, key: str) -> None:
        if key == self.keys[side]:
            return  # the selector was only brought in line with the panel
        self.keys[side] = key
        self.reset()

    def _on_show_sight(self, e) -> None:
        self._show_sight = bool(e.value)
        self._refresh_sight()

    # ------------------------------------------------------------------ the episode
    def reset(self) -> None:
        """Start over at t = 0 with fresh copies of both controllers."""
        contenders = []
        for i, fallback in enumerate((UNTRAINED, AGENT)):
            try:
                contenders.append(make_contender(self.session, self.keys[i]))
            except ValueError as err:
                ui.notify(str(err), type="negative")
                self.keys[i] = fallback
                contenders.append(make_contender(self.session, fallback))
                self.selects[i].set_value(fallback)
        self.contenders = contenders
        self._refresh_colors()
        self._agent = self.session.agent
        self._agent_episodes = self._agent.episodes_trained
        left, right = contenders
        self.pair = PairedEpisode(
            self.session.config, left.controller, right.controller, self.traffic
        )
        self._seen_decisions = [list(side.decisions) for side in self.pair.sides]
        for label, contender in zip(self.notes, contenders, strict=True):
            label.text = contender.note
        self.show(reset=True)
        self._refresh_sight()
        self.refresh_charts()

    def restyle(self) -> None:
        """Your agent has another name or colour. The episode goes on."""
        self.contenders = [relabel(self.session, c) for c in self.contenders]
        self._refresh_colors()
        self._refresh_options()
        self.show(reset=True)
        self.refresh_charts()

    def _refresh_colors(self) -> None:
        left, right = self.contenders
        self.colors = side_colors((left.color, right.color))
        for dot, color in zip(self.dots, self.colors, strict=True):
            dot.style(f"background:{css(color)}")

    def on_show(self) -> None:
        """The tab was opened: its canvases are new, and runs may have been saved meanwhile."""
        self._refresh_options()
        self.sync()
        self.show(reset=True)

    def _refresh_options(self) -> None:
        options = contender_options(self.session)
        for key, contender in zip(self.keys, self.contenders, strict=True):
            options.setdefault(key, contender.label)  # its folder is gone, the episode goes on
        for select in self.selects:
            if select.options != options:
                select.set_options(options)

    def sync(self) -> None:
        """Follow the session's agent: a new one always, a better trained one before the start."""
        agent = self.session.agent
        if agent is not self._agent:  # reset, or another configuration or run was loaded
            self._set_playing(False)
            self.reset()
        elif self.pair.time == 0 and agent.episodes_trained != self._agent_episodes:
            self.reset()
        else:
            self._refresh_hint()

    def on_timer(self) -> None:
        if not self.playing:
            return
        self._acc += self.speed * FRAME_INTERVAL
        n = min(int(self._acc), MAX_TICKS_PER_FRAME)
        if n == 0:
            return
        self._acc -= n
        ticks = sum(self.pair.tick() for _ in range(n))
        self.show(sim_seconds=max(ticks, 1), duration_ms=1000.0 * max(ticks, 1) / self.speed)
        self._frames += 1
        if self.pair.done:
            self._set_playing(False)
        if self.pair.done or self._frames % CHART_EVERY == 0:
            self.refresh_charts()

    # ------------------------------------------------------------------ display
    def show(self, *, sim_seconds: int = 1, duration_ms: float = 250, reset: bool = False) -> None:
        pair = self.pair
        for i, (side, view) in enumerate(zip(pair.sides, self.views, strict=True)):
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
            m = side.env.episode_metrics()
            self.kpis[i]["waiting"].text = str(side.waiting[-1])
            self.kpis[i]["mean"].text = f"{m.mean_wait:.1f} s"
            self.kpis[i]["longest"].text = f"{m.max_wait:.0f} s"
            self.kpis[i]["departed"].text = str(m.throughput)
        self.episode_label.text = (
            f"Eval traffic #{pair.traffic + 1} · t = {pair.time} / {pair.duration} s"
            + (" · finished" if pair.done else "")
        )
        self.progress.value = pair.time / pair.duration
        self.verdict.text = verdict(pair, [c.label for c in self.contenders])
        self._refresh_hint()

    def _refresh_sight(self) -> None:
        for view, contender in zip(self.views, self.contenders, strict=True):
            view.show_sight(self._show_sight, contender.controller.sees)

    def _refresh_hint(self) -> None:
        used = [c.episodes for c in self.contenders if c.key == AGENT]
        now = self.session.agent.episodes_trained
        you = self.session.settings.agent_label
        if not used:
            text = ""
        elif now == 0:
            text = (
                f"{you} has not been trained yet, so it also picks at random. Press Start "
                "training in the Training tab, then come back."
            )
        elif now != used[0]:
            text = (
                f"{you} was trained for {used[0]} episodes when this started and has "
                f"{now} now. Press Restart to use the newest version."
            )
        elif self.pair.done:
            text = (
                "This is a single episode. Run evaluation in the Experiment Lab averages many of "
                "them."
            )
        else:
            text = ""
        self.hint.text = text

    def refresh_charts(self) -> None:
        names = [f"{name}: {c.label}" for name, c in zip(SIDE_NAMES, self.contenders, strict=True)]
        left, right = self.pair.sides
        dur, colors = self.pair.duration, self.colors
        set_echart(
            self.c_waiting,
            charts.paired_chart((left.waiting, right.waiting), names, dur, "Cars", colors=colors),
        )
        set_echart(
            self.c_waited,
            charts.paired_chart(
                (left.waited, right.waited),
                names,
                dur,
                "Minutes",
                colors=colors,
                scale=1 / 60,
                digits=1,
            ),
        )


def verdict(pair: PairedEpisode, labels: list[str]) -> str:
    """One sentence on who is ahead. Both sides have the same cars, so totals compare."""
    left, right = (side.waited[-1] for side in pair.sides)
    if pair.time == 0:
        return "Press Play to start."
    if left == right:
        return "Equal so far." if not pair.done else "A tie: both sides waited equally long."
    ahead = int(right < left)
    less, more = min(left, right), max(left, right)
    state = "did better: its cars waited" if pair.done else "is ahead: its cars have waited"
    return (
        f"{SIDE_NAMES[ahead]} ({labels[ahead]}) {state} "
        f"{100 * (more - less) / more:.0f} % less ({less / 60:.1f} min in total, "
        f"against {more / 60:.1f} min)."
    )
