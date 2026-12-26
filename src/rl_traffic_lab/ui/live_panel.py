"""Live Lab: the animated intersection and the decision the agent is making right now."""

from __future__ import annotations

from typing import TYPE_CHECKING

from nicegui import ui

from rl_traffic_lab.config import Sight
from rl_traffic_lab.ui.components import (
    card,
    kpi,
    lights_html,
    phase_text,
    q_bars_html,
    queues_html,
    td_update_text,
)
from rl_traffic_lab.ui.intersection_view import IntersectionView
from rl_traffic_lab.ui.session import MODE_LABELS, Mode, available_modes

if TYPE_CHECKING:
    from rl_traffic_lab.ui.app import PageContext

SPEEDS = {0.5: "½×", 1: "1×", 2: "2×", 4: "4×", 8: "8×", 16: "16×", 32: "32×", 64: "64×"}
FRAME_INTERVAL = 0.1  # seconds between frames pushed to the browser (10 Hz)
MAX_TICKS_PER_FRAME = 120


class LivePanel:
    def __init__(self, ctx: PageContext) -> None:
        self.ctx = ctx
        self.session = ctx.session
        self.playing = False
        self.speed: float = min(SPEEDS, key=lambda x: abs(x - self.session.settings.live_speed))
        self.auto_continue = True
        self._acc = 0.0
        self._last_seq: list[int] = []
        self._pause_left = 0.0
        self._show_sight = False
        self._build()
        self.push_frame(reset=True)

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        s = self.session
        with ui.element("div").classes("lab-grid lab-grid-side"):
            with ui.column().classes("gap-3 min-w-0"):
                with card().classes("p-3").props("data-tour=junction"):
                    # Play and the other controls below stay visible on a laptop screen.
                    self.view = IntersectionView(s.config.sim, room_below_px=330)
                    with ui.row().classes("items-center gap-x-3 gap-y-0 w-full"):
                        ui.switch(
                            "Show what the controller sees",
                            value=False,
                            on_change=self._on_show_sight,
                        )
                        self.sight_help = ui.label().classes("lab-help")
                with card().classes("p-3"):
                    with ui.row().classes("items-center gap-2 w-full"):
                        self.play_btn = ui.button(
                            "Play", icon="play_arrow", on_click=self.toggle_play
                        ).props("unelevated no-caps")
                        ui.button("1 s", icon="skip_next", on_click=self.step_second).props(
                            "flat no-caps"
                        ).tooltip("Advance one simulated second")
                        ui.button(
                            "Decision", icon="fast_forward", on_click=self.step_decision
                        ).props("flat no-caps").tooltip(
                            "Advance until the next decision has been taken and evaluated"
                        )
                        ui.button("Restart", icon="replay", on_click=self.restart).props(
                            "flat no-caps"
                        ).tooltip(
                            "Restart the visible episode and undo what the agent learned in it"
                        )
                        ui.button(
                            "Finish episode", icon="last_page", on_click=self.finish_episode
                        ).props("flat no-caps").tooltip(
                            "Simulate the rest of the episode instantly"
                        )
                        ui.space()
                        ui.checkbox("Auto-continue", value=True).bind_value(
                            self, "auto_continue"
                        ).tooltip("Start the next episode automatically when one ends")
                    with ui.row().classes("items-center gap-3 w-full"):
                        ui.label("Speed").classes("lab-muted")
                        ui.toggle(
                            SPEEDS,
                            value=self.speed,
                            on_change=lambda e: self._on_speed(e.value),
                        ).props("dense unelevated toggle-color=primary")
                        ui.label("simulated seconds per real second").classes("lab-help")
                    with ui.row().classes("items-center gap-3 w-full"):
                        ui.label("Controller").classes("lab-muted")
                        self.mode_select = (
                            ui.select(
                                self._mode_options(),
                                value=s.live.mode.value,
                                on_change=self._on_mode,
                            )
                            .props("dense outlined options-dense")
                            .classes("min-w-[260px]")
                        )
                    self.mode_help = ui.label().classes("lab-help")

            with ui.column().classes("gap-3 min-w-0"):
                with card("Episode"):
                    self.episode_label = ui.label().classes("lab-muted")
                    self.progress = ui.linear_progress(value=0, show_value=False).props(
                        "rounded color=primary track-color=track"
                    )
                    self.site_toggle = ui.toggle(
                        self._site_options(), value=0, on_change=self._on_site
                    ).props("dense unelevated no-caps toggle-color=primary")
                    self.site_toggle.tooltip("Which light the cards on this side describe")
                    self.phase_label = ui.label().classes("text-base font-medium")
                    self.lights = ui.html("", sanitize=False)
                    with ui.row().classes("gap-x-4 gap-y-1 mt-1"):
                        self.kpi_reward = kpi("Reward so far")
                        self.kpi_wait = kpi("Mean wait")
                        self.kpi_walk = kpi("Pedestrians' wait")
                        self.kpi_second = kpi("At the second light")
                        self.kpi_through = kpi("Departed")
                        self.kpi_switch = kpi("Switches")
                with card("Current decision").props("data-tour=decision"):
                    with ui.row().classes("items-center gap-2"):
                        self.action_badge = ui.badge("–").classes("text-sm px-3 py-1")
                        self.how_badge = ui.badge("").props("outline").classes("text-sm")
                    self.state_label = ui.label().classes("lab-help")
                    self.q_bars = ui.html("", sanitize=False)
                    self.queues_label = ui.label().classes("lab-kpi-label mt-2")
                    self.queues = ui.html("", sanitize=False).classes("w-full")
                with card(
                    "Last Q-learning update",
                    "Computed by the agent from the decision that just finished.",
                ) as c:
                    self.update_card = c
                    self.update_text = ui.html("", sanitize=False).classes("lab-formula")

    def _mode_options(self) -> dict[str, str]:
        return {m.value: label for m, label in available_modes(self.session.config).items()}

    def _site_options(self) -> dict[int, str]:
        sites = self.session.config.sim.layout.sites
        return {i: f"{name} light" if name else "Light" for i, name in enumerate(sites)}

    # ------------------------------------------------------------------ controls
    def toggle_play(self) -> None:
        self.playing = not self.playing
        self._acc = 0.0
        self.play_btn.props(f"icon={'pause' if self.playing else 'play_arrow'}")
        self.play_btn.text = "Pause" if self.playing else "Play"

    def _on_speed(self, speed: float) -> None:
        self.speed = speed
        self.ctx.remember(live_speed=speed)

    def step_second(self) -> None:
        self._ensure_running_episode()
        self.session.live.tick()
        self.push_frame(sim_seconds=1, duration_ms=350)
        self._after_manual_step()

    def step_decision(self) -> None:
        self._ensure_running_episode()
        n = self.session.live.run_until_decision()
        self.push_frame(sim_seconds=max(n, 1), duration_ms=500)
        self._after_manual_step()

    def restart(self) -> None:
        self.session.live.reset_episode()
        self.push_frame(reset=True)

    def finish_episode(self) -> None:
        live = self.session.live
        n = 0
        while live.tick() is not None:
            n += 1
        self.push_frame(sim_seconds=max(n, 1), duration_ms=300)
        if n:
            self._after_manual_step()

    def _after_manual_step(self) -> None:
        if self.session.live.episode_done:
            self.ctx.on_live_episode_end()

    def _ensure_running_episode(self) -> None:
        if self.session.live.episode_done:
            self.session.live.reset_episode(next_traffic=True)
            self.push_frame(reset=True)

    def _on_mode(self, e) -> None:
        mode = Mode(e.value)
        if mode is self.session.live.mode:
            return  # the selector was only brought in line with the session
        if mode is Mode.LEARN and self.session.training:
            ui.notify("Fast training is running: stop it before learning live.", type="warning")
            self.mode_select.value = self.session.live.mode.value
            return
        self.session.live.set_mode(mode)
        self.push_frame(reset=True)
        self.ctx.refresh_all()

    def _on_site(self, e) -> None:
        if e.value is not None:
            self.session.live.site = int(e.value)
            self.refresh_side()

    def _on_show_sight(self, e) -> None:
        self._show_sight = bool(e.value)
        self.refresh_side()

    def sync_mode(self) -> None:
        """Reflect a mode change made elsewhere (e.g. fast training forced GREEDY), or a new
        layout with other controllers or another number of lights."""
        if self.mode_select.options != self._mode_options():
            self.mode_select.set_options(self._mode_options(), value=self.session.live.mode.value)
        if self.site_toggle.options != self._site_options():
            self.site_toggle.set_options(self._site_options(), value=self.session.live.site)
        if self.mode_select.value != self.session.live.mode.value:
            self.mode_select.set_value(self.session.live.mode.value)
        self.push_frame(reset=True)

    # ------------------------------------------------------------------ animation loop
    def on_timer(self) -> None:
        live = self.session.live
        if not self.playing:
            return
        if live.episode_done:
            if not self.auto_continue:
                self.toggle_play()
                return
            self._pause_left -= FRAME_INTERVAL
            if self._pause_left > 0:
                return
            live.reset_episode(next_traffic=True)
            self.push_frame(reset=True)
            return
        self._acc += self.speed * FRAME_INTERVAL
        n = min(int(self._acc), MAX_TICKS_PER_FRAME)
        if n == 0:
            return
        self._acc -= n
        ticks = 0
        for _ in range(n):
            if live.tick() is None:
                break
            ticks += 1
        if live.episode_done:
            self._pause_left = 1.5
            self.ctx.on_live_episode_end()
        self.push_frame(sim_seconds=max(ticks, 1), duration_ms=1000.0 * max(ticks, 1) / self.speed)

    def push_frame(
        self, *, sim_seconds: int = 1, duration_ms: float = 250, reset: bool = False
    ) -> None:
        live = self.session.live
        frame = live.env.snapshot()
        seen = self._last_seq
        self._last_seq = [-1 if d is None else d.seq for d in live.current_decisions]
        events = [
            {"site": k, "action": d.action_name, "explored": d.explored, "hold": 1.2}
            for k, d in enumerate(live.current_decisions)
            if d is not None and d.seq not in seen
        ]
        if reset:
            self.view.set_geometry(self.session.config.sim)
            self.view.clear(frame)
        else:
            self.view.push(frame, duration_ms, sim_seconds, events)
        self.refresh_side(frame)

    # ------------------------------------------------------------------ side panel
    def refresh_side(self, frame: dict | None = None) -> None:
        s = self.session
        live = s.live
        frame = frame or live.env.snapshot()
        frame = frame["junctions"][live.site] if "junctions" in frame else frame
        dur = s.config.sim.episode_duration
        mode = live.mode
        self.episode_label.text = (
            f"{MODE_LABELS[mode]} · {live.episode_label} · t = {frame['t']} / {dur} s"
            + (" · finished" if live.episode_done else "")
        )
        self.progress.value = frame["t"] / dur
        junction = live.env.config.sim.layout
        linked = len(junction.sites) > 1
        self.site_toggle.set_visibility(linked)
        self.phase_label.text = f"{phase_text(junction, frame)} · {frame['phase_elapsed']} s"
        self.lights.content = lights_html(junction.names, frame["lights"] + frame["walk"])
        self.kpi_reward.text = f"{live.progress.reward:.1f}"
        m = live.env.episode_metrics()
        self.kpi_wait.text = f"{m.mean_wait:.1f} s"
        walkers = m.pedestrian_mean_wait is not None
        self.kpi_walk.parent_slot.parent.set_visibility(walkers)
        if walkers:
            self.kpi_walk.text = f"{m.pedestrian_mean_wait:.1f} s"
        self.kpi_second.parent_slot.parent.set_visibility(m.second_light_wait is not None)
        if m.second_light_wait is not None:
            self.kpi_second.text = f"{m.second_light_wait:.1f} s"
        self.kpi_through.text = str(m.throughput)
        self.kpi_switch.text = str(m.switches)
        sees = live.controller.sees
        self.view.show_sight(self._show_sight, sees)
        self.sight_help.text = SIGHT_HELP[sees] if self._show_sight else ""
        all_cars = sees is Sight.ALL_CARS
        self.queues_label.text = (
            "Cars seen (moving + halted + waiting at entry)"
            if all_cars
            else "Queues (halted + waiting at entry)"
        ) + (", pedestrians waiting" if junction.crossings else "")
        self.queues.content = queues_html(
            junction.names, frame["on_road" if all_cars else "queues"] + frame["waiting"]
        )

        d = live.current_decision
        if d is None:
            self.action_badge.text = "waiting for first decision"
            self.action_badge.props("color=quiet")
            self.how_badge.text = ""
            self.how_badge.set_visibility(False)
            self.state_label.text = ""
            self.q_bars.content = ""
        else:
            self.how_badge.set_visibility(True)
            self.action_badge.text = d.action_name
            self.action_badge.props(f"color={'primary' if d.action == 0 else 'accent'}")
            if d.q_values is None:
                self.how_badge.text = "fixed rule"
            elif d.explored:
                self.how_badge.text = f"exploring · ε = {d.epsilon:.2f}"
            elif mode is Mode.LEARN:
                self.how_badge.text = f"greedy · ε = {d.epsilon:.2f}"
            else:
                self.how_badge.text = "greedy (no exploration)"
            self.state_label.text = f"At t = {d.time} s · {d.state_label}"
            self.q_bars.content = q_bars_html(d.q_values, d.action)

        show_update = mode is Mode.LEARN
        self.update_card.set_visibility(show_update)
        if show_update:
            rec = live.last_record
            self.update_text.content = (
                td_update_text(rec, junction.names)
                if rec is not None
                else "No update yet: the first decision is still running."
            )
        self.mode_help.text = MODE_HELP[mode] + (
            "  Fast training is running: this view shows the newest policy snapshot."
            if s.training
            else ""
        )


SIGHT_HELP = {
    Sight.HALTED: "It only counts halted cars. Faded cars are invisible to it.",
    Sight.ALL_CARS: "It counts every car before the stop line, moving or not.",
    None: "It sees no cars at all, only the clock.",
}

MODE_HELP = {
    Mode.LEARN: "The visible episode is a real training episode: every decision is chosen "
    "ε-greedily and immediately updates the Q-table (identical to fast training). Leaving "
    "an episode before it ends undoes what it taught.",
    Mode.GREEDY: "The agent acts greedily on its current Q-table, without exploring or "
    "learning. Traffic replays the held-out evaluation seeds.",
    Mode.FIXED: "Baseline: each phase gets 30 s of green, regardless of traffic.",
    Mode.WEBSTER: "Baseline: fixed green times from Webster's formula, the textbook method. "
    "They are computed from the true average demand, which the agent is never told.",
    Mode.PRESSURE: "Baseline: switch when more cars are approaching or waiting at a red light "
    "than at the green one (by more than 1). It counts moving cars too, which the agent only "
    "does if you allow it in the Experiment Lab.",
    Mode.QUEUE: "Baseline: switch when a red light has more than 2 halted cars more than the "
    "green one (or nobody waits at the green one); max green 60 s.",
    Mode.GREEN_WAVE: "Baseline: the Webster plan at both lights, on one clock. The second light "
    "runs half a cycle later, about the time that cars need to get there, in both directions.",
    Mode.RANDOM: "Baseline: switch with probability 0.5 at every decision point.",
}
