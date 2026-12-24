"""Learning replay: go back to any stage of the training and watch the agent of that time.

The stages are real copies of the Q-table (see replay.py). The junction shows the *same second*
of the *same traffic* for every stage, so a change on screen comes from what was learned.
"""

from __future__ import annotations

from bisect import bisect_right
from typing import TYPE_CHECKING

from nicegui import ui

from rl_traffic_lab.replay import Checkpoint, StageChange, compare_stages, play_until
from rl_traffic_lab.ui import charts
from rl_traffic_lab.ui.components import card, kpi, set_echart
from rl_traffic_lab.ui.intersection_view import IntersectionView
from rl_traffic_lab.ui.live_panel import FRAME_INTERVAL, MAX_TICKS_PER_FRAME, SPEEDS
from rl_traffic_lab.ui.policy_slice import PolicySlice

if TYPE_CHECKING:
    from rl_traffic_lab.ui.app import PageContext

FRAMES_PER_STAGE = 3  # "Play the learning" shows a new stage every 0.3 s


class ReplayPanel:
    def __init__(self, ctx: PageContext) -> None:
        self.ctx = ctx
        self.session = ctx.session
        self.learning = False  # stepping through the stages
        self.driving = False  # the cars of one stage are moving
        self.speed: float = 8
        self.traffic = 0
        self._acc = 0.0
        self._frames = 0
        self._agent = self.session.agent
        self._seen_history = -1
        self._stale = False  # the stage, the second or the traffic changed since the last render
        self._load_stages()
        self.time = self.session.config.sim.episode_duration // 2  # the junction is busy by then
        self._build()
        self.render()

    # ------------------------------------------------------------------ stages
    def _load_stages(self) -> None:
        self.stages: list[Checkpoint] = self.session.learning_stages()
        self.index = len(self.stages) - 1

    @property
    def stage(self) -> Checkpoint:
        return self.stages[self.index]

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        cfg = self.session.config
        with card(
            "Learning replay",
            "The lab keeps copies of your agent while it trains. Go back to any stage to see "
            "what it had learned by then and how it drove.",
        ):
            with ui.row().classes("items-center gap-2 w-full"):
                self.learn_btn = ui.button(
                    "Play the learning", icon="play_arrow", on_click=self.toggle_learning
                ).props("unelevated no-caps")
                ui.button(icon="chevron_left", on_click=lambda: self.step(-1)).props(
                    'flat dense aria-label="Previous stage"'
                ).tooltip("Previous stage")
                ui.button(icon="chevron_right", on_click=lambda: self.step(1)).props(
                    'flat dense aria-label="Next stage"'
                ).tooltip("Next stage")
                self.stage_label = ui.label().classes("text-base font-medium")
                ui.space()
                with ui.row().classes("gap-x-6 gap-y-1"):
                    self.k_states = kpi("States visited")
                    self.k_eps = kpi("ε (exploration)")
                    self.k_eval = kpi("Latest greedy eval · wait")
            self.stage_slider = (
                ui.slider(
                    min=0,
                    max=max(1, len(self.stages) - 1),
                    step=1,
                    value=self.index,
                    on_change=lambda e: self._on_stage(e.value),
                )
                .props('aria-label="Training stage"')
                .classes("px-2")
            )
            self.story = ui.label().classes("lab-help")
        with ui.element("div").classes("lab-grid lab-grid-half"):
            with card(
                "How it drove",
                "The same second and the same cars for every stage. Nothing is learned or explored "
                "here.",
            ).classes("min-w-0"):
                self.view = IntersectionView(cfg.sim, room_below_px=520)
                with ui.row().classes("items-center gap-2 w-full"):
                    self.drive_btn = ui.button(
                        "Drive", icon="play_arrow", on_click=self.toggle_driving
                    ).props("flat no-caps")
                    ui.button("Other cars", icon="shuffle", on_click=self.next_traffic).props(
                        "flat no-caps"
                    ).tooltip("Use another episode of evaluation traffic, for all stages")
                    ui.select(
                        SPEEDS,
                        label="Speed",
                        value=self.speed,
                        on_change=lambda e: setattr(self, "speed", e.value),
                    ).props("dense outlined options-dense").classes("w-24")
                    self.time_label = ui.label().classes("lab-muted")
                self.time_slider = (
                    ui.slider(
                        min=0,
                        max=cfg.sim.episode_duration,
                        step=1,
                        value=self.time,
                        on_change=lambda e: self._on_time(e.value),
                    )
                    .props('aria-label="Second of the episode"')
                    .classes("px-2")
                )
                with ui.element("div").classes("lab-kpis"):
                    self.k_waiting = kpi("Waiting now")
                    self.k_mean = kpi("Mean wait so far")
                    self.k_longest = kpi("Longest wait")
                    self.k_departed = kpi("Departed")
            with card(
                "What it had learned",
                "The preferred action for each pair of queues. Grey = never visited so far, faded "
                "= few visits, white border = the state at the junction.",
            ).classes("min-w-0"):
                self.slice = PolicySlice(self.session.agent.encoder, self._on_slice)
                self.map = ui.echart(charts._base("")).classes("w-full").style("height: 380px")
        with card(
            "Where this stage is in the training",
            "Mean wait of the training episodes, which include random exploration. Markers: "
            "greedy evaluation on held-out traffic. White line: the stage shown above.",
        ):
            self.curve = ui.echart(charts._base("")).classes("w-full")

    # ------------------------------------------------------------------ controls
    def toggle_learning(self) -> None:
        if not self.learning and self.index == len(self.stages) - 1:
            self._select(0)
        self._set_driving(False)
        self._set_learning(not self.learning and len(self.stages) > 1)

    def _set_learning(self, on: bool) -> None:
        self.learning = on
        self._frames = 0
        self.learn_btn.props(f"icon={'pause' if on else 'play_arrow'}")
        self.learn_btn.text = "Pause" if on else "Play the learning"

    def toggle_driving(self) -> None:
        self._set_learning(False)
        if not self.driving and self.time >= self.session.config.sim.episode_duration:
            self.time = 0
            self.render()
        self._set_driving(not self.driving)

    def _set_driving(self, on: bool) -> None:
        self.driving = on
        self._acc = 0.0
        self.drive_btn.props(f"icon={'pause' if on else 'play_arrow'}")
        self.drive_btn.text = "Pause" if on else "Drive"

    def step(self, by: int) -> None:
        self._set_learning(False)
        self._select(self.index + by)

    def next_traffic(self) -> None:
        self.traffic += 1
        self._stale = True

    # Dragging a slider sends many values a second. They only mark the panel as stale; the page
    # timer then renders the newest one.
    def _on_stage(self, value) -> None:
        if value is not None and int(value) != self.index:
            self._set_learning(False)
            self._select(int(value))

    def _on_time(self, value) -> None:
        if value is not None and int(value) != self.time:
            self._set_driving(False)
            self.time = int(value)
            self._stale = True

    def _on_slice(self) -> None:
        if not self._stale:  # otherwise the next render draws the map anyway
            self._draw_map()

    def _select(self, index: int) -> None:
        index = min(max(index, 0), len(self.stages) - 1)
        if index != self.index:
            self.index = index
            self._stale = True

    # ------------------------------------------------------------------ following the session
    def sync(self) -> None:
        """Follow the session: new stages during training, a new agent after a reset."""
        s = self.session
        if s.agent is not self._agent:
            self._reset()
            return
        stages = s.learning_stages()
        if [c.episode for c in stages] != [c.episode for c in self.stages]:
            newest = self.index == len(self.stages) - 1 and not self.learning
            episode = self.stage.episode
            self.stages = stages
            self.index = (
                len(stages) - 1
                if newest
                else bisect_right(stages, episode, key=lambda c: c.episode) - 1
            )
            self._stale = True
        elif s.history_version != self._seen_history:
            self._draw_curve()

    def _reset(self) -> None:
        """The agent was replaced, possibly together with the junction and the traffic."""
        cfg = self.session.config
        self._agent = self.session.agent
        self._set_learning(False)
        self._set_driving(False)
        self.slice.rebuild(self._agent.encoder)
        self.traffic = 0
        self.time = cfg.sim.episode_duration // 2
        self.time_slider.props(f"max={cfg.sim.episode_duration}")
        self.view.set_geometry(cfg.sim)
        self._load_stages()
        self._stale = True

    def on_show(self) -> None:
        """The tab was opened: its canvas is new."""
        self.sync()
        self.view.set_geometry(self.session.config.sim)
        self.render()

    def on_timer(self) -> None:
        """Called ten times a second while the tab is open."""
        if self.learning:
            self._frames += 1
            if self._frames % FRAMES_PER_STAGE == 0:
                self._select(self.index + 1)
                if self.index == len(self.stages) - 1:
                    self._set_learning(False)
        if self._stale:
            self.render()
        elif self.driving:
            self._drive()

    def _drive(self) -> None:
        self._acc += self.speed * FRAME_INTERVAL
        n = min(int(self._acc), MAX_TICKS_PER_FRAME, self._time_left())
        self._acc -= int(self._acc)
        if n:
            before = list(self.side.decisions)
            for _ in range(n):
                self.side.tick()
            self.time += n
            events = [
                {"site": k, "action": decision.action.name, "explored": False, "hold": 1.2}
                for k, decision in enumerate(self.side.decision)
                if decision is not None and self.side.decisions[k] != before[k]
            ]
            self.view.push(self.side.env.snapshot(), 1000.0 * n / self.speed, n, events)
            self._show_scene_numbers()
            cell = self._live_cell()
            if cell != self._drawn_cell:
                self._draw_map()
        if self._time_left() == 0:
            self._set_driving(False)

    def _time_left(self) -> int:
        return self.session.config.sim.episode_duration - self.time

    # ------------------------------------------------------------------ display
    def render(self) -> None:
        """Rebuild everything for the selected stage, second and traffic."""
        self._stale = False
        self.agent = self.stage.agent(like=self.session.agent)
        self.side = play_until(self.session.config, self.agent, self.traffic, self.time)
        self.view.clear(self.side.env.snapshot())
        self._show_scene_numbers()
        self._show_stage()
        self._draw_map()
        self._draw_curve()

    def _show_stage(self) -> None:
        stage = self.stage
        self.stage_slider.props(f"max={max(1, len(self.stages) - 1)}")
        self.stage_slider.set_enabled(len(self.stages) > 1)
        self.stage_slider.set_value(self.index)
        self.learn_btn.set_enabled(len(self.stages) > 1)
        total = self.session.config.train.num_episodes
        self.stage_label.text = f"After {stage.episode} of {total} training episodes"
        self.k_states.text = f"{stage.states_visited} / {len(stage.q)}"
        self.k_eps.text = f"{stage.epsilon:.2f}"
        evals = [e for e in self.session.evals if e["episode"] <= stage.episode]
        self.k_eval.text = f"{evals[-1]['mean_wait']:.1f} s" if evals else "–"
        previous = self.stages[self.index - 1] if self.index else None
        change = None
        if previous is not None:
            change = compare_stages(previous.agent(like=self.agent), self.agent)
        self.story.text = stage_story(
            stage, previous, change, len(self.stages), self.session.training
        )

    def _show_scene_numbers(self) -> None:
        m = self.side.env.episode_metrics()
        self.k_waiting.text = str(self.side.waiting[-1])
        self.k_mean.text = f"{m.mean_wait:.1f} s"
        self.k_longest.text = f"{m.max_wait:.0f} s"
        self.k_departed.text = str(m.throughput)
        self.time_label.text = (
            f"Eval traffic #{self.traffic + 1} · t = {self.time} / "
            f"{self.session.config.sim.episode_duration} s"
        )
        self.time_slider.set_value(self.time)

    def _live_cell(self) -> tuple[int, int] | None:
        """The map cell of the state at the (first) light, if the chosen part contains it."""
        obs, enc = self.side.observations[0], self.agent.encoder
        row, *others, col = enc.count_bins(obs)
        shown = (obs.phase, enc.age_bin(obs.green_age), tuple(others))
        return (row, col) if shown == self.slice.key else None

    def _draw_map(self) -> None:
        self._drawn_cell = self._live_cell()
        set_echart(
            self.map,
            charts.policy_heatmap(
                self.agent,
                self.slice.phase,
                self.slice.age_bin,
                highlight=self._drawn_cell,
                others=self.slice.others,
            ),
        )

    def _draw_curve(self) -> None:
        s = self.session
        self._seen_history = s.history_version
        set_echart(
            self.curve,
            charts.stage_chart(s.history, s.evals, self.stage.episode, s.config.train.num_episodes),
        )


def stage_story(
    stage: Checkpoint,
    previous: Checkpoint | None,
    change: StageChange | None,
    n_stages: int,
    training: bool,
) -> str:
    """One or two sentences on what this stage is and what changed since the one before."""
    if previous is None or change is None:
        text = "Not trained yet: the Q-table is empty, so it picks KEEP or SWITCH at random."
        if n_stages == 1:
            text += (
                " New stages appear here as training runs."
                if training
                else " Press Start training in the Training tab, then come back."
            )
        return text

    def states(n: int) -> str:
        return f"{n} state" if n == 1 else f"{n} states"

    text = (
        f"Since episode {previous.episode}, the agent met {states(change.new)} for the first time "
        f"and changed its preferred action in {states(change.flipped)}."
    )
    if n_stages == 2 and stage.episode > 1 and not training:
        text += " This run has no copies of the stages in between."
    return text
