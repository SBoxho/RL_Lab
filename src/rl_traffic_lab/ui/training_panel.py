"""Training: fast background training with live learning curves."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from nicegui import ui

from rl_traffic_lab.ui import charts
from rl_traffic_lab.ui.components import card, kpi, set_echart

if TYPE_CHECKING:
    from rl_traffic_lab.ui.app import PageContext

CHART_REFRESH_S = 0.5


class TrainingPanel:
    def __init__(self, ctx: PageContext) -> None:
        self.ctx = ctx
        self.session = ctx.session
        self._seen_version = -1
        self._last_refresh = 0.0
        self._t_start: float | None = None
        self._ep_start = 0
        self._build()
        self.refresh(force=True)

    def _build(self) -> None:
        with card(
            "Fast training",
            "Runs the remaining training episodes at full speed in a separate process. "
            "Curves update live; the Live Lab meanwhile shows the newest greedy policy.",
        ).props("data-tour=training"):
            with ui.row().classes("items-center gap-2"):
                self.start_btn = ui.button(
                    "Start training", icon="bolt", on_click=self.start
                ).props("unelevated no-caps")
                self.pause_btn = ui.button("Pause", icon="pause", on_click=self.pause).props(
                    "flat no-caps"
                )
                self.resume_btn = ui.button(
                    "Resume", icon="play_arrow", on_click=self.resume
                ).props("flat no-caps")
                self.stop_btn = ui.button("Stop", icon="stop", on_click=self.stop).props(
                    "flat no-caps color=negative"
                )
                ui.button("Reset agent", icon="restart_alt", on_click=self.reset).props(
                    "flat no-caps"
                ).tooltip("Forget everything: new Q-table, empty history")
                ui.space()
                self.status = ui.label().classes("lab-muted")
            self.progress = ui.linear_progress(value=0, show_value=False).props(
                "rounded color=primary track-color=track size=8px"
            )
            with ui.row().classes("gap-8 mt-2"):
                self.k_episodes = kpi("Episodes trained")
                self.k_eps = kpi("ε (exploration)")
                self.k_states = kpi("States visited")
                self.k_eval = kpi("Last greedy eval · wait")
                self.k_best = kpi("Best greedy eval · wait")
                self.k_speed = kpi("Training speed")

        def chart_card(title: str, help_text: str) -> ui.echart:
            with card(title, help_text).classes("p-3"):
                return ui.echart(charts._base("")).classes("w-full")

        with (
            ui.element("div")
            .classes("w-full grid gap-4")
            .style("grid-template-columns: repeat(auto-fit, minmax(min(460px, 100%), 1fr))")
        ):
            self.c_reward = chart_card(
                "Learning curve · episode reward",
                "Raw training reward per episode (faint) and its moving average. Markers: "
                "greedy evaluation on held-out traffic (exploration off).",
            )
            self.c_wait = chart_card(
                "Waiting time per episode",
                "Training episodes (with exploration). Markers: greedy-evaluation mean wait.",
            )
            self.c_through = chart_card(
                "Throughput", "Vehicles that crossed the stop line per episode."
            )
            self.c_queue = chart_card(
                "Congestion", "Vehicles queued, averaged over the episode and its worst moment."
            )
            self.c_explore = chart_card(
                "Exploration", "ε schedule and the share of decisions actually taken at random."
            )
            self.c_policy = chart_card(
                "Policy convergence",
                "States whose greedy action flipped during the episode. It falls towards 0 as "
                "the policy settles.",
            )
            self.c_td = chart_card(
                "Learning signal · mean |TD error|",
                "How surprised the agent is by outcomes. It shrinks as predictions improve.",
            )

    # ------------------------------------------------------------------ actions
    def start(self) -> None:
        try:
            self.session.start_training()
        except RuntimeError as err:
            ui.notify(str(err), type="warning")
            return
        self._t_start = time.perf_counter()
        self._ep_start = self.session.agent.episodes_trained
        self.ctx.live.sync_mode()
        self.refresh(force=True)

    def pause(self) -> None:
        self.session.pause_training()
        self.refresh(force=True)

    def resume(self) -> None:
        self.session.resume_training()
        self.refresh(force=True)

    def stop(self) -> None:
        self.session.stop_training()
        self.ctx.refresh_all()

    def reset(self) -> None:
        self.session.reset_agent()
        self.ctx.live.sync_mode()
        self.ctx.refresh_all()
        ui.notify("Agent reset: Q-table cleared, history emptied.")

    # ------------------------------------------------------------------ refresh
    def on_poll(self) -> None:
        """Called by the page timer: pull worker messages, refresh what changed."""
        s = self.session
        was_training = s.training
        if s.job is not None:
            s.poll_training()
            if s.job_error:
                ui.notify("Training failed; see the terminal for details.", type="negative")
                print(s.job_error)
                s.job = None
                self.ctx.refresh_all()
            elif was_training and not s.training:
                done = s.job
                s.job = None
                ui.notify(
                    "Training stopped." if done and done.cancelled else "Training finished.",
                    type="positive",
                )
                self.ctx.refresh_all()
        self.refresh()

    def refresh(self, force: bool = False) -> None:
        s = self.session
        n = s.agent.episodes_trained
        target = s.config.train.num_episodes
        job = s.job
        state = "idle"
        if s.training:
            state = "paused" if job.paused else "training…"  # type: ignore[union-attr]
        self.status.text = f"{state} · {n} / {target} episodes"
        self.progress.value = min(1.0, n / max(target, 1))
        self.start_btn.set_enabled(not s.training and s.episodes_remaining > 0)
        self.pause_btn.set_enabled(s.training and not job.paused)  # type: ignore[union-attr]
        self.resume_btn.set_enabled(s.training and job.paused)  # type: ignore[union-attr]
        self.stop_btn.set_enabled(s.training)
        self.k_episodes.text = f"{n} / {target}"
        self.k_eps.text = f"{s.agent.epsilon:.3f}"
        visited = int((s.agent.visits.sum(axis=1) > 0).sum())
        self.k_states.text = f"{visited} / {s.agent.encoder.n_states}"
        if s.evals:
            last = s.evals[-1]["mean_wait"]
            best = min(e["mean_wait"] for e in s.evals)
            self.k_eval.text = f"{last:.1f} s"
            self.k_best.text = f"{best:.1f} s"
        else:
            self.k_eval.text = self.k_best.text = "–"
        if s.training and self._t_start:
            dt = time.perf_counter() - self._t_start
            self.k_speed.text = f"{(n - self._ep_start) / max(dt, 1e-6):.0f} ep/s"
        elif not s.training:
            self.k_speed.text = "–"

        now = time.perf_counter()
        if not force and (
            s.history_version == self._seen_version
            or now - self._last_refresh < charts_refresh_interval(s)
        ):
            return
        self._seen_version = s.history_version
        self._last_refresh = now
        h, ev = s.history, s.evals
        set_echart(
            self.c_reward,
            charts.metric_chart(
                h, ev, "Reward", [("total_reward", "Reward")], eval_metric="total_reward"
            ),
        )
        set_echart(
            self.c_wait,
            charts.metric_chart(
                h,
                ev,
                "Seconds",
                [("mean_wait", "Mean wait"), ("p95_wait", "95th pct"), ("max_wait", "Max wait")],
                eval_metric="mean_wait",
                eval_label="Greedy eval · mean wait",
            ),
        )
        set_echart(
            self.c_through, charts.metric_chart(h, [], "Vehicles", [("throughput", "Throughput")])
        )
        set_echart(
            self.c_queue,
            charts.metric_chart(
                h, [], "Vehicles", [("mean_queue", "Mean queue"), ("max_queue", "Max queue")]
            ),
        )
        set_echart(self.c_explore, charts.exploration_chart(h))
        set_echart(
            self.c_policy,
            charts.metric_chart(h, [], "States", [("policy_changes", "Policy changes")]),
        )
        set_echart(
            self.c_td, charts.metric_chart(h, [], "|δ|", [("mean_abs_td", "Mean |TD error|")])
        )


def charts_refresh_interval(session) -> float:
    return CHART_REFRESH_S if session.training else 0.0
