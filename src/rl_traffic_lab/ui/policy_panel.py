"""Policy & Q-values: what the agent has learned, state by state, plus a decision inspector."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from nicegui import ui

from rl_traffic_lab.agents.encoders import TabularEncoder
from rl_traffic_lab.ui import charts
from rl_traffic_lab.ui.components import card, q_bars_html, set_echart, td_update_text

if TYPE_CHECKING:
    from rl_traffic_lab.ui.app import PageContext

REFRESH_S = 0.5


def phase_options(enc: TabularEncoder) -> dict[int, str]:
    return {i: f"{phase.short} green" for i, phase in enumerate(enc.junction.phases)}


class PolicyPanel:
    def __init__(self, ctx: PageContext) -> None:
        self.ctx = ctx
        self.session = ctx.session
        self.phase = 0
        self.age_bin = 0
        self.others = self._no_others()
        self.view = "policy"
        self.follow = True
        self._syncing = False  # True while the code, not the user, moves the toggles
        self.selected: tuple[int, int] | None = None
        self._seen = (-1, None, None)
        self._last = 0.0
        self._build()
        self.refresh(force=True)

    def _build(self) -> None:
        enc = self.session.agent.encoder
        with ui.element("div").classes("lab-grid lab-grid-side"):
            with card(
                "Learned policy",
                "Each cell is one discrete state: the cars the agent sees North–South (rows) × "
                "East–West (columns), for the chosen green phase and green age. Grey = never "
                "visited; faded = few visits (low confidence).",
            ):
                with ui.row().classes("items-center gap-4"):
                    self.phase_toggle = ui.toggle(
                        phase_options(enc), value=0, on_change=self._on_controls
                    ).props("dense unelevated no-caps toggle-color=primary")
                    self.age_toggle = ui.toggle(
                        {i: f"age {label}" for i, label in enumerate(enc.age_labels)},
                        value=0,
                        on_change=self._on_controls,
                    ).props("dense unelevated no-caps toggle-color=primary")
                    self.follow_switch = ui.switch(
                        "Follow live state", value=True, on_change=self._on_follow
                    ).tooltip("Show the phase/age of the state the live agent is in (white border)")
                self.others_row = ui.row().classes("items-center gap-x-4 gap-y-1")
                self._build_others()
                self.view_toggle = ui.toggle(
                    charts.POLICY_VIEWS, value="policy", on_change=self._on_view
                ).props("dense unelevated no-caps toggle-color=primary")
                self.chart_box = ui.column().classes("w-full")
                self._make_chart()
                self.legend = ui.html("", sanitize=False).classes("lab-help")
            with ui.column().classes("gap-3 min-w-0"):
                with card("State inspector", "Click a cell to inspect it."):
                    self.inspect_title = ui.label("No state selected").classes("font-medium")
                    self.inspect_q = ui.html("", sanitize=False)
                    self.inspect_text = ui.label().classes("lab-help")
                with card("How to read the policy"):
                    ui.label(
                        "With the congestion reward, a well-trained agent typically learns a "
                        "diagonal boundary: keep the green while the served queue is longer, "
                        "switch once the waiting queue dominates. Rarely visited corners "
                        "(both queues long) stay uncertain. That is the tabular method's "
                        "sparsity problem."
                    ).classes("lab-help")
                    ui.label(
                        "Q(s,a) estimates the discounted sum of future rewards: higher is "
                        "better. The congestion reward is a penalty, so its values are negative "
                        "and closer to 0 is better. The throughput reward gives positive values."
                    ).classes("lab-help")

        with card(
            "Decision inspector",
            "Every decision taken in the Live Lab (newest first). Select one to see "
            "the exact numbers the algorithm used.",
        ).classes("mt-4"):
            with ui.element("div").classes("lab-grid lab-grid-half"):
                columns = [
                    {"name": "seq", "label": "#", "field": "seq", "align": "left"},
                    {"name": "episode", "label": "Episode", "field": "episode", "align": "left"},
                    {"name": "t", "label": "t (s)", "field": "t"},
                    {"name": "state", "label": "State", "field": "state", "align": "left"},
                    {"name": "action", "label": "Action", "field": "action"},
                    {"name": "how", "label": "Chosen by", "field": "how"},
                    {"name": "reward", "label": "Σ reward", "field": "reward"},
                    {"name": "td_error", "label": "TD error", "field": "td_error"},
                ]
                self.table = (
                    ui.table(
                        columns=columns,
                        rows=[],
                        row_key="seq",
                        selection="single",
                        pagination=12,
                        on_select=self._on_select,
                    )
                    .props("dense flat dark")
                    .classes("w-full")
                )
                with ui.column().classes("gap-2 min-w-0"):
                    self.detail_title = ui.label("Select a decision").classes("font-medium")
                    self.detail_q = ui.html("", sanitize=False)
                    self.detail = ui.html("", sanitize=False).classes("lab-formula w-full")
                    self.detail.set_visibility(False)
        self._table_seq = -1

    def _no_others(self) -> tuple[int, ...]:
        """The map shows the first and the last phase. The others start at an empty queue."""
        return (0,) * (self.session.agent.encoder.n_phases - 2)

    def _build_others(self) -> None:
        """One toggle for every phase that is neither a row nor a column of the map."""
        enc = self.session.agent.encoder
        self.others_row.clear()
        self.other_toggles = []
        with self.others_row:
            for phase in enc.junction.phases[1:-1]:
                ui.label(f"{phase.name} {enc.count_name}:").classes("lab-help")
                self.other_toggles.append(
                    ui.toggle(
                        dict(enumerate(enc.queue_labels)), value=0, on_change=self._on_controls
                    ).props("dense unelevated no-caps toggle-color=primary")
                )
        self.others_row.set_visibility(bool(self.other_toggles))

    def _make_chart(self) -> None:
        self.chart_box.clear()
        with self.chart_box:
            self.chart = (
                ui.echart(
                    charts.policy_heatmap(
                        self.session.agent,
                        self.phase,
                        self.age_bin,
                        self.view,
                        others=self.others,
                    ),
                    on_point_click=self._on_click,
                )
                .classes("w-full")
                .style("height: 520px")
            )

    # ------------------------------------------------------------------ events
    def _on_controls(self, _=None) -> None:
        if self._syncing:
            return
        if self.follow:
            self.follow_switch.set_value(False)  # or the next refresh would undo the choice
        self.phase = int(self.phase_toggle.value)
        self.age_bin = int(self.age_toggle.value)
        self.others = tuple(int(t.value) for t in self.other_toggles)
        self.refresh(force=True)

    def _on_follow(self, e) -> None:
        self.follow = bool(e.value)
        self.refresh(force=True)

    def _on_view(self, e) -> None:
        self.view = e.value
        self._make_chart()  # visualMap type changes: rebuild rather than merge
        self.refresh(force=True)

    def _on_click(self, e) -> None:
        value = e.data.get("value") if isinstance(e.data, dict) else e.value
        if not value:
            return
        ew, ns = int(value[0]), int(value[1])
        self.selected = (ns, ew)
        self.refresh(force=True)

    def _on_select(self, e) -> None:
        rows = e.selection if hasattr(e, "selection") else self.table.selected
        if not rows:
            return
        seq = rows[0]["seq"]
        decision = next((d for d in self.session.decisions if d.seq == seq), None)
        if decision is None:
            return
        self.detail_title.text = (
            f"Decision #{decision.seq} · {decision.episode_label} · "
            f"t = {decision.time} s · {decision.action_name}"
        )
        self.detail_q.content = q_bars_html(decision.q_values, decision.action)
        self.detail.set_visibility(True)
        if decision.record is not None:
            self.detail.content = td_update_text(
                decision.record, self.session.agent.junction.lane_names
            ) + (
                "\nUndone: this training episode was abandoned before it ended."
                if decision.undone
                else ""
            )
        else:
            how = "exploration" if decision.explored else "greedy or rule"
            outcome = (
                "still running"
                if decision.reward_sum is None
                else f"Σ reward over {decision.elapsed} s = {decision.reward_sum:+.3f}"
            )
            self.detail.content = (
                f"State : {decision.state_label}\n"
                f"Action: {decision.action_name} ({how})\n"
                f"Outcome: {outcome}\n"
                "No Q-update: this decision was taken in a watch mode (no learning)."
            )

    def _show_controls(self) -> None:
        self._syncing = True
        try:
            self.phase_toggle.set_value(self.phase)
            self.age_toggle.set_value(self.age_bin)
            for toggle, value in zip(self.other_toggles, self.others, strict=True):
                toggle.set_value(value)
        finally:
            self._syncing = False

    def sync_bins(self) -> None:
        """The agent was replaced, possibly by one with other queue or age bins."""
        enc = self.session.agent.encoder
        self.phase = self.age_bin = 0
        self.others = self._no_others()
        self._build_others()
        self.selected = None
        self.inspect_title.text = "No state selected"
        self.inspect_q.content = self.inspect_text.text = ""
        self._syncing = True
        try:
            self.phase_toggle.set_options(phase_options(enc), value=0)
            self.age_toggle.set_options(
                {i: f"age {label}" for i, label in enumerate(enc.age_labels)}, value=0
            )
        finally:
            self._syncing = False
        self._show_controls()

    # ------------------------------------------------------------------ refresh
    def live_cell(self) -> tuple[int, int] | None:
        live = self.session.live
        obs = live._obs
        if obs is None:
            return None
        enc = self.session.agent.encoder
        row, *others, col = enc.count_bins(obs)
        shown = (obs.phase, enc.age_bin(obs.green_age), tuple(others))
        if shown != (self.phase, self.age_bin, self.others):
            if not self.follow:
                return None
            self.phase, self.age_bin, self.others = shown
            self._show_controls()
        return row, col

    def refresh(self, force: bool = False) -> None:
        s = self.session
        now = time.perf_counter()
        cell = self.live_cell()
        key = (
            s.agent_version,
            cell,
            (self.phase, self.age_bin, self.others, self.view, self.selected),
        )
        if not force and (key == self._seen or now - self._last < REFRESH_S):
            self._refresh_table()
            return
        self._seen, self._last = key, now
        agent = s.agent
        set_echart(
            self.chart,
            charts.policy_heatmap(
                agent,
                self.phase,
                self.age_bin,
                self.view,
                highlight=cell,
                selected=self.selected,
                others=self.others,
            ),
        )
        self.legend.content = LEGENDS[self.view]
        if self.selected is not None:
            enc = agent.encoder
            row, col = self.selected
            state = enc.index((row, *self.others, col), self.phase, self.age_bin)
            q = agent.q[state]
            visits = agent.visits[state]
            self.inspect_title.text = enc.describe(state)
            self.inspect_q.content = q_bars_html(tuple(float(v) for v in q), None)
            if visits.sum() == 0:
                self.inspect_text.text = "Never visited: the agent has no information here."
            else:
                best = "SWITCH" if q[1] > q[0] else "KEEP"
                served = enc.junction.phases[self.phase].name
                self.inspect_text.text = (
                    f"Visited {int(visits.sum())}× (KEEP {visits[0]}, SWITCH {visits[1]}). "
                    f"With {served} green, the agent prefers {best}: it expects "
                    f"{abs(q[1] - q[0]):.2f} more discounted reward than the alternative."
                    + (" Low confidence: few visits." if visits.min() < 5 else "")
                )
        self._refresh_table()

    def _refresh_table(self) -> None:
        decisions = self.session.decisions
        newest = decisions[-1].seq if decisions else -1
        # Rows change when a new decision starts and when its outcome is filled in.
        sig = (newest, decisions[-1].reward_sum if decisions else None, len(decisions))
        if sig == self._table_seq:
            return
        self._table_seq = sig
        self.table.rows = [d.as_table_row() for d in reversed(decisions)][:200]
        self.table.update()


LEGENDS = {
    "policy": '<span style="color:#338ced">■</span> KEEP &nbsp; '
    '<span style="color:#e76624">■</span> SWITCH &nbsp; '
    '<span style="color:#383838">■</span> never visited &nbsp;·&nbsp; '
    "white border = the live agent's current state",
    "advantage": "Blue: KEEP expected to be better · orange: SWITCH expected to be better · "
    "grey: indifferent. Numbers are Q(SWITCH) − Q(KEEP).",
    "q_keep": "Expected discounted reward if the agent keeps the current green.",
    "q_switch": "Expected discounted reward if the agent requests a switch.",
    "visits": "How often each state was updated (both actions). Colour is log-scaled.",
}
