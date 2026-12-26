"""Policy & Q-values: what the agent has learned, state by state, plus a decision inspector."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from nicegui import ui

from rl_traffic_lab.ui import charts
from rl_traffic_lab.ui.components import card, q_bars_html, set_echart, td_update_text
from rl_traffic_lab.ui.policy_slice import PolicySlice
from rl_traffic_lab.ui.theme import KEEP_COLOR, NEUTRAL, SWITCH_COLOR, css

if TYPE_CHECKING:
    from rl_traffic_lab.ui.app import PageContext

REFRESH_S = 0.5


class PolicyPanel:
    def __init__(self, ctx: PageContext) -> None:
        self.ctx = ctx
        self.session = ctx.session
        self.view = "policy"
        self.follow = True
        self.selected: tuple[int, int] | None = None
        self._seen = (-1, None, None)
        self._last = 0.0
        self._build()
        self.refresh(force=True)

    def _build(self) -> None:
        with ui.element("div").classes("lab-grid lab-grid-side"):
            with card(
                "Learned policy",
                "Each cell is one discrete state: the cars the agent sees on the two roads named "
                "at the axes, for the chosen green phase and green age. Grey = never visited; "
                "faded = few visits (low confidence).",
            ):
                self.slice = PolicySlice(self.session.agent.encoder, self._on_slice)
                with self.slice.row:
                    self.follow_switch = ui.switch(
                        "Follow live state", value=True, on_change=self._on_follow
                    ).tooltip("Show the phase/age of the state the live agent is in (thick border)")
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
                    .props("dense flat")
                    .classes("w-full")
                )
                with ui.column().classes("gap-2 min-w-0"):
                    self.detail_title = ui.label("Select a decision").classes("font-medium")
                    self.detail_q = ui.html("", sanitize=False)
                    self.detail = ui.html("", sanitize=False).classes("lab-formula w-full")
                    self.detail.set_visibility(False)
        self._table_seq = -1

    def _make_chart(self) -> None:
        self.chart_box.clear()
        with self.chart_box:
            self.chart = (
                ui.echart(
                    charts.policy_heatmap(
                        self.session.agent,
                        self.slice.phase,
                        self.slice.age_bin,
                        self.view,
                        others=self.slice.others,
                    ),
                    on_point_click=self._on_click,
                )
                .classes("w-full")
                .style("height: 520px")
            )

    # ------------------------------------------------------------------ events
    def _on_slice(self) -> None:
        if self.follow:
            self.follow = False  # or the next refresh would undo the choice
            self.follow_switch.set_value(False)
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
                decision.record, self.session.agent.junction.names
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

    def sync_bins(self) -> None:
        """The agent was replaced, possibly by one with other queue or age bins."""
        self.slice.rebuild(self.session.agent.encoder)
        self.selected = None
        self.inspect_title.text = "No state selected"
        self.inspect_q.content = self.inspect_text.text = ""

    # ------------------------------------------------------------------ refresh
    def live_cell(self) -> tuple[int, int] | None:
        obs = self.session.live.observation
        enc = self.session.agent.encoder
        row, *others, col = enc.count_bins(obs)
        shown = (obs.phase, enc.age_bin(obs.green_age), tuple(others))
        if shown != self.slice.key:
            if not self.follow:
                return None
            self.slice.show(*shown)
        return row, col

    def refresh(self, force: bool = False) -> None:
        s = self.session
        now = time.perf_counter()
        cell = self.live_cell()
        key = (
            s.agent_version,
            cell,
            (self.slice.key, self.view, self.selected),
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
                self.slice.phase,
                self.slice.age_bin,
                self.view,
                highlight=cell,
                selected=self.selected,
                others=self.slice.others,
            ),
        )
        self.legend.content = LEGENDS[self.view]
        if self.selected is not None:
            enc = agent.encoder
            row, col = self.selected
            state = enc.index((row, *self.slice.others, col), self.slice.phase, self.slice.age_bin)
            q = agent.q[state]
            visits = agent.visits[state]
            self.inspect_title.text = enc.describe(state)
            self.inspect_q.content = q_bars_html(tuple(float(v) for v in q), None)
            if visits.sum() == 0:
                self.inspect_text.text = "Never visited: the agent has no information here."
            else:
                best = "SWITCH" if q[1] > q[0] else "KEEP"
                served = enc.junction.phases[self.slice.phase].name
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
    "policy": f'<span style="color:{css(KEEP_COLOR)}">■</span> KEEP &nbsp; '
    f'<span style="color:{css(SWITCH_COLOR)}">■</span> SWITCH &nbsp; '
    f'<span style="color:{css(NEUTRAL)}">■</span> never visited &nbsp;·&nbsp; '
    "thick border = the live agent's current state",
    "advantage": "Blue: KEEP expected to be better · orange: SWITCH expected to be better · "
    "grey: indifferent. Numbers are Q(SWITCH) − Q(KEEP).",
    "q_keep": "Expected discounted reward if the agent keeps the current green.",
    "q_switch": "Expected discounted reward if the agent requests a switch.",
    "visits": "How often each state was updated (both actions). Colour is log-scaled.",
}
