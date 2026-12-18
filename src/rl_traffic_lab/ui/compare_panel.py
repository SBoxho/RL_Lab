"""Compare: saved experiment runs side by side."""

from __future__ import annotations

from typing import TYPE_CHECKING

from nicegui import ui

from rl_traffic_lab.experiments import comparison_summary, list_runs, load_run, run_overview
from rl_traffic_lab.ui import charts
from rl_traffic_lab.ui.components import card, set_echart
from rl_traffic_lab.ui.theme import CONTROLLER_COLORS, SERIES

if TYPE_CHECKING:
    from rl_traffic_lab.ui.app import PageContext

MAX_RUNS = 6


class ComparePanel:
    def __init__(self, ctx: PageContext) -> None:
        self.ctx = ctx
        self.session = ctx.session
        self._build()
        self.refresh_runs()

    def _build(self) -> None:
        with card(
            "Saved runs",
            f"Select up to {MAX_RUNS} runs to compare. All numbers come from the saved "
            "simulation results; nothing is recomputed or estimated.",
        ):
            with ui.row().classes("gap-2"):
                ui.button("Refresh", icon="refresh", on_click=self.refresh_runs).props(
                    "flat no-caps"
                )
                self.load_btn = ui.button(
                    "Load selected into the lab", icon="upload", on_click=self.load_into_session
                ).props("flat no-caps")
            columns = [
                {"name": c, "label": label, "field": c, "align": "left", "sortable": True}
                for c, label in [
                    ("run", "Run"),
                    ("scenario", "Traffic"),
                    ("reward", "Reward"),
                    ("alpha", "α"),
                    ("gamma", "γ"),
                    ("eps_min", "ε min"),
                    ("episodes", "Episodes"),
                    ("seed", "Seed"),
                    ("mean_wait", "Q mean wait (s)"),
                    ("p95_wait", "Q p95 (s)"),
                    ("starvation", "Q longest red (s)"),
                ]
            ]
            self.table = (
                ui.table(
                    columns=columns,
                    rows=[],
                    row_key="run",
                    selection="multiple",
                    pagination=10,
                    on_select=lambda _: self.refresh_charts(),
                )
                .props("dense flat dark")
                .classes("w-full")
            )
        with (
            ui.element("div")
            .classes("w-full grid gap-4 mt-4")
            .style("grid-template-columns: repeat(auto-fit, minmax(460px, 1fr))")
        ):
            with card("Learning curves", "Moving average of the training episode reward."):
                self.c_reward = ui.echart(charts._base("")).classes("w-full")
            with card(
                "Greedy evaluation during training",
                "Mean waiting time of the greedy policy on held-out traffic.",
            ):
                self.c_eval = ui.echart(charts._base("")).classes("w-full")
            with card(
                "Final evaluation · mean wait",
                "Q-learning agent of each run vs. the baselines on the same traffic.",
            ):
                self.c_final = ui.echart(charts._base("")).classes("w-full")
            with card(
                "Final evaluation · fairness",
                "Longest red time endured by an approach with waiting vehicles.",
            ):
                self.c_starve = ui.echart(charts._base("")).classes("w-full")
        self.empty_note = ui.label().classes("lab-help")

    def refresh_runs(self) -> None:
        rows = []
        for path in list_runs(self.session.root):
            try:
                overview = run_overview(load_run(path))
            except Exception:
                continue
            rows.append(
                {k: (round(v, 2) if isinstance(v, float) else v) for k, v in overview.items()}
            )
        self.table.rows = rows
        self.table.update()
        self.empty_note.text = (
            ""
            if rows
            else (
                "No saved runs yet. Train an agent, evaluate it and save it in the Experiment Lab "
                "(or run `uv run python train.py`)."
            )
        )
        self.refresh_charts()

    def selected_runs(self):
        names = [r["run"] for r in self.table.selected][:MAX_RUNS]
        return [load_run(self.session.root / n) for n in names]

    def refresh_charts(self) -> None:
        runs = self.selected_runs()
        all_names = [r["run"] for r in self.table.rows]
        colors = {r.name: SERIES[all_names.index(r.name) % len(SERIES)] for r in runs}
        curves = {}
        evals = {}
        for r in runs:
            if not r.episodes.empty:
                xs = (r.episodes["episode"] + 1).tolist()
                curves[r.name] = (xs, charts.moving_average(r.episodes["total_reward"].tolist()))
            if not r.evals.empty:
                evals[r.name] = (r.evals["episode"].tolist(), r.evals["mean_wait"].tolist())
        set_echart(self.c_reward, charts.overlay_chart(curves, "Reward (avg 20)", colors))
        set_echart(self.c_eval, charts.overlay_chart(evals, "Mean wait (s)", colors, markers=True))
        final_wait, final_starve = {}, {}
        for r in runs:
            summary = comparison_summary(r.comparison)
            if summary.empty:
                continue
            for controller in summary.index:
                final_wait.setdefault(controller, {})[r.name] = summary.loc[controller, "mean_wait"]
                final_starve.setdefault(controller, {})[r.name] = summary.loc[
                    controller, "starvation"
                ]
        set_echart(self.c_final, _runs_bars(final_wait, "Seconds"))
        set_echart(self.c_starve, _runs_bars(final_starve, "Seconds"))

    def load_into_session(self) -> None:
        runs = self.selected_runs()
        if len(runs) != 1:
            ui.notify("Select exactly one run to load.", type="warning")
            return
        run = runs[0]
        s = self.session
        s.apply_config(run.config)
        s.agent.load_snapshot(run.load_agent().snapshot())
        s.history = [
            dict(row) | {"source": "saved"} for row in run.episodes.to_dict(orient="records")
        ]
        s.evals = run.evals.to_dict(orient="records")
        s.comparison_rows = run.comparison.to_dict(orient="records") or None
        s.agent_version += 1
        s.history_version += 1
        s.live.reset_episode()
        self.ctx.on_config_applied()
        ui.notify(f"Loaded {run.name}: watch it in the Live Lab (greedy mode).", type="positive")


def _runs_bars(values: dict[str, dict[str, float]], y_name: str) -> dict:
    """x = run, one bar series per controller."""
    run_names = sorted({name for per in values.values() for name in per})
    opt = charts._base(y_name, x_name="")
    opt["xAxis"] = {
        "type": "category",
        "data": [n[16:] or n for n in run_names],
        "axisLabel": {"color": "#9c9c9c", "interval": 0, "rotate": 12},
    }
    opt["yAxis"] |= {"scale": False, "min": 0}
    opt["tooltip"] = {"trigger": "axis", "axisPointer": {"type": "shadow"}}
    for i, (controller, per) in enumerate(values.items()):
        opt["series"].append(
            {
                "name": controller,
                "type": "bar",
                "barMaxWidth": 30,
                "data": [None if n not in per else round(float(per[n]), 2) for n in run_names],
                "itemStyle": {
                    "color": CONTROLLER_COLORS.get(controller, SERIES[i]),
                    "borderRadius": [4, 4, 0, 0],
                },
            }
        )
    return opt
