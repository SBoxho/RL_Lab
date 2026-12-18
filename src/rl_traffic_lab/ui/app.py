"""NiceGUI dashboard: page layout, per-session state and timers.

Run with ``uv run python main.py`` or ``uv run rl-traffic ui``.

Every browser tab gets its own :class:`LabSession` (created inside the page
function), so sessions never share an agent, a training job or a history.
"""

from __future__ import annotations

from nicegui import ui

from rl_traffic_lab.ui.compare_panel import ComparePanel
from rl_traffic_lab.ui.lab_panel import LabPanel
from rl_traffic_lab.ui.live_panel import FRAME_INTERVAL, LivePanel
from rl_traffic_lab.ui.policy_panel import PolicyPanel
from rl_traffic_lab.ui.session import LabSession
from rl_traffic_lab.ui.theme import CSS, KEEP_COLOR, PAGE, SURFACE, SWITCH_COLOR
from rl_traffic_lab.ui.training_panel import TrainingPanel

POLL_INTERVAL = 0.25


class PageContext:
    """Holds the session and the panels of one page so they can refresh each other."""

    def __init__(self, session: LabSession) -> None:
        self.session = session
        self.live: LivePanel
        self.training: TrainingPanel
        self.policy: PolicyPanel
        self.lab: LabPanel
        self.compare: ComparePanel

    def refresh_all(self) -> None:
        self.training.refresh(force=True)
        self.policy.refresh(force=True)
        self.live.refresh_side()
        self.refresh_header()

    def on_config_applied(self) -> None:
        self.live.sync_mode()
        self.lab.sync_from_session()
        self.lab.refresh_results()
        self.refresh_all()

    def on_live_episode_end(self) -> None:
        self.training.refresh()
        self.lab.refresh_results()

    def refresh_header(self) -> None:
        s = self.session
        cfg = s.config
        self.header_badge.text = (
            "training"
            if s.training
            else ("learning live" if s.live.mode.value == "learn" else "idle")
        )
        self.header_badge.props(f"color={'accent' if s.training else 'primary'}")
        self.header_info.text = (
            f"{cfg.name} · {cfg.traffic.scenario.value.replace('_', ' ')} traffic · reward "
            f"{cfg.reward.kind.value} · {s.agent.episodes_trained} episodes trained · "
            f"ε = {s.agent.epsilon:.2f}"
        )


def build_page() -> None:
    ui.add_css(CSS)
    ui.dark_mode(True)
    ui.colors(primary=KEEP_COLOR, accent=SWITCH_COLOR, dark=SURFACE, dark_page=PAGE)
    ui.query("body").style(f"background:{PAGE}")

    session = LabSession()
    ctx = PageContext(session)
    ui.context.client.on_delete(session.close)

    with (
        ui.header()
        .classes("items-center px-6 py-3 gap-4")
        .style(f"background:{SURFACE};border-bottom:1px solid rgba(255,255,255,0.08)")
    ):
        ui.label("🚦").classes("text-2xl")
        with ui.column().classes("gap-0"):
            ui.label("RL Traffic Lab").classes("text-lg font-semibold")
            ui.label("Watch a tabular Q-learning agent learn to run a traffic light").classes(
                "lab-help"
            )
        ui.space()
        with ui.row().classes("items-center gap-3 no-wrap"):
            ctx.header_info = ui.label().classes("lab-muted text-sm")
            ctx.header_badge = ui.badge("idle").classes("text-sm px-3 py-1")

    with ui.column().classes("w-full px-6 pb-8 gap-4"):
        with (
            ui.tabs()
            .classes("w-full")
            .props("align=left dense no-caps active-color=primary indicator-color=primary") as tabs
        ):
            ui.tab("live", label="Live Lab", icon="traffic")
            ui.tab("training", label="Training", icon="show_chart")
            ui.tab("policy", label="Policy & decisions", icon="grid_view")
            ui.tab("lab", label="Experiment Lab", icon="science")
            ui.tab("compare", label="Compare runs", icon="compare_arrows")
        with ui.tab_panels(tabs, value="live").classes("w-full").props("animated=false"):
            with ui.tab_panel("live").classes("p-0"):
                ctx.live = LivePanel(ctx)
            with ui.tab_panel("training").classes("p-0"):
                ctx.training = TrainingPanel(ctx)
            with ui.tab_panel("policy").classes("p-0"):
                ctx.policy = PolicyPanel(ctx)
            with ui.tab_panel("lab").classes("p-0"):
                ctx.compare = None  # type: ignore[assignment]  # set below; lab refers to it
                ctx.lab = LabPanel(ctx)
            with ui.tab_panel("compare").classes("p-0"):
                ctx.compare = ComparePanel(ctx)
    ctx.refresh_header()

    def poll() -> None:
        ctx.training.on_poll()
        if tabs.value == "policy":
            ctx.policy.refresh()
        ctx.refresh_header()

    ui.timer(FRAME_INTERVAL, ctx.live.on_timer)
    ui.timer(POLL_INTERVAL, poll)


@ui.page("/", title="RL Traffic Lab")
def index() -> None:
    build_page()


def run(port: int = 8080, show: bool = True) -> None:
    ui.run(
        title="RL Traffic Lab",
        favicon="🚦",
        dark=True,
        port=port,
        show=show,
        reload=False,
        reconnect_timeout=10.0,
        message_history_length=50,
        show_welcome_message=True,
    )
