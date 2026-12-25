"""NiceGUI dashboard: page layout, per-session state and timers.

Run with ``uv run python main.py`` or ``uv run rl-traffic ui``.

Every browser tab gets its own :class:`LabSession`, so sessions never share an agent, a
training job or a history. A tab keeps its session when the page reloads (see store.py).
"""

from __future__ import annotations

from collections.abc import Callable

from nicegui import app, ui

from rl_traffic_lab.config import Sight
from rl_traffic_lab.ui.compare_panel import ComparePanel
from rl_traffic_lab.ui.duel_panel import DuelPanel
from rl_traffic_lab.ui.game_panel import GamePanel
from rl_traffic_lab.ui.lab_panel import LabPanel
from rl_traffic_lab.ui.live_panel import FRAME_INTERVAL, LivePanel
from rl_traffic_lab.ui.policy_panel import PolicyPanel
from rl_traffic_lab.ui.replay_panel import ReplayPanel
from rl_traffic_lab.ui.session import LabSession
from rl_traffic_lab.ui.store import SessionStore
from rl_traffic_lab.ui.theme import CSS, KEEP_COLOR, PAGE, SURFACE, SWITCH_COLOR
from rl_traffic_lab.ui.tournament_panel import TournamentPanel
from rl_traffic_lab.ui.training_panel import TrainingPanel

POLL_INTERVAL = 0.25
DEFAULT_HOST = "127.0.0.1"  # this computer only; use 0.0.0.0 to share on the network

SESSIONS = SessionStore()


class PageContext:
    """Holds the session and the panels of one page so they can refresh each other."""

    def __init__(self, session: LabSession) -> None:
        self.session = session
        self.live: LivePanel
        self.duel: DuelPanel
        self.tournament: TournamentPanel
        self.game: GamePanel
        self.training: TrainingPanel
        self.replay: ReplayPanel
        self.policy: PolicyPanel
        self.lab: LabPanel
        self.compare: ComparePanel

    def refresh_all(self) -> None:
        self.training.refresh(force=True)
        self.policy.refresh(force=True)
        self.lab.refresh_results()
        self.live.refresh_side()
        self.duel.sync()
        self.tournament.sync()
        self.game.sync()
        self.replay.sync()
        self.refresh_header()

    def on_config_applied(self) -> None:
        self.live.sync_mode()
        self.lab.sync_from_session()
        self.policy.sync_bins()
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
            f"{cfg.reward.kind.value} · "
            + ("sees all cars · " if cfg.agent.sees is Sight.ALL_CARS else "")
            + f"{s.agent.episodes_trained} episodes trained · "
            f"ε = {s.agent.epsilon:.2f}"
        )


def build_page(
    session: LabSession | None = None, is_current: Callable[[], bool] = lambda: True
) -> None:
    """Build the dashboard around ``session`` (a new one by default).

    ``is_current`` turns False once another page has taken the session over.
    """
    ui.add_css(CSS)
    ui.dark_mode(True)
    ui.colors(primary=KEEP_COLOR, accent=SWITCH_COLOR, dark=SURFACE, dark_page=PAGE)
    ui.query("body").style(f"background:{PAGE}")

    if session is None:
        session = LabSession()
        ui.context.client.on_delete(session.close)
    ctx = PageContext(session)

    with (
        ui.header()
        .classes("items-center px-4 sm:px-6 py-3 gap-4")
        .style(f"background:{SURFACE};border-bottom:1px solid rgba(255,255,255,0.08)")
    ):
        ui.label("🚦").classes("text-2xl")
        with ui.column().classes("gap-0"):
            ui.label("RL Traffic Lab").classes("text-lg font-semibold")
            ui.label("Watch a tabular Q-learning agent learn to run a traffic light").classes(
                "lab-help"
            )
        ui.space()
        with ui.row().classes("items-center gap-3 sm:flex-nowrap"):
            ctx.header_info = ui.label().classes("lab-muted text-sm")
            ctx.header_badge = ui.badge("idle").classes("text-sm px-3 py-1")

    with ui.column().classes("w-full px-3 sm:px-6 pb-8 gap-4"):
        with (
            ui.tabs()
            .classes("w-full")
            .props("align=left dense no-caps active-color=primary indicator-color=primary") as tabs
        ):
            ui.tab("live", label="Live Lab", icon="traffic")
            ui.tab("duel", label="Side by side", icon="splitscreen")
            ui.tab("tournament", label="Tournament", icon="emoji_events")
            ui.tab("game", label="You vs. agent", icon="sports_esports")
            ui.tab("training", label="Training", icon="show_chart")
            ui.tab("replay", label="Learning replay", icon="history")
            ui.tab("policy", label="Policy & decisions", icon="grid_view")
            ui.tab("lab", label="Experiment Lab", icon="science")
            ui.tab("compare", label="Compare runs", icon="compare_arrows")
        with ui.tab_panels(tabs, value="live", animated=False).classes("w-full"):
            with ui.tab_panel("live").classes("p-0"):
                ctx.live = LivePanel(ctx)
            with ui.tab_panel("duel").classes("p-0"):
                ctx.duel = DuelPanel(ctx)
            with ui.tab_panel("tournament").classes("p-0"):
                ctx.tournament = TournamentPanel(ctx)
            with ui.tab_panel("game").classes("p-0"):
                ctx.game = GamePanel(ctx)
            with ui.tab_panel("training").classes("p-0"):
                ctx.training = TrainingPanel(ctx)
            with ui.tab_panel("replay").classes("p-0"):
                ctx.replay = ReplayPanel(ctx)
            with ui.tab_panel("policy").classes("p-0"):
                ctx.policy = PolicyPanel(ctx)
            with ui.tab_panel("lab").classes("p-0"):
                ctx.compare = None  # type: ignore[assignment]  # set below; lab refers to it
                ctx.lab = LabPanel(ctx)
            with ui.tab_panel("compare").classes("p-0"):
                ctx.compare = ComparePanel(ctx)
    ctx.refresh_header()

    def animate() -> None:
        if is_current():
            ctx.live.on_timer()
            if tabs.value == "duel":  # paused while nobody is looking
                ctx.duel.on_timer()
            elif tabs.value == "tournament":
                ctx.tournament.on_timer()
            elif tabs.value == "game":
                ctx.game.on_timer()
            elif tabs.value == "replay":
                ctx.replay.on_timer()

    def poll() -> None:
        if not is_current():
            return
        ctx.training.on_poll()
        if tabs.value == "policy":
            ctx.policy.refresh()
        elif tabs.value == "duel":
            ctx.duel.sync()
        elif tabs.value == "tournament":
            ctx.tournament.sync()
        elif tabs.value == "game":
            ctx.game.sync()
        elif tabs.value == "replay":
            ctx.replay.sync()
        ctx.lab.refresh_if_stale()
        ctx.refresh_header()

    def on_tab(e) -> None:
        ctx.game.pause()  # nobody can play a game that is out of sight
        if e.value == "duel":
            ctx.duel.on_show()
        elif e.value == "tournament":
            ctx.tournament.on_show()
        elif e.value == "game":
            ctx.game.on_show()
        elif e.value == "replay":
            ctx.replay.on_show()

    tabs.on_value_change(on_tab)
    ui.timer(FRAME_INTERVAL, animate)
    ui.timer(POLL_INTERVAL, poll)


@ui.page("/", title="RL Traffic Lab")
async def index() -> None:
    client = ui.context.client
    await client.connected()  # the tab id is only known once the browser has connected
    tab, page = client.tab_id or client.id, client.id
    session = SESSIONS.attach(tab, page, LabSession)
    client.on_delete(lambda: SESSIONS.release(tab, page))
    build_page(session, lambda: SESSIONS.owns(tab, page))


def run(port: int = 8080, show: bool = True, host: str = DEFAULT_HOST) -> None:
    app.timer(60.0, SESSIONS.sweep)
    app.on_shutdown(SESSIONS.close_all)
    ui.run(
        host=host,
        title="RL Traffic Lab",
        favicon="🚦",
        dark=True,
        port=port,
        show=show,
        reload=False,
        reconnect_timeout=10.0,
        # Frames arrive at 10 Hz: keep enough of them to cover a drop of reconnect_timeout.
        message_history_length=2000,
        show_welcome_message=True,
    )
