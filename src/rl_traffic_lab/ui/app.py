"""NiceGUI dashboard: page layout, per-session state and timers.

Run with ``uv run python main.py`` or ``uv run rl-traffic ui``.

Every browser tab gets its own :class:`LabSession`, so sessions never share an agent, a
training job or a history. A tab keeps its session when the page reloads (see store.py).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from nicegui import Client, app, ui

from rl_traffic_lab.config import Sight
from rl_traffic_lab.game import GameResult
from rl_traffic_lab.ui.compare_panel import ComparePanel
from rl_traffic_lab.ui.components import color_dot, set_theme
from rl_traffic_lab.ui.duel_panel import DuelPanel
from rl_traffic_lab.ui.game_panel import GamePanel
from rl_traffic_lab.ui.lab_panel import LabPanel
from rl_traffic_lab.ui.live_panel import FRAME_INTERVAL, LivePanel
from rl_traffic_lab.ui.look_dialog import LookDialog
from rl_traffic_lab.ui.policy_panel import PolicyPanel
from rl_traffic_lab.ui.race_panel import RacePanel
from rl_traffic_lab.ui.replay_panel import ReplayPanel
from rl_traffic_lab.ui.session import LabSession
from rl_traffic_lab.ui.settings import (
    FORGET_JS,
    MAX_GAMES,
    READ_JS,
    Settings,
    add_game_js,
    parse_settings,
    remember_js,
)
from rl_traffic_lab.ui.store import SessionStore
from rl_traffic_lab.ui.theme import CSS, KEEP_COLOR, PAGE, SERIES, SURFACE, SWITCH_COLOR, css
from rl_traffic_lab.ui.tour import Tour
from rl_traffic_lab.ui.tournament_panel import TournamentPanel
from rl_traffic_lab.ui.training_panel import TrainingPanel

POLL_INTERVAL = 0.25
DEFAULT_HOST = "127.0.0.1"  # this computer only; use 0.0.0.0 to share on the network

SESSIONS = SessionStore()


class PageContext:
    """Holds the session and the panels of one page so they can refresh each other."""

    def __init__(self, session: LabSession) -> None:
        self.session = session
        self.client = ui.context.client
        self.live: LivePanel
        self.duel: DuelPanel
        self.tournament: TournamentPanel
        self.game: GamePanel
        self.training: TrainingPanel
        self.race: RacePanel
        self.replay: ReplayPanel
        self.policy: PolicyPanel
        self.lab: LabPanel
        self.compare: ComparePanel
        self.look: LookDialog
        self.tour: Tour
        self.tabs: ui.tabs
        self.dark_mode: ui.dark_mode

    # ------------------------------------------------------------------ what is remembered
    def remember(self, **changes: Any) -> None:
        """Change some settings, here and in the browser."""
        for key, value in changes.items():
            setattr(self.session.settings, key, value)
        self.client.run_javascript(remember_js(self.session.settings, changes))

    def add_game(self, game: GameResult) -> None:
        games = self.session.games
        games.append(game)
        del games[:-MAX_GAMES]
        self.client.run_javascript(add_game_js(self.session.settings))

    def forget(self) -> None:
        """Back to the defaults. The running experiment and its agent stay."""
        settings = self.session.settings
        for key, value in Settings():
            setattr(settings, key, value)
        self.client.run_javascript(FORGET_JS)
        self._show_theme()
        self.game.refresh_games()
        self.lab.sync_advanced()
        self.tour.sync()
        self.restyle()

    # ------------------------------------------------------------------ looks
    def set_light(self, light: bool) -> None:
        if light != self.session.settings.light:
            self.remember(light=light)
            self._show_theme()

    def _show_theme(self) -> None:
        light = self.session.settings.light
        self.dark_mode.value = not light
        set_theme(self.client, light)
        self.theme_btn.props(f"icon={'dark_mode' if light else 'light_mode'}")

    def restyle(self) -> None:
        """Your agent has another name or colour: show it everywhere."""
        settings = self.session.settings
        self.agent_name.text = settings.agent_label
        self.agent_dot.style(f"background:{css(SERIES[settings.agent_color or 0])}")
        self.duel.restyle()
        self.tournament.restyle()
        self.game.restyle()
        self.lab.refresh_results()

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
        self.race.sync()
        self.refresh_all()
        look = self.session.settings  # a loaded run brings its own name and colour
        self.remember(
            config=self.session.config, agent_name=look.agent_name, agent_color=look.agent_color
        )
        self.restyle()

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
    ui.colors(primary=KEEP_COLOR, accent=SWITCH_COLOR, dark=SURFACE, dark_page=PAGE)

    if session is None:
        session = LabSession()
        ui.context.client.on_delete(session.close)
    ctx = PageContext(session)
    light = session.settings.light
    ctx.dark_mode = ui.dark_mode(not light)
    set_theme(ctx.client, light)

    with ui.header().classes("lab-header items-center px-4 sm:px-6 py-3 gap-4 sm:flex-nowrap"):
        ui.label("🚦").classes("text-2xl")
        with ui.column().classes("gap-0"):
            ui.label("RL Traffic Lab").classes("text-lg font-semibold")
            ui.label("Watch a tabular Q-learning agent learn to run a traffic light").classes(
                "lab-help max-sm:hidden"
            )
        ui.space()
        with ui.row().classes("items-center gap-3 sm:flex-nowrap min-w-0"):
            ctx.header_info = ui.label().classes("lab-muted text-sm text-right max-sm:hidden")
            ctx.header_badge = ui.badge("idle").classes("text-sm px-3 py-1")
        with ui.row().classes("items-center gap-1 no-wrap shrink-0"):
            with (
                ui.button(on_click=lambda: ctx.look.open(), color=None)
                .props("flat no-caps dense no-wrap")
                .classes("px-2")
                .tooltip("Name, colour and theme")
            ):
                ctx.agent_dot = color_dot(SERIES[session.settings.agent_color or 0])
                ctx.agent_name = ui.label(session.settings.agent_label).classes("ml-2")
            ctx.theme_btn = (
                ui.button(
                    icon="dark_mode" if light else "light_mode",
                    on_click=lambda: ctx.set_light(not session.settings.light),
                    color=None,
                )
                .props('flat round dense aria-label="Switch between light and dark"')
                .tooltip("Switch between light and dark")
            )
            ui.button(icon="help_outline", on_click=lambda: ctx.tour.start(), color=None).props(
                'flat round dense aria-label="Take the guided tour" data-tour=help'
            ).tooltip("Take the guided tour")

    with ui.column().classes("w-full px-3 sm:px-6 pb-8 gap-4"):
        ctx.tour = Tour(ctx)
        with (
            ui.tabs()
            .classes("w-full")
            .props("align=left dense no-caps active-color=primary indicator-color=primary") as tabs
        ):
            ctx.tabs = tabs
            ui.tab("live", label="Live Lab", icon="traffic")
            ui.tab("duel", label="Side by side", icon="splitscreen")
            ui.tab("tournament", label="Tournament", icon="emoji_events")
            ui.tab("game", label="You vs. agent", icon="sports_esports")
            ui.tab("training", label="Training", icon="show_chart")
            ui.tab("race", label="Learning race", icon="flag")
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
            with ui.tab_panel("race").classes("p-0"):
                ctx.race = RacePanel(ctx)
            with ui.tab_panel("replay").classes("p-0"):
                ctx.replay = ReplayPanel(ctx)
            with ui.tab_panel("policy").classes("p-0"):
                ctx.policy = PolicyPanel(ctx)
            with ui.tab_panel("lab").classes("p-0"):
                ctx.compare = None  # type: ignore[assignment]  # set below; lab refers to it
                ctx.lab = LabPanel(ctx)
            with ui.tab_panel("compare").classes("p-0"):
                ctx.compare = ComparePanel(ctx)
    ctx.look = LookDialog(ctx)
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
        ctx.race.on_poll(visible=tabs.value == "race")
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
        elif e.value == "race":
            ctx.race.refresh()
        elif e.value == "replay":
            ctx.replay.on_show()

    tabs.on_value_change(on_tab)
    ui.timer(FRAME_INTERVAL, animate)
    ui.timer(POLL_INTERVAL, poll)


async def read_browser(client: Client) -> dict | None:
    """What the browser remembers. None if it keeps nothing or does not answer."""
    try:
        data = await client.run_javascript(READ_JS, timeout=5.0)
    except TimeoutError:
        return None
    return data if isinstance(data, dict) else None


@ui.page("/", title="RL Traffic Lab")
async def index() -> None:
    client = ui.context.client
    await client.connected()  # the tab id is only known once the browser has connected
    tab, page = client.tab_id or client.id, client.id
    data = await read_browser(client)
    settings = parse_settings(data)
    session = SESSIONS.attach(tab, page, lambda: LabSession(settings=settings))
    if data is not None:
        session.settings = settings  # after a reload: another tab may have changed them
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
