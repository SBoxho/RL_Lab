"""You against the agent: run the lights yourself, on the same cars (see game.py)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from nicegui import ui

from rl_traffic_lab.config import Sight, SimConfig
from rl_traffic_lab.game import Agreement, Game, GameResult
from rl_traffic_lab.ui import charts
from rl_traffic_lab.ui.components import card, color_dot, kpi, set_echart
from rl_traffic_lab.ui.contenders import (
    AGENT,
    UNTRAINED,
    Contender,
    contender_options,
    make_contender,
    relabel,
)
from rl_traffic_lab.ui.intersection_view import IntersectionView
from rl_traffic_lab.ui.live_panel import FRAME_INTERVAL
from rl_traffic_lab.ui.settings import DEFAULT_AGENT_NAME
from rl_traffic_lab.ui.theme import css, side_colors

if TYPE_CHECKING:
    from rl_traffic_lab.ui.app import PageContext

CHART_EVERY = 5  # redraw the chart on every n-th frame (2 Hz)
ROOM_PX = 420  # everything in the window but the junctions, so that the buttons stay in sight
GAME_SPEEDS = {1: "1×", 2: "2×", 4: "4×", 8: "8×"}
WHOLE = 0
LENGTHS = {120: "2 min", 300: "5 min", WHOLE: "Whole episode"}

KEY_EVENT = "lab_game_key"
# The keys of each light, by the number of lights: key code -> site.
KEYS = {1: {"Space": 0}, 2: {"ArrowLeft": 0, "ArrowRight": 1}}
KEY_NAMES = {"Space": "Space", "ArrowLeft": "←", "ArrowRight": "→"}

# Listens before the page does, so that Space neither scrolls nor presses the focused button.
# Only while a game is running: otherwise all keys keep their normal meaning.
KEY_LISTENER = f"""
if (!window.labGameKeys) {{
  window.labGameKeys = true;
  const listen = (evt) => {{
    const game = document.querySelector("[data-game-keys]");
    if (!game || !game.dataset.gameKeys.split(" ").includes(evt.code)) return;
    if (evt.ctrlKey || evt.altKey || evt.metaKey) return;
    const focus = document.activeElement;
    if (focus && (["INPUT", "SELECT", "TEXTAREA"].includes(focus.tagName))) return;
    evt.preventDefault();
    evt.stopPropagation();
    if (evt.type === "keydown" && !evt.repeat) emitEvent("{KEY_EVENT}", evt.code);
  }};
  window.addEventListener("keydown", listen, true);
  window.addEventListener("keyup", listen, true);
}}
"""


# Shows everything a player needs, from the score to the buttons, right below the page header.
# On a phone that is too much for one screen: then the buttons win.
SHOW_ARENA = """
const arena = document.querySelector(".lab-arena");
const buttons = document.querySelector(".lab-game-buttons");
const header = document.querySelector("header");
if (arena && buttons) {
  const top = arena.getBoundingClientRect().top - (header?.offsetHeight ?? 0) - 8;
  const bottom = buttons.getBoundingClientRect().bottom - window.innerHeight + 8;
  window.scrollBy({ top: Math.max(top, bottom), behavior: "smooth" });
}
"""


class GamePanel:
    def __init__(self, ctx: PageContext) -> None:
        self.ctx = ctx
        self.session = ctx.session
        self.playing = False
        settings = self.session.settings
        self.speed = settings.game_speed if settings.game_speed in GAME_SPEEDS else 4
        self.length = settings.game_length if settings.game_length in LENGTHS else 300
        self.traffic = 0
        self.key = settings.game_opponent  # a saved run may be gone since the last visit
        if self.key not in contender_options(self.session):
            self.key = AGENT
        self._acc = 0.0
        self._frames = 0
        self._hidden = settings.game_hidden  # the opponent's side, while the game is running
        self._seen_decisions: list[list[int]] = [[], []]
        self._build()
        self.reset()
        self.refresh_games()
        ui.on(KEY_EVENT, lambda e: self.on_key(e.args))
        ui.run_javascript(KEY_LISTENER)

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        sim = self.session.config.sim
        options = contender_options(self.session)
        with card("You run the lights"):
            self.rules = ui.label().classes("lab-help")
            with ui.row().classes("items-center gap-3 w-full"):
                self.select = (
                    ui.select(
                        options,
                        label="Your opponent",
                        value=self.key,
                        on_change=lambda e: self._on_select(e.value),
                    )
                    .props("dense outlined options-dense")
                    .classes("w-56")
                )
                with ui.row().classes("items-center gap-2"):
                    ui.label("Speed").classes("lab-muted")
                    ui.toggle(
                        GAME_SPEEDS,
                        value=self.speed,
                        on_change=lambda e: self._on_speed(e.value),
                    ).props("dense unelevated toggle-color=primary")
                with ui.row().classes("items-center gap-2"):
                    ui.label("Length").classes("lab-muted")
                    self.length_toggle = ui.toggle(
                        LENGTHS, value=self.length, on_change=lambda e: self._on_length(e.value)
                    ).props("dense unelevated no-caps toggle-color=primary")
                ui.switch(
                    "Hide the opponent until the end", value=self._hidden, on_change=self._on_hide
                )
        with card().classes("lab-arena mt-4 p-3").props("data-tour=game"):
            with ui.row().classes("items-center gap-x-4 gap-y-1 w-full"):
                self.play_btn = ui.button(
                    "Start", icon="play_arrow", on_click=self.toggle_play
                ).props("unelevated no-caps")
                self.score = kpi("Your score")
                with ui.column().classes("gap-0 min-w-0").style("flex:1 1 260px"):
                    self.verdict = ui.label().classes("text-base font-medium")
                    self.hint = ui.label().classes("lab-help")
                ui.button("Same cars again", icon="replay", on_click=self.reset).props(
                    "flat no-caps"
                ).tooltip("Start over and do better this time")
                ui.button("Other cars", icon="shuffle", on_click=self.next_traffic).props(
                    "flat no-caps"
                ).tooltip("Start over with another set of cars")
            self.progress = ui.linear_progress(value=0, show_value=False).props(
                "rounded color=primary track-color=track"
            )
        with ui.element("div").classes("lab-grid lab-grid-half mt-4"):
            self.colors = side_colors()
            self.dots: list[ui.element] = []
            self.names: list[ui.label] = []
            self.views: list[IntersectionView] = []
            self.kpis: list[dict[str, ui.label]] = []
            self.areas: list[ui.element] = []
            for i in range(2):
                with card().classes("p-3 min-w-0"):
                    with ui.row().classes("items-center gap-2 w-full no-wrap"):
                        self.dots.append(color_dot(self.colors[i]))
                        self.names.append(ui.label().classes("text-sm truncate"))
                    if i == 1:
                        self.cover = ui.label(
                            "Hidden until the game is over, so that you decide by yourself."
                        ).classes("lab-help")
                    with ui.element("div").classes("w-full") as area:
                        self.views.append(IntersectionView(sim, ROOM_PX))
                        if i == 0:
                            self.controls = ui.row().classes(
                                "lab-game-buttons w-full gap-2 mt-2 no-wrap"
                            )
                        else:  # as high as the buttons, so that both sides line up
                            self.note = ui.label().classes("lab-help mt-2 truncate")
                            self.note.style("height:36px;line-height:36px")
                        with ui.element("div").classes("lab-kpis mt-1"):
                            self.kpis.append(
                                {
                                    "waiting": kpi("Waiting now"),
                                    "mean": kpi("Mean wait"),
                                    "longest": kpi("Longest wait"),
                                    "total": kpi("Total wait"),
                                }
                            )
                    self.areas.append(area)
            with card(
                "Waiting time so far, all cars together",
                "Every waiting car adds one second per second. The lower line is ahead.",
            ):
                self.chart = ui.echart(charts._base("")).classes("w-full")
            with card(
                "Your games",
                "100 points mean exactly as good as your opponent. With 200, your cars waited half "
                "as long. The newest eight are listed, also those from earlier visits.",
            ):
                columns = [
                    ("score", "Score", "right"),
                    ("opponent", "Opponent", "left"),
                    ("cars", "Cars", "left"),
                    ("length", "Length", "right"),
                    ("yours", "Your mean wait", "right"),
                    ("theirs", "Its mean wait", "right"),
                    ("place", "Junction", "left"),
                ]
                self.table = (
                    ui.table(
                        columns=[
                            {"name": key, "field": key, "label": label, "align": align}
                            for key, label, align in columns
                        ],
                        rows=[],
                        row_key="id",
                        pagination=8,
                    )
                    .props("dense flat hide-pagination wrap-cells")
                    .classes("w-full")
                )

    def _build_controls(self) -> None:
        """One big button for each light of the junction, also for touch screens."""
        sites = self.session.config.sim.layout.sites
        self.keys = KEYS.get(len(sites), {})
        names = {site: KEY_NAMES[code] for code, site in self.keys.items()}
        self.buttons: list[ui.button] = []
        self.controls.clear()
        with self.controls:
            for site, name in enumerate(sites):
                key = names.get(site)
                with ui.column().classes("grow gap-0 min-w-0"):
                    self.buttons.append(
                        ui.button(on_click=lambda site=site: self.press(site))
                        .props("unelevated no-caps")
                        .classes("w-full")
                    )
                self.buttons[-1].tooltip(
                    f"Switch the {name + ' ' if name else ''}light"
                    + (f" (key: {key})" if key else "")
                )

    # ------------------------------------------------------------------ controls
    def toggle_play(self) -> None:
        if not self.playing and self.game.done:
            self.reset()
        self._set_playing(not self.playing)
        if self.playing:
            ui.run_javascript(SHOW_ARENA)

    def pause(self) -> None:
        if self.playing:
            self._set_playing(False)

    def _set_playing(self, playing: bool) -> None:
        self.playing = playing
        self._acc = 0.0
        self.play_btn.props(f"icon={'pause' if playing else 'play_arrow'}")
        self.play_btn.text = (
            "Pause"
            if playing
            else ("Continue" if self.game.time > 0 and not self.game.done else "Start")
        )
        # The browser only sends us keys while this is set.
        if playing:
            self.controls.props(f'data-game-keys="{" ".join(self.keys)}"')
        else:
            self.controls.props(remove="data-game-keys")
        self._refresh_controls()
        self._refresh_cover()
        self._refresh_hint()

    def on_key(self, code: str) -> None:
        if code in self.keys:
            self.press(self.keys[code])

    def press(self, site: int) -> None:
        """Ask for a switch at this light, or change your mind. Only while the time runs."""
        if self.playing and not self.game.done:
            self.game.player.toggle(site)
            self._refresh_controls()

    def next_traffic(self) -> None:
        self.traffic += 1
        self.reset()

    def _on_select(self, key: str) -> None:
        if key != self.key:
            self.key = key
            self.ctx.remember(game_opponent=key)
            self.reset()

    def _on_speed(self, speed: int) -> None:
        self.speed = speed
        self.ctx.remember(game_speed=speed)

    def _on_length(self, length: int) -> None:
        self.length = length
        self.ctx.remember(game_length=length)
        self.reset()

    def _on_hide(self, e) -> None:
        self._hidden = bool(e.value)
        self.ctx.remember(game_hidden=self._hidden)
        self._refresh_cover()
        self.refresh_chart()

    # ------------------------------------------------------------------ the game
    def reset(self) -> None:
        """Back to t = 0, with a fresh copy of the opponent."""
        try:
            self.contender: Contender = make_contender(self.session, self.key)
        except ValueError as err:
            ui.notify(str(err), type="negative")
            self.key = AGENT
            self.contender = make_contender(self.session, AGENT)
            self.select.set_value(AGENT)
        self._agent = self.session.agent
        self._agent_episodes = self._agent.episodes_trained
        # Another copy, because asking the opponent itself for advice would change its choices.
        self._advisor = make_contender(self.session, self.key).controller
        cfg = self.session.config
        self.game = Game(cfg, self.contender.controller, self.traffic, self.length)
        self.agreement: Agreement | None = None
        self._seen_decisions = [list(side.decisions) for side in self.game.sides]
        self.names[0].text = "You"
        self._refresh_look()
        self.note.text = self.contender.note
        self.rules.text = rules_text(cfg.sim, self.contender)
        self._build_controls()
        self._set_playing(False)
        self.show(reset=True)
        self.refresh_chart()

    def restyle(self) -> None:
        """Your agent has another name or colour. The game goes on."""
        self.contender = relabel(self.session, self.contender)
        self._refresh_look()
        self._refresh_options()
        self.show(reset=True)
        self.refresh_chart()

    def _refresh_look(self) -> None:
        self.names[1].text = self.contender.label
        self.colors = side_colors((None, self.contender.color))
        for dot, color in zip(self.dots, self.colors, strict=True):
            dot.style(f"background:{css(color)}")

    def on_show(self) -> None:
        """The tab was opened: its canvases are new, and runs may have been saved meanwhile."""
        self._refresh_options()
        self.sync()
        self.show(reset=True)

    def _refresh_options(self) -> None:
        options = contender_options(self.session)
        options.setdefault(self.contender.key, self.contender.label)
        if options != self.select.options:
            self.select.set_options(options, value=self.key)

    def sync(self) -> None:
        """Follow the session's agent: a new one always, a better trained one before the start."""
        agent = self.session.agent
        if agent is not self._agent or (
            self.game.time == 0 and agent.episodes_trained != self._agent_episodes
        ):
            self.reset()

    def on_timer(self) -> None:
        if not self.playing:
            return
        self._acc += self.speed * FRAME_INTERVAL
        n = int(self._acc)
        if n == 0:
            return
        self._acc -= n
        ticks = sum(self.game.tick() for _ in range(n))
        self.show(sim_seconds=max(ticks, 1), duration_ms=1000.0 * max(ticks, 1) / self.speed)
        self._frames += 1
        if self.game.done:
            self._finish()
        elif self._frames % CHART_EVERY == 0:
            self.refresh_chart()

    def _finish(self) -> None:
        self.agreement = self.game.agreement(self._advisor)
        cfg = self.session.config
        label = self.contender.label
        if self.key == AGENT:
            label += f" ({self.contender.episodes} episodes)"
        scenario = cfg.traffic.scenario.value.replace("_", " ")
        place = f"{cfg.sim.layout.title}, {scenario} traffic"
        self.ctx.add_game(GameResult.of(self.game, label, place))
        self._set_playing(False)
        self.show(sim_seconds=1, duration_ms=250)
        self.refresh_chart()
        self.refresh_games()

    # ------------------------------------------------------------------ display
    def show(self, *, sim_seconds: int = 1, duration_ms: float = 250, reset: bool = False) -> None:
        game = self.game
        for i, (side, view) in enumerate(zip(game.sides, self.views, strict=True)):
            frame = side.env.snapshot()
            if reset:
                view.set_geometry(self.session.config.sim)
                view.clear(frame)
            else:
                events = [
                    {"site": k, "action": decision.action.name, "explored": False, "hold": 1.0}
                    for k, decision in enumerate(side.decision)
                    if decision is not None
                    and side.decisions[k] != self._seen_decisions[i][k]
                    and decision.action.name == "SWITCH"  # a KEEP is not worth a distraction
                ]
                view.push(frame, duration_ms, sim_seconds, events)
            self._seen_decisions[i] = list(side.decisions)
            m = side.env.episode_metrics()
            self.kpis[i]["waiting"].text = str(side.waiting[-1])
            self.kpis[i]["mean"].text = f"{m.mean_wait:.1f} s"
            self.kpis[i]["longest"].text = f"{m.max_wait:.0f} s"
            self.kpis[i]["total"].text = wait_text(side.waited[-1])
        self.progress.value = game.time / game.duration
        known = game.time > 0 and (game.done or not self._hidden)
        self.score.text = str(game.score) if known else "–"
        self.verdict.text = game_verdict(game, self.contender, hidden=not known)
        self._refresh_controls()
        self._refresh_hint()

    def _refresh_controls(self) -> None:
        sites = self.session.config.sim.layout.sites
        names = {site: KEY_NAMES[code] for code, site in self.keys.items()}
        for site, button in enumerate(self.buttons):
            waiting = site in self.game.player.requested
            what = f"{sites[site]}: " if sites[site] else ""
            key = f" [{names[site]}]" if site in names else ""
            button.text = what + button_text(waiting, self.game.seconds_to_chance(site)) + key
            button.props(f"color={'accent' if waiting else 'primary'}")
            button.set_enabled(self.playing)

    def _refresh_cover(self) -> None:
        hide = self._hidden and not self.game.done and (self.playing or self.game.time > 0)
        self.areas[1].set_visibility(not hide)
        self.cover.set_visibility(hide)

    def _refresh_hint(self) -> None:
        game = self.game
        if game.done:
            text = agreement_text(self.agreement, self.contender)
        elif self.contender.episodes == 0 and self.key != UNTRAINED:
            text = (
                f"{self.contender.label} has not been trained yet, so it switches at random. "
                "Train it in the Training tab for a real opponent."
            )
        else:
            text = f"Traffic #{game.traffic + 1} · t = {game.time} / {game.duration} s"
        self.hint.text = text

    def refresh_chart(self) -> None:
        shown = 1 if self._hidden and not self.game.done else 2
        sides = self.game.sides[:shown]
        set_echart(
            self.chart,
            charts.paired_chart(
                [side.waited for side in sides],
                ["You", self.contender.label][:shown],
                self.game.duration,
                "Minutes",
                colors=self.colors[:shown],
                scale=1 / 60,
                digits=1,
            ),
        )

    def refresh_games(self) -> None:
        games = list(enumerate(self.session.games))
        self.table.rows = [
            {
                "id": i,
                "score": game.score,
                "opponent": game.opponent,
                "cars": f"#{game.traffic + 1}",
                "length": f"{game.length} s",
                "yours": f"{game.your_wait:.1f} s",
                "theirs": f"{game.their_wait:.1f} s",
                "place": game.place,
            }
            for i, game in reversed(games)
        ]
        self.table.update()


# ---------------------------------------------------------------------- texts
def wait_text(car_seconds: int) -> str:
    return f"{car_seconds} s" if car_seconds < 60 else f"{car_seconds / 60:.1f} min"


def opponent_name(contender: Contender) -> str:
    """The opponent in the middle of a sentence."""
    usual = {DEFAULT_AGENT_NAME: "your agent", "Untrained agent": "the untrained agent"}
    return usual.get(contender.label, contender.label)


def rules_text(sim: SimConfig, contender: Contender) -> str:
    sight = {
        Sight.HALTED: " You see every car, your opponent only counts the halted ones.",
        Sight.ALL_CARS: "",
        None: " Your opponent ignores the traffic.",
    }[contender.controller.sees]
    on_foot = " Only the cars' waits count, not the pedestrians'." if sim.layout.crossings else ""
    return (
        "The same cars arrive on both sides. Keep the total waiting time low. You play by the "
        f"same rules as your opponent: a light stays green for at least {sim.min_green} s and can "
        f"then switch every {sim.decision_interval} s. Ask at any time, and it happens at the next "
        f"chance.{sight}{on_foot}"
    )


def button_text(waiting: bool, seconds: int | None) -> str:
    if waiting:
        when = "after this change" if seconds is None else (f"in {seconds} s" if seconds else "now")
        return f"Switching {when}"
    return "Light is changing" if seconds is None else "Switch"


def game_verdict(game: Game, contender: Contender, *, hidden: bool) -> str:
    """One sentence on who is ahead, or who has won."""
    name = opponent_name(contender)
    if game.time == 0:
        return f"Press Start to play against {name}."
    if hidden:
        return f"Your cars have waited {wait_text(game.you.waited[-1])} so far."
    you, opponent = (side.waited[-1] for side in game.sides)
    if not game.done:
        if you == opponent:
            return "Level so far."
        gap = f"by {wait_text(abs(you - opponent))} of waiting"
        return f"You are ahead {gap}." if you < opponent else f"You are behind {gap}."
    result = "A tie" if you == opponent else ("You win" if you < opponent else f"{name} wins")
    result = result[0].upper() + result[1:]
    return (
        f"{result}: your cars waited {wait_text(you)} in total, those of {name} "
        f"{wait_text(opponent)}."
    )


def agreement_text(agreement: Agreement | None, contender: Contender) -> str:
    if agreement is None or agreement.decisions == 0:
        return ""
    name = opponent_name(contender)
    return (
        f"In your place, {name} would have made the same choice in {agreement.same} of "
        f"{agreement.decisions} decisions. This is one game: the Tournament tab averages many."
    )
