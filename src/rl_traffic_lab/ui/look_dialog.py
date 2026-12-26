"""The "Make it yours" window: your agent's name and colour, the theme, and what is remembered."""

from __future__ import annotations

from typing import TYPE_CHECKING

from nicegui import ui

from rl_traffic_lab.ui.settings import DEFAULT_AGENT_NAME, MAX_NAME, clean_name
from rl_traffic_lab.ui.theme import COLOR_NAMES, SERIES, css

if TYPE_CHECKING:
    from rl_traffic_lab.ui.app import PageContext


class LookDialog:
    def __init__(self, ctx: PageContext) -> None:
        self.ctx = ctx
        self.settings = ctx.session.settings
        self._build()
        self.sync()

    def _build(self) -> None:
        with (
            ui.dialog() as self.dialog,
            ui.card().classes("lab-card p-5 gap-3").style("width:min(460px, 94vw)"),
        ):
            ui.label("Make it yours").classes("text-lg font-semibold")
            self.name = (
                ui.input(
                    "Your agent's name",
                    placeholder=DEFAULT_AGENT_NAME,
                    validation=name_error,
                )
                .props(f"maxlength={MAX_NAME} counter outlined dense")
                .classes("w-full")
                .on("blur", self._on_name)
                .on("keydown.enter", self._on_name)
            )
            ui.label("Your agent's colour").classes("lab-section-title")
            with ui.row().classes("gap-2"):
                self.swatches: list[ui.button] = []
                for slot, (color, label) in enumerate(zip(SERIES, COLOR_NAMES, strict=True)):
                    button = (
                        ui.button(on_click=lambda slot=slot: self._on_color(slot), color=None)
                        .props(f'round unelevated size=sm aria-label="{label}"')
                        .style(f"background:{css(color)};color:#fff")
                        .tooltip(label)
                    )
                    self.swatches.append(button)
            ui.label(
                "Charts and races use it wherever your agent takes part. If another controller has "
                "this colour, the two swap. Saved runs keep the name and colour they were saved "
                "with."
            ).classes("lab-help")
            ui.separator()
            self.light = ui.switch("Light theme", on_change=lambda e: self.ctx.set_light(e.value))
            ui.separator()
            ui.label("What is remembered").classes("lab-section-title")
            ui.label(
                "These choices, the applied experiment settings, your traffic drawing, the speeds, "
                "whether you see advanced settings, whether you know the tour, and your games. "
                "They stay in this browser and are there on your next visit. A trained agent is "
                "not: save it in the Experiment Lab."
            ).classes("lab-help")
            with ui.row().classes("w-full justify-between items-center"):
                ui.button("Forget all of it", icon="delete", on_click=self._ask).props(
                    "flat no-caps color=negative"
                )
                ui.button("Done", on_click=self.dialog.close).props("unelevated no-caps")
        with (
            ui.dialog() as self.question,
            ui.card().classes("lab-card p-5 gap-3").style("width:min(420px, 94vw)"),
        ):
            ui.label("Forget everything?").classes("text-lg font-semibold")
            self.question_text = ui.label().classes("lab-help")
            with ui.row().classes("w-full justify-end"):
                ui.button("Cancel", on_click=self.question.close).props("flat no-caps")
                ui.button("Forget", on_click=self.forget).props("unelevated no-caps color=negative")

    def open(self) -> None:
        self.sync()
        self.dialog.open()

    def sync(self) -> None:
        self.name.value = self.settings.agent_name
        self.light.value = self.settings.light
        chosen = self.settings.agent_color or 0
        for slot, button in enumerate(self.swatches):
            if slot == chosen:
                button.props("icon=check")
            else:
                button.props(remove="icon")
            button.props(f"aria-pressed={'true' if slot == chosen else 'false'}")

    def _on_name(self) -> None:
        try:
            name = clean_name(self.name.value)
        except ValueError:
            return  # the field says what is wrong
        self.name.value = name
        if name != self.settings.agent_name:
            self.ctx.remember(agent_name=name)
            self.ctx.restyle()

    def _on_color(self, slot: int) -> None:
        self.ctx.remember(agent_color=slot)
        self.sync_colors()
        self.ctx.restyle()

    def sync_colors(self) -> None:
        name = self.name.value  # may not be stored yet
        self.sync()
        self.name.value = name

    def _ask(self) -> None:
        games = len(self.settings.games)
        self.question_text.text = (
            f"This deletes your {games} listed game{'' if games == 1 else 's'} and all choices "
            "that this browser remembers. It cannot be undone. Your current agent, the settings "
            "it is running with and saved runs stay."
        )
        self.question.open()

    def forget(self) -> None:
        self.question.close()
        self.ctx.forget()
        self.sync()
        ui.notify("Forgotten. Your next visit starts with the defaults.", type="positive")


def name_error(text: str) -> str | None:
    try:
        clean_name(text)
    except ValueError as err:
        return str(err)
    return None
