"""The guided tour: what it shows, the offer on a first visit, and the card with the text.

To add a step, add a line to STEPS and mark the element it is about with
``.props("data-tour=<target>")``. The browser side (see tour.js) finds and frames that element.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from nicegui import ui

if TYPE_CHECKING:
    from rl_traffic_lab.ui.app import PageContext


class Step(NamedTuple):
    tab: str  # the name of the tab to open
    title: str
    text: str  # one to three short sentences
    target: str  # the data-tour mark of the element to point at


STEPS = [
    Step(
        "live",
        "Live Lab: the junction",
        "Press Play below the junction to see your agent run the traffic lights. A new agent "
        "knows nothing, so at first it mostly guesses.",
        "junction",
    ),
    Step(
        "live",
        "Live Lab: a decision",
        "The agent can KEEP the lights as they are or SWITCH them. It has a number for each, and "
        "the higher one looks better to it. Learning means correcting these numbers.",
        "decision",
    ),
    Step(
        "training",
        "Training: practise fast",
        "Start training plays hundreds of rounds of traffic, called episodes, at full speed. The "
        "charts below show whether the cars wait less and less.",
        "training",
    ),
    Step(
        "race",
        "Learning race: who learns best?",
        "Choose a question above, then press Start race. Several agents with different settings "
        "learn at the same time, and you see whose cars wait less.",
        "race",
    ),
    Step(
        "game",
        "You vs. agent: play yourself",
        "Run the lights with your own hands. You and the agent get exactly the same cars, and "
        "whoever keeps them waiting less wins.",
        "game",
    ),
    Step(
        "lab",
        "Experiment Lab: try something else",
        "Load a preset, or choose another junction, other traffic or another reward below. "
        "Nothing changes until you press Apply. Then a new agent starts from zero.",
        "lab",
    ),
    Step(
        "live",
        "That was the tour",
        "The other tabs put controllers on the same cars, replay how the agent learned and "
        "compare saved runs. This button starts the tour again.",
        "help",
    ),
]


class TourCard(ui.element, component="tour.js"):
    """Frames the element marked with ``target`` and keeps its own content next to it."""

    def __init__(self) -> None:
        super().__init__()
        self._props["target"] = ""

    def point_at(self, target: str) -> None:
        """Move to another element, or disappear if ``target`` is empty."""
        self._props["target"] = target
        self.update()


class Tour:
    """Only opens tabs. It never trains, plays or changes the experiment."""

    def __init__(self, ctx: PageContext) -> None:
        self.ctx = ctx
        self.index: int | None = None  # the current step, None while there is no tour
        self._build()
        self.sync()

    def _build(self) -> None:
        with (
            ui.row()
            .classes("lab-card lab-tour-offer items-center gap-x-3 gap-y-1 px-4 py-2")
            .props('role=region aria-label="Guided tour"') as self.offer
        ):
            ui.label("New here? A short tour shows you the main parts.").classes("text-sm")
            with ui.row().classes("items-center gap-1"):
                ui.button("Show me around", icon="tour", on_click=self.start).props(
                    "flat dense no-caps"
                ).classes("px-2")
                ui.button("No, thanks", on_click=self.close, color=None).props(
                    "flat dense no-caps"
                ).classes("px-2")
        with TourCard().on("leave", self.close) as self.card:
            with ui.row().classes("items-center justify-between w-full no-wrap"):
                self.count = ui.label().classes("lab-kpi-label")
                ui.button(icon="close", on_click=self.close, color=None).props(
                    'flat round dense size=sm aria-label="Close the tour"'
                )
            with ui.column().classes("gap-1").props("aria-live=polite"):
                self.title = ui.label().classes("lab-section-title")
                self.text = ui.label().classes("text-sm")
            with ui.row().classes("items-center justify-end w-full gap-2 mt-3"):
                self.back_btn = ui.button("Back", on_click=lambda: self.move(-1)).props(
                    "flat dense no-caps"
                )
                self.back_btn.classes("px-3")
                self.next_btn = ui.button("Next", on_click=lambda: self.move(1)).props(
                    "unelevated dense no-caps data-tour-next"
                )
                self.next_btn.classes("px-4")

    def start(self) -> None:
        self._show(0)
        self._seen()

    def move(self, by: int) -> None:
        if self.index is None:
            return
        if self.index + by >= len(STEPS):
            self.close()
        else:
            self._show(max(0, self.index + by))

    def close(self) -> None:
        self.index = None
        self.card.point_at("")
        self._seen()

    def _seen(self) -> None:
        if not self.ctx.session.settings.tour_seen:
            self.ctx.remember(tour_seen=True)
        self.sync()

    def sync(self) -> None:
        """Offer the tour to whoever has neither taken nor declined it."""
        self.offer.set_visibility(self.index is None and not self.ctx.session.settings.tour_seen)

    def _show(self, index: int) -> None:
        self.index = index
        step = STEPS[index]
        self.ctx.tabs.value = step.tab
        self.count.text = f"Tour · {index + 1} of {len(STEPS)}"
        self.title.text = step.title
        self.text.text = step.text
        self.back_btn.set_visibility(index > 0)
        self.next_btn.text = "Done" if index == len(STEPS) - 1 else "Next"
        self.card.point_at(step.target)
