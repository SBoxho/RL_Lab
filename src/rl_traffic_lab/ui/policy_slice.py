"""The toggles that choose which part of the Q-table a policy map shows."""

from __future__ import annotations

from collections.abc import Callable

from nicegui import ui

from rl_traffic_lab.agents.encoders import TabularEncoder

TOGGLE_PROPS = "dense unelevated no-caps toggle-color=primary"


def phase_options(enc: TabularEncoder) -> dict[int, str]:
    return {i: f"{phase.short} green" for i, phase in enumerate(enc.junction.phases)}


def age_options(enc: TabularEncoder) -> dict[int, str]:
    return {i: f"age {label}" for i, label in enumerate(enc.age_labels)}


class PolicySlice:
    """Green phase, green age and, with more than two phases, the queues of those in between.

    A map has two axes: the first and the last phase. Everything else has one fixed value here.
    ``on_change`` is only called when the user moves a toggle.
    """

    def __init__(self, enc: TabularEncoder, on_change: Callable[[], None]) -> None:
        self.on_change = on_change
        self._syncing = False  # True while the code, not the user, moves the toggles
        self.phase = 0
        self.age_bin = 0
        self.others: tuple[int, ...] = (0,) * (enc.n_phases - 2)
        self.row = ui.row().classes("items-center gap-4")
        with self.row:
            self.phase_toggle = ui.toggle(
                phase_options(enc), value=0, on_change=self._on_toggle
            ).props(TOGGLE_PROPS)
            self.age_toggle = ui.toggle(age_options(enc), value=0, on_change=self._on_toggle).props(
                TOGGLE_PROPS
            )
        self.others_row = ui.row().classes("items-center gap-x-4 gap-y-1")
        self._build_others(enc)

    @property
    def key(self) -> tuple:
        return self.phase, self.age_bin, self.others

    def _build_others(self, enc: TabularEncoder) -> None:
        """One toggle for every phase that is neither a row nor a column of the map."""
        self.others_row.clear()
        self.other_toggles: list[ui.toggle] = []
        with self.others_row:
            for phase in enc.junction.phases[1:-1]:
                ui.label(f"{phase.name} {enc.count_name}:").classes("lab-help")
                self.other_toggles.append(
                    ui.toggle(
                        dict(enumerate(enc.queue_labels)), value=0, on_change=self._on_toggle
                    ).props(TOGGLE_PROPS)
                )
        self.others_row.set_visibility(bool(self.other_toggles))

    def _on_toggle(self, _=None) -> None:
        if self._syncing:
            return
        self.phase = int(self.phase_toggle.value)
        self.age_bin = int(self.age_toggle.value)
        self.others = tuple(int(t.value) for t in self.other_toggles)
        self.on_change()

    def show(self, phase: int, age_bin: int, others: tuple[int, ...]) -> None:
        """Move the toggles from code."""
        self.phase, self.age_bin, self.others = phase, age_bin, others
        self._syncing = True
        try:
            self.phase_toggle.set_value(phase)
            self.age_toggle.set_value(age_bin)
            for toggle, value in zip(self.other_toggles, others, strict=True):
                toggle.set_value(value)
        finally:
            self._syncing = False

    def rebuild(self, enc: TabularEncoder) -> None:
        """The agent was replaced, possibly by one with other phases, queue or age bins."""
        self._build_others(enc)
        self._syncing = True
        try:
            self.phase_toggle.set_options(phase_options(enc), value=0)
            self.age_toggle.set_options(age_options(enc), value=0)
        finally:
            self._syncing = False
        self.show(0, 0, (0,) * (enc.n_phases - 2))
