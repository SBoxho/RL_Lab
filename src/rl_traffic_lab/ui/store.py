"""Keeps each browser tab's :class:`LabSession` alive across page reloads.

NiceGUI builds a new page whenever a tab reloads, which also happens by itself after a
long connection drop (a laptop waking from sleep, for example). The session therefore
belongs to the *tab*, not to the page: a reload finds its agent, history and running
training job again. Sessions of closed tabs are dropped after a grace period.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from rl_traffic_lab.ui.session import LabSession

GRACE_S = 600.0


@dataclass
class _Entry:
    session: LabSession
    owner: str | None  # id of the page currently showing the session
    released_at: float = 0.0


class SessionStore:
    def __init__(self, grace: float = GRACE_S, clock: Callable[[], float] = time.monotonic) -> None:
        self._entries: dict[str, _Entry] = {}
        self._grace = grace
        self._clock = clock

    def __len__(self) -> int:
        return len(self._entries)

    def attach(self, tab: str, page: str, factory: Callable[[], LabSession]) -> LabSession:
        """The tab's session (a new one on its first visit), now shown by ``page``."""
        self.sweep()
        entry = self._entries.get(tab)
        if entry is None:
            entry = self._entries[tab] = _Entry(factory(), page)
        entry.owner = page
        return entry.session

    def owns(self, tab: str, page: str) -> bool:
        """False for a page that was replaced by a reload but has not been deleted yet."""
        entry = self._entries.get(tab)
        return entry is not None and entry.owner == page

    def release(self, tab: str, page: str) -> None:
        """``page`` is gone. The session is kept for a while in case the tab comes back."""
        if self.owns(tab, page):
            self._entries[tab].owner = None
            self._entries[tab].released_at = self._clock()

    def sweep(self) -> None:
        """Close the sessions of tabs that have been gone for longer than the grace period."""
        now = self._clock()
        for tab, entry in list(self._entries.items()):
            if entry.owner is None and now - entry.released_at >= self._grace:
                del self._entries[tab]
                entry.session.close()

    def close_all(self) -> None:
        for entry in self._entries.values():
            entry.session.close()
        self._entries.clear()
