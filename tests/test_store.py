"""Sessions belong to a browser tab and survive page reloads."""

from __future__ import annotations

from rl_traffic_lab.ui.store import SessionStore


class FakeSession:
    closed = False

    def close(self) -> None:
        self.closed = True


def test_reload_keeps_the_session_and_retires_the_old_page():
    store = SessionStore()
    first = store.attach("tab", "page-1", FakeSession)
    assert store.attach("tab", "page-2", FakeSession) is first
    # NiceGUI deletes the old page some seconds after the new one has been built.
    assert not store.owns("tab", "page-1") and store.owns("tab", "page-2")
    store.release("tab", "page-1")
    assert store.owns("tab", "page-2") and not first.closed


def test_tabs_do_not_share_sessions():
    store = SessionStore()
    assert store.attach("a", "p1", FakeSession) is not store.attach("b", "p2", FakeSession)


def test_closed_tab_is_dropped_after_the_grace_period():
    now = [0.0]
    store = SessionStore(grace=100, clock=lambda: now[0])
    session = store.attach("tab", "page-1", FakeSession)
    store.release("tab", "page-1")
    now[0] = 99
    assert store.attach("tab", "page-2", FakeSession) is session  # came back in time
    store.release("tab", "page-2")
    now[0] = 300
    store.sweep()
    assert session.closed and len(store) == 0


def test_close_all():
    store = SessionStore()
    session = store.attach("tab", "page", FakeSession)
    store.close_all()
    assert session.closed and len(store) == 0
