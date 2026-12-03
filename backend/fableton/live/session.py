"""One Live connection for the whole app, with the template layout cached."""

from __future__ import annotations

import threading

from fableton.live.client import LiveClient, LiveDisconnected, LiveError, LiveTimeout
from fableton.live.layout import Layout, TemplateMissing, expected_names, resolve_layout


class LiveUnavailable(Exception):
    """A write was refused: Live is down or the open set is not the template."""


class LiveSession:
    """Holds the client and the resolved layout; re-resolves after a reconnect."""

    def __init__(self, client: LiveClient):
        self.client = client
        self.layout: Layout | None = None
        self.reason: str | None = "Not connected to Live yet"
        self._lock = threading.Lock()
        self._seen_reconnects = client.reconnects

    @property
    def template_ok(self) -> bool:
        return self.layout is not None

    def refresh(self) -> Layout | None:
        """Read the set and resolve the layout; records a one-line reason on failure."""
        with self._lock:
            try:
                snap = self.client.send("get_session_snapshot")
            except LiveDisconnected:
                self.layout, self.reason = None, "Live is not running"
                return None
            except LiveTimeout:
                self.layout, self.reason = None, "Live is not answering (a dialog may be open)"
                return None
            except LiveError as e:
                self.layout, self.reason = None, f"Live error: {e}"
                return None
            try:
                self.layout, self.reason = resolve_layout(snap), None
            except TemplateMissing as e:
                self.layout, self.reason = None, f"Template not found: open the Fableton set ({len(e.missing)} tracks missing)"
            self._seen_reconnects = self.client.reconnects
            return self.layout

    def check_names(self, infos_by_index: dict[int, str]) -> bool:
        """Confirm the cached indices still carry the template names.

        Called by the mirror with the names it just read. Any mismatch (a different
        set opened, tracks reordered or deleted) drops the layout so writes stop.
        """
        layout = self.layout
        if layout is None:
            return False
        expected = expected_names()
        indices = [*layout.all_stem_indices(), layout.resample]
        for idx, name in zip(indices, expected):
            got = infos_by_index.get(idx)
            if got is not None and got != name:
                self.layout, self.reason = None, f"Template changed: expected '{name}' at track {idx}, found '{got}'. Open the Fableton set."
                return False
        return True

    def require_layout(self) -> Layout:
        """The layout for a write, resolving if needed; raises LiveUnavailable with the reason."""
        if self.layout is None or not self.client.connected or self.client.reconnects != self._seen_reconnects:
            self.refresh()
        if self.layout is None:
            raise LiveUnavailable(self.reason or "Live unavailable")
        return self.layout

    def invalidate(self) -> None:
        self.layout = None
