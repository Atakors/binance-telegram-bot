"""Short-lived in-memory store for orders awaiting inline button confirmation."""

from __future__ import annotations

import secrets
import time
from dataclasses import dataclass

from bot.exchange import OrderPreview


@dataclass
class _PendingEntry:
    user_id: int
    preview: OrderPreview
    expires_at: float


class PendingOrderStore:
    """Stores pending order previews keyed by short random tokens with TTL expiry."""

    def __init__(self, ttl_seconds: int = 60) -> None:
        self._ttl_seconds = ttl_seconds
        self._entries: dict[str, _PendingEntry] = {}

    def _purge_expired(self, now: float | None = None) -> None:
        current = time.monotonic() if now is None else now
        expired = [k for k, v in self._entries.items() if v.expires_at <= current]
        for key in expired:
            del self._entries[key]

    def create(self, user_id: int, preview: OrderPreview) -> str:
        """Create and store a pending order token for the given user."""
        self._purge_expired()
        token = secrets.token_hex(4)
        self._entries[token] = _PendingEntry(
            user_id=user_id,
            preview=preview,
            expires_at=time.monotonic() + self._ttl_seconds,
        )
        return token

    def pop(self, token: str, user_id: int) -> OrderPreview | None:
        """Consume and return a valid pending order, or None if missing/expired."""
        self._purge_expired()
        entry = self._entries.get(token)
        if entry is None:
            return None
        if entry.user_id != user_id:
            raise PermissionError("This pending order belongs to another user.")
        del self._entries[token]
        return entry.preview

    def discard(self, token: str, user_id: int) -> bool:
        """Remove a pending order if present and owned by user_id."""
        self._purge_expired()
        entry = self._entries.get(token)
        if entry is None:
            return False
        if entry.user_id != user_id:
            raise PermissionError("This pending order belongs to another user.")
        del self._entries[token]
        return True
