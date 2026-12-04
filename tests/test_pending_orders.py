"""Tests for bot.pending_orders.PendingOrderStore."""

import pytest

from bot.exchange import OrderPreview
from bot.pending_orders import PendingOrderStore


def _sample_preview() -> OrderPreview:
    return OrderPreview(
        symbol="BTC/USDT",
        side="buy",
        order_type="market",
        amount=0.001,
        limit_price=None,
        reference_price=60000.0,
        estimated_total=60.0,
        quote_currency="USDT",
    )


def test_create_and_pop_single_use() -> None:
    store = PendingOrderStore(ttl_seconds=60)
    preview = _sample_preview()
    token = store.create(user_id=42, preview=preview)

    assert len(token) == 8
    popped = store.pop(token, user_id=42)
    assert popped == preview
    assert store.pop(token, user_id=42) is None


def test_ttl_expiry(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 1000.0
    monkeypatch.setattr("bot.pending_orders.time.monotonic", lambda: now)

    store = PendingOrderStore(ttl_seconds=10)
    token = store.create(user_id=42, preview=_sample_preview())

    now = 1011.0
    assert store.pop(token, user_id=42) is None


def test_wrong_user_raises_permission_error() -> None:
    store = PendingOrderStore(ttl_seconds=60)
    token = store.create(user_id=42, preview=_sample_preview())

    with pytest.raises(PermissionError):
        store.pop(token, user_id=99)

    with pytest.raises(PermissionError):
        store.discard(token, user_id=99)

    assert store.discard(token, user_id=42) is True
    assert store.discard(token, user_id=42) is False
