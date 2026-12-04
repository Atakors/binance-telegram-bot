"""Tests for bot.config.Settings."""

import pytest
from pydantic import ValidationError

from bot.config import Settings


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "TELEGRAM_BOT_TOKEN",
        "ALLOWED_USER_IDS",
        "BINANCE_API_KEY",
        "BINANCE_API_SECRET",
        "BINANCE_MODE",
        "DEFAULT_QUOTE",
        "MAX_ORDER_USDT",
    ):
        monkeypatch.delenv(key, raising=False)

    s = Settings(_env_file=None)
    assert s.binance_mode == "testnet"
    assert s.mode_label == "TESTNET"
    assert s.default_quote == "USDT"
    assert s.max_order_usdt == 500.0
    assert s.allowed_user_ids == frozenset()
    assert s.has_binance_credentials is False


def test_allowed_user_ids_parsing() -> None:
    s_empty = Settings(_env_file=None, ALLOWED_USER_IDS="")
    assert s_empty.allowed_user_ids == frozenset()

    s_single = Settings(_env_file=None, ALLOWED_USER_IDS="123456")
    assert s_single.allowed_user_ids == frozenset({123456})

    s_multi = Settings(_env_file=None, ALLOWED_USER_IDS=" 111 , 222, ,333 ")
    assert s_multi.allowed_user_ids == frozenset({111, 222, 333})

    s_invalid = Settings(_env_file=None, ALLOWED_USER_IDS="111,abc")
    with pytest.raises(ValueError, match="Invalid Telegram user ID"):
        _ = s_invalid.allowed_user_ids


def test_invalid_binance_mode() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, BINANCE_MODE="futures")  # type: ignore[arg-type]
