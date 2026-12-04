"""Tests for bot.exchange.BinanceService using a mocked async ccxt client."""

from __future__ import annotations

from typing import Any

import pytest

from bot.config import Settings
from bot.exchange import BinanceService, ExchangeError


class FakeCcxtExchange:
    """Minimal async stub matching ccxt.async_support.binance methods used by BinanceService."""

    def __init__(self) -> None:
        self.markets = {
            "BTC/USDT": {
                "symbol": "BTC/USDT",
                "base": "BTC",
                "quote": "USDT",
                "limits": {"amount": {"min": 0.0001}, "cost": {"min": 5.0}},
            },
            "ETH/USDT": {
                "symbol": "ETH/USDT",
                "base": "ETH",
                "quote": "USDT",
                "limits": {"amount": {"min": 0.001}, "cost": {"min": 5.0}},
            },
            "ETH/BTC": {
                "symbol": "ETH/BTC",
                "base": "ETH",
                "quote": "BTC",
                "limits": {"amount": {"min": 0.001}, "cost": {"min": 0.0001}},
            },
        }
        self.markets_by_id = {
            "BTCUSDT": [{"symbol": "BTC/USDT"}],
            "ETHUSDT": {"symbol": "ETH/USDT"},
            "ETHBTC": [{"symbol": "ETH/BTC"}],
        }
        self.tickers = {
            "BTC/USDT": {
                "last": 50000.0,
                "bid": 49999.0,
                "ask": 50001.0,
                "percentage": 2.5,
                "high": 51000.0,
                "low": 48000.0,
                "quoteVolume": 1234567.0,
            },
            "ETH/USDT": {"last": 2500.0},
            "ETH/BTC": {"last": 0.05},
        }
        self.open_orders: list[dict[str, Any]] = [
            {
                "id": "101",
                "symbol": "BTC/USDT",
                "side": "buy",
                "type": "limit",
                "price": 45000.0,
                "amount": 0.002,
                "filled": 0.0,
                "remaining": 0.002,
                "status": "open",
            }
        ]
        self.cancelled: list[tuple[str, str]] = []

    async def load_markets(self) -> dict[str, Any]:
        return self.markets

    async def close(self) -> None:
        return None

    async def fetch_ticker(self, symbol: str) -> dict[str, Any]:
        return self.tickers[symbol]

    async def fetch_tickers(self, symbols: list[str]) -> dict[str, Any]:
        return {s: self.tickers[s] for s in symbols if s in self.tickers}

    async def fetch_balance(self) -> dict[str, Any]:
        return {
            "free": {"USDT": 1000.0, "BTC": 0.1, "DOGE": 0.0},
            "used": {"USDT": 50.0, "BTC": 0.0, "DOGE": 0.0},
            "total": {"USDT": 1050.0, "BTC": 0.1, "DOGE": 0.0},
        }

    def amount_to_precision(self, symbol: str, amount: float) -> str:
        del symbol
        return f"{amount:.6f}"

    def price_to_precision(self, symbol: str, price: float) -> str:
        del symbol
        return f"{price:.2f}"

    async def fetch_open_orders(self, symbol: str | None = None) -> list[dict[str, Any]]:
        if symbol is None:
            return list(self.open_orders)
        return [o for o in self.open_orders if o["symbol"] == symbol]

    async def cancel_order(self, order_id: str, symbol: str) -> dict[str, Any]:
        self.cancelled.append((order_id, symbol))
        return {"id": order_id, "symbol": symbol, "status": "canceled"}

    async def fetch_order_book(self, symbol: str, limit: int = 5) -> dict[str, Any]:
        del symbol, limit
        return {
            "bids": [[49990.0, 1.5], [49980.0, 2.5]],
            "asks": [[50010.0, 1.0], [50020.0, 2.0]],
        }


def _make_service(max_order_usdt: float = 500.0) -> tuple[BinanceService, FakeCcxtExchange]:
    settings = Settings(
        _env_file=None,
        BINANCE_API_KEY="key",
        BINANCE_API_SECRET="secret",
        MAX_ORDER_USDT=max_order_usdt,
    )
    fake = FakeCcxtExchange()
    return BinanceService(settings, exchange=fake), fake


async def test_normalize_symbol() -> None:
    svc, _ = _make_service()
    await svc.initialize()

    assert svc.normalize_symbol("BTC") == "BTC/USDT"
    assert svc.normalize_symbol("BTCUSDT") == "BTC/USDT"
    assert svc.normalize_symbol("ethusdt") == "ETH/USDT"
    assert svc.normalize_symbol("eth/btc") == "ETH/BTC"

    with pytest.raises(ExchangeError, match="Unknown trading pair"):
        svc.normalize_symbol("INVALID")


async def test_parse_amount_spec() -> None:
    svc, _ = _make_service()
    assert svc.parse_amount_spec("0.001") == (0.001, False)
    assert svc.parse_amount_spec("50usdt") == (50.0, True)
    assert svc.parse_amount_spec("75.5USDT") == (75.5, True)

    for bad in ("", "0", "-5", "abc", "nan"):
        with pytest.raises(ExchangeError):
            svc.parse_amount_spec(bad)


async def test_preview_order_market_limit_and_caps() -> None:
    svc, _ = _make_service(max_order_usdt=500.0)
    await svc.initialize()

    # Quote-denominated market buy: 100 USDT @ 50000 = 0.002 BTC
    p_quote = await svc.preview_order("BTC", "buy", "100usdt")
    assert p_quote.order_type == "market"
    assert p_quote.amount == pytest.approx(0.002)
    assert p_quote.estimated_total == pytest.approx(100.0)

    # Base-denominated limit sell
    p_limit = await svc.preview_order("BTC/USDT", "sell", "0.005", limit_price=60000.0)
    assert p_limit.order_type == "limit"
    assert p_limit.limit_price == pytest.approx(60000.0)
    assert p_limit.estimated_total == pytest.approx(300.0)

    # Exceeds MAX_ORDER_USDT (0.02 * 50000 = 1000 > 500)
    with pytest.raises(ExchangeError, match="MAX_ORDER_USDT"):
        await svc.preview_order("BTC", "buy", "0.02")

    # Below min notional (2 USDT < 5 USDT min)
    with pytest.raises(ExchangeError, match="minimum"):
        await svc.preview_order("BTC", "buy", "2usdt")


async def test_get_balances_and_cancel_auto_lookup() -> None:
    svc, fake = _make_service()
    await svc.initialize()

    snapshot = await svc.get_balances()
    assets = [b.asset for b in snapshot.balances]
    assert "DOGE" not in assets
    assert set(assets) == {"BTC", "USDT"}
    # 1050 USDT + 0.1 BTC * 50000 = 6050 USDT
    assert snapshot.total_usdt == pytest.approx(6050.0)

    res = await svc.cancel_order("101")
    assert res["status"] == "canceled"
    assert fake.cancelled == [("101", "BTC/USDT")]

    with pytest.raises(ExchangeError, match="not found"):
        await svc.cancel_order("999")


async def test_orderbook_summary_and_cancel_all() -> None:
    svc, fake = _make_service()
    await svc.initialize()

    book = await svc.get_orderbook_summary("BTC", depth=5)
    assert book.symbol == "BTC/USDT"
    assert book.spread_abs == pytest.approx(20.0)
    assert book.bid_volume == pytest.approx(4.0)
    assert book.ask_volume == pytest.approx(3.0)

    fake.cancelled.clear()
    count = await svc.cancel_all_orders()
    assert count == 1
    assert fake.cancelled == [("101", "BTC/USDT")]


async def test_large_batch_tickers_and_balance_truncation() -> None:
    from bot.exchange import AssetBalance, PortfolioSnapshot
    from bot.formatting import format_balances

    svc, fake = _make_service()
    for i in range(45):
        sym = f"COIN{i}/USDT"
        fake.markets[sym] = {"symbol": sym, "base": f"COIN{i}", "quote": "USDT"}
        fake.tickers[sym] = {"last": float(i + 1)}

    recorded_args: list[Any] = []

    async def spy_fetch_tickers(symbols: list[str] | None = None) -> dict[str, Any]:
        recorded_args.append(symbols)
        return dict(fake.tickers)

    fake.fetch_tickers = spy_fetch_tickers  # type: ignore[method-assign]
    await svc.initialize()

    res = await svc.get_tickers_batch([f"COIN{i}/USDT" for i in range(45)])
    assert len(res) == 45
    assert recorded_args == [None]

    balances = [
        AssetBalance(asset=f"C{i}", free=1.0, used=0.0, total=1.0, usdt_value=10.0)
        for i in range(30)
    ]
    text = format_balances(PortfolioSnapshot(balances=balances, total_usdt=300.0), "TESTNET", max_items=25)
    assert "… and 5 more assets" in text
    assert "300 USDT" in text


async def test_get_ohlcv_testnet_public_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    svc, fake = _make_service()
    await svc.initialize()

    sparse_candles = [[1000, 1.0, 2.0, 0.5, 1.5, 10.0] for _ in range(3)]
    full_candles = [[i * 86400000, 1.0, 2.0, 0.5, 1.5, 10.0] for i in range(100)]

    async def fake_fetch_ohlcv(symbol: str, timeframe: str = "1h", limit: int = 100):
        del symbol, timeframe, limit
        return list(sparse_candles)

    fake.fetch_ohlcv = fake_fetch_ohlcv  # type: ignore[attr-defined]
    fallback_calls: list[tuple[str, str, int]] = []

    async def fake_public_klines(market_id: str, tf: str, limit: int):
        fallback_calls.append((market_id, tf, limit))
        return list(full_candles)

    monkeypatch.setattr(svc, "_fetch_public_klines", fake_public_klines)

    # Sparse testnet response triggers public fallback
    got = await svc.get_ohlcv("BTC", timeframe="1d", limit=100)
    assert len(got) == 100
    assert fallback_calls == [("BTCUSDT", "1d", 100)]

    # Rich testnet response does NOT trigger public fallback
    async def rich_fetch_ohlcv(symbol: str, timeframe: str = "1h", limit: int = 100):
        del symbol, timeframe, limit
        return list(full_candles[:60])

    fake.fetch_ohlcv = rich_fetch_ohlcv  # type: ignore[attr-defined]
    fallback_calls.clear()
    got_rich = await svc.get_ohlcv("BTC", timeframe="1h", limit=100)
    assert len(got_rich) == 60
    assert fallback_calls == []
