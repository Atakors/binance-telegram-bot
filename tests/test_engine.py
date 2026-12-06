"""Deterministic tests for AutomationEngine.run_tick()."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from bot.ai_analyzer import AiMarketAnalysis, CloudflareAiAnalyzer, EaProposal
from bot.config import Settings
from bot.engine import AutomationEngine
from bot.exchange import (
    BinanceService,
    OrderBookSummary,
    OrderResult,
    PortfolioSnapshot,
    TickerInfo,
)
from bot.storage import BotStorage


def _ticker(symbol: str, last: float) -> TickerInfo:
    return TickerInfo(
        symbol=symbol,
        last=last,
        bid=last - 1.0,
        ask=last + 1.0,
        percentage=1.0,
        high=last + 10.0,
        low=last - 10.0,
        quote_volume=100000.0,
    )


async def test_price_and_rsi_alerts() -> None:
    settings = Settings(_env_file=None)
    storage = BotStorage(":memory:")
    exchange = AsyncMock(spec=BinanceService)
    notifications: list[tuple[int, str]] = []

    async def notify(chat_id: int, text: str) -> None:
        notifications.append((chat_id, text))

    storage.add_alert(1, 10, "price", "BTC/USDT", "above", 60000.0)
    storage.add_alert(1, 10, "rsi", "ETH/USDT", "above", 70.0, timeframe="15m")

    exchange.get_tickers_batch.return_value = {"BTC/USDT": _ticker("BTC/USDT", 60500.0)}
    # Strictly rising closes -> RSI = 100 >= 70
    exchange.get_ohlcv.return_value = [
        [i * 60000.0, 100.0 + i, 101.0 + i, 99.0 + i, 100.0 + i, 10.0]
        for i in range(40)
    ]

    engine = AutomationEngine(settings, exchange, storage, notify)
    await engine.run_tick(now=1000.0)

    assert len(notifications) == 2
    assert "Price Alert" in notifications[0][1]
    assert "RSI Alert" in notifications[1][1]
    assert storage.list_alerts(1, active_only=True) == []
    storage.close()


async def test_trailing_stop_and_take_profit() -> None:
    settings = Settings(_env_file=None)
    storage = BotStorage(":memory:")
    exchange = AsyncMock(spec=BinanceService)
    notifications: list[tuple[int, str]] = []

    async def notify(chat_id: int, text: str) -> None:
        notifications.append((chat_id, text))

    rule = storage.add_sl_tp(
        1, 10, "BTC/USDT", 0.01, trailing_pct=10.0, highest_price=50000.0
    )
    exchange.execute_market_order_base.return_value = OrderResult(
        order_id="555",
        symbol="BTC/USDT",
        side="sell",
        order_type="market",
        status="closed",
        amount=0.01,
        filled=0.01,
        average_price=53000.0,
        cost=530.0,
    )

    engine = AutomationEngine(settings, exchange, storage, notify)

    # Rally to 60k -> trailing stop moves up to 54k
    exchange.get_tickers_batch.return_value = {"BTC/USDT": _ticker("BTC/USDT", 60000.0)}
    await engine.run_tick(now=100.0)
    assert storage.list_sl_tp(1, active_only=True)[0].highest_price == 60000.0
    exchange.execute_market_order_base.assert_not_called()

    # Pullback to 53k <= 54k -> triggers trailing stop sell!
    exchange.get_tickers_batch.return_value = {"BTC/USDT": _ticker("BTC/USDT", 53000.0)}
    await engine.run_tick(now=120.0)
    exchange.execute_market_order_base.assert_awaited_once_with(
        "BTC/USDT", "sell", 0.01, enforce_max_cap=False
    )
    assert storage.list_sl_tp(1, active_only=True) == []
    assert len(storage.list_journal(1)) == 1
    assert "Trailing Stop" in notifications[0][1]

    # Also test Take-Profit rule
    storage.add_sl_tp(1, 10, "ETH/USDT", 0.5, stop_loss=1800.0, take_profit=2500.0)
    exchange.execute_market_order_base.reset_mock()
    exchange.execute_market_order_base.return_value = OrderResult(
        order_id="556",
        symbol="ETH/USDT",
        side="sell",
        order_type="market",
        status="closed",
        amount=0.5,
        filled=0.5,
        average_price=2510.0,
        cost=1255.0,
    )
    exchange.get_tickers_batch.return_value = {"ETH/USDT": _ticker("ETH/USDT", 2510.0)}
    await engine.run_tick(now=140.0)
    assert "Take-Profit" in notifications[1][1]
    del rule
    storage.close()


async def test_dca_and_pause_switch() -> None:
    settings = Settings(_env_file=None)
    storage = BotStorage(":memory:")
    exchange = AsyncMock(spec=BinanceService)
    notifications: list[tuple[int, str]] = []

    async def notify(chat_id: int, text: str) -> None:
        notifications.append((chat_id, text))

    plan = storage.add_dca(1, 10, "BTC/USDT", 50.0, 60, next_run_ts=1000.0)
    exchange.execute_market_order_usdt.return_value = OrderResult(
        order_id="888",
        symbol="BTC/USDT",
        side="buy",
        order_type="market",
        status="closed",
        amount=0.001,
        filled=0.001,
        average_price=50000.0,
        cost=50.0,
    )

    engine = AutomationEngine(settings, exchange, storage, notify)

    # Paused -> no execution
    storage.set_trading_paused(True)
    await engine.run_tick(now=1005.0)
    exchange.execute_market_order_usdt.assert_not_called()

    # Resume -> executes and advances next_run_ts
    storage.set_trading_paused(False)
    await engine.run_tick(now=1005.0)
    exchange.execute_market_order_usdt.assert_awaited_once_with("BTC/USDT", "buy", 50.0)
    updated = storage.list_dca(1)[0]
    assert updated.total_runs == 1
    assert updated.next_run_ts == pytest.approx(1005.0 + 3600.0)
    assert "DCA Executed" in notifications[0][1]
    del plan
    storage.close()


async def test_ema_rsi_grid_and_digest() -> None:
    settings = Settings(_env_file=None)
    storage = BotStorage(":memory:")
    exchange = AsyncMock(spec=BinanceService)
    notifications: list[tuple[int, str]] = []

    async def notify(chat_id: int, text: str) -> None:
        notifications.append((chat_id, text))

    # 1. Grid strategy: range 100..200, 4 levels (step=25)
    grid = storage.add_strategy(
        1,
        10,
        "grid",
        "SOL/USDT",
        "tick",
        {"lower": 100.0, "upper": 200.0, "levels": 4, "usdt_per_grid": 25.0, "last_idx": None},
        auto_trade=True,
    )
    exchange.execute_market_order_usdt.return_value = OrderResult(
        order_id="901",
        symbol="SOL/USDT",
        side="buy",
        order_type="market",
        status="closed",
        amount=0.2,
        filled=0.2,
        average_price=120.0,
        cost=24.0,
    )
    engine = AutomationEngine(settings, exchange, storage, notify)

    # Tick 1 @ 160 -> records baseline idx=2 without trading
    exchange.get_tickers_batch.return_value = {"SOL/USDT": _ticker("SOL/USDT", 160.0)}
    await engine.run_tick(now=1000.0)
    exchange.execute_market_order_usdt.assert_not_called()

    # Tick 2 @ 120 (idx=0 < 2) -> buys!
    exchange.get_tickers_batch.return_value = {"SOL/USDT": _ticker("SOL/USDT", 120.0)}
    await engine.run_tick(now=1020.0)
    exchange.execute_market_order_usdt.assert_awaited_with("SOL/USDT", "buy", 25.0)

    # Tick 3 @ 180 (idx=3 > 0) -> sells!
    exchange.get_tickers_batch.return_value = {"SOL/USDT": _ticker("SOL/USDT", 180.0)}
    await engine.run_tick(now=1040.0)
    exchange.execute_market_order_usdt.assert_awaited_with("SOL/USDT", "sell", 25.0)
    storage.delete_strategy(grid.id, 1)

    # 2. EMA/RSI strategy baseline + flip
    ema_strat = storage.add_strategy(
        1, 10, "ema_rsi", "BTC/USDT", "1h", {"usdt_amount": 30.0}, auto_trade=True
    )
    # Oscillating downtrend -> bearish baseline on tick 1 (keeps RSI > 30)
    falling = []
    pf = 300.0
    for i in range(60):
        pf += -2.0 if i % 2 == 0 else 1.0
        falling.append([i * 3600000.0, pf + 0.5, pf + 1.0, pf - 1.0, pf, 50.0])
    # Rising tail -> bullish flip on tick 2 (keep RSI < 70 by oscillating up)
    rising = []
    p = 100.0
    for i in range(60):
        p += 2.0 if i % 2 == 0 else -1.0
        rising.append([i * 3600000.0, p - 0.5, p + 1.0, p - 1.0, p, 50.0])

    exchange.get_ohlcv.return_value = falling
    exchange.get_tickers_batch.return_value = {}
    await engine.run_tick(now=2000.0)
    assert storage.list_strategies(1)[0].last_signal == "bearish"

    exchange.get_ohlcv.return_value = rising
    await engine.run_tick(now=2100.0)
    assert storage.list_strategies(1)[0].last_signal == "bullish"
    assert any("EMA/RSI Crossover" in msg for _, msg in notifications)
    storage.delete_strategy(ema_strat.id, 1)

    # 3. Daily Digest fires once per UTC day
    storage.set_digest(1, 10, 0, 0)
    exchange.get_balances.return_value = PortfolioSnapshot(balances=[], total_usdt=1000.0)
    await engine.run_tick(now=1700006400.0)  # 2023-11-15 00:00:00 UTC
    digest_msgs = [m for _, m in notifications if "Daily Portfolio Digest" in m]
    assert len(digest_msgs) == 1
    await engine.run_tick(now=1700006500.0)
    digest_msgs2 = [m for _, m in notifications if "Daily Portfolio Digest" in m]
    assert len(digest_msgs2) == 1
    storage.close()


async def test_autonomous_ea_strategy() -> None:
    settings = Settings(_env_file=None, CF_ANALYZER_URL="https://example.workers.dev")
    storage = BotStorage(":memory:")
    exchange = AsyncMock(spec=BinanceService)
    ai_analyzer = AsyncMock(spec=CloudflareAiAnalyzer)
    notifications: list[tuple[int, str]] = []

    async def notify(chat_id: int, text: str) -> None:
        notifications.append((chat_id, text))

    ea_strat = storage.add_strategy(
        1,
        10,
        "ea",
        "BTC/USDT",
        "1h",
        {"usdt_amount": 50.0, "min_confidence": 70, "interval_minutes": 60},
        auto_trade=True,
    )
    exchange.get_ticker.return_value = _ticker("BTC/USDT", 50000.0)
    exchange.get_orderbook_summary.return_value = OrderBookSummary(
        symbol="BTC/USDT",
        bids=[(49995.0, 1.0)],
        asks=[(50005.0, 1.0)],
        spread_abs=10.0,
        spread_pct=0.02,
        bid_volume=1.0,
        ask_volume=1.0,
    )
    exchange.get_ohlcv.return_value = [
        [i * 3600000.0, 49000.0 + i * 10, 49100.0 + i * 10, 48900.0 + i * 10, 49050.0 + i * 10, 20.0]
        for i in range(60)
    ]
    exchange.execute_market_order_usdt.return_value = OrderResult(
        order_id="321",
        symbol="BTC/USDT",
        side="buy",
        order_type="market",
        status="closed",
        amount=0.001,
        filled=0.001,
        average_price=50000.0,
        cost=50.0,
    )
    ai_analyzer.analyze.return_value = AiMarketAnalysis(
        symbol="BTC/USDT",
        timeframe="1h",
        model="llama-3.3",
        verdict="BUY",
        confidence=82,
        regime="Oversold Bounce",
        summary="Buyers are stepping in near support.",
        support=48500.0,
        resistance=53000.0,
        invalidation=48000.0,
        bias="Buy",
        entry_zone="49800-50200",
        stop_loss="48500",
        take_profit="53000",
        risks=["Sudden volatility"],
        answer=None,
        ea_proposal=EaProposal(
            action="BUY",
            suggested_usdt=50.0,
            stop_loss_price=48500.0,
            take_profit_price=53000.0,
            trailing_stop_pct=4.0,
            reason="Clear bounce off support.",
        ),
    )

    engine = AutomationEngine(
        settings, exchange, storage, notify, ai_analyzer=ai_analyzer
    )
    await engine.run_tick(now=5000.0)

    exchange.execute_market_order_usdt.assert_awaited_once_with("BTC/USDT", "buy", 50.0)
    assert len(storage.list_journal(1)) == 1
    assert storage.list_journal(1)[0].source == "ea"
    rules = storage.list_sl_tp(1, active_only=True)
    assert len(rules) == 1
    assert rules[0].stop_loss == 48500.0
    assert rules[0].take_profit == 53000.0
    assert rules[0].trailing_pct == 4.0
    assert "Expert Advisor Signal" in notifications[0][1]
    assert "Safety Rule" in notifications[0][1]

    # Notify-only EA deduplicates repeated signals within 2% price band
    storage.delete_strategy(ea_strat.id, 1)
    notifications.clear()
    notify_strat = storage.add_strategy(
        1,
        10,
        "ea",
        "ETH/USDT",
        "1h",
        {"usdt_amount": 50.0, "min_confidence": 70, "interval_minutes": 60},
        auto_trade=False,
    )
    exchange.get_ticker.return_value = _ticker("ETH/USDT", 2500.0)
    exchange.get_tickers_batch.return_value = {"BTC/USDT": _ticker("BTC/USDT", 50000.0)}
    await engine.run_tick(now=10000.0)
    assert len(notifications) == 1

    # Second tick 1h later at +0.5% price -> suppressed!
    exchange.get_ticker.return_value = _ticker("ETH/USDT", 2512.0)
    await engine.run_tick(now=14000.0)
    assert len(notifications) == 1

    # Third tick 1h later at +3% price -> fires!
    exchange.get_ticker.return_value = _ticker("ETH/USDT", 2600.0)
    await engine.run_tick(now=18000.0)
    assert len(notifications) == 2
    storage.delete_strategy(notify_strat.id, 1)
    storage.close()


async def test_five_new_trading_bots() -> None:
    storage = BotStorage(":memory:")
    exchange = AsyncMock(spec=BinanceService)
    settings = Settings(
        _env_file=None,
        BINANCE_API_KEY="k",
        BINANCE_API_SECRET="s",
        MAX_ORDER_USDT=500.0,
        AUTO_TRADE_ENABLED=True,
    )
    notifications: list[tuple[int, str]] = []

    async def notify(chat_id: int, text: str) -> None:
        notifications.append((chat_id, text))

    exchange.get_free_balance.return_value = 3.0
    exchange.execute_market_order_usdt.return_value = OrderResult(
        order_id="b-1",
        symbol="BTC/USDT",
        side="buy",
        order_type="market",
        status="closed",
        amount=0.001,
        filled=0.001,
        average_price=50000.0,
        cost=50.0,
    )
    exchange.execute_market_order_base.return_value = OrderResult(
        order_id="s-1",
        symbol="SOL/USDT",
        side="sell",
        order_type="market",
        status="closed",
        amount=1.0,
        filled=1.0,
        average_price=110.0,
        cost=110.0,
    )

    # 1. Dip Buyer: peak 100 -> drops 6% to 94 -> triggers buy
    dip = storage.add_strategy(
        1, 10, "dip_buy", "BTC/USDT", "tick", {"drop_pct": 5.0, "usdt_amount": 30.0}, auto_trade=True
    )
    # 2. TP Ladder: entry 100 -> +6% TP1 -> +11% TP2 -> -6% trail completes
    ladder = storage.add_strategy(
        1,
        10,
        "tp_ladder",
        "SOL/USDT",
        "tick",
        {"entry_price": 100.0, "highest_price": 100.0, "tp1_pct": 5.0, "tp2_pct": 10.0, "trail_pct": 5.0, "step": 0},
        auto_trade=True,
    )

    engine = AutomationEngine(settings, exchange, storage, notify)
    exchange.get_tickers_batch.return_value = {
        "BTC/USDT": _ticker("BTC/USDT", 100.0),
        "SOL/USDT": _ticker("SOL/USDT", 100.0),
    }
    await engine.run_tick(now=1000.0)
    assert any(s.id == dip.id and s.params.get("ref_high") == 100.0 for s in storage.list_strategies(1))

    exchange.get_tickers_batch.return_value = {
        "BTC/USDT": _ticker("BTC/USDT", 94.0),
        "SOL/USDT": _ticker("SOL/USDT", 106.0),
    }
    await engine.run_tick(now=5000.0)
    exchange.execute_market_order_usdt.assert_awaited_once_with("BTC/USDT", "buy", 30.0)
    assert any("Dip Buyer Signal" in n[1] for n in notifications)
    assert any("TP Ladder Step 1" in n[1] for n in notifications)

    exchange.get_tickers_batch.return_value = {
        "BTC/USDT": _ticker("BTC/USDT", 95.0),
        "SOL/USDT": _ticker("SOL/USDT", 111.0),
    }
    await engine.run_tick(now=5010.0)
    assert any("TP Ladder Step 2" in n[1] for n in notifications)

    exchange.get_tickers_batch.return_value = {
        "BTC/USDT": _ticker("BTC/USDT", 95.0),
        "SOL/USDT": _ticker("SOL/USDT", 104.0),
    }
    await engine.run_tick(now=5020.0)
    assert any("TP Ladder Completed" in n[1] for n in notifications)
    ladder_after = next(s for s in storage.list_strategies(1, enabled_only=False) if s.id == ladder.id)
    assert ladder_after.enabled is False
    storage.delete_strategy(dip.id, 1)

    # 3-5. Bollinger Bounce, Volume Breakout, and MACD Trend
    bb_strat = storage.add_strategy(1, 10, "bb_bounce", "BTC/USDT", "1h", {"usdt_amount": 25.0}, auto_trade=False)
    brk_strat = storage.add_strategy(1, 10, "breakout", "BTC/USDT", "1h", {"usdt_amount": 25.0, "vol_mult": 1.5}, auto_trade=False)
    macd_strat = storage.add_strategy(1, 10, "macd", "BTC/USDT", "1h", {"usdt_amount": 25.0}, auto_trade=False)

    # Seed neutral/flat first tick (60 flat bars around 100)
    flat_candles = [[i * 3600000.0, 100.0, 101.0, 99.0, 100.0, 10.0] for i in range(60)]
    exchange.get_tickers_batch.return_value = {"BTC/USDT": _ticker("BTC/USDT", 100.0)}
    exchange.get_ohlcv.return_value = flat_candles
    await engine.run_tick(now=6000.0)

    notifications.clear()
    # Oversold sharp drop -> triggers BB Bounce bullish (rsi < 35, close <= bb_lower)
    dip_candles = list(flat_candles[:-5]) + [
        [56 * 3600000.0, 99.0, 99.0, 96.0, 96.0, 10.0],
        [57 * 3600000.0, 96.0, 96.0, 92.0, 92.0, 10.0],
        [58 * 3600000.0, 92.0, 92.0, 88.0, 88.0, 10.0],
        [59 * 3600000.0, 88.0, 88.0, 82.0, 82.0, 10.0],
        [60 * 3600000.0, 82.0, 82.0, 75.0, 75.0, 10.0],
    ]
    exchange.get_ohlcv.return_value = dip_candles
    await engine.run_tick(now=6100.0)
    assert any("Bollinger Bounce Signal" in n[1] for n in notifications)

    # High-volume ramp above 20-bar high -> triggers Breakout & MACD Trend bullish
    notifications.clear()
    ramp_candles = [[i * 3600000.0, 95.0, 101.0, 94.0, 96.0 + i * 0.1, 10.0] for i in range(59)]
    ramp_candles.append([60 * 3600000.0, 102.0, 115.0, 101.0, 114.0, 35.0])
    exchange.get_ohlcv.return_value = ramp_candles
    await engine.run_tick(now=6200.0)
    assert any("Volume Breakout Signal" in n[1] for n in notifications)
    assert any("MACD Trend Signal" in n[1] for n in notifications)
    assert len(storage.list_strategies(1, enabled_only=True)) == 3
    del bb_strat, brk_strat, macd_strat
    storage.close()
