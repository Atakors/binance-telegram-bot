"""Tests for CloudflareAiAnalyzer client and format_ai_analysis."""

from __future__ import annotations

import json

import httpx
import pytest

from bot.ai_analyzer import (
    AiAnalyzerError,
    AiMarketAnalysis,
    ChatReply,
    CloudflareAiAnalyzer,
    SuggestedAction,
    detect_mentioned_symbol,
)
from bot.config import Settings
from bot.exchange import OrderBookSummary, TickerInfo
from bot.formatting import format_ai_analysis, format_chat_reply
from bot.indicators import TechnicalAnalysis


def _sample_inputs() -> tuple[TickerInfo, TechnicalAnalysis, OrderBookSummary]:
    ticker = TickerInfo(
        symbol="BTC/USDT",
        last=50000.0,
        bid=49995.0,
        ask=50005.0,
        percentage=1.25,
        high=51000.0,
        low=49000.0,
        quote_volume=1200000.0,
    )
    ta = TechnicalAnalysis(
        symbol="BTC/USDT",
        timeframe="1h",
        last_close=50000.0,
        ema_fast=50200.0,
        ema_slow=49800.0,
        ema_trend=49000.0,
        rsi_14=56.4,
        macd_line=120.0,
        macd_signal=100.0,
        macd_hist=20.0,
        bb_upper=51200.0,
        bb_mid=50000.0,
        bb_lower=48800.0,
        atr_14=350.0,
        trend_bias="BULLISH",
        signals=["EMA 9 > EMA 21"],
    )
    book = OrderBookSummary(
        symbol="BTC/USDT",
        bids=[(49995.0, 2.0)],
        asks=[(50005.0, 1.5)],
        spread_abs=10.0,
        spread_pct=0.02,
        bid_volume=2.0,
        ask_volume=1.5,
    )
    return ticker, ta, book


async def test_ai_analyzer_health_and_analyze() -> None:
    seen_headers: list[str | None] = []
    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(
                200,
                json={"ok": True, "service": "binance-market-analyzer", "model": "llama-3.3"},
            )
        if request.url.path == "/analyze":
            seen_headers.append(request.headers.get("authorization"))
            seen_bodies.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "model": "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
                    "symbol": "BTC/USDT",
                    "timeframe": "1h",
                    "analysis": {
                        "verdict": "BUY",
                        "confidence": 74,
                        "regime": "Bullish Momentum",
                        "summary": "EMAs are aligned upward with RSI at 56.4.",
                        "key_levels": {
                            "support": 49000.0,
                            "resistance": 51200.0,
                            "invalidation": 48500.0,
                        },
                        "action_plan": {
                            "bias": "Bullish",
                            "entry_zone": "49800 - 50100",
                            "stop_loss": "48800",
                            "take_profit": "51200",
                        },
                        "risks": ["Resistance near 51.2k"],
                        "answer": "Momentum looks healthy <with room to run>.",
                        "bull_case": "Volume is 1.6x average above $49,800.",
                        "bear_case": "Sellers defended $51,200 twice.",
                        "risk_reward": "Risk $1 to make $2.10",
                        "ea_proposal": {
                            "action": "BUY",
                            "suggested_usdt": 50.0,
                            "stop_loss_price": 48500.0,
                            "take_profit_price": 51500.0,
                            "trailing_stop_pct": 4.0,
                            "reason": "Buyers are stepping in above support.",
                        },
                    },
                },
            )
        return httpx.Response(404, json={"ok": False, "error": "Not found"})

    settings = Settings(
        _env_file=None,
        CF_ANALYZER_URL="https://example.workers.dev",
        CF_ANALYZER_TOKEN="secret-token",
    )
    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        analyzer = CloudflareAiAnalyzer(settings, client=client)
        health = await analyzer.health()
        assert health["ok"] is True

        ticker, ta, book = _sample_inputs()
        result = await analyzer.analyze(
            "BTC/USDT",
            "1h",
            ticker,
            ta,
            book,
            [49500.0, 50000.0],
            question="Is momentum healthy?",
            portfolio_context={"free_usdt": 500.0, "max_order_usdt": 200.0},
            market_structure={"volume_ratio": 1.6, "bb_position_pct": 65.0},
            multi_timeframe={"alignment": "ALL_BULLISH"},
        )

    assert seen_headers == ["Bearer secret-token"]
    assert seen_bodies[0]["question"] == "Is momentum healthy?"
    assert seen_bodies[0]["portfolio_context"]["free_usdt"] == 500.0
    assert seen_bodies[0]["market_structure"]["volume_ratio"] == 1.6
    assert seen_bodies[0]["multi_timeframe"]["alignment"] == "ALL_BULLISH"
    assert result.verdict == "BUY"
    assert result.confidence == 74
    assert result.support == 49000.0
    assert result.bull_case is not None
    assert result.bear_case is not None
    assert result.risk_reward == "Risk $1 to make $2.10"
    assert result.ea_proposal is not None
    assert result.ea_proposal.action == "BUY"
    assert result.ea_proposal.suggested_usdt == 50.0

    html_msg = format_ai_analysis(result)
    assert "BUY" in html_msg
    assert "Both Sides:" in html_msg
    assert "Risk vs. Reward" in html_msg
    assert "Expert Advisor Plan" in html_msg
    assert "&lt;with room to run&gt;" in html_msg
    assert "Not financial advice." in html_msg


async def test_ai_analyzer_errors() -> None:
    unconfigured = CloudflareAiAnalyzer(Settings(_env_file=None, CF_ANALYZER_URL=""))
    ticker, ta, book = _sample_inputs()
    with pytest.raises(AiAnalyzerError, match="not configured"):
        await unconfigured.analyze("BTC/USDT", "1h", ticker, ta, book, [50000.0])

    def fail_handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(401, json={"ok": False, "error": "Unauthorized"})

    settings = Settings(_env_file=None, CF_ANALYZER_URL="https://example.workers.dev")
    async with httpx.AsyncClient(transport=httpx.MockTransport(fail_handler)) as client:
        analyzer = CloudflareAiAnalyzer(settings, client=client)
        with pytest.raises(AiAnalyzerError, match="Unauthorized"):
            await analyzer.analyze("BTC/USDT", "1h", ticker, ta, book, [50000.0])


def test_format_ai_analysis_smoke() -> None:
    item = AiMarketAnalysis(
        symbol="ETH/USDT",
        timeframe="4h",
        model="@cf/meta/llama-3.3-70b-instruct-fp8-fast",
        verdict="STRONG_SELL",
        confidence=81,
        regime="Downtrend",
        summary="Price below EMA 50.",
        support=2000.0,
        resistance=2400.0,
        invalidation=2450.0,
        bias="Bearish",
        entry_zone="Wait",
        stop_loss="2450",
        take_profit="2000",
        risks=["Short squeeze"],
        answer=None,
    )
    rendered = format_ai_analysis(item)
    assert "STRONG_SELL" in rendered
    assert "ETH/USDT, 4h" in rendered
    assert "What's Happening:" in rendered


def test_detect_mentioned_symbol() -> None:
    class _Norm:
        @staticmethod
        def normalize_symbol(raw: str) -> str:
            cleaned = raw.upper().replace("/", "")
            if cleaned in ("BTC", "BTCUSDT"):
                return "BTC/USDT"
            if cleaned in ("SOL", "SOLUSDT"):
                return "SOL/USDT"
            if cleaned in ("ETH", "ETHUSDT"):
                return "ETH/USDT"
            raise ValueError(raw)

    watchlist = ["BTC/USDT", "SOL/USDT"]
    assert detect_mentioned_symbol("should I buy SOL right now?", _Norm(), watchlist) == "SOL/USDT"
    assert detect_mentioned_symbol("how about ethusdt dip?", _Norm(), watchlist) == "ETH/USDT"
    assert detect_mentioned_symbol("review my portfolio", _Norm(), watchlist) is None


async def test_ai_analyzer_chat_and_format() -> None:
    seen_urls: list[str] = []
    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        seen_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "ok": True,
                "model": "@cf/google/gemma-4-26b-a4b-it",
                "reply": "SOL looks stronger than BTC <for now>.",
                "suggested_action": {"type": "buy", "symbol": "SOL/USDT", "usdt": 35},
            },
        )

    settings = Settings(
        _env_file=None,
        CF_ANALYZER_URL="https://example.workers.dev",
        CF_ANALYZER_TOKEN="chat-secret",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        analyzer = CloudflareAiAnalyzer(settings, client=client)
        res = await analyzer.chat(
            [{"role": "user", "content": "Compare BTC and SOL"}],
            context={"mode": "TESTNET", "free_usdt": 250.0},
        )

    assert seen_urls == ["https://example.workers.dev/chat"]
    assert seen_bodies[0]["messages"][0]["content"] == "Compare BTC and SOL"
    assert seen_bodies[0]["context"]["mode"] == "TESTNET"
    assert isinstance(res, ChatReply)
    assert res.suggested_action == SuggestedAction(action_type="buy", symbol="SOL/USDT", usdt=35.0)
    rendered = format_chat_reply(res)
    assert "AI Chat" in rendered
    assert "&lt;for now&gt;" in rendered


async def test_ai_analyzer_chat_add_strategy_action() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            json={
                "ok": True,
                "model": "@cf/google/gemma-4-26b-a4b-it",
                "reply": "I prepared a Grid strategy for BTC/USDT.",
                "suggested_action": {
                    "type": "add_strat",
                    "symbol": "BTC/USDT",
                    "usdt": 40,
                    "strategy_type": "grid",
                    "timeframe": "tick",
                    "auto_trade": True,
                    "lower": 58000,
                    "upper": 66000,
                    "levels": 5,
                },
            },
        )

    settings = Settings(
        _env_file=None,
        CF_ANALYZER_URL="https://example.workers.dev",
        CF_ANALYZER_TOKEN="chat-secret",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        analyzer = CloudflareAiAnalyzer(settings, client=client)
        res = await analyzer.chat([{"role": "user", "content": "add a grid strategy"}])

    assert res.suggested_action == SuggestedAction(
        action_type="add_strat",
        symbol="BTC/USDT",
        usdt=40.0,
        strategy_type="grid",
        timeframe="tick",
        auto_trade=True,
        lower=58000.0,
        upper=66000.0,
        levels=5,
    )


async def test_ai_analyzer_chat_sltp_and_controls_and_context() -> None:
    from unittest.mock import AsyncMock

    from bot.ai_analyzer import gather_chat_context
    from bot.exchange import (
        AssetBalance,
        BinanceService,
        ExchangeError,
        OpenOrder,
        PortfolioSnapshot,
    )
    from bot.storage import BotStorage

    actions = [
        {
            "ok": True,
            "model": "@cf/google/gemma-4-26b-a4b-it",
            "reply": "Set a 5% trailing stop on SOL.",
            "suggested_action": {
                "type": "add_sltp",
                "symbol": "SOL/USDT",
                "stop_loss": 92.0,
                "take_profit": 120.0,
                "trailing_pct": 5.0,
            },
        },
        {
            "ok": True,
            "model": "@cf/google/gemma-4-26b-a4b-it",
            "reply": "Ready to toggle strategy #2.",
            "suggested_action": {"type": "toggle_strat", "strategy_id": 2},
        },
        {
            "ok": True,
            "model": "@cf/google/gemma-4-26b-a4b-it",
            "reply": "Ready to pause all bots.",
            "suggested_action": {"type": "toggle_pause", "paused": True},
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(200, json=actions.pop(0))

    settings = Settings(
        _env_file=None,
        BINANCE_API_KEY="k",
        BINANCE_API_SECRET="s",
        CF_ANALYZER_URL="https://example.workers.dev",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        analyzer = CloudflareAiAnalyzer(settings, client=client)
        r1 = await analyzer.chat([{"role": "user", "content": "protect my SOL"}])
        r2 = await analyzer.chat([{"role": "user", "content": "pause strategy 2"}])
        r3 = await analyzer.chat([{"role": "user", "content": "pause bots"}])

    assert r1.suggested_action == SuggestedAction(
        action_type="add_sltp",
        symbol="SOL/USDT",
        stop_loss=92.0,
        take_profit=120.0,
        trailing_pct=5.0,
    )
    assert r2.suggested_action == SuggestedAction(
        action_type="toggle_strat",
        strategy_id=2,
    )
    assert r3.suggested_action == SuggestedAction(
        action_type="toggle_pause",
        paused=True,
    )

    storage = BotStorage(":memory:")
    try:
        storage.log_trade(100, "SOL/USDT", "buy", 2.0, 95.0, 190.0, "manual", "ord-1")
        exchange = AsyncMock(spec=BinanceService)
        exchange.normalize_symbol.side_effect = ExchangeError("skip")
        sol_ticker = TickerInfo("SOL/USDT", 100.0, 99.9, 100.1, 2.5, 102.0, 96.0, 100000.0)
        exchange.get_tickers_batch.return_value = {"SOL/USDT": sol_ticker}
        exchange.get_balances.return_value = PortfolioSnapshot(
            balances=[AssetBalance("SOL", 2.0, 0.0, 2.0, 200.0)],
            total_usdt=200.0,
        )
        exchange.get_open_orders.return_value = [
            OpenOrder(
                order_id="o-77",
                symbol="SOL/USDT",
                side="sell",
                order_type="limit",
                price=125.0,
                amount=1.0,
                filled=0.0,
                remaining=1.0,
                status="open",
            )
        ]

        ctx = await gather_chat_context(settings, exchange, storage, 100, "my orders history")
        assert len(ctx["recent_trades"]) == 1
        assert ctx["recent_trades"][0]["symbol"] == "SOL/USDT"
        assert ctx["recent_trades"][0]["cost_usdt"] == 190.0
        assert len(ctx["open_orders"]) == 1
        assert ctx["open_orders"][0]["order_id"] == "o-77"
        assert "SOL/USDT" in ctx["unprotected_positions"]
    finally:
        storage.close()
