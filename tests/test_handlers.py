"""Integration tests for bot.handlers.BotHandlers."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

from bot.ai_analyzer import (
    AiMarketAnalysis,
    ChatReply,
    CloudflareAiAnalyzer,
    EaProposal,
    SuggestedAction,
)
from bot.config import Settings
from bot.exchange import (
    AssetBalance,
    BinanceService,
    ExchangeError,
    OrderBookSummary,
    OrderPreview,
    OrderResult,
    PortfolioSnapshot,
    TickerInfo,
)
from bot.handlers import BotHandlers
from bot.pending_orders import PendingOrderStore
from bot.storage import BotStorage


def _make_message_update(user_id: int) -> tuple[SimpleNamespace, AsyncMock]:
    reply_text = AsyncMock()
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=user_id, username="tester"),
        effective_chat=SimpleNamespace(id=user_id),
        effective_message=SimpleNamespace(reply_text=reply_text),
        callback_query=None,
    )
    return update, reply_text


def _make_callback_update(user_id: int, data: str) -> tuple[SimpleNamespace, SimpleNamespace]:
    query = SimpleNamespace(
        data=data,
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
    )
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=user_id, username="tester"),
        effective_message=None,
        callback_query=query,
    )
    return update, query


async def test_auth_checks() -> None:
    # Empty ALLOWED_USER_IDS guides user to /whoami
    settings_empty = Settings(_env_file=None, ALLOWED_USER_IDS="")
    exchange = AsyncMock(spec=BinanceService)
    handlers = BotHandlers(settings_empty, exchange, PendingOrderStore())

    update, reply = _make_message_update(12345)
    await handlers.balance(update, SimpleNamespace(args=[]))
    reply.assert_awaited_once()
    assert "12345" in reply.call_args.args[0]
    exchange.get_balances.assert_not_called()

    # Non-whitelisted user blocked
    settings_strict = Settings(_env_file=None, ALLOWED_USER_IDS="999")
    handlers_strict = BotHandlers(settings_strict, exchange, PendingOrderStore())
    update2, reply2 = _make_message_update(12345)
    await handlers_strict.price(update2, SimpleNamespace(args=["BTC"]))
    assert "Unauthorized" in reply2.call_args.args[0]
    exchange.get_ticker.assert_not_called()


async def test_buy_confirm_and_cancel_flow() -> None:
    settings = Settings(
        _env_file=None,
        ALLOWED_USER_IDS="100",
        BINANCE_API_KEY="k",
        BINANCE_API_SECRET="s",
    )
    preview = OrderPreview(
        symbol="BTC/USDT",
        side="buy",
        order_type="market",
        amount=0.001,
        limit_price=None,
        reference_price=50000.0,
        estimated_total=50.0,
        quote_currency="USDT",
    )
    order_result = OrderResult(
        order_id="777",
        symbol="BTC/USDT",
        side="buy",
        order_type="market",
        status="closed",
        amount=0.001,
        filled=0.001,
        average_price=50000.0,
        cost=50.0,
    )

    exchange = AsyncMock(spec=BinanceService)
    exchange.preview_order.return_value = preview
    exchange.place_order.return_value = order_result
    exchange.cancel_order.return_value = {"id": "777", "symbol": "BTC/USDT"}

    store = PendingOrderStore(ttl_seconds=60)
    handlers = BotHandlers(settings, exchange, store)

    # 1. /buy creates preview with Confirm & Cancel buttons
    update, reply = _make_message_update(100)
    await handlers.buy(update, SimpleNamespace(args=["BTC", "50usdt"]))
    reply.assert_awaited_once()
    markup = reply.call_args.kwargs["reply_markup"]
    confirm_cb = markup.inline_keyboard[0][0].callback_data
    cancel_cb = markup.inline_keyboard[0][1].callback_data
    assert confirm_cb.startswith("ok:")
    assert cancel_cb.startswith("no:")

    # 2. Clicking Cancel discards without placing order
    cb_cancel, query_cancel = _make_callback_update(100, cancel_cb)
    await handlers.on_callback(cb_cancel, SimpleNamespace())
    query_cancel.answer.assert_awaited_once()
    query_cancel.edit_message_text.assert_awaited_once()
    assert "cancelled" in query_cancel.edit_message_text.call_args.args[0].lower()
    exchange.place_order.assert_not_called()

    # 3. Fresh /buy + Confirm places order and edits message
    update2, reply2 = _make_message_update(100)
    await handlers.buy(update2, SimpleNamespace(args=["BTC", "50usdt"]))
    confirm_cb2 = reply2.call_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data

    cb_ok, query_ok = _make_callback_update(100, confirm_cb2)
    await handlers.on_callback(cb_ok, SimpleNamespace())
    exchange.place_order.assert_awaited_once_with(preview)
    assert "777" in query_ok.edit_message_text.call_args.args[0]

    # 4. /cancel command calls exchange.cancel_order
    update3, reply3 = _make_message_update(100)
    await handlers.cancel(update3, SimpleNamespace(args=["777", "BTC"]))
    exchange.cancel_order.assert_awaited_once_with("777", "BTC")
    assert "777" in reply3.call_args.args[0]


async def test_max_commands_and_journal() -> None:
    settings = Settings(
        _env_file=None,
        ALLOWED_USER_IDS="100",
        BINANCE_API_KEY="k",
        BINANCE_API_SECRET="s",
        MAX_ORDER_USDT=500.0,
    )
    storage = BotStorage(":memory:")
    exchange = AsyncMock(spec=BinanceService)
    exchange.normalize_symbol.side_effect = lambda s: (
        "BTC/USDT" if s.upper() in ("BTC", "BTC/USDT", "BTCUSDT") else f"{s.upper()}/USDT"
    )
    exchange.get_ticker.return_value = TickerInfo(
        symbol="BTC/USDT",
        last=60000.0,
        bid=59995.0,
        ask=60005.0,
        percentage=1.5,
        high=61000.0,
        low=58000.0,
        quote_volume=1000000.0,
    )
    exchange.get_tickers_batch.return_value = {
        "BTC/USDT": exchange.get_ticker.return_value
    }
    ohlcv_bullish = []
    p = 100.0
    for i in range(61):
        p += 2.0 if i % 2 == 0 else -1.0
        ohlcv_bullish.append([i * 3600000.0, p - 0.5, p + 1.0, p - 1.0, p, 50.0])
    exchange.get_ohlcv.return_value = ohlcv_bullish

    preview = OrderPreview(
        symbol="BTC/USDT",
        side="buy",
        order_type="market",
        amount=0.001,
        limit_price=None,
        reference_price=60000.0,
        estimated_total=60.0,
        quote_currency="USDT",
    )
    order_result = OrderResult(
        order_id="888",
        symbol="BTC/USDT",
        side="buy",
        order_type="market",
        status="closed",
        amount=0.001,
        filled=0.001,
        average_price=60000.0,
        cost=60.0,
    )
    exchange.preview_order.return_value = preview
    exchange.place_order.return_value = order_result

    handlers = BotHandlers(settings, exchange, PendingOrderStore(), storage)

    # /menu renders dashboard with watchlist buttons
    u_menu, r_menu = _make_message_update(100)
    await handlers.menu(u_menu, SimpleNamespace(args=[]))
    assert "Trading Dashboard" in r_menu.call_args.args[0]
    assert r_menu.call_args.kwargs["reply_markup"] is not None

    # /ta computes pure-Python indicators
    u_ta, r_ta = _make_message_update(100)
    await handlers.ta(u_ta, SimpleNamespace(args=["BTC", "1h"]))
    assert "Technical Analysis" in r_ta.call_args.args[0]
    assert "BULLISH" in r_ta.call_args.args[0]

    # /alert, /sltp, /dca, /strat persist to SQLite
    u_alt, r_alt = _make_message_update(100)
    await handlers.alert(u_alt, SimpleNamespace(args=["BTC", "above", "65000"]))
    assert "Price Alert" in r_alt.call_args.args[0]
    assert len(storage.list_alerts(100)) == 1

    u_sl, r_sl = _make_message_update(100)
    await handlers.sltp(u_sl, SimpleNamespace(args=["BTC", "0.001", "55000", "70000"]))
    assert "SL/TP Rule" in r_sl.call_args.args[0]
    assert len(storage.list_sl_tp(100)) == 1

    u_dca, r_dca = _make_message_update(100)
    await handlers.dca(u_dca, SimpleNamespace(args=["add", "BTC", "25", "1d"]))
    assert "DCA Plan" in r_dca.call_args.args[0]
    assert len(storage.list_dca(100)) == 1

    u_str, r_str = _make_message_update(100)
    await handlers.strat(u_str, SimpleNamespace(args=["grid", "BTC", "55000", "65000", "5", "25"]))
    assert "Grid Strategy" in r_str.call_args.args[0]
    assert len(storage.list_strategies(100)) == 1

    # /pause & /resume toggle storage flag
    u_p, _ = _make_message_update(100)
    await handlers.pause(u_p, SimpleNamespace(args=[]))
    assert storage.is_trading_paused() is True
    u_r, _ = _make_message_update(100)
    await handlers.resume(u_r, SimpleNamespace(args=[]))
    assert storage.is_trading_paused() is False

    # Confirming /buy logs trade to journal and /pnl reports it
    u_b, r_b = _make_message_update(100)
    await handlers.buy(u_b, SimpleNamespace(args=["BTC", "60usdt"]))
    cb_data = r_b.call_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
    cb_u, _ = _make_callback_update(100, cb_data)
    await handlers.on_callback(cb_u, SimpleNamespace())
    assert len(storage.list_journal(100)) == 1

    u_pnl, r_pnl = _make_message_update(100)
    await handlers.pnl(u_pnl, SimpleNamespace(args=[]))
    assert "PnL Report" in r_pnl.call_args.args[0]
    storage.close()


async def test_ai_command_and_callback() -> None:
    settings = Settings(
        _env_file=None,
        ALLOWED_USER_IDS="100",
        CF_ANALYZER_URL="https://example.workers.dev",
    )
    storage = BotStorage(":memory:")
    exchange = AsyncMock(spec=BinanceService)
    exchange.normalize_symbol.return_value = "BTC/USDT"
    exchange.get_ticker.return_value = TickerInfo(
        symbol="BTC/USDT",
        last=50000.0,
        bid=49995.0,
        ask=50005.0,
        percentage=1.0,
        high=51000.0,
        low=49000.0,
        quote_volume=500000.0,
    )
    exchange.get_orderbook_summary.return_value = OrderBookSummary(
        symbol="BTC/USDT",
        bids=[(49995.0, 2.0)],
        asks=[(50005.0, 1.5)],
        spread_abs=10.0,
        spread_pct=0.02,
        bid_volume=2.0,
        ask_volume=1.5,
    )
    ohlcv = []
    p = 100.0
    for i in range(61):
        p += 2.0 if i % 2 == 0 else -1.0
        ohlcv.append([i * 3600000.0, p - 0.5, p + 1.0, p - 1.0, p, 50.0])
    exchange.get_ohlcv.return_value = ohlcv

    ai_analyzer = AsyncMock(spec=CloudflareAiAnalyzer)
    ai_analyzer.analyze.return_value = AiMarketAnalysis(
        symbol="BTC/USDT",
        timeframe="1h",
        model="@cf/meta/llama-3.3-70b-instruct-fp8-fast",
        verdict="BUY",
        confidence=78,
        regime="Bullish Trend",
        summary="Strong upward momentum.",
        support=49000.0,
        resistance=51500.0,
        invalidation=48500.0,
        bias="Bullish",
        entry_zone="49800-50100",
        stop_loss="48500",
        take_profit="51500",
        risks=["Volatility spike"],
        answer="Yes, trend favors upside.",
    )

    handlers = BotHandlers(settings, exchange, PendingOrderStore(), storage, ai_analyzer)

    # /ai BTC should I buy now? -> defaults timeframe to 1h and passes question
    u_q, r_q = _make_message_update(100)
    await handlers.ai(u_q, SimpleNamespace(args=["BTC", "should", "I", "buy", "now?"]))
    assert ai_analyzer.analyze.call_args.kwargs["timeframe"] == "1h"
    assert ai_analyzer.analyze.call_args.kwargs["question"] == "should I buy now?"
    assert "AI Market Analyzer" in r_q.call_args.args[0]

    # /ai BTC 4h -> explicit timeframe
    u_tf, _ = _make_message_update(100)
    await handlers.ai(u_tf, SimpleNamespace(args=["BTC", "4h"]))
    assert ai_analyzer.analyze.call_args.kwargs["timeframe"] == "4h"

    # Inline callback ai:BTCUSDT:4h edits status then edits final result
    cb_ai, query_ai = _make_callback_update(100, "ai:BTCUSDT:4h")
    await handlers.on_callback(cb_ai, SimpleNamespace())
    assert query_ai.edit_message_text.await_count == 2
    assert "AI Market Analyzer" in query_ai.edit_message_text.call_args.args[0]
    storage.close()


async def test_submenus_reply_keyboard_and_ea_trade_flow() -> None:
    settings = Settings(
        _env_file=None,
        ALLOWED_USER_IDS="100",
        BINANCE_API_KEY="k",
        BINANCE_API_SECRET="s",
        MAX_ORDER_USDT=500.0,
        CF_ANALYZER_URL="https://example.workers.dev",
    )
    storage = BotStorage(":memory:")
    exchange = AsyncMock(spec=BinanceService)
    exchange.normalize_symbol.return_value = "BTC/USDT"
    exchange.get_free_balance.return_value = 250.0
    exchange.get_ticker.return_value = TickerInfo(
        symbol="BTC/USDT",
        last=50000.0,
        bid=49995.0,
        ask=50005.0,
        percentage=2.0,
        high=51000.0,
        low=48000.0,
        quote_volume=500000.0,
    )
    exchange.get_tickers_batch.return_value = {"BTC/USDT": exchange.get_ticker.return_value}
    exchange.get_orderbook_summary.return_value = OrderBookSummary(
        symbol="BTC/USDT",
        bids=[(49995.0, 2.0)],
        asks=[(50005.0, 1.5)],
        spread_abs=10.0,
        spread_pct=0.02,
        bid_volume=2.0,
        ask_volume=1.5,
    )
    ohlcv = []
    p = 100.0
    for i in range(61):
        p += 2.0 if i % 2 == 0 else -1.0
        ohlcv.append([i * 3600000.0, p - 0.5, p + 1.0, p - 1.0, p, 50.0])
    exchange.get_ohlcv.return_value = ohlcv
    exchange.preview_order.return_value = OrderPreview(
        symbol="BTC/USDT",
        side="buy",
        order_type="market",
        amount=0.001,
        limit_price=None,
        reference_price=50000.0,
        estimated_total=50.0,
        quote_currency="USDT",
    )
    exchange.execute_market_order_usdt.return_value = OrderResult(
        order_id="444",
        symbol="BTC/USDT",
        side="buy",
        order_type="market",
        status="closed",
        amount=0.001,
        filled=0.001,
        average_price=50000.0,
        cost=50.0,
    )

    ai_analyzer = AsyncMock(spec=CloudflareAiAnalyzer)
    ai_analyzer.analyze.return_value = AiMarketAnalysis(
        symbol="BTC/USDT",
        timeframe="1h",
        model="@cf/meta/llama-3.3-70b-instruct-fp8-fast",
        verdict="BUY",
        confidence=80,
        regime="Oversold Dip",
        summary="Price dipped into support and buyers are returning.",
        support=48500.0,
        resistance=53000.0,
        invalidation=48000.0,
        bias="Buy",
        entry_zone="49800-50200",
        stop_loss="48500",
        take_profit="53000",
        risks=["Sudden dip"],
        answer=None,
        ea_proposal=EaProposal(
            action="BUY",
            suggested_usdt=50.0,
            stop_loss_price=48500.0,
            take_profit_price=53000.0,
            trailing_stop_pct=4.0,
            reason="Good risk-to-reward near support.",
        ),
    )

    handlers = BotHandlers(settings, exchange, PendingOrderStore(), storage, ai_analyzer)

    # 1. Persistent bottom keyboard tap -> Expert Advisor submenu
    reply_text = AsyncMock()
    u_btn = SimpleNamespace(
        effective_user=SimpleNamespace(id=100, username="tester"),
        effective_chat=SimpleNamespace(id=100),
        effective_message=SimpleNamespace(text="🤖 Expert Advisor", reply_text=reply_text),
        callback_query=None,
    )
    await handlers.on_menu_button(u_btn, SimpleNamespace())
    assert "Expert Advisor" in reply_text.call_args.args[0]

    # 2. Submenu navigation sub:markets
    cb_mkt, q_mkt = _make_callback_update(100, "sub:markets")
    await handlers.on_callback(cb_mkt, SimpleNamespace())
    assert "Markets &amp; Charts" in q_mkt.edit_message_text.call_args.args[0]

    # 3. /ea BTC -> 1-tap Buy + SL/TP -> Confirm -> executes order & arms SlTpRule
    u_ea, r_ea = _make_message_update(100)
    await handlers.ea(u_ea, SimpleNamespace(args=["BTC"]))
    ea_markup = r_ea.call_args.kwargs["reply_markup"]
    eabuy_cb = ea_markup.inline_keyboard[0][0].callback_data
    assert eabuy_cb.startswith("eabuy:")

    cb_prev, q_prev = _make_callback_update(100, eabuy_cb)
    await handlers.on_callback(cb_prev, SimpleNamespace())
    confirm_cb = q_prev.edit_message_text.call_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
    assert confirm_cb.startswith("eaok:")

    cb_ok, q_ok = _make_callback_update(100, confirm_cb)
    await handlers.on_callback(cb_ok, SimpleNamespace())
    exchange.execute_market_order_usdt.assert_awaited_once_with("BTC/USDT", "buy", 50.0)
    assert "Safety Rule" in q_ok.edit_message_text.call_args.args[0]
    assert len(storage.list_sl_tp(100, active_only=True)) == 1
    assert storage.list_journal(100)[0].source == "ea"
    storage.close()


async def test_ai_chat_mode_and_one_off_flow() -> None:
    settings = Settings(
        _env_file=None,
        ALLOWED_USER_IDS="100",
        BINANCE_API_KEY="k",
        BINANCE_API_SECRET="s",
        MAX_ORDER_USDT=500.0,
        CF_ANALYZER_URL="https://example.workers.dev",
    )
    storage = BotStorage(":memory:")
    exchange = AsyncMock(spec=BinanceService)

    def _norm(raw: str) -> str:
        cleaned = raw.upper().replace("/", "")
        if cleaned in ("BTC", "BTCUSDT"):
            return "BTC/USDT"
        if cleaned in ("SOL", "SOLUSDT"):
            return "SOL/USDT"
        raise ExchangeError(f"Unsupported pair: {raw}")

    exchange.normalize_symbol.side_effect = _norm
    btc_ticker = TickerInfo(
        symbol="BTC/USDT",
        last=50000.0,
        bid=49995.0,
        ask=50005.0,
        percentage=2.0,
        high=51000.0,
        low=48000.0,
        quote_volume=500000.0,
    )
    sol_ticker = TickerInfo(
        symbol="SOL/USDT",
        last=100.0,
        bid=99.9,
        ask=100.1,
        percentage=1.5,
        high=103.0,
        low=97.0,
        quote_volume=250000.0,
    )
    exchange.get_tickers_batch.return_value = {
        "BTC/USDT": btc_ticker,
        "SOL/USDT": sol_ticker,
    }
    exchange.get_ticker.return_value = btc_ticker
    exchange.get_balances.return_value = PortfolioSnapshot(
        balances=[
            AssetBalance(
                asset="USDT",
                free=250.0,
                used=0.0,
                total=250.0,
                usdt_value=250.0,
            )
        ],
        total_usdt=250.0,
    )
    exchange.get_orderbook_summary.return_value = OrderBookSummary(
        symbol="BTC/USDT",
        bids=[(49995.0, 2.0)],
        asks=[(50005.0, 1.5)],
        spread_abs=10.0,
        spread_pct=0.02,
        bid_volume=2.0,
        ask_volume=1.5,
    )
    ohlcv = []
    p = 100.0
    for i in range(61):
        p += 2.0 if i % 2 == 0 else -1.0
        ohlcv.append([i * 3600000.0, p - 0.5, p + 1.0, p - 1.0, p, 50.0])
    exchange.get_ohlcv.return_value = ohlcv

    ai_analyzer = AsyncMock(spec=CloudflareAiAnalyzer)
    ai_analyzer.chat.return_value = ChatReply(
        model="@cf/google/gemma-4-26b-a4b-it",
        reply="BTC looks steady.",
        suggested_action=SuggestedAction(
            action_type="buy", symbol="BTC/USDT", usdt=50.0
        ),
    )

    handlers = BotHandlers(
        settings, exchange, PendingOrderStore(), storage, ai_analyzer
    )

    def _make_text_update(text: str) -> tuple[SimpleNamespace, AsyncMock]:
        reply_mock = AsyncMock()
        upd = SimpleNamespace(
            effective_user=SimpleNamespace(id=100, username="tester"),
            effective_chat=SimpleNamespace(id=100),
            effective_message=SimpleNamespace(text=text, reply_text=reply_mock),
            callback_query=None,
        )
        return upd, reply_mock

    # a. Plain text while Chat Mode is OFF does NOT call ai_analyzer.chat
    u_off, r_off = _make_text_update("Hello there")
    await handlers.on_menu_button(u_off, SimpleNamespace())
    assert ai_analyzer.chat.await_count == 0
    r_off.assert_not_awaited()

    # b. Tapping "💬 AI Chat" enables Chat Mode and sends welcome hub
    u_btn, r_btn = _make_text_update("💬 AI Chat")
    await handlers.on_menu_button(u_btn, SimpleNamespace())
    assert storage.is_chat_mode(100) is True
    assert "AI Trading Chat" in r_btn.call_args.args[0]

    # c. Free text routes to ai_analyzer.chat, persists memory, renders safe qb button
    u_q, r_q = _make_text_update("How is BTC looking?")
    await handlers.on_menu_button(u_q, SimpleNamespace())
    assert ai_analyzer.chat.await_count == 1
    history = storage.get_chat_history(100)
    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[1]["content"] == "BTC looks steady."
    chat_markup = r_q.call_args.kwargs["reply_markup"]
    assert chat_markup.inline_keyboard[0][0].callback_data == "qb:BTCUSDT:50"
    exchange.execute_market_order_usdt.assert_not_awaited()
    exchange.place_order.assert_not_awaited()

    # d. /chat clear wipes history
    u_clr, r_clr = _make_message_update(100)
    await handlers.chat(u_clr, SimpleNamespace(args=["clear"]))
    assert len(storage.get_chat_history(100)) == 0
    assert "Cleared" in r_clr.call_args.args[0]

    # e. /chat off disables chat mode and stops free-text routing
    u_stop, r_stop = _make_message_update(100)
    await handlers.chat(u_stop, SimpleNamespace(args=["off"]))
    assert storage.is_chat_mode(100) is False
    assert "paused" in r_stop.call_args.args[0]
    u_off2, r_off2 = _make_text_update("Ignore this plain text")
    await handlers.on_menu_button(u_off2, SimpleNamespace())
    assert ai_analyzer.chat.await_count == 1
    r_off2.assert_not_awaited()

    # f. One-off /chat <question> works even while Chat Mode is OFF
    u_one, r_one = _make_message_update(100)
    await handlers.chat(
        u_one, SimpleNamespace(args=["Should", "I", "hold", "BTC?"])
    )
    assert ai_analyzer.chat.await_count == 2
    assert "BTC looks steady." in r_one.call_args.args[0]

    # g. Callback chat:p:port and chat:off
    cb_port, q_port = _make_callback_update(100, "chat:p:port")
    await handlers.on_callback(cb_port, SimpleNamespace())
    assert ai_analyzer.chat.await_count == 3
    assert "BTC looks steady." in q_port.edit_message_text.call_args.args[0]

    storage.set_chat_mode(100, True)
    cb_off, q_off = _make_callback_update(100, "chat:off")
    await handlers.on_callback(cb_off, SimpleNamespace())
    assert storage.is_chat_mode(100) is False
    assert "paused" in q_off.edit_message_text.call_args.args[0]
    storage.close()


async def test_ai_chat_add_strategy_preview_and_confirm() -> None:
    settings = Settings(
        _env_file=None,
        ALLOWED_USER_IDS="100",
        BINANCE_API_KEY="k",
        BINANCE_API_SECRET="s",
        MAX_ORDER_USDT=500.0,
        CF_ANALYZER_URL="https://example.workers.dev",
    )
    storage = BotStorage(":memory:")
    exchange = AsyncMock(spec=BinanceService)

    def _norm(raw: str) -> str:
        cleaned = raw.upper().replace("/", "")
        if cleaned in ("BTC", "BTCUSDT"):
            return "BTC/USDT"
        if cleaned in ("SOL", "SOLUSDT"):
            return "SOL/USDT"
        raise ExchangeError(f"Unsupported pair: {raw}")

    exchange.normalize_symbol.side_effect = _norm
    btc_ticker = TickerInfo(
        symbol="BTC/USDT",
        last=50000.0,
        bid=49995.0,
        ask=50005.0,
        percentage=2.0,
        high=51000.0,
        low=48000.0,
        quote_volume=500000.0,
    )
    exchange.get_tickers_batch.return_value = {"BTC/USDT": btc_ticker}
    exchange.get_ticker.return_value = btc_ticker
    exchange.get_balances.return_value = PortfolioSnapshot(
        balances=[
            AssetBalance(
                asset="USDT",
                free=250.0,
                used=0.0,
                total=250.0,
                usdt_value=250.0,
            )
        ],
        total_usdt=250.0,
    )
    exchange.get_orderbook_summary.return_value = OrderBookSummary(
        symbol="BTC/USDT",
        bids=[(49995.0, 2.0)],
        asks=[(50005.0, 1.5)],
        spread_abs=10.0,
        spread_pct=0.02,
        bid_volume=2.0,
        ask_volume=1.5,
    )
    ohlcv = []
    p = 100.0
    for i in range(61):
        p += 2.0 if i % 2 == 0 else -1.0
        ohlcv.append([i * 3600000.0, p - 0.5, p + 1.0, p - 1.0, p, 50.0])
    exchange.get_ohlcv.return_value = ohlcv

    ai_analyzer = AsyncMock(spec=CloudflareAiAnalyzer)
    ai_analyzer.chat.return_value = ChatReply(
        model="@cf/google/gemma-4-26b-a4b-it",
        reply="I set up an EMA+RSI starter strategy on BTC/USDT (notify mode).",
        suggested_action=SuggestedAction(
            action_type="add_strat",
            symbol="BTC/USDT",
            usdt=50.0,
            strategy_type="ema_rsi",
            timeframe="1h",
            auto_trade=False,
        ),
    )

    handlers = BotHandlers(
        settings, exchange, PendingOrderStore(), storage, ai_analyzer
    )
    storage.set_chat_mode(100, True)

    u_msg, r_msg = _make_message_update(100)
    u_msg.effective_message.text = "can you add a strategy?"
    await handlers.on_menu_button(u_msg, SimpleNamespace())
    prev_cb = r_msg.call_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
    assert prev_cb.startswith("chatact:prev:")
    assert storage.list_strategies(100) == []

    # Tapping preview renders Confirm & Cancel without saving to DB yet
    cb_prev, q_prev = _make_callback_update(100, prev_cb)
    await handlers.on_callback(cb_prev, SimpleNamespace())
    prev_rows = q_prev.edit_message_text.call_args.kwargs["reply_markup"].inline_keyboard
    ok_cb = prev_rows[0][0].callback_data
    assert ok_cb.startswith("chatact:ok:")
    assert storage.list_strategies(100) == []

    # Tapping Confirm activates the strategy cleanly
    cb_ok, q_ok = _make_callback_update(100, ok_cb)
    await handlers.on_callback(cb_ok, SimpleNamespace())
    strats = storage.list_strategies(100)
    assert len(strats) == 1
    assert strats[0].strategy_type == "ema_rsi"
    assert strats[0].symbol == "BTC/USDT"
    assert strats[0].timeframe == "1h"
    assert strats[0].params == {"usdt_amount": 50.0}
    assert strats[0].auto_trade is False
    assert "Activated" in q_ok.edit_message_text.call_args.args[0]

    # Test add_dca cancel path leaves storage untouched
    ai_analyzer.chat.return_value = ChatReply(
        model="@cf/google/gemma-4-26b-a4b-it",
        reply="I prepared a daily $30 DCA plan for SOL/USDT.",
        suggested_action=SuggestedAction(
            action_type="add_dca",
            symbol="SOL/USDT",
            usdt=30.0,
            interval="1d",
        ),
    )
    u_dca, r_dca = _make_message_update(100)
    u_dca.effective_message.text = "dca $30 daily into SOL"
    await handlers.on_menu_button(u_dca, SimpleNamespace())
    dca_prev_cb = r_dca.call_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
    cb_dp, q_dp = _make_callback_update(100, dca_prev_cb)
    await handlers.on_callback(cb_dp, SimpleNamespace())
    dca_no_cb = q_dp.edit_message_text.call_args.kwargs["reply_markup"].inline_keyboard[0][1].callback_data
    assert dca_no_cb.startswith("chatact:no:")
    cb_no, q_no = _make_callback_update(100, dca_no_cb)
    await handlers.on_callback(cb_no, SimpleNamespace())
    assert "Cancelled" in q_no.edit_message_text.call_args.args[0]
    assert storage.list_dca(100) == []
    storage.close()


async def test_ai_chat_beginner_history_sltp_and_controls() -> None:
    settings = Settings(
        _env_file=None,
        ALLOWED_USER_IDS="100",
        BINANCE_API_KEY="k",
        BINANCE_API_SECRET="s",
        MAX_ORDER_USDT=500.0,
        CF_ANALYZER_URL="https://example.workers.dev",
    )
    storage = BotStorage(":memory:")
    storage.set_chat_mode(100, True)
    storage.log_trade(100, "SOL/USDT", "buy", 2.5, 95.0, 237.5, "manual", "ord-10")
    strat = storage.add_strategy(
        user_id=100,
        chat_id=100,
        strategy_type="ema_rsi",
        symbol="BTC/USDT",
        timeframe="1h",
        params={"usdt_amount": 30.0},
        auto_trade=False,
    )

    exchange = AsyncMock(spec=BinanceService)

    def _norm(raw: str) -> str:
        cleaned = raw.upper().replace("/", "")
        if cleaned in ("BTC", "BTCUSDT"):
            return "BTC/USDT"
        if cleaned in ("SOL", "SOLUSDT"):
            return "SOL/USDT"
        raise ExchangeError(f"Unsupported: {raw}")

    exchange.normalize_symbol.side_effect = _norm
    sol_ticker = TickerInfo("SOL/USDT", 100.0, 99.9, 100.1, 3.0, 103.0, 96.0, 200000.0)
    btc_ticker = TickerInfo("BTC/USDT", 50000.0, 49995.0, 50005.0, 1.0, 50500.0, 49000.0, 400000.0)
    exchange.get_tickers_batch.return_value = {"BTC/USDT": btc_ticker, "SOL/USDT": sol_ticker}
    exchange.get_ticker.return_value = sol_ticker
    exchange.get_free_balance.return_value = 2.5
    exchange.get_balances.return_value = PortfolioSnapshot(
        balances=[AssetBalance("SOL", 2.5, 0.0, 2.5, 250.0)],
        total_usdt=250.0,
    )
    exchange.get_open_orders.return_value = []
    exchange.get_orderbook_summary.return_value = OrderBookSummary(
        symbol="SOL/USDT",
        bids=[(99.9, 5.0)],
        asks=[(100.1, 4.0)],
        spread_abs=0.2,
        spread_pct=0.2,
        bid_volume=5.0,
        ask_volume=4.0,
    )
    ohlcv = []
    p = 90.0
    for i in range(61):
        p += 0.3 if i % 2 == 0 else -0.1
        ohlcv.append([i * 3600000.0, p - 0.2, p + 0.5, p - 0.5, p, 50.0])
    exchange.get_ohlcv.return_value = ohlcv

    ai_analyzer = AsyncMock(spec=CloudflareAiAnalyzer)
    handlers = BotHandlers(settings, exchange, PendingOrderStore(), storage, ai_analyzer)

    # 1. History button + menu:hist view
    ai_analyzer.chat.return_value = ChatReply(
        model="@cf/google/gemma-4-26b-a4b-it",
        reply="You bought 2.5 SOL at $95 ($237.50 total).",
        suggested_action=SuggestedAction(action_type="history"),
    )
    u1, r1 = _make_message_update(100)
    u1.effective_message.text = "my orders history"
    await handlers.on_menu_button(u1, SimpleNamespace())
    hist_cb = r1.call_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
    assert hist_cb == "menu:hist"

    cb_hist, q_hist = _make_callback_update(100, "menu:hist")
    await handlers.on_callback(cb_hist, SimpleNamespace())
    assert "Recent Trade History" in q_hist.edit_message_text.call_args.args[0]
    assert "SOL/USDT" in q_hist.edit_message_text.call_args.args[0]

    # 2. add_sltp preview & confirm creates SlTpRule protecting free SOL
    ai_analyzer.chat.return_value = ChatReply(
        model="@cf/google/gemma-4-26b-a4b-it",
        reply="I prepared a 5% trailing stop for your 2.5 SOL.",
        suggested_action=SuggestedAction(
            action_type="add_sltp", symbol="SOL/USDT", trailing_pct=5.0
        ),
    )
    u2, r2 = _make_message_update(100)
    u2.effective_message.text = "protect my SOL"
    await handlers.on_menu_button(u2, SimpleNamespace())
    sl_prev_cb = r2.call_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
    assert sl_prev_cb.startswith("chatact:prev:")

    cb_sp, q_sp = _make_callback_update(100, sl_prev_cb)
    await handlers.on_callback(cb_sp, SimpleNamespace())
    sl_ok_cb = q_sp.edit_message_text.call_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
    cb_so, q_so = _make_callback_update(100, sl_ok_cb)
    await handlers.on_callback(cb_so, SimpleNamespace())
    rules = storage.list_sl_tp(100, active_only=True)
    assert len(rules) == 1
    assert rules[0].symbol == "SOL/USDT"
    assert rules[0].trailing_pct == 5.0
    assert rules[0].amount == 2.5
    assert "Safety Rule" in q_so.edit_message_text.call_args.args[0]

    # 3. toggle_strat & toggle_pause preview & confirm
    ai_analyzer.chat.return_value = ChatReply(
        model="@cf/google/gemma-4-26b-a4b-it",
        reply=f"Tap below to turn off strategy #{strat.id}.",
        suggested_action=SuggestedAction(action_type="toggle_strat", strategy_id=strat.id),
    )
    u3, r3 = _make_message_update(100)
    u3.effective_message.text = f"turn off strategy {strat.id}"
    await handlers.on_menu_button(u3, SimpleNamespace())
    ts_prev = r3.call_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
    cb_tsp, q_tsp = _make_callback_update(100, ts_prev)
    await handlers.on_callback(cb_tsp, SimpleNamespace())
    ts_ok = q_tsp.edit_message_text.call_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
    cb_tso, _ = _make_callback_update(100, ts_ok)
    await handlers.on_callback(cb_tso, SimpleNamespace())
    assert storage.list_strategies(100)[0].enabled is False

    ai_analyzer.chat.return_value = ChatReply(
        model="@cf/google/gemma-4-26b-a4b-it",
        reply="Tap below to pause all automated trading.",
        suggested_action=SuggestedAction(action_type="toggle_pause", paused=True),
    )
    u4, r4 = _make_message_update(100)
    u4.effective_message.text = "pause all bots"
    await handlers.on_menu_button(u4, SimpleNamespace())
    tp_prev = r4.call_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
    cb_tpp, q_tpp = _make_callback_update(100, tp_prev)
    await handlers.on_callback(cb_tpp, SimpleNamespace())
    tp_ok = q_tpp.edit_message_text.call_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
    cb_tpo, _ = _make_callback_update(100, tp_ok)
    await handlers.on_callback(cb_tpo, SimpleNamespace())
    assert storage.is_trading_paused() is True
    storage.close()


async def test_custom_amount_buy_sell_chat_strategy_and_ea() -> None:
    settings = Settings(
        _env_file=None,
        ALLOWED_USER_IDS="100",
        BINANCE_API_KEY="k",
        BINANCE_API_SECRET="s",
        MAX_ORDER_USDT=500.0,
        CF_ANALYZER_URL="https://example.workers.dev",
    )
    storage = BotStorage(":memory:")
    storage.set_chat_mode(100, True)

    exchange = AsyncMock(spec=BinanceService)
    exchange.normalize_symbol.return_value = "BTC/USDT"
    btc_ticker = TickerInfo("BTC/USDT", 50000.0, 49995.0, 50005.0, 1.0, 50500.0, 49000.0, 400000.0)
    exchange.get_ticker.return_value = btc_ticker
    exchange.get_tickers_batch.return_value = {"BTC/USDT": btc_ticker}
    exchange.get_free_balance.side_effect = lambda asset: 1.0 if asset == "BTC" else 400.0
    exchange.get_balances.return_value = PortfolioSnapshot(
        balances=[AssetBalance("BTC", 1.0, 0.0, 1.0, 50000.0)],
        total_usdt=50000.0,
    )
    exchange.get_open_orders.return_value = []
    exchange.get_orderbook_summary.return_value = OrderBookSummary(
        symbol="BTC/USDT",
        bids=[(49995.0, 2.0)],
        asks=[(50005.0, 1.5)],
        spread_abs=10.0,
        spread_pct=0.02,
        bid_volume=2.0,
        ask_volume=1.5,
    )
    ohlcv = []
    p = 100.0
    for i in range(61):
        p += 1.0 if i % 2 == 0 else -0.5
        ohlcv.append([i * 3600000.0, p - 0.5, p + 1.0, p - 1.0, p, 50.0])
    exchange.get_ohlcv.return_value = ohlcv

    def _preview_side_effect(sym: str, side: str, raw_amount: str) -> OrderPreview:
        return OrderPreview(
            symbol=sym,
            side=side,  # type: ignore[arg-type]
            order_type="market",
            amount=0.001,
            limit_price=None,
            reference_price=50000.0,
            estimated_total=35.0,
            quote_currency="USDT",
        )

    exchange.preview_order.side_effect = _preview_side_effect

    ai_analyzer = AsyncMock(spec=CloudflareAiAnalyzer)
    handlers = BotHandlers(settings, exchange, PendingOrderStore(), storage, ai_analyzer)

    def _make_text(text: str) -> tuple[SimpleNamespace, AsyncMock]:
        reply_mock = AsyncMock()
        upd = SimpleNamespace(
            effective_user=SimpleNamespace(id=100, username="tester"),
            effective_chat=SimpleNamespace(id=100),
            effective_message=SimpleNamespace(text=text, reply_text=reply_mock),
            callback_query=None,
        )
        return upd, reply_mock

    # 1. Coin card renders Custom Buy & Custom Sell buttons
    cb_coin, q_coin = _make_callback_update(100, "menu:coin:BTCUSDT")
    await handlers.on_callback(cb_coin, SimpleNamespace())
    coin_cbs = [
        b.callback_data
        for row in q_coin.edit_message_text.call_args.kwargs["reply_markup"].inline_keyboard
        for b in row
    ]
    assert "camt:buy:BTCUSDT" in coin_cbs
    assert "camt:sell:BTCUSDT" in coin_cbs

    # 2. Custom Buy ("35") while Chat Mode is ON -> intercepts before AI chat
    cb_buy, q_buy = _make_callback_update(100, "camt:buy:BTCUSDT")
    await handlers.on_callback(cb_buy, SimpleNamespace())
    assert "Custom Buy" in q_buy.edit_message_text.call_args.args[0]

    u_amt, r_amt = _make_text("35")
    await handlers.on_menu_button(u_amt, SimpleNamespace())
    ai_analyzer.chat.assert_not_awaited()
    exchange.preview_order.assert_awaited_with("BTC/USDT", "buy", "35usdt")
    buy_prev_cbs = [
        b.callback_data
        for row in r_amt.call_args.kwargs["reply_markup"].inline_keyboard
        for b in row
    ]
    assert any(c.startswith("ok:") for c in buy_prev_cbs)

    # 3. Custom Sell ("30%") -> sells 30% of free balance (0.3 BTC)
    cb_sell, _ = _make_callback_update(100, "camt:sell:BTCUSDT")
    await handlers.on_callback(cb_sell, SimpleNamespace())
    u_sell, r_sell = _make_text("30%")
    await handlers.on_menu_button(u_sell, SimpleNamespace())
    called_sym, called_side, called_spec = exchange.preview_order.call_args.args
    assert (called_sym, called_side) == ("BTC/USDT", "sell")
    assert abs(float(called_spec) - 0.3) < 1e-6

    # 4. Over-cap value warns and stays waiting; Cancel clears state cleanly
    cb_ea, _ = _make_callback_update(100, "camt:ea:BTCUSDT")
    await handlers.on_callback(cb_ea, SimpleNamespace())
    u_bad, r_bad = _make_text("9999")
    await handlers.on_menu_button(u_bad, SimpleNamespace())
    assert "exceeds MAX_ORDER_USDT" in r_bad.call_args.args[0]

    u_ea_ok, r_ea_ok = _make_text("$120")
    await handlers.on_menu_button(u_ea_ok, SimpleNamespace())
    ea_rows = r_ea_ok.call_args.kwargs["reply_markup"].inline_keyboard
    ea_ok_cb = ea_rows[0][0].callback_data
    assert ea_ok_cb.startswith("chatact:ok:")

    # Test updating chat strategy amount from preview via camt:chat:<token>
    chat_custom_cb = ea_rows[1][0].callback_data
    assert chat_custom_cb.startswith("camt:chat:")
    cb_cc, _ = _make_callback_update(100, chat_custom_cb)
    await handlers.on_callback(cb_cc, SimpleNamespace())
    u_new, r_new = _make_text("75usdt")
    await handlers.on_menu_button(u_new, SimpleNamespace())
    final_ok_cb = r_new.call_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
    cb_fin, _ = _make_callback_update(100, final_ok_cb)
    await handlers.on_callback(cb_fin, SimpleNamespace())
    strats = storage.list_strategies(100)
    assert len(strats) == 1
    assert strats[0].strategy_type == "ea"
    assert strats[0].params["usdt_amount"] == 75.0
    assert strats[0].auto_trade is True

    # Test camt:cancel
    cb_c2, _ = _make_callback_update(100, "camt:buy:BTCUSDT")
    await handlers.on_callback(cb_c2, SimpleNamespace())
    cb_can, q_can = _make_callback_update(100, "camt:cancel")
    await handlers.on_callback(cb_can, SimpleNamespace())
    assert "cancelled" in q_can.edit_message_text.call_args.args[0]
    storage.close()


async def test_bot_store_and_new_strategy_commands() -> None:
    settings = Settings(
        _env_file=None,
        ALLOWED_USER_IDS="100",
        BINANCE_API_KEY="k",
        BINANCE_API_SECRET="s",
        MAX_ORDER_USDT=500.0,
        CF_ANALYZER_URL="https://example.workers.dev",
    )
    storage = BotStorage(":memory:")
    exchange = AsyncMock(spec=BinanceService)
    exchange.normalize_symbol.return_value = "BTC/USDT"
    btc_ticker = TickerInfo("BTC/USDT", 50000.0, 49995.0, 50005.0, 1.0, 50500.0, 49000.0, 400000.0)
    exchange.get_ticker.return_value = btc_ticker
    exchange.get_ohlcv.return_value = [[i * 3600000.0, 100.0, 101.0, 99.0, 100.0, 20.0] for i in range(30)]

    handlers = BotHandlers(settings, exchange, PendingOrderStore(), storage)

    # 1. Bot Store catalog -> pick dip_buy -> select BTCUSDT notify -> confirm
    cb_store, q_store = _make_callback_update(100, "sub:bot_store")
    await handlers.on_callback(cb_store, SimpleNamespace())
    assert "Bot Store" in q_store.edit_message_text.call_args.args[0]

    cb_pick, q_pick = _make_callback_update(100, "bstore:pick:dip_buy")
    await handlers.on_callback(cb_pick, SimpleNamespace())
    assert "Dip Buyer" in q_pick.edit_message_text.call_args.args[0]

    cb_go, q_go = _make_callback_update(100, "bstore:go:dip_buy|BTCUSDT|notify")
    await handlers.on_callback(cb_go, SimpleNamespace())
    ok_cb = q_go.edit_message_text.call_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
    assert ok_cb.startswith("chatact:ok:")

    cb_ok, q_ok = _make_callback_update(100, ok_cb)
    await handlers.on_callback(cb_ok, SimpleNamespace())
    assert "Dip Buyer" in q_ok.edit_message_text.call_args.args[0]

    # 2. /strat dip, bb, breakout, macd, ladder CLI subcommands
    for cmd_args in (
        ["dip", "BTC", "4", "35", "notify"],
        ["bb", "BTC", "1h", "25", "notify"],
        ["breakout", "BTC", "1h", "40", "auto"],
        ["macd", "BTC", "4h", "30", "notify"],
        ["ladder", "BTC", "5", "10", "4", "notify"],
    ):
        u, r = _make_message_update(100)
        await handlers.strat(u, SimpleNamespace(args=cmd_args))
        assert "Created" in r.call_args.args[0]

    types = [s.strategy_type for s in storage.list_strategies(100)]
    assert types.count("dip_buy") == 2
    for st in ("bb_bounce", "breakout", "macd", "tp_ladder"):
        assert st in types
    storage.close()


async def test_markets_live_auto_refresh_and_open_actual_prices() -> None:
    import asyncio

    settings = Settings(
        _env_file=None,
        ALLOWED_USER_IDS="100",
        BINANCE_API_KEY="k",
        BINANCE_API_SECRET="s",
        MAX_ORDER_USDT=500.0,
    )
    storage = BotStorage(":memory:")
    exchange = AsyncMock(spec=BinanceService)
    exchange.normalize_symbol.return_value = "BTC/USDT"
    exchange.get_free_balance.return_value = 1.0

    ticks = [
        TickerInfo("BTC/USDT", 45500.0, 45495.0, 45505.0, 3.4, 46000.0, 43500.0, 900000.0, open_price=44000.0),
        TickerInfo("BTC/USDT", 45620.0, 45615.0, 45625.0, 3.68, 46000.0, 43500.0, 910000.0, open_price=44000.0),
        TickerInfo("BTC/USDT", 45750.0, 45745.0, 45755.0, 3.98, 46000.0, 43500.0, 920000.0, open_price=44000.0),
    ]
    call_idx = {"n": 0}

    def _next_batch(syms: list[str]) -> dict[str, TickerInfo]:
        del syms
        idx = min(call_idx["n"], len(ticks) - 1)
        call_idx["n"] += 1
        return {"BTC/USDT": ticks[idx]}

    exchange.get_tickers_batch.side_effect = _next_batch
    exchange.get_ticker.return_value = ticks[0]

    handlers = BotHandlers(settings, exchange, PendingOrderStore(), storage)
    handlers._live_refresh_interval = 0.02
    handlers._live_refresh_max_seconds = 1.0

    # 1. Open Coin Card -> displays both Open & Actual prices
    cb_coin, q_coin = _make_callback_update(100, "menu:coin:BTCUSDT")
    await handlers.on_callback(cb_coin, SimpleNamespace())
    coin_text = q_coin.edit_message_text.call_args.args[0]
    assert "Open:" in coin_text and "$44,000" in coin_text
    assert "Actual:" in coin_text and "$45,500" in coin_text

    # 2. Tap Markets & Charts (`sub:markets`) with a bot & message -> starts 5s live refresh
    bot = SimpleNamespace(edit_message_text=AsyncMock())
    cb_mkt, q_mkt = _make_callback_update(100, "sub:markets")
    q_mkt.message = SimpleNamespace(chat_id=100, message_id=999)
    await handlers.on_callback(cb_mkt, SimpleNamespace(bot=bot))

    init_text = q_mkt.edit_message_text.call_args.args[0]
    assert "LIVE (5s)" in init_text
    assert "Open:" in init_text and "$44,000" in init_text
    assert "Actual:" in init_text and "$45,500" in init_text

    await asyncio.sleep(0.08)
    assert bot.edit_message_text.await_count >= 2
    latest_text = bot.edit_message_text.call_args.kwargs["text"]
    assert "$45,750" in latest_text

    # 3. Stop Live cancels background loop immediately and shows Resume button
    cb_stop, q_stop = _make_callback_update(100, "sub:markets_stop")
    await handlers.on_callback(cb_stop, SimpleNamespace(bot=bot))
    count_after_stop = bot.edit_message_text.await_count
    stop_text = q_stop.edit_message_text.call_args.args[0]
    assert "LIVE (5s)" not in stop_text
    await asyncio.sleep(0.05)
    assert bot.edit_message_text.await_count == count_after_stop

    await handlers.shutdown()
    storage.close()


async def test_main_menu_live_mini_chart_and_mini_app_button() -> None:
    import asyncio

    storage = BotStorage(":memory:")
    exchange = AsyncMock(spec=BinanceService)
    exchange.normalize_symbol.side_effect = lambda s: (
        "ETH/USDT" if "ETH" in s.upper() else "BTC/USDT"
    )

    candles_btc_1 = [[i * 60000, 44000.0 + i * 50, 44100.0 + i * 50, 43900.0 + i * 50, 44050.0 + i * 50, 10.0] for i in range(20)]
    candles_eth = [[i * 60000, 2400.0 + i * 5, 2420.0 + i * 5, 2390.0 + i * 5, 2410.0 + i * 5, 50.0] for i in range(20)]

    def _ohlcv_side_effect(sym: str, timeframe: str = "15m", limit: int = 24):
        del timeframe, limit
        return candles_eth if "ETH" in sym else candles_btc_1

    exchange.get_ohlcv.side_effect = _ohlcv_side_effect

    btc_ticks = [
        TickerInfo("BTC/USDT", 45500.0, 45495.0, 45505.0, 3.4, 46000.0, 43500.0, 900000.0, open_price=44000.0),
        TickerInfo("BTC/USDT", 45650.0, 45645.0, 45655.0, 3.75, 46000.0, 43500.0, 910000.0, open_price=44000.0),
        TickerInfo("BTC/USDT", 45880.0, 45875.0, 45885.0, 4.27, 46000.0, 43500.0, 920000.0, open_price=44000.0),
    ]
    eth_tick = TickerInfo("ETH/USDT", 2520.0, 2519.0, 2521.0, 4.1, 2550.0, 2400.0, 300000.0, open_price=2420.0)
    tick_idx = {"n": 0}

    def _batch_side_effect(syms: list[str]) -> dict[str, TickerInfo]:
        del syms
        idx = min(tick_idx["n"], len(btc_ticks) - 1)
        tick_idx["n"] += 1
        return {"BTC/USDT": btc_ticks[idx], "ETH/USDT": eth_tick}

    exchange.get_tickers_batch.side_effect = _batch_side_effect

    # 1. Verify no WebApp button when URL is missing or non-HTTPS
    settings_no_https = Settings(
        _env_file=None,
        ALLOWED_USER_IDS="100",
        RENDER_EXTERNAL_URL="http://localhost:10000",
    )
    h_plain = BotHandlers(settings_no_https, exchange, PendingOrderStore(), storage)
    _, plain_markup = await h_plain._build_dashboard_view(100, live_refresh=False)
    flat_plain = [btn for row in plain_markup.inline_keyboard for btn in row]
    assert all(getattr(btn, "web_app", None) is None for btn in flat_plain)

    tick_idx["n"] = 0

    # 2. Verify HTTPS RENDER_EXTERNAL_URL adds the Telegram Mini App chart button + live loop
    settings = Settings(
        _env_file=None,
        ALLOWED_USER_IDS="100",
        BINANCE_API_KEY="k",
        BINANCE_API_SECRET="s",
        RENDER_EXTERNAL_URL="https://my-bot.onrender.com",
    )
    handlers = BotHandlers(settings, exchange, PendingOrderStore(), storage)
    handlers._live_refresh_interval = 0.02
    handlers._live_refresh_max_seconds = 1.0

    bot = SimpleNamespace(edit_message_text=AsyncMock())
    u_menu, r_menu = _make_message_update(100)
    r_menu.return_value = SimpleNamespace(chat_id=100, message_id=777)
    await handlers.menu(u_menu, SimpleNamespace(args=[], bot=bot))

    init_text = r_menu.call_args.args[0]
    init_markup = r_menu.call_args.kwargs["reply_markup"]
    assert "LIVE (5s)" in init_text
    assert "Live Chart" in init_text
    assert "<pre>" in init_text and "┤" in init_text
    assert "Open:" in init_text and "$44,000" in init_text
    assert "Actual:" in init_text and "$45,500" in init_text
    web_btn = init_markup.inline_keyboard[0][0]
    assert web_btn.web_app is not None
    assert "https://my-bot.onrender.com/chart?" in web_btn.web_app.url
    assert "symbol=BTCUSDT" in web_btn.web_app.url

    # Live loop updates the Main Menu message every interval
    await asyncio.sleep(0.08)
    assert bot.edit_message_text.await_count >= 2
    assert "$45,880" in bot.edit_message_text.call_args.kwargs["text"]

    # 3. Switch coin to ETH and timeframe to 1h -> updates text + WebApp URL
    cb_sym, q_sym = _make_callback_update(100, "homechart:sym:ETHUSDT")
    q_sym.message = SimpleNamespace(chat_id=100, message_id=777)
    await handlers.on_callback(cb_sym, SimpleNamespace(bot=bot))
    assert "ETH/USDT" in q_sym.edit_message_text.call_args.args[0]

    cb_tf, q_tf = _make_callback_update(100, "homechart:tf:1h")
    q_tf.message = SimpleNamespace(chat_id=100, message_id=777)
    await handlers.on_callback(cb_tf, SimpleNamespace(bot=bot))
    tf_text = q_tf.edit_message_text.call_args.args[0]
    tf_markup = q_tf.edit_message_text.call_args.kwargs["reply_markup"]
    assert "ETH/USDT (1h)" in tf_text
    tf_web_url = tf_markup.inline_keyboard[0][0].web_app.url
    assert "symbol=ETHUSDT" in tf_web_url and "tf=1h" in tf_web_url

    # 4. Stop Live cancels background loop cleanly and switches button back to Live 5s
    cb_stop, q_stop = _make_callback_update(100, "sub:home_stop")
    await handlers.on_callback(cb_stop, SimpleNamespace(bot=bot))
    count_after_stop = bot.edit_message_text.await_count
    stop_text = q_stop.edit_message_text.call_args.args[0]
    stop_markup = q_stop.edit_message_text.call_args.kwargs["reply_markup"]
    assert "LIVE (5s)" not in stop_text
    assert any(
        "Live 5s" in btn.text
        for row in stop_markup.inline_keyboard
        for btn in row
    )
    await asyncio.sleep(0.05)
    assert bot.edit_message_text.await_count == count_after_stop

    await handlers.shutdown()
    storage.close()
