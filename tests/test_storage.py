"""Tests for SQLite persistence and PnL calculation in bot.storage."""

from bot.storage import BotStorage


def test_alerts_sltp_dca_and_strategies_crud() -> None:
    store = BotStorage(":memory:")
    try:
        a = store.add_alert(1, 10, "price", "BTC/USDT", "above", 70000.0)
        assert len(store.list_alerts(1)) == 1
        store.mark_alert_triggered(a.id)
        assert len(store.list_alerts(1, active_only=True)) == 0
        assert store.delete_alert(a.id, 1) is True

        r = store.add_sl_tp(
            1, 10, "BTC/USDT", 0.01, stop_loss=58000.0, take_profit=72000.0, trailing_pct=5.0, highest_price=62000.0
        )
        store.update_sl_tp_highest(r.id, 65000.0)
        rules = store.list_sl_tp(1)
        assert rules[0].highest_price == 65000.0
        store.mark_sl_tp_status(r.id, "triggered_sl")
        assert store.list_sl_tp(1, active_only=True) == []

        d = store.add_dca(1, 10, "ETH/USDT", 25.0, 60, next_run_ts=100.0)
        store.record_dca_execution(d.id, 160.0, 25.0, 0.01)
        plans = store.list_dca(1)
        assert plans[0].total_runs == 1
        assert plans[0].total_bought_base == 0.01
        assert store.toggle_dca(d.id, 1) is False
        assert store.delete_dca(d.id, 1) is True

        s = store.add_strategy(1, 10, "ema_rsi", "BTC/USDT", "15m", {"usdt_amount": 25.0}, auto_trade=True)
        store.update_strategy_state(s.id, last_signal="bullish", last_checked_ts=500.0)
        strats = store.list_strategies(1)
        assert strats[0].last_signal == "bullish"
        assert store.toggle_strategy(s.id, 1) is False
        assert store.delete_strategy(s.id, 1) is True
    finally:
        store.close()


def test_watchlist_pause_digest_and_pnl() -> None:
    store = BotStorage(":memory:")
    try:
        wl = store.get_watchlist(1)
        assert "BTC/USDT" in wl
        store.add_watch(1, "AVAX/USDT")
        assert "AVAX/USDT" in store.get_watchlist(1)
        assert store.remove_watch(1, "AVAX/USDT") is True

        assert store.is_trading_paused() is False
        store.set_trading_paused(True)
        assert store.is_trading_paused() is True

        store.set_digest(1, 10, 8, 30)
        digests = store.list_digests()
        assert len(digests) == 1 and digests[0].hour == 8
        store.mark_digest_sent(1, "2026-12-04")
        assert store.list_digests()[0].last_sent_date == "2026-12-04"
        assert store.clear_digest(1) is True

        # PnL: buy 1 BTC @ 40k, buy 1 BTC @ 60k -> avg 50k. Sell 1 BTC @ 70k -> +20k realized.
        # Remaining 1 BTC @ live 65k -> +15k unrealized.
        store.log_trade(1, "BTC/USDT", "buy", 1.0, 40000.0, 40000.0, "manual", "1")
        store.log_trade(1, "BTC/USDT", "buy", 1.0, 60000.0, 60000.0, "dca", "2")
        store.log_trade(1, "BTC/USDT", "sell", 1.0, 70000.0, 70000.0, "manual", "3")

        report = store.compute_pnl(1, {"BTC/USDT": 65000.0})
        assert report.trade_count == 3
        assert report.total_realized_pnl == 20000.0
        assert report.total_unrealized_pnl == 15000.0
        assert report.symbols[0].open_qty == 1.0
        assert report.symbols[0].avg_entry_price == 50000.0
    finally:
        store.close()


def test_chat_mode_and_rolling_history() -> None:
    store = BotStorage(":memory:")
    try:
        assert store.is_chat_mode(1) is False
        store.set_chat_mode(1, True)
        assert store.is_chat_mode(1) is True
        store.set_chat_mode(1, False)
        assert store.is_chat_mode(1) is False

        for i in range(25):
            role = "user" if i % 2 == 0 else "assistant"
            store.append_chat_message(1, role, f"msg-{i}", keep_last=20)
        store.append_chat_message(2, "user", "other-user")

        all_kept = store.get_chat_history(1, limit=50)
        assert len(all_kept) == 20
        assert all_kept[0]["content"] == "msg-5"
        assert all_kept[-1]["content"] == "msg-24"

        recent = store.get_chat_history(1, limit=10)
        assert len(recent) == 10
        assert recent[0]["content"] == "msg-15"
        assert recent[-1]["content"] == "msg-24"

        deleted = store.clear_chat_history(1)
        assert deleted == 20
        assert store.get_chat_history(1) == []
        assert len(store.get_chat_history(2)) == 1
    finally:
        store.close()
