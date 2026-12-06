"""Background automation engine for alerts, SL/TP, DCA, strategies, and daily digests."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from datetime import datetime, timezone
from typing import Awaitable, Callable, Literal

from bot.ai_analyzer import CloudflareAiAnalyzer, gather_ai_market_context
from bot.config import Settings
from bot.exchange import BinanceService, ExchangeError
from bot.formatting import esc, fmt_num, format_daily_digest
from bot.indicators import analyze_ohlcv, rsi
from bot.storage import BotStorage, DcaPlan, SlTpRule, StrategyConfig

logger = logging.getLogger(__name__)

NotifyCallback = Callable[[int, str], Awaitable[None]]


class AutomationEngine:
    """Periodic engine evaluating alerts, risk exits, DCA, strategies, and digests."""

    def __init__(
        self,
        settings: Settings,
        exchange: BinanceService,
        storage: BotStorage,
        notify: NotifyCallback,
        ai_analyzer: CloudflareAiAnalyzer | None = None,
    ) -> None:
        self._settings = settings
        self._exchange = exchange
        self._storage = storage
        self._notify = notify
        self._ai_analyzer = ai_analyzer
        self._task: asyncio.Task[None] | None = None
        self._stopping = False
        self._last_rsi_check: dict[int, float] = {}

    def is_paused(self) -> bool:
        """Return True if automated order execution is globally paused."""
        return self._storage.is_trading_paused(
            default_paused=not self._settings.auto_trade_enabled
        )

    def start(self) -> None:
        """Start the background polling loop."""
        if self._task is not None and not self._task.done():
            return
        self._stopping = False
        self._task = asyncio.create_task(self._loop(), name="automation-engine")

    async def stop(self) -> None:
        """Stop the background polling loop cleanly."""
        self._stopping = True
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _loop(self) -> None:
        while not self._stopping:
            try:
                await self.run_tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Unhandled error in AutomationEngine tick")
            await asyncio.sleep(self._settings.engine_poll_seconds)

    async def run_tick(self, now: float | None = None) -> None:
        """Execute one deterministic evaluation cycle."""
        ts = time.time() if now is None else now

        price_alerts = [
            a for a in self._storage.list_alerts(active_only=True) if a.alert_type == "price"
        ]
        sl_tp_rules = self._storage.list_sl_tp(active_only=True)
        enabled_strats = self._storage.list_strategies(enabled_only=True)
        tick_strats = [
            s
            for s in enabled_strats
            if s.strategy_type in ("grid", "dip_buy", "tp_ladder")
        ]

        symbols_needed = (
            [a.symbol for a in price_alerts]
            + [r.symbol for r in sl_tp_rules]
            + [s.symbol for s in tick_strats]
        )
        tickers = (
            await self._exchange.get_tickers_batch(symbols_needed)
            if symbols_needed
            else {}
        )
        prices = {sym: t.last for sym, t in tickers.items()}

        await self._process_price_alerts(price_alerts, prices)
        await self._process_rsi_alerts(ts)
        await self._process_sl_tp_rules(sl_tp_rules, prices)
        await self._process_dca_plans(ts)
        await self._process_strategies(enabled_strats, prices, ts)
        await self._process_daily_digests(ts)

    async def _process_price_alerts(
        self, alerts: list, prices: dict[str, float]
    ) -> None:
        for alert in alerts:
            price = prices.get(alert.symbol)
            if price is None:
                continue
            hit = (
                (alert.direction == "above" and price >= alert.target)
                or (alert.direction == "below" and price <= alert.target)
            )
            if not hit:
                continue
            self._storage.mark_alert_triggered(alert.id)
            arrow = "📈" if alert.direction == "above" else "📉"
            await self._safe_notify(
                alert.chat_id,
                f"{arrow} <b>Price Alert Triggered (#{alert.id})</b>\n"
                f"<b>{esc(alert.symbol)}</b> moved {esc(alert.direction)} "
                f"<code>{esc(fmt_num(alert.target))}</code>\n"
                f"Current Price: <code>{esc(fmt_num(price))}</code>",
            )

    async def _process_rsi_alerts(self, now: float) -> None:
        rsi_alerts = [
            a for a in self._storage.list_alerts(active_only=True) if a.alert_type == "rsi"
        ]
        ohlcv_cache: dict[tuple[str, str], float] = {}
        for alert in rsi_alerts:
            last_checked = self._last_rsi_check.get(alert.id, 0.0)
            if now - last_checked < 60.0:
                continue
            self._last_rsi_check[alert.id] = now

            cache_key = (alert.symbol, alert.timeframe)
            rsi_val = ohlcv_cache.get(cache_key)
            if rsi_val is None:
                try:
                    candles = await self._exchange.get_ohlcv(
                        alert.symbol, timeframe=alert.timeframe, limit=50
                    )
                    closes = [float(c[4]) for c in candles]
                    rsi_val = rsi(closes, 14)[-1]
                    ohlcv_cache[cache_key] = rsi_val
                except Exception as exc:
                    logger.debug("RSI alert check failed for %s: %s", alert.symbol, exc)
                    continue

            hit = (
                (alert.direction == "above" and rsi_val >= alert.target)
                or (alert.direction == "below" and rsi_val <= alert.target)
            )
            if not hit:
                continue

            self._storage.mark_alert_triggered(alert.id)
            await self._safe_notify(
                alert.chat_id,
                f"📊 <b>RSI Alert Triggered (#{alert.id})</b>\n"
                f"<b>{esc(alert.symbol)}</b> ({esc(alert.timeframe)}) RSI(14) is "
                f"<code>{rsi_val:.2f}</code> ({esc(alert.direction)} {alert.target:g})",
            )

    async def _process_sl_tp_rules(
        self, rules: list[SlTpRule], prices: dict[str, float]
    ) -> None:
        for rule in rules:
            price = prices.get(rule.symbol)
            if price is None or price <= 0:
                continue

            effective_sl = rule.stop_loss
            if rule.trailing_pct is not None:
                highest = rule.highest_price
                if highest is None or price > highest:
                    highest = price
                    self._storage.update_sl_tp_highest(rule.id, highest)
                trail_sl = highest * (1.0 - rule.trailing_pct / 100.0)
                effective_sl = (
                    max(effective_sl, trail_sl)
                    if effective_sl is not None
                    else trail_sl
                )

            trigger_reason: str | None = None
            new_status: str | None = None
            if effective_sl is not None and price <= effective_sl:
                trigger_reason = (
                    f"Trailing Stop ({rule.trailing_pct:g}%)"
                    if rule.trailing_pct is not None
                    else "Stop-Loss"
                )
                new_status = "triggered_sl"
            elif rule.take_profit is not None and price >= rule.take_profit:
                trigger_reason = "Take-Profit"
                new_status = "triggered_tp"

            if trigger_reason is None or new_status is None:
                continue

            self._storage.mark_sl_tp_status(rule.id, new_status)
            try:
                result = await self._exchange.execute_market_order_base(
                    rule.symbol, "sell", rule.amount, enforce_max_cap=False
                )
                exec_price = result.average_price or price
                cost_usdt = result.cost or (result.filled or rule.amount) * exec_price
                self._storage.log_trade(
                    user_id=rule.user_id,
                    symbol=result.symbol,
                    side="sell",
                    amount=result.filled or result.amount,
                    price=exec_price,
                    cost_usdt=cost_usdt,
                    source="sl_tp",
                    order_id=result.order_id,
                )
                await self._safe_notify(
                    rule.chat_id,
                    f"🛡 <b>{esc(trigger_reason)} Executed (#{rule.id})</b>\n"
                    f"Sold <code>{esc(fmt_num(result.filled or result.amount))}</code> "
                    f"<b>{esc(result.symbol)}</b> @ <code>{esc(fmt_num(exec_price))}</code>\n"
                    f"Order ID: <code>{esc(result.order_id)}</code>",
                )
            except ExchangeError as exc:
                await self._safe_notify(
                    rule.chat_id,
                    f"⚠️ <b>{esc(trigger_reason)} Triggered (#{rule.id}) for {esc(rule.symbol)}</b> "
                    f"at <code>{esc(fmt_num(price))}</code>, but sell failed: {esc(exc)}",
                )

    async def _process_dca_plans(self, now: float) -> None:
        if self.is_paused():
            return
        plans: list[DcaPlan] = self._storage.list_dca(enabled_only=True)
        for plan in plans:
            if now < plan.next_run_ts:
                continue
            next_ts = now + plan.interval_minutes * 60.0
            try:
                result = await self._exchange.execute_market_order_usdt(
                    plan.symbol, "buy", plan.usdt_amount
                )
                filled_qty = result.filled or result.amount
                exec_price = result.average_price or (
                    (result.cost / filled_qty) if (result.cost and filled_qty) else 0.0
                )
                spent = result.cost or plan.usdt_amount
                self._storage.record_dca_execution(
                    plan.id, next_ts, spent_usdt=spent, bought_base=filled_qty
                )
                self._storage.log_trade(
                    user_id=plan.user_id,
                    symbol=result.symbol,
                    side="buy",
                    amount=filled_qty,
                    price=exec_price,
                    cost_usdt=spent,
                    source="dca",
                    order_id=result.order_id,
                )
                new_total_spent = plan.total_spent_usdt + spent
                new_total_base = plan.total_bought_base + filled_qty
                avg_entry = (
                    new_total_spent / new_total_base if new_total_base > 0 else exec_price
                )
                await self._safe_notify(
                    plan.chat_id,
                    f"🔄 <b>DCA Executed (#{plan.id})</b>\n"
                    f"Bought <code>{esc(fmt_num(filled_qty))}</code> <b>{esc(result.symbol)}</b> "
                    f"@ <code>{esc(fmt_num(exec_price))}</code> (<code>{spent:.2f} USDT</code>)\n"
                    f"Runs: {plan.total_runs + 1} | Avg Entry: <code>{esc(fmt_num(avg_entry))}</code>",
                )
            except ExchangeError as exc:
                self._storage.update_dca_next_run(plan.id, next_ts)
                await self._safe_notify(
                    plan.chat_id,
                    f"⚠️ <b>DCA Failed (#{plan.id} {esc(plan.symbol)})</b>: {esc(exc)}\n"
                    "Next attempt rescheduled.",
                )

    async def _process_strategies(
        self,
        strategies: list[StrategyConfig],
        prices: dict[str, float],
        now: float,
    ) -> None:
        for strat in strategies:
            if strat.strategy_type == "ema_rsi":
                await self._evaluate_ema_rsi(strat, now)
            elif strat.strategy_type == "grid":
                await self._evaluate_grid(strat, prices, now)
            elif strat.strategy_type == "ea":
                await self._evaluate_ea(strat, now)
            elif strat.strategy_type == "dip_buy":
                await self._evaluate_dip_buy(strat, prices, now)
            elif strat.strategy_type == "bb_bounce":
                await self._evaluate_bb_bounce(strat, now)
            elif strat.strategy_type == "breakout":
                await self._evaluate_breakout(strat, now)
            elif strat.strategy_type == "macd":
                await self._evaluate_macd(strat, now)
            elif strat.strategy_type == "tp_ladder":
                await self._evaluate_tp_ladder(strat, prices, now)

    async def _execute_strategy_order(
        self,
        strat: StrategyConfig,
        side: Literal["buy", "sell"],
        usdt_amount: float,
        ref_price: float,
    ) -> str:
        """Execute a USDT-sized spot order for a strategy and log it cleanly."""
        try:
            result = await self._exchange.execute_market_order_usdt(
                strat.symbol, side, usdt_amount
            )
            filled = result.filled or result.amount
            exec_price = result.average_price or ref_price
            cost = result.cost or filled * exec_price
            self._storage.log_trade(
                user_id=strat.user_id,
                symbol=result.symbol,
                side=side,
                amount=filled,
                price=exec_price,
                cost_usdt=cost,
                source="strategy",
                order_id=result.order_id,
            )
            return (
                f"\n✅ Auto-{side.upper()}: <code>{esc(fmt_num(filled))}</code> "
                f"@ <code>{esc(fmt_num(exec_price))}</code>"
            )
        except ExchangeError as exc:
            return f"\n⚠️ Auto-trade failed: {esc(exc)}"

    async def _finalize_directional_signal(
        self,
        strat: StrategyConfig,
        signal: str,
        title: str,
        details: str,
        ref_price: float,
        now: float,
    ) -> None:
        """Persist signal state and fire alert/trade only on valid directional changes."""
        if strat.last_signal is None:
            self._storage.update_strategy_state(
                strat.id, last_signal=signal, last_checked_ts=now
            )
            return

        self._storage.update_strategy_state(
            strat.id, last_signal=signal, last_checked_ts=now
        )
        if signal == strat.last_signal or signal not in ("bullish", "bearish"):
            return

        emoji = "🟢" if signal == "bullish" else "🔴"
        msg = (
            f"{emoji} <b>{esc(title)} (#{strat.id})</b>\n"
            f"<b>{esc(strat.symbol)}</b> ({esc(strat.timeframe)}) flipped to "
            f"<b>{esc(signal.upper())}</b>\n"
            f"{details}"
        )
        if strat.auto_trade and not self.is_paused():
            usdt_amount = float(strat.params.get("usdt_amount", 30.0))
            side: Literal["buy", "sell"] = "buy" if signal == "bullish" else "sell"
            msg += await self._execute_strategy_order(
                strat, side, usdt_amount, ref_price
            )
        await self._safe_notify(strat.chat_id, msg)

    async def _evaluate_ema_rsi(self, strat: StrategyConfig, now: float) -> None:
        if now - strat.last_checked_ts < 60.0:
            return
        try:
            candles = await self._exchange.get_ohlcv(
                strat.symbol, timeframe=strat.timeframe, limit=80
            )
            ta = analyze_ohlcv(strat.symbol, strat.timeframe, candles)
        except Exception as exc:
            logger.debug("EMA/RSI check failed for #%d %s: %s", strat.id, strat.symbol, exc)
            self._storage.update_strategy_state(strat.id, last_checked_ts=now)
            return

        if ta.ema_fast > ta.ema_slow and ta.rsi_14 < 70.0:
            signal = "bullish"
        elif ta.ema_fast < ta.ema_slow and ta.rsi_14 > 30.0:
            signal = "bearish"
        else:
            signal = strat.last_signal or "neutral"

        details = (
            f"Price: <code>{esc(fmt_num(ta.last_close))}</code> | "
            f"EMA9: <code>{esc(fmt_num(ta.ema_fast))}</code> | "
            f"EMA21: <code>{esc(fmt_num(ta.ema_slow))}</code> | "
            f"RSI: <code>{ta.rsi_14:.1f}</code>"
        )
        await self._finalize_directional_signal(
            strat, signal, "EMA/RSI Crossover Signal", details, ta.last_close, now
        )

    async def _evaluate_dip_buy(
        self, strat: StrategyConfig, prices: dict[str, float], now: float
    ) -> None:
        """Track rolling peak price and buy or alert when price dips by drop_pct."""
        price = prices.get(strat.symbol)
        if price is None or price <= 0:
            return

        params = dict(strat.params)
        drop_pct = float(params.get("drop_pct", 5.0))
        usdt_amount = float(params.get("usdt_amount", 30.0))
        cooldown_sec = float(params.get("cooldown_sec", 3600.0))
        last_buy_ts = float(params.get("last_buy_ts", 0.0))
        ref_high_raw = params.get("ref_high")

        if ref_high_raw is None or price > float(ref_high_raw):
            params["ref_high"] = price
            self._storage.update_strategy_state(
                strat.id,
                last_signal=f"peak:{fmt_num(price)}",
                last_checked_ts=now,
                params=params,
            )
            return

        ref_high = float(ref_high_raw)
        trigger_price = ref_high * (1.0 - drop_pct / 100.0)
        if price > trigger_price or (now - last_buy_ts) < cooldown_sec:
            self._storage.update_strategy_state(strat.id, last_checked_ts=now)
            return

        params["ref_high"] = price
        params["last_buy_ts"] = now
        self._storage.update_strategy_state(
            strat.id,
            last_signal=f"dip@{fmt_num(price)}",
            last_checked_ts=now,
            params=params,
        )
        msg = (
            f"📉 <b>Dip Buyer Signal (#{strat.id})</b>\n"
            f"<b>{esc(strat.symbol)}</b> dropped <code>{drop_pct:g}%</code> "
            f"from <code>${esc(fmt_num(ref_high))}</code> to <code>${esc(fmt_num(price))}</code>"
        )
        if strat.auto_trade and not self.is_paused():
            msg += await self._execute_strategy_order(
                strat, "buy", usdt_amount, price
            )
        await self._safe_notify(strat.chat_id, msg)

    async def _evaluate_bb_bounce(self, strat: StrategyConfig, now: float) -> None:
        """Mean-reversion bot: buy at lower Bollinger Band (RSI < 35), sell at upper (RSI > 65)."""
        if now - strat.last_checked_ts < 60.0:
            return
        try:
            candles = await self._exchange.get_ohlcv(
                strat.symbol, timeframe=strat.timeframe, limit=80
            )
            ta = analyze_ohlcv(strat.symbol, strat.timeframe, candles)
        except Exception as exc:
            logger.debug("BB Bounce check failed for #%d %s: %s", strat.id, strat.symbol, exc)
            self._storage.update_strategy_state(strat.id, last_checked_ts=now)
            return

        if ta.last_close <= ta.bb_lower and ta.rsi_14 < 35.0:
            signal = "bullish"
        elif ta.last_close >= ta.bb_upper and ta.rsi_14 > 65.0:
            signal = "bearish"
        else:
            signal = "neutral"

        details = (
            f"Price: <code>{esc(fmt_num(ta.last_close))}</code> | "
            f"BB Lower/Upper: <code>{esc(fmt_num(ta.bb_lower))}</code> / "
            f"<code>{esc(fmt_num(ta.bb_upper))}</code> | "
            f"RSI: <code>{ta.rsi_14:.1f}</code>"
        )
        await self._finalize_directional_signal(
            strat, signal, "Bollinger Bounce Signal", details, ta.last_close, now
        )

    async def _evaluate_breakout(self, strat: StrategyConfig, now: float) -> None:
        """Breakout bot: trigger when close breaks prior 20-candle range with strong volume."""
        if now - strat.last_checked_ts < 60.0:
            return
        try:
            candles = await self._exchange.get_ohlcv(
                strat.symbol, timeframe=strat.timeframe, limit=40
            )
        except Exception as exc:
            logger.debug("Breakout check failed for #%d %s: %s", strat.id, strat.symbol, exc)
            self._storage.update_strategy_state(strat.id, last_checked_ts=now)
            return

        if len(candles) < 22:
            self._storage.update_strategy_state(strat.id, last_checked_ts=now)
            return

        prev = candles[-21:-1]
        prev_high = max(float(c[2]) for c in prev)
        prev_low = min(float(c[3]) for c in prev)
        avg_vol = sum(float(c[5]) for c in prev) / len(prev)

        cur_close = float(candles[-1][4])
        cur_vol = float(candles[-1][5])
        vol_ratio = (cur_vol / avg_vol) if avg_vol > 0 else 1.0
        vol_mult = float(strat.params.get("vol_mult", 1.5))

        if cur_close > prev_high and vol_ratio >= vol_mult:
            signal = "bullish"
        elif cur_close < prev_low and vol_ratio >= vol_mult:
            signal = "bearish"
        else:
            signal = "neutral"

        details = (
            f"Price: <code>{esc(fmt_num(cur_close))}</code> | "
            f"20-Bar High/Low: <code>{esc(fmt_num(prev_high))}</code> / "
            f"<code>{esc(fmt_num(prev_low))}</code> | "
            f"Vol: <code>{vol_ratio:.2f}x</code>"
        )
        await self._finalize_directional_signal(
            strat, signal, "Volume Breakout Signal", details, cur_close, now
        )

    async def _evaluate_macd(self, strat: StrategyConfig, now: float) -> None:
        """Trend bot: buy when MACD histogram > 0 above EMA 50; sell when MACD < 0."""
        if now - strat.last_checked_ts < 60.0:
            return
        try:
            candles = await self._exchange.get_ohlcv(
                strat.symbol, timeframe=strat.timeframe, limit=80
            )
            ta = analyze_ohlcv(strat.symbol, strat.timeframe, candles)
        except Exception as exc:
            logger.debug("MACD check failed for #%d %s: %s", strat.id, strat.symbol, exc)
            self._storage.update_strategy_state(strat.id, last_checked_ts=now)
            return

        if ta.macd_hist > 0 and ta.last_close > ta.ema_trend:
            signal = "bullish"
        elif ta.macd_hist < 0:
            signal = "bearish"
        else:
            signal = strat.last_signal or "neutral"

        details = (
            f"Price: <code>{esc(fmt_num(ta.last_close))}</code> | "
            f"EMA50: <code>{esc(fmt_num(ta.ema_trend))}</code> | "
            f"MACD Hist: <code>{ta.macd_hist:.4f}</code>"
        )
        await self._finalize_directional_signal(
            strat, signal, "MACD Trend Signal", details, ta.last_close, now
        )

    async def _evaluate_tp_ladder(
        self, strat: StrategyConfig, prices: dict[str, float], now: float
    ) -> None:
        """Stepped profit-taker: scale out at +TP1%, +TP2%, then trail remaining balance."""
        price = prices.get(strat.symbol)
        if price is None or price <= 0:
            return

        params = dict(strat.params)
        entry_raw = params.get("entry_price")
        entry_price = float(entry_raw) if entry_raw else price
        if not entry_raw:
            params["entry_price"] = entry_price

        tp1_pct = float(params.get("tp1_pct", 5.0))
        tp2_pct = float(params.get("tp2_pct", 10.0))
        trail_pct = float(params.get("trail_pct", 5.0))
        step = int(params.get("step", 0))
        highest = max(float(params.get("highest_price") or price), price)
        params["highest_price"] = highest

        async def _sell_fraction(fraction: float) -> str:
            if not (strat.auto_trade and not self.is_paused()):
                return ""
            base_asset = strat.symbol.split("/")[0]
            try:
                free_base = await self._exchange.get_free_balance(base_asset)
                qty = free_base * fraction
                if qty <= 0:
                    return f"\n⚠️ No free {esc(base_asset)} balance to sell."
                result = await self._exchange.execute_market_order_base(
                    strat.symbol, "sell", qty, enforce_max_cap=False
                )
                filled = result.filled or result.amount
                exec_price = result.average_price or price
                cost = result.cost or filled * exec_price
                self._storage.log_trade(
                    user_id=strat.user_id,
                    symbol=result.symbol,
                    side="sell",
                    amount=filled,
                    price=exec_price,
                    cost_usdt=cost,
                    source="strategy",
                    order_id=result.order_id,
                )
                return (
                    f"\n✅ Auto-Sold <code>{esc(fmt_num(filled))} {esc(base_asset)}</code> "
                    f"@ <code>${esc(fmt_num(exec_price))}</code>"
                )
            except ExchangeError as exc:
                return f"\n⚠️ Auto-sell failed: {esc(exc)}"

        tp1_target = entry_price * (1.0 + tp1_pct / 100.0)
        tp2_target = entry_price * (1.0 + tp2_pct / 100.0)
        trail_floor = highest * (1.0 - trail_pct / 100.0)

        if step == 0 and price >= tp1_target:
            params["step"] = 1
            self._storage.update_strategy_state(
                strat.id, last_signal="step_1_tp1", last_checked_ts=now, params=params
            )
            extra = await _sell_fraction(0.33)
            await self._safe_notify(
                strat.chat_id,
                f"🪜 <b>TP Ladder Step 1 (#{strat.id}) — {esc(strat.symbol)}</b>\n"
                f"Reached +{tp1_pct:g}% (<code>${esc(fmt_num(price))}</code>). "
                f"Target 1 (33% take profit) hit!{extra}",
            )
            return

        if step == 1 and price >= tp2_target:
            params["step"] = 2
            self._storage.update_strategy_state(
                strat.id, last_signal="step_2_tp2", last_checked_ts=now, params=params
            )
            extra = await _sell_fraction(0.50)
            await self._safe_notify(
                strat.chat_id,
                f"🪜 <b>TP Ladder Step 2 (#{strat.id}) — {esc(strat.symbol)}</b>\n"
                f"Reached +{tp2_pct:g}% (<code>${esc(fmt_num(price))}</code>). "
                f"Target 2 hit — now trailing final portion by <code>{trail_pct:g}%</code>!{extra}",
            )
            return

        if step == 2 and price <= trail_floor:
            params["step"] = 3
            self._storage.update_strategy_state(
                strat.id, last_signal="completed", last_checked_ts=now, params=params
            )
            extra = await _sell_fraction(1.0)
            self._storage.toggle_strategy(strat.id, strat.user_id)
            await self._safe_notify(
                strat.chat_id,
                f"🏁 <b>TP Ladder Completed (#{strat.id}) — {esc(strat.symbol)}</b>\n"
                f"Final {trail_pct:g}% trailing stop hit at <code>${esc(fmt_num(price))}</code> "
                f"(peak <code>${esc(fmt_num(highest))}</code>). Strategy disabled.{extra}",
            )
            return

        self._storage.update_strategy_state(strat.id, last_checked_ts=now, params=params)

    async def _evaluate_grid(
        self, strat: StrategyConfig, prices: dict[str, float], now: float
    ) -> None:
        price = prices.get(strat.symbol)
        if price is None:
            return

        lower = float(strat.params["lower"])
        upper = float(strat.params["upper"])
        levels = int(strat.params["levels"])
        usdt_per_grid = float(strat.params["usdt_per_grid"])
        last_idx = strat.params.get("last_idx")

        if price < lower or price > upper:
            self._storage.update_strategy_state(strat.id, last_checked_ts=now)
            return

        step = (upper - lower) / levels
        idx = max(0, min(levels, int((price - lower) / step)))

        if last_idx is None:
            params = dict(strat.params)
            params["last_idx"] = idx
            self._storage.update_strategy_state(
                strat.id, last_signal=f"level_{idx}", last_checked_ts=now, params=params
            )
            return

        if idx == last_idx:
            self._storage.update_strategy_state(strat.id, last_checked_ts=now)
            return

        if self.is_paused():
            self._storage.update_strategy_state(strat.id, last_checked_ts=now)
            return

        side = "buy" if idx < last_idx else "sell"
        params = dict(strat.params)
        params["last_idx"] = idx
        self._storage.update_strategy_state(
            strat.id, last_signal=f"level_{idx}", last_checked_ts=now, params=params
        )

        try:
            result = await self._exchange.execute_market_order_usdt(
                strat.symbol, side, usdt_per_grid
            )
            filled = result.filled or result.amount
            exec_price = result.average_price or price
            cost = result.cost or filled * exec_price
            self._storage.log_trade(
                user_id=strat.user_id,
                symbol=result.symbol,
                side=side,
                amount=filled,
                price=exec_price,
                cost_usdt=cost,
                source="grid",
                order_id=result.order_id,
            )
            emoji = "🟢" if side == "buy" else "🔴"
            await self._safe_notify(
                strat.chat_id,
                f"{emoji} <b>Grid {side.upper()} Executed (#{strat.id})</b>\n"
                f"<b>{esc(result.symbol)}</b> level {last_idx} → {idx}\n"
                f"Filled <code>{esc(fmt_num(filled))}</code> @ <code>{esc(fmt_num(exec_price))}</code>",
            )
        except ExchangeError as exc:
            await self._safe_notify(
                strat.chat_id,
                f"⚠️ <b>Grid {side.upper()} Failed (#{strat.id} {esc(strat.symbol)})</b>: {esc(exc)}",
            )

    async def _evaluate_ea(self, strat: StrategyConfig, now: float) -> None:
        """Evaluate an autonomous AI Expert Advisor monitor."""
        if self._ai_analyzer is None or not self._settings.has_ai_analyzer:
            return
        interval_sec = float(strat.params.get("interval_minutes", 60)) * 60.0
        if now - strat.last_checked_ts < interval_sec:
            return

        try:
            ctx_snap = await gather_ai_market_context(
                settings=self._settings,
                exchange=self._exchange,
                storage=self._storage,
                user_id=strat.user_id,
                symbol=strat.symbol,
                timeframe=strat.timeframe,
                now=now,
            )
            ticker = ctx_snap.ticker
            base_asset = strat.symbol.split("/")[0]
            free_base = ctx_snap.free_base
            ai_res = await self._ai_analyzer.analyze(
                symbol=strat.symbol,
                timeframe=strat.timeframe,
                ticker=ticker,
                ta=ctx_snap.ta,
                orderbook=ctx_snap.orderbook,
                recent_closes=ctx_snap.recent_closes,
                portfolio_context=ctx_snap.portfolio_context,
                market_structure=ctx_snap.market_structure,
                multi_timeframe=ctx_snap.multi_timeframe,
            )
        except Exception as exc:
            logger.debug("EA evaluation failed for #%d %s: %s", strat.id, strat.symbol, exc)
            self._storage.update_strategy_state(strat.id, last_checked_ts=now)
            return

        sig_label = f"{ai_res.verdict} ({ai_res.confidence}%)"
        self._storage.update_strategy_state(
            strat.id, last_signal=sig_label, last_checked_ts=now
        )

        proposal = ai_res.ea_proposal
        min_conf = int(strat.params.get("min_confidence", 70))
        if proposal is None or proposal.action not in ("BUY", "SELL"):
            return
        if ai_res.confidence < min_conf:
            return

        will_auto_trade = strat.auto_trade and not self.is_paused()
        if not will_auto_trade:
            last_act = strat.params.get("last_notified_action")
            last_px = strat.params.get("last_notified_price")
            if (
                last_act == proposal.action
                and isinstance(last_px, (int, float))
                and last_px > 0
                and abs(ticker.last - float(last_px)) / float(last_px) < 0.02
            ):
                return
            updated_params = dict(strat.params)
            updated_params["last_notified_action"] = proposal.action
            updated_params["last_notified_price"] = ticker.last
            self._storage.update_strategy_state(strat.id, params=updated_params)

        emoji = "🟢" if proposal.action == "BUY" else "🔴"
        msg_lines = [
            f"{emoji} <b>Expert Advisor Signal (#{strat.id}) — {esc(strat.symbol)} ({esc(strat.timeframe)})</b>",
            f"Advice: <b>{esc(proposal.action)}</b> ({ai_res.confidence}% confidence) — <i>{esc(ai_res.regime)}</i>",
            esc(proposal.reason or ai_res.summary),
        ]

        if strat.auto_trade and not self.is_paused():
            usdt_budget = min(
                float(strat.params.get("usdt_amount", 50.0)),
                self._settings.max_order_usdt,
            )
            try:
                if proposal.action == "BUY":
                    result = await self._exchange.execute_market_order_usdt(
                        strat.symbol, "buy", usdt_budget
                    )
                    filled = result.filled or result.amount
                    exec_price = result.average_price or ticker.last
                    cost = result.cost or filled * exec_price
                    self._storage.log_trade(
                        user_id=strat.user_id,
                        symbol=result.symbol,
                        side="buy",
                        amount=filled,
                        price=exec_price,
                        cost_usdt=cost,
                        source="ea",
                        order_id=result.order_id,
                    )
                    msg_lines.append(
                        f"\n✅ Auto-Bought <code>{esc(fmt_num(filled))} {esc(base_asset)}</code> "
                        f"@ <code>{esc(fmt_num(exec_price))}</code>"
                    )
                    sl_price = (
                        proposal.stop_loss_price
                        if proposal.stop_loss_price and proposal.stop_loss_price < exec_price
                        else None
                    )
                    tp_price = (
                        proposal.take_profit_price
                        if proposal.take_profit_price and proposal.take_profit_price > exec_price
                        else None
                    )
                    trail_pct = proposal.trailing_stop_pct
                    if sl_price is not None or trail_pct is not None or tp_price is not None:
                        sl_rule = self._storage.add_sl_tp(
                            user_id=strat.user_id,
                            chat_id=strat.chat_id,
                            symbol=result.symbol,
                            amount=filled,
                            stop_loss=sl_price,
                            take_profit=tp_price,
                            trailing_pct=trail_pct,
                            highest_price=exec_price if trail_pct is not None else None,
                        )
                        msg_lines.append(f"🛡 Safety Rule <code>#{sl_rule.id}</code> armed automatically.")
                elif proposal.action == "SELL" and free_base > 0:
                    sell_usdt = min(usdt_budget, free_base * ticker.last)
                    result = await self._exchange.execute_market_order_usdt(
                        strat.symbol, "sell", sell_usdt
                    )
                    filled = result.filled or result.amount
                    exec_price = result.average_price or ticker.last
                    cost = result.cost or filled * exec_price
                    self._storage.log_trade(
                        user_id=strat.user_id,
                        symbol=result.symbol,
                        side="sell",
                        amount=filled,
                        price=exec_price,
                        cost_usdt=cost,
                        source="ea",
                        order_id=result.order_id,
                    )
                    msg_lines.append(
                        f"\n✅ Auto-Sold <code>{esc(fmt_num(filled))} {esc(base_asset)}</code> "
                        f"@ <code>{esc(fmt_num(exec_price))}</code>"
                    )
            except ExchangeError as exc:
                msg_lines.append(f"\n⚠️ Auto-EA trade skipped: {esc(exc)}")

        await self._safe_notify(strat.chat_id, "\n".join(msg_lines))

    async def _process_daily_digests(self, now: float) -> None:
        digests = self._storage.list_digests()
        if not digests:
            return

        utc_dt = datetime.fromtimestamp(now, tz=timezone.utc)
        today_str = utc_dt.strftime("%Y-%m-%d")
        for cfg in digests:
            if cfg.last_sent_date == today_str:
                continue
            if (utc_dt.hour, utc_dt.minute) < (cfg.hour, cfg.minute):
                continue

            self._storage.mark_digest_sent(cfg.user_id, today_str)
            try:
                snapshot = await self._exchange.get_balances()
                journal = self._storage.list_journal(cfg.user_id, limit=500)
                syms = sorted({j.symbol for j in journal})
                tickers = await self._exchange.get_tickers_batch(syms) if syms else {}
                live_prices = {s: t.last for s, t in tickers.items()}
                pnl = self._storage.compute_pnl(cfg.user_id, live_prices)

                alerts_cnt = len(self._storage.list_alerts(cfg.user_id, active_only=True))
                rules_cnt = len(self._storage.list_sl_tp(cfg.user_id, active_only=True))
                bots_cnt = len(self._storage.list_dca(cfg.user_id, enabled_only=True)) + len(
                    self._storage.list_strategies(cfg.user_id, enabled_only=True)
                )

                text = format_daily_digest(
                    self._settings.mode_label,
                    snapshot,
                    pnl,
                    alerts_cnt,
                    rules_cnt,
                    bots_cnt,
                )
                await self._safe_notify(cfg.chat_id, text)
            except Exception as exc:
                logger.warning("Failed sending daily digest for user=%s: %s", cfg.user_id, exc)

    async def _safe_notify(self, chat_id: int, text: str) -> None:
        try:
            await self._notify(chat_id, text)
        except Exception:
            logger.exception("Failed delivering notification to chat_id=%s", chat_id)
