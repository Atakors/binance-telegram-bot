"""HTML message formatters for Telegram responses."""

from __future__ import annotations

import html
from datetime import datetime, timezone

from bot.ai_analyzer import AiMarketAnalysis, ChatReply
from bot.exchange import (
    OpenOrder,
    OrderBookSummary,
    OrderPreview,
    OrderResult,
    PortfolioSnapshot,
    TickerInfo,
    TradeInfo,
)
from bot.indicators import TechnicalAnalysis
from bot.storage import (
    AlertRule,
    DcaPlan,
    JournalEntry,
    PnlReport,
    SlTpRule,
    StrategyConfig,
)


def fmt_num(value: float | None, max_decimals: int = 8) -> str:
    """Format a float with thousands separators and no ugly trailing zeros."""
    if value is None:
        return "—"
    if value == 0:
        return "0"
    abs_val = abs(value)
    if abs_val >= 1000:
        formatted = f"{value:,.2f}"
    elif abs_val >= 1:
        formatted = f"{value:,.4f}"
    else:
        formatted = f"{value:,.{max_decimals}f}"
    if "." in formatted:
        formatted = formatted.rstrip("0").rstrip(".")
    return formatted


def esc(text: object) -> str:
    """Escape dynamic text for Telegram HTML parse mode."""
    return html.escape(str(text), quote=False)


def render_bar(
    pct: float, width: int = 10, fill: str = "🟩", empty: str = "⬜"
) -> str:
    """Render a visual progress/confidence gauge bar."""
    clamped = max(0.0, min(100.0, pct))
    filled = round(clamped / 100.0 * width)
    return (fill * filled) + (empty * (width - filled))


def format_interval(minutes: int) -> str:
    """Format minutes into a human-friendly interval like 15m, 4h, 1d, 1w."""
    if minutes % (7 * 1440) == 0:
        return f"{minutes // (7 * 1440)}w"
    if minutes % 1440 == 0:
        return f"{minutes // 1440}d"
    if minutes % 60 == 0:
        return f"{minutes // 60}h"
    return f"{minutes}m"


def format_help(mode_label: str, max_order_usdt: float) -> str:
    """Format the categorized MAX help message."""
    return (
        f"<b>Binance Spot Trading Bot — MAX</b> [{esc(mode_label)}]\n"
        f"Safety cap: <code>{fmt_num(max_order_usdt, 2)} USDT</code> per order\n\n"
        "<b>📊 Market &amp; Dashboard</b>\n"
        "• /menu — Graphical main menu &amp; sub-menus\n"
        "• /chat [question|off|clear] — Chat in plain English with AI copilot\n"
        "• /ea &lt;sym&gt; [tf] [question] — Expert Advisor plain-English trade plan\n"
        "• /ai &lt;sym&gt; [tf] [question] — Cloudflare Workers AI market analyzer\n"
        "• /price &lt;sym&gt; — 24h ticker snapshot\n"
        "• /book &lt;sym&gt; — Order book depth &amp; spread\n"
        "• /ta &lt;sym&gt; [tf] — EMA, RSI, MACD, BB, ATR analysis\n"
        "• /watch [add|rm] [sym] — Manage watchlist coins\n\n"
        "<b>💱 Manual Trading &amp; Risk</b>\n"
        "• /buy &lt;sym&gt; &lt;amt&gt; [price] — Market/limit buy (e.g. <code>/buy BTC 50usdt</code>)\n"
        "• /sell &lt;sym&gt; &lt;amt&gt; [price] — Market/limit sell\n"
        "• /orders [sym] | /cancel &lt;id&gt; | /cancelall [sym]\n"
        "• /sltp &lt;sym&gt; &lt;amt&gt; &lt;sl&gt; [tp] — Stop-Loss &amp; Take-Profit\n"
        "• /trail &lt;sym&gt; &lt;amt&gt; &lt;pct%&gt; [tp] — Trailing Stop-Loss\n"
        "• /rules — List &amp; manage active SL/TP rules\n\n"
        "<b>🔔 Alerts &amp; 🤖 Automation</b>\n"
        "• /alert &lt;sym&gt; &lt;above|below&gt; &lt;price&gt; — Price alert\n"
        "• /rsialert &lt;sym&gt; &lt;above|below&gt; &lt;lvl&gt; [tf] — RSI alert\n"
        "• /alerts — List active alerts\n"
        "• /dca &lt;add|list|toggle|del&gt; — Recurring auto-buys\n"
        "• /strat &lt;ema|grid|list|toggle|del&gt; — EMA/RSI &amp; Grid bots\n"
        "• /pause | /resume — Emergency kill switch for auto-trading\n\n"
        "<b>💼 Portfolio &amp; Reports</b>\n"
        "• /balance | /history [sym] | /pnl | /digest &lt;HH:MM|off&gt;\n"
        "• /whoami — Show your Telegram User ID"
    )


def format_ticker(ticker: TickerInfo) -> str:
    """Format 24h market ticker details."""
    pct = ticker.percentage
    pct_str = f"{pct:+.2f}%" if pct is not None else "—"
    trend = "🟢" if (pct or 0) >= 0 else "🔴"
    return (
        f"{trend} <b>{esc(ticker.symbol)}</b>\n"
        f"Last: <code>{esc(fmt_num(ticker.last))}</code> ({esc(pct_str)})\n"
        f"Bid / Ask: <code>{esc(fmt_num(ticker.bid))}</code> / "
        f"<code>{esc(fmt_num(ticker.ask))}</code>\n"
        f"24h High / Low: <code>{esc(fmt_num(ticker.high))}</code> / "
        f"<code>{esc(fmt_num(ticker.low))}</code>\n"
        f"24h Quote Vol: <code>{esc(fmt_num(ticker.quote_volume, 2))}</code>"
    )


def format_orderbook(book: OrderBookSummary) -> str:
    """Format top-N order book asks, bids, and spread."""
    lines = [
        f"📖 <b>Order Book — {esc(book.symbol)}</b>",
        f"Spread: <code>{esc(fmt_num(book.spread_abs))}</code> (<code>{book.spread_pct:.4f}%</code>)",
        "",
        "<b>Asks (Sell Walls):</b>",
    ]
    for price, qty in reversed(book.asks):
        lines.append(f"  🔴 <code>{esc(fmt_num(price))}</code> × <code>{esc(fmt_num(qty))}</code>")
    lines.append("<b>Bids (Buy Support):</b>")
    for price, qty in book.bids:
        lines.append(f"  🟢 <code>{esc(fmt_num(price))}</code> × <code>{esc(fmt_num(qty))}</code>")

    total_vol = book.bid_volume + book.ask_volume
    bid_pct = (book.bid_volume / total_vol * 100.0) if total_vol > 0 else 50.0
    lines.append(
        f"\nTop Depth: Bid <code>{esc(fmt_num(book.bid_volume))}</code> ({bid_pct:.0f}%) "
        f"vs Ask <code>{esc(fmt_num(book.ask_volume))}</code> ({100 - bid_pct:.0f}%)"
    )
    return "\n".join(lines)


def format_ta(ta: TechnicalAnalysis) -> str:
    """Format multi-indicator technical analysis report."""
    bias_icon = {"BULLISH": "🟢", "BEARISH": "🔴", "NEUTRAL": "🟡"}[ta.trend_bias]
    lines = [
        f"📈 <b>Technical Analysis — {esc(ta.symbol)} ({esc(ta.timeframe)})</b>",
        f"Bias: {bias_icon} <b>{esc(ta.trend_bias)}</b> | Close: <code>{esc(fmt_num(ta.last_close))}</code>",
        "",
        f"• EMA 9 / 21 / 50: <code>{esc(fmt_num(ta.ema_fast))}</code> / "
        f"<code>{esc(fmt_num(ta.ema_slow))}</code> / <code>{esc(fmt_num(ta.ema_trend))}</code>",
        f"• RSI(14): <code>{ta.rsi_14:.2f}</code>",
        f"• MACD(12,26,9): <code>{esc(fmt_num(ta.macd_line, 4))}</code> "
        f"(sig: <code>{esc(fmt_num(ta.macd_signal, 4))}</code>, "
        f"hist: <code>{esc(fmt_num(ta.macd_hist, 4))}</code>)",
        f"• Bollinger(20,2): <code>{esc(fmt_num(ta.bb_lower))}</code> — "
        f"<code>{esc(fmt_num(ta.bb_mid))}</code> — <code>{esc(fmt_num(ta.bb_upper))}</code>",
        f"• ATR(14): <code>{esc(fmt_num(ta.atr_14))}</code>",
        "",
        "<b>Signals:</b>",
    ]
    for sig in ta.signals:
        lines.append(f"  • {esc(sig)}")
    return "\n".join(lines)


def format_balances(
    snapshot: PortfolioSnapshot, mode_label: str, max_items: int = 25
) -> str:
    """Format spot account balances, truncating long testnet asset lists cleanly."""
    if not snapshot.balances:
        return f"💼 <b>Spot Balances</b> [{esc(mode_label)}]\nNo non-zero balances found."

    lines = [f"💼 <b>Spot Balances</b> [{esc(mode_label)}]"]
    for b in snapshot.balances[:max_items]:
        usdt_part = (
            f" (~${esc(fmt_num(b.usdt_value, 2))})"
            if b.usdt_value is not None
            else ""
        )
        locked_part = f" | locked: {esc(fmt_num(b.used))}" if b.used > 0 else ""
        lines.append(
            f"• <b>{esc(b.asset)}</b>: <code>{esc(fmt_num(b.total))}</code> "
            f"(free: {esc(fmt_num(b.free))}{locked_part}){usdt_part}"
        )

    remaining = len(snapshot.balances) - max_items
    if remaining > 0:
        lines.append(f"<i>… and {remaining} more assets</i>")

    lines.append(f"\nEstimated Total: <b>{esc(fmt_num(snapshot.total_usdt, 2))} USDT</b>")
    return "\n".join(lines)


def format_order_preview(preview: OrderPreview, mode_label: str) -> str:
    """Format an unconfirmed order preview card."""
    side_emoji = "🟢" if preview.side == "buy" else "🔴"
    price_line = (
        f"Limit Price: <code>{esc(fmt_num(preview.limit_price))} {esc(preview.quote_currency)}</code>"
        if preview.order_type == "limit"
        else f"Est. Market Price: <code>~{esc(fmt_num(preview.reference_price))} {esc(preview.quote_currency)}</code>"
    )
    base_asset = preview.symbol.split("/")[0]
    return (
        f"{side_emoji} <b>Confirm {esc(preview.side.upper())} Order</b> [{esc(mode_label)}]\n"
        f"Pair: <b>{esc(preview.symbol)}</b>\n"
        f"Type: <code>{esc(preview.order_type.upper())}</code>\n"
        f"Amount: <code>{esc(fmt_num(preview.amount))} {esc(base_asset)}</code>\n"
        f"{price_line}\n"
        f"Est. Total: <code>{esc(fmt_num(preview.estimated_total, 4))} {esc(preview.quote_currency)}</code>\n\n"
        "<i>Expires in 60 seconds. Tap Confirm to submit.</i>"
    )


def format_order_result(result: OrderResult, mode_label: str) -> str:
    """Format an executed/submitted order result."""
    base_asset = result.symbol.split("/")[0] if "/" in result.symbol else ""
    quote_asset = result.symbol.split("/")[1] if "/" in result.symbol else ""
    avg_str = (
        f"{fmt_num(result.average_price)} {quote_asset}".strip()
        if result.average_price is not None
        else "—"
    )
    cost_str = (
        f"{fmt_num(result.cost, 4)} {quote_asset}".strip()
        if result.cost is not None
        else "—"
    )
    return (
        f"✅ <b>Order Submitted</b> [{esc(mode_label)}]\n"
        f"ID: <code>{esc(result.order_id)}</code>\n"
        f"Pair: <b>{esc(result.symbol)}</b> ({esc(result.side.upper())} {esc(result.order_type.upper())})\n"
        f"Status: <code>{esc(result.status)}</code>\n"
        f"Filled: <code>{esc(fmt_num(result.filled))} / {esc(fmt_num(result.amount))} {esc(base_asset)}</code>\n"
        f"Price: <code>{esc(avg_str)}</code>\n"
        f"Total Cost: <code>{esc(cost_str)}</code>"
    )


def format_open_orders(orders: list[OpenOrder]) -> str:
    """Format currently open spot orders."""
    if not orders:
        return "📭 No open orders."

    lines = [f"📋 <b>Open Orders ({len(orders)})</b>"]
    for o in orders:
        price_str = fmt_num(o.price) if o.price is not None else "MARKET"
        lines.append(
            f"• <code>#{esc(o.order_id)}</code> <b>{esc(o.symbol)}</b> "
            f"{esc(o.side.upper())} {esc(o.order_type.upper())} "
            f"<code>{esc(fmt_num(o.amount))}</code> @ <code>{esc(price_str)}</code> "
            f"(filled: {esc(fmt_num(o.filled))})"
        )
    return "\n".join(lines)


def format_trades(symbol: str, trades: list[TradeInfo]) -> str:
    """Format recent executed trades for a symbol."""
    if not trades:
        return f"📭 No recent trades found for <b>{esc(symbol)}</b>."

    lines = [f"🧾 <b>Recent Trades — {esc(symbol)}</b>"]
    for t in trades:
        ts = (t.datetime_str or "")[:19].replace("T", " ")
        lines.append(
            f"• <b>{esc(t.side.upper())}</b> <code>{esc(fmt_num(t.amount))}</code> @ "
            f"<code>{esc(fmt_num(t.price))}</code> "
            f"(cost: <code>{esc(fmt_num(t.cost, 4))}</code>) "
            f"{esc(ts)}"
        )
    return "\n".join(lines)


def format_alerts(alerts: list[AlertRule]) -> str:
    """Format active price and RSI alerts."""
    if not alerts:
        return "🔕 No active alerts.\nUse <code>/alert BTC above 70000</code> or <code>/rsialert BTC below 30 15m</code>."

    lines = [f"🔔 <b>Active Alerts ({len(alerts)})</b>"]
    for a in alerts:
        if a.alert_type == "price":
            lines.append(
                f"• <code>#{a.id}</code> <b>{esc(a.symbol)}</b> price {esc(a.direction)} "
                f"<code>{esc(fmt_num(a.target))}</code>"
            )
        else:
            lines.append(
                f"• <code>#{a.id}</code> <b>{esc(a.symbol)}</b> ({esc(a.timeframe)}) "
                f"RSI(14) {esc(a.direction)} <code>{a.target:g}</code>"
            )
    return "\n".join(lines)


def format_sl_tp_rules(rules: list[SlTpRule]) -> str:
    """Format active Stop-Loss / Take-Profit / Trailing Stop rules."""
    if not rules:
        return (
            "🛡 No active SL/TP rules.\n"
            "Use <code>/sltp BTC 0.001 58000 72000</code> or <code>/trail BTC 0.001 5</code>."
        )

    lines = [f"🛡 <b>Active SL/TP Rules ({len(rules)})</b>"]
    for r in rules:
        parts = []
        if r.trailing_pct is not None:
            trail_sl = (
                r.highest_price * (1.0 - r.trailing_pct / 100.0)
                if r.highest_price is not None
                else None
            )
            parts.append(
                f"Trail {r.trailing_pct:g}% (peak: {fmt_num(r.highest_price)}, stop: {fmt_num(trail_sl)})"
            )
        if r.stop_loss is not None:
            parts.append(f"SL: {fmt_num(r.stop_loss)}")
        if r.take_profit is not None:
            parts.append(f"TP: {fmt_num(r.take_profit)}")
        lines.append(
            f"• <code>#{r.id}</code> <b>{esc(r.symbol)}</b> qty <code>{esc(fmt_num(r.amount))}</code> — "
            f"{esc(' | '.join(parts))}"
        )
    return "\n".join(lines)


def format_dca_plans(plans: list[DcaPlan]) -> str:
    """Format configured DCA plans."""
    if not plans:
        return "🔄 No DCA plans.\nUse <code>/dca add BTC 25 1d</code> to start."

    lines = [f"🔄 <b>DCA Plans ({len(plans)})</b>"]
    for p in plans:
        status = "🟢 ON" if p.enabled else "⏸ OFF"
        avg_entry = (
            fmt_num(p.total_spent_usdt / p.total_bought_base)
            if p.total_bought_base > 0
            else "—"
        )
        next_dt = datetime.fromtimestamp(p.next_run_ts, tz=timezone.utc).strftime(
            "%m-%d %H:%M UTC"
        )
        lines.append(
            f"• <code>#{p.id}</code> {status} <b>{esc(p.symbol)}</b> "
            f"<code>{p.usdt_amount:g} USDT</code> / {esc(format_interval(p.interval_minutes))}\n"
            f"   Runs: {p.total_runs} | Avg: <code>{esc(avg_entry)}</code> | Next: {esc(next_dt)}"
        )
    return "\n".join(lines)


def format_strategies(strategies: list[StrategyConfig]) -> str:
    """Format configured automated trading strategies."""
    if not strategies:
        return (
            "🤖 No strategies configured.\n"
            "Try <code>/strat ema BTC 15m 25 notify</code> or "
            "<code>/strat grid BTC 58000 66000 5 25</code>."
        )

    lines = [f"🤖 <b>Strategies ({len(strategies)})</b>"]
    for s in strategies:
        status = "🟢 ON" if s.enabled else "⏸ OFF"
        mode = "AUTO-TRADE" if s.auto_trade else "NOTIFY"
        if s.strategy_type == "ema_rsi":
            desc = (
                f"EMA/RSI ({s.timeframe}) {s.params.get('usdt_amount', 25)} USDT [{mode}]"
            )
        elif s.strategy_type == "ea":
            min_conf = s.params.get("min_confidence", 70)
            desc = (
                f"EA Advisor ({s.timeframe}) {s.params.get('usdt_amount', 50)} USDT "
                f"(≥{min_conf}% conf) [{mode}]"
            )
        elif s.strategy_type == "dip_buy":
            drop_pct = s.params.get("drop_pct", 5.0)
            usdt = s.params.get("usdt_amount", 30.0)
            desc = f"Dip Buyer (-{drop_pct:g}% dip) {usdt} USDT [{mode}]"
        elif s.strategy_type == "bb_bounce":
            usdt = s.params.get("usdt_amount", 30.0)
            desc = f"Bollinger Bounce ({s.timeframe}) {usdt} USDT [{mode}]"
        elif s.strategy_type == "breakout":
            usdt = s.params.get("usdt_amount", 30.0)
            vol_mult = s.params.get("vol_mult", 1.5)
            desc = f"Vol Breakout ({s.timeframe}, {vol_mult:g}x vol) {usdt} USDT [{mode}]"
        elif s.strategy_type == "macd":
            usdt = s.params.get("usdt_amount", 30.0)
            desc = f"MACD Trend ({s.timeframe}) {usdt} USDT [{mode}]"
        elif s.strategy_type == "tp_ladder":
            tp1 = s.params.get("tp1_pct", 5.0)
            tp2 = s.params.get("tp2_pct", 10.0)
            trail = s.params.get("trail_pct", 5.0)
            desc = f"TP Ladder (+{tp1:g}% / +{tp2:g}% / {trail:g}% trail) [{mode}]"
        else:
            desc = (
                f"GRID {fmt_num(s.params['lower'])}–{fmt_num(s.params['upper'])} "
                f"({s.params['levels']} lvls × {s.params['usdt_per_grid']} USDT)"
            )
        sig = f" | state: {s.last_signal}" if s.last_signal else ""
        lines.append(
            f"• <code>#{s.id}</code> {status} <b>{esc(s.symbol)}</b> — {esc(desc)}{esc(sig)}"
        )
    return "\n".join(lines)


def format_pnl(report: PnlReport, mode_label: str) -> str:
    """Format realized and unrealized PnL report."""
    if report.trade_count == 0:
        return (
            f"💹 <b>PnL Report</b> [{esc(mode_label)}]\n"
            "No trades recorded in the bot journal yet."
        )

    lines = [f"💹 <b>PnL Report</b> [{esc(mode_label)}] ({report.trade_count} trades)"]
    for s in report.symbols:
        unr_str = (
            f"{s.unrealized_pnl:+.2f} USDT" if s.unrealized_pnl is not None else "—"
        )
        pos_str = (
            f"{fmt_num(s.open_qty)} @ {fmt_num(s.avg_entry_price)}"
            if s.open_qty > 0
            else "flat"
        )
        lines.append(
            f"• <b>{esc(s.symbol)}</b> ({esc(pos_str)})\n"
            f"   Realized: <code>{s.realized_pnl:+.2f} USDT</code> | "
            f"Unrealized: <code>{esc(unr_str)}</code>"
        )

    net = report.total_realized_pnl + report.total_unrealized_pnl
    lines.append(
        f"\nTotal Realized: <b>{report.total_realized_pnl:+.2f} USDT</b>\n"
        f"Total Unrealized: <b>{report.total_unrealized_pnl:+.2f} USDT</b>\n"
        f"Net PnL: <b>{net:+.2f} USDT</b>"
    )
    return "\n".join(lines)


def format_dashboard(
    mode_label: str,
    paused: bool,
    tickers: dict[str, TickerInfo],
    active_alerts: int,
    active_rules: int,
    active_bots: int,
) -> str:
    """Format the interactive /menu dashboard summary."""
    engine_state = "⏸ PAUSED" if paused else "🟢 ACTIVE"
    lines = [
        f"🎛 <b>Trading Dashboard</b> [{esc(mode_label)}]",
        f"Auto-Trading: <b>{engine_state}</b> | "
        f"Alerts: <b>{active_alerts}</b> | SL/TP: <b>{active_rules}</b> | Bots: <b>{active_bots}</b>",
        "",
        "<b>Watchlist:</b>",
    ]
    if not tickers:
        lines.append("  <i>No watchlist prices available.</i>")
    else:
        for sym, t in tickers.items():
            pct = f"{t.percentage:+.2f}%" if t.percentage is not None else "—"
            icon = "🟢" if (t.percentage or 0) >= 0 else "🔴"
            lines.append(
                f"  {icon} <b>{esc(sym)}</b>: <code>{esc(fmt_num(t.last))}</code> ({esc(pct)})"
            )
    lines.append("\n<i>Tap a coin below for quick trade &amp; TA actions:</i>")
    return "\n".join(lines)


def format_coin_card(
    ticker: TickerInfo, free_base: float, free_usdt: float
) -> str:
    """Format the per-coin quick-trade action card with 24h range gauge."""
    base_asset = ticker.symbol.split("/")[0]
    pct = f"{ticker.percentage:+.2f}%" if ticker.percentage is not None else "—"
    range_line = ""
    if (
        ticker.low is not None
        and ticker.high is not None
        and ticker.high > ticker.low
    ):
        pos_pct = (ticker.last - ticker.low) / (ticker.high - ticker.low) * 100.0
        gauge = render_bar(pos_pct, width=8, fill="▓", empty="░")
        range_line = (
            f"\n24h Range: <code>{esc(fmt_num(ticker.low))}</code> "
            f"[{gauge}] <code>{esc(fmt_num(ticker.high))}</code>"
        )
    return (
        f"🪙 <b>{esc(ticker.symbol)} Quick Trade</b>\n"
        "━━━━━━━━━━━━━━━\n"
        f"Open: <code>${esc(fmt_num(ticker.open_price))}</code> | "
        f"Actual: <code>${esc(fmt_num(ticker.last))}</code> ({esc(pct)})\n"
        f"Bid / Ask: <code>{esc(fmt_num(ticker.bid))}</code> / <code>{esc(fmt_num(ticker.ask))}</code>"
        f"{range_line}\n\n"
        f"Free <b>{esc(base_asset)}</b>: <code>{esc(fmt_num(free_base))}</code>\n"
        f"Free <b>USDT</b>: <code>{esc(fmt_num(free_usdt, 2))}</code>"
    )


def render_mini_chart(
    candles: list[list[float]],
    width: int = 20,
    height: int = 4,
    current_price: float | None = None,
) -> str:
    """Render a compact monospace Unicode area mini-chart suitable for Telegram HTML."""
    closes: list[float] = []
    for candle in candles[-width:]:
        if len(candle) >= 5:
            try:
                val = float(candle[4])
            except (TypeError, ValueError):
                continue
            if val > 0:
                closes.append(val)

    if len(closes) < 2:
        return ""

    if current_price is not None and current_price > 0:
        last_close = closes[-1]
        if last_close > 0 and abs(current_price - last_close) / last_close <= 0.25:
            closes[-1] = float(current_price)

    lo = min(closes)
    hi = max(closes)
    total_units = height * 2

    if hi <= lo:
        levels = [height for _ in closes]
        mid = lo
    else:
        levels = [
            max(1, min(total_units, round((v - lo) / (hi - lo) * (total_units - 1)) + 1))
            for v in closes
        ]
        mid = (hi + lo) / 2.0

    raw_labels = {
        0: fmt_num(hi),
        height // 2: fmt_num(mid),
        height - 1: fmt_num(lo),
    }
    label_width = max(len(lbl) for lbl in raw_labels.values())

    rows: list[str] = []
    for row_idx in range(height):
        bottom_unit = (height - 1 - row_idx) * 2
        chars: list[str] = []
        for level in levels:
            if level >= bottom_unit + 2:
                chars.append("█")
            elif level == bottom_unit + 1:
                chars.append("▄")
            else:
                chars.append(" ")
        lbl = raw_labels.get(row_idx, "").rjust(label_width)
        rows.append(f"{lbl} ┤{''.join(chars)}")
    return "\n".join(rows)


def format_main_menu(
    mode_label: str,
    paused: bool,
    tickers: dict[str, TickerInfo],
    active_alerts: int,
    active_rules: int,
    active_bots: int,
    *,
    chart_symbol: str | None = None,
    chart_timeframe: str = "15m",
    chart_candles: list[list[float]] | None = None,
    live_refresh: bool = False,
    updated_str: str | None = None,
) -> str:
    """Format the graphical Main Menu home screen with an optional live mini-chart."""
    engine_state = "⏸ PAUSED" if paused else "🟢 RUNNING"
    live_badge = "  🔴 <b>LIVE (5s)</b>" if live_refresh else ""
    lines = [
        f"🎛 <b>Trading Dashboard</b> [{esc(mode_label)}]{live_badge}",
        "━━━━━━━━━━━━━━━",
        f"Auto-Trading: <b>{engine_state}</b>",
        f"🔔 Alerts: <b>{active_alerts}</b>  •  🛡 SL/TP: <b>{active_rules}</b>  •  🤖 Bots: <b>{active_bots}</b>",
    ]

    if chart_symbol and chart_candles:
        chart_ticker = tickers.get(chart_symbol)
        current_price = chart_ticker.last if chart_ticker is not None else None
        mini_chart = render_mini_chart(chart_candles, current_price=current_price)
        if mini_chart:
            lines.append("")
            lines.append(
                f"📈 <b>Live Chart — {esc(chart_symbol)} ({esc(chart_timeframe)})</b>"
            )
            if chart_ticker is not None:
                pct_str = (
                    f"{chart_ticker.percentage:+.2f}%"
                    if chart_ticker.percentage is not None
                    else "—"
                )
                open_str = (
                    f"${fmt_num(chart_ticker.open_price)}"
                    if chart_ticker.open_price is not None
                    else "—"
                )
                actual_str = f"${fmt_num(chart_ticker.last)}"
                lines.append(
                    f"Open: <code>{esc(open_str)}</code>  →  Actual: <code>{esc(actual_str)}</code> ({esc(pct_str)})"
                )
            lines.append(f"<pre>{esc(mini_chart)}</pre>")

    lines.extend(["", "<b>Watchlist Snapshot:</b>"])
    if not tickers:
        lines.append("  <i>No watchlist prices available.</i>")
    else:
        for sym, t in tickers.items():
            pct = f"{t.percentage:+.2f}%" if t.percentage is not None else "—"
            icon = "🟢" if (t.percentage or 0) >= 0 else "🔴"
            lines.append(
                f"  {icon} <b>{esc(sym)}</b>  <code>${esc(fmt_num(t.last))}</code>  ({esc(pct)})"
            )
    footer_ts = f"Updated {esc(updated_str)} • " if updated_str else ""
    lines.append(f"\n<i>{footer_ts}Choose a sub-menu below:</i>")
    return "\n".join(lines)


def format_markets_submenu(
    tickers: dict[str, TickerInfo],
    live_refresh: bool = False,
    updated_str: str | None = None,
) -> str:
    """Format the Markets & Charts sub-menu with Opening Price, Actual Price, and 24h gauge."""
    live_badge = "  🔴 <b>LIVE (5s)</b>" if live_refresh else ""
    lines = [
        f"📊 <b>Markets &amp; Charts</b>{live_badge}",
        "━━━━━━━━━━━━━━━",
    ]
    if not tickers:
        lines.append("<i>No watchlist coins found. Use /watch add BTC.</i>")
    else:
        for sym, t in tickers.items():
            pct = f"{t.percentage:+.2f}%" if t.percentage is not None else "—"
            icon = "🟢" if (t.percentage or 0) >= 0 else "🔴"
            bar = ""
            if t.low is not None and t.high is not None and t.high > t.low:
                pos = (t.last - t.low) / (t.high - t.low) * 100.0
                bar = f"  [{render_bar(pos, width=6, fill='▓', empty='░')}]"
            open_val = f"${fmt_num(t.open_price)}" if t.open_price is not None else "—"
            actual_val = f"${fmt_num(t.last)}"
            lines.append(
                f"{icon} <b>{esc(sym)}</b> ({esc(pct)}){bar}\n"
                f"   Open: <code>{esc(open_val)}</code>  →  Actual: <code>{esc(actual_val)}</code>"
            )
    footer_ts = f"Updated {esc(updated_str)} • " if updated_str else ""
    lines.append(f"\n<i>{footer_ts}Tap a coin below for charts, order book, or AI advice:</i>")
    return "\n".join(lines)


def format_trade_submenu(
    watchlist: list[str], open_orders_count: int, max_order_usdt: float
) -> str:
    """Format the Quick Trade sub-menu."""
    return (
        "💱 <b>Quick Trade</b>\n"
        "━━━━━━━━━━━━━━━\n"
        f"Max Order Cap: <code>{fmt_num(max_order_usdt, 2)} USDT</code>\n"
        f"Open Orders: <b>{open_orders_count}</b>\n\n"
        "<i>Pick a coin below for 1-tap $25/$50/$100 buys or % sells,\n"
        "or type <code>/buy BTC 50usdt</code> / <code>/sell BTC 0.001</code>.</i>"
    )


def format_ea_submenu(
    ea_strats: list[StrategyConfig], paused: bool, ai_enabled: bool
) -> str:
    """Format the Expert Advisor sub-menu in simple English."""
    status_line = "🟢 Ready" if ai_enabled else "⚠️ Not configured (set CF_ANALYZER_URL)"
    auto_line = "⏸ Paused" if paused else "🟢 Active"
    lines = [
        "🤖 <b>Expert Advisor (Simple English AI)</b>",
        "━━━━━━━━━━━━━━━",
        f"AI Service: <b>{status_line}</b> | Auto-Trading: <b>{auto_line}</b>",
        "",
        "Ask for plain-English buy/sell advice with ready-made safety floors &amp; profit targets, or run an autonomous EA watcher.",
    ]
    if ea_strats:
        lines.extend(["", f"<b>Active Auto-EA Watchers ({len(ea_strats)}):</b>"])
        for s in ea_strats:
            state = "🟢 ON" if s.enabled else "⏸ OFF"
            mode = "AUTO" if s.auto_trade else "NOTIFY"
            sig = f" — last: {s.last_signal}" if s.last_signal else ""
            lines.append(
                f"• <code>#{s.id}</code> {state} <b>{esc(s.symbol)}</b> ({esc(s.timeframe)}, "
                f"${s.params.get('usdt_amount', 50):g}, {mode}){esc(sig)}"
            )
    else:
        lines.extend(["", "<i>No Auto-EA watchers yet. Tap Setup Auto-EA below!</i>"])
    return "\n".join(lines)


def format_safety_submenu(alerts_count: int, rules_count: int) -> str:
    """Format the Safety & Alerts sub-menu."""
    return (
        "🛡 <b>Safety &amp; Alerts</b>\n"
        "━━━━━━━━━━━━━━━\n"
        f"🔔 Active Price/RSI Alerts: <b>{alerts_count}</b>\n"
        f"🛡 Active Stop-Loss / Take-Profit Rules: <b>{rules_count}</b>\n\n"
        "<b>Quick Commands:</b>\n"
        "• <code>/trail BTC 0.002 5 54000</code> — 5% trailing safety net\n"
        "• <code>/sltp BTC 0.002 47000 54000</code> — fixed stop &amp; target\n"
        "• <code>/alert BTC above 52000</code> — price alert"
    )


def format_portfolio_submenu(snapshot: PortfolioSnapshot, pnl: PnlReport) -> str:
    """Format the Portfolio & PnL sub-menu summary."""
    net = pnl.total_realized_pnl + pnl.total_unrealized_pnl
    return (
        "💼 <b>Portfolio &amp; Performance</b>\n"
        "━━━━━━━━━━━━━━━\n"
        f"Estimated Spot Value: <b>{esc(fmt_num(snapshot.total_usdt, 2))} USDT</b>\n"
        f"Non-Zero Assets: <b>{len(snapshot.balances)}</b>\n"
        f"Journal Trades: <b>{pnl.trade_count}</b>\n"
        f"Net Journal PnL: <b>{net:+.2f} USDT</b> "
        f"(Realized <code>{pnl.total_realized_pnl:+.2f}</code> | "
        f"Unrealized <code>{pnl.total_unrealized_pnl:+.2f}</code>)"
    )


def format_settings_submenu(
    mode_label: str,
    paused: bool,
    max_order_usdt: float,
    dca_count: int,
    strat_count: int,
    ea_count: int,
) -> str:
    """Format the Bots & Settings sub-menu."""
    engine_state = "⏸ PAUSED" if paused else "🟢 RUNNING"
    return (
        f"⚙️ <b>Bots &amp; Settings</b> [{esc(mode_label)}]\n"
        "━━━━━━━━━━━━━━━\n"
        f"Auto-Trading: <b>{engine_state}</b>\n"
        f"Max Order Cap: <code>{fmt_num(max_order_usdt, 2)} USDT</code>\n\n"
        f"• 🔄 DCA Plans: <b>{dca_count}</b>\n"
        f"• 📈 Trading Bots: <b>{strat_count}</b>\n"
        f"• 🤖 Expert Advisor Bots: <b>{ea_count}</b>"
    )


def format_daily_digest(
    mode_label: str,
    snapshot: PortfolioSnapshot,
    pnl: PnlReport,
    alerts_count: int,
    rules_count: int,
    bots_count: int,
) -> str:
    """Format the scheduled daily UTC portfolio digest."""
    net = pnl.total_realized_pnl + pnl.total_unrealized_pnl
    top_assets = ", ".join(
        f"{b.asset}: {fmt_num(b.total)}" for b in snapshot.balances[:5]
    ) or "None"
    return (
        f"🗞 <b>Daily Portfolio Digest</b> [{esc(mode_label)}]\n"
        f"Portfolio Value: <b>{esc(fmt_num(snapshot.total_usdt, 2))} USDT</b>\n"
        f"Top Balances: {esc(top_assets)}\n"
        f"Journal Net PnL: <b>{net:+.2f} USDT</b> "
        f"(Realized {pnl.total_realized_pnl:+.2f} / Unrealized {pnl.total_unrealized_pnl:+.2f})\n"
        f"Active Monitors: {alerts_count} alerts | {rules_count} SL/TP | {bots_count} bots"
    )


def format_ai_analysis(analysis: AiMarketAnalysis) -> str:
    """Format Cloudflare Workers AI Expert Advisor output in plain English."""
    badges = {
        "STRONG_BUY": "🟢🚀",
        "BUY": "🟢",
        "NEUTRAL": "🟡",
        "SELL": "🔴",
        "STRONG_SELL": "🔴⚠️",
    }
    badge = badges.get(analysis.verdict.upper(), "🤖")
    conf_bar = render_bar(analysis.confidence, width=10)
    lines = [
        f"{badge} <b>AI Market Analyzer — Expert Advisor ({esc(analysis.symbol)}, {esc(analysis.timeframe)})</b>",
        "━━━━━━━━━━━━━━━",
        f"Advice: <b>{esc(analysis.verdict)}</b>  •  Mood: <i>{esc(analysis.regime)}</i>",
        f"Confidence: {conf_bar} <b>{analysis.confidence}%</b>",
        "",
        "<b>What's Happening:</b>",
        esc(analysis.summary),
    ]

    if analysis.answer:
        lines.extend(["", f"<b>Direct Answer:</b>\n{esc(analysis.answer)}"])

    if analysis.bull_case or analysis.bear_case:
        lines.extend(["", "<b>⚖️ Both Sides:</b>"])
        if analysis.bull_case:
            lines.append(f"• 🟢 Buyers' Case: {esc(analysis.bull_case)}")
        if analysis.bear_case:
            lines.append(f"• 🔴 Sellers' Case: {esc(analysis.bear_case)}")

    if analysis.ea_proposal is not None:
        ea = analysis.ea_proposal
        lines.extend(["", "<b>Expert Advisor Plan:</b>"])
        size_part = (
            f" (~<code>${fmt_num(ea.suggested_usdt, 2)} USDT</code>)"
            if ea.suggested_usdt
            else ""
        )
        lines.append(f"• Suggested Move: <b>{esc(ea.action)}</b>{size_part}")
        if ea.reason:
            lines.append(f"• Why: {esc(ea.reason)}")
        if analysis.risk_reward:
            lines.append(f"• 🎯 Risk vs. Reward: <code>{esc(analysis.risk_reward)}</code>")
        risk_bits: list[str] = []
        if ea.stop_loss_price is not None:
            risk_bits.append(f"Safety Floor: <code>${esc(fmt_num(ea.stop_loss_price))}</code>")
        if ea.trailing_stop_pct is not None:
            risk_bits.append(f"Trailing Net: <code>{ea.trailing_stop_pct:g}%</code>")
        if ea.take_profit_price is not None:
            risk_bits.append(f"Target: <code>${esc(fmt_num(ea.take_profit_price))}</code>")
        if risk_bits:
            lines.append(f"• Risk Guard: {' | '.join(risk_bits)}")

    lines.extend(
        [
            "",
            "<b>Key Prices to Watch:</b>",
            f"• Safety Floor: <code>{esc(fmt_num(analysis.support))}</code> | "
            f"Target Ceiling: <code>{esc(fmt_num(analysis.resistance))}</code> | "
            f"Danger Below: <code>{esc(fmt_num(analysis.invalidation))}</code>",
            f"• Plan: <b>{esc(analysis.bias)}</b> — Entry: <code>{esc(analysis.entry_zone)}</code>",
            f"• Exit Floor: <code>{esc(analysis.stop_loss)}</code> | Profit Goal: <code>{esc(analysis.take_profit)}</code>",
        ]
    )

    if analysis.risks:
        lines.extend(["", "<b>Watch Out For:</b>"])
        for risk in analysis.risks:
            lines.append(f"• {esc(risk)}")

    lines.append(
        f"\n<i>Powered by Cloudflare Workers AI ({esc(analysis.model)}) • Not financial advice.</i>"
    )
    return "\n".join(lines)


def format_trade_journal(entries: list[JournalEntry], mode_label: str) -> str:
    """Format multi-coin trade journal entries in simple HTML."""
    header = f"📜 <b>Recent Trade History</b> [{esc(mode_label)}]\n━━━━━━━━━━━━━━━"
    if not entries:
        return f"{header}\nNo recorded trades yet."
    lines = [header]
    for entry in entries[:15]:
        emoji = "🟢" if entry.side.lower() == "buy" else "🔴"
        lines.append(
            f"• {emoji} <b>{esc(entry.side.upper())}</b> <b>{esc(entry.symbol)}</b> — "
            f"<code>{esc(fmt_num(entry.amount))}</code> @ <code>${esc(fmt_num(entry.price))}</code> "
            f"(<code>${entry.cost_usdt:.2f}</code>) • <i>{esc(entry.source)}</i>"
        )
    return "\n".join(lines)


def format_chat_welcome(mode_label: str, history_count: int) -> str:
    """Format the AI Chat Mode welcome & quick-starter hub."""
    mem_note = (
        f"Memory: <b>{history_count}</b> saved message(s)"
        if history_count > 0
        else "Memory: <i>Fresh conversation</i>"
    )
    return (
        f"💬 <b>AI Trading Chat — ON</b> [{esc(mode_label)}]\n"
        "━━━━━━━━━━━━━━━\n"
        "Ask anything in plain English — for example: <i>\"my orders history\"</i>, "
        "<i>\"protect my SOL\"</i>, or <i>\"can you add a strategy?\"</i>.\n\n"
        f"{mem_note} • Slash commands still work anytime.\n"
        "<i>Chat never executes a trade or rule without your confirmation tap.</i>"
    )


def format_chat_reply(chat_reply: ChatReply) -> str:
    """Format a conversational AI reply for Telegram HTML."""
    return (
        f"💬 {esc(chat_reply.reply)}\n\n"
        f"<i>{esc(chat_reply.model)} • AI Chat (tap Exit Chat to leave)</i>"
    )
