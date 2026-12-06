"""Async client for the Cloudflare Workers AI Market Analyzer & Expert Advisor service."""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import httpx

from bot.config import Settings
from bot.exchange import BinanceService, ExchangeError, OrderBookSummary, TickerInfo
from bot.indicators import (
    TechnicalAnalysis,
    analyze_ohlcv,
    compute_market_structure,
    higher_and_lower_timeframes,
    summarize_timeframe,
)

if TYPE_CHECKING:
    from bot.storage import BotStorage


class AiAnalyzerError(Exception):
    """User-facing error raised when calling the Cloudflare AI Analyzer Worker."""


@dataclass(frozen=True)
class EaProposal:
    """Actionable Expert Advisor trade & risk proposal."""

    action: str
    suggested_usdt: float | None
    stop_loss_price: float | None
    take_profit_price: float | None
    trailing_stop_pct: float | None
    reason: str


@dataclass(frozen=True)
class AiMarketAnalysis:
    """Structured market analysis returned by the Cloudflare Workers AI analyzer."""

    symbol: str
    timeframe: str
    model: str
    verdict: str
    confidence: int
    regime: str
    summary: str
    support: float | None
    resistance: float | None
    invalidation: float | None
    bias: str
    entry_zone: str
    stop_loss: str
    take_profit: str
    risks: list[str]
    answer: str | None
    ea_proposal: EaProposal | None = None
    bull_case: str | None = None
    bear_case: str | None = None
    risk_reward: str | None = None


@dataclass(frozen=True)
class SuggestedAction:
    """Optional 1-tap UI action button suggested by the AI copilot."""

    action_type: str
    symbol: str | None = None
    usdt: float | None = None
    strategy_type: str | None = None
    timeframe: str | None = None
    auto_trade: bool | None = None
    lower: float | None = None
    upper: float | None = None
    levels: int | None = None
    interval: str | None = None
    direction: str | None = None
    target: float | None = None
    stop_loss: float | None = None
    take_profit: float | None = None
    trailing_pct: float | None = None
    strategy_id: int | None = None
    paused: bool | None = None
    drop_pct: float | None = None
    tp1_pct: float | None = None
    tp2_pct: float | None = None
    trail_pct: float | None = None


@dataclass(frozen=True)
class ChatReply:
    """Conversational response from Cloudflare Workers AI /chat."""

    model: str
    reply: str
    suggested_action: SuggestedAction | None = None


class CloudflareAiAnalyzer:
    """Async HTTP client wrapping the deployed Cloudflare Worker."""

    def __init__(
        self,
        settings: Settings,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        self._client = client
        self._owns_client = client is None

    def _get_base_url(self) -> str:
        base = self._settings.cf_analyzer_url.strip().rstrip("/")
        if not base:
            raise AiAnalyzerError(
                "Cloudflare AI Analyzer is not configured. Set CF_ANALYZER_URL in .env."
            )
        return base

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self._settings.cf_analyzer_timeout
            )
        return self._client

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        token = self._settings.cf_analyzer_token.strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    async def close(self) -> None:
        """Close the owned httpx client."""
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def health(self) -> dict[str, Any]:
        """Check Worker /health endpoint."""
        base = self._get_base_url()
        client = self._get_client()
        try:
            resp = await client.get(f"{base}/health")
        except httpx.HTTPError as exc:
            raise AiAnalyzerError(f"Could not reach Cloudflare Worker: {exc}") from exc

        if resp.status_code != 200:
            raise AiAnalyzerError(
                f"Cloudflare Worker health check returned HTTP {resp.status_code}"
            )
        try:
            data = resp.json()
        except ValueError as exc:
            raise AiAnalyzerError("Invalid JSON from Worker /health") from exc
        if not data.get("ok"):
            raise AiAnalyzerError(f"Worker reported unhealthy status: {data}")
        return data

    async def analyze(
        self,
        symbol: str,
        timeframe: str,
        ticker: TickerInfo,
        ta: TechnicalAnalysis,
        orderbook: OrderBookSummary | None,
        recent_closes: list[float],
        question: str | None = None,
        portfolio_context: dict[str, Any] | None = None,
        market_structure: dict[str, Any] | None = None,
        multi_timeframe: dict[str, Any] | None = None,
    ) -> AiMarketAnalysis:
        """Send market indicators & optional portfolio context to Cloudflare Workers AI."""
        base = self._get_base_url()
        client = self._get_client()

        payload: dict[str, Any] = {
            "symbol": symbol,
            "timeframe": timeframe,
            "ticker": {
                "last": ticker.last,
                "bid": ticker.bid,
                "ask": ticker.ask,
                "change_24h_pct": ticker.percentage,
                "high_24h": ticker.high,
                "low_24h": ticker.low,
                "quote_volume_24h": ticker.quote_volume,
            },
            "indicators": {
                "ema_9": ta.ema_fast,
                "ema_21": ta.ema_slow,
                "ema_50": ta.ema_trend,
                "rsi_14": ta.rsi_14,
                "macd_line": ta.macd_line,
                "macd_signal": ta.macd_signal,
                "macd_hist": ta.macd_hist,
                "bb_upper": ta.bb_upper,
                "bb_mid": ta.bb_mid,
                "bb_lower": ta.bb_lower,
                "atr_14": ta.atr_14,
                "heuristic_bias": ta.trend_bias,
                "signals": ta.signals,
            },
            "orderbook": (
                {
                    "spread_abs": orderbook.spread_abs,
                    "spread_pct": orderbook.spread_pct,
                    "top5_bid_vol": orderbook.bid_volume,
                    "top5_ask_vol": orderbook.ask_volume,
                    "best_bid": orderbook.bids[0][0] if orderbook.bids else None,
                    "best_ask": orderbook.asks[0][0] if orderbook.asks else None,
                }
                if orderbook is not None
                else None
            ),
            "recent_closes": [float(c) for c in recent_closes[-20:]],
            "market_structure": market_structure,
            "multi_timeframe": multi_timeframe,
            "portfolio_context": portfolio_context,
            "question": question,
        }

        try:
            resp = await client.post(
                f"{base}/analyze", json=payload, headers=self._headers()
            )
        except httpx.HTTPError as exc:
            raise AiAnalyzerError(f"Cloudflare AI request failed: {exc}") from exc

        try:
            body = resp.json()
        except ValueError as exc:
            raise AiAnalyzerError(
                f"Worker returned non-JSON response (HTTP {resp.status_code})"
            ) from exc

        if resp.status_code != 200 or not body.get("ok"):
            err_msg = body.get("error") or f"HTTP {resp.status_code}"
            raise AiAnalyzerError(f"Worker error: {err_msg}")

        analysis = body.get("analysis") or {}
        levels = analysis.get("key_levels") or {}
        plan = analysis.get("action_plan") or {}

        raw_ea = analysis.get("ea_proposal")
        ea_proposal: EaProposal | None = None
        if isinstance(raw_ea, dict):
            ea_proposal = EaProposal(
                action=str(raw_ea.get("action") or "HOLD").upper(),
                suggested_usdt=_opt_float(raw_ea.get("suggested_usdt")),
                stop_loss_price=_opt_float(raw_ea.get("stop_loss_price")),
                take_profit_price=_opt_float(raw_ea.get("take_profit_price")),
                trailing_stop_pct=_opt_float(raw_ea.get("trailing_stop_pct")),
                reason=str(raw_ea.get("reason") or ""),
            )

        return AiMarketAnalysis(
            symbol=str(body.get("symbol") or symbol),
            timeframe=str(body.get("timeframe") or timeframe),
            model=str(body.get("model") or "workers-ai"),
            verdict=str(analysis.get("verdict") or "NEUTRAL"),
            confidence=int(analysis.get("confidence") or 50),
            regime=str(analysis.get("regime") or "Mixed"),
            summary=str(analysis.get("summary") or ""),
            support=_opt_float(levels.get("support")),
            resistance=_opt_float(levels.get("resistance")),
            invalidation=_opt_float(levels.get("invalidation")),
            bias=str(plan.get("bias") or "Wait & Watch"),
            entry_zone=str(plan.get("entry_zone") or "—"),
            stop_loss=str(plan.get("stop_loss") or "—"),
            take_profit=str(plan.get("take_profit") or "—"),
            risks=[str(r) for r in (analysis.get("risks") or []) if r],
            answer=str(analysis["answer"]) if analysis.get("answer") else None,
            ea_proposal=ea_proposal,
            bull_case=str(analysis["bull_case"]) if analysis.get("bull_case") else None,
            bear_case=str(analysis["bear_case"]) if analysis.get("bear_case") else None,
            risk_reward=str(analysis["risk_reward"]) if analysis.get("risk_reward") else None,
        )

    async def chat(
        self,
        messages: list[dict[str, str]],
        context: dict[str, Any] | None = None,
    ) -> ChatReply:
        """Send multi-turn chat history and live context to Cloudflare Workers AI /chat."""
        base = self._get_base_url()
        client = self._get_client()
        payload: dict[str, Any] = {
            "messages": messages,
            "context": context or {},
        }
        try:
            resp = await client.post(
                f"{base}/chat", json=payload, headers=self._headers()
            )
        except httpx.HTTPError as exc:
            raise AiAnalyzerError(f"Cloudflare AI chat request failed: {exc}") from exc

        try:
            body = resp.json()
        except ValueError as exc:
            raise AiAnalyzerError(
                f"Worker returned non-JSON response (HTTP {resp.status_code})"
            ) from exc

        if resp.status_code != 200 or not body.get("ok"):
            err_msg = body.get("error") or f"HTTP {resp.status_code}"
            raise AiAnalyzerError(f"Worker chat error: {err_msg}")

        raw_action = body.get("suggested_action")
        suggested_action: SuggestedAction | None = None
        if isinstance(raw_action, dict) and raw_action.get("type"):
            suggested_action = SuggestedAction(
                action_type=str(raw_action["type"]).lower(),
                symbol=str(raw_action["symbol"]) if raw_action.get("symbol") else None,
                usdt=_opt_float(raw_action.get("usdt")),
                strategy_type=(
                    str(raw_action["strategy_type"]).lower()
                    if raw_action.get("strategy_type")
                    else None
                ),
                timeframe=(
                    str(raw_action["timeframe"]).lower()
                    if raw_action.get("timeframe")
                    else None
                ),
                auto_trade=_opt_bool(raw_action.get("auto_trade")),
                lower=_opt_float(raw_action.get("lower")),
                upper=_opt_float(raw_action.get("upper")),
                levels=_opt_int(raw_action.get("levels")),
                interval=(
                    str(raw_action["interval"]).lower()
                    if raw_action.get("interval")
                    else None
                ),
                direction=(
                    str(raw_action["direction"]).lower()
                    if raw_action.get("direction")
                    else None
                ),
                target=_opt_float(raw_action.get("target")),
                stop_loss=_opt_float(raw_action.get("stop_loss")),
                take_profit=_opt_float(raw_action.get("take_profit")),
                trailing_pct=_opt_float(raw_action.get("trailing_pct")),
                strategy_id=_opt_int(raw_action.get("strategy_id")),
                paused=_opt_bool(raw_action.get("paused")),
                drop_pct=_opt_float(raw_action.get("drop_pct")),
                tp1_pct=_opt_float(raw_action.get("tp1_pct")),
                tp2_pct=_opt_float(raw_action.get("tp2_pct")),
                trail_pct=_opt_float(raw_action.get("trail_pct")),
            )

        return ChatReply(
            model=str(body.get("model") or "workers-ai"),
            reply=str(body.get("reply") or ""),
            suggested_action=suggested_action,
        )


def _opt_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _opt_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _opt_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    return None


@dataclass(frozen=True)
class AiContextSnapshot:
    """Bundled market, multi-timeframe, structure, and portfolio context for AI analysis."""

    ticker: TickerInfo
    ta: TechnicalAnalysis
    orderbook: OrderBookSummary | None
    recent_closes: list[float]
    market_structure: dict[str, Any]
    multi_timeframe: dict[str, Any]
    portfolio_context: dict[str, Any] | None
    free_base: float
    free_usdt: float


async def gather_ai_market_context(
    settings: Settings,
    exchange: BinanceService,
    storage: BotStorage,
    user_id: int | None,
    symbol: str,
    timeframe: str,
    now: float | None = None,
) -> AiContextSnapshot:
    """Fetch primary + multi-timeframe market data and enrich with user journal PnL."""
    lower_tf, higher_tf = higher_and_lower_timeframes(timeframe)

    tasks: list[Any] = [
        exchange.get_ticker(symbol),
        exchange.get_ohlcv(symbol, timeframe=timeframe, limit=100),
        exchange.get_orderbook_summary(symbol, depth=5),
    ]
    tf_keys: list[str] = []
    if lower_tf != timeframe:
        tf_keys.append("lower")
        tasks.append(exchange.get_ohlcv(symbol, timeframe=lower_tf, limit=60))
    if higher_tf != timeframe:
        tf_keys.append("higher")
        tasks.append(exchange.get_ohlcv(symbol, timeframe=higher_tf, limit=60))

    results = await asyncio.gather(*tasks, return_exceptions=True)
    ticker_res, candles_res, book_res = results[0], results[1], results[2]

    if isinstance(ticker_res, BaseException):
        raise ticker_res
    if isinstance(candles_res, BaseException):
        raise candles_res

    ticker: TickerInfo = ticker_res
    candles: list[list[float]] = candles_res
    orderbook: OrderBookSummary | None = (
        None if isinstance(book_res, BaseException) else book_res
    )

    ta = analyze_ohlcv(symbol, timeframe, candles)
    market_structure = compute_market_structure(candles)
    recent_closes = [float(c[4]) for c in candles[-20:]]

    tf_summaries: dict[str, Any] = {}
    for idx, key in enumerate(tf_keys):
        tf_name = lower_tf if key == "lower" else higher_tf
        raw_tf = results[3 + idx]
        if not isinstance(raw_tf, BaseException) and raw_tf:
            try:
                summary = summarize_timeframe(symbol, tf_name, raw_tf)
                if summary is not None:
                    tf_summaries[key] = summary
            except ValueError:
                pass

    biases = [
        tf_summaries["lower"]["bias"] if "lower" in tf_summaries else None,
        ta.trend_bias,
        tf_summaries["higher"]["bias"] if "higher" in tf_summaries else None,
    ]
    present_biases = [b for b in biases if b is not None]
    if present_biases and all(b == "BULLISH" for b in present_biases):
        alignment = "ALL_BULLISH"
    elif present_biases and all(b == "BEARISH" for b in present_biases):
        alignment = "ALL_BEARISH"
    else:
        alignment = "CONFLICTING"

    multi_timeframe: dict[str, Any] = {
        "primary": {
            "timeframe": timeframe,
            "bias": ta.trend_bias,
            "rsi_14": round(ta.rsi_14, 1),
        },
        "alignment": alignment,
    }
    if "lower" in tf_summaries:
        multi_timeframe["lower"] = tf_summaries["lower"]
    if "higher" in tf_summaries:
        multi_timeframe["higher"] = tf_summaries["higher"]

    base_asset = symbol.split("/")[0]
    free_base = 0.0
    free_usdt = 0.0
    portfolio_context: dict[str, Any] | None = None

    if user_id is not None:
        if settings.has_binance_credentials:
            try:
                free_base, free_usdt = await asyncio.gather(
                    exchange.get_free_balance(base_asset),
                    exchange.get_free_balance("USDT"),
                )
            except ExchangeError:
                pass

        active_rules = [
            {
                "stop_loss": r.stop_loss,
                "take_profit": r.take_profit,
                "trailing_pct": r.trailing_pct,
                "highest_price": r.highest_price,
            }
            for r in storage.list_sl_tp(user_id, active_only=True)
            if r.symbol == symbol
        ]

        pnl = storage.compute_pnl(user_id, {symbol: ticker.last})
        sym_pnl = next((s for s in pnl.symbols if s.symbol == symbol), None)

        ts_now = time.time() if now is None else now
        recent_trades = [
            {
                "side": j.side,
                "amount": j.amount,
                "price": j.price,
                "source": j.source,
                "minutes_ago": max(0, round((ts_now - j.created_at) / 60.0, 1)),
            }
            for j in storage.list_journal(user_id, limit=30)
            if j.symbol == symbol
        ][:3]

        portfolio_context = {
            "free_base": free_base,
            "free_usdt": free_usdt,
            "max_order_usdt": settings.max_order_usdt,
            "has_active_sltp": bool(active_rules),
            "active_sltp": active_rules,
            "open_qty": round(sym_pnl.open_qty, 8) if sym_pnl else 0.0,
            "avg_entry_price": (
                round(sym_pnl.avg_entry_price, 6)
                if sym_pnl and sym_pnl.avg_entry_price is not None
                else None
            ),
            "unrealized_pnl_usdt": (
                round(sym_pnl.unrealized_pnl, 2)
                if sym_pnl and sym_pnl.unrealized_pnl is not None
                else None
            ),
            "realized_pnl_usdt": (
                round(sym_pnl.realized_pnl, 2) if sym_pnl else 0.0
            ),
            "recent_trades": recent_trades,
            "mode": settings.binance_mode,
        }

    return AiContextSnapshot(
        ticker=ticker,
        ta=ta,
        orderbook=orderbook,
        recent_closes=recent_closes,
        market_structure=market_structure,
        multi_timeframe=multi_timeframe,
        portfolio_context=portfolio_context,
        free_base=free_base,
        free_usdt=free_usdt,
    )


_CHAT_STOPWORDS = frozenset(
    {
        "THE",
        "AND",
        "FOR",
        "ARE",
        "YOU",
        "NOT",
        "BUT",
        "ALL",
        "ANY",
        "CAN",
        "BUY",
        "SELL",
        "HOLD",
        "NOW",
        "WHY",
        "HOW",
        "WHAT",
        "WHEN",
        "WITH",
        "MY",
        "IS",
        "IT",
        "IN",
        "ON",
        "TO",
        "OF",
        "AT",
        "OR",
        "DO",
        "IF",
        "ME",
        "UP",
        "SO",
        "GO",
        "NO",
        "YES",
        "GOOD",
        "BAD",
        "BEST",
        "MORE",
        "LESS",
        "STOP",
        "LOSS",
        "RISK",
        "PROFIT",
        "PRICE",
        "CHECK",
        "ABOUT",
        "SHOULD",
        "WOULD",
        "COULD",
        "THINK",
        "MARKET",
        "TRADE",
        "USDT",
        "USD",
        "OPEN",
        "TIME",
        "HIGH",
        "LOW",
        "NEW",
        "TOP",
    }
)


def detect_mentioned_symbol(
    text: str, exchange: BinanceService, watchlist: list[str]
) -> str | None:
    """Find the first valid trading pair mentioned in a user chat message."""
    tokens = re.findall(r"[A-Za-z0-9/]{2,14}", text or "")
    watch_by_base = {sym.split("/")[0].upper(): sym for sym in watchlist if "/" in sym}

    for raw in tokens:
        up = raw.upper()
        if up in _CHAT_STOPWORDS:
            continue
        if up in watch_by_base:
            return watch_by_base[up]

    for raw in tokens:
        up = raw.upper()
        if up in _CHAT_STOPWORDS:
            continue
        try:
            return exchange.normalize_symbol(up)
        except (ExchangeError, ValueError):
            continue
    return None


async def gather_chat_context(
    settings: Settings,
    exchange: BinanceService,
    storage: BotStorage,
    user_id: int,
    user_message: str,
) -> dict[str, Any]:
    """Assemble live portfolio, watchlist, rules, and optional coin TA context for chat."""
    watchlist = storage.get_watchlist(user_id)
    tickers = await exchange.get_tickers_batch(watchlist)

    watchlist_summary = [
        {
            "symbol": sym,
            "last": tickers[sym].last,
            "change_24h_pct": tickers[sym].percentage,
        }
        for sym in watchlist
        if sym in tickers
    ]

    balances_summary: list[dict[str, Any]] = []
    total_usdt: float | None = None
    if settings.has_binance_credentials:
        try:
            snapshot = await exchange.get_balances()
            total_usdt = round(snapshot.total_usdt, 2)
            balances_summary = [
                {
                    "asset": b.asset,
                    "free": b.free,
                    "total": b.total,
                    "usdt_value": round(b.usdt_value, 2)
                    if b.usdt_value is not None
                    else None,
                }
                for b in snapshot.balances[:10]
            ]
        except ExchangeError:
            pass

    journal = storage.list_journal(user_id, limit=200)
    journal_syms = sorted({j.symbol for j in journal})
    missing_syms = [s for s in journal_syms if s not in tickers]
    if missing_syms:
        extra_tickers = await exchange.get_tickers_batch(missing_syms)
        tickers.update(extra_tickers)
    live_prices = {s: t.last for s, t in tickers.items()}
    pnl = storage.compute_pnl(user_id, live_prices)

    positions_pnl = [
        {
            "symbol": s.symbol,
            "open_qty": round(s.open_qty, 8),
            "avg_entry_price": round(s.avg_entry_price, 6)
            if s.avg_entry_price is not None
            else None,
            "live_price": s.live_price,
            "realized_pnl_usdt": round(s.realized_pnl, 2),
            "unrealized_pnl_usdt": round(s.unrealized_pnl, 2)
            if s.unrealized_pnl is not None
            else None,
        }
        for s in pnl.symbols
    ]

    now_ts = time.time()
    recent_trades = [
        {
            "id": j.id,
            "symbol": j.symbol,
            "side": j.side,
            "amount": round(j.amount, 8),
            "price": round(j.price, 6),
            "cost_usdt": round(j.cost_usdt, 2),
            "source": j.source,
            "minutes_ago": max(0, round((now_ts - j.created_at) / 60.0, 1)),
        }
        for j in journal[:15]
    ]

    open_orders_summary: list[dict[str, Any]] = []
    if settings.has_binance_credentials:
        try:
            raw_orders = await exchange.get_open_orders()
            if isinstance(raw_orders, list):
                open_orders_summary = [
                    {
                        "order_id": o.order_id,
                        "symbol": o.symbol,
                        "side": o.side,
                        "order_type": o.order_type,
                        "price": o.price,
                        "amount": round(o.amount, 8),
                    }
                    for o in raw_orders[:10]
                ]
        except ExchangeError:
            pass

    active_rules = [
        {
            "id": r.id,
            "symbol": r.symbol,
            "amount": r.amount,
            "stop_loss": r.stop_loss,
            "take_profit": r.take_profit,
            "trailing_pct": r.trailing_pct,
            "highest_price": r.highest_price,
        }
        for r in storage.list_sl_tp(user_id, active_only=True)
    ]
    protected_syms = {r["symbol"] for r in active_rules}
    unprotected_positions = [
        p["symbol"]
        for p in positions_pnl
        if p["open_qty"] > 0 and p["symbol"] not in protected_syms
    ]

    active_alerts = [
        {
            "id": a.id,
            "type": a.alert_type,
            "symbol": a.symbol,
            "direction": a.direction,
            "target": a.target,
        }
        for a in storage.list_alerts(user_id, active_only=True)
    ]

    dca_plans = [
        {
            "id": d.id,
            "symbol": d.symbol,
            "usdt_amount": d.usdt_amount,
            "interval_min": d.interval_minutes,
            "enabled": d.enabled,
            "runs": d.total_runs,
        }
        for d in storage.list_dca(user_id)
    ]

    strategies = [
        {
            "id": st.id,
            "type": st.strategy_type,
            "symbol": st.symbol,
            "timeframe": st.timeframe,
            "enabled": st.enabled,
            "auto_trade": st.auto_trade,
            "last_signal": st.last_signal,
        }
        for st in storage.list_strategies(user_id)
    ]

    focused_coin: dict[str, Any] | None = None
    mentioned = detect_mentioned_symbol(user_message, exchange, watchlist)
    if mentioned:
        try:
            snap = await gather_ai_market_context(
                settings=settings,
                exchange=exchange,
                storage=storage,
                user_id=user_id,
                symbol=mentioned,
                timeframe="1h",
            )
            focused_coin = {
                "symbol": mentioned,
                "last": snap.ticker.last,
                "change_24h_pct": snap.ticker.percentage,
                "indicators_1h": {
                    "ema_9": snap.ta.ema_fast,
                    "ema_21": snap.ta.ema_slow,
                    "ema_50": snap.ta.ema_trend,
                    "rsi_14": round(snap.ta.rsi_14, 1),
                    "bias": snap.ta.trend_bias,
                },
                "market_structure": snap.market_structure,
                "multi_timeframe": snap.multi_timeframe,
                "position_and_trades": snap.portfolio_context,
            }
        except Exception:
            pass

    return {
        "mode": settings.binance_mode,
        "max_order_usdt": settings.max_order_usdt,
        "trading_paused": storage.is_trading_paused(
            default_paused=not settings.auto_trade_enabled
        ),
        "watchlist": watchlist_summary,
        "total_spot_usdt": total_usdt,
        "top_balances": balances_summary,
        "pnl": {
            "total_realized_usdt": round(pnl.total_realized_pnl, 2),
            "total_unrealized_usdt": round(pnl.total_unrealized_pnl, 2),
            "positions": positions_pnl,
        },
        "active_sl_tp_rules": active_rules,
        "unprotected_positions": unprotected_positions,
        "recent_trades": recent_trades,
        "open_orders": open_orders_summary,
        "active_alerts": active_alerts,
        "dca_plans": dca_plans,
        "strategies": strategies,
        "focused_coin": focused_coin,
    }
