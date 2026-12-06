"""Async client for the Cloudflare Workers AI Market Analyzer & Expert Advisor service."""

from __future__ import annotations

import asyncio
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


def _opt_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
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
