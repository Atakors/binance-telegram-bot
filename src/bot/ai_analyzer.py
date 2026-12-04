"""Async client for the Cloudflare Workers AI Market Analyzer & Expert Advisor service."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

from bot.config import Settings
from bot.exchange import OrderBookSummary, TickerInfo
from bot.indicators import TechnicalAnalysis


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
        )


def _opt_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
