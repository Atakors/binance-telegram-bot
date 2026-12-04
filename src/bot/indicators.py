"""Pure-Python technical analysis indicators with zero external dependencies."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class TechnicalAnalysis:
    """Multi-indicator technical snapshot for an OHLCV series."""

    symbol: str
    timeframe: str
    last_close: float
    ema_fast: float
    ema_slow: float
    ema_trend: float
    rsi_14: float
    macd_line: float
    macd_signal: float
    macd_hist: float
    bb_upper: float
    bb_mid: float
    bb_lower: float
    atr_14: float
    trend_bias: Literal["BULLISH", "BEARISH", "NEUTRAL"]
    signals: list[str]


def sma(values: list[float], period: int) -> list[float]:
    """Compute Simple Moving Average over a sliding window."""
    if period <= 0:
        raise ValueError("period must be positive")
    if len(values) < period:
        raise ValueError(f"Need at least {period} values for SMA, got {len(values)}")

    out: list[float] = []
    window_sum = sum(values[:period])
    out.append(window_sum / period)
    for i in range(period, len(values)):
        window_sum += values[i] - values[i - period]
        out.append(window_sum / period)
    return out


def ema(values: list[float], period: int) -> list[float]:
    """Compute Exponential Moving Average seeded with the initial SMA."""
    if period <= 0:
        raise ValueError("period must be positive")
    if len(values) < period:
        raise ValueError(f"Need at least {period} values for EMA, got {len(values)}")

    k = 2.0 / (period + 1)
    seed = sum(values[:period]) / period
    out = [seed]
    prev = seed
    for price in values[period:]:
        prev = price * k + prev * (1.0 - k)
        out.append(prev)
    return out


def rsi(closes: list[float], period: int = 14) -> list[float]:
    """Compute Wilder's smoothed Relative Strength Index."""
    if period <= 0:
        raise ValueError("period must be positive")
    if len(closes) < period + 1:
        raise ValueError(
            f"Need at least {period + 1} closes for RSI({period}), got {len(closes)}"
        )

    deltas = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    gains = [max(d, 0.0) for d in deltas]
    losses = [max(-d, 0.0) for d in deltas]

    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period

    def _to_rsi(ag: float, al: float) -> float:
        if al == 0.0 and ag == 0.0:
            return 50.0
        if al == 0.0:
            return 100.0
        rs = ag / al
        return 100.0 - (100.0 / (1.0 + rs))

    out = [_to_rsi(avg_gain, avg_loss)]
    for i in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        out.append(_to_rsi(avg_gain, avg_loss))
    return out


def macd(
    closes: list[float],
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[list[float], list[float], list[float]]:
    """Compute MACD line, signal line, and histogram."""
    if len(closes) < slow + signal - 1:
        raise ValueError(
            f"Need at least {slow + signal - 1} closes for MACD, got {len(closes)}"
        )
    ema_f = ema(closes, fast)
    ema_s = ema(closes, slow)
    # Align fast EMA tail to slow EMA tail (ema_f starts at index fast-1, ema_s at slow-1)
    offset = slow - fast
    macd_line = [ema_f[i + offset] - ema_s[i] for i in range(len(ema_s))]
    signal_line = ema(macd_line, signal)
    sig_offset = len(macd_line) - len(signal_line)
    aligned_macd = macd_line[sig_offset:]
    hist = [m - s for m, s in zip(aligned_macd, signal_line)]
    return aligned_macd, signal_line, hist


def bollinger_bands(
    closes: list[float], period: int = 20, num_std: float = 2.0
) -> tuple[float, float, float]:
    """Compute latest (upper, middle, lower) Bollinger Bands."""
    if len(closes) < period:
        raise ValueError(
            f"Need at least {period} closes for Bollinger Bands, got {len(closes)}"
        )
    window = closes[-period:]
    mid = statistics.fmean(window)
    std = statistics.pstdev(window)
    return mid + num_std * std, mid, mid - num_std * std


def atr(
    highs: list[float],
    lows: list[float],
    closes: list[float],
    period: int = 14,
) -> float:
    """Compute latest Average True Range using Wilder's smoothing."""
    if len(closes) < period + 1 or len(highs) != len(closes) or len(lows) != len(closes):
        raise ValueError(f"Need at least {period + 1} aligned OHLC bars for ATR")

    true_ranges: list[float] = []
    for i in range(1, len(closes)):
        tr = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
        true_ranges.append(tr)

    val = sum(true_ranges[:period]) / period
    for tr in true_ranges[period:]:
        val = (val * (period - 1) + tr) / period
    return val


def analyze_ohlcv(
    symbol: str, timeframe: str, candles: list[list[float]]
) -> TechnicalAnalysis:
    """Analyze ccxt OHLCV candles and return indicators plus a directional bias."""
    if len(candles) < 35:
        raise ValueError(
            f"Need at least 35 candles for technical analysis, got {len(candles)}"
        )

    highs = [float(c[2]) for c in candles]
    lows = [float(c[3]) for c in candles]
    closes = [float(c[4]) for c in candles]

    if any(not math.isfinite(x) for x in closes):
        raise ValueError("OHLCV series contains non-finite close prices")

    last_close = closes[-1]
    ema_fast_val = ema(closes, 9)[-1]
    ema_slow_val = ema(closes, 21)[-1]
    ema_trend_val = ema(closes, min(50, len(closes)))[-1]
    rsi_val = rsi(closes, 14)[-1]
    macd_lines, macd_signals, macd_hists = macd(closes, 12, 26, 9)
    macd_line_val = macd_lines[-1]
    macd_signal_val = macd_signals[-1]
    macd_hist_val = macd_hists[-1]
    bb_upper, bb_mid, bb_lower = bollinger_bands(closes, 20, 2.0)
    atr_val = atr(highs, lows, closes, 14)

    signals: list[str] = []
    score = 0

    if ema_fast_val > ema_slow_val:
        signals.append("EMA 9 > EMA 21 (short-term bullish)")
        score += 1
    elif ema_fast_val < ema_slow_val:
        signals.append("EMA 9 < EMA 21 (short-term bearish)")
        score -= 1

    if last_close > ema_trend_val:
        signals.append("Price above EMA 50 (uptrend)")
        score += 1
    elif last_close < ema_trend_val:
        signals.append("Price below EMA 50 (downtrend)")
        score -= 1

    if rsi_val <= 30.0:
        signals.append(f"RSI(14) oversold ({rsi_val:.1f} ≤ 30)")
        score += 1
    elif rsi_val >= 70.0:
        signals.append(f"RSI(14) overbought ({rsi_val:.1f} ≥ 70)")
        score -= 1
    else:
        signals.append(f"RSI(14) neutral ({rsi_val:.1f})")

    if macd_hist_val > 1e-9:
        signals.append("MACD histogram positive (bullish momentum)")
        score += 1
    elif macd_hist_val < -1e-9:
        signals.append("MACD histogram negative (bearish momentum)")
        score -= 1

    if bb_upper > bb_lower:
        band_pos = (last_close - bb_lower) / (bb_upper - bb_lower)
        if band_pos <= 0.15:
            signals.append("Price near lower Bollinger Band")
        elif band_pos >= 0.85:
            signals.append("Price near upper Bollinger Band")

    if score >= 2:
        trend_bias: Literal["BULLISH", "BEARISH", "NEUTRAL"] = "BULLISH"
    elif score <= -2:
        trend_bias = "BEARISH"
    else:
        trend_bias = "NEUTRAL"

    return TechnicalAnalysis(
        symbol=symbol,
        timeframe=timeframe,
        last_close=last_close,
        ema_fast=ema_fast_val,
        ema_slow=ema_slow_val,
        ema_trend=ema_trend_val,
        rsi_14=rsi_val,
        macd_line=macd_line_val,
        macd_signal=macd_signal_val,
        macd_hist=macd_hist_val,
        bb_upper=bb_upper,
        bb_mid=bb_mid,
        bb_lower=bb_lower,
        atr_14=atr_val,
        trend_bias=trend_bias,
        signals=signals,
    )
