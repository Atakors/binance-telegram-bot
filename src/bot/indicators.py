"""Pure-Python technical analysis indicators with zero external dependencies."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Any, Literal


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


_TF_PAIRS: dict[str, tuple[str, str]] = {
    "1m": ("1m", "15m"),
    "5m": ("1m", "1h"),
    "15m": ("5m", "1h"),
    "30m": ("5m", "4h"),
    "1h": ("15m", "4h"),
    "4h": ("1h", "1d"),
    "1d": ("4h", "1w"),
    "1w": ("1d", "1w"),
}


def higher_and_lower_timeframes(primary: str) -> tuple[str, str]:
    """Return (lower_tf, higher_tf) surrounding a primary timeframe."""
    return _TF_PAIRS.get(primary.strip().lower(), ("15m", "4h"))


def compute_market_structure(candles: list[list[float]]) -> dict[str, Any]:
    """Summarize volume spikes, 20-bar swing range, Bollinger position, and last 5 candle wicks."""
    if not candles:
        return {}

    window = candles[-20:]
    closes = [float(c[4]) for c in window]
    highs = [float(c[2]) for c in window]
    lows = [float(c[3]) for c in window]
    vols = [float(c[5]) for c in window]

    last_close = closes[-1]
    avg_vol = statistics.fmean(vols) if vols else 0.0
    volume_ratio = round(vols[-1] / avg_vol, 2) if avg_vol > 0 else 1.0

    swing_high_20 = max(highs)
    swing_low_20 = min(lows)
    dist_high_pct = (
        round((swing_high_20 - last_close) / last_close * 100.0, 2)
        if last_close > 0
        else 0.0
    )
    dist_low_pct = (
        round((last_close - swing_low_20) / last_close * 100.0, 2)
        if last_close > 0
        else 0.0
    )

    bb_position_pct: float | None = None
    if len(candles) >= 20:
        all_closes = [float(c[4]) for c in candles]
        bb_upper, _, bb_lower = bollinger_bands(all_closes, 20, 2.0)
        if bb_upper > bb_lower:
            raw_pos = (last_close - bb_lower) / (bb_upper - bb_lower) * 100.0
            bb_position_pct = round(max(0.0, min(100.0, raw_pos)), 1)

    last_5_candles: list[dict[str, Any]] = []
    for c in window[-5:]:
        o, h, lo, cl, vol = float(c[1]), float(c[2]), float(c[3]), float(c[4]), float(c[5])
        if cl > o:
            direction = "up"
        elif cl < o:
            direction = "down"
        else:
            direction = "flat"
        change_pct = round((cl - o) / o * 100.0, 2) if o > 0 else 0.0
        span = h - lo
        body_top = max(o, cl)
        body_bot = min(o, cl)
        upper_wick_pct = round((h - body_top) / span * 100.0, 1) if span > 0 else 0.0
        lower_wick_pct = round((body_bot - lo) / span * 100.0, 1) if span > 0 else 0.0
        vol_vs_avg = round(vol / avg_vol, 2) if avg_vol > 0 else 1.0
        last_5_candles.append(
            {
                "dir": direction,
                "change_pct": change_pct,
                "upper_wick_pct": upper_wick_pct,
                "lower_wick_pct": lower_wick_pct,
                "vol_vs_avg": vol_vs_avg,
            }
        )

    return {
        "volume_ratio": volume_ratio,
        "swing_high_20": swing_high_20,
        "dist_to_swing_high_pct": dist_high_pct,
        "swing_low_20": swing_low_20,
        "dist_to_swing_low_pct": dist_low_pct,
        "bb_position_pct": bb_position_pct,
        "last_5_candles": last_5_candles,
    }


def summarize_timeframe(
    symbol: str, timeframe: str, candles: list[list[float]]
) -> dict[str, Any] | None:
    """Summarize a secondary timeframe cleanly, returning None if insufficient candles."""
    if len(candles) < 35:
        return None
    ta = analyze_ohlcv(symbol, timeframe, candles)
    vs_ema50 = (
        round((ta.last_close - ta.ema_trend) / ta.ema_trend * 100.0, 2)
        if ta.ema_trend > 0
        else 0.0
    )
    return {
        "timeframe": timeframe,
        "bias": ta.trend_bias,
        "rsi_14": round(ta.rsi_14, 1),
        "ema_9_above_21": ta.ema_fast > ta.ema_slow,
        "price_vs_ema50_pct": vs_ema50,
        "last_close": ta.last_close,
    }
