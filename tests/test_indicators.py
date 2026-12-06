"""Tests for pure-Python technical indicators in bot.indicators."""

import pytest

from bot.indicators import (
    analyze_ohlcv,
    atr,
    bollinger_bands,
    compute_market_structure,
    ema,
    higher_and_lower_timeframes,
    macd,
    rsi,
    sma,
    summarize_timeframe,
)


def test_sma_and_ema() -> None:
    vals = [10.0, 11.0, 12.0, 13.0, 14.0]
    assert sma(vals, 3) == [11.0, 12.0, 13.0]

    e = ema(vals, 3)
    assert e[0] == pytest.approx(11.0)
    # k = 2 / 4 = 0.5 -> next = 13*0.5 + 11*0.5 = 12.0, next = 14*0.5 + 12*0.5 = 13.0
    assert e[1] == pytest.approx(12.0)
    assert e[2] == pytest.approx(13.0)


def test_rsi_uptrend_and_downtrend() -> None:
    up = [float(i) for i in range(1, 30)]
    down = [float(100 - i) for i in range(30)]
    flat = [50.0] * 25

    assert rsi(up, 14)[-1] == pytest.approx(100.0)
    assert rsi(down, 14)[-1] == pytest.approx(0.0)
    assert rsi(flat, 14)[-1] == pytest.approx(50.0)


def test_macd_bollinger_atr_and_analyze() -> None:
    candles: list[list[float]] = []
    for i in range(60):
        close = 100.0 + i * 1.5
        candles.append([i * 60000.0, close - 0.5, close + 1.0, close - 1.0, close, 100.0])

    m_line, s_line, hist = macd([c[4] for c in candles])
    assert len(m_line) == len(s_line) == len(hist)
    assert m_line[-1] > 0

    upper, mid, lower = bollinger_bands([c[4] for c in candles], 20, 2.0)
    assert upper > mid > lower

    atr_val = atr(
        [c[2] for c in candles], [c[3] for c in candles], [c[4] for c in candles], 14
    )
    assert atr_val == pytest.approx(2.5)

    # Oscillating uptrend ending on an up-tick so RSI < 70 and MACD hist > 0
    bullish_candles: list[list[float]] = []
    p = 100.0
    for i in range(61):
        p += 2.0 if i % 2 == 0 else -1.0
        bullish_candles.append([i * 60000.0, p - 0.5, p + 1.0, p - 1.0, p, 100.0])

    ta = analyze_ohlcv("BTC/USDT", "1h", bullish_candles)
    assert ta.trend_bias == "BULLISH"
    assert ta.ema_fast > ta.ema_slow > ta.ema_trend

    # 40 candles (<50) should still succeed with adaptive trend EMA
    ta_short = analyze_ohlcv("BTC/USDT", "1d", bullish_candles[:40])
    assert ta_short.last_close > 0

    with pytest.raises(ValueError, match="at least 35 candles"):
        analyze_ohlcv("BTC/USDT", "1h", candles[:20])


def test_market_structure_and_multi_timeframe() -> None:
    assert higher_and_lower_timeframes("1h") == ("15m", "4h")
    assert higher_and_lower_timeframes("1d") == ("4h", "1w")

    candles = [
        [i * 3600000.0, 100.0 + i, 102.0 + i, 99.0 + i, 101.0 + i, 50.0]
        for i in range(40)
    ]
    # Last candle has 2x volume spike
    candles[-1][5] = 100.0
    struct = compute_market_structure(candles)
    assert struct["volume_ratio"] > 1.8
    assert struct["swing_high_20"] >= candles[-1][2]
    assert struct["swing_low_20"] <= candles[-1][3]
    assert struct["bb_position_pct"] is not None
    assert len(struct["last_5_candles"]) == 5

    tf_sum = summarize_timeframe("BTC/USDT", "4h", candles)
    assert tf_sum is not None
    assert tf_sum["timeframe"] == "4h"
    assert summarize_timeframe("BTC/USDT", "1w", candles[:10]) is None
