"""Telegram Mini App live candlestick chart HTML & Binance public market API helpers."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

CHART_TIMEFRAMES = ("1m", "5m", "15m", "1h", "4h", "1d")
_SYMBOL_RE = re.compile(r"^[A-Z0-9]{4,20}$")


def sanitize_chart_symbol(raw: str, default: str = "BTCUSDT") -> str:
    """Validate and normalize a compact Binance trading pair symbol (e.g. BTCUSDT)."""
    cleaned = raw.replace("/", "").strip().upper()
    if _SYMBOL_RE.match(cleaned):
        return cleaned
    return default


def sanitize_chart_timeframe(raw: str, default: str = "15m") -> str:
    """Validate and normalize a chart candle interval."""
    cleaned = raw.strip().lower()
    if cleaned in CHART_TIMEFRAMES:
        return cleaned
    return default


async def fetch_public_chart_payload(
    symbol: str, interval: str = "15m", limit: int = 120
) -> dict[str, Any]:
    """Fetch public klines and 24h ticker statistics for the Mini App chart."""
    norm_symbol = symbol.replace("/", "").strip().upper()
    if not _SYMBOL_RE.match(norm_symbol):
        raise ValueError(f"Invalid chart symbol: {symbol!r}")

    norm_interval = interval.strip().lower()
    if norm_interval not in CHART_TIMEFRAMES:
        raise ValueError(
            f"Unsupported chart timeframe: {interval!r}. Use {', '.join(CHART_TIMEFRAMES)}"
        )

    clamped_limit = max(10, min(300, int(limit)))

    async with httpx.AsyncClient(timeout=10.0) as client:
        kline_resp, ticker_resp = await client.get(
            "https://data-api.binance.vision/api/v3/klines",
            params={"symbol": norm_symbol, "interval": norm_interval, "limit": clamped_limit},
        ), await client.get(
            "https://data-api.binance.vision/api/v3/ticker/24hr",
            params={"symbol": norm_symbol},
        )
        kline_resp.raise_for_status()
        ticker_resp.raise_for_status()
        raw_klines = kline_resp.json()
        raw_ticker = ticker_resp.json()

    candles = [
        {
            "time": int(k[0] // 1000),
            "open": float(k[1]),
            "high": float(k[2]),
            "low": float(k[3]),
            "close": float(k[4]),
            "volume": float(k[5]),
        }
        for k in (raw_klines if isinstance(raw_klines, list) else [])
    ]

    last_price = float(raw_ticker.get("lastPrice") or (candles[-1]["close"] if candles else 0.0))
    open_price = float(raw_ticker.get("openPrice") or (candles[0]["open"] if candles else 0.0))
    pct_change = float(raw_ticker.get("priceChangePercent") or 0.0)
    high_price = float(raw_ticker.get("highPrice") or 0.0)
    low_price = float(raw_ticker.get("lowPrice") or 0.0)

    return {
        "symbol": norm_symbol,
        "interval": norm_interval,
        "openPrice": open_price,
        "lastPrice": last_price,
        "priceChangePercent": pct_change,
        "highPrice": high_price,
        "lowPrice": low_price,
        "candles": candles,
    }


def render_live_chart_html(
    default_symbol: str = "BTCUSDT",
    default_tf: str = "15m",
    coins: list[str] | None = None,
    mode_label: str = "TESTNET",
) -> str:
    """Render the self-contained mobile-first Telegram Mini App live chart page."""
    sym = sanitize_chart_symbol(default_symbol, default="BTCUSDT")
    tf = sanitize_chart_timeframe(default_tf, default="15m")

    coin_list: list[str] = []
    for raw in coins or ["BTCUSDT", "ETHUSDT", "SOLUSDT"]:
        cleaned = sanitize_chart_symbol(raw, default="")
        if cleaned and cleaned not in coin_list:
            coin_list.append(cleaned)
    if sym not in coin_list:
        coin_list.insert(0, sym)

    init_config = json.dumps(
        {
            "defaultSymbol": sym,
            "defaultTf": tf,
            "coins": coin_list[:8],
            "timeframes": list(CHART_TIMEFRAMES),
            "modeLabel": mode_label,
        }
    ).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
  <title>Live Chart • {sym}</title>
  <script src="https://telegram.org/js/telegram-web-app.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
  <style>
    :root {{
      --bg: #0b0f17;
      --panel: #131a26;
      --border: #1e293b;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --green: #22c55e;
      --red: #ef4444;
      --accent: #38bdf8;
      --amber: #f59e0b;
    }}
    * {{ box-sizing: border-box; -webkit-tap-highlight-color: transparent; }}
    html, body {{
      margin: 0;
      padding: 0;
      width: 100%;
      height: 100%;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      overflow: hidden;
    }}
    .app {{
      display: flex;
      flex-direction: column;
      height: 100vh;
      width: 100vw;
      padding: 10px 12px;
      gap: 8px;
    }}
    .topbar {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      flex-wrap: wrap;
    }}
    .coins {{
      display: flex;
      gap: 6px;
      overflow-x: auto;
      scrollbar-width: none;
    }}
    .coins::-webkit-scrollbar {{ display: none; }}
    .pill {{
      border: 1px solid var(--border);
      background: var(--panel);
      color: var(--muted);
      border-radius: 999px;
      padding: 5px 11px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      white-space: nowrap;
    }}
    .pill.active {{
      background: rgba(56, 189, 248, 0.16);
      border-color: var(--accent);
      color: #ffffff;
    }}
    .status-group {{
      display: flex;
      align-items: center;
      gap: 6px;
      font-size: 11px;
      font-weight: 700;
    }}
    .live-badge {{
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 3px 8px;
      border-radius: 999px;
      background: rgba(34, 197, 94, 0.14);
      color: var(--green);
      border: 1px solid rgba(34, 197, 94, 0.35);
    }}
    .live-badge.polling {{
      background: rgba(245, 158, 11, 0.14);
      color: var(--amber);
      border-color: rgba(245, 158, 11, 0.35);
    }}
    .dot {{
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: currentColor;
      animation: pulse 1.4s infinite;
    }}
    @keyframes pulse {{
      0%, 100% {{ opacity: 1; transform: scale(1); }}
      50% {{ opacity: 0.45; transform: scale(0.8); }}
    }}
    .mode-badge {{
      padding: 3px 8px;
      border-radius: 999px;
      background: var(--panel);
      border: 1px solid var(--border);
      color: var(--muted);
    }}
    .price-strip {{
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 6px;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 8px 10px;
    }}
    .stat-label {{
      font-size: 10px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }}
    .stat-val {{
      font-size: 13px;
      font-weight: 700;
      margin-top: 2px;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}
    .pos {{ color: var(--green); }}
    .neg {{ color: var(--red); }}
    .tf-row {{
      display: flex;
      gap: 6px;
      align-items: center;
      justify-content: space-between;
    }}
    .tfs {{
      display: flex;
      gap: 6px;
      overflow-x: auto;
    }}
    .chart-wrap {{
      position: relative;
      flex: 1;
      min-height: 240px;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
    }}
    #chart {{
      width: 100%;
      height: 100%;
    }}
    .chart-msg {{
      position: absolute;
      inset: 0;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 13px;
      color: var(--muted);
      pointer-events: none;
    }}
  </style>
</head>
<body>
  <div class="app">
    <div class="topbar">
      <div class="coins" id="coinBar"></div>
      <div class="status-group">
        <span class="live-badge" id="liveBadge"><span class="dot"></span><span id="liveText">LIVE</span></span>
        <span class="mode-badge" id="modeBadge">TESTNET</span>
      </div>
    </div>

    <div class="price-strip">
      <div><div class="stat-label">Open</div><div class="stat-val" id="valOpen">—</div></div>
      <div><div class="stat-label">Actual</div><div class="stat-val" id="valActual">—</div></div>
      <div><div class="stat-label">24h %</div><div class="stat-val" id="valPct">—</div></div>
      <div><div class="stat-label">24h High</div><div class="stat-val" id="valHigh">—</div></div>
      <div><div class="stat-label">24h Low</div><div class="stat-val" id="valLow">—</div></div>
    </div>

    <div class="tf-row">
      <div class="tfs" id="tfBar"></div>
    </div>

    <div class="chart-wrap">
      <div id="chart"></div>
      <div class="chart-msg" id="chartMsg">Loading live market data…</div>
    </div>
  </div>

  <script>
    const CONFIG = {init_config};
    if (window.Telegram && window.Telegram.WebApp) {{
      window.Telegram.WebApp.ready();
      window.Telegram.WebApp.expand();
    }}

    let activeSymbol = CONFIG.defaultSymbol;
    let activeTf = CONFIG.defaultTf;
    let ws = null;
    let pollTimer = null;
    let openLine = null;
    let currentOpenPrice = null;

    const coinBar = document.getElementById("coinBar");
    const tfBar = document.getElementById("tfBar");
    const modeBadge = document.getElementById("modeBadge");
    const liveBadge = document.getElementById("liveBadge");
    const liveText = document.getElementById("liveText");
    const chartMsg = document.getElementById("chartMsg");
    const valOpen = document.getElementById("valOpen");
    const valActual = document.getElementById("valActual");
    const valPct = document.getElementById("valPct");
    const valHigh = document.getElementById("valHigh");
    const valLow = document.getElementById("valLow");

    modeBadge.textContent = CONFIG.modeLabel || "TESTNET";

    const chartEl = document.getElementById("chart");
    const chart = LightweightCharts.createChart(chartEl, {{
      layout: {{
        background: {{ color: "#131a26" }},
        textColor: "#cbd5e1",
      }},
      grid: {{
        vertLines: {{ color: "rgba(148, 163, 184, 0.08)" }},
        horzLines: {{ color: "rgba(148, 163, 184, 0.08)" }},
      }},
      rightPriceScale: {{
        borderColor: "#1e293b",
      }},
      timeScale: {{
        borderColor: "#1e293b",
        timeVisible: true,
        secondsVisible: false,
      }},
      crosshair: {{
        mode: LightweightCharts.CrosshairMode.Normal,
      }},
    }});

    const candleSeries = chart.addCandlestickSeries({{
      upColor: "#22c55e",
      downColor: "#ef4444",
      borderUpColor: "#22c55e",
      borderDownColor: "#ef4444",
      wickUpColor: "#22c55e",
      wickDownColor: "#ef4444",
    }});

    const volumeSeries = chart.addHistogramSeries({{
      priceFormat: {{ type: "volume" }},
      priceScaleId: "",
      color: "rgba(56, 189, 248, 0.28)",
    }});
    volumeSeries.priceScale().applyOptions({{
      scaleMargins: {{ top: 0.78, bottom: 0 }},
    }});

    function fmtPrice(v) {{
      if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
      const n = Number(v);
      const abs = Math.abs(n);
      if (abs >= 1000) return "$" + n.toLocaleString(undefined, {{ maximumFractionDigits: 2 }});
      if (abs >= 1) return "$" + n.toLocaleString(undefined, {{ maximumFractionDigits: 4 }});
      return "$" + n.toLocaleString(undefined, {{ maximumFractionDigits: 6 }});
    }}

    function updateOpenLine(price) {{
      if (!price || Number.isNaN(Number(price))) return;
      if (openLine) {{
        candleSeries.removePriceLine(openLine);
      }}
      openLine = candleSeries.createPriceLine({{
        price: Number(price),
        color: "#f59e0b",
        lineWidth: 1,
        lineStyle: LightweightCharts.LineStyle.Dashed,
        axisLabelVisible: true,
        title: "Open",
      }});
    }}

    function updateStats(openPrice, actualPrice, pct, highPrice, lowPrice) {{
      if (openPrice) {{
        currentOpenPrice = Number(openPrice);
        valOpen.textContent = fmtPrice(currentOpenPrice);
      }}
      if (actualPrice !== null && actualPrice !== undefined) {{
        const p = Number(actualPrice);
        valActual.textContent = fmtPrice(p);
        if (currentOpenPrice && currentOpenPrice > 0) {{
          const derivedPct = pct !== null && pct !== undefined
            ? Number(pct)
            : ((p - currentOpenPrice) / currentOpenPrice) * 100;
          valPct.textContent = (derivedPct >= 0 ? "+" : "") + derivedPct.toFixed(2) + "%";
          valPct.className = "stat-val " + (derivedPct >= 0 ? "pos" : "neg");
          valActual.className = "stat-val " + (p >= currentOpenPrice ? "pos" : "neg");
        }}
      }}
      if (highPrice) valHigh.textContent = fmtPrice(highPrice);
      if (lowPrice) valLow.textContent = fmtPrice(lowPrice);
    }}

    function setLiveMode(isWs) {{
      if (isWs) {{
        liveBadge.className = "live-badge";
        liveText.textContent = "LIVE";
      }} else {{
        liveBadge.className = "live-badge polling";
        liveText.textContent = "POLLING";
      }}
    }}

    function renderSelectors() {{
      coinBar.innerHTML = "";
      CONFIG.coins.forEach((sym) => {{
        const btn = document.createElement("button");
        btn.className = "pill" + (sym === activeSymbol ? " active" : "");
        btn.textContent = sym.replace("USDT", "");
        btn.onclick = () => {{
          if (sym !== activeSymbol) {{
            activeSymbol = sym;
            loadChart();
          }}
        }};
        coinBar.appendChild(btn);
      }});

      tfBar.innerHTML = "";
      CONFIG.timeframes.forEach((tf) => {{
        const btn = document.createElement("button");
        btn.className = "pill" + (tf === activeTf ? " active" : "");
        btn.textContent = tf;
        btn.onclick = () => {{
          if (tf !== activeTf) {{
            activeTf = tf;
            loadChart();
          }}
        }};
        tfBar.appendChild(btn);
      }});
    }}

    async function fetchInitialData() {{
      try {{
        const [kResp, tResp] = await Promise.all([
          fetch(`https://data-api.binance.vision/api/v3/klines?symbol=${{activeSymbol}}&interval=${{activeTf}}&limit=120`),
          fetch(`https://data-api.binance.vision/api/v3/ticker/24hr?symbol=${{activeSymbol}}`),
        ]);
        if (!kResp.ok || !tResp.ok) throw new Error("Direct Binance fetch failed");
        const kRaw = await kResp.json();
        const tRaw = await tResp.json();
        return {{
          openPrice: Number(tRaw.openPrice),
          lastPrice: Number(tRaw.lastPrice),
          priceChangePercent: Number(tRaw.priceChangePercent),
          highPrice: Number(tRaw.highPrice),
          lowPrice: Number(tRaw.lowPrice),
          candles: kRaw.map((k) => ({{
            time: Math.floor(Number(k[0]) / 1000),
            open: Number(k[1]),
            high: Number(k[2]),
            low: Number(k[3]),
            close: Number(k[4]),
            volume: Number(k[5]),
          }})),
        }};
      }} catch (_err) {{
        const resp = await fetch(`/api/chart?symbol=${{encodeURIComponent(activeSymbol)}}&interval=${{encodeURIComponent(activeTf)}}&limit=120`);
        if (!resp.ok) throw new Error("Fallback /api/chart failed");
        return await resp.json();
      }}
    }}

    function stopStreams() {{
      if (ws) {{
        ws.onclose = null;
        ws.onerror = null;
        ws.close();
        ws = null;
      }}
      if (pollTimer) {{
        clearInterval(pollTimer);
        pollTimer = null;
      }}
    }}

    function startPollingFallback(symSnapshot, tfSnapshot) {{
      if (pollTimer) clearInterval(pollTimer);
      setLiveMode(false);
      pollTimer = setInterval(async () => {{
        if (symSnapshot !== activeSymbol || tfSnapshot !== activeTf) return;
        try {{
          const data = await fetchInitialData();
          if (data.candles && data.candles.length) {{
            const last = data.candles[data.candles.length - 1];
            candleSeries.update(last);
            volumeSeries.update({{
              time: last.time,
              value: last.volume,
              color: last.close >= last.open ? "rgba(34, 197, 94, 0.35)" : "rgba(239, 68, 68, 0.35)",
            }});
          }}
          updateStats(data.openPrice, data.lastPrice, data.priceChangePercent, data.highPrice, data.lowPrice);
        }} catch (_e) {{}}
      }}, 3000);
    }}

    function connectWebSocket(symSnapshot, tfSnapshot) {{
      const streamName = `${{symSnapshot.toLowerCase()}}@kline_${{tfSnapshot}}`;
      try {{
        ws = new WebSocket(`wss://data-stream.binance.vision/ws/${{streamName}}`);
      }} catch (_e) {{
        startPollingFallback(symSnapshot, tfSnapshot);
        return;
      }}
      ws.onopen = () => setLiveMode(true);
      ws.onmessage = (evt) => {{
        if (symSnapshot !== activeSymbol || tfSnapshot !== activeTf) return;
        try {{
          const msg = JSON.parse(evt.data);
          const k = msg.k;
          if (!k) return;
          const bar = {{
            time: Math.floor(Number(k.t) / 1000),
            open: Number(k.o),
            high: Number(k.h),
            low: Number(k.l),
            close: Number(k.c),
          }};
          candleSeries.update(bar);
          volumeSeries.update({{
            time: bar.time,
            value: Number(k.v),
            color: bar.close >= bar.open ? "rgba(34, 197, 94, 0.35)" : "rgba(239, 68, 68, 0.35)",
          }});
          updateStats(null, bar.close, null, null, null);
        }} catch (_e) {{}}
      }};
      ws.onerror = () => {{
        if (symSnapshot === activeSymbol && tfSnapshot === activeTf) {{
          startPollingFallback(symSnapshot, tfSnapshot);
        }}
      }};
      ws.onclose = () => {{
        if (symSnapshot === activeSymbol && tfSnapshot === activeTf && !pollTimer) {{
          startPollingFallback(symSnapshot, tfSnapshot);
        }}
      }};
    }}

    async function loadChart() {{
      stopStreams();
      renderSelectors();
      document.title = `Live Chart • ${{activeSymbol}}`;
      chartMsg.textContent = `Loading ${{activeSymbol}} (${{activeTf}})…`;
      chartMsg.style.display = "flex";

      const symSnapshot = activeSymbol;
      const tfSnapshot = activeTf;
      try {{
        const data = await fetchInitialData();
        if (symSnapshot !== activeSymbol || tfSnapshot !== activeTf) return;
        const candles = data.candles || [];
        candleSeries.setData(candles.map((c) => ({{
          time: c.time,
          open: c.open,
          high: c.high,
          low: c.low,
          close: c.close,
        }})));
        volumeSeries.setData(candles.map((c) => ({{
          time: c.time,
          value: c.volume,
          color: c.close >= c.open ? "rgba(34, 197, 94, 0.35)" : "rgba(239, 68, 68, 0.35)",
        }})));
        updateStats(data.openPrice, data.lastPrice, data.priceChangePercent, data.highPrice, data.lowPrice);
        updateOpenLine(data.openPrice);
        chart.timeScale().fitContent();
        chartMsg.style.display = "none";
        connectWebSocket(symSnapshot, tfSnapshot);
      }} catch (_err) {{
        chartMsg.textContent = "Could not load market data. Tap a timeframe to retry.";
      }}
    }}

    window.addEventListener("resize", () => {{
      chart.applyOptions({{ width: chartEl.clientWidth, height: chartEl.clientHeight }});
    }});

    loadChart();
  </script>
</body>
</html>
"""
