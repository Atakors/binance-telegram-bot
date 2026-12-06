"""Tests for the built-in Render HTTP healthcheck server."""

from __future__ import annotations

import httpx

from bot.config import Settings
from bot.main import start_health_server


async def test_health_server_returns_200() -> None:
    settings = Settings(_env_file=None, BINANCE_MODE="testnet")
    server = await start_health_server(0, settings, host="127.0.0.1")
    try:
        port = server.sockets[0].getsockname()[1]
        async with httpx.AsyncClient(trust_env=False) as client:
            resp = await client.get(f"http://127.0.0.1:{port}/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body == {
            "ok": True,
            "service": "binance-telegram-bot",
            "mode": "testnet",
        }
    finally:
        server.close()
        await server.wait_closed()


async def test_health_server_serves_live_chart_and_api_validation(monkeypatch) -> None:
    settings = Settings(_env_file=None, BINANCE_MODE="testnet")
    server = await start_health_server(0, settings, host="127.0.0.1")
    try:
        port = server.sockets[0].getsockname()[1]

        async def _fake_payload(symbol: str, interval: str = "15m", limit: int = 120):
            return {
                "symbol": symbol,
                "interval": interval,
                "openPrice": 60000.0,
                "lastPrice": 61250.0,
                "priceChangePercent": 2.08,
                "highPrice": 61500.0,
                "lowPrice": 59800.0,
                "candles": [
                    {
                        "time": 1700000000,
                        "open": 60000.0,
                        "high": 61500.0,
                        "low": 59800.0,
                        "close": 61250.0,
                        "volume": 42.0,
                    }
                ],
            }

        import bot.main as main_mod

        monkeypatch.setattr(main_mod, "fetch_public_chart_payload", _fake_payload)

        async with httpx.AsyncClient(trust_env=False) as client:
            chart_resp = await client.get(
                f"http://127.0.0.1:{port}/chart?symbol=ETHUSDT&tf=1h&coins=BTCUSDT,ETHUSDT"
            )
            assert chart_resp.status_code == 200
            assert "text/html" in chart_resp.headers["content-type"]
            assert "lightweight-charts" in chart_resp.text
            assert "ETHUSDT" in chart_resp.text

            api_resp = await client.get(
                f"http://127.0.0.1:{port}/api/chart?symbol=ETHUSDT&interval=1h&limit=50"
            )
            assert api_resp.status_code == 200
            assert api_resp.json()["symbol"] == "ETHUSDT"
            assert api_resp.json()["lastPrice"] == 61250.0

            bad_resp = await client.get(
                f"http://127.0.0.1:{port}/api/chart?symbol=BAD!&interval=1h"
            )
            assert bad_resp.status_code == 400

            missing_resp = await client.get(f"http://127.0.0.1:{port}/unknown")
            assert missing_resp.status_code == 404
    finally:
        server.close()
        await server.wait_closed()
