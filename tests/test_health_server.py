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
