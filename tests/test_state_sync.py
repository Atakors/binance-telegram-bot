"""Tests for SQLite snapshot and Cloudflare KV cloud state sync."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from bot.config import Settings
from bot.state_sync import (
    CloudStateSync,
    decode_snapshot,
    encode_snapshot,
    restore_db_from_cloud,
)
from bot.storage import BotStorage


def test_storage_snapshot_bytes_and_codec_roundtrip(tmp_path: Path) -> None:
    db_file = tmp_path / "src.db"
    store = BotStorage(str(db_file))
    try:
        assert store.total_changes == 0
        store.add_strategy(
            user_id=100,
            chat_id=100,
            strategy_type="ema_rsi",
            symbol="BTC/USDT",
            timeframe="1h",
            params={"usdt_amount": 50.0},
            auto_trade=False,
        )
        store.log_trade(100, "SOL/USDT", "buy", 1.5, 60.0, 90.0, "manual", "t1")
        assert store.total_changes > 0
        snap = store.snapshot_bytes()
    finally:
        store.close()

    encoded = encode_snapshot(snap)
    decoded = decode_snapshot(encoded)
    assert decoded == snap

    restored_file = tmp_path / "restored.db"
    restored_file.write_bytes(decoded)
    restored_store = BotStorage(str(restored_file))
    try:
        strats = restored_store.list_strategies(100)
        assert len(strats) == 1
        assert strats[0].symbol == "BTC/USDT"
        trades = restored_store.list_journal(100)
        assert len(trades) == 1
        assert trades[0].symbol == "SOL/USDT"
    finally:
        restored_store.close()


async def test_cloud_state_sync_and_restore_mock_transport(tmp_path: Path) -> None:
    remote_kv: dict[str, dict] = {}
    seen_auth: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization", ""))
        mode = request.url.params.get("mode", "testnet")
        if request.method == "PUT" and request.url.path == "/state":
            body = json.loads(request.content.decode("utf-8"))
            remote_kv[mode] = body
            return httpx.Response(200, json={"ok": True, "mode": mode})
        if request.method == "GET" and request.url.path == "/state":
            if mode not in remote_kv:
                return httpx.Response(200, json={"ok": True, "exists": False, "mode": mode})
            return httpx.Response(
                200, json={"ok": True, "exists": True, "mode": mode, **remote_kv[mode]}
            )
        return httpx.Response(404, json={"ok": False})

    db1 = tmp_path / "container1" / "bot.db"
    s1 = Settings(
        _env_file=None,
        DATABASE_PATH=str(db1),
        CF_ANALYZER_URL="https://example.workers.dev",
        CF_ANALYZER_TOKEN="sync-secret",
    )
    store1 = BotStorage(str(db1))
    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as async_client:
        sync = CloudStateSync(s1, store1, interval_seconds=5.0, client=async_client)
        # No writes yet -> skips upload
        assert await sync.sync_now() is False
        assert remote_kv == {}

        # Add strategy & chat history -> sync uploads snapshot
        store1.add_strategy(100, 100, "ea", "SOL/USDT", "1h", {"usdt_amount": 40.0}, False)
        store1.append_chat_message(100, "user", "hello")
        assert await sync.sync_now() is True
        assert "testnet" in remote_kv
        # Second call with no new writes is a no-op
        assert await sync.sync_now() is False
        await sync.stop_and_flush()
    store1.close()

    # Simulate fresh Render container with empty disk -> restores exact DB
    db2 = tmp_path / "container2" / "bot.db"
    s2 = Settings(
        _env_file=None,
        DATABASE_PATH=str(db2),
        CF_ANALYZER_URL="https://example.workers.dev",
        CF_ANALYZER_TOKEN="sync-secret",
    )
    with httpx.Client(transport=transport) as sync_client:
        assert restore_db_from_cloud(s2, client=sync_client) is True
        # Calling again when local DB already exists skips overwriting it
        assert restore_db_from_cloud(s2, client=sync_client) is False

    store2 = BotStorage(str(db2))
    try:
        assert len(store2.list_strategies(100)) == 1
        assert store2.list_strategies(100)[0].symbol == "SOL/USDT"
        assert store2.get_chat_history(100)[0]["content"] == "hello"
    finally:
        store2.close()

    assert all(auth == "Bearer sync-secret" for auth in seen_auth)


async def test_heartbeat_writes_ignored_and_quota_backoff_honored(tmp_path: Path) -> None:
    db_file = tmp_path / "sync_guard.db"
    store = BotStorage(str(db_file))
    settings = Settings(
        _env_file=None,
        DATABASE_PATH=str(db_file),
        CF_ANALYZER_URL="https://example.workers.dev",
        CF_ANALYZER_TOKEN="sync-secret",
    )

    strat = store.add_strategy(
        user_id=100,
        chat_id=100,
        strategy_type="ema_rsi",
        symbol="BTC/USDT",
        timeframe="1h",
        params={"usdt_amount": 50.0},
        auto_trade=False,
    )
    baseline_durable = store.durable_changes

    # 1. Heartbeat-only last_checked_ts / identical params updates do not bump durable_changes
    store.update_strategy_state(strat.id, last_checked_ts=123456.0)
    store.update_strategy_state(
        strat.id, last_checked_ts=123471.0, params={"usdt_amount": 50.0}
    )
    assert store.durable_changes == baseline_durable

    put_calls: list[str] = []
    next_status = {"code": 200}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "PUT" and request.url.path == "/state":
            put_calls.append(request.url.params.get("mode", "testnet"))
            if next_status["code"] == 429:
                return httpx.Response(
                    429,
                    headers={"Retry-After": "1200"},
                    json={"ok": False, "error": "KV daily write limit exceeded", "retry_after_seconds": 1200},
                )
            return httpx.Response(200, json={"ok": True, "mode": "testnet"})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as async_client:
        sync = CloudStateSync(
            settings,
            store,
            interval_seconds=60.0,
            min_upload_interval_seconds=180.0,
            client=async_client,
        )
        # Trigger a durable write after CloudStateSync initialized -> first real sync succeeds
        store.append_chat_message(100, "user", "hi")
        assert await sync.sync_now() is True
        assert len(put_calls) == 1

        # Heartbeat write alone does NOT trigger sync
        store.update_strategy_state(strat.id, last_checked_ts=123486.0)
        assert await sync.sync_now(force=False) is False
        assert len(put_calls) == 1

        # Meaningful signal change bumps durable_changes, but min_upload_interval throttles routine PUT
        store.update_strategy_state(strat.id, last_signal="bullish", last_checked_ts=123501.0)
        assert store.durable_changes > baseline_durable
        assert await sync.sync_now(force=False) is False
        assert len(put_calls) == 1

        # Force upload when hitting 429 sets backoff and suppresses further non-forced calls
        next_status["code"] = 429
        assert await sync.sync_now(force=True) is False
        assert len(put_calls) == 2
        assert sync._backoff_until > 0.0

        # Subsequent non-forced call respects backoff and does NOT hit transport
        assert await sync.sync_now(force=False) is False
        assert len(put_calls) == 2

    store.close()
