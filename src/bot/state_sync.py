"""Automatic SQLite state backup & restore via the Cloudflare Worker /state KV endpoint."""

from __future__ import annotations

import asyncio
import base64
import gzip
import hashlib
import logging
import os
import time
from pathlib import Path
from typing import Any

import httpx

from bot.config import Settings
from bot.storage import BotStorage

logger = logging.getLogger(__name__)

SQLITE_HEADER = b"SQLite format 3\x00"
STATE_FORMAT = "sqlite3+gzip+b64"


def _auth_headers(settings: Settings) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    token = settings.cf_analyzer_token.strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def encode_snapshot(raw_db: bytes) -> dict[str, Any]:
    """Validate, gzip-compress, and base64-encode a SQLite database snapshot."""
    if not raw_db.startswith(SQLITE_HEADER):
        raise ValueError("Invalid SQLite database header.")
    sha256 = hashlib.sha256(raw_db).hexdigest()
    compressed = gzip.compress(raw_db, compresslevel=6)
    data_b64 = base64.b64encode(compressed).decode("ascii")
    return {
        "format": STATE_FORMAT,
        "data_b64": data_b64,
        "sha256": sha256,
        "size_bytes": len(raw_db),
    }


def decode_snapshot(payload: dict[str, Any]) -> bytes:
    """Decode and verify a gzip+base64 SQLite snapshot payload from the Worker."""
    data_b64 = payload.get("data_b64")
    if not isinstance(data_b64, str) or not data_b64:
        raise ValueError("Missing data_b64 in cloud state payload.")
    try:
        compressed = base64.b64decode(data_b64.encode("ascii"), validate=True)
        raw_db = gzip.decompress(compressed)
    except Exception as exc:
        raise ValueError(f"Failed to decode cloud state snapshot: {exc}") from exc

    expected_sha = str(payload.get("sha256") or "").strip().lower()
    if expected_sha:
        actual_sha = hashlib.sha256(raw_db).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(
                f"Cloud state checksum mismatch (expected {expected_sha}, got {actual_sha})."
            )
    if not raw_db.startswith(SQLITE_HEADER):
        raise ValueError("Decoded cloud state is not a valid SQLite database.")
    return raw_db


def restore_db_from_cloud(
    settings: Settings, client: httpx.Client | None = None
) -> bool:
    """Restore bot.db from Cloudflare KV when running on a fresh container disk."""
    base = settings.cf_analyzer_url.strip().rstrip("/")
    if not base or settings.database_path == ":memory:":
        return False

    db_path = Path(settings.database_path)
    if db_path.exists() and db_path.stat().st_size > 0:
        logger.info(
            "Local database already exists (%s, %d bytes); skipping cloud restore.",
            db_path,
            db_path.stat().st_size,
        )
        return False

    owns_client = client is None
    http = client or httpx.Client(timeout=15.0)
    try:
        resp = http.get(
            f"{base}/state",
            params={"mode": settings.binance_mode},
            headers=_auth_headers(settings),
        )
        if resp.status_code != 200:
            logger.warning(
                "Cloud state restore returned HTTP %s; starting fresh.",
                resp.status_code,
            )
            return False
        body = resp.json()
        if not body.get("ok") or not body.get("exists"):
            logger.info("No remote state backup found for mode=%s; starting fresh.", settings.binance_mode)
            return False

        raw_db = decode_snapshot(body)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{db_path}{suffix}")
            if sidecar.exists():
                sidecar.unlink()

        tmp_path = db_path.with_suffix(".db.tmp")
        tmp_path.write_bytes(raw_db)
        os.replace(tmp_path, db_path)
        logger.info(
            "Restored SQLite database from Cloudflare KV (%s, %d bytes, mode=%s).",
            db_path,
            len(raw_db),
            settings.binance_mode,
        )
        return True
    except (httpx.HTTPError, ValueError, OSError) as exc:
        logger.warning("Could not restore state from Cloudflare KV: %s", exc)
        return False
    finally:
        if owns_client:
            http.close()


class CloudStateSync:
    """Periodically backs up SQLite database snapshots to Cloudflare KV on write activity."""

    def __init__(
        self,
        settings: Settings,
        storage: BotStorage,
        interval_seconds: float = 60.0,
        min_upload_interval_seconds: float = 180.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        self._storage = storage
        self._interval = max(1.0, float(interval_seconds))
        self._min_upload_interval = max(0.0, float(min_upload_interval_seconds))
        self._client = client
        self._owns_client = client is None
        self._last_synced_changes: int = storage.durable_changes
        self._last_sha256: str = ""
        self._last_upload_monotonic: float = 0.0
        self._backoff_until: float = 0.0
        self._consecutive_failures: int = 0
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

    @property
    def is_enabled(self) -> bool:
        return bool(
            self._settings.has_ai_analyzer
            and self._settings.database_path != ":memory:"
        )

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=15.0)
        return self._client

    def _schedule_backoff(self) -> float:
        """Compute and record exponential backoff duration (60s..1800s)."""
        self._consecutive_failures += 1
        delay = min(1800.0, 60.0 * (2 ** min(self._consecutive_failures - 1, 5)))
        self._backoff_until = time.monotonic() + delay
        return delay

    @staticmethod
    def _parse_retry_after(resp: httpx.Response, default_seconds: float = 1800.0) -> float:
        raw_hdr = (resp.headers.get("retry-after") or "").strip()
        if raw_hdr:
            try:
                return max(1.0, float(raw_hdr))
            except ValueError:
                pass
        try:
            data = resp.json()
            if isinstance(data, dict) and data.get("retry_after_seconds") is not None:
                return max(1.0, float(data["retry_after_seconds"]))
        except Exception:
            pass
        return default_seconds

    async def sync_now(self, force: bool = False) -> bool:
        """Upload a fresh SQLite snapshot if durable changes occurred (or force=True)."""
        if not self.is_enabled:
            return False

        current_changes = self._storage.durable_changes
        now = time.monotonic()
        if not force:
            if current_changes == self._last_synced_changes or current_changes == 0:
                return False
            if now < self._backoff_until:
                return False
            if (
                self._last_upload_monotonic > 0.0
                and (now - self._last_upload_monotonic) < self._min_upload_interval
            ):
                return False

        try:
            raw_db = self._storage.snapshot_bytes()
            payload = encode_snapshot(raw_db)
        except Exception as exc:
            logger.warning("Failed to create SQLite snapshot for cloud sync: %s", exc)
            return False

        if not force and payload["sha256"] == self._last_sha256:
            self._last_synced_changes = current_changes
            return False

        base = self._settings.cf_analyzer_url.strip().rstrip("/")
        client = self._get_client()
        try:
            resp = await client.put(
                f"{base}/state",
                params={"mode": self._settings.binance_mode},
                headers=_auth_headers(self._settings),
                json=payload,
            )
            if resp.status_code == 429 or (
                resp.status_code != 200
                and any(tok in resp.text.lower() for tok in ("limit exceeded", "quota"))
            ):
                retry_after = self._parse_retry_after(resp, default_seconds=1800.0)
                self._consecutive_failures += 1
                self._backoff_until = time.monotonic() + retry_after
                logger.warning(
                    "Cloud state backup paused for %ds (Cloudflare KV daily write quota reached; resets at 00:00 UTC). Local SQLite continues normally.",
                    int(round(retry_after)),
                )
                return False

            if resp.status_code != 200:
                delay = self._schedule_backoff()
                raw_snippet = resp.text.strip()
                lowered = raw_snippet.lower()
                snippet = (
                    "HTML error page"
                    if lowered.startswith("<!doctype") or lowered.startswith("<html")
                    else raw_snippet[:200]
                )
                logger.warning(
                    "Cloud state backup failed with HTTP %s: %s (retrying in %ds)",
                    resp.status_code,
                    snippet,
                    int(round(delay)),
                )
                return False

            body = resp.json()
            if not body.get("ok"):
                delay = self._schedule_backoff()
                logger.warning(
                    "Cloud state backup rejected: %s (retrying in %ds)",
                    body,
                    int(round(delay)),
                )
                return False

            self._consecutive_failures = 0
            self._backoff_until = 0.0
            self._last_upload_monotonic = time.monotonic()
            self._last_synced_changes = current_changes
            self._last_sha256 = str(payload["sha256"])
            logger.debug(
                "Synced SQLite state to Cloudflare KV (%d bytes, mode=%s).",
                payload["size_bytes"],
                self._settings.binance_mode,
            )
            return True
        except (httpx.HTTPError, ValueError) as exc:
            delay = self._schedule_backoff()
            logger.warning(
                "Cloud state backup error (retrying in %ds): %s",
                int(round(delay)),
                exc,
            )
            return False

    def start(self) -> None:
        """Start the background state-sync loop."""
        if not self.is_enabled or (self._task is not None and not self._task.done()):
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._loop(), name="cloud-state-sync")
        logger.info(
            "Cloud state sync started (interval=%.1fs, mode=%s).",
            self._interval,
            self._settings.binance_mode,
        )

    async def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self._interval)
                break
            except TimeoutError:
                pass
            await self.sync_now()

    async def stop_and_flush(self) -> None:
        """Stop the sync loop, push any pending writes, and close owned HTTP client."""
        self._stop_event.set()
        if self._task is not None:
            try:
                await self._task
            except Exception:
                logger.exception("Cloud state sync loop exited with error")
            self._task = None

        if self._storage.durable_changes > self._last_synced_changes:
            await self.sync_now(force=True)

        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None
