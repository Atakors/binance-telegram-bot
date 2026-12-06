"""CLI entrypoint and application lifecycle wiring."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from urllib.parse import parse_qs, urlsplit

import httpx

from telegram import BotCommand
from telegram.constants import ParseMode
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    MessageHandler,
    filters,
)

from bot.ai_analyzer import AiAnalyzerError, CloudflareAiAnalyzer
from bot.config import Settings
from bot.engine import AutomationEngine
from bot.exchange import BinanceService, ExchangeError
from bot.handlers import BotHandlers
from bot.indicators import analyze_ohlcv
from bot.pending_orders import PendingOrderStore
from bot.state_sync import CloudStateSync, restore_db_from_cloud
from bot.storage import BotStorage
from bot.web_chart import (
    CHART_TIMEFRAMES,
    fetch_public_chart_payload,
    render_live_chart_html,
    sanitize_chart_symbol,
    sanitize_chart_timeframe,
)

logger = logging.getLogger(__name__)

BOT_COMMANDS = [
    BotCommand("menu", "Graphical main menu & sub-menus"),
    BotCommand("chat", "AI Chat assistant (live portfolio & TA)"),
    BotCommand("ea", "Expert Advisor AI trade plan & auto-EA"),
    BotCommand("ai", "Cloudflare Workers AI market analysis"),
    BotCommand("price", "24h ticker price (e.g. /price BTC)"),
    BotCommand("book", "Order book depth & spread"),
    BotCommand("ta", "Technical analysis (EMA, RSI, MACD, BB)"),
    BotCommand("balance", "Show spot account balances"),
    BotCommand("buy", "Spot buy order with confirmation"),
    BotCommand("sell", "Spot sell order with confirmation"),
    BotCommand("orders", "List & cancel open spot orders"),
    BotCommand("cancel", "Cancel an open order by ID"),
    BotCommand("cancelall", "Cancel all open orders"),
    BotCommand("sltp", "Set Stop-Loss / Take-Profit rule"),
    BotCommand("trail", "Set Trailing Stop-Loss rule"),
    BotCommand("rules", "List active SL/TP rules"),
    BotCommand("alert", "Set price alert"),
    BotCommand("rsialert", "Set RSI alert"),
    BotCommand("alerts", "List active alerts"),
    BotCommand("dca", "Manage recurring DCA auto-buys"),
    BotCommand("strat", "Manage EMA/RSI & Grid bots"),
    BotCommand("pnl", "Realized & unrealized PnL report"),
    BotCommand("pause", "Pause automated trading"),
    BotCommand("resume", "Resume automated trading"),
    BotCommand("help", "Full command reference"),
]


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


async def _read_http_target(reader: asyncio.StreamReader) -> str:
    """Read the HTTP request headers and return the requested path+query target."""
    chunks: list[bytes] = []
    total = 0
    while total < 8192:
        try:
            chunk = await asyncio.wait_for(reader.read(1024), timeout=2.0)
        except asyncio.TimeoutError:
            break
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if b"\r\n\r\n" in b"".join(chunks):
            break
    raw = b"".join(chunks).decode("latin-1", errors="ignore")
    first_line = raw.splitlines()[0] if raw else ""
    parts = first_line.split()
    if len(parts) >= 2:
        return parts[1]
    return "/health"


def _build_http_response(
    status: str,
    content_type: str,
    body: bytes,
    extra_headers: str = "",
) -> bytes:
    """Build an HTTP/1.1 response frame."""
    return (
        f"HTTP/1.1 {status}\r\n"
        f"Content-Type: {content_type}\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"{extra_headers}"
        "Connection: close\r\n\r\n"
    ).encode("ascii") + body


async def start_health_server(
    port: int, settings: Settings, host: str = "0.0.0.0"
) -> asyncio.AbstractServer:
    """Start lightweight HTTP /health, Mini App /chart, and /api/chart endpoints."""

    async def _handle_client(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            target = await _read_http_target(reader)
            parsed = urlsplit(target)
            path = parsed.path or "/health"
            qs = parse_qs(parsed.query)

            if path in ("/", "/health"):
                payload = json.dumps(
                    {
                        "ok": True,
                        "service": "binance-telegram-bot",
                        "mode": settings.binance_mode,
                    }
                ).encode("utf-8")
                response = _build_http_response(
                    "200 OK", "application/json", payload
                )
            elif path == "/chart":
                raw_sym = (qs.get("symbol") or ["BTCUSDT"])[0]
                raw_tf = (qs.get("tf") or ["15m"])[0]
                raw_coins = (qs.get("coins") or [""])[0]
                coins = [c for c in raw_coins.split(",") if c.strip()] if raw_coins else None
                html_text = render_live_chart_html(
                    default_symbol=sanitize_chart_symbol(raw_sym),
                    default_tf=sanitize_chart_timeframe(raw_tf),
                    coins=coins,
                    mode_label=settings.mode_label,
                )
                response = _build_http_response(
                    "200 OK",
                    "text/html; charset=utf-8",
                    html_text.encode("utf-8"),
                    extra_headers="Cache-Control: no-store\r\n",
                )
            elif path == "/api/chart":
                raw_sym = (qs.get("symbol") or ["BTCUSDT"])[0]
                raw_tf = (qs.get("interval") or qs.get("tf") or ["15m"])[0]
                raw_limit = (qs.get("limit") or ["120"])[0]
                try:
                    norm_sym = sanitize_chart_symbol(raw_sym, default="")
                    if not norm_sym:
                        raise ValueError(f"Invalid chart symbol: {raw_sym!r}")
                    norm_tf = sanitize_chart_timeframe(raw_tf, default="")
                    if norm_tf not in CHART_TIMEFRAMES:
                        raise ValueError(f"Unsupported chart timeframe: {raw_tf!r}")
                    limit_val = int(raw_limit)
                    chart_data = await fetch_public_chart_payload(
                        norm_sym, interval=norm_tf, limit=limit_val
                    )
                except ValueError as exc:
                    err_body = json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
                    response = _build_http_response(
                        "400 Bad Request", "application/json", err_body
                    )
                except (httpx.HTTPError, Exception) as exc:
                    err_body = json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
                    response = _build_http_response(
                        "502 Bad Gateway", "application/json", err_body
                    )
                else:
                    body = json.dumps(chart_data).encode("utf-8")
                    response = _build_http_response(
                        "200 OK",
                        "application/json",
                        body,
                        extra_headers="Cache-Control: no-store\r\n",
                    )
            else:
                err_body = json.dumps({"ok": False, "error": "not found"}).encode("utf-8")
                response = _build_http_response(
                    "404 Not Found", "application/json", err_body
                )

            writer.write(response)
            await writer.drain()
        except Exception:
            logger.debug("HTTP server connection error", exc_info=True)
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    return await asyncio.start_server(_handle_client, host=host, port=port)


def build_application(settings: Settings) -> Application:
    """Create and wire the python-telegram-bot Application with MAX automation."""
    exchange = BinanceService(settings)
    storage = BotStorage(settings.database_path)
    ai_analyzer = CloudflareAiAnalyzer(settings)
    pending_orders = PendingOrderStore(ttl_seconds=60)
    handlers = BotHandlers(settings, exchange, pending_orders, storage, ai_analyzer)
    state_sync = CloudStateSync(settings, storage)

    engine_holder: list[AutomationEngine] = []
    health_server_holder: list[asyncio.AbstractServer] = []

    async def post_init(app: Application) -> None:
        raw_port = os.environ.get("PORT", "").strip()
        if raw_port:
            try:
                port = int(raw_port)
            except ValueError:
                port = 0
            if port > 0:
                server = await start_health_server(port, settings)
                health_server_holder.append(server)
                logger.info("HTTP healthcheck server listening on 0.0.0.0:%d", port)

        await exchange.initialize()
        await app.bot.set_my_commands(BOT_COMMANDS)

        async def notify(chat_id: int, text: str) -> None:
            await app.bot.send_message(
                chat_id=chat_id, text=text, parse_mode=ParseMode.HTML
            )

        engine = AutomationEngine(
            settings, exchange, storage, notify, ai_analyzer=ai_analyzer
        )
        engine.start()
        engine_holder.append(engine)
        state_sync.start()

        logger.info(
            "Bot MAX initialized in %s mode (allowed_users=%d, max_order_usdt=%.2f, poll=%ds)",
            settings.mode_label,
            len(settings.allowed_user_ids),
            settings.max_order_usdt,
            settings.engine_poll_seconds,
        )

    async def post_shutdown(app: Application) -> None:
        del app
        for engine in engine_holder:
            await engine.stop()
        for server in health_server_holder:
            server.close()
            await server.wait_closed()
        await handlers.shutdown()
        await state_sync.stop_and_flush()
        await ai_analyzer.close()
        await exchange.close()
        storage.close()
        logger.info("Engine, health server, AI analyzer, exchange, and storage closed cleanly.")

    app = (
        Application.builder()
        .token(settings.telegram_bot_token)
        .post_init(post_init)
        .post_shutdown(post_shutdown)
        .build()
    )

    command_map = {
        "start": handlers.start,
        "help": handlers.start,
        "whoami": handlers.whoami,
        "menu": handlers.menu,
        "chat": handlers.chat,
        "ea": handlers.ea,
        "ai": handlers.ai,
        "price": handlers.price,
        "book": handlers.book,
        "ta": handlers.ta,
        "watch": handlers.watch,
        "balance": handlers.balance,
        "buy": handlers.buy,
        "sell": handlers.sell,
        "orders": handlers.orders,
        "cancel": handlers.cancel,
        "cancelall": handlers.cancelall,
        "history": handlers.history,
        "sltp": handlers.sltp,
        "trail": handlers.trail,
        "rules": handlers.rules,
        "alert": handlers.alert,
        "rsialert": handlers.rsialert,
        "alerts": handlers.alerts,
        "dca": handlers.dca,
        "strat": handlers.strat,
        "pnl": handlers.pnl,
        "digest": handlers.digest,
        "pause": handlers.pause,
        "resume": handlers.resume,
    }
    for name, fn in command_map.items():
        app.add_handler(CommandHandler(name, fn))

    app.add_handler(CallbackQueryHandler(handlers.on_callback))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handlers.on_menu_button))
    app.add_error_handler(handlers.on_error)
    return app


async def run_check(settings: Settings) -> int:
    """Verify Binance connectivity, OHLCV TA, SQLite storage, and credentials."""
    print(f"Checking Binance MAX readiness ({settings.mode_label})...")
    exchange = BinanceService(settings)
    ai_analyzer = CloudflareAiAnalyzer(settings)
    storage: BotStorage | None = None
    try:
        storage = BotStorage(settings.database_path)
        print(f"[OK] SQLite storage initialized ({settings.database_path}).")

        await exchange.initialize()
        market_count = len(exchange.exchange.markets or {}) if exchange.exchange else 0
        print(f"[OK] Loaded {market_count} spot markets.")

        pair = f"BTC/{settings.default_quote}"
        ticker = await exchange.get_ticker(pair)
        print(f"[OK] {ticker.symbol} last price: {ticker.last}")

        candles = await exchange.get_ohlcv(pair, timeframe="1h", limit=100)
        ta = analyze_ohlcv(pair, "1h", candles)
        print(
            f"[OK] {pair} 1h TA: bias={ta.trend_bias}, RSI14={ta.rsi_14:.1f}, "
            f"EMA9={ta.ema_fast:.2f}, EMA21={ta.ema_slow:.2f}"
        )

        if settings.has_ai_analyzer:
            health = await ai_analyzer.health()
            print(
                f"[OK] Cloudflare AI Worker healthy ({settings.cf_analyzer_url}, "
                f"model={health.get('model')})"
            )
        else:
            print("[INFO] CF_ANALYZER_URL not set; skipped Cloudflare AI Worker check.")

        if settings.has_binance_credentials:
            snapshot = await exchange.get_balances()
            print(
                f"[OK] Authenticated! Non-zero assets: {len(snapshot.balances)}, "
                f"est. total: {snapshot.total_usdt:.2f} USDT"
            )
        else:
            print(
                "[INFO] BINANCE_API_KEY / BINANCE_API_SECRET not set; "
                "skipped private account check."
            )
        return 0
    except (ExchangeError, AiAnalyzerError, ValueError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    finally:
        await ai_analyzer.close()
        await exchange.close()
        if storage is not None:
            storage.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Binance Spot Testnet Telegram trading bot")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify Binance market connectivity, TA, storage, and credentials, then exit",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    settings = Settings()
    _configure_logging(settings.log_level)

    if args.check:
        return asyncio.run(run_check(settings))

    if not settings.telegram_bot_token.strip():
        print(
            "Error: TELEGRAM_BOT_TOKEN is not set.\n"
            "1. Copy .env.example to .env\n"
            "2. Create a bot with @BotFather on Telegram and set TELEGRAM_BOT_TOKEN\n"
            "3. Set BINANCE_API_KEY and BINANCE_API_SECRET from https://testnet.binance.vision",
            file=sys.stderr,
        )
        return 1

    restore_db_from_cloud(settings)
    app = build_application(settings)
    app.run_polling()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
