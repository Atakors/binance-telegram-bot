"""Telegram command and inline-callback handlers for MAX Edition."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import secrets
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

from telegram import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    ReplyKeyboardMarkup,
    Update,
    WebAppInfo,
)
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest, RetryAfter
from telegram.ext import ContextTypes

from bot.ai_analyzer import (
    AiAnalyzerError,
    AiMarketAnalysis,
    ChatReply,
    CloudflareAiAnalyzer,
    EaProposal,
    gather_ai_market_context,
    gather_chat_context,
)
from bot.config import Settings
from bot.exchange import SUPPORTED_TIMEFRAMES, BinanceService, ExchangeError
from bot.formatting import (
    esc,
    fmt_num,
    format_ai_analysis,
    format_alerts,
    format_balances,
    format_chat_reply,
    format_chat_welcome,
    format_coin_card,
    format_dca_plans,
    format_ea_submenu,
    format_help,
    format_main_menu,
    format_markets_submenu,
    format_open_orders,
    format_order_preview,
    format_order_result,
    format_orderbook,
    format_pnl,
    format_portfolio_submenu,
    format_safety_submenu,
    format_settings_submenu,
    format_sl_tp_rules,
    format_strategies,
    format_ta,
    format_ticker,
    format_trade_journal,
    format_trade_submenu,
    format_trades,
)
from bot.indicators import analyze_ohlcv
from bot.pending_orders import PendingOrderStore
from bot.storage import BotStorage

logger = logging.getLogger(__name__)

MAIN_REPLY_KEYBOARD = ReplyKeyboardMarkup(
    [
        ["🎛 Main Menu", "🤖 Expert Advisor"],
        ["📊 Markets & Charts", "💱 Quick Trade"],
        ["🛡 Safety & Alerts", "💼 Portfolio"],
        ["💬 AI Chat", "⚙️ Bots & Settings"],
    ],
    resize_keyboard=True,
)


@dataclass
class _PendingEaPlan:
    user_id: int
    chat_id: int
    symbol: str
    proposal: EaProposal
    ref_price: float
    free_base: float
    expires_at: float


@dataclass
class _PendingChatAction:
    user_id: int
    chat_id: int
    action_type: str  # "add_strat" | "add_dca" | "add_alert"
    symbol: str
    usdt: float
    strategy_type: str | None = None  # "ema_rsi" | "grid" | "ea"
    timeframe: str = "1h"
    auto_trade: bool = False
    lower: float | None = None
    upper: float | None = None
    levels: int = 5
    interval: str = "1d"
    direction: str | None = None
    target: float | None = None
    stop_loss: float | None = None
    take_profit: float | None = None
    trailing_pct: float | None = None
    strategy_id: int | None = None
    paused: bool | None = None
    drop_pct: float = 5.0
    vol_mult: float = 1.5
    tp1_pct: float = 5.0
    tp2_pct: float = 10.0
    trail_pct: float = 5.0
    expires_at: float = 0.0


@dataclass
class _PendingCustomInput:
    kind: Literal["buy", "sell", "chat_action", "ea_auto"]
    symbol: str
    token: str | None = None
    expires_at: float = 0.0


def parse_custom_trade_input(
    raw_text: str, side: Literal["buy", "sell"], base_asset: str
) -> tuple[Literal["spec", "pct"], str | float]:
    """Parse user custom trade input into ('pct', pct) or ('spec', raw_amount)."""
    cleaned = raw_text.strip().replace(",", "")
    if not cleaned:
        raise ValueError("Please enter an amount.")

    if side == "sell" and cleaned.endswith("%"):
        try:
            pct = float(cleaned[:-1].strip())
        except ValueError as exc:
            raise ValueError(f"Invalid percentage: {raw_text}") from exc
        if not math.isfinite(pct) or pct <= 0 or pct > 100:
            raise ValueError("Sell percentage must be between 1% and 100%.")
        return "pct", pct

    no_dollar = cleaned[1:].strip() if cleaned.startswith("$") else cleaned
    low = no_dollar.lower()
    if low.endswith("usdt"):
        num_str = low[:-4].strip()
        is_base = False
    elif base_asset and low.endswith(base_asset.lower()):
        num_str = low[: -len(base_asset)].strip()
        is_base = True
    else:
        num_str = low
        is_base = False

    try:
        val = float(num_str)
    except ValueError as exc:
        raise ValueError(f"Could not read amount '{raw_text}'.") from exc
    if not math.isfinite(val) or val <= 0:
        raise ValueError("Amount must be greater than zero.")

    if is_base:
        return "spec", f"{val:.12f}"
    return "spec", f"{val:g}usdt"


def parse_custom_usdt_input(raw_text: str, max_order_usdt: float) -> float:
    """Parse a positive USDT dollar amount capped to MAX_ORDER_USDT."""
    cleaned = raw_text.strip().replace(",", "")
    if cleaned.startswith("$"):
        cleaned = cleaned[1:].strip()
    if cleaned.lower().endswith("usdt"):
        cleaned = cleaned[:-4].strip()
    try:
        val = float(cleaned)
    except ValueError as exc:
        raise ValueError(f"Could not read dollar amount '{raw_text}'.") from exc
    if not math.isfinite(val) or val <= 0:
        raise ValueError("Dollar amount must be greater than zero.")
    if val > max_order_usdt:
        raise ValueError(
            f"Amount ${val:g} exceeds MAX_ORDER_USDT (${max_order_usdt:g})."
        )
    return round(val, 2)


def parse_interval_minutes(raw: str) -> int:
    """Parse human interval like 15m, 1h, 4h, 1d, 1w into integer minutes."""
    cleaned = raw.strip().lower()
    if len(cleaned) < 2:
        raise ValueError(f"Invalid interval: {raw}")
    unit = cleaned[-1]
    multipliers = {"m": 1, "h": 60, "d": 1440, "w": 10080}
    if unit not in multipliers:
        raise ValueError("Interval unit must be m, h, d, or w (e.g. 15m, 1h, 1d).")
    qty = int(cleaned[:-1])
    if qty <= 0:
        raise ValueError("Interval must be positive.")
    minutes = qty * multipliers[unit]
    if minutes < 5:
        raise ValueError("Minimum DCA interval is 5m.")
    return minutes


class BotHandlers:
    """Encapsulates all Telegram bot command and callback handlers."""

    def __init__(
        self,
        settings: Settings,
        exchange: BinanceService,
        pending_orders: PendingOrderStore,
        storage: BotStorage | None = None,
        ai_analyzer: CloudflareAiAnalyzer | None = None,
    ) -> None:
        self._settings = settings
        self._exchange = exchange
        self._pending_orders = pending_orders
        self._storage = storage or BotStorage(":memory:")
        self._ai_analyzer = ai_analyzer
        self._pending_cancel_all: dict[str, tuple[int, str | None]] = {}
        self._pending_ea_plans: dict[str, _PendingEaPlan] = {}
        self._pending_chat_actions: dict[str, _PendingChatAction] = {}
        self._awaiting_custom_amount: dict[int, _PendingCustomInput] = {}
        self._live_market_tasks: dict[int, asyncio.Task[None]] = {}
        self._live_refresh_interval: float = 5.0
        self._live_refresh_max_seconds: float = 300.0
        self._dashboard_chart_prefs: dict[int, tuple[str, str]] = {}
        self._dashboard_chart_tfs: tuple[str, ...] = ("5m", "15m", "1h")

    async def _require_auth(self, update: Update) -> bool:
        user = update.effective_user
        allowed = self._settings.allowed_user_ids

        if user is None:
            return False

        if not allowed:
            msg = (
                "⚠️ <b>ALLOWED_USER_IDS is not configured.</b>\n"
                f"Your Telegram User ID is <code>{user.id}</code>.\n"
                "Add it to <code>ALLOWED_USER_IDS</code> in <code>.env</code> and restart the bot."
            )
            await self._reply(update, msg)
            return False

        if user.id not in allowed:
            logger.warning("Unauthorized access attempt by Telegram user_id=%s", user.id)
            await self._reply(update, "⛔ Unauthorized.")
            return False

        return True

    @staticmethod
    async def _reply(
        update: Update,
        text: str,
        reply_markup: InlineKeyboardMarkup | ReplyKeyboardMarkup | None = None,
    ) -> Any:
        if update.effective_message is not None:
            return await update.effective_message.reply_text(
                text,
                parse_mode=ParseMode.HTML,
                reply_markup=reply_markup,
            )
        return None

    def _stop_live_refresh(self, user_id: int) -> None:
        """Cancel any active live Markets auto-refresh task for this user."""
        task = self._live_market_tasks.pop(user_id, None)
        if task is not None and not task.done():
            task.cancel()

    async def shutdown(self) -> None:
        """Cancel and await all active live auto-refresh tasks on bot shutdown."""
        tasks = list(self._live_market_tasks.values())
        self._live_market_tasks.clear()
        for task in tasks:
            if not task.done():
                task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task

    def _start_live_markets(
        self,
        bot: Any,
        chat_id: int | None,
        message_id: int | None,
        user_id: int,
    ) -> None:
        """Start a 5-second live price auto-refresh loop for a Markets message."""
        self._start_live_view(
            bot,
            chat_id,
            message_id,
            user_id,
            build_fn=lambda live: self._build_markets_submenu(user_id, live_refresh=live),
            task_prefix="live-markets",
        )

    def _start_live_dashboard(
        self,
        bot: Any,
        chat_id: int | None,
        message_id: int | None,
        user_id: int,
    ) -> None:
        """Start a 5-second live mini-chart auto-refresh loop for the Main Menu."""
        self._start_live_view(
            bot,
            chat_id,
            message_id,
            user_id,
            build_fn=lambda live: self._build_dashboard_view(user_id, live_refresh=live),
            task_prefix="live-dashboard",
        )

    def _start_live_view(
        self,
        bot: Any,
        chat_id: int | None,
        message_id: int | None,
        user_id: int,
        *,
        build_fn: Any,
        task_prefix: str,
    ) -> None:
        """Start a mutual-exclusion 5-second auto-refresh loop for a user message."""
        self._stop_live_refresh(user_id)
        if bot is None or chat_id is None or message_id is None:
            return
        self._live_market_tasks[user_id] = asyncio.create_task(
            self._live_refresh_loop(bot, chat_id, message_id, user_id, build_fn, task_prefix),
            name=f"{task_prefix}-{user_id}",
        )

    async def _live_refresh_loop(
        self,
        bot: Any,
        chat_id: int,
        message_id: int,
        user_id: int,
        build_fn: Any,
        label: str,
    ) -> None:
        current_task = asyncio.current_task()
        deadline = time.monotonic() + self._live_refresh_max_seconds
        try:
            while time.monotonic() < deadline:
                await asyncio.sleep(self._live_refresh_interval)
                try:
                    text, markup = await build_fn(True)
                    await bot.edit_message_text(
                        chat_id=chat_id,
                        message_id=message_id,
                        text=text,
                        parse_mode=ParseMode.HTML,
                        reply_markup=markup,
                    )
                except RetryAfter as exc:
                    await asyncio.sleep(float(exc.retry_after))
                except BadRequest as exc:
                    if "message is not modified" in str(exc).lower():
                        continue
                    break
                except ExchangeError as exc:
                    logger.debug("%s ticker error for user %s: %s", label, user_id, exc)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.debug("%s edit error for user %s: %s", label, user_id, exc)

            # Timeout reached cleanly: switch footer badge & button to paused state
            with contextlib.suppress(Exception):
                text, markup = await build_fn(False)
                await bot.edit_message_text(
                    chat_id=chat_id,
                    message_id=message_id,
                    text=text,
                    parse_mode=ParseMode.HTML,
                    reply_markup=markup,
                )
        finally:
            if self._live_market_tasks.get(user_id) is current_task:
                self._live_market_tasks.pop(user_id, None)

    @staticmethod
    async def _safe_edit(
        query,
        text: str,
        reply_markup: InlineKeyboardMarkup | None = None,
    ) -> None:
        try:
            await query.edit_message_text(
                text,
                parse_mode=ParseMode.HTML,
                reply_markup=reply_markup,
            )
        except BadRequest as exc:
            if "message is not modified" not in str(exc).lower():
                raise

    # ------------------------------------------------------------------
    # Basic & Market Commands
    # ------------------------------------------------------------------
    async def start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /start and /help commands."""
        del context
        text = format_help(self._settings.mode_label, self._settings.max_order_usdt)
        user = update.effective_user
        allowed = self._settings.allowed_user_ids
        if user is not None and not allowed:
            text += (
                f"\n\n⚠️ <b>Setup:</b> Your User ID is <code>{user.id}</code>. "
                "Add it to <code>ALLOWED_USER_IDS</code> in <code>.env</code>."
            )
        elif user is not None and user.id not in allowed:
            text += "\n\n⛔ Your user ID is not in <code>ALLOWED_USER_IDS</code>."
        await self._reply(update, text, reply_markup=MAIN_REPLY_KEYBOARD)

    async def whoami(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /whoami to display the caller's numeric Telegram user ID."""
        del context
        user = update.effective_user
        if user is None:
            return
        username = f" (@{esc(user.username)})" if user.username else ""
        is_allowed = user.id in self._settings.allowed_user_ids
        status = "✅ Authorized" if is_allowed else "🔒 Not whitelisted"
        await self._reply(
            update,
            f"👤 User ID: <code>{user.id}</code>{username}\nStatus: {status}",
        )

    async def price(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /price <SYMBOL>."""
        if not await self._require_auth(update):
            return
        args = context.args or []
        if not args:
            await self._reply(update, "Usage: <code>/price BTC</code> or <code>/price BTC/USDT</code>")
            return
        try:
            ticker = await self._exchange.get_ticker(args[0])
            await self._reply(update, format_ticker(ticker))
        except ExchangeError as exc:
            await self._reply(update, f"❌ {esc(exc)}")

    async def book(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /book <SYMBOL>."""
        if not await self._require_auth(update):
            return
        args = context.args or []
        if not args:
            await self._reply(update, "Usage: <code>/book BTC</code>")
            return
        try:
            summary = await self._exchange.get_orderbook_summary(args[0], depth=5)
            await self._reply(update, format_orderbook(summary))
        except ExchangeError as exc:
            await self._reply(update, f"❌ {esc(exc)}")

    async def ta(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /ta <SYMBOL> [timeframe]."""
        if not await self._require_auth(update):
            return
        args = context.args or []
        if not args:
            await self._reply(update, "Usage: <code>/ta BTC [15m|1h|4h|1d]</code>")
            return
        raw_symbol = args[0]
        timeframe = args[1].lower() if len(args) > 1 else "1h"
        try:
            symbol = self._exchange.normalize_symbol(raw_symbol)
            candles = await self._exchange.get_ohlcv(symbol, timeframe=timeframe, limit=100)
            analysis = analyze_ohlcv(symbol, timeframe, candles)
            compact = symbol.replace("/", "")
            markup = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton("15m", callback_data=f"ta:{compact}:15m"),
                        InlineKeyboardButton("1h", callback_data=f"ta:{compact}:1h"),
                        InlineKeyboardButton("4h", callback_data=f"ta:{compact}:4h"),
                        InlineKeyboardButton("1d", callback_data=f"ta:{compact}:1d"),
                    ]
                ]
            )
            await self._reply(update, format_ta(analysis), reply_markup=markup)
        except (ExchangeError, ValueError) as exc:
            await self._reply(update, f"❌ {esc(exc)}")

    async def _run_ai_analysis(
        self,
        raw_symbol: str,
        timeframe: str,
        question: str | None,
        user_id: int | None = None,
        chat_id: int | None = None,
        include_ea_buttons: bool = False,
    ) -> tuple[AiMarketAnalysis, InlineKeyboardMarkup]:
        if self._ai_analyzer is None or not self._settings.has_ai_analyzer:
            raise AiAnalyzerError(
                "Cloudflare AI Analyzer is not configured. Set CF_ANALYZER_URL in .env."
            )
        symbol = self._exchange.normalize_symbol(raw_symbol)
        ctx_snap = await gather_ai_market_context(
            settings=self._settings,
            exchange=self._exchange,
            storage=self._storage,
            user_id=user_id,
            symbol=symbol,
            timeframe=timeframe,
        )
        base_asset = symbol.split("/")[0]
        free_base = ctx_snap.free_base

        ai_res = await self._ai_analyzer.analyze(
            symbol=symbol,
            timeframe=timeframe,
            ticker=ctx_snap.ticker,
            ta=ctx_snap.ta,
            orderbook=ctx_snap.orderbook,
            recent_closes=ctx_snap.recent_closes,
            question=question,
            portfolio_context=ctx_snap.portfolio_context,
            market_structure=ctx_snap.market_structure,
            multi_timeframe=ctx_snap.multi_timeframe,
        )
        compact = symbol.replace("/", "")
        rows: list[list[InlineKeyboardButton]] = []

        if include_ea_buttons and user_id is not None and ai_res.ea_proposal is not None:
            self._purge_expired_ea()
            token = secrets.token_hex(4)
            self._pending_ea_plans[token] = _PendingEaPlan(
                user_id=user_id,
                chat_id=chat_id or user_id,
                symbol=symbol,
                proposal=ai_res.ea_proposal,
                ref_price=ctx_snap.ticker.last,
                free_base=free_base,
                expires_at=time.monotonic() + 120.0,
            )
            ea_row: list[InlineKeyboardButton] = []
            prop = ai_res.ea_proposal
            if prop.action == "BUY" and prop.suggested_usdt:
                capped = min(prop.suggested_usdt, self._settings.max_order_usdt)
                ea_row.append(
                    InlineKeyboardButton(
                        f"🟢 Buy ${capped:g} + SL/TP",
                        callback_data=f"eabuy:{token}",
                    )
                )
            elif prop.action == "SELL" and free_base > 0:
                ea_row.append(
                    InlineKeyboardButton(
                        f"🔴 Sell {base_asset}",
                        callback_data=f"easell:{token}",
                    )
                )
            if (
                free_base > 0
                and (
                    prop.stop_loss_price is not None
                    or prop.take_profit_price is not None
                    or prop.trailing_stop_pct is not None
                )
            ):
                ea_row.append(
                    InlineKeyboardButton(
                        "🛡 Set Suggested SL/TP",
                        callback_data=f"easl:{token}",
                    )
                )
            if ea_row:
                rows.append(ea_row)

        tf_prefix = "ea" if include_ea_buttons else "ai"
        rows.append(
            [
                InlineKeyboardButton("🤖 15m", callback_data=f"{tf_prefix}:{compact}:15m"),
                InlineKeyboardButton("🤖 1h", callback_data=f"{tf_prefix}:{compact}:1h"),
                InlineKeyboardButton("🤖 4h", callback_data=f"{tf_prefix}:{compact}:4h"),
                InlineKeyboardButton("🤖 1d", callback_data=f"{tf_prefix}:{compact}:1d"),
            ]
        )
        rows.append(
            [
                InlineKeyboardButton(f"🪙 Trade {base_asset}", callback_data=f"sub:coin:{compact}"),
                InlineKeyboardButton("📈 Raw TA", callback_data=f"ta:{compact}:{timeframe}"),
                InlineKeyboardButton("⬅️ EA Menu", callback_data="sub:ea"),
            ]
        )
        return ai_res, InlineKeyboardMarkup(rows)

    def _purge_expired_ea(self) -> None:
        now = time.monotonic()
        expired = [k for k, v in self._pending_ea_plans.items() if v.expires_at <= now]
        for k in expired:
            del self._pending_ea_plans[k]

    async def ai(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /ai <SYMBOL> [timeframe] [question...]."""
        if not await self._require_auth(update):
            return
        user = update.effective_user
        chat = update.effective_chat
        args = context.args or []
        if not args:
            await self._reply(
                update,
                "Usage: <code>/ai &lt;symbol&gt; [timeframe] [question]</code>\n"
                "Examples:\n"
                "• <code>/ai BTC</code>\n"
                "• <code>/ai ETH 4h</code>\n"
                "• <code>/ai BTC 1h is it safe to buy now?</code>",
            )
            return

        if self._ai_analyzer is None or not self._settings.has_ai_analyzer:
            await self._reply(
                update,
                "⚠️ Cloudflare AI Analyzer is not configured. Set <code>CF_ANALYZER_URL</code> in <code>.env</code>.",
            )
            return

        raw_symbol = args[0]
        timeframe = "1h"
        question: str | None = None
        if len(args) >= 2:
            if args[1].lower() in SUPPORTED_TIMEFRAMES:
                timeframe = args[1].lower()
                if len(args) > 2:
                    question = " ".join(args[2:])
            else:
                question = " ".join(args[1:])

        try:
            analysis, markup = await self._run_ai_analysis(
                raw_symbol,
                timeframe,
                question,
                user_id=user.id if user else None,
                chat_id=chat.id if chat else None,
                include_ea_buttons=True,
            )
            await self._reply(update, format_ai_analysis(analysis), reply_markup=markup)
        except (ExchangeError, AiAnalyzerError, ValueError) as exc:
            await self._reply(update, f"❌ {esc(exc)}")

    async def ea(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /ea <SYMBOL> [timeframe] [question] or /ea auto <SYMBOL> <TF> <USDT> [auto|notify]."""
        if not await self._require_auth(update):
            return
        user = update.effective_user
        chat = update.effective_chat
        if user is None or chat is None:
            return

        args = context.args or []
        if not args:
            text, markup = self._build_ea_submenu(user.id)
            await self._reply(update, text, reply_markup=markup)
            return

        if args[0].lower() == "auto":
            if len(args) not in (4, 5):
                await self._reply(
                    update,
                    "Usage: <code>/ea auto &lt;symbol&gt; &lt;tf&gt; &lt;usdt&gt; [auto|notify]</code>\n"
                    "Example: <code>/ea auto BTC 1h 50 auto</code>",
                )
                return
            mode_arg = args[4].lower() if len(args) == 5 else "notify"
            if mode_arg not in ("auto", "notify"):
                await self._reply(update, "❌ Mode must be 'auto' or 'notify'.")
                return
            try:
                symbol = self._exchange.normalize_symbol(args[1])
                tf = args[2].lower()
                if tf not in SUPPORTED_TIMEFRAMES:
                    raise ExchangeError(f"Unsupported timeframe: {tf}")
                usdt_amt = float(args[3])
                if usdt_amt <= 0 or usdt_amt > self._settings.max_order_usdt:
                    raise ValueError(
                        f"USDT amount must be > 0 and <= MAX_ORDER_USDT ({self._settings.max_order_usdt:.2f})."
                    )
            except (ExchangeError, ValueError) as exc:
                await self._reply(update, f"❌ {esc(exc)}")
                return

            strat_cfg = self._storage.add_strategy(
                user_id=user.id,
                chat_id=chat.id,
                strategy_type="ea",
                symbol=symbol,
                timeframe=tf,
                params={
                    "usdt_amount": usdt_amt,
                    "min_confidence": 70,
                    "interval_minutes": 60,
                },
                auto_trade=(mode_arg == "auto"),
            )
            await self._reply(
                update,
                f"🤖 <b>Expert Advisor Watcher #{strat_cfg.id} Active</b>\n"
                f"<b>{esc(symbol)}</b> ({esc(tf)}) | Size: <code>${usdt_amt:g} USDT</code> | "
                f"Mode: <b>{mode_arg.upper()}</b> (triggers ≥70% confidence)",
            )
            return

        if self._ai_analyzer is None or not self._settings.has_ai_analyzer:
            await self._reply(
                update,
                "⚠️ Cloudflare AI Analyzer is not configured. Set <code>CF_ANALYZER_URL</code> in <code>.env</code>.",
            )
            return

        raw_symbol = args[0]
        timeframe = "1h"
        question: str | None = None
        if len(args) >= 2:
            if args[1].lower() in SUPPORTED_TIMEFRAMES:
                timeframe = args[1].lower()
                if len(args) > 2:
                    question = " ".join(args[2:])
            else:
                question = " ".join(args[1:])

        try:
            analysis, markup = await self._run_ai_analysis(
                raw_symbol,
                timeframe,
                question,
                user_id=user.id,
                chat_id=chat.id,
                include_ea_buttons=True,
            )
            await self._reply(update, format_ai_analysis(analysis), reply_markup=markup)
        except (ExchangeError, AiAnalyzerError, ValueError) as exc:
            await self._reply(update, f"❌ {esc(exc)}")

    async def watch(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /watch [add|rm] [SYMBOL]."""
        if not await self._require_auth(update):
            return
        user = update.effective_user
        if user is None:
            return
        args = context.args or []
        if not args:
            items = self._storage.get_watchlist(user.id)
            tickers = await self._exchange.get_tickers_batch(items)
            lines = ["👀 <b>Watchlist</b>"]
            for sym in items:
                t = tickers.get(sym)
                if t is not None:
                    lines.append(f"• <b>{esc(sym)}</b>: <code>{esc(fmt_num(t.last))}</code>")
                else:
                    lines.append(f"• <b>{esc(sym)}</b>")
            lines.append("\nManage: <code>/watch add SOL</code> or <code>/watch rm SOL</code>")
            await self._reply(update, "\n".join(lines))
            return

        if len(args) != 2 or args[0].lower() not in ("add", "rm", "del"):
            await self._reply(update, "Usage: <code>/watch</code>, <code>/watch add SOL</code>, or <code>/watch rm SOL</code>")
            return
        action = args[0].lower()
        try:
            symbol = self._exchange.normalize_symbol(args[1])
        except ExchangeError as exc:
            await self._reply(update, f"❌ {esc(exc)}")
            return

        if action == "add":
            self._storage.add_watch(user.id, symbol)
            await self._reply(update, f"⭐ Added <b>{esc(symbol)}</b> to your watchlist.")
        else:
            removed = self._storage.remove_watch(user.id, symbol)
            msg = (
                f"🗑 Removed <b>{esc(symbol)}</b> from your watchlist."
                if removed
                else f"<b>{esc(symbol)}</b> was not on your watchlist."
            )
            await self._reply(update, msg)

    # ------------------------------------------------------------------
    # Interactive /menu Dashboard
    # ------------------------------------------------------------------
    async def menu(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /menu interactive dashboard with live mini-chart."""
        if not await self._require_auth(update):
            return
        user = update.effective_user
        if user is None:
            return
        self._stop_live_refresh(user.id)
        text, markup = await self._build_dashboard_view(user.id, live_refresh=True)
        sent = await self._reply(update, text, reply_markup=markup)
        self._start_live_dashboard(
            getattr(context, "bot", None),
            getattr(sent, "chat_id", None),
            getattr(sent, "message_id", None),
            user.id,
        )

    def _get_dashboard_chart_pref(
        self, user_id: int, watchlist: list[str]
    ) -> tuple[str, str]:
        """Return the user's selected Main Menu (symbol, timeframe) for the live mini-chart."""
        btc_pair = f"BTC/{self._settings.default_quote}"
        if btc_pair in watchlist:
            default_sym = btc_pair
        elif watchlist:
            default_sym = watchlist[0]
        else:
            default_sym = btc_pair
        saved = self._dashboard_chart_prefs.get(user_id)
        if saved is None:
            return default_sym, "15m"
        sym, tf = saved
        if not sym:
            sym = default_sym
        if tf not in self._dashboard_chart_tfs:
            tf = "15m"
        return sym, tf

    async def _build_dashboard_view(
        self, user_id: int, live_refresh: bool = False
    ) -> tuple[str, InlineKeyboardMarkup]:
        watchlist = self._storage.get_watchlist(user_id)
        tickers = await self._exchange.get_tickers_batch(watchlist)
        paused = self._storage.is_trading_paused(
            default_paused=not self._settings.auto_trade_enabled
        )
        alerts_cnt = len(self._storage.list_alerts(user_id, active_only=True))
        rules_cnt = len(self._storage.list_sl_tp(user_id, active_only=True))
        bots_cnt = len(self._storage.list_dca(user_id, enabled_only=True)) + len(
            self._storage.list_strategies(user_id, enabled_only=True)
        )

        chart_symbol, chart_tf = self._get_dashboard_chart_pref(user_id, watchlist)
        chart_candles: list[list[float]] = []
        if chart_symbol:
            try:
                raw_candles = await self._exchange.get_ohlcv(
                    chart_symbol, timeframe=chart_tf, limit=24
                )
                if isinstance(raw_candles, list):
                    chart_candles = raw_candles
            except Exception:
                chart_candles = []

        updated_str = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
        text = format_main_menu(
            self._settings.mode_label,
            paused,
            tickers,
            alerts_cnt,
            rules_cnt,
            bots_cnt,
            chart_symbol=chart_symbol,
            chart_timeframe=chart_tf,
            chart_candles=chart_candles,
            live_refresh=live_refresh,
            updated_str=updated_str,
        )

        pause_label = "▶️ Resume Auto" if paused else "⏸ Pause Auto"
        rows: list[list[InlineKeyboardButton]] = []

        web_url = self._settings.chart_url(chart_symbol, chart_tf, watchlist)
        if web_url:
            base_coin = chart_symbol.split("/")[0]
            rows.append(
                [
                    InlineKeyboardButton(
                        f"📈 Live Interactive Chart ({base_coin})",
                        web_app=WebAppInfo(url=web_url),
                    )
                ]
            )

        if watchlist:
            coin_row: list[InlineKeyboardButton] = []
            for sym in watchlist[:4]:
                base_coin = sym.split("/")[0]
                compact = sym.replace("/", "")
                btn_lbl = f"• {base_coin}" if sym == chart_symbol else base_coin
                coin_row.append(
                    InlineKeyboardButton(btn_lbl, callback_data=f"homechart:sym:{compact}")
                )
            rows.append(coin_row)

        tf_row = [
            InlineKeyboardButton(
                f"• {tf}" if tf == chart_tf else tf,
                callback_data=f"homechart:tf:{tf}",
            )
            for tf in self._dashboard_chart_tfs
        ]
        tf_row.append(
            InlineKeyboardButton("⏸ Stop Live", callback_data="sub:home_stop")
            if live_refresh
            else InlineKeyboardButton("▶️ Live 5s", callback_data="sub:home")
        )
        rows.append(tf_row)

        rows.extend(
            [
                [
                    InlineKeyboardButton("📊 Markets & Charts", callback_data="sub:markets"),
                    InlineKeyboardButton("💱 Quick Trade", callback_data="sub:trade"),
                ],
                [
                    InlineKeyboardButton("🤖 Expert Advisor", callback_data="sub:ea"),
                    InlineKeyboardButton("🛡 Safety & Alerts", callback_data="sub:safety"),
                ],
                [
                    InlineKeyboardButton("💼 Portfolio", callback_data="sub:portfolio"),
                    InlineKeyboardButton("⚙️ Bots & Settings", callback_data="sub:settings"),
                ],
                [
                    InlineKeyboardButton("💬 AI Chat", callback_data="sub:chat"),
                    InlineKeyboardButton(pause_label, callback_data="menu:pause"),
                ],
                [
                    InlineKeyboardButton("🔄 Refresh", callback_data="sub:home"),
                ],
            ]
        )
        return text, InlineKeyboardMarkup(rows)

    def _coin_grid_rows(
        self, watchlist: list[str], prefix: str, icon: str = "🪙"
    ) -> list[list[InlineKeyboardButton]]:
        rows: list[list[InlineKeyboardButton]] = []
        row: list[InlineKeyboardButton] = []
        for sym in watchlist[:8]:
            compact = sym.replace("/", "")
            label = sym.split("/")[0]
            row.append(InlineKeyboardButton(f"{icon} {label}", callback_data=f"{prefix}:{compact}"))
            if len(row) == 4:
                rows.append(row)
                row = []
        if row:
            rows.append(row)
        return rows

    async def _build_markets_submenu(
        self, user_id: int, live_refresh: bool = False
    ) -> tuple[str, InlineKeyboardMarkup]:
        watchlist = self._storage.get_watchlist(user_id)
        tickers = await self._exchange.get_tickers_batch(watchlist)
        updated_str = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
        text = format_markets_submenu(
            tickers, live_refresh=live_refresh, updated_str=updated_str
        )
        rows = self._coin_grid_rows(watchlist, "sub:coin", icon="🪙")
        if live_refresh:
            rows.append(
                [
                    InlineKeyboardButton("⏸ Stop Live", callback_data="sub:markets_stop"),
                    InlineKeyboardButton("🔄 Refresh", callback_data="sub:markets"),
                ]
            )
        else:
            rows.append(
                [
                    InlineKeyboardButton("▶️ Live 5s", callback_data="sub:markets"),
                    InlineKeyboardButton("🔄 Refresh", callback_data="sub:markets_once"),
                ]
            )
        rows.append([InlineKeyboardButton("⬅️ Main Menu", callback_data="sub:home")])
        return text, InlineKeyboardMarkup(rows)

    async def _build_trade_submenu(
        self, user_id: int
    ) -> tuple[str, InlineKeyboardMarkup]:
        watchlist = self._storage.get_watchlist(user_id)
        open_cnt = 0
        if self._settings.has_binance_credentials:
            try:
                open_cnt = len(await self._exchange.get_open_orders())
            except ExchangeError:
                pass
        text = format_trade_submenu(watchlist, open_cnt, self._settings.max_order_usdt)
        rows = self._coin_grid_rows(watchlist, "sub:coin", icon="💱")
        rows.append(
            [
                InlineKeyboardButton("📋 Open Orders", callback_data="menu:ord"),
                InlineKeyboardButton("⬅️ Main Menu", callback_data="sub:home"),
            ]
        )
        return text, InlineKeyboardMarkup(rows)

    def _build_ea_submenu(self, user_id: int) -> tuple[str, InlineKeyboardMarkup]:
        watchlist = self._storage.get_watchlist(user_id)
        ea_strats = [
            s
            for s in self._storage.list_strategies(user_id, enabled_only=False)
            if s.strategy_type == "ea"
        ]
        paused = self._storage.is_trading_paused(
            default_paused=not self._settings.auto_trade_enabled
        )
        text = format_ea_submenu(ea_strats, paused, self._settings.has_ai_analyzer)
        rows: list[list[InlineKeyboardButton]] = []
        coin_row: list[InlineKeyboardButton] = []
        for sym in watchlist[:8]:
            compact = sym.replace("/", "")
            label = sym.split("/")[0]
            coin_row.append(
                InlineKeyboardButton(f"🧠 {label}", callback_data=f"ea:{compact}:1h")
            )
            if len(coin_row) == 4:
                rows.append(coin_row)
                coin_row = []
        if coin_row:
            rows.append(coin_row)

        for s in ea_strats[:4]:
            rows.append(
                [
                    InlineKeyboardButton(
                        f"{'⏸ Pause' if s.enabled else '▶️ Resume'} EA #{s.id}",
                        callback_data=f"tgstr:{s.id}",
                    ),
                    InlineKeyboardButton(f"🗑 Del #{s.id}", callback_data=f"delstr:{s.id}"),
                ]
            )

        rows.append(
            [
                InlineKeyboardButton("⚡ Setup Auto-EA", callback_data="sub:ea_setup"),
                InlineKeyboardButton("⬅️ Main Menu", callback_data="sub:home"),
            ]
        )
        return text, InlineKeyboardMarkup(rows)

    def _build_ea_setup_submenu(
        self, user_id: int
    ) -> tuple[str, InlineKeyboardMarkup]:
        watchlist = self._storage.get_watchlist(user_id)
        text = (
            "⚡ <b>Setup Autonomous Expert Advisor</b>\n"
            "━━━━━━━━━━━━━━━\n"
            "Pick a coin below to launch a 1h Expert Advisor watcher:\n"
            "• <b>Notify</b>: Sends you plain-English trade alerts (≥70% confidence)\n"
            "• <b>Auto ($50)</b>: Buys/sells automatically &amp; sets a safety SL/TP"
        )
        rows: list[list[InlineKeyboardButton]] = []
        for sym in watchlist[:4]:
            compact = sym.replace("/", "")
            base = sym.split("/")[0]
            rows.append(
                [
                    InlineKeyboardButton(
                        f"🔔 {base} Notify", callback_data=f"eastart:{compact}:notify"
                    ),
                    InlineKeyboardButton(
                        f"🤖 {base} Auto ($50)", callback_data=f"eastart:{compact}:auto"
                    ),
                    InlineKeyboardButton(
                        "✏️ Custom $", callback_data=f"camt:ea:{compact}"
                    ),
                ]
            )
        rows.append([InlineKeyboardButton("⬅️ Expert Advisor", callback_data="sub:ea")])
        return text, InlineKeyboardMarkup(rows)

    def _build_safety_submenu(
        self, user_id: int
    ) -> tuple[str, InlineKeyboardMarkup]:
        alerts_cnt = len(self._storage.list_alerts(user_id, active_only=True))
        rules_cnt = len(self._storage.list_sl_tp(user_id, active_only=True))
        text = format_safety_submenu(alerts_cnt, rules_cnt)
        markup = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("🔔 Active Alerts", callback_data="menu:alt"),
                    InlineKeyboardButton("🛡 Active SL/TP Rules", callback_data="menu:rules"),
                ],
                [InlineKeyboardButton("⬅️ Main Menu", callback_data="sub:home")],
            ]
        )
        return text, markup

    async def _build_portfolio_submenu(
        self, user_id: int
    ) -> tuple[str, InlineKeyboardMarkup]:
        snapshot = await self._exchange.get_balances()
        journal = self._storage.list_journal(user_id, limit=500)
        syms = sorted({j.symbol for j in journal})
        tickers = await self._exchange.get_tickers_batch(syms) if syms else {}
        live_prices = {s: t.last for s, t in tickers.items()}
        pnl = self._storage.compute_pnl(user_id, live_prices)
        text = format_portfolio_submenu(snapshot, pnl)
        markup = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("💼 Spot Balances", callback_data="menu:bal"),
                    InlineKeyboardButton("💹 Profit & Loss", callback_data="menu:pnl"),
                ],
                [
                    InlineKeyboardButton("📋 Open Orders", callback_data="menu:ord"),
                    InlineKeyboardButton("⬅️ Main Menu", callback_data="sub:home"),
                ],
            ]
        )
        return text, markup

    def _build_settings_submenu(
        self, user_id: int
    ) -> tuple[str, InlineKeyboardMarkup]:
        paused = self._storage.is_trading_paused(
            default_paused=not self._settings.auto_trade_enabled
        )
        dca_cnt = len(self._storage.list_dca(user_id, enabled_only=False))
        all_strats = self._storage.list_strategies(user_id, enabled_only=False)
        ea_cnt = sum(1 for s in all_strats if s.strategy_type == "ea")
        strat_cnt = len(all_strats) - ea_cnt
        text = format_settings_submenu(
            self._settings.mode_label,
            paused,
            self._settings.max_order_usdt,
            dca_cnt,
            strat_cnt,
            ea_cnt,
        )
        pause_label = "▶️ Resume Auto" if paused else "⏸ Pause Auto"
        markup = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("🛒 Bot Store", callback_data="sub:bot_store"),
                ],
                [
                    InlineKeyboardButton("🔄 DCA Plans", callback_data="sub:dca"),
                    InlineKeyboardButton("📈 Strategies", callback_data="sub:strats"),
                ],
                [
                    InlineKeyboardButton(pause_label, callback_data="menu:pause"),
                    InlineKeyboardButton("⬅️ Main Menu", callback_data="sub:home"),
                ],
            ]
        )
        return text, markup

    def _build_bot_store_submenu(self) -> tuple[str, InlineKeyboardMarkup]:
        """Build the guided Bot Store catalog screen."""
        text = (
            "🛒 <b>Bot Store — Pick a Bot</b>\n"
            "━━━━━━━━━━━━━━━\n"
            "• 📉 <b>Dip Buyer</b> — Buys pullbacks when price drops X% from peak.\n"
            "• 🎯 <b>Bollinger Bounce</b> — Buys oversold dips, sells overheated rallies.\n"
            "• 🚀 <b>Volume Breakout</b> — Catches strong breakouts above 20-bar high.\n"
            "• 📊 <b>MACD Trend</b> — Rides smooth uptrends above the 50 EMA.\n"
            "• 🪜 <b>Profit-Taker Ladder</b> — Sells in steps (+5%, +10%) + trailing stop.\n"
            "• 📈 <b>EMA/RSI Crossover</b> — Classic fast vs medium trend crossover."
        )
        markup = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("📉 Dip Buyer", callback_data="bstore:pick:dip_buy"),
                    InlineKeyboardButton("🎯 Bollinger Bounce", callback_data="bstore:pick:bb_bounce"),
                ],
                [
                    InlineKeyboardButton("🚀 Volume Breakout", callback_data="bstore:pick:breakout"),
                    InlineKeyboardButton("📊 MACD Trend", callback_data="bstore:pick:macd"),
                ],
                [
                    InlineKeyboardButton("🪜 Profit Ladder", callback_data="bstore:pick:tp_ladder"),
                    InlineKeyboardButton("📈 EMA / RSI", callback_data="bstore:pick:ema_rsi"),
                ],
                [
                    InlineKeyboardButton("🤖 My Strategies", callback_data="sub:strats"),
                    InlineKeyboardButton("⬅️ Settings", callback_data="sub:settings"),
                ],
            ]
        )
        return text, markup

    def _build_bot_store_coin_picker(
        self, user_id: int, bot_type: str
    ) -> tuple[str, InlineKeyboardMarkup]:
        """Build coin + Notify/Auto picker for a selected Bot Store strategy."""
        titles = {
            "dip_buy": ("📉 Dip Buyer", "Buys when price drops 5% below recent peak."),
            "bb_bounce": ("🎯 Bollinger Bounce", "Buys lower band dips (RSI < 35), sells upper band highs."),
            "breakout": ("🚀 Volume Breakout", "Trades strong 20-candle breakouts with 1.5x volume."),
            "macd": ("📊 MACD Trend", "Follows MACD shifts aligned with the 50 EMA trend."),
            "tp_ladder": ("🪜 Profit-Taker Ladder", "Takes profit at +5%, +10%, then trails 5%."),
            "ema_rsi": ("📈 EMA/RSI Crossover", "Trades EMA 9/21 crossovers confirmed by RSI."),
        }
        title, summary = titles.get(bot_type, ("🤖 Trading Bot", "Automated strategy."))
        watchlist = self._storage.get_watchlist(user_id)
        text = (
            f"{title}\n"
            "━━━━━━━━━━━━━━━\n"
            f"{summary}\n\n"
            "Pick a coin below (<b>Notify</b> = alert only, <b>Auto</b> = live order preview):"
        )
        rows: list[list[InlineKeyboardButton]] = []
        for sym in watchlist[:4]:
            compact = sym.replace("/", "")
            base = sym.split("/")[0]
            rows.append(
                [
                    InlineKeyboardButton(
                        f"🔔 {base} Notify",
                        callback_data=f"bstore:go:{bot_type}|{compact}|notify",
                    ),
                    InlineKeyboardButton(
                        f"🤖 {base} Auto",
                        callback_data=f"bstore:go:{bot_type}|{compact}|auto",
                    ),
                ]
            )
        rows.append([InlineKeyboardButton("⬅️ Back to Bot Store", callback_data="sub:bot_store")])
        return text, InlineKeyboardMarkup(rows)

    def _build_chat_hub(self, user_id: int) -> tuple[str, InlineKeyboardMarkup]:
        """Build the interactive AI Chat hub screen and quick-prompt keyboard."""
        history_count = len(self._storage.get_chat_history(user_id, limit=20))
        text = format_chat_welcome(self._settings.mode_label, history_count)
        markup = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton(
                        "📊 Portfolio & Risk Check", callback_data="chat:p:port"
                    ),
                    InlineKeyboardButton(
                        "📜 My Recent Trades", callback_data="chat:p:hist"
                    ),
                ],
                [
                    InlineKeyboardButton(
                        "🛡 Protect My Coins", callback_data="chat:p:risk"
                    ),
                    InlineKeyboardButton(
                        "🎓 Explain My Strategies", callback_data="chat:p:strats"
                    ),
                ],
                [
                    InlineKeyboardButton(
                        "🔍 Safest Setup Now", callback_data="chat:p:best"
                    ),
                ],
                [
                    InlineKeyboardButton("🧹 Clear Memory", callback_data="chat:clear"),
                    InlineKeyboardButton("🛑 Exit Chat", callback_data="chat:off"),
                ],
                [
                    InlineKeyboardButton("⬅️ Main Menu", callback_data="sub:home"),
                ],
            ]
        )
        return text, markup

    def _create_pending_chat_action(self, pending: _PendingChatAction) -> str:
        """Store a short-lived pending chat automation proposal and return its token."""
        now = time.time()
        expired = [k for k, v in self._pending_chat_actions.items() if now > v.expires_at]
        for key in expired:
            self._pending_chat_actions.pop(key, None)
        token = secrets.token_urlsafe(6)
        pending.expires_at = now + 600.0
        self._pending_chat_actions[token] = pending
        return token

    def _build_chat_reply_markup(
        self,
        user_id: int,
        chat_id: int,
        suggested_action: Any | None,
    ) -> InlineKeyboardMarkup:
        """Build optional 1-tap safe preview button plus chat memory/exit controls."""
        rows: list[list[InlineKeyboardButton]] = []
        if suggested_action is not None:
            atype = getattr(suggested_action, "action_type", "")
            raw_sym = getattr(suggested_action, "symbol", None) or "BTC/USDT"
            try:
                symbol = self._exchange.normalize_symbol(raw_sym)
            except Exception:
                cleaned = raw_sym.replace("/", "").upper()
                if cleaned.endswith("USDT") and len(cleaned) > 4:
                    symbol = f"{cleaned[:-4]}/USDT"
                else:
                    symbol = "BTC/USDT"
            compact = symbol.replace("/", "") or "BTCUSDT"
            raw_usdt = getattr(suggested_action, "usdt", None) or 25.0
            usdt_val = max(
                10.0,
                min(float(raw_usdt), float(self._settings.max_order_usdt)),
            )

            if atype == "ea":
                rows.append(
                    [
                        InlineKeyboardButton(
                            f"🧠 Open EA ({compact})",
                            callback_data=f"ea:{compact}:1h",
                        )
                    ]
                )
            elif atype == "buy":
                usdt_int = int(round(usdt_val))
                rows.append(
                    [
                        InlineKeyboardButton(
                            f"🟢 Preview Buy ${usdt_int} {compact}",
                            callback_data=f"qb:{compact}:{usdt_int}",
                        )
                    ]
                )
            elif atype == "sell":
                rows.append(
                    [
                        InlineKeyboardButton(
                            f"🔴 Preview Sell 50% {compact}",
                            callback_data=f"qs:{compact}:50",
                        )
                    ]
                )
            elif atype == "rules":
                rows.append(
                    [
                        InlineKeyboardButton(
                            "🛡 View Risk Rules", callback_data="menu:rules"
                        )
                    ]
                )
            elif atype == "pnl":
                rows.append(
                    [
                        InlineKeyboardButton(
                            "💹 View PnL Report", callback_data="menu:pnl"
                        )
                    ]
                )
            elif atype == "strats":
                rows.append(
                    [
                        InlineKeyboardButton(
                            "🤖 View My Strategies", callback_data="sub:strats"
                        )
                    ]
                )
            elif atype == "history":
                rows.append(
                    [
                        InlineKeyboardButton(
                            "📜 View Trade History", callback_data="menu:hist"
                        )
                    ]
                )
            elif atype == "orders":
                rows.append(
                    [
                        InlineKeyboardButton(
                            "📋 View Open Orders", callback_data="menu:ord"
                        )
                    ]
                )
            elif atype == "balance":
                rows.append(
                    [
                        InlineKeyboardButton(
                            "💰 View Balances", callback_data="menu:bal"
                        )
                    ]
                )
            elif atype == "add_strat":
                raw_stype = (
                    getattr(suggested_action, "strategy_type", None) or "ema_rsi"
                ).lower()
                stype_map = {
                    "ema": "ema_rsi",
                    "ema_rsi": "ema_rsi",
                    "grid": "grid",
                    "ea": "ea",
                    "ai_ea": "ea",
                    "ai": "ea",
                    "dip": "dip_buy",
                    "dip_buy": "dip_buy",
                    "bb": "bb_bounce",
                    "bollinger": "bb_bounce",
                    "bb_bounce": "bb_bounce",
                    "breakout": "breakout",
                    "macd": "macd",
                    "ladder": "tp_ladder",
                    "tp_ladder": "tp_ladder",
                }
                stype = stype_map.get(raw_stype, "ema_rsi")
                raw_tf = (getattr(suggested_action, "timeframe", None) or "1h").lower()
                valid_tfs = ("1m", "5m", "15m", "30m", "1h", "4h", "1d")
                raw_auto = getattr(suggested_action, "auto_trade", None)
                auto_trade = bool(raw_auto) if raw_auto is not None else (stype == "grid")
                lower = getattr(suggested_action, "lower", None)
                upper = getattr(suggested_action, "upper", None)
                raw_levels = getattr(suggested_action, "levels", None) or 5
                levels = max(2, min(50, int(raw_levels)))
                drop_pct = max(
                    1.0,
                    min(50.0, float(getattr(suggested_action, "drop_pct", None) or 5.0)),
                )
                tp1_pct = max(
                    1.0,
                    min(200.0, float(getattr(suggested_action, "tp1_pct", None) or 5.0)),
                )
                tp2_pct = max(
                    tp1_pct + 1.0,
                    min(500.0, float(getattr(suggested_action, "tp2_pct", None) or 10.0)),
                )
                trail_pct = max(
                    1.0,
                    min(30.0, float(getattr(suggested_action, "trail_pct", None) or 5.0)),
                )

                if stype == "grid":
                    if (
                        lower is None
                        or upper is None
                        or float(lower) <= 0
                        or float(upper) <= float(lower)
                    ):
                        stype = "ema_rsi"
                        timeframe = raw_tf if raw_tf in valid_tfs else "1h"
                        auto_trade = bool(raw_auto) if raw_auto is not None else False
                        lower = None
                        upper = None
                    else:
                        timeframe = "tick"
                        lower = float(lower)
                        upper = float(upper)
                elif stype in ("dip_buy", "tp_ladder"):
                    timeframe = "tick"
                    lower = None
                    upper = None
                else:
                    timeframe = raw_tf if raw_tf in valid_tfs else "1h"
                    lower = None
                    upper = None

                token = self._create_pending_chat_action(
                    _PendingChatAction(
                        user_id=user_id,
                        chat_id=chat_id,
                        action_type="add_strat",
                        symbol=symbol,
                        usdt=usdt_val,
                        strategy_type=stype,
                        timeframe=timeframe,
                        auto_trade=auto_trade,
                        lower=lower,
                        upper=upper,
                        levels=levels,
                        drop_pct=drop_pct,
                        tp1_pct=tp1_pct,
                        tp2_pct=tp2_pct,
                        trail_pct=trail_pct,
                    )
                )
                labels = {
                    "ema_rsi": "EMA+RSI",
                    "grid": "Grid",
                    "ea": "Auto-EA",
                    "dip_buy": "Dip Buyer",
                    "bb_bounce": "BB Bounce",
                    "breakout": "Breakout",
                    "macd": "MACD Trend",
                    "tp_ladder": "TP Ladder",
                }
                rows.append(
                    [
                        InlineKeyboardButton(
                            f"➕ Preview {labels[stype]} ({compact})",
                            callback_data=f"chatact:prev:{token}",
                        )
                    ]
                )
            elif atype == "add_dca":
                interval = (
                    getattr(suggested_action, "interval", None) or "1d"
                ).lower()
                try:
                    parse_interval_minutes(interval)
                except ValueError:
                    interval = "1d"
                token = self._create_pending_chat_action(
                    _PendingChatAction(
                        user_id=user_id,
                        chat_id=chat_id,
                        action_type="add_dca",
                        symbol=symbol,
                        usdt=usdt_val,
                        interval=interval,
                    )
                )
                rows.append(
                    [
                        InlineKeyboardButton(
                            f"🔄 Preview DCA ${int(round(usdt_val))}/{interval} ({compact})",
                            callback_data=f"chatact:prev:{token}",
                        )
                    ]
                )
            elif atype == "add_alert":
                direction = (
                    getattr(suggested_action, "direction", None) or ""
                ).lower()
                raw_target = getattr(suggested_action, "target", None)
                if direction in ("above", "below") and raw_target is not None:
                    target_val = float(raw_target)
                    if target_val > 0:
                        token = self._create_pending_chat_action(
                            _PendingChatAction(
                                user_id=user_id,
                                chat_id=chat_id,
                                action_type="add_alert",
                                symbol=symbol,
                                usdt=usdt_val,
                                direction=direction,
                                target=target_val,
                            )
                        )
                        rows.append(
                            [
                                InlineKeyboardButton(
                                    f"🔔 Preview Alert {compact} {direction} {fmt_num(target_val)}",
                                    callback_data=f"chatact:prev:{token}",
                                )
                            ]
                        )
            elif atype == "add_sltp":
                sl = getattr(suggested_action, "stop_loss", None)
                tp = getattr(suggested_action, "take_profit", None)
                trail = getattr(suggested_action, "trailing_pct", None)
                if sl is not None or tp is not None or trail is not None:
                    token = self._create_pending_chat_action(
                        _PendingChatAction(
                            user_id=user_id,
                            chat_id=chat_id,
                            action_type="add_sltp",
                            symbol=symbol,
                            usdt=usdt_val,
                            stop_loss=float(sl) if sl is not None else None,
                            take_profit=float(tp) if tp is not None else None,
                            trailing_pct=float(trail) if trail is not None else None,
                        )
                    )
                    rows.append(
                        [
                            InlineKeyboardButton(
                                f"🛡 Preview Safety Net ({compact})",
                                callback_data=f"chatact:prev:{token}",
                            )
                        ]
                    )
            elif atype in ("toggle_strat", "del_strat"):
                sid = getattr(suggested_action, "strategy_id", None)
                if sid is not None and int(sid) > 0:
                    sid_int = int(sid)
                    token = self._create_pending_chat_action(
                        _PendingChatAction(
                            user_id=user_id,
                            chat_id=chat_id,
                            action_type=atype,
                            symbol=symbol,
                            usdt=usdt_val,
                            strategy_id=sid_int,
                        )
                    )
                    btn_lbl = (
                        f"⏯ Preview Toggle Strategy #{sid_int}"
                        if atype == "toggle_strat"
                        else f"🗑 Preview Delete Strategy #{sid_int}"
                    )
                    rows.append(
                        [
                            InlineKeyboardButton(
                                btn_lbl, callback_data=f"chatact:prev:{token}"
                            )
                        ]
                    )
            elif atype == "toggle_pause":
                raw_paused = getattr(suggested_action, "paused", None)
                paused_val = bool(raw_paused) if raw_paused is not None else True
                token = self._create_pending_chat_action(
                    _PendingChatAction(
                        user_id=user_id,
                        chat_id=chat_id,
                        action_type="toggle_pause",
                        symbol=symbol,
                        usdt=usdt_val,
                        paused=paused_val,
                    )
                )
                btn_lbl = (
                    "⏸ Preview Pause All Bots"
                    if paused_val
                    else "▶️ Preview Resume All Bots"
                )
                rows.append(
                    [InlineKeyboardButton(btn_lbl, callback_data=f"chatact:prev:{token}")]
                )
            elif atype == "add_watch":
                token = self._create_pending_chat_action(
                    _PendingChatAction(
                        user_id=user_id,
                        chat_id=chat_id,
                        action_type="add_watch",
                        symbol=symbol,
                        usdt=usdt_val,
                    )
                )
                rows.append(
                    [
                        InlineKeyboardButton(
                            f"⭐ Add {compact} to Watchlist",
                            callback_data=f"chatact:prev:{token}",
                        )
                    ]
                )

        rows.append(
            [
                InlineKeyboardButton("🧹 Clear Memory", callback_data="chat:clear"),
                InlineKeyboardButton("🛑 Exit Chat", callback_data="chat:off"),
            ]
        )
        return InlineKeyboardMarkup(rows)

    async def _run_chat_turn(self, user_id: int, user_text: str) -> ChatReply:
        """Gather live context, query AI chat with rolling history, and persist turn."""
        if self._ai_analyzer is None or not self._settings.has_ai_analyzer:
            raise AiAnalyzerError(
                "Cloudflare AI analyzer is not configured (set CLOUDFLARE_WORKER_URL)."
            )
        chat_ctx = await gather_chat_context(
            self._settings, self._exchange, self._storage, user_id, user_text
        )
        prior = self._storage.get_chat_history(user_id, limit=10)
        messages = [*prior, {"role": "user", "content": user_text}]
        reply = await self._ai_analyzer.chat(messages, context=chat_ctx)
        self._storage.append_chat_message(user_id, "user", user_text)
        self._storage.append_chat_message(user_id, "assistant", reply.reply)
        return reply

    async def _answer_chat_message(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
        user_id: int,
        user_text: str,
    ) -> None:
        """Reply to a user's chat message using live context and persistent memory."""
        bot = getattr(context, "bot", None)
        chat_obj = getattr(update, "effective_chat", None)
        if bot is not None and chat_obj is not None:
            try:
                await bot.send_chat_action(
                    chat_id=chat_obj.id, action=ChatAction.TYPING
                )
            except Exception:
                pass

        try:
            reply = await self._run_chat_turn(user_id, user_text)
        except (ExchangeError, AiAnalyzerError, ValueError) as exc:
            await self._reply(update, f"❌ AI Chat failed: {esc(exc)}")
            return
        except Exception as exc:
            await self._reply(update, f"❌ Could not complete AI Chat: {esc(exc)}")
            return

        chat_id = chat_obj.id if chat_obj is not None else user_id
        markup = self._build_chat_reply_markup(user_id, chat_id, reply.suggested_action)
        await self._reply(update, format_chat_reply(reply), reply_markup=markup)

    async def chat(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """Handle /chat, /chat off, /chat clear, and /chat <question>."""
        if not await self._require_auth(update):
            return
        user = update.effective_user
        if user is None:
            return

        args = [a.strip() for a in (context.args or []) if a.strip()]
        first = args[0].lower() if args else ""

        if first in ("off", "exit", "stop", "quit"):
            self._storage.set_chat_mode(user.id, False)
            await self._reply(
                update,
                "🛑 <b>AI Chat Mode paused.</b> Regular menu buttons and commands are still active.",
                reply_markup=MAIN_REPLY_KEYBOARD,
            )
            return

        if first in ("clear", "reset", "new"):
            deleted = self._storage.clear_chat_history(user.id)
            _, markup = self._build_chat_hub(user.id)
            await self._reply(
                update,
                f"🧹 Cleared <b>{deleted}</b> chat message(s). Fresh conversation ready!",
                reply_markup=markup,
            )
            return

        if args:
            await self._answer_chat_message(update, context, user.id, " ".join(args))
            return

        self._storage.set_chat_mode(user.id, True)
        text, markup = self._build_chat_hub(user.id)
        await self._reply(update, text, reply_markup=markup)

    async def on_menu_button(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """Handle persistent bottom ReplyKeyboard button taps and AI Chat free text."""
        if update.effective_message is None or not update.effective_message.text:
            return
        if not await self._require_auth(update):
            return
        user = update.effective_user
        if user is None:
            return

        label = update.effective_message.text.strip()
        menu_labels = {
            "💬 AI Chat",
            "🎛 Main Menu",
            "🤖 Expert Advisor",
            "📊 Markets & Charts",
            "💱 Quick Trade",
            "🛡 Safety & Alerts",
            "💼 Portfolio",
            "⚙️ Bots & Settings",
        }
        if label in menu_labels:
            self._awaiting_custom_amount.pop(user.id, None)
            self._stop_live_refresh(user.id)
        else:
            pending_in = self._awaiting_custom_amount.get(user.id)
            if pending_in is not None:
                if time.time() > pending_in.expires_at:
                    self._awaiting_custom_amount.pop(user.id, None)
                else:
                    await self._handle_custom_amount_input(update, user.id, label)
                    return

        if label == "💬 AI Chat":
            self._storage.set_chat_mode(user.id, True)
            text, markup = self._build_chat_hub(user.id)
            await self._reply(update, text, reply_markup=markup)
            return
        if label == "🎛 Main Menu":
            text, markup = await self._build_dashboard_view(user.id, live_refresh=True)
            sent = await self._reply(update, text, reply_markup=markup)
            self._start_live_dashboard(
                getattr(context, "bot", None),
                getattr(sent, "chat_id", None),
                getattr(sent, "message_id", None),
                user.id,
            )
        elif label == "🤖 Expert Advisor":
            text, markup = self._build_ea_submenu(user.id)
            await self._reply(update, text, reply_markup=markup)
        elif label == "📊 Markets & Charts":
            text, markup = await self._build_markets_submenu(user.id, live_refresh=True)
            sent = await self._reply(update, text, reply_markup=markup)
            self._start_live_markets(
                getattr(context, "bot", None),
                getattr(sent, "chat_id", None),
                getattr(sent, "message_id", None),
                user.id,
            )
        elif label == "💱 Quick Trade":
            text, markup = await self._build_trade_submenu(user.id)
            await self._reply(update, text, reply_markup=markup)
        elif label == "🛡 Safety & Alerts":
            text, markup = self._build_safety_submenu(user.id)
            await self._reply(update, text, reply_markup=markup)
        elif label == "💼 Portfolio":
            try:
                text, markup = await self._build_portfolio_submenu(user.id)
                await self._reply(update, text, reply_markup=markup)
            except ExchangeError as exc:
                await self._reply(update, f"❌ {esc(exc)}")
        elif label == "⚙️ Bots & Settings":
            text, markup = self._build_settings_submenu(user.id)
            await self._reply(update, text, reply_markup=markup)
        elif self._storage.is_chat_mode(user.id):
            await self._answer_chat_message(update, context, user.id, label)

    # ------------------------------------------------------------------
    # Manual Trading & Account Commands
    # ------------------------------------------------------------------
    async def balance(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /balance."""
        del context
        if not await self._require_auth(update):
            return
        try:
            snapshot = await self._exchange.get_balances()
            await self._reply(update, format_balances(snapshot, self._settings.mode_label))
        except ExchangeError as exc:
            await self._reply(update, f"❌ {esc(exc)}")

    async def buy(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /buy <SYMBOL> <AMOUNT> [PRICE]."""
        await self._handle_order_command(update, context, side="buy")

    async def sell(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /sell <SYMBOL> <AMOUNT> [PRICE]."""
        await self._handle_order_command(update, context, side="sell")

    async def _handle_order_command(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
        side: Literal["buy", "sell"],
    ) -> None:
        if not await self._require_auth(update):
            return
        user = update.effective_user
        if user is None:
            return

        args = context.args or []
        if len(args) < 2 or len(args) > 3:
            await self._reply(
                update,
                f"Usage: <code>/{side} &lt;symbol&gt; &lt;amount&gt; [limit_price]</code>\n"
                f"Examples:\n"
                f"• <code>/{side} BTC 0.001</code>\n"
                f"• <code>/{side} BTC 50usdt</code>\n"
                f"• <code>/{side} BTC 0.001 60000</code>",
            )
            return

        raw_symbol, raw_amount = args[0], args[1]
        limit_price: float | None = None
        if len(args) == 3:
            try:
                limit_price = float(args[2])
            except ValueError:
                await self._reply(update, f"❌ Invalid limit price: <code>{esc(args[2])}</code>")
                return

        try:
            preview = await self._exchange.preview_order(
                raw_symbol=raw_symbol,
                side=side,
                raw_amount=raw_amount,
                limit_price=limit_price,
            )
        except ExchangeError as exc:
            await self._reply(update, f"❌ {esc(exc)}")
            return

        token = self._pending_orders.create(user.id, preview)
        keyboard = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("✅ Confirm", callback_data=f"ok:{token}"),
                    InlineKeyboardButton("❌ Cancel", callback_data=f"no:{token}"),
                ]
            ]
        )
        await self._reply(
            update,
            format_order_preview(preview, self._settings.mode_label),
            reply_markup=keyboard,
        )

    async def orders(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /orders [SYMBOL]."""
        if not await self._require_auth(update):
            return
        args = context.args or []
        raw_symbol = args[0] if args else None
        try:
            open_orders = await self._exchange.get_open_orders(raw_symbol)
        except ExchangeError as exc:
            await self._reply(update, f"❌ {esc(exc)}")
            return

        buttons: list[list[InlineKeyboardButton]] = []
        for o in open_orders[:10]:
            compact_symbol = o.symbol.replace("/", "")
            cb_data = f"cx:{compact_symbol}:{o.order_id}"
            if len(cb_data.encode("utf-8")) <= 64:
                buttons.append(
                    [
                        InlineKeyboardButton(
                            f"❌ Cancel {o.symbol} #{o.order_id}",
                            callback_data=cb_data,
                        )
                    ]
                )

        markup = InlineKeyboardMarkup(buttons) if buttons else None
        await self._reply(update, format_open_orders(open_orders), reply_markup=markup)

    async def cancel(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /cancel <ORDER_ID> [SYMBOL]."""
        if not await self._require_auth(update):
            return
        args = context.args or []
        if not args or len(args) > 2:
            await self._reply(
                update,
                "Usage: <code>/cancel &lt;order_id&gt; [symbol]</code>",
            )
            return
        order_id = args[0]
        raw_symbol = args[1] if len(args) == 2 else None
        try:
            res = await self._exchange.cancel_order(order_id, raw_symbol)
            symbol = res.get("symbol") or raw_symbol or ""
            await self._reply(
                update,
                f"🗑 Order <code>#{esc(order_id)}</code> ({esc(symbol)}) cancelled.",
            )
        except ExchangeError as exc:
            await self._reply(update, f"❌ {esc(exc)}")

    async def cancelall(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /cancelall [SYMBOL] with confirmation button."""
        if not await self._require_auth(update):
            return
        user = update.effective_user
        if user is None:
            return
        args = context.args or []
        raw_symbol = args[0] if args else None
        try:
            norm_sym = self._exchange.normalize_symbol(raw_symbol) if raw_symbol else None
            open_orders = await self._exchange.get_open_orders(norm_sym)
        except ExchangeError as exc:
            await self._reply(update, f"❌ {esc(exc)}")
            return

        if not open_orders:
            await self._reply(update, "📭 No open orders to cancel.")
            return

        token = secrets.token_hex(4)
        self._pending_cancel_all[token] = (user.id, norm_sym)
        scope = norm_sym or "ALL pairs"
        markup = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton(
                        f"🗑 Confirm Cancel ({len(open_orders)})",
                        callback_data=f"ca:{token}",
                    ),
                    InlineKeyboardButton("❌ Keep Orders", callback_data="no:ca"),
                ]
            ]
        )
        await self._reply(
            update,
            f"⚠️ Cancel <b>{len(open_orders)}</b> open order(s) for <b>{esc(scope)}</b>?",
            reply_markup=markup,
        )

    async def history(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /history [SYMBOL]."""
        if not await self._require_auth(update):
            return
        args = context.args or []
        raw_symbol = args[0] if args else f"BTC/{self._settings.default_quote}"
        try:
            symbol = self._exchange.normalize_symbol(raw_symbol)
            trades = await self._exchange.get_recent_trades(symbol, limit=5)
            await self._reply(update, format_trades(symbol, trades))
        except ExchangeError as exc:
            await self._reply(update, f"❌ {esc(exc)}")

    # ------------------------------------------------------------------
    # Risk Rules: SL/TP & Trailing Stop
    # ------------------------------------------------------------------
    async def sltp(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /sltp <SYMBOL> <AMOUNT> <SL_PRICE> [TP_PRICE]."""
        if not await self._require_auth(update):
            return
        user = update.effective_user
        chat = update.effective_chat
        if user is None or chat is None:
            return

        args = context.args or []
        if len(args) < 3 or len(args) > 4:
            await self._reply(
                update,
                "Usage: <code>/sltp &lt;symbol&gt; &lt;amount&gt; &lt;sl_price&gt; [tp_price]</code>\n"
                "Example: <code>/sltp BTC 0.001 58000 72000</code>",
            )
            return

        try:
            symbol = self._exchange.normalize_symbol(args[0])
            amount = float(args[1])
            sl_price = float(args[2])
            tp_price = float(args[3]) if len(args) == 4 else None
            if amount <= 0 or sl_price <= 0 or (tp_price is not None and tp_price <= 0):
                raise ValueError("Amount and prices must be positive.")

            ticker = await self._exchange.get_ticker(symbol)
            if sl_price >= ticker.last:
                await self._reply(
                    update,
                    f"❌ Stop-loss ({fmt_num(sl_price)}) must be below current price ({fmt_num(ticker.last)}).",
                )
                return
            if tp_price is not None and tp_price <= ticker.last:
                await self._reply(
                    update,
                    f"❌ Take-profit ({fmt_num(tp_price)}) must be above current price ({fmt_num(ticker.last)}).",
                )
                return
        except (ExchangeError, ValueError) as exc:
            await self._reply(update, f"❌ {esc(exc)}")
            return

        rule = self._storage.add_sl_tp(
            user_id=user.id,
            chat_id=chat.id,
            symbol=symbol,
            amount=amount,
            stop_loss=sl_price,
            take_profit=tp_price,
        )
        tp_text = f" | TP: <code>{esc(fmt_num(tp_price))}</code>" if tp_price else ""
        await self._reply(
            update,
            f"🛡 <b>SL/TP Rule #{rule.id} Active</b>\n"
            f"<b>{esc(symbol)}</b> qty <code>{esc(fmt_num(amount))}</code>\n"
            f"SL: <code>{esc(fmt_num(sl_price))}</code>{tp_text}",
        )

    async def trail(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /trail <SYMBOL> <AMOUNT> <TRAIL_PCT> [TP_PRICE]."""
        if not await self._require_auth(update):
            return
        user = update.effective_user
        chat = update.effective_chat
        if user is None or chat is None:
            return

        args = context.args or []
        if len(args) < 3 or len(args) > 4:
            await self._reply(
                update,
                "Usage: <code>/trail &lt;symbol&gt; &lt;amount&gt; &lt;trail_pct&gt; [tp_price]</code>\n"
                "Example: <code>/trail BTC 0.001 5</code> (5% trailing stop)",
            )
            return

        try:
            symbol = self._exchange.normalize_symbol(args[0])
            amount = float(args[1])
            trail_pct = float(args[2].rstrip("%"))
            tp_price = float(args[3]) if len(args) == 4 else None
            if amount <= 0:
                raise ValueError("Amount must be positive.")
            if not (0.1 <= trail_pct <= 50.0):
                raise ValueError("Trailing percentage must be between 0.1 and 50.")
            ticker = await self._exchange.get_ticker(symbol)
            if tp_price is not None and tp_price <= ticker.last:
                raise ValueError(
                    f"Take-profit ({fmt_num(tp_price)}) must be above current price ({fmt_num(ticker.last)})."
                )
        except (ExchangeError, ValueError) as exc:
            await self._reply(update, f"❌ {esc(exc)}")
            return

        rule = self._storage.add_sl_tp(
            user_id=user.id,
            chat_id=chat.id,
            symbol=symbol,
            amount=amount,
            take_profit=tp_price,
            trailing_pct=trail_pct,
            highest_price=ticker.last,
        )
        initial_stop = ticker.last * (1.0 - trail_pct / 100.0)
        await self._reply(
            update,
            f"🛡 <b>Trailing Stop #{rule.id} Active</b>\n"
            f"<b>{esc(symbol)}</b> qty <code>{esc(fmt_num(amount))}</code> | Trail: <code>{trail_pct:g}%</code>\n"
            f"Peak: <code>{esc(fmt_num(ticker.last))}</code> → Initial Stop: <code>{esc(fmt_num(initial_stop))}</code>",
        )

    async def rules(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /rules to list active SL/TP rules."""
        del context
        if not await self._require_auth(update):
            return
        user = update.effective_user
        if user is None:
            return
        text, markup = self._build_rules_view(user.id)
        await self._reply(update, text, reply_markup=markup)

    def _build_rules_view(
        self, user_id: int
    ) -> tuple[str, InlineKeyboardMarkup | None]:
        active_rules = self._storage.list_sl_tp(user_id=user_id, active_only=True)
        buttons = [
            [InlineKeyboardButton(f"🗑 Delete #{r.id} ({r.symbol})", callback_data=f"delrule:{r.id}")]
            for r in active_rules[:10]
        ]
        markup = InlineKeyboardMarkup(buttons) if buttons else None
        return format_sl_tp_rules(active_rules), markup

    # ------------------------------------------------------------------
    # Alerts: Price & RSI
    # ------------------------------------------------------------------
    async def alert(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /alert <SYMBOL> <above|below> <PRICE>."""
        if not await self._require_auth(update):
            return
        user = update.effective_user
        chat = update.effective_chat
        if user is None or chat is None:
            return

        args = context.args or []
        if len(args) != 3 or args[1].lower() not in ("above", "below"):
            await self._reply(
                update,
                "Usage: <code>/alert &lt;symbol&gt; &lt;above|below&gt; &lt;price&gt;</code>\n"
                "Example: <code>/alert BTC above 70000</code>",
            )
            return

        try:
            symbol = self._exchange.normalize_symbol(args[0])
            direction: Literal["above", "below"] = args[1].lower()  # type: ignore[assignment]
            target = float(args[2])
            if target <= 0:
                raise ValueError("Target price must be positive.")
        except (ExchangeError, ValueError) as exc:
            await self._reply(update, f"❌ {esc(exc)}")
            return

        rule = self._storage.add_alert(
            user_id=user.id,
            chat_id=chat.id,
            alert_type="price",
            symbol=symbol,
            direction=direction,
            target=target,
        )
        await self._reply(
            update,
            f"🔔 Price Alert <code>#{rule.id}</code> created: "
            f"<b>{esc(symbol)}</b> {esc(direction)} <code>{esc(fmt_num(target))}</code>",
        )

    async def rsialert(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /rsialert <SYMBOL> <above|below> <LEVEL> [timeframe]."""
        if not await self._require_auth(update):
            return
        user = update.effective_user
        chat = update.effective_chat
        if user is None or chat is None:
            return

        args = context.args or []
        if len(args) not in (3, 4) or args[1].lower() not in ("above", "below"):
            await self._reply(
                update,
                "Usage: <code>/rsialert &lt;symbol&gt; &lt;above|below&gt; &lt;level&gt; [timeframe]</code>\n"
                "Example: <code>/rsialert BTC below 30 15m</code>",
            )
            return

        timeframe = args[3].lower() if len(args) == 4 else "15m"
        try:
            symbol = self._exchange.normalize_symbol(args[0])
            direction: Literal["above", "below"] = args[1].lower()  # type: ignore[assignment]
            level = float(args[2])
            if not (1.0 <= level <= 99.0):
                raise ValueError("RSI level must be between 1 and 99.")
            await self._exchange.get_ohlcv(symbol, timeframe=timeframe, limit=20)
        except (ExchangeError, ValueError) as exc:
            await self._reply(update, f"❌ {esc(exc)}")
            return

        rule = self._storage.add_alert(
            user_id=user.id,
            chat_id=chat.id,
            alert_type="rsi",
            symbol=symbol,
            direction=direction,
            target=level,
            timeframe=timeframe,
        )
        await self._reply(
            update,
            f"📊 RSI Alert <code>#{rule.id}</code> created: "
            f"<b>{esc(symbol)}</b> ({esc(timeframe)}) RSI {esc(direction)} <code>{level:g}</code>",
        )

    async def alerts(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /alerts to list active alerts."""
        del context
        if not await self._require_auth(update):
            return
        user = update.effective_user
        if user is None:
            return
        text, markup = self._build_alerts_view(user.id)
        await self._reply(update, text, reply_markup=markup)

    def _build_alerts_view(
        self, user_id: int
    ) -> tuple[str, InlineKeyboardMarkup | None]:
        active = self._storage.list_alerts(user_id=user_id, active_only=True)
        buttons = [
            [InlineKeyboardButton(f"🗑 Delete #{a.id} ({a.symbol})", callback_data=f"delalt:{a.id}")]
            for a in active[:10]
        ]
        markup = InlineKeyboardMarkup(buttons) if buttons else None
        return format_alerts(active), markup

    # ------------------------------------------------------------------
    # Automation: DCA, Strategies, PnL, Digest, Kill Switch
    # ------------------------------------------------------------------
    async def dca(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /dca <add|list|toggle|del> ..."""
        if not await self._require_auth(update):
            return
        user = update.effective_user
        chat = update.effective_chat
        if user is None or chat is None:
            return

        args = context.args or []
        if not args or args[0].lower() == "list":
            text, markup = self._build_dca_view(user.id)
            await self._reply(update, text, reply_markup=markup)
            return

        sub = args[0].lower()
        if sub == "add":
            if len(args) != 4:
                await self._reply(
                    update,
                    "Usage: <code>/dca add &lt;symbol&gt; &lt;usdt&gt; &lt;interval&gt;</code>\n"
                    "Example: <code>/dca add BTC 25 1d</code>",
                )
                return
            try:
                symbol = self._exchange.normalize_symbol(args[1])
                usdt_amount = float(args[2])
                if usdt_amount <= 0:
                    raise ValueError("USDT amount must be positive.")
                if usdt_amount > self._settings.max_order_usdt:
                    raise ValueError(
                        f"DCA amount ({usdt_amount:.2f}) exceeds MAX_ORDER_USDT ({self._settings.max_order_usdt:.2f})."
                    )
                interval_min = parse_interval_minutes(args[3])
            except (ExchangeError, ValueError) as exc:
                await self._reply(update, f"❌ {esc(exc)}")
                return

            plan = self._storage.add_dca(
                user_id=user.id,
                chat_id=chat.id,
                symbol=symbol,
                usdt_amount=usdt_amount,
                interval_minutes=interval_min,
            )
            await self._reply(
                update,
                f"🔄 <b>DCA Plan #{plan.id} Created</b>\n"
                f"<b>{esc(symbol)}</b> — <code>{usdt_amount:g} USDT</code> every <code>{esc(args[3])}</code>\n"
                "First buy will execute on the next engine tick.",
            )
            return

        if sub in ("toggle", "del") and len(args) == 2:
            try:
                plan_id = int(args[1])
            except ValueError:
                await self._reply(update, "❌ Plan ID must be an integer.")
                return
            if sub == "toggle":
                new_state = self._storage.toggle_dca(plan_id, user.id)
                if new_state is None:
                    await self._reply(update, f"❌ DCA plan #{plan_id} not found.")
                else:
                    await self._reply(
                        update,
                        f"🔄 DCA plan <code>#{plan_id}</code> is now {'🟢 ON' if new_state else '⏸ OFF'}.",
                    )
            else:
                deleted = self._storage.delete_dca(plan_id, user.id)
                await self._reply(
                    update,
                    f"🗑 DCA plan <code>#{plan_id}</code> deleted."
                    if deleted
                    else f"❌ DCA plan #{plan_id} not found.",
                )
            return

        await self._reply(
            update,
            "Usage:\n"
            "• <code>/dca add &lt;symbol&gt; &lt;usdt&gt; &lt;15m|1h|4h|1d|1w&gt;</code>\n"
            "• <code>/dca list</code>\n"
            "• <code>/dca toggle &lt;id&gt;</code>\n"
            "• <code>/dca del &lt;id&gt;</code>",
        )

    def _build_dca_view(
        self, user_id: int
    ) -> tuple[str, InlineKeyboardMarkup | None]:
        plans = self._storage.list_dca(user_id=user_id, enabled_only=False)
        buttons = [
            [
                InlineKeyboardButton(
                    f"{'⏸ Pause' if p.enabled else '▶️ Resume'} #{p.id}",
                    callback_data=f"tgdca:{p.id}",
                ),
                InlineKeyboardButton(f"🗑 Del #{p.id}", callback_data=f"deldca:{p.id}"),
            ]
            for p in plans[:6]
        ]
        markup = InlineKeyboardMarkup(buttons) if buttons else None
        return format_dca_plans(plans), markup

    async def strat(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /strat <ema|grid|list|toggle|del> ..."""
        if not await self._require_auth(update):
            return
        user = update.effective_user
        chat = update.effective_chat
        if user is None or chat is None:
            return

        args = context.args or []
        if not args or args[0].lower() == "list":
            text, markup = self._build_strat_view(user.id)
            await self._reply(update, text, reply_markup=markup)
            return

        sub = args[0].lower()
        if sub == "ema":
            if len(args) not in (4, 5):
                await self._reply(
                    update,
                    "Usage: <code>/strat ema &lt;symbol&gt; &lt;tf&gt; &lt;usdt&gt; [auto|notify]</code>\n"
                    "Example: <code>/strat ema BTC 15m 25 notify</code>",
                )
                return
            mode_arg = args[4].lower() if len(args) == 5 else "notify"
            if mode_arg not in ("auto", "notify"):
                await self._reply(update, "❌ Mode must be 'auto' or 'notify'.")
                return
            try:
                symbol = self._exchange.normalize_symbol(args[1])
                tf = args[2].lower()
                usdt_amt = float(args[3])
                if usdt_amt <= 0 or usdt_amt > self._settings.max_order_usdt:
                    raise ValueError(
                        f"USDT amount must be > 0 and <= MAX_ORDER_USDT ({self._settings.max_order_usdt:.2f})."
                    )
                await self._exchange.get_ohlcv(symbol, timeframe=tf, limit=20)
            except (ExchangeError, ValueError) as exc:
                await self._reply(update, f"❌ {esc(exc)}")
                return

            strat_cfg = self._storage.add_strategy(
                user_id=user.id,
                chat_id=chat.id,
                strategy_type="ema_rsi",
                symbol=symbol,
                timeframe=tf,
                params={"usdt_amount": usdt_amt},
                auto_trade=(mode_arg == "auto"),
            )
            await self._reply(
                update,
                f"🤖 <b>EMA/RSI Strategy #{strat_cfg.id} Created</b>\n"
                f"<b>{esc(symbol)}</b> ({esc(tf)}) | Size: <code>{usdt_amt:g} USDT</code> | "
                f"Mode: <b>{mode_arg.upper()}</b>",
            )
            return

        if sub == "grid":
            if len(args) != 6:
                await self._reply(
                    update,
                    "Usage: <code>/strat grid &lt;symbol&gt; &lt;lower&gt; &lt;upper&gt; &lt;levels&gt; &lt;usdt_per_grid&gt;</code>\n"
                    "Example: <code>/strat grid BTC 58000 66000 5 25</code>",
                )
                return
            try:
                symbol = self._exchange.normalize_symbol(args[1])
                lower = float(args[2])
                upper = float(args[3])
                levels = int(args[4])
                usdt_per_grid = float(args[5])
                if lower <= 0 or upper <= lower:
                    raise ValueError("Require 0 < lower < upper.")
                if not (2 <= levels <= 50):
                    raise ValueError("Grid levels must be between 2 and 50.")
                if usdt_per_grid <= 0 or usdt_per_grid > self._settings.max_order_usdt:
                    raise ValueError(
                        f"USDT per grid must be > 0 and <= MAX_ORDER_USDT ({self._settings.max_order_usdt:.2f})."
                    )
            except (ExchangeError, ValueError) as exc:
                await self._reply(update, f"❌ {esc(exc)}")
                return

            strat_cfg = self._storage.add_strategy(
                user_id=user.id,
                chat_id=chat.id,
                strategy_type="grid",
                symbol=symbol,
                timeframe="tick",
                params={
                    "lower": lower,
                    "upper": upper,
                    "levels": levels,
                    "usdt_per_grid": usdt_per_grid,
                    "last_idx": None,
                },
                auto_trade=True,
            )
            await self._reply(
                update,
                f"🤖 <b>Grid Strategy #{strat_cfg.id} Created</b>\n"
                f"<b>{esc(symbol)}</b> range <code>{esc(fmt_num(lower))}</code>–<code>{esc(fmt_num(upper))}</code> "
                f"({levels} levels × <code>{usdt_per_grid:g} USDT</code>)",
            )
            return

        if sub in ("bb", "breakout", "macd"):
            if len(args) not in (4, 5):
                await self._reply(
                    update,
                    f"Usage: <code>/strat {sub} &lt;symbol&gt; &lt;tf&gt; &lt;usdt&gt; [auto|notify]</code>\n"
                    f"Example: <code>/strat {sub} BTC 1h 30 notify</code>",
                )
                return
            mode_arg = args[4].lower() if len(args) == 5 else "notify"
            if mode_arg not in ("auto", "notify"):
                await self._reply(update, "❌ Mode must be 'auto' or 'notify'.")
                return
            try:
                symbol = self._exchange.normalize_symbol(args[1])
                tf = args[2].lower()
                usdt_amt = float(args[3])
                if usdt_amt <= 0 or usdt_amt > self._settings.max_order_usdt:
                    raise ValueError(
                        f"USDT amount must be > 0 and <= MAX_ORDER_USDT ({self._settings.max_order_usdt:.2f})."
                    )
                await self._exchange.get_ohlcv(symbol, timeframe=tf, limit=25)
            except (ExchangeError, ValueError) as exc:
                await self._reply(update, f"❌ {esc(exc)}")
                return

            stype_map = {
                "bb": ("bb_bounce", "Bollinger Bounce"),
                "breakout": ("breakout", "Volume Breakout"),
                "macd": ("macd", "MACD Trend"),
            }
            stype_key, label = stype_map[sub]
            params: dict[str, Any] = {"usdt_amount": usdt_amt}
            if stype_key == "breakout":
                params["vol_mult"] = 1.5
            strat_cfg = self._storage.add_strategy(
                user_id=user.id,
                chat_id=chat.id,
                strategy_type=stype_key,  # type: ignore[arg-type]
                symbol=symbol,
                timeframe=tf,
                params=params,
                auto_trade=(mode_arg == "auto"),
            )
            await self._reply(
                update,
                f"🤖 <b>{label} #{strat_cfg.id} Created</b>\n"
                f"<b>{esc(symbol)}</b> ({esc(tf)}) | Size: <code>{usdt_amt:g} USDT</code> | "
                f"Mode: <b>{mode_arg.upper()}</b>",
            )
            return

        if sub == "dip":
            if len(args) not in (4, 5):
                await self._reply(
                    update,
                    "Usage: <code>/strat dip &lt;symbol&gt; &lt;drop_pct&gt; &lt;usdt&gt; [auto|notify]</code>\n"
                    "Example: <code>/strat dip SOL 5 30 notify</code>",
                )
                return
            mode_arg = args[4].lower() if len(args) == 5 else "notify"
            if mode_arg not in ("auto", "notify"):
                await self._reply(update, "❌ Mode must be 'auto' or 'notify'.")
                return
            try:
                symbol = self._exchange.normalize_symbol(args[1])
                drop_pct = float(args[2])
                usdt_amt = float(args[3])
                if not (0.5 <= drop_pct <= 50.0):
                    raise ValueError("Drop percentage must be between 0.5 and 50.")
                if usdt_amt <= 0 or usdt_amt > self._settings.max_order_usdt:
                    raise ValueError(
                        f"USDT amount must be > 0 and <= MAX_ORDER_USDT ({self._settings.max_order_usdt:.2f})."
                    )
            except (ExchangeError, ValueError) as exc:
                await self._reply(update, f"❌ {esc(exc)}")
                return

            strat_cfg = self._storage.add_strategy(
                user_id=user.id,
                chat_id=chat.id,
                strategy_type="dip_buy",
                symbol=symbol,
                timeframe="tick",
                params={"drop_pct": drop_pct, "usdt_amount": usdt_amt},
                auto_trade=(mode_arg == "auto"),
            )
            await self._reply(
                update,
                f"📉 <b>Dip Buyer #{strat_cfg.id} Created</b>\n"
                f"<b>{esc(symbol)}</b> (-{drop_pct:g}% dip) | Size: <code>{usdt_amt:g} USDT</code> | "
                f"Mode: <b>{mode_arg.upper()}</b>",
            )
            return

        if sub == "ladder":
            if len(args) not in (5, 6):
                await self._reply(
                    update,
                    "Usage: <code>/strat ladder &lt;symbol&gt; &lt;tp1%&gt; &lt;tp2%&gt; &lt;trail%&gt; [auto|notify]</code>\n"
                    "Example: <code>/strat ladder SOL 5 10 5 notify</code>",
                )
                return
            mode_arg = args[5].lower() if len(args) == 6 else "notify"
            if mode_arg not in ("auto", "notify"):
                await self._reply(update, "❌ Mode must be 'auto' or 'notify'.")
                return
            try:
                symbol = self._exchange.normalize_symbol(args[1])
                tp1_pct = float(args[2])
                tp2_pct = float(args[3])
                trail_pct = float(args[4])
                if tp1_pct <= 0 or tp2_pct <= tp1_pct:
                    raise ValueError("Require 0 < tp1% < tp2%.")
                if not (1.0 <= trail_pct <= 30.0):
                    raise ValueError("Trail % must be between 1 and 30.")
                ticker = await self._exchange.get_ticker(symbol)
            except (ExchangeError, ValueError) as exc:
                await self._reply(update, f"❌ {esc(exc)}")
                return

            strat_cfg = self._storage.add_strategy(
                user_id=user.id,
                chat_id=chat.id,
                strategy_type="tp_ladder",
                symbol=symbol,
                timeframe="tick",
                params={
                    "entry_price": ticker.last,
                    "highest_price": ticker.last,
                    "tp1_pct": tp1_pct,
                    "tp2_pct": tp2_pct,
                    "trail_pct": trail_pct,
                    "step": 0,
                },
                auto_trade=(mode_arg == "auto"),
            )
            await self._reply(
                update,
                f"🪜 <b>TP Ladder #{strat_cfg.id} Created</b>\n"
                f"<b>{esc(symbol)}</b> (+{tp1_pct:g}% / +{tp2_pct:g}% / {trail_pct:g}% trail) "
                f"from <code>${esc(fmt_num(ticker.last))}</code> | Mode: <b>{mode_arg.upper()}</b>",
            )
            return

        if sub in ("toggle", "del") and len(args) == 2:
            try:
                strat_id = int(args[1])
            except ValueError:
                await self._reply(update, "❌ Strategy ID must be an integer.")
                return
            if sub == "toggle":
                new_state = self._storage.toggle_strategy(strat_id, user.id)
                if new_state is None:
                    await self._reply(update, f"❌ Strategy #{strat_id} not found.")
                else:
                    await self._reply(
                        update,
                        f"🤖 Strategy <code>#{strat_id}</code> is now {'🟢 ON' if new_state else '⏸ OFF'}.",
                    )
            else:
                deleted = self._storage.delete_strategy(strat_id, user.id)
                await self._reply(
                    update,
                    f"🗑 Strategy <code>#{strat_id}</code> deleted."
                    if deleted
                    else f"❌ Strategy #{strat_id} not found.",
                )
            return

        await self._reply(
            update,
            "Usage:\n"
            "• <code>/strat dip &lt;sym&gt; &lt;drop%&gt; &lt;usdt&gt; [auto|notify]</code>\n"
            "• <code>/strat bb|breakout|macd|ema &lt;sym&gt; &lt;tf&gt; &lt;usdt&gt; [auto|notify]</code>\n"
            "• <code>/strat ladder &lt;sym&gt; &lt;tp1%&gt; &lt;tp2%&gt; &lt;trail%&gt; [auto|notify]</code>\n"
            "• <code>/strat grid &lt;sym&gt; &lt;lower&gt; &lt;upper&gt; &lt;levels&gt; &lt;usdt&gt;</code>\n"
            "• <code>/strat list | toggle &lt;id&gt; | del &lt;id&gt;</code>",
        )

    def _build_strat_view(
        self, user_id: int
    ) -> tuple[str, InlineKeyboardMarkup | None]:
        strats = self._storage.list_strategies(user_id=user_id, enabled_only=False)
        buttons = [
            [
                InlineKeyboardButton(
                    f"{'⏸ Pause' if s.enabled else '▶️ Resume'} #{s.id}",
                    callback_data=f"tgstr:{s.id}",
                ),
                InlineKeyboardButton(f"🗑 Del #{s.id}", callback_data=f"delstr:{s.id}"),
            ]
            for s in strats[:6]
        ]
        markup = InlineKeyboardMarkup(buttons) if buttons else None
        return format_strategies(strats), markup

    async def pnl(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /pnl to display realized & unrealized PnL from the trade journal."""
        del context
        if not await self._require_auth(update):
            return
        user = update.effective_user
        if user is None:
            return
        text = await self._build_pnl_text(user.id)
        await self._reply(update, text)

    async def _build_pnl_text(self, user_id: int) -> str:
        journal = self._storage.list_journal(user_id, limit=500)
        syms = sorted({j.symbol for j in journal})
        tickers = await self._exchange.get_tickers_batch(syms) if syms else {}
        live_prices = {s: t.last for s, t in tickers.items()}
        report = self._storage.compute_pnl(user_id, live_prices)
        return format_pnl(report, self._settings.mode_label)

    async def digest(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /digest <HH:MM|off> for daily UTC portfolio summaries."""
        if not await self._require_auth(update):
            return
        user = update.effective_user
        chat = update.effective_chat
        if user is None or chat is None:
            return
        args = context.args or []
        if len(args) != 1:
            await self._reply(update, "Usage: <code>/digest 08:00</code> (UTC) or <code>/digest off</code>")
            return

        arg = args[0].strip().lower()
        if arg == "off":
            cleared = self._storage.clear_digest(user.id)
            await self._reply(
                update,
                "🔕 Daily digest disabled." if cleared else "Daily digest was not enabled.",
            )
            return

        try:
            hh, mm = arg.split(":", 1)
            hour, minute = int(hh), int(mm)
            if not (0 <= hour <= 23 and 0 <= minute <= 59):
                raise ValueError
        except ValueError:
            await self._reply(update, "❌ Invalid time. Use <code>HH:MM</code> in 24h UTC (e.g. <code>08:30</code>).")
            return

        self._storage.set_digest(user.id, chat.id, hour, minute)
        await self._reply(
            update,
            f"🗞 Daily portfolio digest scheduled for <code>{hour:02d}:{minute:02d} UTC</code>.",
        )

    async def pause(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /pause emergency kill switch for automated trading."""
        del context
        if not await self._require_auth(update):
            return
        self._storage.set_trading_paused(True)
        await self._reply(
            update,
            "⏸ <b>Automated trading PAUSED.</b>\n"
            "DCA and automated strategy entries are halted (SL/TP protective exits remain active).\n"
            "Send /resume to re-enable.",
        )

    async def resume(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /resume to re-enable automated trading."""
        del context
        if not await self._require_auth(update):
            return
        self._storage.set_trading_paused(False)
        await self._reply(update, "▶️ <b>Automated trading RESUMED.</b>")

    # ------------------------------------------------------------------
    # Inline Button Callback Router
    # ------------------------------------------------------------------
    async def on_callback(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """Handle inline confirmation/cancellation and dashboard button clicks."""
        query = update.callback_query
        if query is None:
            return
        await query.answer()

        user = update.effective_user
        allowed = self._settings.allowed_user_ids
        if user is None or not allowed or user.id not in allowed:
            await self._safe_edit(query, "⛔ Unauthorized.")
            return

        self._stop_live_refresh(user.id)
        data = query.data or ""
        parts = data.split(":", 2)
        action = parts[0]

        if action == "ok" and len(parts) == 2:
            await self._cb_confirm_order(query, user.id, parts[1])
            return

        if action == "no" and len(parts) == 2:
            token = parts[1]
            if token == "ca":
                await self._safe_edit(query, "❌ Cancel-all aborted.")
                return
            if token == "ea":
                await self._safe_edit(query, "❌ Expert Advisor trade cancelled.")
                return
            try:
                self._pending_orders.discard(token, user.id)
            except PermissionError as exc:
                await self._safe_edit(query, f"⛔ {esc(exc)}")
                return
            await self._safe_edit(query, "❌ Order cancelled.")
            return

        if action == "ca" and len(parts) == 2:
            await self._cb_confirm_cancel_all(query, user.id, parts[1])
            return

        if action == "cx" and len(parts) == 3:
            compact_symbol, order_id = parts[1], parts[2]
            try:
                res = await self._exchange.cancel_order(order_id, compact_symbol)
                symbol = res.get("symbol") or compact_symbol
                await self._safe_edit(
                    query,
                    f"🗑 Order <code>#{esc(order_id)}</code> ({esc(symbol)}) cancelled.",
                )
            except ExchangeError as exc:
                await self._safe_edit(query, f"❌ Cancel failed: {esc(exc)}")
            return

        if action == "menu":
            await self._cb_menu(query, user.id, parts, context=context)
            return

        if action == "homechart":
            await self._cb_homechart(query, context, user.id, parts)
            return

        if action == "sub":
            await self._cb_sub(query, context, user.id, parts)
            return

        if action == "chat":
            await self._cb_chat(query, context, user.id, parts)
            return

        if action == "chatact" and len(parts) == 3:
            await self._cb_chat_action(query, user.id, parts)
            return

        if action == "camt":
            await self._cb_custom_amount(query, user.id, parts)
            return

        if action == "bstore":
            await self._cb_bot_store(query, user.id, parts)
            return

        if action == "qb" and len(parts) == 3:
            await self._cb_quick_buy(query, user.id, parts[1], parts[2])
            return

        if action == "qs" and len(parts) == 3:
            await self._cb_quick_sell(query, user.id, parts[1], parts[2])
            return

        if action == "ta" and len(parts) == 3:
            await self._cb_ta_timeframe(query, parts[1], parts[2])
            return

        if action == "book" and len(parts) == 2:
            await self._cb_book(query, parts[1])
            return

        if action == "ai" and len(parts) == 3:
            await self._cb_ai(query, user.id, parts[1], parts[2], include_ea=False)
            return

        if action == "ea" and len(parts) == 3:
            await self._cb_ai(query, user.id, parts[1], parts[2], include_ea=True)
            return

        if action == "eabuy" and len(parts) == 2:
            await self._cb_ea_preview_trade(query, user.id, parts[1], side="buy")
            return

        if action == "easell" and len(parts) == 2:
            await self._cb_ea_preview_trade(query, user.id, parts[1], side="sell")
            return

        if action == "eaok" and len(parts) == 2:
            await self._cb_ea_execute(query, user.id, parts[1])
            return

        if action == "easl" and len(parts) == 2:
            await self._cb_ea_set_sltp(query, user.id, parts[1])
            return

        if action == "eastart" and len(parts) == 3:
            await self._cb_ea_start_auto(query, user.id, parts[1], parts[2])
            return

        if action == "delalt" and len(parts) == 2:
            self._storage.delete_alert(int(parts[1]), user.id)
            text, markup = self._build_alerts_view(user.id)
            await self._safe_edit(query, text, reply_markup=markup)
            return

        if action == "delrule" and len(parts) == 2:
            self._storage.delete_sl_tp(int(parts[1]), user.id)
            text, markup = self._build_rules_view(user.id)
            await self._safe_edit(query, text, reply_markup=markup)
            return

        if action == "tgdca" and len(parts) == 2:
            self._storage.toggle_dca(int(parts[1]), user.id)
            text, markup = self._build_dca_view(user.id)
            await self._safe_edit(query, text, reply_markup=markup)
            return

        if action == "deldca" and len(parts) == 2:
            self._storage.delete_dca(int(parts[1]), user.id)
            text, markup = self._build_dca_view(user.id)
            await self._safe_edit(query, text, reply_markup=markup)
            return

        if action == "tgstr" and len(parts) == 2:
            self._storage.toggle_strategy(int(parts[1]), user.id)
            text, markup = self._build_strat_view(user.id)
            await self._safe_edit(query, text, reply_markup=markup)
            return

        if action == "delstr" and len(parts) == 2:
            self._storage.delete_strategy(int(parts[1]), user.id)
            text, markup = self._build_strat_view(user.id)
            await self._safe_edit(query, text, reply_markup=markup)
            return

        await self._safe_edit(query, "⚠️ Unknown action.")

    async def _cb_confirm_order(self, query, user_id: int, token: str) -> None:
        try:
            preview = self._pending_orders.pop(token, user_id)
        except PermissionError as exc:
            await self._safe_edit(query, f"⛔ {esc(exc)}")
            return

        if preview is None:
            await self._safe_edit(
                query, "⌛ This order confirmation has expired or was already used."
            )
            return

        try:
            result = await self._exchange.place_order(preview)
            exec_price = result.average_price or preview.reference_price
            filled = result.filled or result.amount
            cost = result.cost or filled * exec_price
            self._storage.log_trade(
                user_id=user_id,
                symbol=result.symbol,
                side=result.side,
                amount=filled,
                price=exec_price,
                cost_usdt=cost,
                source="manual",
                order_id=result.order_id,
            )
            await self._safe_edit(
                query,
                format_order_result(result, self._settings.mode_label),
            )
        except ExchangeError as exc:
            await self._safe_edit(query, f"❌ Order failed: {esc(exc)}")

    async def _cb_confirm_cancel_all(self, query, user_id: int, token: str) -> None:
        entry = self._pending_cancel_all.pop(token, None)
        if entry is None:
            await self._safe_edit(query, "⌛ Cancel-all request expired.")
            return
        owner_id, symbol = entry
        if owner_id != user_id:
            await self._safe_edit(query, "⛔ This action belongs to another user.")
            return
        try:
            count = await self._exchange.cancel_all_orders(symbol)
            scope = symbol or "ALL pairs"
            await self._safe_edit(
                query, f"🗑 Cancelled <b>{count}</b> open order(s) ({esc(scope)})."
            )
        except ExchangeError as exc:
            await self._safe_edit(query, f"❌ Cancel-all failed: {esc(exc)}")

    async def _cb_menu(
        self, query, user_id: int, parts: list[str], context: Any = None
    ) -> None:
        view = parts[1] if len(parts) > 1 else "home"
        back_btn = InlineKeyboardMarkup(
            [[InlineKeyboardButton("⬅️ Back to Menu", callback_data="menu:home")]]
        )

        if view in ("home", "refresh"):
            text, markup = await self._build_dashboard_view(user_id, live_refresh=True)
            await self._safe_edit(query, text, reply_markup=markup)
            msg = getattr(query, "message", None)
            self._start_live_dashboard(
                getattr(context, "bot", None),
                getattr(msg, "chat_id", None),
                getattr(msg, "message_id", None),
                user_id,
            )
            return

        if view == "pause":
            paused = self._storage.is_trading_paused(
                default_paused=not self._settings.auto_trade_enabled
            )
            self._storage.set_trading_paused(not paused)
            text, markup = await self._build_dashboard_view(user_id, live_refresh=True)
            await self._safe_edit(query, text, reply_markup=markup)
            msg = getattr(query, "message", None)
            self._start_live_dashboard(
                getattr(context, "bot", None),
                getattr(msg, "chat_id", None),
                getattr(msg, "message_id", None),
                user_id,
            )
            return

        if view == "bal":
            try:
                snapshot = await self._exchange.get_balances()
                await self._safe_edit(
                    query,
                    format_balances(snapshot, self._settings.mode_label),
                    reply_markup=back_btn,
                )
            except ExchangeError as exc:
                await self._safe_edit(query, f"❌ {esc(exc)}", reply_markup=back_btn)
            return

        if view == "ord":
            try:
                open_orders = await self._exchange.get_open_orders()
                rows: list[list[InlineKeyboardButton]] = []
                for o in open_orders[:6]:
                    compact = o.symbol.replace("/", "")
                    cb = f"cx:{compact}:{o.order_id}"
                    if len(cb.encode("utf-8")) <= 64:
                        rows.append(
                            [InlineKeyboardButton(f"❌ Cancel {o.symbol} #{o.order_id}", callback_data=cb)]
                        )
                rows.append([InlineKeyboardButton("⬅️ Back to Menu", callback_data="menu:home")])
                await self._safe_edit(
                    query,
                    format_open_orders(open_orders),
                    reply_markup=InlineKeyboardMarkup(rows),
                )
            except ExchangeError as exc:
                await self._safe_edit(query, f"❌ {esc(exc)}", reply_markup=back_btn)
            return

        if view == "hist":
            entries = self._storage.list_journal(user_id, limit=15)
            await self._safe_edit(
                query,
                format_trade_journal(entries, self._settings.mode_label),
                reply_markup=back_btn,
            )
            return

        if view == "pnl":
            text = await self._build_pnl_text(user_id)
            await self._safe_edit(query, text, reply_markup=back_btn)
            return

        if view == "alt":
            text, markup = self._build_alerts_view(user_id)
            rows = list(markup.inline_keyboard) if markup else []
            rows.append([InlineKeyboardButton("⬅️ Back to Menu", callback_data="menu:home")])
            await self._safe_edit(query, text, reply_markup=InlineKeyboardMarkup(rows))
            return

        if view == "rules":
            text, markup = self._build_rules_view(user_id)
            rows = list(markup.inline_keyboard) if markup else []
            rows.append([InlineKeyboardButton("⬅️ Back to Menu", callback_data="menu:home")])
            await self._safe_edit(query, text, reply_markup=InlineKeyboardMarkup(rows))
            return

        if view == "auto":
            dca_txt = format_dca_plans(self._storage.list_dca(user_id))
            strat_txt = format_strategies(self._storage.list_strategies(user_id))
            await self._safe_edit(
                query, f"{dca_txt}\n\n{strat_txt}", reply_markup=back_btn
            )
            return

        if view == "coin" and len(parts) == 3:
            compact = parts[2]
            try:
                symbol = self._exchange.normalize_symbol(compact)
                ticker = await self._exchange.get_ticker(symbol)
                base_asset = symbol.split("/")[0]
                free_base = (
                    await self._exchange.get_free_balance(base_asset)
                    if self._settings.has_binance_credentials
                    else 0.0
                )
                free_usdt = (
                    await self._exchange.get_free_balance("USDT")
                    if self._settings.has_binance_credentials
                    else 0.0
                )
            except ExchangeError as exc:
                await self._safe_edit(query, f"❌ {esc(exc)}", reply_markup=back_btn)
                return

            markup = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton("🟢 Buy $25", callback_data=f"qb:{compact}:25"),
                        InlineKeyboardButton("🟢 Buy $50", callback_data=f"qb:{compact}:50"),
                        InlineKeyboardButton("🟢 Buy $100", callback_data=f"qb:{compact}:100"),
                    ],
                    [
                        InlineKeyboardButton("🔴 Sell 25%", callback_data=f"qs:{compact}:25"),
                        InlineKeyboardButton("🔴 Sell 50%", callback_data=f"qs:{compact}:50"),
                        InlineKeyboardButton("🔴 Sell 100%", callback_data=f"qs:{compact}:100"),
                    ],
                    [
                        InlineKeyboardButton("✏️ Buy Custom $", callback_data=f"camt:buy:{compact}"),
                        InlineKeyboardButton("✏️ Sell Custom", callback_data=f"camt:sell:{compact}"),
                    ],
                    [
                        InlineKeyboardButton("🧠 Expert Advisor", callback_data=f"ea:{compact}:1h"),
                        InlineKeyboardButton("📈 Charts / TA", callback_data=f"ta:{compact}:1h"),
                    ],
                    [
                        InlineKeyboardButton("📖 Order Book", callback_data=f"book:{compact}"),
                        InlineKeyboardButton("⬅️ Markets", callback_data="sub:markets"),
                    ],
                ]
            )
            await self._safe_edit(
                query,
                format_coin_card(ticker, free_base, free_usdt),
                reply_markup=markup,
            )

    async def _cb_quick_buy(
        self, query, user_id: int, compact: str, usdt_str: str
    ) -> None:
        try:
            preview = await self._exchange.preview_order(compact, "buy", f"{usdt_str}usdt")
        except ExchangeError as exc:
            await self._safe_edit(query, f"❌ {esc(exc)}")
            return
        token = self._pending_orders.create(user_id, preview)
        markup = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("✅ Confirm", callback_data=f"ok:{token}"),
                    InlineKeyboardButton("❌ Cancel", callback_data=f"no:{token}"),
                ],
                [
                    InlineKeyboardButton(
                        "✏️ Custom Amount", callback_data=f"camt:buy:{compact}"
                    )
                ],
            ]
        )
        await self._safe_edit(
            query,
            format_order_preview(preview, self._settings.mode_label),
            reply_markup=markup,
        )

    async def _cb_quick_sell(
        self, query, user_id: int, compact: str, pct_str: str
    ) -> None:
        try:
            symbol = self._exchange.normalize_symbol(compact)
            base_asset = symbol.split("/")[0]
            free_base = await self._exchange.get_free_balance(base_asset)
            pct = float(pct_str)
            qty = free_base * (pct / 100.0)
            if qty <= 0:
                raise ExchangeError(f"No free {base_asset} balance available to sell.")
            preview = await self._exchange.preview_order(symbol, "sell", f"{qty:.12f}")
        except (ExchangeError, ValueError) as exc:
            await self._safe_edit(query, f"❌ {esc(exc)}")
            return
        token = self._pending_orders.create(user_id, preview)
        markup = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("✅ Confirm", callback_data=f"ok:{token}"),
                    InlineKeyboardButton("❌ Cancel", callback_data=f"no:{token}"),
                ],
                [
                    InlineKeyboardButton(
                        "✏️ Custom Amount", callback_data=f"camt:sell:{compact}"
                    )
                ],
            ]
        )
        await self._safe_edit(
            query,
            format_order_preview(preview, self._settings.mode_label),
            reply_markup=markup,
        )

    async def _cb_ta_timeframe(self, query, compact: str, timeframe: str) -> None:
        try:
            symbol = self._exchange.normalize_symbol(compact)
            candles = await self._exchange.get_ohlcv(symbol, timeframe=timeframe, limit=100)
            analysis = analyze_ohlcv(symbol, timeframe, candles)
            markup = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton("15m", callback_data=f"ta:{compact}:15m"),
                        InlineKeyboardButton("1h", callback_data=f"ta:{compact}:1h"),
                        InlineKeyboardButton("4h", callback_data=f"ta:{compact}:4h"),
                        InlineKeyboardButton("1d", callback_data=f"ta:{compact}:1d"),
                    ],
                    [InlineKeyboardButton("⬅️ Back to Menu", callback_data="menu:home")],
                ]
            )
            await self._safe_edit(query, format_ta(analysis), reply_markup=markup)
        except (ExchangeError, ValueError) as exc:
            await self._safe_edit(query, f"❌ {esc(exc)}")

    async def _cb_ai(
        self,
        query,
        user_id: int,
        compact: str,
        timeframe: str,
        include_ea: bool = True,
    ) -> None:
        try:
            symbol = self._exchange.normalize_symbol(compact)
        except ExchangeError as exc:
            await self._safe_edit(query, f"❌ {esc(exc)}")
            return
        await self._safe_edit(
            query,
            f"🤖 Analyzing <b>{esc(symbol)}</b> ({esc(timeframe)}) via Cloudflare Workers AI…",
        )
        try:
            analysis, markup = await self._run_ai_analysis(
                symbol,
                timeframe,
                None,
                user_id=user_id,
                chat_id=user_id,
                include_ea_buttons=include_ea,
            )
            await self._safe_edit(query, format_ai_analysis(analysis), reply_markup=markup)
        except (ExchangeError, AiAnalyzerError, ValueError) as exc:
            await self._safe_edit(query, f"❌ {esc(exc)}")

    async def _cb_homechart(
        self,
        query,
        context: ContextTypes.DEFAULT_TYPE,
        user_id: int,
        parts: list[str],
    ) -> None:
        watchlist = self._storage.get_watchlist(user_id)
        current_sym, current_tf = self._get_dashboard_chart_pref(user_id, watchlist)
        sub_action = parts[1] if len(parts) > 1 else ""
        value = parts[2] if len(parts) > 2 else ""

        if sub_action == "sym" and value:
            compact = value.replace("/", "").upper()
            resolved: str | None = None
            try:
                candidate = self._exchange.normalize_symbol(compact)
                if isinstance(candidate, str) and "/" in candidate:
                    resolved = candidate
            except Exception:
                resolved = None
            if resolved is None:
                for w in watchlist:
                    if w.replace("/", "").upper() == compact:
                        resolved = w
                        break
            if resolved is None:
                quote = self._settings.default_quote.upper()
                if compact.endswith(quote) and len(compact) > len(quote):
                    resolved = f"{compact[:-len(quote)]}/{quote}"
                else:
                    resolved = f"{compact}/{quote}"
            current_sym = resolved
        elif sub_action == "tf" and value in self._dashboard_chart_tfs:
            current_tf = value

        self._dashboard_chart_prefs[user_id] = (current_sym, current_tf)
        text, markup = await self._build_dashboard_view(user_id, live_refresh=True)
        await self._safe_edit(query, text, reply_markup=markup)
        msg = getattr(query, "message", None)
        self._start_live_dashboard(
            getattr(context, "bot", None),
            getattr(msg, "chat_id", None),
            getattr(msg, "message_id", None),
            user_id,
        )

    async def _cb_sub(
        self,
        query,
        context: ContextTypes.DEFAULT_TYPE,
        user_id: int,
        parts: list[str],
    ) -> None:
        view = parts[1] if len(parts) > 1 else "home"
        back_home = InlineKeyboardMarkup(
            [[InlineKeyboardButton("⬅️ Main Menu", callback_data="sub:home")]]
        )

        if view == "home":
            text, markup = await self._build_dashboard_view(user_id, live_refresh=True)
            await self._safe_edit(query, text, reply_markup=markup)
            msg = getattr(query, "message", None)
            self._start_live_dashboard(
                getattr(context, "bot", None),
                getattr(msg, "chat_id", None),
                getattr(msg, "message_id", None),
                user_id,
            )
            return
        if view == "home_stop":
            text, markup = await self._build_dashboard_view(user_id, live_refresh=False)
            await self._safe_edit(query, text, reply_markup=markup)
            return
        if view == "chat":
            self._storage.set_chat_mode(user_id, True)
            text, markup = self._build_chat_hub(user_id)
            await self._safe_edit(query, text, reply_markup=markup)
            return
        if view == "markets":
            text, markup = await self._build_markets_submenu(user_id, live_refresh=True)
            await self._safe_edit(query, text, reply_markup=markup)
            msg = getattr(query, "message", None)
            self._start_live_markets(
                getattr(context, "bot", None),
                getattr(msg, "chat_id", None),
                getattr(msg, "message_id", None),
                user_id,
            )
            return
        if view in ("markets_stop", "markets_once"):
            text, markup = await self._build_markets_submenu(user_id, live_refresh=False)
            await self._safe_edit(query, text, reply_markup=markup)
            return
        if view == "trade":
            text, markup = await self._build_trade_submenu(user_id)
            await self._safe_edit(query, text, reply_markup=markup)
            return
        if view == "ea":
            text, markup = self._build_ea_submenu(user_id)
            await self._safe_edit(query, text, reply_markup=markup)
            return
        if view == "ea_setup":
            text, markup = self._build_ea_setup_submenu(user_id)
            await self._safe_edit(query, text, reply_markup=markup)
            return
        if view == "safety":
            text, markup = self._build_safety_submenu(user_id)
            await self._safe_edit(query, text, reply_markup=markup)
            return
        if view == "portfolio":
            try:
                text, markup = await self._build_portfolio_submenu(user_id)
                await self._safe_edit(query, text, reply_markup=markup)
            except ExchangeError as exc:
                await self._safe_edit(query, f"❌ {esc(exc)}", reply_markup=back_home)
            return
        if view == "settings":
            text, markup = self._build_settings_submenu(user_id)
            await self._safe_edit(query, text, reply_markup=markup)
            return
        if view == "dca":
            text, markup = self._build_dca_view(user_id)
            rows = list(markup.inline_keyboard) if markup else []
            rows.append([InlineKeyboardButton("⬅️ Bots & Settings", callback_data="sub:settings")])
            await self._safe_edit(query, text, reply_markup=InlineKeyboardMarkup(rows))
            return
        if view == "bot_store":
            text, markup = self._build_bot_store_submenu()
            await self._safe_edit(query, text, reply_markup=markup)
            return
        if view == "strats":
            text, markup = self._build_strat_view(user_id)
            rows = list(markup.inline_keyboard) if markup else []
            rows.append(
                [
                    InlineKeyboardButton("🛒 Bot Store", callback_data="sub:bot_store"),
                    InlineKeyboardButton("⬅️ Bots & Settings", callback_data="sub:settings"),
                ]
            )
            await self._safe_edit(query, text, reply_markup=InlineKeyboardMarkup(rows))
            return
        if view == "coin" and len(parts) == 3:
            await self._cb_menu(query, user_id, ["menu", "coin", parts[2]])
            return

        await self._safe_edit(query, "⚠️ Unknown sub-menu.", reply_markup=back_home)

    async def _cb_chat(
        self,
        query,
        context: ContextTypes.DEFAULT_TYPE,
        user_id: int,
        parts: list[str],
    ) -> None:
        sub = parts[1] if len(parts) > 1 else ""
        if sub == "off":
            self._storage.set_chat_mode(user_id, False)
            await self._safe_edit(
                query,
                "🛑 <b>AI Chat Mode paused.</b> Regular menu buttons and commands are still active.",
                reply_markup=InlineKeyboardMarkup(
                    [[InlineKeyboardButton("⬅️ Main Menu", callback_data="sub:home")]]
                ),
            )
            return

        if sub == "clear":
            deleted = self._storage.clear_chat_history(user_id)
            await self._safe_edit(
                query,
                f"🧹 Cleared <b>{deleted}</b> chat message(s). Send a new question anytime!",
                reply_markup=InlineKeyboardMarkup(
                    [
                        [
                            InlineKeyboardButton("💬 Chat Hub", callback_data="sub:chat"),
                            InlineKeyboardButton("⬅️ Main Menu", callback_data="sub:home"),
                        ]
                    ]
                ),
            )
            return

        if sub == "p" and len(parts) == 3:
            prompts = {
                "port": (
                    "Review my portfolio, PnL, and flag any coins I hold that "
                    "do not have a stop-loss safety net yet."
                ),
                "hist": (
                    "Summarize my recent trade history in simple English, point "
                    "out any costly mistakes, and give me one habit tip."
                ),
                "best": (
                    "Looking at my watchlist coins right now, what is the safest "
                    "setup for a beginner — or should I wait?"
                ),
                "risk": (
                    "Check my open coins and active stop-loss rules. If any coin "
                    "I hold is unprotected, suggest a safe trailing stop or stop-loss I can activate."
                ),
                "strats": (
                    "Explain all of my active strategies and DCA plans in simple English "
                    "and tell me what each one is doing right now."
                ),
            }
            prompt_text = prompts.get(parts[2])
            if not prompt_text:
                await self._safe_edit(query, "⚠️ Unknown chat prompt.")
                return

            await self._safe_edit(query, "💬 <i>Thinking about your request...</i>")
            bot = getattr(context, "bot", None)
            msg = getattr(query, "message", None)
            if bot is not None and msg is not None:
                try:
                    await bot.send_chat_action(
                        chat_id=msg.chat_id, action=ChatAction.TYPING
                    )
                except Exception:
                    pass

            try:
                reply = await self._run_chat_turn(user_id, prompt_text)
            except (ExchangeError, AiAnalyzerError, ValueError) as exc:
                await self._safe_edit(query, f"❌ AI Chat failed: {esc(exc)}")
                return
            except Exception as exc:
                await self._safe_edit(query, f"❌ Could not complete AI Chat: {esc(exc)}")
                return

            chat_id = msg.chat_id if msg is not None else user_id
            markup = self._build_chat_reply_markup(
                user_id, chat_id, reply.suggested_action
            )
            await self._safe_edit(query, format_chat_reply(reply), reply_markup=markup)
            return

        await self._safe_edit(query, "⚠️ Unknown chat action.")

    async def _cb_chat_action(
        self, query, user_id: int, parts: list[str]
    ) -> None:
        sub, token = parts[1], parts[2]
        if sub == "no":
            entry = self._pending_chat_actions.get(token)
            if entry is not None and entry.user_id != user_id:
                await self._safe_edit(query, "⛔ This confirmation belongs to another user.")
                return
            self._pending_chat_actions.pop(token, None)
            await self._safe_edit(
                query,
                "❌ Cancelled — nothing was added.",
                reply_markup=InlineKeyboardMarkup(
                    [
                        [
                            InlineKeyboardButton("💬 Chat Hub", callback_data="sub:chat"),
                            InlineKeyboardButton("⬅️ Main Menu", callback_data="sub:home"),
                        ]
                    ]
                ),
            )
            return

        pending = self._pending_chat_actions.get(token)
        if pending is None:
            await self._safe_edit(
                query, "⌛ This preview has expired. Ask AI Chat again to create a fresh one."
            )
            return
        if pending.user_id != user_id:
            await self._safe_edit(query, "⛔ This confirmation belongs to another user.")
            return
        if time.time() > pending.expires_at:
            self._pending_chat_actions.pop(token, None)
            await self._safe_edit(
                query, "⌛ This preview has expired. Ask AI Chat again to create a fresh one."
            )
            return

        if sub == "prev":
            desc, markup = self._build_chat_action_preview(pending, token)
            await self._safe_edit(query, desc, reply_markup=markup)
            return

        if sub == "ok":
            self._pending_chat_actions.pop(token, None)
            if pending.action_type == "add_strat":
                stype = pending.strategy_type or "ema_rsi"
                if stype == "grid" and pending.lower and pending.upper:
                    strat_cfg = self._storage.add_strategy(
                        user_id=user_id,
                        chat_id=pending.chat_id,
                        strategy_type="grid",
                        symbol=pending.symbol,
                        timeframe="tick",
                        params={
                            "lower": pending.lower,
                            "upper": pending.upper,
                            "levels": pending.levels,
                            "usdt_per_grid": pending.usdt,
                            "last_idx": None,
                        },
                        auto_trade=True,
                    )
                    msg_text = (
                        f"🤖 <b>Grid Strategy #{strat_cfg.id} Activated</b>\n"
                        f"<b>{esc(pending.symbol)}</b> range "
                        f"<code>{esc(fmt_num(pending.lower))}</code>–<code>{esc(fmt_num(pending.upper))}</code>"
                    )
                elif stype == "ea":
                    strat_cfg = self._storage.add_strategy(
                        user_id=user_id,
                        chat_id=pending.chat_id,
                        strategy_type="ea",
                        symbol=pending.symbol,
                        timeframe=pending.timeframe,
                        params={
                            "usdt_amount": pending.usdt,
                            "min_confidence": 70,
                            "interval_minutes": 60,
                        },
                        auto_trade=pending.auto_trade,
                    )
                    mode_lbl = "AUTO" if pending.auto_trade else "NOTIFY"
                    msg_text = (
                        f"🧠 <b>Auto-EA Watcher #{strat_cfg.id} Activated</b>\n"
                        f"<b>{esc(pending.symbol)}</b> ({esc(pending.timeframe)}) | "
                        f"Size: <code>{pending.usdt:g} USDT</code> | Mode: <b>{mode_lbl}</b>"
                    )
                else:
                    strat_cfg = None
                    if stype == "dip_buy":
                        strat_cfg = self._storage.add_strategy(
                            user_id=user_id,
                            chat_id=pending.chat_id,
                            strategy_type="dip_buy",
                            symbol=pending.symbol,
                            timeframe="tick",
                            params={"drop_pct": pending.drop_pct, "usdt_amount": pending.usdt},
                            auto_trade=pending.auto_trade,
                        )
                        title = f"📉 <b>Dip Buyer #{strat_cfg.id} Activated</b>"
                        detail = f"(-{pending.drop_pct:g}% dip) | Size: <code>{pending.usdt:g} USDT</code>"
                    elif stype == "bb_bounce":
                        strat_cfg = self._storage.add_strategy(
                            user_id=user_id,
                            chat_id=pending.chat_id,
                            strategy_type="bb_bounce",
                            symbol=pending.symbol,
                            timeframe=pending.timeframe,
                            params={"usdt_amount": pending.usdt},
                            auto_trade=pending.auto_trade,
                        )
                        title = f"🎯 <b>Bollinger Bounce #{strat_cfg.id} Activated</b>"
                        detail = f"({esc(pending.timeframe)}) | Size: <code>{pending.usdt:g} USDT</code>"
                    elif stype == "breakout":
                        strat_cfg = self._storage.add_strategy(
                            user_id=user_id,
                            chat_id=pending.chat_id,
                            strategy_type="breakout",
                            symbol=pending.symbol,
                            timeframe=pending.timeframe,
                            params={"usdt_amount": pending.usdt, "vol_mult": pending.vol_mult},
                            auto_trade=pending.auto_trade,
                        )
                        title = f"🚀 <b>Volume Breakout #{strat_cfg.id} Activated</b>"
                        detail = f"({esc(pending.timeframe)}) | Size: <code>{pending.usdt:g} USDT</code>"
                    elif stype == "macd":
                        strat_cfg = self._storage.add_strategy(
                            user_id=user_id,
                            chat_id=pending.chat_id,
                            strategy_type="macd",
                            symbol=pending.symbol,
                            timeframe=pending.timeframe,
                            params={"usdt_amount": pending.usdt},
                            auto_trade=pending.auto_trade,
                        )
                        title = f"📊 <b>MACD Trend #{strat_cfg.id} Activated</b>"
                        detail = f"({esc(pending.timeframe)}) | Size: <code>{pending.usdt:g} USDT</code>"
                    elif stype == "tp_ladder":
                        entry_px: float | None = None
                        try:
                            entry_px = (await self._exchange.get_ticker(pending.symbol)).last
                        except ExchangeError:
                            entry_px = None
                        strat_cfg = self._storage.add_strategy(
                            user_id=user_id,
                            chat_id=pending.chat_id,
                            strategy_type="tp_ladder",
                            symbol=pending.symbol,
                            timeframe="tick",
                            params={
                                "entry_price": entry_px,
                                "highest_price": entry_px,
                                "tp1_pct": pending.tp1_pct,
                                "tp2_pct": pending.tp2_pct,
                                "trail_pct": pending.trail_pct,
                                "step": 0,
                            },
                            auto_trade=pending.auto_trade,
                        )
                        title = f"🪜 <b>TP Ladder #{strat_cfg.id} Activated</b>"
                        detail = f"(+{pending.tp1_pct:g}% / +{pending.tp2_pct:g}% / {pending.trail_pct:g}% trail)"
                    else:
                        strat_cfg = self._storage.add_strategy(
                            user_id=user_id,
                            chat_id=pending.chat_id,
                            strategy_type="ema_rsi",
                            symbol=pending.symbol,
                            timeframe=pending.timeframe,
                            params={"usdt_amount": pending.usdt},
                            auto_trade=pending.auto_trade,
                        )
                        title = f"🤖 <b>EMA/RSI Strategy #{strat_cfg.id} Activated</b>"
                        detail = f"({esc(pending.timeframe)}) | Size: <code>{pending.usdt:g} USDT</code>"
                    mode_lbl = "AUTO" if pending.auto_trade else "NOTIFY"
                    msg_text = (
                        f"{title}\n"
                        f"<b>{esc(pending.symbol)}</b> {detail} | Mode: <b>{mode_lbl}</b>"
                    )
                await self._safe_edit(
                    query,
                    msg_text,
                    reply_markup=InlineKeyboardMarkup(
                        [
                            [
                                InlineKeyboardButton(
                                    "🤖 View Strategies", callback_data="sub:strats"
                                ),
                                InlineKeyboardButton("⬅️ Main Menu", callback_data="sub:home"),
                            ]
                        ]
                    ),
                )
                return

            if pending.action_type == "add_dca":
                interval_min = parse_interval_minutes(pending.interval)
                plan = self._storage.add_dca(
                    user_id=user_id,
                    chat_id=pending.chat_id,
                    symbol=pending.symbol,
                    usdt_amount=pending.usdt,
                    interval_minutes=interval_min,
                )
                await self._safe_edit(
                    query,
                    f"🔄 <b>DCA Plan #{plan.id} Activated</b>\n"
                    f"<b>{esc(pending.symbol)}</b> — <code>{pending.usdt:g} USDT</code> every <code>{esc(pending.interval)}</code>",
                    reply_markup=InlineKeyboardMarkup(
                        [
                            [
                                InlineKeyboardButton("🔄 View DCA Plans", callback_data="sub:dca"),
                                InlineKeyboardButton("⬅️ Main Menu", callback_data="sub:home"),
                            ]
                        ]
                    ),
                )
                return

            if (
                pending.action_type == "add_alert"
                and pending.direction in ("above", "below")
                and pending.target is not None
            ):
                rule = self._storage.add_alert(
                    user_id=user_id,
                    chat_id=pending.chat_id,
                    alert_type="price",
                    symbol=pending.symbol,
                    direction=pending.direction,  # type: ignore[arg-type]
                    target=pending.target,
                )
                await self._safe_edit(
                    query,
                    f"🔔 <b>Price Alert #{rule.id} Activated</b>\n"
                    f"<b>{esc(pending.symbol)}</b> {esc(pending.direction)} <code>{esc(fmt_num(pending.target))}</code>",
                    reply_markup=InlineKeyboardMarkup(
                        [
                            [
                                InlineKeyboardButton("🔔 View Alerts", callback_data="menu:alt"),
                                InlineKeyboardButton("⬅️ Main Menu", callback_data="sub:home"),
                            ]
                        ]
                    ),
                )
                return

            if pending.action_type == "add_sltp":
                base_asset = pending.symbol.split("/")[0]
                try:
                    free_base = await self._exchange.get_free_balance(base_asset)
                    ticker = await self._exchange.get_ticker(pending.symbol)
                except ExchangeError as exc:
                    await self._safe_edit(query, f"❌ Could not read balance/price: {esc(exc)}")
                    return

                if free_base <= 0:
                    await self._safe_edit(
                        query,
                        f"⚠️ You don't hold any free <b>{esc(base_asset)}</b> to protect right now.",
                    )
                    return

                if pending.stop_loss is not None and pending.stop_loss >= ticker.last:
                    await self._safe_edit(
                        query,
                        f"⚠️ Stop-Loss (<code>${esc(fmt_num(pending.stop_loss))}</code>) must be below "
                        f"current price (<code>${esc(fmt_num(ticker.last))}</code>).",
                    )
                    return

                if pending.take_profit is not None and pending.take_profit <= ticker.last:
                    await self._safe_edit(
                        query,
                        f"⚠️ Take-Profit (<code>${esc(fmt_num(pending.take_profit))}</code>) must be above "
                        f"current price (<code>${esc(fmt_num(ticker.last))}</code>).",
                    )
                    return

                rule = self._storage.add_sl_tp(
                    user_id=user_id,
                    chat_id=pending.chat_id,
                    symbol=pending.symbol,
                    amount=free_base,
                    stop_loss=pending.stop_loss,
                    take_profit=pending.take_profit,
                    trailing_pct=pending.trailing_pct,
                    highest_price=ticker.last if pending.trailing_pct is not None else None,
                )
                await self._safe_edit(
                    query,
                    f"🛡 <b>Safety Rule #{rule.id} Activated</b>\n"
                    f"Protecting <code>{esc(fmt_num(free_base))}</code> <b>{esc(pending.symbol)}</b>",
                    reply_markup=InlineKeyboardMarkup(
                        [
                            [
                                InlineKeyboardButton("🛡 View Risk Rules", callback_data="menu:rules"),
                                InlineKeyboardButton("⬅️ Main Menu", callback_data="sub:home"),
                            ]
                        ]
                    ),
                )
                return

            if pending.action_type == "toggle_strat" and pending.strategy_id is not None:
                new_state = self._storage.toggle_strategy(pending.strategy_id, user_id)
                if new_state is None:
                    msg = f"❌ Strategy <code>#{pending.strategy_id}</code> not found."
                else:
                    msg = (
                        f"⏯ Strategy <code>#{pending.strategy_id}</code> is now "
                        f"<b>{'🟢 ON' if new_state else '⏸ OFF'}</b>."
                    )
                await self._safe_edit(
                    query,
                    msg,
                    reply_markup=InlineKeyboardMarkup(
                        [
                            [
                                InlineKeyboardButton("🤖 View Strategies", callback_data="sub:strats"),
                                InlineKeyboardButton("⬅️ Main Menu", callback_data="sub:home"),
                            ]
                        ]
                    ),
                )
                return

            if pending.action_type == "del_strat" and pending.strategy_id is not None:
                deleted = self._storage.delete_strategy(pending.strategy_id, user_id)
                msg = (
                    f"🗑 Strategy <code>#{pending.strategy_id}</code> deleted."
                    if deleted
                    else f"❌ Strategy <code>#{pending.strategy_id}</code> not found."
                )
                await self._safe_edit(
                    query,
                    msg,
                    reply_markup=InlineKeyboardMarkup(
                        [
                            [
                                InlineKeyboardButton("🤖 View Strategies", callback_data="sub:strats"),
                                InlineKeyboardButton("⬅️ Main Menu", callback_data="sub:home"),
                            ]
                        ]
                    ),
                )
                return

            if pending.action_type == "toggle_pause":
                paused_state = bool(pending.paused)
                self._storage.set_trading_paused(paused_state)
                await self._safe_edit(
                    query,
                    f"{'⏸ Auto-trading is now PAUSED.' if paused_state else '▶️ Auto-trading is now RESUMED.'}",
                    reply_markup=InlineKeyboardMarkup(
                        [[InlineKeyboardButton("⬅️ Main Menu", callback_data="sub:home")]]
                    ),
                )
                return

            if pending.action_type == "add_watch":
                self._storage.add_watch(user_id, pending.symbol)
                await self._safe_edit(
                    query,
                    f"⭐ Added <b>{esc(pending.symbol)}</b> to your watchlist.",
                    reply_markup=InlineKeyboardMarkup(
                        [
                            [
                                InlineKeyboardButton("📊 Markets & Charts", callback_data="sub:markets"),
                                InlineKeyboardButton("⬅️ Main Menu", callback_data="sub:home"),
                            ]
                        ]
                    ),
                )
                return

        await self._safe_edit(query, "⚠️ Unknown chat action.")

    def _build_chat_action_preview(
        self, pending: _PendingChatAction, token: str
    ) -> tuple[str, InlineKeyboardMarkup]:
        """Build formatted preview text and confirmation keyboard for a pending chat action."""
        if pending.action_type == "add_strat":
            stype = pending.strategy_type or "ema_rsi"
            mode_str = (
                "AUTO (places live orders)"
                if pending.auto_trade
                else "NOTIFY (alerts only — safe mode)"
            )
            if stype == "grid" and pending.lower and pending.upper:
                desc = (
                    f"🤖 <b>Preview Grid Strategy</b>\n"
                    f"• Coin: <b>{esc(pending.symbol)}</b>\n"
                    f"• Range: <code>{esc(fmt_num(pending.lower))}</code> – <code>{esc(fmt_num(pending.upper))}</code>\n"
                    f"• Levels: <b>{pending.levels}</b> × <code>{pending.usdt:g} USDT</code>\n"
                    f"• Mode: <b>AUTO</b>"
                )
            elif stype == "ea":
                desc = (
                    f"🧠 <b>Preview Auto-EA Watcher</b>\n"
                    f"• Coin: <b>{esc(pending.symbol)}</b> ({esc(pending.timeframe)})\n"
                    f"• Order Size: <code>{pending.usdt:g} USDT</code>\n"
                    f"• Min Confidence: <code>70%</code>\n"
                    f"• Mode: <b>{mode_str}</b>"
                )
            elif stype == "dip_buy":
                desc = (
                    f"📉 <b>Preview Dip Buyer Bot</b>\n"
                    f"• Coin: <b>{esc(pending.symbol)}</b>\n"
                    f"• Trigger: Drop of <code>{pending.drop_pct:g}%</code> below recent peak\n"
                    f"• Order Size: <code>{pending.usdt:g} USDT</code>\n"
                    f"• Mode: <b>{mode_str}</b>"
                )
            elif stype == "bb_bounce":
                desc = (
                    f"🎯 <b>Preview Bollinger Bounce Bot</b>\n"
                    f"• Coin: <b>{esc(pending.symbol)}</b> ({esc(pending.timeframe)})\n"
                    f"• Order Size: <code>{pending.usdt:g} USDT</code>\n"
                    f"• Mode: <b>{mode_str}</b>"
                )
            elif stype == "breakout":
                desc = (
                    f"🚀 <b>Preview Volume Breakout Bot</b>\n"
                    f"• Coin: <b>{esc(pending.symbol)}</b> ({esc(pending.timeframe)})\n"
                    f"• Volume Filter: <code>≥{pending.vol_mult:g}x avg</code>\n"
                    f"• Order Size: <code>{pending.usdt:g} USDT</code>\n"
                    f"• Mode: <b>{mode_str}</b>"
                )
            elif stype == "macd":
                desc = (
                    f"📊 <b>Preview MACD Trend Bot</b>\n"
                    f"• Coin: <b>{esc(pending.symbol)}</b> ({esc(pending.timeframe)})\n"
                    f"• Order Size: <code>{pending.usdt:g} USDT</code>\n"
                    f"• Mode: <b>{mode_str}</b>"
                )
            elif stype == "tp_ladder":
                desc = (
                    f"🪜 <b>Preview Profit-Taker Ladder</b>\n"
                    f"• Coin: <b>{esc(pending.symbol)}</b>\n"
                    f"• Steps: <code>+{pending.tp1_pct:g}%</code> (33%), "
                    f"<code>+{pending.tp2_pct:g}%</code> (50% of rest), "
                    f"then <code>{pending.trail_pct:g}%</code> trail\n"
                    f"• Mode: <b>{mode_str}</b>"
                )
            else:
                desc = (
                    f"📈 <b>Preview EMA 9/21 + RSI Strategy</b>\n"
                    f"• Coin: <b>{esc(pending.symbol)}</b> ({esc(pending.timeframe)})\n"
                    f"• Order Size: <code>{pending.usdt:g} USDT</code>\n"
                    f"• Mode: <b>{mode_str}</b>"
                )
        elif pending.action_type == "add_dca":
            desc = (
                f"🔄 <b>Preview Recurring DCA Plan</b>\n"
                f"• Coin: <b>{esc(pending.symbol)}</b>\n"
                f"• Buy Size: <code>{pending.usdt:g} USDT</code>\n"
                f"• Every: <code>{esc(pending.interval)}</code>"
            )
        elif pending.action_type == "add_sltp":
            bits: list[str] = []
            if pending.stop_loss is not None:
                bits.append(f"• Stop-Loss Floor: <code>${esc(fmt_num(pending.stop_loss))}</code>")
            if pending.trailing_pct is not None:
                bits.append(f"• Trailing Stop: <code>{pending.trailing_pct:g}%</code>")
            if pending.take_profit is not None:
                bits.append(f"• Take-Profit Target: <code>${esc(fmt_num(pending.take_profit))}</code>")
            details = "\n".join(bits) if bits else "• Protection enabled"
            desc = (
                f"🛡 <b>Preview Safety Net Rule</b>\n"
                f"• Coin: <b>{esc(pending.symbol)}</b> (protects your free balance)\n"
                f"{details}"
            )
        elif pending.action_type == "toggle_strat":
            desc = (
                f"⏯ <b>Preview Toggle Strategy #{pending.strategy_id}</b>\n"
                "This will flip the strategy between 🟢 ON and ⏸ OFF."
            )
        elif pending.action_type == "del_strat":
            desc = (
                f"🗑 <b>Preview Delete Strategy #{pending.strategy_id}</b>\n"
                "This will permanently remove the strategy from your bot."
            )
        elif pending.action_type == "toggle_pause":
            verb = (
                "Pause ALL automated trading"
                if pending.paused
                else "Resume automated trading"
            )
            desc = (
                f"{'⏸' if pending.paused else '▶️'} <b>Preview Global Control</b>\n"
                f"• Action: <b>{verb}</b>"
            )
        elif pending.action_type == "add_watch":
            desc = (
                f"⭐ <b>Preview Watchlist Update</b>\n"
                f"• Add <b>{esc(pending.symbol)}</b> to your watchlist"
            )
        else:
            target_str = fmt_num(pending.target or 0.0)
            desc = (
                f"🔔 <b>Preview Price Alert</b>\n"
                f"• Coin: <b>{esc(pending.symbol)}</b>\n"
                f"• Trigger: <b>{esc(str(pending.direction))}</b> <code>{esc(target_str)}</code>"
            )

        kb_rows = [
            [
                InlineKeyboardButton(
                    "✅ Confirm & Activate", callback_data=f"chatact:ok:{token}"
                ),
                InlineKeyboardButton("❌ Cancel", callback_data=f"chatact:no:{token}"),
            ]
        ]
        if pending.action_type in ("add_strat", "add_dca") and pending.strategy_type != "tp_ladder":
            kb_rows.append(
                [
                    InlineKeyboardButton(
                        "✏️ Custom Amount ($)", callback_data=f"camt:chat:{token}"
                    )
                ]
            )
        return desc, InlineKeyboardMarkup(kb_rows)

    async def _cb_bot_store(
        self, query, user_id: int, parts: list[str]
    ) -> None:
        sub = parts[1] if len(parts) > 1 else ""
        if sub == "pick" and len(parts) == 3:
            text, markup = self._build_bot_store_coin_picker(user_id, parts[2])
            await self._safe_edit(query, text, reply_markup=markup)
            return

        if sub == "go" and len(parts) == 3:
            spec_parts = parts[2].split("|")
            if len(spec_parts) != 3:
                await self._safe_edit(query, "⚠️ Invalid bot selection.")
                return
            bot_type, compact, mode_str = spec_parts
            try:
                symbol = self._exchange.normalize_symbol(compact)
            except ExchangeError as exc:
                await self._safe_edit(query, f"❌ {esc(exc)}")
                return
            auto_trade = mode_str == "auto"
            timeframe = "tick" if bot_type in ("dip_buy", "tp_ladder") else "1h"
            usdt = min(30.0, float(self._settings.max_order_usdt))
            pending = _PendingChatAction(
                user_id=user_id,
                chat_id=user_id,
                action_type="add_strat",
                symbol=symbol,
                usdt=usdt,
                strategy_type=bot_type,
                timeframe=timeframe,
                auto_trade=auto_trade,
            )
            token = self._create_pending_chat_action(pending)
            desc, markup = self._build_chat_action_preview(pending, token)
            await self._safe_edit(query, desc, reply_markup=markup)
            return

        await self._safe_edit(query, "⚠️ Unknown Bot Store option.")

    async def _cb_custom_amount(
        self, query, user_id: int, parts: list[str]
    ) -> None:
        sub = parts[1] if len(parts) > 1 else ""
        cancel_markup = InlineKeyboardMarkup(
            [[InlineKeyboardButton("❌ Cancel", callback_data="camt:cancel")]]
        )

        if sub == "cancel":
            self._awaiting_custom_amount.pop(user_id, None)
            await self._safe_edit(
                query,
                "❌ Custom amount cancelled.",
                reply_markup=InlineKeyboardMarkup(
                    [[InlineKeyboardButton("⬅️ Main Menu", callback_data="sub:home")]]
                ),
            )
            return

        if sub in ("buy", "sell") and len(parts) == 3:
            try:
                symbol = self._exchange.normalize_symbol(parts[2])
            except ExchangeError as exc:
                await self._safe_edit(query, f"❌ {esc(exc)}")
                return
            base = symbol.split("/")[0]
            self._awaiting_custom_amount[user_id] = _PendingCustomInput(
                kind=sub, symbol=symbol, expires_at=time.time() + 300.0
            )
            if sub == "buy":
                prompt = (
                    f"✏️ <b>Custom Buy — {esc(symbol)}</b>\n"
                    f"Type the dollar amount to buy (for example <code>35</code> or <code>$120</code>, "
                    f"or <code>0.002 {esc(base)}</code>).\n"
                    f"Max order: <code>${self._settings.max_order_usdt:g}</code>."
                )
            else:
                prompt = (
                    f"✏️ <b>Custom Sell — {esc(symbol)}</b>\n"
                    f"Type how much to sell — a percentage like <code>30%</code>, "
                    f"a dollar amount like <code>$40</code>, or a coin quantity like <code>0.5 {esc(base)}</code>."
                )
            await self._safe_edit(query, prompt, reply_markup=cancel_markup)
            return

        if sub == "ea" and len(parts) == 3:
            try:
                symbol = self._exchange.normalize_symbol(parts[2])
            except ExchangeError as exc:
                await self._safe_edit(query, f"❌ {esc(exc)}")
                return
            self._awaiting_custom_amount[user_id] = _PendingCustomInput(
                kind="ea_auto", symbol=symbol, expires_at=time.time() + 300.0
            )
            await self._safe_edit(
                query,
                f"✏️ <b>Custom Auto-EA Budget — {esc(symbol)}</b>\n"
                f"Type the USDT budget per trade (for example <code>25</code> or <code>150</code>, "
                f"max <code>${self._settings.max_order_usdt:g}</code>).",
                reply_markup=cancel_markup,
            )
            return

        if sub == "chat" and len(parts) == 3:
            token = parts[2]
            pending = self._pending_chat_actions.get(token)
            if pending is None or pending.user_id != user_id or time.time() > pending.expires_at:
                await self._safe_edit(
                    query, "⌛ This preview has expired. Ask AI Chat again to create a fresh one."
                )
                return
            self._awaiting_custom_amount[user_id] = _PendingCustomInput(
                kind="chat_action",
                symbol=pending.symbol,
                token=token,
                expires_at=time.time() + 300.0,
            )
            await self._safe_edit(
                query,
                f"✏️ <b>Custom Amount — {esc(pending.symbol)}</b>\n"
                f"Current size: <code>${pending.usdt:g} USDT</code>.\n"
                f"Type a new dollar amount (for example <code>25</code> or <code>120</code>, "
                f"max <code>${self._settings.max_order_usdt:g}</code>).",
                reply_markup=cancel_markup,
            )
            return

        await self._safe_edit(query, "⚠️ Unknown custom amount option.")

    async def _handle_custom_amount_input(
        self, update: Update, user_id: int, text: str
    ) -> None:
        pending_in = self._awaiting_custom_amount.get(user_id)
        if pending_in is None:
            return

        cancel_markup = InlineKeyboardMarkup(
            [[InlineKeyboardButton("❌ Cancel", callback_data="camt:cancel")]]
        )
        if text.strip().lower() in ("cancel", "stop", "exit"):
            self._awaiting_custom_amount.pop(user_id, None)
            await self._reply(
                update,
                "❌ Custom amount cancelled.",
                reply_markup=InlineKeyboardMarkup(
                    [[InlineKeyboardButton("⬅️ Main Menu", callback_data="sub:home")]]
                ),
            )
            return

        chat_obj = getattr(update, "effective_chat", None)
        chat_id = chat_obj.id if chat_obj is not None else user_id

        if pending_in.kind in ("buy", "sell"):
            base_asset = pending_in.symbol.split("/")[0]
            compact = pending_in.symbol.replace("/", "")
            try:
                mode, val = parse_custom_trade_input(
                    text, pending_in.kind, base_asset
                )
                if mode == "pct":
                    free_base = await self._exchange.get_free_balance(base_asset)
                    qty = free_base * (float(val) / 100.0)
                    if qty <= 0:
                        raise ExchangeError(
                            f"No free {base_asset} balance available to sell."
                        )
                    spec = f"{qty:.12f}"
                else:
                    spec = str(val)
                preview = await self._exchange.preview_order(
                    pending_in.symbol, pending_in.kind, spec
                )
            except (ValueError, ExchangeError) as exc:
                await self._reply(
                    update,
                    f"⚠️ {esc(exc)}\nTry again or tap Cancel.",
                    reply_markup=cancel_markup,
                )
                return

            self._awaiting_custom_amount.pop(user_id, None)
            token = self._pending_orders.create(user_id, preview)
            markup = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton("✅ Confirm", callback_data=f"ok:{token}"),
                        InlineKeyboardButton("❌ Cancel", callback_data=f"no:{token}"),
                    ],
                    [
                        InlineKeyboardButton(
                            "✏️ Custom Amount",
                            callback_data=f"camt:{pending_in.kind}:{compact}",
                        )
                    ],
                ]
            )
            await self._reply(
                update,
                format_order_preview(preview, self._settings.mode_label),
                reply_markup=markup,
            )
            return

        if pending_in.kind == "chat_action" and pending_in.token:
            pending = self._pending_chat_actions.get(pending_in.token)
            if (
                pending is None
                or pending.user_id != user_id
                or time.time() > pending.expires_at
            ):
                self._awaiting_custom_amount.pop(user_id, None)
                await self._reply(
                    update,
                    "⌛ That preview has expired. Ask AI Chat again to create a fresh one.",
                )
                return
            try:
                val = parse_custom_usdt_input(text, self._settings.max_order_usdt)
            except ValueError as exc:
                await self._reply(
                    update,
                    f"⚠️ {esc(exc)}\nTry again or tap Cancel.",
                    reply_markup=cancel_markup,
                )
                return

            self._awaiting_custom_amount.pop(user_id, None)
            pending.usdt = val
            pending.expires_at = time.time() + 600.0
            desc, markup = self._build_chat_action_preview(pending, pending_in.token)
            await self._reply(update, desc, reply_markup=markup)
            return

        if pending_in.kind == "ea_auto":
            try:
                val = parse_custom_usdt_input(text, self._settings.max_order_usdt)
            except ValueError as exc:
                await self._reply(
                    update,
                    f"⚠️ {esc(exc)}\nTry again or tap Cancel.",
                    reply_markup=cancel_markup,
                )
                return

            self._awaiting_custom_amount.pop(user_id, None)
            pending = _PendingChatAction(
                user_id=user_id,
                chat_id=chat_id,
                action_type="add_strat",
                symbol=pending_in.symbol,
                usdt=val,
                strategy_type="ea",
                timeframe="1h",
                auto_trade=True,
            )
            token = self._create_pending_chat_action(pending)
            desc, markup = self._build_chat_action_preview(pending, token)
            await self._reply(update, desc, reply_markup=markup)
            return

        self._awaiting_custom_amount.pop(user_id, None)

    async def _cb_book(self, query, compact: str) -> None:
        back = InlineKeyboardMarkup(
            [[InlineKeyboardButton("⬅️ Back", callback_data=f"sub:coin:{compact}")]]
        )
        try:
            summary = await self._exchange.get_orderbook_summary(compact, depth=5)
            await self._safe_edit(query, format_orderbook(summary), reply_markup=back)
        except ExchangeError as exc:
            await self._safe_edit(query, f"❌ {esc(exc)}", reply_markup=back)

    async def _cb_ea_preview_trade(
        self, query, user_id: int, token: str, side: Literal["buy", "sell"]
    ) -> None:
        self._purge_expired_ea()
        plan = self._pending_ea_plans.get(token)
        if plan is None:
            await self._safe_edit(
                query, "⌛ This Expert Advisor proposal expired. Run /ea again."
            )
            return
        if plan.user_id != user_id:
            await self._safe_edit(query, "⛔ This proposal belongs to another user.")
            return

        prop = plan.proposal
        try:
            if side == "buy":
                usdt = min(
                    prop.suggested_usdt or 25.0,
                    self._settings.max_order_usdt,
                )
                preview = await self._exchange.preview_order(plan.symbol, "buy", f"{usdt}usdt")
            else:
                if plan.free_base <= 0:
                    raise ExchangeError(f"No free {plan.symbol.split('/')[0]} balance to sell.")
                target_usdt = prop.suggested_usdt or (plan.free_base * plan.ref_price)
                sell_usdt = min(target_usdt, plan.free_base * plan.ref_price, self._settings.max_order_usdt)
                preview = await self._exchange.preview_order(plan.symbol, "sell", f"{sell_usdt}usdt")
        except ExchangeError as exc:
            await self._safe_edit(query, f"❌ {esc(exc)}")
            return

        text = format_order_preview(preview, self._settings.mode_label)
        if side == "buy" and (
            prop.stop_loss_price or prop.take_profit_price or prop.trailing_stop_pct
        ):
            bits = []
            if prop.stop_loss_price:
                bits.append(f"SL: ${fmt_num(prop.stop_loss_price)}")
            if prop.trailing_stop_pct:
                bits.append(f"Trail: {prop.trailing_stop_pct:g}%")
            if prop.take_profit_price:
                bits.append(f"TP: ${fmt_num(prop.take_profit_price)}")
            text += f"\n\n🛡 <b>Auto-Safety Rule:</b> {' | '.join(bits)}"

        markup = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("✅ Confirm EA Trade", callback_data=f"eaok:{token}"),
                    InlineKeyboardButton("❌ Cancel", callback_data="no:ea"),
                ]
            ]
        )
        await self._safe_edit(query, text, reply_markup=markup)

    async def _cb_ea_execute(self, query, user_id: int, token: str) -> None:
        self._purge_expired_ea()
        plan = self._pending_ea_plans.pop(token, None)
        if plan is None:
            await self._safe_edit(query, "⌛ This Expert Advisor proposal expired.")
            return
        if plan.user_id != user_id:
            await self._safe_edit(query, "⛔ This proposal belongs to another user.")
            return

        prop = plan.proposal
        side: Literal["buy", "sell"] = "sell" if prop.action == "SELL" else "buy"
        try:
            if side == "buy":
                usdt = min(prop.suggested_usdt or 25.0, self._settings.max_order_usdt)
                result = await self._exchange.execute_market_order_usdt(plan.symbol, "buy", usdt)
            else:
                sell_usdt = min(
                    prop.suggested_usdt or (plan.free_base * plan.ref_price),
                    plan.free_base * plan.ref_price,
                    self._settings.max_order_usdt,
                )
                result = await self._exchange.execute_market_order_usdt(plan.symbol, "sell", sell_usdt)
        except ExchangeError as exc:
            await self._safe_edit(query, f"❌ EA order failed: {esc(exc)}")
            return

        filled = result.filled or result.amount
        exec_price = result.average_price or plan.ref_price
        cost = result.cost or filled * exec_price
        self._storage.log_trade(
            user_id=user_id,
            symbol=result.symbol,
            side=side,
            amount=filled,
            price=exec_price,
            cost_usdt=cost,
            source="ea",
            order_id=result.order_id,
        )

        msg = format_order_result(result, self._settings.mode_label)
        if side == "buy":
            sl = (
                prop.stop_loss_price
                if prop.stop_loss_price and prop.stop_loss_price < exec_price
                else None
            )
            tp = (
                prop.take_profit_price
                if prop.take_profit_price and prop.take_profit_price > exec_price
                else None
            )
            trail = prop.trailing_stop_pct
            if sl is not None or trail is not None or tp is not None:
                rule = self._storage.add_sl_tp(
                    user_id=user_id,
                    chat_id=plan.chat_id,
                    symbol=result.symbol,
                    amount=filled,
                    stop_loss=sl,
                    take_profit=tp,
                    trailing_pct=trail,
                    highest_price=exec_price if trail is not None else None,
                )
                msg += f"\n\n🛡 <b>Safety Rule #{rule.id} armed automatically!</b>"

        await self._safe_edit(query, msg)

    async def _cb_ea_set_sltp(self, query, user_id: int, token: str) -> None:
        self._purge_expired_ea()
        plan = self._pending_ea_plans.pop(token, None)
        if plan is None:
            await self._safe_edit(query, "⌛ This Expert Advisor proposal expired.")
            return
        if plan.user_id != user_id:
            await self._safe_edit(query, "⛔ This proposal belongs to another user.")
            return
        if plan.free_base <= 0:
            await self._safe_edit(query, "❌ No free coin balance available to protect.")
            return

        prop = plan.proposal
        sl = (
            prop.stop_loss_price
            if prop.stop_loss_price and prop.stop_loss_price < plan.ref_price
            else None
        )
        tp = (
            prop.take_profit_price
            if prop.take_profit_price and prop.take_profit_price > plan.ref_price
            else None
        )
        trail = prop.trailing_stop_pct
        if sl is None and trail is None and tp is None:
            await self._safe_edit(
                query, "⚠️ Suggested safety prices are not valid relative to the current price."
            )
            return

        rule = self._storage.add_sl_tp(
            user_id=user_id,
            chat_id=plan.chat_id,
            symbol=plan.symbol,
            amount=plan.free_base,
            stop_loss=sl,
            take_profit=tp,
            trailing_pct=trail,
            highest_price=plan.ref_price if trail is not None else None,
        )
        await self._safe_edit(
            query,
            f"🛡 <b>Safety Rule #{rule.id} Active for {esc(plan.symbol)}</b>\n"
            f"Protected Qty: <code>{esc(fmt_num(plan.free_base))}</code>\n"
            "The bot will automatically sell if your safety floor or profit target is hit.",
        )

    async def _cb_ea_start_auto(
        self, query, user_id: int, compact: str, mode: str
    ) -> None:
        try:
            symbol = self._exchange.normalize_symbol(compact)
        except ExchangeError as exc:
            await self._safe_edit(query, f"❌ {esc(exc)}")
            return
        usdt_amt = min(50.0, self._settings.max_order_usdt)
        self._storage.add_strategy(
            user_id=user_id,
            chat_id=user_id,
            strategy_type="ea",
            symbol=symbol,
            timeframe="1h",
            params={
                "usdt_amount": usdt_amt,
                "min_confidence": 70,
                "interval_minutes": 60,
            },
            auto_trade=(mode == "auto"),
        )
        text, markup = self._build_ea_submenu(user_id)
        await self._safe_edit(query, text, reply_markup=markup)

    async def on_error(
        self, update: object, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """Global error handler for unhandled exceptions in Telegram callbacks."""
        logger.exception("Unhandled exception while processing update", exc_info=context.error)
        if isinstance(update, Update) and update.effective_message is not None:
            await update.effective_message.reply_text(
                "⚠️ An unexpected error occurred. Check bot logs for details.",
                parse_mode=ParseMode.HTML,
            )
