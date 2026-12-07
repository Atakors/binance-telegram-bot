"""SQLite persistence layer for alerts, risk rules, DCA, strategies, watchlist, and PnL."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

DEFAULT_WATCHLIST = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT"]

StrategyType = Literal[
    "ema_rsi",
    "grid",
    "ea",
    "dip_buy",
    "bb_bounce",
    "breakout",
    "macd",
    "tp_ladder",
]


@dataclass(frozen=True)
class AlertRule:
    id: int
    user_id: int
    chat_id: int
    alert_type: Literal["price", "rsi"]
    symbol: str
    direction: Literal["above", "below"]
    target: float
    timeframe: str
    active: bool
    created_at: float
    triggered_at: float | None


@dataclass(frozen=True)
class SlTpRule:
    id: int
    user_id: int
    chat_id: int
    symbol: str
    amount: float
    stop_loss: float | None
    take_profit: float | None
    trailing_pct: float | None
    highest_price: float | None
    status: str
    created_at: float
    triggered_at: float | None


@dataclass(frozen=True)
class DcaPlan:
    id: int
    user_id: int
    chat_id: int
    symbol: str
    usdt_amount: float
    interval_minutes: int
    next_run_ts: float
    enabled: bool
    total_runs: int
    total_spent_usdt: float
    total_bought_base: float
    created_at: float


@dataclass(frozen=True)
class StrategyConfig:
    id: int
    user_id: int
    chat_id: int
    strategy_type: StrategyType
    symbol: str
    timeframe: str
    params: dict
    auto_trade: bool
    enabled: bool
    last_signal: str | None
    last_checked_ts: float
    created_at: float


@dataclass(frozen=True)
class JournalEntry:
    id: int
    user_id: int
    symbol: str
    side: str
    amount: float
    price: float
    cost_usdt: float
    source: str
    order_id: str
    created_at: float


@dataclass(frozen=True)
class SymbolPnl:
    symbol: str
    open_qty: float
    avg_entry_price: float | None
    live_price: float | None
    realized_pnl: float
    unrealized_pnl: float | None
    total_bought_usdt: float
    total_sold_usdt: float


@dataclass(frozen=True)
class PnlReport:
    symbols: list[SymbolPnl]
    total_realized_pnl: float
    total_unrealized_pnl: float
    trade_count: int


@dataclass(frozen=True)
class DigestConfig:
    user_id: int
    chat_id: int
    hour: int
    minute: int
    last_sent_date: str | None


class BotStorage:
    """Thread-safe SQLite storage backend for automation state and trade journal."""

    def __init__(self, db_path: str = "data/bot.db") -> None:
        self._db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._heartbeat_changes: int = 0
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                chat_id INTEGER NOT NULL,
                alert_type TEXT NOT NULL,
                symbol TEXT NOT NULL,
                direction TEXT NOT NULL,
                target REAL NOT NULL,
                timeframe TEXT NOT NULL DEFAULT '15m',
                active INTEGER NOT NULL DEFAULT 1,
                created_at REAL NOT NULL,
                triggered_at REAL
            );

            CREATE TABLE IF NOT EXISTS sl_tp_rules (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                chat_id INTEGER NOT NULL,
                symbol TEXT NOT NULL,
                amount REAL NOT NULL,
                stop_loss REAL,
                take_profit REAL,
                trailing_pct REAL,
                highest_price REAL,
                status TEXT NOT NULL DEFAULT 'active',
                created_at REAL NOT NULL,
                triggered_at REAL
            );

            CREATE TABLE IF NOT EXISTS dca_plans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                chat_id INTEGER NOT NULL,
                symbol TEXT NOT NULL,
                usdt_amount REAL NOT NULL,
                interval_minutes INTEGER NOT NULL,
                next_run_ts REAL NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1,
                total_runs INTEGER NOT NULL DEFAULT 0,
                total_spent_usdt REAL NOT NULL DEFAULT 0.0,
                total_bought_base REAL NOT NULL DEFAULT 0.0,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS strategies (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                chat_id INTEGER NOT NULL,
                strategy_type TEXT NOT NULL,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                params_json TEXT NOT NULL,
                auto_trade INTEGER NOT NULL DEFAULT 0,
                enabled INTEGER NOT NULL DEFAULT 1,
                last_signal TEXT,
                last_checked_ts REAL NOT NULL DEFAULT 0.0,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS trade_journal (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                amount REAL NOT NULL,
                price REAL NOT NULL,
                cost_usdt REAL NOT NULL,
                source TEXT NOT NULL,
                order_id TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS watchlist (
                user_id INTEGER NOT NULL,
                symbol TEXT NOT NULL,
                PRIMARY KEY (user_id, symbol)
            );

            CREATE TABLE IF NOT EXISTS kv_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------
    # Alerts
    # ------------------------------------------------------------------
    def add_alert(
        self,
        user_id: int,
        chat_id: int,
        alert_type: Literal["price", "rsi"],
        symbol: str,
        direction: Literal["above", "below"],
        target: float,
        timeframe: str = "15m",
    ) -> AlertRule:
        now = time.time()
        cur = self._conn.execute(
            """
            INSERT INTO alerts (user_id, chat_id, alert_type, symbol, direction, target, timeframe, active, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (user_id, chat_id, alert_type, symbol, direction, target, timeframe, now),
        )
        self._conn.commit()
        row = self._conn.execute(
            "SELECT * FROM alerts WHERE id = ?", (cur.lastrowid,)
        ).fetchone()
        return self._row_to_alert(row)

    def list_alerts(
        self, user_id: int | None = None, active_only: bool = True
    ) -> list[AlertRule]:
        clauses: list[str] = []
        params: list[object] = []
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        if active_only:
            clauses.append("active = 1")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM alerts {where} ORDER BY id DESC", params
        ).fetchall()
        return [self._row_to_alert(r) for r in rows]

    def mark_alert_triggered(self, alert_id: int) -> None:
        self._conn.execute(
            "UPDATE alerts SET active = 0, triggered_at = ? WHERE id = ?",
            (time.time(), alert_id),
        )
        self._conn.commit()

    def delete_alert(self, alert_id: int, user_id: int) -> bool:
        cur = self._conn.execute(
            "DELETE FROM alerts WHERE id = ? AND user_id = ?", (alert_id, user_id)
        )
        self._conn.commit()
        return cur.rowcount > 0

    @staticmethod
    def _row_to_alert(row: sqlite3.Row) -> AlertRule:
        return AlertRule(
            id=row["id"],
            user_id=row["user_id"],
            chat_id=row["chat_id"],
            alert_type=row["alert_type"],
            symbol=row["symbol"],
            direction=row["direction"],
            target=row["target"],
            timeframe=row["timeframe"],
            active=bool(row["active"]),
            created_at=row["created_at"],
            triggered_at=row["triggered_at"],
        )

    # ------------------------------------------------------------------
    # SL / TP / Trailing Stop Rules
    # ------------------------------------------------------------------
    def add_sl_tp(
        self,
        user_id: int,
        chat_id: int,
        symbol: str,
        amount: float,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        trailing_pct: float | None = None,
        highest_price: float | None = None,
    ) -> SlTpRule:
        now = time.time()
        cur = self._conn.execute(
            """
            INSERT INTO sl_tp_rules
            (user_id, chat_id, symbol, amount, stop_loss, take_profit, trailing_pct, highest_price, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', ?)
            """,
            (
                user_id,
                chat_id,
                symbol,
                amount,
                stop_loss,
                take_profit,
                trailing_pct,
                highest_price,
                now,
            ),
        )
        self._conn.commit()
        row = self._conn.execute(
            "SELECT * FROM sl_tp_rules WHERE id = ?", (cur.lastrowid,)
        ).fetchone()
        return self._row_to_sl_tp(row)

    def list_sl_tp(
        self, user_id: int | None = None, active_only: bool = True
    ) -> list[SlTpRule]:
        clauses: list[str] = []
        params: list[object] = []
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        if active_only:
            clauses.append("status = 'active'")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM sl_tp_rules {where} ORDER BY id DESC", params
        ).fetchall()
        return [self._row_to_sl_tp(r) for r in rows]

    def update_sl_tp_highest(self, rule_id: int, highest_price: float) -> None:
        self._conn.execute(
            "UPDATE sl_tp_rules SET highest_price = ? WHERE id = ?",
            (highest_price, rule_id),
        )
        self._conn.commit()

    def mark_sl_tp_status(self, rule_id: int, status: str) -> None:
        self._conn.execute(
            "UPDATE sl_tp_rules SET status = ?, triggered_at = ? WHERE id = ?",
            (status, time.time(), rule_id),
        )
        self._conn.commit()

    def delete_sl_tp(self, rule_id: int, user_id: int) -> bool:
        cur = self._conn.execute(
            "DELETE FROM sl_tp_rules WHERE id = ? AND user_id = ?", (rule_id, user_id)
        )
        self._conn.commit()
        return cur.rowcount > 0

    @staticmethod
    def _row_to_sl_tp(row: sqlite3.Row) -> SlTpRule:
        return SlTpRule(
            id=row["id"],
            user_id=row["user_id"],
            chat_id=row["chat_id"],
            symbol=row["symbol"],
            amount=row["amount"],
            stop_loss=row["stop_loss"],
            take_profit=row["take_profit"],
            trailing_pct=row["trailing_pct"],
            highest_price=row["highest_price"],
            status=row["status"],
            created_at=row["created_at"],
            triggered_at=row["triggered_at"],
        )

    # ------------------------------------------------------------------
    # DCA Plans
    # ------------------------------------------------------------------
    def add_dca(
        self,
        user_id: int,
        chat_id: int,
        symbol: str,
        usdt_amount: float,
        interval_minutes: int,
        next_run_ts: float | None = None,
    ) -> DcaPlan:
        now = time.time()
        first_run = now if next_run_ts is None else next_run_ts
        cur = self._conn.execute(
            """
            INSERT INTO dca_plans
            (user_id, chat_id, symbol, usdt_amount, interval_minutes, next_run_ts, enabled, created_at)
            VALUES (?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (user_id, chat_id, symbol, usdt_amount, interval_minutes, first_run, now),
        )
        self._conn.commit()
        row = self._conn.execute(
            "SELECT * FROM dca_plans WHERE id = ?", (cur.lastrowid,)
        ).fetchone()
        return self._row_to_dca(row)

    def list_dca(
        self, user_id: int | None = None, enabled_only: bool = False
    ) -> list[DcaPlan]:
        clauses: list[str] = []
        params: list[object] = []
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        if enabled_only:
            clauses.append("enabled = 1")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM dca_plans {where} ORDER BY id DESC", params
        ).fetchall()
        return [self._row_to_dca(r) for r in rows]

    def toggle_dca(self, plan_id: int, user_id: int) -> bool | None:
        row = self._conn.execute(
            "SELECT enabled FROM dca_plans WHERE id = ? AND user_id = ?",
            (plan_id, user_id),
        ).fetchone()
        if row is None:
            return None
        new_state = 0 if row["enabled"] else 1
        self._conn.execute(
            "UPDATE dca_plans SET enabled = ? WHERE id = ?", (new_state, plan_id)
        )
        self._conn.commit()
        return bool(new_state)

    def delete_dca(self, plan_id: int, user_id: int) -> bool:
        cur = self._conn.execute(
            "DELETE FROM dca_plans WHERE id = ? AND user_id = ?", (plan_id, user_id)
        )
        self._conn.commit()
        return cur.rowcount > 0

    def update_dca_next_run(self, plan_id: int, next_run_ts: float) -> None:
        self._conn.execute(
            "UPDATE dca_plans SET next_run_ts = ? WHERE id = ?", (next_run_ts, plan_id)
        )
        self._conn.commit()

    def record_dca_execution(
        self,
        plan_id: int,
        next_run_ts: float,
        spent_usdt: float,
        bought_base: float,
    ) -> None:
        self._conn.execute(
            """
            UPDATE dca_plans
            SET next_run_ts = ?,
                total_runs = total_runs + 1,
                total_spent_usdt = total_spent_usdt + ?,
                total_bought_base = total_bought_base + ?
            WHERE id = ?
            """,
            (next_run_ts, spent_usdt, bought_base, plan_id),
        )
        self._conn.commit()

    @staticmethod
    def _row_to_dca(row: sqlite3.Row) -> DcaPlan:
        return DcaPlan(
            id=row["id"],
            user_id=row["user_id"],
            chat_id=row["chat_id"],
            symbol=row["symbol"],
            usdt_amount=row["usdt_amount"],
            interval_minutes=row["interval_minutes"],
            next_run_ts=row["next_run_ts"],
            enabled=bool(row["enabled"]),
            total_runs=row["total_runs"],
            total_spent_usdt=row["total_spent_usdt"],
            total_bought_base=row["total_bought_base"],
            created_at=row["created_at"],
        )

    # ------------------------------------------------------------------
    # Strategies (EMA/RSI & Grid)
    # ------------------------------------------------------------------
    def add_strategy(
        self,
        user_id: int,
        chat_id: int,
        strategy_type: StrategyType,
        symbol: str,
        timeframe: str,
        params: dict,
        auto_trade: bool = False,
    ) -> StrategyConfig:
        now = time.time()
        cur = self._conn.execute(
            """
            INSERT INTO strategies
            (user_id, chat_id, strategy_type, symbol, timeframe, params_json, auto_trade, enabled, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (
                user_id,
                chat_id,
                strategy_type,
                symbol,
                timeframe,
                json.dumps(params),
                1 if auto_trade else 0,
                now,
            ),
        )
        self._conn.commit()
        row = self._conn.execute(
            "SELECT * FROM strategies WHERE id = ?", (cur.lastrowid,)
        ).fetchone()
        return self._row_to_strategy(row)

    def list_strategies(
        self, user_id: int | None = None, enabled_only: bool = False
    ) -> list[StrategyConfig]:
        clauses: list[str] = []
        params: list[object] = []
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        if enabled_only:
            clauses.append("enabled = 1")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM strategies {where} ORDER BY id DESC", params
        ).fetchall()
        return [self._row_to_strategy(r) for r in rows]

    def toggle_strategy(self, strat_id: int, user_id: int) -> bool | None:
        row = self._conn.execute(
            "SELECT enabled FROM strategies WHERE id = ? AND user_id = ?",
            (strat_id, user_id),
        ).fetchone()
        if row is None:
            return None
        new_state = 0 if row["enabled"] else 1
        self._conn.execute(
            "UPDATE strategies SET enabled = ? WHERE id = ?", (new_state, strat_id)
        )
        self._conn.commit()
        return bool(new_state)

    def delete_strategy(self, strat_id: int, user_id: int) -> bool:
        cur = self._conn.execute(
            "DELETE FROM strategies WHERE id = ? AND user_id = ?", (strat_id, user_id)
        )
        self._conn.commit()
        return cur.rowcount > 0

    def update_strategy_state(
        self,
        strat_id: int,
        last_signal: str | None = None,
        last_checked_ts: float | None = None,
        params: dict | None = None,
    ) -> None:
        updates: list[str] = []
        values: list[object] = []
        params_changed = False
        if last_signal is not None:
            updates.append("last_signal = ?")
            values.append(last_signal)
        if last_checked_ts is not None:
            updates.append("last_checked_ts = ?")
            values.append(last_checked_ts)
        if params is not None:
            new_params_json = json.dumps(params)
            row = self._conn.execute(
                "SELECT params_json FROM strategies WHERE id = ?", (strat_id,)
            ).fetchone()
            existing_params_json = row["params_json"] if row is not None else None
            if new_params_json != existing_params_json:
                updates.append("params_json = ?")
                values.append(new_params_json)
                params_changed = True
        if not updates:
            return
        is_heartbeat_only = last_signal is None and not params_changed
        before = self._conn.total_changes
        values.append(strat_id)
        self._conn.execute(
            f"UPDATE strategies SET {', '.join(updates)} WHERE id = ?", values
        )
        self._conn.commit()
        if is_heartbeat_only:
            self._heartbeat_changes += max(0, int(self._conn.total_changes) - before)

    @staticmethod
    def _row_to_strategy(row: sqlite3.Row) -> StrategyConfig:
        return StrategyConfig(
            id=row["id"],
            user_id=row["user_id"],
            chat_id=row["chat_id"],
            strategy_type=row["strategy_type"],
            symbol=row["symbol"],
            timeframe=row["timeframe"],
            params=json.loads(row["params_json"]),
            auto_trade=bool(row["auto_trade"]),
            enabled=bool(row["enabled"]),
            last_signal=row["last_signal"],
            last_checked_ts=row["last_checked_ts"],
            created_at=row["created_at"],
        )

    # ------------------------------------------------------------------
    # Trade Journal & PnL
    # ------------------------------------------------------------------
    def log_trade(
        self,
        user_id: int,
        symbol: str,
        side: str,
        amount: float,
        price: float,
        cost_usdt: float,
        source: str,
        order_id: str = "",
    ) -> JournalEntry:
        now = time.time()
        cur = self._conn.execute(
            """
            INSERT INTO trade_journal
            (user_id, symbol, side, amount, price, cost_usdt, source, order_id, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (user_id, symbol, side.lower(), amount, price, cost_usdt, source, order_id, now),
        )
        self._conn.commit()
        row = self._conn.execute(
            "SELECT * FROM trade_journal WHERE id = ?", (cur.lastrowid,)
        ).fetchone()
        return self._row_to_journal(row)

    def list_journal(self, user_id: int, limit: int = 50) -> list[JournalEntry]:
        rows = self._conn.execute(
            "SELECT * FROM trade_journal WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
        return [self._row_to_journal(r) for r in rows]

    def compute_pnl(
        self, user_id: int, live_prices: dict[str, float]
    ) -> PnlReport:
        """Compute weighted-average realized and unrealized PnL from the trade journal."""
        rows = self._conn.execute(
            "SELECT * FROM trade_journal WHERE user_id = ? ORDER BY created_at ASC, id ASC",
            (user_id,),
        ).fetchall()

        state: dict[str, dict[str, float]] = {}
        for r in rows:
            sym = r["symbol"]
            s = state.setdefault(
                sym,
                {
                    "qty": 0.0,
                    "cost_basis": 0.0,
                    "realized": 0.0,
                    "bought_usdt": 0.0,
                    "sold_usdt": 0.0,
                },
            )
            amt = float(r["amount"])
            price = float(r["price"])
            cost = float(r["cost_usdt"]) if r["cost_usdt"] else amt * price
            if r["side"] == "buy":
                s["qty"] += amt
                s["cost_basis"] += cost
                s["bought_usdt"] += cost
            elif r["side"] == "sell":
                s["sold_usdt"] += cost
                if s["qty"] > 0 and amt > 0:
                    avg_cost = s["cost_basis"] / s["qty"]
                    matched = min(s["qty"], amt)
                    s["realized"] += (price - avg_cost) * matched
                    s["qty"] -= matched
                    s["cost_basis"] -= avg_cost * matched
                    if s["qty"] <= 1e-12:
                        s["qty"] = 0.0
                        s["cost_basis"] = 0.0

        symbols_pnl: list[SymbolPnl] = []
        total_realized = 0.0
        total_unrealized = 0.0

        for sym in sorted(state):
            s = state[sym]
            open_qty = s["qty"]
            avg_entry = (s["cost_basis"] / open_qty) if open_qty > 0 else None
            live_price = live_prices.get(sym)
            unrealized: float | None = None
            if open_qty > 0 and avg_entry is not None and live_price is not None:
                unrealized = (live_price - avg_entry) * open_qty
                total_unrealized += unrealized
            total_realized += s["realized"]

            symbols_pnl.append(
                SymbolPnl(
                    symbol=sym,
                    open_qty=open_qty,
                    avg_entry_price=avg_entry,
                    live_price=live_price,
                    realized_pnl=s["realized"],
                    unrealized_pnl=unrealized,
                    total_bought_usdt=s["bought_usdt"],
                    total_sold_usdt=s["sold_usdt"],
                )
            )

        return PnlReport(
            symbols=symbols_pnl,
            total_realized_pnl=total_realized,
            total_unrealized_pnl=total_unrealized,
            trade_count=len(rows),
        )

    @staticmethod
    def _row_to_journal(row: sqlite3.Row) -> JournalEntry:
        return JournalEntry(
            id=row["id"],
            user_id=row["user_id"],
            symbol=row["symbol"],
            side=row["side"],
            amount=row["amount"],
            price=row["price"],
            cost_usdt=row["cost_usdt"],
            source=row["source"],
            order_id=row["order_id"],
            created_at=row["created_at"],
        )

    # ------------------------------------------------------------------
    # Watchlist
    # ------------------------------------------------------------------
    def get_watchlist(self, user_id: int) -> list[str]:
        rows = self._conn.execute(
            "SELECT symbol FROM watchlist WHERE user_id = ? ORDER BY symbol ASC",
            (user_id,),
        ).fetchall()
        if not rows:
            for sym in DEFAULT_WATCHLIST:
                self._conn.execute(
                    "INSERT OR IGNORE INTO watchlist (user_id, symbol) VALUES (?, ?)",
                    (user_id, sym),
                )
            self._conn.commit()
            return list(DEFAULT_WATCHLIST)
        return [r["symbol"] for r in rows]

    def add_watch(self, user_id: int, symbol: str) -> None:
        # Ensure defaults exist first so adding 1 coin doesn't wipe initial defaults
        self.get_watchlist(user_id)
        self._conn.execute(
            "INSERT OR IGNORE INTO watchlist (user_id, symbol) VALUES (?, ?)",
            (user_id, symbol),
        )
        self._conn.commit()

    def remove_watch(self, user_id: int, symbol: str) -> bool:
        cur = self._conn.execute(
            "DELETE FROM watchlist WHERE user_id = ? AND symbol = ?",
            (user_id, symbol),
        )
        self._conn.commit()
        return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Global Pause & Daily Digest Config
    # ------------------------------------------------------------------
    def is_trading_paused(self, default_paused: bool = False) -> bool:
        row = self._conn.execute(
            "SELECT value FROM kv_state WHERE key = 'trading_paused'"
        ).fetchone()
        if row is None:
            return default_paused
        return row["value"] == "1"

    def set_trading_paused(self, paused: bool) -> None:
        self._conn.execute(
            """
            INSERT INTO kv_state (key, value) VALUES ('trading_paused', ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            ("1" if paused else "0",),
        )
        self._conn.commit()

    def set_digest(self, user_id: int, chat_id: int, hour: int, minute: int) -> None:
        payload = json.dumps(
            {
                "chat_id": chat_id,
                "hour": hour,
                "minute": minute,
                "last_sent_date": None,
            }
        )
        self._conn.execute(
            """
            INSERT INTO kv_state (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (f"digest:{user_id}", payload),
        )
        self._conn.commit()

    def clear_digest(self, user_id: int) -> bool:
        cur = self._conn.execute(
            "DELETE FROM kv_state WHERE key = ?", (f"digest:{user_id}",)
        )
        self._conn.commit()
        return cur.rowcount > 0

    def list_digests(self) -> list[DigestConfig]:
        rows = self._conn.execute(
            "SELECT key, value FROM kv_state WHERE key LIKE 'digest:%'"
        ).fetchall()
        configs: list[DigestConfig] = []
        for r in rows:
            user_id = int(r["key"].split(":", 1)[1])
            data = json.loads(r["value"])
            configs.append(
                DigestConfig(
                    user_id=user_id,
                    chat_id=int(data["chat_id"]),
                    hour=int(data["hour"]),
                    minute=int(data["minute"]),
                    last_sent_date=data.get("last_sent_date"),
                )
            )
        return configs

    def mark_digest_sent(self, user_id: int, date_str: str) -> None:
        row = self._conn.execute(
            "SELECT value FROM kv_state WHERE key = ?", (f"digest:{user_id}",)
        ).fetchone()
        if row is None:
            return
        data = json.loads(row["value"])
        data["last_sent_date"] = date_str
        self._conn.execute(
            "UPDATE kv_state SET value = ? WHERE key = ?",
            (json.dumps(data), f"digest:{user_id}"),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # AI Chat History & Mode State
    # ------------------------------------------------------------------
    def is_chat_mode(self, user_id: int) -> bool:
        row = self._conn.execute(
            "SELECT value FROM kv_state WHERE key = ?", (f"chat_mode:{user_id}",)
        ).fetchone()
        return row is not None and row["value"] == "1"

    def set_chat_mode(self, user_id: int, enabled: bool) -> None:
        self._conn.execute(
            """
            INSERT INTO kv_state (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (f"chat_mode:{user_id}", "1" if enabled else "0"),
        )
        self._conn.commit()

    def append_chat_message(
        self,
        user_id: int,
        role: Literal["user", "assistant"],
        content: str,
        keep_last: int = 20,
    ) -> None:
        now = time.time()
        self._conn.execute(
            """
            INSERT INTO chat_history (user_id, role, content, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (user_id, role, content, now),
        )
        if keep_last > 0:
            self._conn.execute(
                """
                DELETE FROM chat_history
                WHERE user_id = ?
                  AND id NOT IN (
                      SELECT id FROM chat_history
                      WHERE user_id = ?
                      ORDER BY id DESC
                      LIMIT ?
                  )
                """,
                (user_id, user_id, keep_last),
            )
        self._conn.commit()

    def get_chat_history(
        self, user_id: int, limit: int = 10
    ) -> list[dict[str, str]]:
        rows = self._conn.execute(
            """
            SELECT role, content FROM chat_history
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
        return [
            {"role": str(r["role"]), "content": str(r["content"])}
            for r in reversed(rows)
        ]

    def clear_chat_history(self, user_id: int) -> int:
        cur = self._conn.execute(
            "DELETE FROM chat_history WHERE user_id = ?", (user_id,)
        )
        self._conn.commit()
        return cur.rowcount

    @property
    def total_changes(self) -> int:
        """Total DML row changes recorded on this SQLite connection."""
        return int(self._conn.total_changes)

    @property
    def durable_changes(self) -> int:
        """DML row changes excluding routine polling heartbeat timestamp updates."""
        return max(0, int(self._conn.total_changes) - self._heartbeat_changes)

    def snapshot_bytes(self) -> bytes:
        """Return a consistent, self-contained SQLite file snapshot (WAL-safe)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            snap_path = Path(tmpdir) / "snap.db"
            dst = sqlite3.connect(str(snap_path))
            try:
                self._conn.backup(dst)
            finally:
                dst.close()
            return snap_path.read_bytes()
