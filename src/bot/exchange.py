"""Async Binance Spot service wrapping ccxt.async_support."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Literal

import ccxt.async_support as ccxt
import httpx

from bot.config import Settings

logger = logging.getLogger(__name__)

SUPPORTED_TIMEFRAMES = frozenset({"1m", "5m", "15m", "30m", "1h", "4h", "1d", "1w"})


class ExchangeError(Exception):
    """User-facing error raised by BinanceService."""


@dataclass(frozen=True)
class TickerInfo:
    """24h ticker snapshot for a spot symbol."""

    symbol: str
    last: float
    bid: float | None
    ask: float | None
    percentage: float | None
    high: float | None
    low: float | None
    quote_volume: float | None
    open_price: float | None = None


def _extract_open_price(
    data: dict[str, Any], last: float, pct: float | None
) -> float | None:
    """Read 24h open price from ticker data, or derive it from last and 24h % change."""
    opened = _to_float(data.get("open"))
    if opened is not None and opened > 0:
        return opened
    if last > 0 and pct is not None and pct > -99.0:
        return last / (1.0 + pct / 100.0)
    return None


@dataclass(frozen=True)
class AssetBalance:
    """Single non-zero asset balance with optional USDT valuation."""

    asset: str
    free: float
    used: float
    total: float
    usdt_value: float | None


@dataclass(frozen=True)
class PortfolioSnapshot:
    """All non-zero spot balances and estimated USDT portfolio value."""

    balances: list[AssetBalance]
    total_usdt: float


@dataclass(frozen=True)
class OrderPreview:
    """Validated order parameters awaiting explicit user confirmation."""

    symbol: str
    side: Literal["buy", "sell"]
    order_type: Literal["market", "limit"]
    amount: float
    limit_price: float | None
    reference_price: float
    estimated_total: float
    quote_currency: str


@dataclass(frozen=True)
class OrderResult:
    """Result returned after placing an order on Binance."""

    order_id: str
    symbol: str
    side: str
    order_type: str
    status: str
    amount: float
    filled: float
    average_price: float | None
    cost: float | None


@dataclass(frozen=True)
class OpenOrder:
    """Open order summary."""

    order_id: str
    symbol: str
    side: str
    order_type: str
    price: float | None
    amount: float
    filled: float
    remaining: float
    status: str


@dataclass(frozen=True)
class TradeInfo:
    """Executed trade fill summary."""

    trade_id: str
    order_id: str | None
    symbol: str
    side: str
    price: float
    amount: float
    cost: float
    timestamp_ms: int | None
    datetime_str: str | None


@dataclass(frozen=True)
class OrderBookSummary:
    """Top-N order book depth and spread summary."""

    symbol: str
    bids: list[tuple[float, float]]
    asks: list[tuple[float, float]]
    spread_abs: float
    spread_pct: float
    bid_volume: float
    ask_volume: float


class BinanceService:
    """High-level async wrapper around ccxt Binance Spot."""

    def __init__(self, settings: Settings, exchange: Any | None = None) -> None:
        self._settings = settings
        self.exchange: Any | None = exchange
        self._initialized = False

    async def initialize(self) -> None:
        """Create/configure the ccxt client and load exchange markets."""
        if self.exchange is None:
            self.exchange = ccxt.binance(
                {
                    "apiKey": self._settings.binance_api_key,
                    "secret": self._settings.binance_api_secret,
                    "enableRateLimit": True,
                    "options": {
                        "defaultType": "spot",
                        "adjustForTimeDifference": True,
                        "fetchCurrencies": False,
                        "warnOnFetchOpenOrdersWithoutSymbol": False,
                    },
                }
            )
            if self._settings.binance_mode == "testnet":
                self.exchange.set_sandbox_mode(True)
            elif self._settings.binance_mode == "demo":
                self.exchange.enable_demo_trading(True)

        try:
            await self.exchange.load_markets()
            self._initialized = True
        except Exception as exc:
            raise ExchangeError(f"Failed to load Binance markets: {exc}") from exc

    async def close(self) -> None:
        """Close underlying ccxt HTTP sessions."""
        if self.exchange is not None:
            await self.exchange.close()
            self._initialized = False

    def _ensure_ready(self) -> Any:
        if self.exchange is None or not getattr(self.exchange, "markets", None):
            raise ExchangeError("Exchange client is not initialized yet.")
        return self.exchange

    def _require_credentials(self) -> None:
        if not self._settings.has_binance_credentials:
            raise ExchangeError(
                "Binance API credentials are not configured. "
                "Set BINANCE_API_KEY and BINANCE_API_SECRET in .env."
            )

    def normalize_symbol(self, raw: str) -> str:
        """Normalize user input (e.g. BTC, BTCUSDT, btc/usdt) to a ccxt market symbol."""
        exchange = self._ensure_ready()
        cleaned = raw.strip().upper()
        if not cleaned:
            raise ExchangeError("Trading pair cannot be empty.")

        markets = exchange.markets or {}
        if cleaned in markets:
            return cleaned

        if "/" not in cleaned:
            candidate = f"{cleaned}/{self._settings.default_quote.upper()}"
            if candidate in markets:
                return candidate

        markets_by_id = getattr(exchange, "markets_by_id", None) or {}
        compact = cleaned.replace("/", "")
        if compact in markets_by_id:
            entry = markets_by_id[compact]
            if isinstance(entry, list) and entry:
                symbol = entry[0].get("symbol")
                if symbol:
                    return symbol
            elif isinstance(entry, dict):
                symbol = entry.get("symbol")
                if symbol:
                    return symbol

        raise ExchangeError(f"Unknown trading pair: {raw}")

    async def get_ticker(self, raw_symbol: str) -> TickerInfo:
        """Fetch 24h ticker information for a symbol."""
        exchange = self._ensure_ready()
        symbol = self.normalize_symbol(raw_symbol)
        try:
            data = await exchange.fetch_ticker(symbol)
        except ccxt.BaseError as exc:
            raise ExchangeError(f"Could not fetch price for {symbol}: {exc}") from exc

        last = _to_float(data.get("last"))
        if last is None:
            last = _to_float(data.get("close")) or 0.0

        pct = _to_float(data.get("percentage"))
        return TickerInfo(
            symbol=symbol,
            last=last,
            bid=_to_float(data.get("bid")),
            ask=_to_float(data.get("ask")),
            percentage=pct,
            high=_to_float(data.get("high")),
            low=_to_float(data.get("low")),
            quote_volume=_to_float(data.get("quoteVolume")),
            open_price=_extract_open_price(data, last, pct),
        )

    async def get_balances(self) -> PortfolioSnapshot:
        """Fetch non-zero spot balances and estimate total portfolio value in USDT."""
        exchange = self._ensure_ready()
        self._require_credentials()
        try:
            raw_balance = await exchange.fetch_balance()
        except ccxt.BaseError as exc:
            raise ExchangeError(f"Could not fetch account balances: {exc}") from exc

        totals = raw_balance.get("total") or {}
        frees = raw_balance.get("free") or {}
        useds = raw_balance.get("used") or {}

        non_zero: list[tuple[str, float, float, float]] = []
        for asset, total_val in totals.items():
            total = _to_float(total_val) or 0.0
            if total > 0:
                free = _to_float(frees.get(asset)) or 0.0
                used = _to_float(useds.get(asset)) or 0.0
                non_zero.append((asset, free, used, total))

        markets = exchange.markets or {}
        pairs_to_price = [
            f"{asset}/USDT"
            for asset, _, _, _ in non_zero
            if asset != "USDT" and f"{asset}/USDT" in markets
        ]

        prices: dict[str, float] = {}
        if pairs_to_price:
            tickers = await self.get_tickers_batch(pairs_to_price)
            for pair, ticker in tickers.items():
                if ticker.last > 0:
                    prices[pair] = ticker.last

        balances: list[AssetBalance] = []
        total_usdt = 0.0
        for asset, free, used, total in non_zero:
            if asset == "USDT":
                usdt_value: float | None = total
            else:
                pair_price = prices.get(f"{asset}/USDT")
                usdt_value = total * pair_price if pair_price is not None else None

            if usdt_value is not None:
                total_usdt += usdt_value

            balances.append(
                AssetBalance(
                    asset=asset,
                    free=free,
                    used=used,
                    total=total,
                    usdt_value=usdt_value,
                )
            )

        balances.sort(
            key=lambda b: (
                b.usdt_value if b.usdt_value is not None else -1.0,
                b.total,
            ),
            reverse=True,
        )
        return PortfolioSnapshot(balances=balances, total_usdt=total_usdt)

    def parse_amount_spec(self, raw_amount: str) -> tuple[float, bool]:
        """Parse an amount string like '0.001' or '50usdt' into (value, is_quote)."""
        cleaned = raw_amount.strip().lower()
        if not cleaned:
            raise ExchangeError("Amount cannot be empty.")

        is_quote = cleaned.endswith("usdt")
        num_str = cleaned[:-4].strip() if is_quote else cleaned

        try:
            value = float(num_str)
        except ValueError as exc:
            raise ExchangeError(f"Invalid amount: {raw_amount}") from exc

        if not math.isfinite(value) or value <= 0:
            raise ExchangeError("Amount must be a positive number.")

        return value, is_quote

    async def preview_order(
        self,
        raw_symbol: str,
        side: Literal["buy", "sell"],
        raw_amount: str,
        limit_price: float | None = None,
        enforce_max_cap: bool = True,
    ) -> OrderPreview:
        """Validate order inputs, check safety limits, and return an OrderPreview."""
        exchange = self._ensure_ready()
        symbol = self.normalize_symbol(raw_symbol)
        market = exchange.markets[symbol]
        quote_currency = market.get("quote") or symbol.split("/")[1]

        value, is_quote = self.parse_amount_spec(raw_amount)
        ticker = await self.get_ticker(symbol)

        order_type: Literal["market", "limit"] = "market"
        rounded_limit_price: float | None = None

        if limit_price is not None:
            if not math.isfinite(limit_price) or limit_price <= 0:
                raise ExchangeError("Limit price must be a positive number.")
            order_type = "limit"
            rounded_limit_price = float(exchange.price_to_precision(symbol, limit_price))
            ref_price = rounded_limit_price
        else:
            if ticker.last <= 0:
                raise ExchangeError(f"No valid market price available for {symbol}.")
            ref_price = ticker.last

        if is_quote:
            if quote_currency.upper() != "USDT":
                raise ExchangeError(
                    f"Quote-denominated 'usdt' amounts require a USDT pair (got {symbol})."
                )
            base_qty = value / ref_price
        else:
            base_qty = value

        try:
            rounded_amount = float(exchange.amount_to_precision(symbol, base_qty))
        except ccxt.BaseError as exc:
            raise ExchangeError(f"Invalid order quantity for {symbol}: {exc}") from exc

        if rounded_amount <= 0:
            raise ExchangeError("Order amount is too small after exchange precision rounding.")

        estimated_total = rounded_amount * ref_price
        estimated_usdt = await self._estimate_usdt_value(quote_currency, estimated_total)

        if (
            enforce_max_cap
            and estimated_usdt is not None
            and estimated_usdt > self._settings.max_order_usdt
        ):
            raise ExchangeError(
                f"Order value (~{estimated_usdt:.2f} USDT) exceeds MAX_ORDER_USDT "
                f"({self._settings.max_order_usdt:.2f} USDT)."
            )

        limits = market.get("limits") or {}
        min_amount = _to_float((limits.get("amount") or {}).get("min"))
        if min_amount is not None and rounded_amount < min_amount:
            raise ExchangeError(
                f"Order amount {rounded_amount:g} is below minimum lot size {min_amount:g} for {symbol}."
            )

        min_cost = _to_float((limits.get("cost") or {}).get("min"))
        if min_cost is not None and estimated_total < min_cost:
            raise ExchangeError(
                f"Order notional {estimated_total:.4f} {quote_currency} is below minimum "
                f"{min_cost:g} {quote_currency} for {symbol}."
            )

        return OrderPreview(
            symbol=symbol,
            side=side,
            order_type=order_type,
            amount=rounded_amount,
            limit_price=rounded_limit_price,
            reference_price=ref_price,
            estimated_total=estimated_total,
            quote_currency=quote_currency,
        )

    async def _estimate_usdt_value(
        self, quote_currency: str, quote_amount: float
    ) -> float | None:
        quote_upper = quote_currency.upper()
        if quote_upper == "USDT":
            return quote_amount

        exchange = self._ensure_ready()
        conversion_pair = f"{quote_upper}/USDT"
        if conversion_pair in (exchange.markets or {}):
            try:
                ticker = await exchange.fetch_ticker(conversion_pair)
                rate = _to_float((ticker or {}).get("last"))
                if rate is not None:
                    return quote_amount * rate
            except Exception:
                return None
        return None

    async def place_order(self, preview: OrderPreview) -> OrderResult:
        """Submit a confirmed OrderPreview to Binance."""
        exchange = self._ensure_ready()
        self._require_credentials()
        try:
            order = await exchange.create_order(
                preview.symbol,
                preview.order_type,
                preview.side,
                preview.amount,
                preview.limit_price,
            )
        except ccxt.InsufficientFunds as exc:
            raise ExchangeError(f"Insufficient balance for order: {exc}") from exc
        except ccxt.BaseError as exc:
            raise ExchangeError(f"Order rejected by Binance: {exc}") from exc

        return OrderResult(
            order_id=str(order.get("id") or ""),
            symbol=str(order.get("symbol") or preview.symbol),
            side=str(order.get("side") or preview.side),
            order_type=str(order.get("type") or preview.order_type),
            status=str(order.get("status") or "unknown"),
            amount=_to_float(order.get("amount")) or preview.amount,
            filled=_to_float(order.get("filled")) or 0.0,
            average_price=_to_float(order.get("average")) or _to_float(order.get("price")),
            cost=_to_float(order.get("cost")),
        )

    async def get_open_orders(self, raw_symbol: str | None = None) -> list[OpenOrder]:
        """List currently open spot orders, optionally filtered by symbol."""
        exchange = self._ensure_ready()
        self._require_credentials()
        symbol = self.normalize_symbol(raw_symbol) if raw_symbol else None
        try:
            orders = await exchange.fetch_open_orders(symbol)
        except ccxt.BaseError as exc:
            raise ExchangeError(f"Could not fetch open orders: {exc}") from exc

        result: list[OpenOrder] = []
        for o in orders or []:
            result.append(
                OpenOrder(
                    order_id=str(o.get("id") or ""),
                    symbol=str(o.get("symbol") or ""),
                    side=str(o.get("side") or ""),
                    order_type=str(o.get("type") or ""),
                    price=_to_float(o.get("price")),
                    amount=_to_float(o.get("amount")) or 0.0,
                    filled=_to_float(o.get("filled")) or 0.0,
                    remaining=_to_float(o.get("remaining")) or 0.0,
                    status=str(o.get("status") or "open"),
                )
            )
        return result

    async def cancel_order(
        self, order_id: str, raw_symbol: str | None = None
    ) -> dict[str, Any]:
        """Cancel an open order; auto-detects symbol when omitted."""
        exchange = self._ensure_ready()
        self._require_credentials()
        target_id = str(order_id).strip()
        if not target_id:
            raise ExchangeError("Order ID cannot be empty.")

        if raw_symbol:
            symbol = self.normalize_symbol(raw_symbol)
        else:
            open_orders = await self.get_open_orders()
            match = next((o for o in open_orders if o.order_id == target_id), None)
            if match is None:
                raise ExchangeError(
                    f"Open order #{target_id} not found. Specify the symbol, e.g. /cancel {target_id} BTC/USDT."
                )
            symbol = match.symbol

        try:
            return await exchange.cancel_order(target_id, symbol)
        except ccxt.BaseError as exc:
            raise ExchangeError(
                f"Could not cancel order #{target_id} ({symbol}): {exc}"
            ) from exc

    async def get_recent_trades(
        self, raw_symbol: str, limit: int = 5
    ) -> list[TradeInfo]:
        """Fetch recent account trades for a symbol, most recent first."""
        exchange = self._ensure_ready()
        self._require_credentials()
        symbol = self.normalize_symbol(raw_symbol)
        try:
            trades = await exchange.fetch_my_trades(symbol, limit=limit)
        except ccxt.BaseError as exc:
            raise ExchangeError(f"Could not fetch trade history for {symbol}: {exc}") from exc

        items = [
            TradeInfo(
                trade_id=str(t.get("id") or ""),
                order_id=str(t["order"]) if t.get("order") is not None else None,
                symbol=str(t.get("symbol") or symbol),
                side=str(t.get("side") or ""),
                price=_to_float(t.get("price")) or 0.0,
                amount=_to_float(t.get("amount")) or 0.0,
                cost=_to_float(t.get("cost")) or 0.0,
                timestamp_ms=t.get("timestamp"),
                datetime_str=t.get("datetime"),
            )
            for t in (trades or [])
        ]
        items.sort(key=lambda item: item.timestamp_ms or 0, reverse=True)
        return items[:limit]

    async def get_ohlcv(
        self, raw_symbol: str, timeframe: str = "1h", limit: int = 100
    ) -> list[list[float]]:
        """Fetch OHLCV candles for a symbol, falling back to public market data on sparse Testnet."""
        exchange = self._ensure_ready()
        tf = timeframe.strip().lower()
        if tf not in SUPPORTED_TIMEFRAMES:
            raise ExchangeError(
                f"Unsupported timeframe '{timeframe}'. Use one of: {', '.join(sorted(SUPPORTED_TIMEFRAMES))}"
            )
        symbol = self.normalize_symbol(raw_symbol)
        try:
            candles = await exchange.fetch_ohlcv(symbol, timeframe=tf, limit=limit)
        except ccxt.BaseError as exc:
            raise ExchangeError(f"Could not fetch OHLCV for {symbol} ({tf}): {exc}") from exc

        candles = candles or []
        if (
            self._settings.binance_mode in ("testnet", "demo")
            and len(candles) < min(limit, 50)
        ):
            market = (exchange.markets or {}).get(symbol) or {}
            market_id = str(market.get("id") or symbol.replace("/", ""))
            public_candles = await self._fetch_public_klines(market_id, tf, limit)
            if len(public_candles) > len(candles):
                return public_candles
        return candles

    async def _fetch_public_klines(
        self, market_id: str, timeframe: str, limit: int
    ) -> list[list[float]]:
        """Fetch historical klines from Binance's public market-data endpoint (read-only)."""
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(
                    "https://data-api.binance.vision/api/v3/klines",
                    params={"symbol": market_id, "interval": timeframe, "limit": limit},
                )
                resp.raise_for_status()
                raw = resp.json()
            if not isinstance(raw, list):
                return []
            return [
                [
                    int(k[0]),
                    float(k[1]),
                    float(k[2]),
                    float(k[3]),
                    float(k[4]),
                    float(k[5]),
                ]
                for k in raw
            ]
        except Exception:
            logger.debug(
                "Public kline fallback failed for %s (%s)", market_id, timeframe, exc_info=True
            )
            return []

    async def get_tickers_batch(self, symbols: list[str]) -> dict[str, TickerInfo]:
        """Fetch tickers for multiple symbols in one batch with per-symbol fallback."""
        exchange = self._ensure_ready()
        unique: list[str] = []
        seen: set[str] = set()
        for raw in symbols:
            try:
                norm = self.normalize_symbol(raw)
            except ExchangeError:
                continue
            if norm not in seen:
                seen.add(norm)
                unique.append(norm)

        if not unique:
            return {}

        result: dict[str, TickerInfo] = {}
        try:
            raw_tickers = (
                await exchange.fetch_tickers()
                if len(unique) > 40
                else await exchange.fetch_tickers(unique)
            )
            for sym, data in (raw_tickers or {}).items():
                if sym in seen and isinstance(data, dict):
                    last = _to_float(data.get("last"))
                    if last is None:
                        last = _to_float(data.get("close")) or 0.0
                    pct = _to_float(data.get("percentage"))
                    result[sym] = TickerInfo(
                        symbol=sym,
                        last=last,
                        bid=_to_float(data.get("bid")),
                        ask=_to_float(data.get("ask")),
                        percentage=pct,
                        high=_to_float(data.get("high")),
                        low=_to_float(data.get("low")),
                        quote_volume=_to_float(data.get("quoteVolume")),
                        open_price=_extract_open_price(data, last, pct),
                    )
        except Exception:
            logger.debug("Batch fetch_tickers failed", exc_info=True)

        if len(unique) <= 15:
            for sym in unique:
                if sym not in result:
                    try:
                        result[sym] = await self.get_ticker(sym)
                    except ExchangeError:
                        continue
        return result

    async def get_orderbook_summary(
        self, raw_symbol: str, depth: int = 5
    ) -> OrderBookSummary:
        """Fetch top-N order book depth and calculate spread metrics."""
        exchange = self._ensure_ready()
        symbol = self.normalize_symbol(raw_symbol)
        try:
            book = await exchange.fetch_order_book(symbol, limit=depth)
        except ccxt.BaseError as exc:
            raise ExchangeError(f"Could not fetch order book for {symbol}: {exc}") from exc

        bids = [(float(p), float(q)) for p, q in (book.get("bids") or [])[:depth]]
        asks = [(float(p), float(q)) for p, q in (book.get("asks") or [])[:depth]]
        best_bid = bids[0][0] if bids else 0.0
        best_ask = asks[0][0] if asks else 0.0
        spread_abs = max(0.0, best_ask - best_bid) if best_bid and best_ask else 0.0
        mid = (best_bid + best_ask) / 2.0 if best_bid and best_ask else 0.0
        spread_pct = (spread_abs / mid * 100.0) if mid > 0 else 0.0
        bid_vol = sum(q for _, q in bids)
        ask_vol = sum(q for _, q in asks)

        return OrderBookSummary(
            symbol=symbol,
            bids=bids,
            asks=asks,
            spread_abs=spread_abs,
            spread_pct=spread_pct,
            bid_volume=bid_vol,
            ask_volume=ask_vol,
        )

    async def execute_market_order_usdt(
        self,
        raw_symbol: str,
        side: Literal["buy", "sell"],
        usdt_amount: float,
    ) -> OrderResult:
        """Validate and immediately execute a quote-denominated market order."""
        preview = await self.preview_order(raw_symbol, side, f"{usdt_amount}usdt")
        return await self.place_order(preview)

    async def execute_market_order_base(
        self,
        raw_symbol: str,
        side: Literal["buy", "sell"],
        base_amount: float,
        enforce_max_cap: bool = True,
    ) -> OrderResult:
        """Validate and immediately execute a base-denominated market order."""
        preview = await self.preview_order(
            raw_symbol, side, f"{base_amount:.12f}", enforce_max_cap=enforce_max_cap
        )
        return await self.place_order(preview)

    async def cancel_all_orders(self, raw_symbol: str | None = None) -> int:
        """Cancel all open orders (optionally filtered by symbol) and return count."""
        open_orders = await self.get_open_orders(raw_symbol)
        exchange = self._ensure_ready()
        cancelled = 0
        for order in open_orders:
            try:
                await exchange.cancel_order(order.order_id, order.symbol)
                cancelled += 1
            except ccxt.BaseError as exc:
                logger.warning(
                    "Failed cancelling order #%s (%s): %s",
                    order.order_id,
                    order.symbol,
                    exc,
                )
        return cancelled

    async def get_free_balance(self, asset: str) -> float:
        """Return free spot balance for a single asset, or 0.0 if absent."""
        exchange = self._ensure_ready()
        self._require_credentials()
        try:
            raw_balance = await exchange.fetch_balance()
        except ccxt.BaseError as exc:
            raise ExchangeError(f"Could not fetch balance for {asset}: {exc}") from exc
        frees = raw_balance.get("free") or {}
        return _to_float(frees.get(asset.upper())) or 0.0


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None
