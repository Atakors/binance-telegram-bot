"""Application settings loaded from environment variables and .env."""

from __future__ import annotations

from typing import Literal
from urllib.parse import urlencode

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime configuration for the Binance Telegram bot."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    telegram_bot_token: str = Field(default="", alias="TELEGRAM_BOT_TOKEN")
    allowed_user_ids_raw: str = Field(default="", alias="ALLOWED_USER_IDS")
    binance_api_key: str = Field(default="", alias="BINANCE_API_KEY")
    binance_api_secret: str = Field(default="", alias="BINANCE_API_SECRET")
    binance_mode: Literal["testnet", "demo", "live"] = Field(
        default="testnet", alias="BINANCE_MODE"
    )
    default_quote: str = Field(default="USDT", alias="DEFAULT_QUOTE")
    max_order_usdt: float = Field(default=500.0, gt=0, alias="MAX_ORDER_USDT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    database_path: str = Field(default="data/bot.db", alias="DATABASE_PATH")
    engine_poll_seconds: int = Field(default=15, ge=5, alias="ENGINE_POLL_SECONDS")
    auto_trade_enabled: bool = Field(default=True, alias="AUTO_TRADE_ENABLED")
    cf_analyzer_url: str = Field(default="", alias="CF_ANALYZER_URL")
    cf_analyzer_token: str = Field(default="", alias="CF_ANALYZER_TOKEN")
    cf_analyzer_timeout: float = Field(default=30.0, gt=0, alias="CF_ANALYZER_TIMEOUT")
    chart_app_url: str = Field(default="", alias="CHART_APP_URL")
    render_external_url: str = Field(default="", alias="RENDER_EXTERNAL_URL")

    @property
    def allowed_user_ids(self) -> frozenset[int]:
        """Parse comma-separated Telegram user IDs into a frozen set of ints."""
        if not self.allowed_user_ids_raw.strip():
            return frozenset()

        parsed: set[int] = set()
        for part in self.allowed_user_ids_raw.split(","):
            token = part.strip()
            if not token:
                continue
            try:
                parsed.add(int(token))
            except ValueError as exc:
                raise ValueError(
                    f"Invalid Telegram user ID in ALLOWED_USER_IDS: {token!r}"
                ) from exc
        return frozenset(parsed)

    @property
    def mode_label(self) -> str:
        """Human-readable label for the active Binance trading environment."""
        labels = {
            "testnet": "TESTNET",
            "demo": "DEMO",
            "live": "LIVE ⚠️",
        }
        return labels[self.binance_mode]

    @property
    def has_binance_credentials(self) -> bool:
        """Return True when both Binance API key and secret are non-empty."""
        return bool(self.binance_api_key.strip() and self.binance_api_secret.strip())

    @property
    def has_ai_analyzer(self) -> bool:
        """Return True when a Cloudflare AI market analyzer Worker URL is configured."""
        return bool(self.cf_analyzer_url.strip())

    def chart_url(
        self,
        symbol: str = "BTC/USDT",
        timeframe: str = "15m",
        watchlist: list[str] | None = None,
    ) -> str | None:
        """Return the HTTPS Telegram Mini App live chart URL, or None if unavailable."""
        custom = self.chart_app_url.strip()
        render = self.render_external_url.strip()
        if custom:
            base = custom.rstrip("/")
            if "/chart" not in base:
                base = f"{base}/chart"
        elif render:
            base = f"{render.rstrip('/')}/chart"
        else:
            return None

        if not base.startswith("https://"):
            return None

        compact_symbol = symbol.replace("/", "").upper() or "BTCUSDT"
        tf = timeframe.strip().lower() or "15m"
        params: dict[str, str] = {"symbol": compact_symbol, "tf": tf}
        if watchlist is not None:
            compact_coins: list[str] = []
            for item in watchlist[:8]:
                code = item.replace("/", "").upper()
                if code and code not in compact_coins:
                    compact_coins.append(code)
            if compact_symbol not in compact_coins:
                compact_coins.insert(0, compact_symbol)
            if compact_coins:
                params["coins"] = ",".join(compact_coins)

        sep = "&" if "?" in base else "?"
        return f"{base}{sep}{urlencode(params)}"
