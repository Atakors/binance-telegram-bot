# Binance Spot Testnet Telegram Trading Bot — MAX Edition

An async, SQLite-backed Telegram trading & automation suite for **Binance Spot Testnet** (`testnet.binance.vision`), built with `python-telegram-bot`, `ccxt`, and `pydantic-settings`.

## Highlights

- **Graphical Menu & Sub-Menus (`/menu`)**: Persistent bottom quick-bar (`🎛 Main Menu`, `🤖 Expert Advisor`, `📊 Markets & Charts`, `💱 Quick Trade`, `🛡 Safety & Alerts`, `💼 Portfolio`, `💬 AI Chat`, `⚙️ Bots & Settings`) and inline sub-menus with 24h price-range gauges, quick buys (`$25` / `$50` / `$100`), quick sells (`25%` / `50%` / `100%`), and pause/resume controls.
- **Simple-English Expert Advisor & AI Chat (`/ea`, `/ai`, `/chat`)**: Sends live Spot ticker, indicators, order book depth, and your free balances to a Cloudflare Worker (`worker/`) powered by `@cf/google/gemma-4-26b-a4b-it` (with Llama 3.3 fallback). Explains what's happening in plain, everyday English, supports interactive conversational `/chat` mode with rolling SQLite memory + live portfolio context, proposes 1-tap safe preview actions (never auto-executing trades from chat), and runs autonomous background EA watchers (`/ea auto`).
- **Technical & Order-Book Intelligence**: Pure-Python EMA (9/21/50), Wilder RSI(14), MACD(12,26,9), Bollinger Bands(20,2), ATR(14) (`/ta`), plus live bid/ask depth and spread (`/book`).
- **Automated Risk Protection**: Background Stop-Loss, Take-Profit (`/sltp`), and ratcheting Trailing Stop-Loss (`/trail`) watchers.
- **Smart Alerts**: One-shot Price (`/alert`) and RSI(14) (`/rsialert`) alerts pushed directly to Telegram.
- **Trading Bots**:
  - **Recurring DCA** (`/dca`): Fixed-USDT auto-buys on intervals (`15m`, `1h`, `4h`, `1d`, `1w`) with average entry tracking.
  - **Automated Bots (`/strat`) & Guided Bot Store**: Dip Buyer (`dip`), Bollinger Bounce (`bb`), Volume Breakout (`breakout`), MACD Trend (`macd`), Profit-Taker Ladder (`ladder`), EMA/RSI Crossover (`ema`), and Grid Bots (`grid`) — notify-only or auto-executing and persisted in SQLite + Cloudflare KV.
- **Portfolio PnL & Daily Digest**: Weighted-average realized & unrealized PnL (`/pnl`) and scheduled UTC daily summaries (`/digest`).
- **Free Cloud State Persistence**: Automatically backs up and restores `data/bot.db` via Cloudflare KV (`/state` on your Worker) so strategies, SL/TP rules, alerts, DCA plans, chat memory, and trade history survive Render redeploys.
- **Safety First**: Testnet default (`BINANCE_MODE=testnet`), Telegram user whitelist (`ALLOWED_USER_IDS`), per-order cap (`MAX_ORDER_USDT`), inline confirmation buttons on manual trades & `/cancelall`, and an emergency `/pause` kill switch.

## Quickstart

1. **Create a Telegram bot**: Message `@BotFather`, run `/newbot`, and copy the token.
2. **Create Binance Spot Testnet API keys**: Sign in at [Binance Spot Testnet](https://testnet.binance.vision) via GitHub and create an **HMAC_SHA256** key & secret.
3. **Configure `.env`**:
   ```powershell
   Copy-Item .env.example .env
   ```
   Fill in `TELEGRAM_BOT_TOKEN`, `BINANCE_API_KEY`, and `BINANCE_API_SECRET`.
4. **Install dependencies & run diagnostics**:
   ```powershell
   uv sync
   uv run binance-tg-bot --check
   ```
5. **Start the bot & whitelist your Telegram ID**:
   ```powershell
   uv run binance-tg-bot
   ```
   Send `/whoami` to your bot in Telegram, copy your numeric User ID into `ALLOWED_USER_IDS=<your_id>` in `.env`, and restart.

## Command Reference

| Category | Command | Example |
| :--- | :--- | :--- |
| **Dashboard** | `/menu`, `/watch [add\|rm] [sym]` | `/menu`, `/watch add SOL` |
| **AI Chat** | `/chat [question\|off\|clear]` | `/chat`, `/chat should I buy SOL?` |
| **Expert Advisor** | `/ea <sym> [tf] [question]`, `/ea auto <sym> <tf> <usdt> [auto\|notify]` | `/ea BTC`, `/ea auto BTC 1h 50 auto` |
| **Market & TA** | `/ai <sym> [tf] [question]`, `/price <sym>`, `/book <sym>`, `/ta <sym> [tf]` | `/ai BTC 1h`, `/ai ETH should I sell?` |
| **Manual Orders** | `/buy <sym> <amt> [price]`, `/sell <sym> <amt> [price]` | `/buy BTC 50usdt`, `/sell BTC 0.001 95000` |
| **Order Mgmt** | `/orders [sym]`, `/cancel <id> [sym]`, `/cancelall [sym]` | `/orders`, `/cancelall BTC` |
| **SL / TP / Trail** | `/sltp <sym> <amt> <sl> [tp]`, `/trail <sym> <amt> <pct> [tp]`, `/rules` | `/trail BTC 0.001 5` |
| **Alerts** | `/alert <sym> <above\|below> <price>`, `/rsialert <sym> <above\|below> <lvl> [tf]`, `/alerts` | `/rsialert BTC below 30 15m` |
| **DCA** | `/dca add <sym> <usdt> <interval>`, `/dca list\|toggle\|del` | `/dca add BTC 25 1d` |
| **Strategies** | `/strat dip\|bb\|breakout\|macd\|ladder\|ema\|grid ...` | `/strat dip SOL 5 30 notify` |
| **PnL & Digest** | `/balance`, `/history [sym]`, `/pnl`, `/digest <HH:MM\|off>` | `/pnl`, `/digest 08:00` |
| **Safety** | `/pause`, `/resume`, `/whoami` | `/pause` |

## Cloudflare Workers AI Setup

The analyzer Worker lives in `worker/` (`worker/wrangler.jsonc`, `worker/src/index.js`). Configure the bot in `.env` with:

- `CF_ANALYZER_URL` — deployed Worker URL (e.g. `https://binance-market-analyzer.<subdomain>.workers.dev`)
- `CF_ANALYZER_TOKEN` — bearer secret matching `ANALYZER_API_KEY` on the Worker
- `CF_ANALYZER_TIMEOUT` — request timeout in seconds (default `30`)

## Deploy on Render

This repo includes a [`render.yaml`](render.yaml) Blueprint and a built-in `/health` HTTP endpoint (auto-enabled whenever `PORT` is set):

1. Open [Render Dashboard](https://dashboard.render.com) → **New +** → **Blueprint** and connect `https://github.com/Atakors/binance-telegram-bot`.
2. Fill in the prompted environment variables (`TELEGRAM_BOT_TOKEN`, `ALLOWED_USER_IDS`, `BINANCE_API_KEY`, `BINANCE_API_SECRET`, `CF_ANALYZER_URL`, `CF_ANALYZER_TOKEN`).
3. **Stop your local bot instance** before deploying so Telegram doesn't return `409 Conflict` from two pollers using the same bot token.
4. **Region & Render plans**:
   - **Region**: `render.yaml` sets `region: frankfurt` (EU) because Binance blocks requests from Render's default US regions (`oregon`/`ohio`) with HTTP 451 (`restricted location`). If you already created a US service on Render, delete and recreate it in **Frankfurt (EU Central)** or **Singapore**.
   - **Free Web Service**: Spins down after 15 minutes without HTTP traffic (an external ping to `https://<your-app>.onrender.com/health` keeps it awake), and filesystem storage is ephemeral across restarts.
   - **Starter Plan + Persistent Disk** (recommended for 24/7 DCA/SL/TP): Mount a Render Disk at `/var/data` and set `DATABASE_PATH=/var/data/bot.db` (or use a Render **Background Worker**).

## Development

```powershell
uv sync --dev
uv run pytest -v
```
