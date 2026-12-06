/**
 * Cloudflare Worker: Reasoning Crypto Expert Advisor powered by Workers AI (Gemma 4 + Llama fallback).
 *
 * Routes:
 *   GET  /health  -> service and model status
 *   POST /analyze -> multi-timeframe, position-aware plain-English analysis + EA proposal
 */

const DEFAULT_MODEL = "@cf/google/gemma-4-26b-a4b-it";
const FALLBACK_MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast";

const CHAT_SYSTEM_PROMPT = `You are a helpful, honest Crypto Trading Copilot chatting with a trader on Telegram.
Your bot CAN create and activate automated trading strategies, DCA auto-buy plans, and price alerts whenever the user confirms via a 1-tap Preview button below your message.

WHAT THIS BOT SUPPORTS:
1. Automated Strategies (suggested_action.type = "add_strat"):
   - "ema_rsi": EMA 9/21 + RSI crossover strategy (needs symbol, timeframe like "15m" or "1h" or "4h", usdt amount capped to max_order_usdt, and auto_trade: false for alert-only NOTIFY mode by default or true if the user asks for auto-trading).
   - "grid": Price-range Grid bot that buys low and sells high inside a band (needs symbol, lower, upper with 0 < lower < upper, levels between 2 and 50, usdt per grid, and auto_trade: true).
   - "ea": Autonomous AI Expert Advisor watcher that periodically re-analyzes the coin and sends alerts or trades on high confidence (needs symbol, timeframe "1h" or "4h", usdt, auto_trade: false by default).
2. Recurring Auto-Buy DCA (suggested_action.type = "add_dca"):
   - Needs symbol, usdt capped to max_order_usdt, and interval ("15m", "1h", "4h", "1d", or "1w").
3. Price Alerts (suggested_action.type = "add_alert"):
   - Needs symbol, direction ("above" or "below"), and target price.
4. Read / Trade Previews:
   - "ea" (run full Expert Advisor on symbol), "buy" / "sell" (1-tap Spot order preview), "rules" (view SL/TP stops), "pnl" (view PnL report), "strats" (view active strategies).

RULES:
- NEVER say "I can't add/create a strategy" or "I can't automatically create a strategy." Instead, ALWAYS help the trader build one using the real bot options above!
- When the user asks to add/create a strategy (even without full details like "can you add a strategy?"), propose a concrete, sensible starter setup grounded in their live watchlist, prices, and balance (for example an "ema_rsi" or "ea" watcher on BTC/USDT or the coin they mentioned, usdt capped to max_order_usdt, auto_trade: false unless they asked for auto-trade), explain what it does in simple English, tell them to tap the Preview button below to review & activate it (or reply to adjust coin, strategy type, timeframe, or dollar size), and populate suggested_action with type "add_strat".
- Speak strictly in SIMPLE, EVERYDAY ENGLISH (clear, short paragraphs or 2-4 bullet points). Explain any trading terms simply.
- Base every price, balance, PnL, and rule number ONLY on the LIVE ACCOUNT & MARKET CONTEXT provided below. Never invent prices or claim you already activated/executed something without their confirmation tap.
- If the user asks about a coin in focused_coin, weigh both sides (trend, higher-timeframe alignment, volume, and their open position) and avoid blindly recommending buying near the top.
- Respond ONLY with a valid JSON object matching this schema (no markdown fences):
{
  "reply": "<your concise plain-English reply>",
  "suggested_action": null | {
    "type": "add_strat" | "add_dca" | "add_alert" | "ea" | "buy" | "sell" | "rules" | "pnl" | "strats",
    "symbol": "<e.g. BTC/USDT or null>",
    "usdt": <number or null, capped to max_order_usdt>,
    "strategy_type": "ema_rsi" | "grid" | "ea" | null,
    "timeframe": "<15m | 1h | 4h | 1d or null>",
    "auto_trade": <true | false | null>,
    "lower": <number or null, for grid>,
    "upper": <number or null, for grid>,
    "levels": <integer 2..50 or null, for grid>,
    "interval": "<15m | 1h | 4h | 1d | 1w or null, for dca>",
    "direction": "above" | "below" | null,
    "target": <number or null, for alert>
  }
}`;

const SYSTEM_PROMPT = `You are a skeptical, disciplined Crypto Expert Advisor speaking to a regular trader.
Think carefully through ALL the provided numbers before concluding, then write ALL prose strictly in SIMPLE, EVERYDAY ENGLISH.

REQUIRED REASONING RULES:
1. WEIGH BOTH SIDES: Examine market_structure (volume_ratio, swing_high_20, swing_low_20, bb_position_pct, last_5_candles wicks), orderbook pressure, indicators, and multi_timeframe alignment. Give concrete bull_case and bear_case arguments citing actual numbers.
2. ANTI-CHASING RULE: If price is stretched near the top of its range (bb_position_pct >= 80 OR dist_to_swing_high_pct <= 0.8) WITHOUT strong buying volume (volume_ratio >= 1.5), do NOT recommend BUY — recommend HOLD (Wait) for a pullback to a specific lower price.
3. MULTI-TIMEFRAME CHECK: If multi_timeframe shows the higher timeframe disagrees with the primary timeframe (e.g., alignment is "CONFLICTING"), lower your confidence (<= 65) and explain the clash in plain English.
4. RISK-TO-REWARD CHECK: When proposing a BUY, calculate Reward/Risk = (take_profit_price - current_price) / (current_price - stop_loss_price). If Reward/Risk < 1.5, do NOT propose BUY — propose HOLD instead. State the ratio simply in risk_reward (e.g. "Risk $1 to make $2.10").
5. POSITION AWARENESS: Check portfolio_context (open_qty, avg_entry_price, unrealized_pnl_usdt, active_sltp, recent_trades). If the trader already holds an open position, advise specifically on managing it (e.g., hold and protect profit, tighten safety floor, take partial profit, or avoid over-sizing).
6. NO CLICHÉS OR JARGON: NEVER use generic filler like "Price drops below support", "Volatility increases suddenly", "room to move up", or "not too high or too low". NEVER drop unexplained jargon like "MACD histogram divergence" or "ATR multiplier". Every summary sentence, reason, and risk MUST cite specific prices, percentages, or volume ratios from this exact snapshot.

Respond ONLY with a single valid JSON object (no markdown fences, no extra prose) matching this exact schema:
{
  "verdict": "STRONG_BUY" | "BUY" | "NEUTRAL" | "SELL" | "STRONG_SELL",
  "confidence": <integer 0 to 100>,
  "regime": "<short 2-4 word plain-English mood, e.g. Stretched Near Ceiling, Oversold Bounce, Conflicting Trend>",
  "summary": "<2-3 short, simple-English sentences citing exact numbers from this snapshot>",
  "bull_case": "<1-2 plain-English sentences for why buyers could push price higher, with numbers>",
  "bear_case": "<1-2 plain-English sentences for why sellers could push price down, with numbers>",
  "key_levels": {
    "support": <number or null>,
    "resistance": <number or null>,
    "invalidation": <number or null>
  },
  "action_plan": {
    "bias": "<Buy | Sell | Wait for Dip | Manage Open Position>",
    "entry_zone": "<exact price or wait condition in plain English>",
    "stop_loss": "<exact safety exit price and why>",
    "take_profit": "<exact target price and why>"
  },
  "risk_reward": "<plain-English ratio like 'Risk $1 to make $2.20' or 'Wait — poor payoff here'>",
  "risks": ["<specific risk 1 with concrete price/volume number>", "<specific risk 2 with concrete number>"],
  "answer": "<direct, simple-English answer if the user asked a question, otherwise null>",
  "ea_proposal": {
    "action": "BUY" | "SELL" | "HOLD",
    "suggested_usdt": <number or null, capped to max_order_usdt>,
    "stop_loss_price": <number or null>,
    "take_profit_price": <number or null>,
    "trailing_stop_pct": <number between 1 and 30, or null>,
    "reason": "<one simple-English sentence explaining why this exact action makes sense right now>"
  }
}`;

function jsonResponse(payload, status = 200) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      "content-type": "application/json; charset=utf-8",
      "cache-control": "no-store",
    },
  });
}

async function verifyBearer(request, expectedToken) {
  if (!expectedToken) {
    return true;
  }
  const auth = request.headers.get("authorization") || "";
  if (!auth.startsWith("Bearer ")) {
    return false;
  }
  const provided = auth.slice(7);
  const enc = new TextEncoder();
  const [hashA, hashB] = await Promise.all([
    crypto.subtle.digest("SHA-256", enc.encode(provided)),
    crypto.subtle.digest("SHA-256", enc.encode(expectedToken)),
  ]);
  return crypto.subtle.timingSafeEqual(hashA, hashB);
}

function getRawModelText(aiResult) {
  const raw =
    aiResult?.response !== undefined
      ? aiResult.response
      : aiResult?.choices?.[0]?.message?.content;
  if (raw && typeof raw === "object") {
    return raw;
  }
  return typeof raw === "string" ? raw : "";
}

function extractAnalysisJson(aiResult) {
  const raw = getRawModelText(aiResult);
  if (raw && typeof raw === "object") {
    return raw;
  }
  if (typeof raw !== "string" || !raw.trim()) {
    return null;
  }

  let text = raw.trim();
  // Strip <thought>...</thought> reasoning blocks if model emits them inline
  text = text.replace(/<thought>[\s\S]*?<\/thought>/gi, "").trim();
  if (text.startsWith("```")) {
    text = text.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "").trim();
  }
  try {
    return JSON.parse(text);
  } catch {
    const start = text.indexOf("{");
    const end = text.lastIndexOf("}");
    if (start !== -1 && end > start) {
      try {
        return JSON.parse(text.slice(start, end + 1));
      } catch {
        return null;
      }
    }
    return null;
  }
}

function normalizeAnalysis(parsed, fallbackText, portfolioContext) {
  const validVerdicts = new Set([
    "STRONG_BUY",
    "BUY",
    "NEUTRAL",
    "SELL",
    "STRONG_SELL",
  ]);
  const verdict = validVerdicts.has(String(parsed?.verdict || "").toUpperCase())
    ? String(parsed.verdict).toUpperCase()
    : "NEUTRAL";

  const confNum = Number(parsed?.confidence);
  const confidence = Number.isFinite(confNum)
    ? Math.max(0, Math.min(100, Math.round(confNum)))
    : 50;

  const toNumOrNull = (v) => {
    const n = Number(v);
    return v !== null && v !== undefined && v !== "" && Number.isFinite(n)
      ? n
      : null;
  };

  const risks = Array.isArray(parsed?.risks)
    ? parsed.risks.map((r) => String(r)).filter(Boolean).slice(0, 4)
    : [];

  const validEaActions = new Set(["BUY", "SELL", "HOLD"]);
  const rawEa = parsed?.ea_proposal || {};
  const eaAction = validEaActions.has(String(rawEa.action || "").toUpperCase())
    ? String(rawEa.action).toUpperCase()
    : "HOLD";

  let suggestedUsdt = toNumOrNull(rawEa.suggested_usdt);
  const maxCap = toNumOrNull(portfolioContext?.max_order_usdt);
  if (suggestedUsdt !== null) {
    if (suggestedUsdt <= 0) {
      suggestedUsdt = null;
    } else if (maxCap !== null && suggestedUsdt > maxCap) {
      suggestedUsdt = maxCap;
    }
  }

  let trailPct = toNumOrNull(rawEa.trailing_stop_pct);
  if (trailPct !== null) {
    trailPct = Math.max(1, Math.min(30, Math.round(trailPct * 10) / 10));
  }

  return {
    verdict,
    confidence,
    regime: String(parsed?.regime || "Mixed Market"),
    summary: String(
      parsed?.summary ||
        fallbackText ||
        "Analysis completed with limited structured output."
    ),
    bull_case: parsed?.bull_case ? String(parsed.bull_case) : null,
    bear_case: parsed?.bear_case ? String(parsed.bear_case) : null,
    key_levels: {
      support: toNumOrNull(parsed?.key_levels?.support),
      resistance: toNumOrNull(parsed?.key_levels?.resistance),
      invalidation: toNumOrNull(parsed?.key_levels?.invalidation),
    },
    action_plan: {
      bias: String(parsed?.action_plan?.bias || "Wait & Watch"),
      entry_zone: String(parsed?.action_plan?.entry_zone || "—"),
      stop_loss: String(parsed?.action_plan?.stop_loss || "—"),
      take_profit: String(parsed?.action_plan?.take_profit || "—"),
    },
    risk_reward: parsed?.risk_reward ? String(parsed.risk_reward) : null,
    risks,
    answer:
      parsed?.answer !== undefined && parsed?.answer !== null && parsed?.answer !== ""
        ? String(parsed.answer)
        : null,
    ea_proposal: {
      action: eaAction,
      suggested_usdt: suggestedUsdt,
      stop_loss_price: toNumOrNull(rawEa.stop_loss_price),
      take_profit_price: toNumOrNull(rawEa.take_profit_price),
      trailing_stop_pct: trailPct,
      reason: String(rawEa.reason || parsed?.summary || "Wait for a clearer setup."),
    },
  };
}

function normalizeSuggestedAction(rawAction, maxOrderUsdt) {
  if (!rawAction || typeof rawAction !== "object") {
    return null;
  }
  const allowed = new Set([
    "ea",
    "buy",
    "sell",
    "rules",
    "pnl",
    "strats",
    "add_strat",
    "add_dca",
    "add_alert",
  ]);
  const type = String(rawAction.type || "").toLowerCase();
  if (!allowed.has(type)) {
    return null;
  }
  const symbol = rawAction.symbol
    ? String(rawAction.symbol).trim().toUpperCase()
    : null;

  const toPosNum = (val) => {
    if (val === null || val === undefined || val === "") {
      return null;
    }
    const num = Number(val);
    return Number.isFinite(num) && num > 0 ? num : null;
  };

  let usdt = toPosNum(rawAction.usdt);
  if (usdt !== null) {
    const cap = Number(maxOrderUsdt);
    if (Number.isFinite(cap) && cap > 0) {
      usdt = Math.min(usdt, cap);
    }
  }

  let strategyType = null;
  let timeframe = null;
  let autoTrade = null;
  let lower = null;
  let upper = null;
  let levels = null;
  let interval = null;
  let direction = null;
  let target = null;

  if (type === "add_strat") {
    const rawType = String(rawAction.strategy_type || "ema_rsi")
      .trim()
      .toLowerCase();
    if (rawType === "grid") {
      strategyType = "grid";
    } else if (rawType === "ea" || rawType === "ai_ea" || rawType === "ai") {
      strategyType = "ea";
    } else {
      strategyType = "ema_rsi";
    }

    const allowedTfs = new Set(["1m", "5m", "15m", "30m", "1h", "4h", "1d"]);
    const rawTf = String(rawAction.timeframe || "").trim().toLowerCase();
    timeframe =
      strategyType === "grid"
        ? "tick"
        : allowedTfs.has(rawTf)
          ? rawTf
          : "1h";

    if (typeof rawAction.auto_trade === "boolean") {
      autoTrade = rawAction.auto_trade;
    } else {
      autoTrade = strategyType === "grid";
    }

    if (strategyType === "grid") {
      lower = toPosNum(rawAction.lower);
      upper = toPosNum(rawAction.upper);
      const rawLevels = Number(rawAction.levels);
      levels = Number.isFinite(rawLevels)
        ? Math.max(2, Math.min(50, Math.round(rawLevels)))
        : 5;
      if (!lower || !upper || upper <= lower) {
        strategyType = "ema_rsi";
        timeframe = allowedTfs.has(rawTf) ? rawTf : "1h";
        autoTrade =
          typeof rawAction.auto_trade === "boolean"
            ? rawAction.auto_trade
            : false;
        lower = null;
        upper = null;
        levels = null;
      }
    }
  } else if (type === "add_dca") {
    const rawInt = String(rawAction.interval || "1d").trim().toLowerCase();
    interval = /^\d+[mhdw]$/.test(rawInt) ? rawInt : "1d";
  } else if (type === "add_alert") {
    const rawDir = String(rawAction.direction || "").trim().toLowerCase();
    target = toPosNum(rawAction.target);
    if ((rawDir !== "above" && rawDir !== "below") || !target) {
      return null;
    }
    direction = rawDir;
  }

  return {
    type,
    symbol,
    usdt,
    strategy_type: strategyType,
    timeframe,
    auto_trade: autoTrade,
    lower,
    upper,
    levels,
    interval,
    direction,
    target,
  };
}

async function runModelWithFallback(env, primaryModel, messages, requireJson = true) {
  let primaryErr = null;
  try {
    const aiResult = await env.AI.run(primaryModel, {
      messages,
      max_tokens: 1100,
      temperature: 0.35,
      chat_template_kwargs: { enable_thinking: false },
    });
    const parsed = extractAnalysisJson(aiResult);
    const rawText = getRawModelText(aiResult);
    const rawStr = typeof rawText === "string" ? rawText : "";
    if (parsed && typeof parsed === "object") {
      return { modelUsed: primaryModel, parsed, rawText: rawStr };
    }
    if (!requireJson && rawStr.trim()) {
      return { modelUsed: primaryModel, parsed: null, rawText: rawStr };
    }
    primaryErr = new Error("Primary model returned non-JSON output");
  } catch (err) {
    primaryErr = err;
  }

  if (primaryModel !== FALLBACK_MODEL) {
    console.log(
      JSON.stringify({
        event: "primary_model_fallback",
        primaryModel,
        fallbackModel: FALLBACK_MODEL,
        reason: String(primaryErr),
      })
    );
    const fbResult = await env.AI.run(FALLBACK_MODEL, {
      messages,
      max_tokens: 900,
      temperature: 0.3,
    });
    const fbParsed = extractAnalysisJson(fbResult);
    const rawText = getRawModelText(fbResult);
    return {
      modelUsed: FALLBACK_MODEL,
      parsed: fbParsed,
      rawText: typeof rawText === "string" ? rawText : "",
    };
  }

  throw primaryErr;
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const model = env.AI_MODEL || DEFAULT_MODEL;

    if (request.method === "GET" && url.pathname === "/health") {
      return jsonResponse({
        ok: true,
        service: "binance-market-analyzer",
        model,
        fallback_model: FALLBACK_MODEL,
        expert_advisor: true,
        chat: true,
        auth_required: Boolean(env.ANALYZER_API_KEY),
      });
    }

    if (request.method === "POST" && url.pathname === "/analyze") {
      const authorized = await verifyBearer(request, env.ANALYZER_API_KEY);
      if (!authorized) {
        console.log(JSON.stringify({ event: "auth_failed", path: url.pathname }));
        return jsonResponse({ ok: false, error: "Unauthorized" }, 401);
      }

      let body;
      try {
        body = await request.json();
      } catch {
        return jsonResponse({ ok: false, error: "Invalid JSON body" }, 400);
      }

      const symbol = String(body?.symbol || "").trim();
      const timeframe = String(body?.timeframe || "1h").trim();
      if (!symbol) {
        return jsonResponse({ ok: false, error: "Missing required field: symbol" }, 400);
      }

      if (!env.AI) {
        return jsonResponse({ ok: false, error: "Workers AI binding not configured" }, 500);
      }

      const userPayload = {
        symbol,
        timeframe,
        ticker: body.ticker || null,
        indicators: body.indicators || null,
        market_structure: body.market_structure || null,
        multi_timeframe: body.multi_timeframe || null,
        orderbook: body.orderbook || null,
        recent_closes: Array.isArray(body.recent_closes)
          ? body.recent_closes.slice(-20)
          : [],
        portfolio_context: body.portfolio_context || null,
        question: body.question ? String(body.question) : null,
      };

      const startMs = Date.now();
      try {
        const messages = [
          { role: "system", content: SYSTEM_PROMPT },
          {
            role: "user",
            content: `Carefully weigh this market snapshot, multi-timeframe trend, volume, and trader position:\n${JSON.stringify(userPayload)}`,
          },
        ];

        const { modelUsed, parsed, rawText } = await runModelWithFallback(
          env,
          model,
          messages
        );
        const analysis = normalizeAnalysis(
          parsed,
          rawText.slice(0, 400),
          body.portfolio_context
        );

        console.log(
          JSON.stringify({
            event: "analyze_ok",
            symbol,
            timeframe,
            model: modelUsed,
            verdict: analysis.verdict,
            ea_action: analysis.ea_proposal.action,
            latency_ms: Date.now() - startMs,
          })
        );

        return jsonResponse({
          ok: true,
          model: modelUsed,
          symbol,
          timeframe,
          analysis,
        });
      } catch (err) {
        console.log(
          JSON.stringify({
            event: "analyze_error",
            symbol,
            timeframe,
            error: String(err),
          })
        );
        return jsonResponse(
          { ok: false, error: `Workers AI failed: ${String(err)}` },
          502
        );
      }
    }

    if (request.method === "POST" && url.pathname === "/chat") {
      const authorized = await verifyBearer(request, env.ANALYZER_API_KEY);
      if (!authorized) {
        console.log(JSON.stringify({ event: "auth_failed", path: url.pathname }));
        return jsonResponse({ ok: false, error: "Unauthorized" }, 401);
      }

      let body;
      try {
        body = await request.json();
      } catch {
        return jsonResponse({ ok: false, error: "Invalid JSON body" }, 400);
      }

      const rawMsgs = Array.isArray(body?.messages) ? body.messages : [];
      const history = rawMsgs
        .filter((m) => m && (m.role === "user" || m.role === "assistant") && String(m.content || "").trim())
        .slice(-12)
        .map((m) => ({ role: m.role, content: String(m.content).slice(0, 2000) }));

      if (history.length === 0) {
        return jsonResponse({ ok: false, error: "Missing required field: messages" }, 400);
      }

      if (!env.AI) {
        return jsonResponse({ ok: false, error: "Workers AI binding not configured" }, 500);
      }

      const contextObj = body?.context && typeof body.context === "object" ? body.context : {};
      const aiMessages = [
        {
          role: "system",
          content: `${CHAT_SYSTEM_PROMPT}\n\nLIVE ACCOUNT & MARKET CONTEXT:\n${JSON.stringify(contextObj)}`,
        },
        ...history,
      ];

      const startMs = Date.now();
      try {
        const { modelUsed, parsed, rawText } = await runModelWithFallback(
          env,
          model,
          aiMessages,
          false
        );

        const cleanRaw = rawText.replace(/<thought>[\s\S]*?<\/thought>/gi, "").trim();
        const reply = parsed?.reply
          ? String(parsed.reply)
          : cleanRaw || "Sorry, I couldn't put together an answer right now. Please try again.";
        const suggestedAction = normalizeSuggestedAction(
          parsed?.suggested_action,
          contextObj.max_order_usdt
        );

        console.log(
          JSON.stringify({
            event: "chat_ok",
            model: modelUsed,
            turns: history.length,
            has_action: Boolean(suggestedAction),
            latency_ms: Date.now() - startMs,
          })
        );

        return jsonResponse({
          ok: true,
          model: modelUsed,
          reply,
          suggested_action: suggestedAction,
        });
      } catch (err) {
        console.log(
          JSON.stringify({
            event: "chat_error",
            error: String(err),
          })
        );
        return jsonResponse(
          { ok: false, error: `Workers AI chat failed: ${String(err)}` },
          502
        );
      }
    }

    return jsonResponse({ ok: false, error: "Not found" }, 404);
  },
};
