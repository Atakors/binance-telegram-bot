/**
 * Cloudflare Worker: Simple-English Crypto Expert Advisor powered by Workers AI.
 *
 * Routes:
 *   GET  /health  -> service and model status
 *   POST /analyze -> plain-English market analysis + Expert Advisor trade proposal
 */

const DEFAULT_MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast";

const SYSTEM_PROMPT = `You are a friendly, disciplined Crypto Expert Advisor speaking to a regular trader.
Write ALL prose strictly in SIMPLE, EVERYDAY ENGLISH that anyone can understand immediately.
- Explain what prices and momentum are actually doing in plain words (for example: "buyers are stepping in", "price has dropped fast and looks stretched", "safety floor", "target ceiling").
- NEVER drop unexplained technical jargon like "MACD histogram divergence", "Bollinger Band standard deviation", or "ATR multiplier". If you mention a number like RSI, explain simply what it means (e.g., "RSI is at 31, which means it has been heavily sold and may bounce").
- Ground every number strictly in the provided snapshot (ticker, indicators, orderbook, portfolio_context).
- If portfolio_context is provided, size suggested_usdt safely at or below portfolio_context.max_order_usdt and respect free_usdt / free_base.

Respond ONLY with a single valid JSON object (no markdown fences, no extra prose) matching this exact schema:
{
  "verdict": "STRONG_BUY" | "BUY" | "NEUTRAL" | "SELL" | "STRONG_SELL",
  "confidence": <integer 0 to 100>,
  "regime": "<short 2-4 word plain-English mood, e.g. Oversold Dip, Steady Uptrend, Choppy Sideways>",
  "summary": "<2-3 short, simple-English sentences explaining what is happening right now>",
  "key_levels": {
    "support": <number or null>,
    "resistance": <number or null>,
    "invalidation": <number or null>
  },
  "action_plan": {
    "bias": "<Buy | Sell | Wait & Watch>",
    "entry_zone": "<plain-English entry price or condition>",
    "stop_loss": "<plain-English safety exit level>",
    "take_profit": "<plain-English profit target>"
  },
  "risks": ["<simple risk 1>", "<simple risk 2>"],
  "answer": "<direct, simple-English answer if the user asked a question, otherwise null>",
  "ea_proposal": {
    "action": "BUY" | "SELL" | "HOLD",
    "suggested_usdt": <number or null, capped to max_order_usdt>,
    "stop_loss_price": <number or null>,
    "take_profit_price": <number or null>,
    "trailing_stop_pct": <number between 1 and 30, or null>,
    "reason": "<one simple-English sentence explaining why this Expert Advisor plan makes sense>"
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

function extractAnalysisJson(aiResult) {
  const raw =
    aiResult?.response !== undefined
      ? aiResult.response
      : aiResult?.choices?.[0]?.message?.content;

  if (raw && typeof raw === "object") {
    return raw;
  }
  if (typeof raw !== "string") {
    return null;
  }

  let text = raw.trim();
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

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const model = env.AI_MODEL || DEFAULT_MODEL;

    if (request.method === "GET" && url.pathname === "/health") {
      return jsonResponse({
        ok: true,
        service: "binance-market-analyzer",
        model,
        expert_advisor: true,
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
        orderbook: body.orderbook || null,
        recent_closes: Array.isArray(body.recent_closes)
          ? body.recent_closes.slice(-20)
          : [],
        portfolio_context: body.portfolio_context || null,
        question: body.question ? String(body.question) : null,
      };

      const startMs = Date.now();
      try {
        const aiResult = await env.AI.run(model, {
          messages: [
            { role: "system", content: SYSTEM_PROMPT },
            {
              role: "user",
              content: `Analyze this market snapshot and propose a safe Expert Advisor plan:\n${JSON.stringify(userPayload)}`,
            },
          ],
          max_tokens: 800,
          temperature: 0.2,
        });

        const parsed = extractAnalysisJson(aiResult);
        const rawText =
          typeof aiResult?.response === "string"
            ? aiResult.response
            : typeof aiResult?.choices?.[0]?.message?.content === "string"
              ? aiResult.choices[0].message.content
              : "";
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
            model,
            verdict: analysis.verdict,
            ea_action: analysis.ea_proposal.action,
            latency_ms: Date.now() - startMs,
          })
        );

        return jsonResponse({
          ok: true,
          model,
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

    return jsonResponse({ ok: false, error: "Not found" }, 404);
  },
};
