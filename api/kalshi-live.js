// api/kalshi-live.js
const ALLOW = new Set([
  "https://dailydewpoint.com",
  "http://localhost:3000",
]);

export default async function handler(req, res) {
  // ----- CORS -----
  const origin = req.headers.origin || "";
  const allow = ALLOW.has(origin) ? origin : "https://dailydewpoint.com";
  res.setHeader("Access-Control-Allow-Origin", allow);
  res.setHeader("Vary", "Origin");
  res.setHeader("Access-Control-Allow-Methods", "GET,OPTIONS");
  res.setHeader(
    "Access-Control-Allow-Headers",
    req.headers["access-control-request-headers"] || "Content-Type, Authorization"
  );
  res.setHeader("Cache-Control", "no-store");
  if (req.method === "OPTIONS") return res.status(204).end();
  
  // ----- Input -----
  const { date, series } = req.query || {};
  if (!date || !/^\d{4}-\d{2}-\d{2}$/.test(date)) {
    return res.status(400).json({ error: "Missing or bad ?date=YYYY-MM-DD" });
  }
  const seriesTicker = (series || "KXHIGHNY").toUpperCase();

  const base = "https://api.elections.kalshi.com/trade-api/v2";
  const eventTicker = toKalshiEventTicker(date, seriesTicker);
  
  try {
    // Get all markets for the event (open + others)
    const r = await fetch(
      `${base}/markets?event_ticker=${encodeURIComponent(eventTicker)}`,
      { headers: { Accept: "application/json" } }
    );
    if (!r.ok) return res.status(502).json({ error: "Upstream error" });
    
    const j = await r.json();
    const markets = Array.isArray(j?.markets) ? j.markets : [];
    
    // Prefer open/trading markets; if none, consider all
    const openish = markets.filter(m => {
      const s = String(m.status || "").toLowerCase();
      return s === "open" || s === "trading" || s === "active";
    });
    const open = openish.length ? openish : markets;
    if (!open.length) return res.status(204).end();
    
    // Build ranges array with all markets and their probabilities
    const ranges = [];
    let best = null;
    
    for (const m of open) {
      const prob = impliedYesProb(m); // 0..1 or null
      if (prob == null) continue;
      
      const label = m.yes_sub_title || m.subtitle || m.title || m.ticker || "Range";
      // Structured strikes are authoritative (Kalshi nulled `subtitle` in 2026);
      // label parsing is only the fallback.
      const range = rangeFromStrikes(m) || parseRangeFromLabel(label);
      
      ranges.push({
        label,
        min: range.min,
        max: range.max,
        prob: Math.round(prob * 100) / 100,
        ticker: m.ticker
      });
      
      if (!best || prob > best.prob) {
        best = {
          prob,
          label,
          ticker: m.ticker
        };
      }
    }
    
    if (!best) return res.status(204).end();
    
    // Sort ranges by min temperature
    ranges.sort((a, b) => {
      if (a.min === null && b.min === null) return 0;
      if (a.min === null) return -1;
      if (b.min === null) return 1;
      return a.min - b.min;
    });
    
    return res.status(200).json({
      eventTicker,
      leadingLabel: best.label,
      leadingProb: Math.round(best.prob * 100) / 100,
      url: `https://kalshi.com/markets/${seriesTicker.toLowerCase()}`,
      ranges
    });
  } catch (err) {
    console.error(err);
    return res.status(502).json({ error: "Upstream error", details: String(err) });
  }
}

function toKalshiEventTicker(dateISO, series = "KXHIGHNY") {
  const [Y, M, D] = dateISO.split("-");
  const yy = Y.slice(-2);
  const mon = ["JAN","FEB","MAR","APR","MAY","JUN","JUL","AUG","SEP","OCT","NOV","DEC"][Number(M)-1];
  return `${series}-${yy}${mon}${D}`;
}

// between: floor..cap inclusive · less: settle < cap · greater: settle > floor
function rangeFromStrikes(m) {
  const t = String(m.strike_type || "").toLowerCase();
  const fl = Number(m.floor_strike), cap = Number(m.cap_strike);
  if (t === "between" && m.floor_strike != null && m.cap_strike != null) return { min: Math.floor(fl), max: Math.floor(cap) };
  if (t === "less" && m.cap_strike != null) return { min: null, max: Math.ceil(cap) - 1 };
  if (t === "less_or_equal" && m.cap_strike != null) return { min: null, max: Math.floor(cap) };
  if (t === "greater" && m.floor_strike != null) return { min: Math.floor(fl) + 1, max: null };
  if (t === "greater_or_equal" && m.floor_strike != null) return { min: Math.ceil(fl), max: null };
  return null;
}

// Parse temperature ranges from Kalshi labels/titles
// NYC (KXHIGHNY) uses subtitles like "66° to 67°", "66° or less", "80° or more"
// LAX (KXHIGHLAX) has NO subtitles — falls back to full question titles like:
//   "Will the **high temp in LA** be <66° on Mar 2, 2026?"
//   "Will the **high temp in LA** be 68-69° on Mar 2, 2026?"
//   "Will the **high temp in LA** be >73° on Mar 2, 2026?"
function parseRangeFromLabel(label) {
  // Strip markdown bold markers first
  const clean = label.replace(/\*\*/g, '');

  // Handle "X° to Y°", "X to Y°", or "X-Y°" (dash) format
  // Also handles full question text like "...be 68-69° on..."
  const rangeMatch = clean.match(/(\d+)°?\s*(?:to|-|–)\s*(\d+)°/i);
  if (rangeMatch) {
    return {
      min: parseInt(rangeMatch[1]),
      max: parseInt(rangeMatch[2])
    };
  }

  // Handle "<X°" or "≤X°" in question text (LAX format: "be <66° on...")
  const ltMatch = clean.match(/[<≤]\s*(\d+)°/);
  if (ltMatch) {
    // "<66°" means the bucket covers everything below 66, i.e. max = 65
    // Kalshi semantics: "<66°" = 65° or less (strictly less than 66)
    return { min: null, max: parseInt(ltMatch[1]) - 1 };
  }

  // Handle ">X°" or "≥X°" in question text (LAX format: "be >73° on...")
  const gtMatch = clean.match(/[>≥]\s*(\d+)°/);
  if (gtMatch) {
    // ">73°" means the bucket covers everything above 73, i.e. min = 74
    // Kalshi semantics: ">73°" = 74° or more (strictly greater than 73)
    return { min: parseInt(gtMatch[1]) + 1, max: null };
  }

  // Handle "X° or less" format (NYC subtitles)
  const lessMatch = clean.match(/(\d+)°?\s*or\s*(?:less|below)/i);
  if (lessMatch) {
    return { min: null, max: parseInt(lessMatch[1]) };
  }

  // Handle "X° or more" / "X° or above" format (NYC subtitles)
  const moreMatch = clean.match(/(\d+)°?\s*or\s*(?:more|above)/i);
  if (moreMatch) {
    return { min: parseInt(moreMatch[1]), max: null };
  }

  // Fallback - couldn't parse
  return { min: null, max: null };
}

/**
 * Stable implied YES probability for LIVE view.
 * Uses best bid/ask (or order_book) — never last trade.
 * Returns 0..1 or null.
 */
function impliedYesProb(m) {
  // Kalshi API returns prices in _dollars fields (0-1 scale)
  // Fall back to legacy field names for backwards compat
  const bidRaw = numOrNull(m.yes_bid_dollars)
    ?? numOrNull(m.yes_bid)
    ?? pathNum(m, ["order_book", "yes", "best_bid", "price"])
    ?? pathNum(m, ["order_book", "bids", 0, "price"]);
  const askRaw = numOrNull(m.yes_ask_dollars)
    ?? numOrNull(m.yes_ask)
    ?? pathNum(m, ["order_book", "yes", "best_ask", "price"])
    ?? pathNum(m, ["order_book", "asks", 0, "price"]);
  
  const norm = v => (v > 1 && v <= 100 ? v / 100 : v);
  const b = bidRaw != null ? norm(bidRaw) : null;
  const a = askRaw != null ? norm(askRaw) : null;
  const in01 = v => v != null && Number.isFinite(v) && v >= 0 && v <= 1;
  
  if (in01(b) && in01(a) && a >= b) return (a + b) / 2;
  if (in01(b) && a == null) return b;
  if (in01(a) && b == null) return a;
  return null;
}

function numOrNull(x) {
  const n = Number(x);
  return Number.isFinite(n) ? n : null;
}

function pathNum(obj, path) {
  let cur = obj;
  for (const k of path) {
    if (!cur || typeof cur !== "object" || !(k in cur)) return null;
    cur = cur[k];
  }
  return numOrNull(cur);
}
