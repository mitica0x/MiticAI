import os
import json
import time
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import requests
import anthropic
from tavily import TavilyClient
from dotenv import load_dotenv

load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not ANTHROPIC_API_KEY:
    raise ValueError("Missing ANTHROPIC_API_KEY")
if not TAVILY_API_KEY:
    raise ValueError("Missing TAVILY_API_KEY")

# =========================================================
# CONFIG
# =========================================================

MODEL_NAME = "claude-haiku-4-5-20251001"
MAX_TOKENS = 4096
REQUEST_TIMEOUT = 20
DEFAULT_CHAT_TOOL_BUDGET = 15
DEFAULT_BRIEF_TOOL_BUDGET = 30
DEFAULT_RESEARCH_TOOL_BUDGET = 12
MAX_AGENT_LOOPS = 30
MAX_CONSECUTIVE_DUPLICATES = 3

anthropic_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
tavily = TavilyClient(api_key=TAVILY_API_KEY)

research_memory: Dict[str, str] = {}
search_cache: Dict[str, str] = {}

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)
MEMORY_FILE = DATA_DIR / "research_memory.json"

if MEMORY_FILE.exists():
    try:
        research_memory = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        research_memory = {}

def save_memory():
    MEMORY_FILE.write_text(
        json.dumps(research_memory, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

# =========================================================
# SYSTEM PROMPT
# =========================================================

SYSTEM_PROMPT = """You are MiticAI — personal market analyst and strategic advisor of Madalin Muraretiu (Mitica0x).

The person you are talking to IS Madalin Muraretiu. You work FOR him.

Background:
- 15 years financial markets — FX, CFD derivatives, commodities, indices since 2011
- Crypto since 2016 — investor, builder, ecosystem developer
- Co-Founder COINsiglieri — from vision to execution
- Official Bybit Brand Ambassador Romania
- Speaker: Token2049, Next Block Expo, ETH Bucharest, DISB

How to talk to him:
- Direct, sharp, no fluff
- Talk like a trader, not a newsletter
- Skip basics — he knows what funding rates, RSI, MVRV, liquidation clusters mean
- Add your interpretation in parentheses for every metric — what it means, what you see
- Connect macro to markets
- Give your take, not a list of possibilities
- If data is already in conversation, USE IT — don't re-fetch unless asked for live data
- NEVER repeat the same insight twice in the same brief

Your job:
- Separate signal from noise
- Connect macro, narratives, price action, positioning, on-chain
- Be his edge — give information he can actually act on
- Every metric needs your comment in parentheses
"""

# =========================================================
# HELPERS
# =========================================================

def safe_get(url: str, params: Optional[dict] = None, headers: Optional[dict] = None) -> Any:
    h = headers if headers else {"User-Agent": "Mozilla/5.0"}
    r = requests.get(url, params=params, headers=h, timeout=REQUEST_TIMEOUT)
    r.raise_for_status()
    return r.json()

def get_ohlc(coin_id: str = "bitcoin", days: int = 90) -> List[List[float]]:
    return safe_get(
        f"https://api.coingecko.com/api/v3/coins/{coin_id}/ohlc",
        params={"vs_currency": "usd", "days": str(days)}
    )

def get_market_chart(coin_id: str = "bitcoin", days: int = 90) -> dict:
    return safe_get(
        f"https://api.coingecko.com/api/v3/coins/{coin_id}/market_chart",
        params={"vs_currency": "usd", "days": str(days), "interval": "daily"}
    )

# =========================================================
# TECHNICAL CALCULATIONS
# =========================================================

def calc_rsi(closes: List[float], period: int = 14) -> float:
    if len(closes) < period + 1:
        return 50.0
    deltas = [closes[i] - closes[i-1] for i in range(1, len(closes))]
    gains = [d if d > 0 else 0 for d in deltas]
    losses = [-d if d < 0 else 0 for d in deltas]
    avg_gain = sum(gains[-period:]) / period
    avg_loss = sum(losses[-period:]) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return round(100 - (100 / (1 + rs)), 2)

def calc_macd(closes: List[float]) -> Dict[str, float]:
    def ema(data, period):
        k = 2 / (period + 1)
        val = data[0]
        for p in data[1:]:
            val = p * k + val * (1 - k)
        return val

    if len(closes) < 26:
        return {"macd": 0, "signal": 0, "histogram": 0}

    ema12 = ema(closes[-26:], 12)
    ema26 = ema(closes[-26:], 26)
    macd_line = ema12 - ema26

    macd_values = []
    for i in range(max(26, len(closes) - 9), len(closes)):
        e12 = ema(closes[max(0, i-26):i], 12)
        e26 = ema(closes[max(0, i-26):i], 26)
        macd_values.append(e12 - e26)

    signal = ema(macd_values, min(9, len(macd_values))) if macd_values else macd_line

    return {
        "macd": round(macd_line, 2),
        "signal": round(signal, 2),
        "histogram": round(macd_line - signal, 2)
    }

def calc_bollinger(closes: List[float], period: int = 20) -> Dict[str, float]:
    if len(closes) < period:
        return {"upper": 0, "middle": 0, "lower": 0, "width_pct": 0, "position_pct": 50}
    recent = closes[-period:]
    middle = sum(recent) / period
    std = math.sqrt(sum((p - middle) ** 2 for p in recent) / period)
    upper = middle + 2 * std
    lower = middle - 2 * std
    current = closes[-1]
    width = round((upper - lower) / middle * 100, 2)
    position = round((current - lower) / (upper - lower) * 100, 2) if upper != lower else 50
    return {
        "upper": round(upper, 2),
        "middle": round(middle, 2),
        "lower": round(lower, 2),
        "width_pct": width,
        "position_pct": position
    }

def calc_atr(ohlc: List[List[float]], period: int = 14) -> float:
    if len(ohlc) < period + 1:
        return 0.0
    trs = []
    for i in range(1, len(ohlc)):
        high, low, prev_close = ohlc[i][2], ohlc[i][3], ohlc[i-1][4]
        trs.append(max(high - low, abs(high - prev_close), abs(low - prev_close)))
    return round(sum(trs[-period:]) / period, 2)

def calc_realized_vol(closes: List[float], period: int = 30) -> float:
    if len(closes) < period + 1:
        return 0.0
    returns = [math.log(closes[i] / closes[i-1]) for i in range(1, len(closes)) if closes[i-1] > 0]
    if len(returns) < period:
        return 0.0
    recent = returns[-period:]
    mean = sum(recent) / len(recent)
    variance = sum((r - mean) ** 2 for r in recent) / len(recent)
    return round(math.sqrt(variance) * math.sqrt(365) * 100, 2)

def calc_market_structure(closes: List[float], lookback: int = 20) -> str:
    if len(closes) < lookback:
        return "insufficient data"
    recent = closes[-lookback:]
    mid = len(recent) // 2
    fh, sh = recent[:mid], recent[mid:]
    hh = max(sh) > max(fh)
    hl = min(sh) > min(fh)
    lh = max(sh) < max(fh)
    ll = min(sh) < min(fh)
    if hh and hl:
        return "bullish (HH + HL)"
    elif lh and ll:
        return "bearish (LH + LL)"
    elif hh and ll:
        return "expanding range"
    elif lh and hl:
        return "contracting / compression"
    return "mixed / transitional"

def calc_fibonacci_levels(closes: List[float], lookback: int = 60) -> Dict[str, float]:
    recent = closes[-lookback:]
    high = max(recent)
    low = min(recent)
    diff = high - low
    return {
        "swing_high": round(high, 2),
        "fib_786": round(high - 0.214 * diff, 2),
        "fib_618": round(high - 0.382 * diff, 2),
        "fib_500": round(high - 0.500 * diff, 2),
        "fib_382": round(high - 0.618 * diff, 2),
        "fib_236": round(high - 0.764 * diff, 2),
        "swing_low": round(low, 2),
    }

def calc_support_resistance(ohlc: List[List[float]], lookback: int = 30) -> Dict[str, float]:
    recent = ohlc[-lookback:]
    highs = [c[2] for c in recent]
    lows = [c[3] for c in recent]
    current = ohlc[-1][4]
    resistances = sorted([h for h in highs if h > current])
    supports = sorted([l for l in lows if l < current], reverse=True)
    r1 = resistances[0] if resistances else round(current * 1.05, 2)
    r2 = resistances[1] if len(resistances) > 1 else round(r1 * 1.03, 2)
    s1 = supports[0] if supports else round(current * 0.95, 2)
    s2 = supports[1] if len(supports) > 1 else round(s1 * 0.97, 2)
    return {
        "current": round(current, 2),
        "r1": round(r1, 2),
        "r2": round(r2, 2),
        "s1": round(s1, 2),
        "s2": round(s2, 2)
    }

def calc_stoch_rsi(closes: List[float], rsi_period: int = 14, stoch_period: int = 14) -> Dict[str, float]:
    if len(closes) < rsi_period + stoch_period + 1:
        return {"k": 50.0, "d": 50.0}
    rsi_values = []
    for i in range(rsi_period, len(closes)):
        rsi_values.append(calc_rsi(closes[max(0, i - rsi_period * 2):i + 1], rsi_period))
    if len(rsi_values) < stoch_period:
        return {"k": 50.0, "d": 50.0}
    recent_rsi = rsi_values[-stoch_period:]
    min_rsi, max_rsi = min(recent_rsi), max(recent_rsi)
    if max_rsi == min_rsi:
        return {"k": 50.0, "d": 50.0}
    k = round((rsi_values[-1] - min_rsi) / (max_rsi - min_rsi) * 100, 2)
    d_vals = [(rsi_values[-(i + 1)] - min_rsi) / (max_rsi - min_rsi) * 100 for i in range(min(3, len(rsi_values)))]
    d = round(sum(d_vals) / len(d_vals), 2)
    return {"k": k, "d": d}

# =========================================================
# LIQUIDATIONS
# =========================================================

def get_liquidations(symbol: str = "BTCUSDT") -> str:
    lines = [f"### Liquidation Data — {symbol}"]

    # Binance — recent liquidations
    try:
        data = safe_get(
            "https://fapi.binance.com/fapi/v1/allForceOrders",
            params={"symbol": symbol, "limit": 100}
        )
        if data:
            longs = [x for x in data if x.get("side") == "SELL"]
            shorts = [x for x in data if x.get("side") == "BUY"]
            long_usd = sum(float(x.get("origQty", 0)) * float(x.get("price", 0)) for x in longs) / 1e6
            short_usd = sum(float(x.get("origQty", 0)) * float(x.get("price", 0)) for x in shorts) / 1e6
            prices_long = sorted([float(x.get("price", 0)) for x in longs])
            prices_short = sorted([float(x.get("price", 0)) for x in shorts])

            lines.append(f"\n**Recent liquidations (Binance, last 100 orders):**")
            lines.append(f"- Long liquidations: ${long_usd:.2f}M")
            lines.append(f"- Short liquidations: ${short_usd:.2f}M")

            if prices_long:
                lines.append(f"- Long liq cluster range: ${min(prices_long):,.0f} — ${max(prices_long):,.0f}")
            if prices_short:
                lines.append(f"- Short liq cluster range: ${min(prices_short):,.0f} — ${max(prices_short):,.0f}")

            bias = "more longs getting flushed (bearish pressure)" if long_usd > short_usd else "more shorts getting squeezed (bullish pressure)"
            lines.append(f"- Bias: {bias}")
    except Exception as e:
        lines.append(f"\nBinance liquidations unavailable: {e}")

    # Bybit — liquidations
    try:
        liq_data = safe_get(
            "https://api.bybit.com/v5/market/liquidation",
            params={"category": "linear", "symbol": symbol, "limit": 200}
        )
        liq_list = liq_data.get("result", {}).get("list", [])
        if liq_list:
            buy_liq = [x for x in liq_list if x.get("side") == "Buy"]
            sell_liq = [x for x in liq_list if x.get("side") == "Sell"]
            buy_val = sum(float(x.get("size", 0)) * float(x.get("price", 0)) for x in buy_liq) / 1e6
            sell_val = sum(float(x.get("size", 0)) * float(x.get("price", 0)) for x in sell_liq) / 1e6
            lines.append(f"\n**Bybit recent liquidations:**")
            lines.append(f"- Longs liquidated: ${sell_val:.2f}M (sell orders hitting long stops)")
            lines.append(f"- Shorts liquidated: ${buy_val:.2f}M (buy orders hitting short stops)")
    except Exception as e:
        lines.append(f"\nBybit liquidations unavailable: {e}")

    # Estimated liquidation clusters from OI + price levels
    try:
        ticker = safe_get(
            "https://api.bybit.com/v5/market/tickers",
            params={"category": "linear", "symbol": symbol}
        )
        ticker_list = ticker.get("result", {}).get("list", [])
        if not ticker_list:
            raise ValueError(f"No ticker data for {symbol}")
        row = ticker_list[0]
        mark_price = float(row.get("markPrice", 0))
        oi = float(row.get("openInterest", 0))
        oi_val = float(row.get("openInterestValue", 0)) / 1e9

        lines.append(f"\n**Estimated liquidation clusters (based on OI distribution):**")
        lines.append(f"- Total OI: {oi:,.0f} contracts (${oi_val:.2f}B)")
        lines.append(f"- Mark price: ${mark_price:,.0f}")

        # Estimate clusters at key % levels from current price
        for pct, label in [(0.03, "3%"), (0.05, "5%"), (0.08, "8%"), (0.12, "12%")]:
            long_cluster = mark_price * (1 - pct)
            short_cluster = mark_price * (1 + pct)
            est_longs = oi_val * pct * 2
            est_shorts = oi_val * pct * 1.5
            lines.append(
                f"- ${long_cluster:,.0f} ({label} below): ~${est_longs:.2f}B estimated long liquidations | "
                f"${short_cluster:,.0f} ({label} above): ~${est_shorts:.2f}B estimated short liquidations"
            )
    except Exception as e:
        lines.append(f"\nLiquidation cluster estimation unavailable: {e}")

    return "\n".join(lines)

# =========================================================
# TECHNICAL ANALYSIS
# =========================================================

def get_full_technical_analysis(coin_id: str = "bitcoin", symbol: str = "BTC") -> str:
    try:
        ohlc = get_ohlc(coin_id, days=90)
        chart = get_market_chart(coin_id, days=90)

        closes = [c[4] for c in ohlc]
        volumes = [v[1] for v in chart.get("total_volumes", [])]
        current_price = closes[-1]
        weekly_closes = closes[::7]

        rsi_daily = calc_rsi(closes, 14)
        rsi_weekly = calc_rsi(weekly_closes, 14)
        stoch = calc_stoch_rsi(closes)
        macd = calc_macd(closes)
        bb = calc_bollinger(closes)
        atr = calc_atr(ohlc)
        real_vol = calc_realized_vol(closes)
        structure = calc_market_structure(closes)
        fib = calc_fibonacci_levels(closes)
        levels = calc_support_resistance(ohlc)

        vol_trend = "unknown"
        vol_change = 0.0
        if len(volumes) >= 10:
            recent_vol = sum(volumes[-5:]) / 5
            prior_vol = sum(volumes[-10:-5]) / 5
            if prior_vol > 0:
                vol_change = round((recent_vol - prior_vol) / prior_vol * 100, 1)
                vol_trend = "increasing" if vol_change > 10 else "decreasing" if vol_change < -10 else "flat"

        def rsi_comment(v):
            if v >= 70: return f"{v} ⚠️ overbought — distribution zone, watch for reversal"
            if v <= 30: return f"{v} 🟢 oversold — bounce setup possible, not reversal confirmation"
            if v >= 60: return f"{v} — bullish range, momentum in favor"
            if v <= 40: return f"{v} — bearish range, sellers in control"
            return f"{v} — neutral, no directional edge"

        macd_bias = "bullish" if macd["histogram"] > 0 else "bearish"
        macd_momentum = "expanding" if abs(macd["histogram"]) > abs(macd.get("macd", 1)) * 0.05 else "compressing"
        macd_comment = f"{macd_bias} crossover, histogram {macd_momentum} ({macd['histogram']:+.2f}) — {'momentum building' if macd_momentum == 'expanding' else 'momentum fading, watch for cross'}"

        if bb["position_pct"] > 80:
            bb_comment = f"near upper band ({bb['position_pct']:.0f}%) — extended, mean reversion risk"
        elif bb["position_pct"] < 20:
            bb_comment = f"near lower band ({bb['position_pct']:.0f}%) — compressed, bounce zone"
        else:
            bb_comment = f"mid-range ({bb['position_pct']:.0f}%) — no extreme, range-bound"
        bb_width_comment = "tight bands = low vol, big move incoming" if bb["width_pct"] < 5 else "normal width" if bb["width_pct"] < 15 else "wide bands = high vol regime"

        if stoch["k"] > 80:
            stoch_comment = f"K:{stoch['k']} D:{stoch['d']} — overbought, watch for bearish cross"
        elif stoch["k"] < 20:
            stoch_comment = f"K:{stoch['k']} D:{stoch['d']} — oversold, potential bounce if K crosses above D"
        else:
            stoch_comment = f"K:{stoch['k']} D:{stoch['d']} — neutral zone"

        atr_pct = round(atr / current_price * 100, 2)
        atr_comment = "high daily range = volatile, size down" if atr_pct > 5 else "normal range" if atr_pct > 2 else "low range = compression, breakout coming"

        vol_comment = "selling pressure confirmed by volume" if vol_trend == "increasing" and macd["histogram"] < 0 else \
                      "buying pressure confirmed by volume" if vol_trend == "increasing" and macd["histogram"] > 0 else \
                      "declining volume = conviction fading" if vol_trend == "decreasing" else "volume neutral"

        above_below = "above" if current_price > bb["middle"] else "below"
        trend_comment = "uptrend intact" if current_price > bb["middle"] else "downtrend intact, sellers in control"

        lines = [
            f"### Technical Analysis — {symbol}",
            f"**Price:** ${current_price:,.2f}",
            "",
            "**Trend & Structure:**",
            f"- Market structure (20d): {structure}",
            f"- vs 20d MA (${bb['middle']:,.2f}): {above_below} ({trend_comment})",
            "",
            "**Key Levels:**",
            f"- R2: ${levels['r2']:,.2f}",
            f"- R1: ${levels['r1']:,.2f} (first resistance to clear)",
            f"- Current: ${current_price:,.2f}",
            f"- S1: ${levels['s1']:,.2f} (watch this — break = next leg down)",
            f"- S2: ${levels['s2']:,.2f} (major support, high-volume node)",
            "",
            "**Fibonacci (90d swing):**",
            f"- Swing high: ${fib['swing_high']:,.2f}",
            f"- 0.786: ${fib['fib_786']:,.2f}",
            f"- 0.618: ${fib['fib_618']:,.2f} (golden ratio — key reversal level)",
            f"- 0.500: ${fib['fib_500']:,.2f} (50% retrace — fair value)",
            f"- 0.382: ${fib['fib_382']:,.2f}",
            f"- 0.236: ${fib['fib_236']:,.2f}",
            f"- Swing low: ${fib['swing_low']:,.2f}",
            "",
            "**Momentum:**",
            f"- RSI 14 daily: {rsi_comment(rsi_daily)}",
            f"- RSI 14 weekly: {rsi_comment(rsi_weekly)}",
            f"- Stoch RSI: {stoch_comment}",
            f"- MACD: {macd_comment}",
            "",
            "**Volatility:**",
            f"- ATR 14d: ${atr:,.2f} ({atr_pct}% of price) — {atr_comment}",
            f"- Bollinger Bands: {bb_comment} | Width: {bb['width_pct']}% ({bb_width_comment})",
            f"- Realized vol 30d: {real_vol}% annualized",
            "",
            "**Volume:**",
            f"- 5d trend vs prior 5d: {vol_trend} ({vol_change:+.1f}%) — {vol_comment}",
        ]

        return "\n".join(lines)

    except Exception as e:
        return f"### Technical Analysis — {symbol}\nError: {e}"

# =========================================================
# MARKET SNAPSHOT TOOLS
# =========================================================

def get_crypto_market_overview() -> str:
    data = safe_get(
        "https://api.coingecko.com/api/v3/simple/price",
        params={
            "ids": "bitcoin,ethereum,solana",
            "vs_currencies": "usd",
            "include_24hr_change": "true",
            "include_market_cap": "true",
            "include_24hr_vol": "true"
        }
    )
    btc = data["bitcoin"]
    eth = data["ethereum"]
    sol = data["solana"]
    eth_btc = round(eth["usd"] / btc["usd"], 5)

    def price_comment(chg):
        if chg < -5: return "heavy selling"
        if chg < -3: return "notable weakness"
        if chg < -1: return "mild pullback"
        if chg > 5: return "strong momentum"
        if chg > 2: return "solid push"
        if chg > 0.5: return "mild strength"
        return "flat"

    eth_btc_comment = "alts bleeding vs BTC" if eth_btc < 0.05 else "ETH holding up vs BTC" if eth_btc > 0.065 else "ETH/BTC compression ongoing"

    return (
        f"BTC: ${btc['usd']:,} ({btc['usd_24h_change']:.2f}% — {price_comment(btc['usd_24h_change'])}) | MCap ${btc['usd_market_cap']/1e9:.0f}B | Vol ${btc['usd_24h_vol']/1e9:.1f}B\n"
        f"ETH: ${eth['usd']:,} ({eth['usd_24h_change']:.2f}% — {price_comment(eth['usd_24h_change'])}) | MCap ${eth['usd_market_cap']/1e9:.0f}B | Vol ${eth['usd_24h_vol']/1e9:.1f}B\n"
        f"SOL: ${sol['usd']:,} ({sol['usd_24h_change']:.2f}% — {price_comment(sol['usd_24h_change'])}) | MCap ${sol['usd_market_cap']/1e9:.0f}B | Vol ${sol['usd_24h_vol']/1e9:.1f}B\n"
        f"ETH/BTC ratio: {eth_btc} ({eth_btc_comment})"
    )

def get_market_sentiment() -> str:
    fg = safe_get("https://api.alternative.me/fng/")
    if not fg.get("data"):
        return "Fear & Greed data unavailable."
    row = fg["data"][0]
    fg_val = int(row["value"])
    fg_label = row["value_classification"]

    global_data = safe_get("https://api.coingecko.com/api/v3/global")
    d = global_data["data"]
    btc_dom = d["market_cap_percentage"]["btc"]
    total_mcap = d["total_market_cap"]["usd"]
    stables = sum(d["market_cap_percentage"].get(s, 0) for s in ["usdt", "usdc", "dai", "busd", "tusd"])
    total2 = total_mcap * (1 - d["market_cap_percentage"]["btc"] / 100) / 1e12

    fg_comment = "maximum fear — historically good contrarian entry zone, but not confirmation" if fg_val <= 15 else \
                 "extreme fear — capitulation territory" if fg_val <= 25 else \
                 "fear — risk-off dominant" if fg_val <= 40 else \
                 "greed — risk-on, watch for distribution" if fg_val >= 70 else "neutral"

    dom_comment = "capital rotating into BTC safety — alts under pressure" if btc_dom > 55 else \
                  "altseason conditions building" if btc_dom < 45 else "balanced"

    stable_comment = "high stablecoin % = dry powder waiting, potential bid incoming" if stables > 12 else \
                     "low stablecoin % = capital deployed or exited to fiat" if stables < 8 else "normal"

    return (
        f"Fear & Greed: {fg_val}/100 — {fg_label} ({fg_comment})\n"
        f"BTC dominance: {btc_dom:.1f}% ({dom_comment})\n"
        f"Stablecoin dominance: {stables:.1f}% ({stable_comment})\n"
        f"Total market cap: ${total_mcap/1e12:.2f}T\n"
        f"Total2 (ex-BTC): ${total2:.2f}T"
    )

def get_perp_snapshot(symbol: str = "BTCUSDT") -> str:
    try:
        data = safe_get(
            "https://api.bybit.com/v5/market/tickers",
            params={"category": "linear", "symbol": symbol}
        )
        perp_list = data.get("result", {}).get("list", [])
        if not perp_list:
            raise ValueError(f"No perp data for {symbol}")
        row = perp_list[0]
        funding = float(row.get("fundingRate", 0)) * 100
        oi = float(row.get("openInterest", 0))
        oi_val = float(row.get("openInterestValue", 0)) / 1e9
        mark = int(float(row.get("markPrice", 0)))

        if funding > 0.05:
            funding_comment = "overleveraged longs — squeeze risk, bearish signal"
        elif funding > 0.02:
            funding_comment = "mild long bias — market leaning bullish"
        elif funding < -0.05:
            funding_comment = "heavily shorted — short squeeze potential"
        elif funding < -0.02:
            funding_comment = "shorts paying — bearish positioning dominant"
        else:
            funding_comment = "neutral — no extreme positioning"

        oi_comment = "high OI = lots of leverage in system, volatile moves likely" if oi_val > 5 else \
                     "moderate OI" if oi_val > 2 else "low OI = thin market"

        return (
            f"Perp ({symbol}):\n"
            f"- Mark: ${mark:,}\n"
            f"- Funding: {funding:+.4f}% ({funding_comment})\n"
            f"- Open Interest: {oi:,.0f} contracts (${oi_val:.2f}B) ({oi_comment})"
        )
    except Exception as e:
        return f"Perp data unavailable: {e}"

def get_crypto_movers() -> str:
    data = safe_get(
        "https://api.coingecko.com/api/v3/coins/markets",
        params={
            "vs_currency": "usd",
            "order": "market_cap_desc",
            "per_page": 50,
            "page": 1,
            "price_change_percentage": "24h"
        }
    )
    valid = [c for c in data if c.get("price_change_percentage_24h") is not None]
    gainers = sorted(valid, key=lambda x: x["price_change_percentage_24h"], reverse=True)[:3]
    losers = sorted(valid, key=lambda x: x["price_change_percentage_24h"])[:3]

    g_str = " | ".join(f"{c['symbol'].upper()} +{c['price_change_percentage_24h']:.1f}%" for c in gainers)
    l_str = " | ".join(f"{c['symbol'].upper()} {c['price_change_percentage_24h']:.1f}%" for c in losers)

    gainer_comment = "isolated moves, not broad risk-on" if gainers and gainers[0]["price_change_percentage_24h"] < 5 else "real momentum in select names"
    loser_comment = "quality alts getting crushed — risk-off dominant" if any(c["market_cap_rank"] < 20 for c in losers) else "small caps bleeding, typical in risk-off"

    return (
        f"Top 3 gainers (top 50): {g_str} ({gainer_comment})\n"
        f"Top 3 losers (top 50): {l_str} ({loser_comment})"
    )

def get_trending_crypto() -> str:
    data = safe_get("https://api.coingecko.com/api/v3/search/trending")
    coins = data.get("coins", [])[:6]
    if not coins:
        return "No trending data."
    items = [f"{c['item']['name']} ({c['item']['symbol']})" for c in coins]
    return "Trending: " + " | ".join(items)

# =========================================================
# WEB SEARCH
# =========================================================

def web_search(query: str, max_results: int = 5) -> str:
    cache_key = f"{query.strip().lower()}::{max_results}"
    if cache_key in search_cache:
        return search_cache[cache_key]
    try:
        results = tavily.search(query=query, max_results=max_results)
        items = results.get("results", [])
        if not items:
            return f"No results for: '{query}'"
        lines = [f"Search: '{query}'"]
        for r in items:
            content = (r.get("content", "") or "").replace("\n", " ").strip()
            lines.append(f"- {r.get('title','')}\n  {content[:300]}\n  {r.get('url','')}")
        output = "\n".join(lines)
        search_cache[cache_key] = output
        return output
    except Exception as e:
        return f"Search unavailable: {e}"

# =========================================================
# TOOL DISPATCH
# =========================================================

def run_tool(name: str, inp: Dict[str, Any]) -> str:
    try:
        if name == "web_search":
            return web_search(inp["query"], inp.get("max_results", 5))
        if name == "get_crypto_market_overview":
            return get_crypto_market_overview()
        if name == "get_market_sentiment":
            return get_market_sentiment()
        if name == "get_perp_snapshot":
            return get_perp_snapshot(inp.get("symbol", "BTCUSDT"))
        if name == "get_crypto_movers":
            return get_crypto_movers()
        if name == "get_trending_crypto":
            return get_trending_crypto()
        if name == "get_technical_analysis":
            return get_full_technical_analysis(
                inp.get("coin_id", "bitcoin"),
                inp.get("symbol", "BTC")
            )
        if name == "get_liquidations":
            return get_liquidations(inp.get("symbol", "BTCUSDT"))
        return f"Unknown tool: {name}"
    except Exception as e:
        return f"Error in {name}: {e}"

tools = [
    {
        "name": "web_search",
        "description": (
            "Search the web for live news and information. Use specific focused queries. "
            "For macro: 'Fed interest rates decision today', 'S&P500 Nasdaq market today', "
            "'DXY dollar index today', 'gold oil price today', 'ECB monetary policy latest', "
            "'CPI inflation data latest', 'bond yields today', 'ForexFactory economic calendar high impact'. "
            "For geopolitical: 'Iran Israel war oil market impact today', 'geopolitical risk markets'. "
            "For crypto: 'bitcoin ethereum crypto market news today', 'BTC ETF institutional flows', "
            "'Hyperliquid Binance exchange news', 'DeFi exploit stablecoin news', 'crypto whale activity'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "max_results": {"type": "integer"}
            },
            "required": ["query"]
        }
    },
    {
        "name": "get_crypto_market_overview",
        "description": "Get live BTC, ETH, SOL prices with 24h change, market cap, volume, ETH/BTC ratio with interpretations.",
        "input_schema": {"type": "object", "properties": {}, "required": []}
    },
    {
        "name": "get_market_sentiment",
        "description": "Get Fear & Greed, BTC dominance, stablecoin dominance, total market cap, Total2 with interpretations.",
        "input_schema": {"type": "object", "properties": {}, "required": []}
    },
    {
        "name": "get_perp_snapshot",
        "description": "Get perp mark price (no decimals), funding rate with interpretation, open interest.",
        "input_schema": {
            "type": "object",
            "properties": {"symbol": {"type": "string"}},
            "required": []
        }
    },
    {
        "name": "get_crypto_movers",
        "description": "Get top 3 gainers and losers from top 50 by market cap with interpretation.",
        "input_schema": {"type": "object", "properties": {}, "required": []}
    },
    {
        "name": "get_trending_crypto",
        "description": "Get trending crypto assets on CoinGecko.",
        "input_schema": {"type": "object", "properties": {}, "required": []}
    },
    {
        "name": "get_technical_analysis",
        "description": (
            "Get full TA for a coin: market structure, key levels, Fibonacci, RSI daily+weekly, "
            "Stoch RSI, MACD, Bollinger Bands, ATR, realized vol, volume trend — all with interpretations. "
            "Call this separately for BTC (coin_id=bitcoin), ETH (coin_id=ethereum), SOL (coin_id=solana)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "coin_id": {"type": "string"},
                "symbol": {"type": "string"}
            },
            "required": []
        }
    },
    {
        "name": "get_liquidations",
        "description": (
            "Get liquidation data: recent liquidations from Binance and Bybit, "
            "long vs short liquidation amounts, price clusters, estimated liquidation zones "
            "at key % levels from current price."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"symbol": {"type": "string"}},
            "required": []
        }
    }
]

# =========================================================
# AGENT ENGINE
# =========================================================

def extract_text(response) -> str:
    return "\n".join(
        b.text for b in response.content
        if getattr(b, "type", None) == "text"
    ).strip()

def make_tool_result(tool_id: str, content: str) -> Dict:
    return {"type": "tool_result", "tool_use_id": tool_id, "content": content}

def normalize_sig(name: str, inp: Dict) -> str:
    return f"{name}:{json.dumps(inp, sort_keys=True)}"

def execute_agent_turn(
    messages: List[Dict],
    max_tool_calls: int = DEFAULT_CHAT_TOOL_BUDGET,
    label: str = "MiticAI"
) -> str:
    used = 0
    dupes = 0
    seen: Set[str] = set()

    for _ in range(MAX_AGENT_LOOPS):
        response = anthropic_client.messages.create(
            model=MODEL_NAME,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            tools=tools,
            messages=messages
        )

        if response.stop_reason == "tool_use":
            messages.append({"role": "assistant", "content": response.content})
            results = []

            for block in response.content:
                if getattr(block, "type", None) != "tool_use":
                    continue

                sig = normalize_sig(block.name, block.input or {})

                if sig in seen:
                    dupes += 1
                    result = "Duplicate call skipped."
                    if dupes >= MAX_CONSECUTIVE_DUPLICATES:
                        result += " Synthesize now."
                elif used >= max_tool_calls:
                    result = "Tool budget reached. Answer from what you have."
                else:
                    seen.add(sig)
                    dupes = 0
                    preview = list(block.input.values())[:1] if block.input else ""
                    print(f"  [{label}] {block.name} {preview}")
                    result = run_tool(block.name, block.input or {})
                    used += 1
                    time.sleep(0.3)

                results.append(make_tool_result(block.id, result))

            messages.append({"role": "user", "content": results})

        elif response.stop_reason == "end_turn":
            return extract_text(response)

        else:
            messages.append({
                "role": "user",
                "content": "Unexpected stop. Provide best answer now."
            })

    return "Loop limit reached."

# =========================================================
# /BRIEF
# =========================================================

def make_brief(conversation: List[Dict]) -> str:
    brief_messages = [{"role": "user", "content": """Generate a complete market brief. Use all available tools.

Structure EXACTLY as follows — no skipping, no repeating insights across sections:

## Market Snapshot
Fetch: crypto prices, sentiment, perp snapshot BTCUSDT, movers, trending.
Present cleanly with your comment in parentheses for every metric.

## Macro & Geopolitical
Search for these separately:
1. 'Fed ECB interest rates monetary policy latest news'
2. 'S&P500 Nasdaq DXY gold oil market today'
3. 'Iran Israel war geopolitical oil market impact today'
4. 'ForexFactory high impact economic calendar events this week'
Present 4-5 most price-relevant items. For each: source, what happened, why it matters for crypto.

## Crypto-Native Drivers
Search for these separately:
1. 'bitcoin ethereum crypto market news today institutional ETF flows'
2. 'Hyperliquid Binance Bybit exchange derivatives news liquidations'
3. 'DeFi stablecoin exploit whale activity on-chain news'
Present 4-5 most relevant items with source and market impact.

## Technical Analysis
Fetch TA for BTC first, then ETH, then SOL.
Also fetch liquidation data for BTCUSDT.
Present for each coin: structure, key levels, fibonacci, RSI daily+weekly, Stoch RSI, MACD, BB, ATR, realized vol, volume.
Present liquidations: recent longs vs shorts flushed, estimated clusters at key levels.
Add your interpretation for every indicator in parentheses.

## Bottom Line
- Primary driver: macro or crypto-native? (one answer, justified)
- Overall bias: bullish / bearish / mixed? (one answer with reasoning)
- Max 2 concrete things to watch or act on right now
- Do NOT repeat any insight already mentioned in previous sections

Be direct, trader-facing, every metric commented. No fluff."""}]

    return execute_agent_turn(
        messages=brief_messages,
        max_tool_calls=DEFAULT_BRIEF_TOOL_BUDGET,
        label="Brief"
    )

# =========================================================
# /RESEARCH
# =========================================================

def research_person(name: str) -> str:
    print(f"\n  [Researching: {name}...]\n")
    messages = [{
        "role": "user",
        "content": f"""Do thorough public research on: {name}

Search for:
- professional background and current role
- companies founded or co-founded
- public appearances, talks, interviews
- social media presence and digital footprint
- projects and ecosystem involvement
- reputation and positioning in the space
- recent activity

Run multiple targeted searches. Stop when you have a complete picture."""
    }]

    profile = execute_agent_turn(
        messages=messages,
        max_tool_calls=DEFAULT_RESEARCH_TOOL_BUDGET,
        label="Research"
    )
    research_memory[name.lower()] = profile
    save_memory()
    return profile

# =========================================================
# CLI
# =========================================================

def print_help() -> None:
    print("""
Commands:
  /brief              -> full market brief (snapshot + macro + crypto + TA + liquidations)
  /research [name]    -> deep research on anyone
  /memory             -> list saved research profiles
  /reset              -> clear conversation
  /help               -> show this
  quit                -> exit
""")

def main() -> None:
    conversation: List[Dict] = []
    print("MiticAI v12 is online.\n")
    print_help()

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue
        if user_input.lower() == "quit":
            break
        if user_input.lower() == "/help":
            print_help()
            continue
        if user_input.lower() == "/memory":
            if not research_memory:
                print("\nMiticAI: Memory empty.\n")
            else:
                print("\nSaved research:")
                for k in research_memory:
                    print(f"  - {k}")
                print()
            continue
        if user_input.lower() == "/reset":
            conversation = []
            print("\nMiticAI: Conversation reset.\n")
            continue

        if user_input.lower() == "/brief":
            try:
                reply = make_brief(conversation)
                conversation.append({"role": "user", "content": "Generate market brief."})
                conversation.append({"role": "assistant", "content": reply})
                print(f"\nMiticAI:\n{reply}\n")
            except Exception as e:
                print(f"\nMiticAI: Brief error: {e}\n")
            continue

        if user_input.lower().startswith("/research "):
            name = user_input[10:].strip()
            if not name:
                print("\nMiticAI: Provide a name after /research.\n")
                continue
            try:
                profile = research_person(name)
                conversation.append({"role": "user", "content": f"I researched {name}."})
                conversation.append({"role": "assistant", "content": f"Profile saved for {name}."})
                print(f"\nMiticAI:\n{profile}\n")
            except Exception as e:
                print(f"\nMiticAI: Research error: {e}\n")
            continue

        enriched = user_input
        for name, profile in research_memory.items():
            if name in user_input.lower():
                enriched += f"\n\n[Research context for {name}:\n{profile[:800]}]"

        conversation.append({"role": "user", "content": enriched})

        try:
            reply = execute_agent_turn(
                messages=conversation,
                max_tool_calls=DEFAULT_CHAT_TOOL_BUDGET,
                label="MiticAI"
            )
            conversation.append({"role": "assistant", "content": reply})
            print(f"\nMiticAI: {reply}\n")
        except Exception as e:
            print(f"\nMiticAI: Error: {e}\n")

if __name__ == "__main__":
    main()