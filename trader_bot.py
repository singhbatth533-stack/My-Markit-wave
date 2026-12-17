import os
import re
import html
import requests
import feedparser
import yfinance as yf
import pandas as pd
from datetime import datetime
from groq import Groq

# 1. API Keys
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "").strip()
CHAT_ID = os.environ.get("CHAT_ID", "").strip()

client = Groq(api_key=GROQ_API_KEY)

# 2. Newspapers & Financial Media RSS
RSS_FEEDS = {
    "ET Markets": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "Corporate Orders": "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
    "Moneycontrol": "https://www.moneycontrol.com/rss/MCtopnews.xml",
    "LiveMint": "https://www.livemint.com/rss/markets",
    "Global Media": "https://feeds.marketwatch.com/marketwatch/topstories/"
}

# Top High-Liquidity NSE F&O Stocks for Live 15-Min Intraday Scan
FNO_WATCHLIST = [
    "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "INFY.NS",
    "TCS.NS", "TATAMOTORS.NS", "BAJFINANCE.NS", "LT.NS", "HAL.NS",
    "BEL.NS", "ADANIPOWER.NS", "TRENT.NS", "M&M.NS", "AXISBANK.NS",
    "SUNPHARMA.NS", "NTPC.NS", "POWERGRID.NS", "DLF.NS", "INDIGO.NS"
]

def get_best_groq_model():
    try:
        models = [m.id for m in client.models.list().data]
        preferred = [
            "openai/gpt-oss-120b",
            "qwen/qwen3.8-27b",
            "openai/gpt-oss-20b"
        ]
        for p in preferred:
            if p in models:
                return p
        for m in models:
            if not any(x in m.lower() for x in ["whisper", "guard", "tts", "orpheus", "safeguard"]):
                return m
    except Exception:
        pass
    return "openai/gpt-oss-120b"

def fetch_global_commodities_macros():
    tickers = {
        "NIFTY 50": "^NSEI",
        "BANK NIFTY": "^NSEBANK",
        "INDIA VIX": "^INDIAVIX",
        "GOLD": "GC=F",
        "SILVER": "SI=F",
        "BRENT CRUDE": "BZ=F",
        "DOLLAR INDEX (DXY)": "DX-Y.NYB",
        "US 10Y YIELD": "^TNX",
        "USD/INR": "INR=X",
        "NASDAQ (US)": "^IXIC",
        "NIKKEI (ASIA)": "^N225"
    }
    lines = []
    for name, sym in tickers.items():
        try:
            df = yf.download(sym, period="5d", interval="1d", progress=False)
            if not df.empty and len(df) >= 2:
                close = df["Close"].iloc[:, 0] if isinstance(df["Close"], pd.DataFrame) else df["Close"]
                last, prev = float(close.iloc[-1]), float(close.iloc[-2])
                chg = ((last - prev) / prev) * 100
                lines.append(f"{name}: {last:.2f} ({chg:+.2f}%)")
        except Exception:
            pass
    return "\n".join(lines)

def fetch_social_media_sentiment():
    subreddits = ["IndianStockMarket", "DalalStreetTalks"]
    headers = {"User-Agent": "Mozilla/5.0 (QuantResearchBot/3.0)"}
    posts = []
    for sub in subreddits:
        try:
            r = requests.get(f"https://www.reddit.com/r/{sub}/hot.json?limit=6", headers=headers, timeout=8)
            if r.status_code == 200:
                for item in r.json().get("data", {}).get("children", []):
                    d = item.get("data", {})
                    if not d.get("stickied"):
                        posts.append(f"[r/{sub} | Upvotes:{d.get('ups',0)}] {d.get('title','')}")
        except Exception:
            pass
    return "\n".join(posts[:8]) if posts else "Social media feed quiet / rate-limited."

def fetch_nse_option_chain_and_fiidii():
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json",
        "Referer": "https://www.nseindia.com/option-chain"
    }
    out = []
    try:
        s = requests.Session()
        s.get("https://www.nseindia.com", headers=headers, timeout=8)

        # Option Chain
        r_opt = s.get("https://www.nseindia.com/api/option-chain-indices?symbol=NIFTY", headers=headers, timeout=8)
        if r_opt.status_code == 200:
            data = r_opt.json()["records"]
            spot = data["underlyingValue"]
            expiry = data["expiryDates"][0]
            rows = [x for x in data["data"] if x.get("expiryDate") == expiry]
            tot_ce = sum(x.get("CE", {}).get("openInterest", 0) for x in rows)
            tot_pe = sum(x.get("PE", {}).get("openInterest", 0) for x in rows)
            pcr = round(tot_pe / tot_ce, 2) if tot_ce > 0 else 0
            max_ce = max(rows, key=lambda x: x.get("CE", {}).get("openInterest", 0)).get("strikePrice")
            max_pe = max(rows, key=lambda x: x.get("PE", {}).get("openInterest", 0)).get("strikePrice")
            out.append(f"NIFTY OPTION CHAIN ({expiry}): Spot={spot} | PCR={pcr} | Resistance(Max CE OI)={max_ce} | Support(Max PE OI)={max_pe}")

        # FII/DII
        r_fii = s.get("https://www.nseindia.com/api/fiidiiTradeReact", headers=headers, timeout=8)
        if r_fii.status_code == 200:
            out.append(f"NSE FII/DII: {str(r_fii.json())[:400]}")
    except Exception:
        pass
    return "\n".join(out) if out else "NSE Live Option Chain / FII-DII delayed (off-market hours)."

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss.replace(0, 1e-9)
    return 100 - (100 / (1 + rs))

def run_strict_15m_intraday_scanner():
    """
    Calculates EXACT Entry, Stop-Loss, Target 1 & Target 2 using 15-min VWAP, RSI, RVOL & ATR.
    Zero AI guessing!
    """
    qualified = []
    for sym in FNO_WATCHLIST:
        try:
            df = yf.download(sym, period="5d", interval="15m", progress=False)
            if df.empty or len(df) < 25:
                continue

            close = df["Close"].iloc[:, 0] if isinstance(df["Close"], pd.DataFrame) else df["Close"]
            high = df["High"].iloc[:, 0] if isinstance(df["High"], pd.DataFrame) else df["High"]
            low = df["Low"].iloc[:, 0] if isinstance(df["Low"], pd.DataFrame) else df["Low"]
            vol = df["Volume"].iloc[:, 0] if isinstance(df["Volume"], pd.DataFrame) else df["Volume"]

            # Live Intraday VWAP (last trading day)
            last_date = df.index[-1].date()
            today_mask = df.index.date == last_date
            tp = (high + low + close) / 3
            today_tp = tp[today_mask]
            today_vol = vol[today_mask]
            vwap = float((today_tp * today_vol).sum() / today_vol.sum()) if today_vol.sum() > 0 else float(close.iloc[-1])

            # Previous Day High / Low (PDH / PDL)
            prev_mask = df.index.date < last_date
            pdh = float(high[prev_mask].iloc[-25:].max()) if prev_mask.any() else float(high.max())
            pdl = float(low[prev_mask].iloc[-25:].min()) if prev_mask.any() else float(low.min())

            ltp = float(close.iloc[-1])
            ema20 = float(close.ewm(span=20).mean().iloc[-1])
            rsi = float(calculate_rsi(close).iloc[-1])
            atr = float((high - low).iloc[-14:].mean())
            avg_vol = float(vol.iloc[-12:-2].mean())
            rvol = float(vol.iloc[-2]) / avg_vol if avg_vol > 0 else 1.0  # Last completed 15m candle

            name = sym.replace(".NS", "")
            score = 0
            side = None

            # STRICT BULLISH CONFLUENCE (Andrew Aziz VWAP + Minervini Momentum)
            if ltp > vwap and ltp > ema20 and 54 <= rsi <= 72:
                side = "BUY (CE)"
                score = 60
                if rvol >= 1.3: score += 20
                if ltp > pdh: score += 20
                entry = round(ltp, 1)
                sl = round(max(vwap - (0.3 * atr), ltp - (1.2 * atr)), 1)
                risk = max(entry - sl, 0.5)
                t1 = round(entry + (1.5 * risk), 1)
                t2 = round(entry + (2.5 * risk), 1)

            # STRICT BEARISH CONFLUENCE
            elif ltp < vwap and ltp < ema20 and 28 <= rsi <= 46:
                side = "SELL (PE)"
                score = 60
                if rvol >= 1.3: score += 20
                if ltp < pdl: score += 20
                entry = round(ltp, 1)
                sl = round(min(vwap + (0.3 * atr), ltp + (1.2 * atr)), 1)
                risk = max(sl - entry, 0.5)
                t1 = round(entry - (1.5 * risk), 1)
                t2 = round(entry - (2.5 * risk), 1)

            if side and score >= 80:
                qualified.append((score, (
                    f"{name} | {side} | QuantScore: {score}/100 | LTP: ₹{ltp:.1f} | VWAP: ₹{vwap:.1f} | "
                    f"15m RSI: {rsi:.1f} | RVOL: {rvol:.2f}x | EXACT Entry: ₹{entry} | SL: ₹{sl} | T1: ₹{t1} | T2: ₹{t2}"
                )))
        except Exception:
            continue

    qualified.sort(key=lambda x: x[0], reverse=True)
    if not qualified:
        return "NO STOCK PASSED STRICT 80+ QUANT FILTER — MARKET IS CHOPPY / NO TRADE ZONE. PROTECT CAPITAL."
    return "\n".join([x[1] for x in qualified[:5]])

def fetch_latest_news():
    collected = []
    for source, url in RSS_FEEDS.items():
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:4]:
                collected.append(f"[{source}] {entry.get('title', '')}")
        except Exception:
            pass
    return "\n".join(collected)

def clean_for_telegram_html(text):
    text = html.escape(text)
    text = re.sub(r'^#{1,6}\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    return text.replace('*', '')

def generate_omni_prediction(macros, social, nse_data, quant_setups, news):
    today = datetime.now().strftime("%d %b %Y | %I:%M %p IST")
    model = get_best_groq_model()

    prompt = f"""
    Tusi duniya de sab ton elite Institutional Quant & Multi-Asset Trading Brain ho.
    Tuhade dimag vich duniya diyan best trading books da nichod hai:
    - Mark Minervini (Trend & Strict Risk Management)
    - Andrew Aziz (Intraday 15m VWAP + Volume + PDH/PDL Breakouts)
    - Jesse Livermore (Tape Reading, Pivots & Avoiding Choppy Markets)
    - Institutional Macro Desk (Gold, Silver, Crude Oil, DXY, US 10Y Yield, India VIX correlations)

    Date/Time: {today}

    === 1. GLOBAL COMMODITIES, BONDS, CURRENCIES & VIX ===
    {macros}

    === 2. LIVE NSE OPTION CHAIN & FII/DII ===
    {nse_data}

    === 3. STRICT 15-MIN QUANT SCANNER (EXACT PYTHON LEVELS) ===
    {quant_setups}

    === 4. SOCIAL MEDIA CROWD SENTIMENT (REDDIT INDIA) ===
    {social}

    === 5. NEWSPAPERS & CORPORATE HEADLINES ===
    {news}

    CRITICAL ACCURACY RULES:
    1. NEVER invent or change Entry, SL, T1, or T2 numbers! Use ONLY the EXACT Python-calculated numbers from Section 3.
    2. If Section 3 says "NO TRADE ZONE", strictly advise the user to NOT take forced intraday trades today.
    3. Cross-check Gold/Silver/Crude/DXY/US 10Y Yield to predict pre-market & intraday sector flow (e.g., Crude down = Paints/Aviation up; DXY up = IT up / FII selling risk; Gold/Silver surge = Risk-off/Safe haven).
    4. Spot retail FOMO traps from Social Media data.
    5. NO Markdown tables (| --- |) or ### headers. Write in crisp, high-impact Roman Punjabi/Hindi.

    Output Format:

    🧠 **APEX OMNI-BRAIN QUANT DESK**
    🗓 {today}
    ━━━━━━━━━━━━━━━━━━━━

    🌍 **1. GLOBAL MACRO, GOLD/SILVER/OIL & VIX**
    • (Gold, Silver, Crude, DXY, US 10Y Yield te VIX da Indian market te exact impact)

    🎯 **2. NIFTY / BANKNIFTY OPTIONS PRE-PREDICTION**
    • **Bias & Trap Alert:** (PCR, Max OI Support/Resistance te Option Buyer vs Seller verdict)

    ⚡ **3. VERIFIED 15-MIN QUANT TRADES (ZERO GUESSWORK)**
    (Sirf Section 3 de verified stocks exact Entry/SL/T1/T2 naal likho; je No Trade Zone hai taan saaf likho)

    📱 **4. MEDIA & SOCIAL CROWD RADAR**
    • (Newspapers + Reddit crowd hype vs institutional smart money)

    🛡️ **5. MASTER TRADER RULE OF THE DAY**
    • (Minervini/Livermore style 1-line risk discipline rule)
    ━━━━━━━━━━━━━━━━━━━━
    ⚠️ _Quant Research & Educational Blueprint Only_
    """
    res = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model=model,
        temperature=0.15
    )
    return res.choices[0].message.content

def send_telegram(text):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    formatted = clean_for_telegram_html(text)
    for i in range(0, len(formatted), 3800):
        res = requests.post(url, json={
            "chat_id": CHAT_ID,
            "text": formatted[i:i+3800],
            "parse_mode": "HTML"
        })
        if res.status_code != 200:
            plain = re.sub(r'<[^>]+>', '', formatted[i:i+3800])
            requests.post(url, json={"chat_id": CHAT_ID, "text": plain})

if __name__ == "__main__":
    macros = fetch_global_commodities_macros()
    social = fetch_social_media_sentiment()
    nse_data = fetch_nse_option_chain_and_fiidii()
    quant_setups = run_strict_15m_intraday_scanner()
    news = fetch_latest_news()
    report = generate_omni_prediction(macros, social, nse_data, quant_setups, news)
    send_telegram(report)
    print("Apex Omni-Brain Report sent successfully!")
