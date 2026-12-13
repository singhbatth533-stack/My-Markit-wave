import os
import re
import html
import requests
import feedparser
from datetime import datetime
from groq import Groq

# 1. API Keys
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "").strip()
CHAT_ID = os.environ.get("CHAT_ID", "").strip()

client = Groq(api_key=GROQ_API_KEY)

# 2. Live Indian & Global Financial Feeds
RSS_FEEDS = {
    "ET Markets": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "Stocks in News & Contracts": "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
    "Moneycontrol Top News": "https://www.moneycontrol.com/rss/MCtopnews.xml",
    "Mint Markets": "https://www.livemint.com/rss/markets",
    "Global Markets": "https://feeds.marketwatch.com/marketwatch/topstories/"
}

def get_best_groq_model():
    try:
        models = [m.id for m in client.models.list().data]
        preferred = [
            "llama-3.3-70b-versatile",
            "openai/gpt-oss-120b",
            "qwen/qwen3-32b",
            "llama-3.1-8b-instant"
        ]
        for p in preferred:
            if p in models:
                return p
        for m in models:
            if "whisper" not in m and "guard" not in m and "tts" not in m:
                return m
    except Exception:
        pass
    return "llama-3.1-8b-instant"

def fetch_latest_news():
    collected = []
    for source, url in RSS_FEEDS.items():
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:6]:
                title = entry.get("title", "")
                summary = entry.get("summary", "")[:220]
                collected.append(f"[{source}] {title} - {summary}")
        except Exception as e:
            print(f"Error {source}: {e}")
    return "\n".join(collected)

def fetch_nse_fii_dii():
    url = "https://www.nseindia.com/api/fiidiiTradeReact"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json",
        "Referer": "https://www.nseindia.com/"
    }
    try:
        session = requests.Session()
        session.get("https://www.nseindia.com", headers=headers, timeout=10)
        res = session.get(url, headers=headers, timeout=10)
        if res.status_code == 200:
            return str(res.json())
    except Exception as e:
        return f"NSE FII/DII live fetch delayed: {e}"
    return "Data unavailable"

def clean_for_telegram_html(text):
    # Escape HTML special characters first
    text = html.escape(text)
    # Remove markdown headings (###)
    text = re.sub(r'^#{1,6}\s*', '', text, flags=re.MULTILINE)
    # Convert **bold** into clean Telegram <b>bold</b>
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    # Remove single stray asterisks
    text = text.replace('*', '')
    return text

def analyze_market(news_text, fii_dii_text):
    today = datetime.now().strftime("%d %b %Y | %I:%M %p")
    active_model = get_best_groq_model()

    prompt = f"""
    Tusi ik institutional-grade Indian Stock Market Pro Trader te Research Desk ho.
    Date/Time: {today}

    --- FII/DII DATA ---
    {fii_dii_text}

    --- LIVE NEWS & CORPORATE UPDATES ---
    {news_text}

    Is data da gehra analysis karke simple Punjabi (Roman letters) vich Telegram mobile screen layi ik bahut hi sohni te saaf report banao.

    STRICT FORMATTING RULES:
    - Koyi vi Markdown table (| --- |) ya ### bilkul na use karo (mobile screen te table kharab dikhdi hai).
    - Har stock layi clean vertical card/bullet format use karo.
    - Sirf **bold** use karo mukh shabdan layi.

    Bilkul is structure vich likho:

    📊 **PRO TRADER AI DESK**
    🗓 {today}
    ━━━━━━━━━━━━━━━━━━━━

    🌍 **1. GLOBAL & MARKET MOOD**
    • (2-3 crisp bullets: Global cues, Nifty & BankNifty outlook)

    📰 **2. BIG CONTRACTS, DEALS & NEWS**
    • **COMPANY NAME:** Order/News di detail te impact.

    🏦 **3. FII / DII & SMART MONEY FLOW**
    • (Institutional buying/selling trend te focus sectors)

    ⚡ **4. INTRADAY MOMENTUM RADAR**
    🔹 **STOCK NAME**
       └ Catalyst: (Khabar/Reason)
       └ Move: (Expected intraday direction/level)

    💎 **5. LONG-TERM WATCHLIST**
    🔸 **STOCK NAME** — (Fundamental & contract-based reason)

    ━━━━━━━━━━━━━━━━━━━━
    ⚠️ _Educational & Research Purpose Only_
    """
    chat_completion = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model=active_model,
        temperature=0.3
    )
    return chat_completion.choices[0].message.content

def send_telegram(text):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    formatted = clean_for_telegram_html(text)
    for i in range(0, len(formatted), 3800):
        res = requests.post(url, json={
            "chat_id": CHAT_ID,
            "text": formatted[i:i+3800],
            "parse_mode": "HTML"
        })
        # Fallback to plain text if any tag splits across chunks
        if res.status_code != 200:
            plain = re.sub(r'<[^>]+>', '', formatted[i:i+3800])
            requests.post(url, json={"chat_id": CHAT_ID, "text": plain})

if __name__ == "__main__":
    news = fetch_latest_news()
    fii_dii = fetch_nse_fii_dii()
    report = analyze_market(news, fii_dii)
    send_telegram(report)
    print("Clean formatted report sent successfully!")
