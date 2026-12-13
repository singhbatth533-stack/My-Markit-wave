import os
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

def analyze_market(news_text, fii_dii_text):
    today = datetime.now().strftime("%d %B %Y, %I:%M %p")
    active_model = get_best_groq_model()
    print(f"Using Groq model: {active_model}")

    prompt = f"""
    Tusi ik institutional-grade Indian Stock Market Pro Trader te Research Desk ho.
    Date/Time: {today}

    --- FII/DII DATA ---
    {fii_dii_text}

    --- LIVE NEWS & CORPORATE UPDATES ---
    {news_text}

    Is saare data da gehra analysis karke simple Punjabi (Roman letters) vich ik crisp Telegram report banao:

    1. GLOBAL & MARKET MOOD: Global cues te FII/DII buying-selling da Nifty/BankNifty te ki asar hovega?
    2. BIG CONTRACTS / DEALS / NEWS CATALYSTS: Kehdiyan companies nu nava order, contract, merger, ya vaddi khabar mili hai?
    3. FII / DII & SMART MONEY FOCUS: Institutional buying/selling kis sector ya stock vich dikh rahi hai?
    4. INTRADAY RADAR (Momentum Stocks): Ajj de session layi 3-5 high-momentum stocks te ohna da catalyst.
    5. LONG-TERM WATCHLIST: Fundamental news te contracts de adhaar te lambe samay layi 2-3 strong stocks.

    Sirf concrete facts te data te adharit bullet points vich likho.
    """
    chat_completion = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model=active_model,
        temperature=0.3
    )
    return chat_completion.choices[0].message.content

def send_telegram(text):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    for i in range(0, len(text), 4000):
        requests.post(url, json={"chat_id": CHAT_ID, "text": text[i:i+4000]})

if __name__ == "__main__":
    news = fetch_latest_news()
    fii_dii = fetch_nse_fii_dii()
    report = analyze_market(news, fii_dii)
    send_telegram(report)
    print("Report sent successfully!")
