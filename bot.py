import os, requests
import yfinance as yf
import pandas as pd
from datetime import datetime
from zoneinfo import ZoneInfo
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
ACTIVE_MODEL = "gemini-3.5-flash-lite"

WATCHLIST = {
    "NIFTY 50": "^NSEI",
    "RELIANCE": "RELIANCE.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "TCS": "TCS.NS",
    "ICICIBANK": "ICICIBANK.NS"
}

CAPITAL_PER_TRADE = 20000.0
MAX_DAILY_LOSS = 1500.0
LOG_FILE = "pro_paper_trades.csv"
IST = ZoneInfo("Asia/Kolkata")

client = genai.Client(api_key=GEMINI_API_KEY)

class TradeDecision(BaseModel):
    action: str = Field(description="Sirf 'BUY', 'SELL', ya 'HOLD'")
    confidence: int = Field(description="0 se 100 ke beech score")
    stop_loss_pct: float = Field(description="Stop Loss % (0.5 se 1.2 ke beech)")
    target_pct: float = Field(description="Target % (1.0 se 2.5 ke beech)")
    reason: str = Field(description="Short 1-line reason (RSI + Pattern + News)")

def get_technical_data(ticker):
    df = yf.download(ticker, period="5d", interval="15m", progress=False, auto_adjust=True)
    if df.empty or len(df) < 25:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    df['RSI'] = 100 - (100 / (1 + (gain / loss)))
    df['EMA9'] = df['Close'].ewm(span=9, adjust=False).mean()
    df['EMA20'] = df['Close'].ewm(span=20, adjust=False).mean()

    last, prev = df.iloc[-1], df.iloc[-2]
    body = abs(last['Close'] - last['Open'])
    candle_range = last['High'] - last['Low']
    lower_wick = min(last['Open'], last['Close']) - last['Low']
    upper_wick = last['High'] - max(last['Open'], last['Close'])

    pattern = "Normal Candle"
    if candle_range > 0:
        if body <= (candle_range * 0.1):
            pattern = "Doji (Reversal Alert)"
        elif lower_wick > (body * 2) and upper_wick < body:
            pattern = "Hammer (Bullish)"
        elif upper_wick > (body * 2) and lower_wick < body:
            pattern = "Shooting Star (Bearish)"
        elif last['Close'] > prev['High'] and prev['Close'] < prev['Open']:
            pattern = "Bullish Engulfing"
        elif last['Close'] < prev['Low'] and prev['Close'] > prev['Open']:
            pattern = "Bearish Engulfing"

    trend = "Bullish (EMA9 > EMA20)" if last['EMA9'] > last['EMA20'] else "Bearish (EMA9 < EMA20)"
    return {
        "price": round(float(last['Close']), 2),
        "rsi": round(float(last['RSI']), 2),
        "trend": trend,
        "pattern": pattern
    }

def get_live_news(stock_name):
    try:
        query = f"{stock_name} share price NSE India news"
        url = f"https://news.google.com/rss/search?q={query.replace(' ', '+')}&hl=en-IN&gl=IN&ceid=IN:en"
        soup = BeautifulSoup(requests.get(url, timeout=5).content, features="xml")
        items = soup.find_all("item", limit=4)
        return [item.title.text for item in items] or ["No major news."]
    except:
        return ["News unavailable"]

def ask_gemini_ai(stock_name, tech, news_list):
    prompt = f"""
    Expert Indian Intraday Risk-Manager bankar {stock_name} analyze karein:
    Price: ₹{tech['price']} | RSI(14): {tech['rsi']} | Trend: {tech['trend']} | Pattern: {tech['pattern']}
    News: {'; '.join(news_list)}
    
    Strict Safety Rules:
    - BUY tabhi bolein jab RSI 35-65 ho aur Trend Bullish ho.
    - SELL tabhi bolein jab RSI 35-68 ho aur Trend Bearish ho.
    - Overbought (RSI > 70) ya Oversold (RSI < 30) ya mixed signals par strictly 'HOLD' bolein (Confidence < 78).
    """
    res = client.models.generate_content(
        model=ACTIVE_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=TradeDecision,
            temperature=0.15,
        ),
    )
    return TradeDecision.model_validate_json(res.text)

def load_trades():
    cols = ["ID", "Date", "Time", "Stock", "Action", "Entry", "Qty", "SL", "Target", "Status", "Exit_Price", "PnL", "Reason"]
    if not os.path.isfile(LOG_FILE):
        return pd.DataFrame(columns=cols)
    return pd.read_csv(LOG_FILE)

def save_trades(df):
    df.to_csv(LOG_FILE, index=False)

def run_bot():
    now_ist = datetime.now(IST)
    print(f"🤖 Cloud Scan Started: {now_ist.strftime('%Y-%m-%d %H:%M:%S IST')}")

    if not ((9, 30) <= (now_ist.hour, now_ist.minute) <= (15, 20)):
        print("💤 Market Closed (9:30 AM - 3:20 PM IST ke bahar hai). Skipping...")
        return

    df = load_trades()
    latest_prices = {}
    new_signals = []

    for name, ticker in WATCHLIST.items():
        try:
            tech = get_technical_data(ticker)
            if not tech:
                continue
            latest_prices[name] = tech["price"]
            decision = ask_gemini_ai(name, tech, get_live_news(name))
            print(f"[{name}] ₹{tech['price']} | RSI: {tech['rsi']} | {tech['pattern']} -> {decision.action} ({decision.confidence}%)")
            if decision.action in ["BUY", "SELL"] and decision.confidence >= 78:
                new_signals.append((name, tech["price"], decision))
        except Exception as e:
            print(f"⚠️ {name} Error: {e}")

    square_off = (now_ist.hour == 15 and now_ist.minute >= 15)
    if not df.empty:
        for idx, row in df[df["Status"] == "OPEN"].iterrows():
            stock = row["Stock"]
            if stock not in latest_prices:
                continue
            curr = latest_prices[stock]
            entry, sl, tgt, qty = float(row["Entry"]), float(row["SL"]), float(row["Target"]), int(row["Qty"])
            exit_reason = None

            if row["Action"] == "BUY":
                if curr >= tgt: exit_reason = "TARGET HIT 🎯"
                elif curr <= sl: exit_reason = "SL HIT 🛑"
                elif square_off: exit_reason = "AUTO SQUARE-OFF ⏰"
                pnl = round((curr - entry) * qty, 2)
            else:
                if curr <= tgt: exit_reason = "TARGET HIT 🎯"
                elif curr >= sl: exit_reason = "SL HIT 🛑"
                elif square_off: exit_reason = "AUTO SQUARE-OFF ⏰"
                pnl = round((entry - curr) * qty, 2)

            df.at[idx, "PnL"] = pnl
            if exit_reason:
                df.at[idx, "Status"] = exit_reason
                df.at[idx, "Exit_Price"] = curr
                print(f"✅ CLOSED {stock}: {exit_reason} | P&L: ₹{pnl}")

    today_str = now_ist.strftime("%Y-%m-%d")
    today_pnl = df[df["Date"] == today_str]["PnL"].sum() if not df.empty else 0.0

    if not square_off and today_pnl > -MAX_DAILY_LOSS:
        for stock_name, price, decision in new_signals:
            if not df[(df["Stock"] == stock_name) & (df["Status"] == "OPEN")].empty:
                continue
            qty = max(1, int(CAPITAL_PER_TRADE // price))
            sl = round(price * (1 - decision.stop_loss_pct / 100), 2) if decision.action == "BUY" else round(price * (1 + decision.stop_loss_pct / 100), 2)
            tgt = round(price * (1 + decision.target_pct / 100), 2) if decision.action == "BUY" else round(price * (1 - decision.target_pct / 100), 2)
            new_row = pd.DataFrame([{
                "ID": len(df) + 1, "Date": today_str, "Time": now_ist.strftime("%H:%M:%S"),
                "Stock": stock_name, "Action": decision.action, "Entry": price, "Qty": qty,
                "SL": sl, "Target": tgt, "Status": "OPEN", "Exit_Price": 0.0, "PnL": 0.0,
                "Reason": decision.reason
            }])
            df = pd.concat([df, new_row], ignore_index=True)
            print(f"🚨 NEW PAPER TRADE: {decision.action} {stock_name} @ ₹{price} | SL: ₹{sl} | Target: ₹{tgt}")

    save_trades(df)

if __name__ == "__main__":
    run_bot()
