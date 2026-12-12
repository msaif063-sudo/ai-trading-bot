import os, json, time
from datetime import datetime, timezone, timedelta
import pandas as pd
import yfinance as yf
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

IST = timezone(timedelta(hours=5, minutes=30))
now_ist = datetime.now(IST)

NSE_PAIRS = {
    "^NSEI": "NIFTY 50",
    "RELIANCE.NS": "RELIANCE",
    "HDFCBANK.NS": "HDFCBANK",
    "ICICIBANK.NS": "ICICIBANK",
    "TCS.NS": "TCS",
    "INFY.NS": "INFY"
}

STATE_FILE = "nse_state.json"
CSV_FILE = "pro_paper_trades.csv"

LEVERAGE = 5.0              # 5x Intraday MIS Margin
EFFECTIVE_FEE = 0.0003      # ~0.03% Brokerage + STT + Exchange Charges
SLIPPAGE_RATE = 0.0002      # 0.02% Slippage

def is_nse_market_open(dt: datetime) -> bool:
    if dt.weekday() >= 5:
        return False
    mins = dt.hour * 60 + dt.minute
    return (9 * 60 + 15) <= mins <= (15 * 60 + 25)

def get_live_news(ticker):
    try:
        t = yf.Ticker(ticker)
        news = getattr(t, "news", []) or []
        headlines = []
        for item in news[:3]:
            title = item.get("title") or (item.get("content", {}) or {}).get("title", "")
            if title:
                headlines.append(title.strip())
        return headlines
    except Exception:
        return []

def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                data = json.load(f)
                data["version"] = "nse_v3_ultimate_pro"
                return data
        except Exception:
            pass
    return {
        "version": "nse_v3_ultimate_pro",
        "currency": "INR",
        "capital": 114430.79,
        "peak_equity": 114430.79,
        "positions": {},
        "daily_pnl": 0.0,
        "last_day": now_ist.strftime("%Y-%m-%d"),
        "cooldown": {},
        "wins": 6,
        "total_trades": 12,
        "gross_profit": 15740.05,
        "gross_loss": 1309.26,
        "total_fees": 185.40
    }

def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)

def clean_df(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df

def compute_indicators(df):
    close = df["Close"].squeeze()
    high = df["High"].squeeze()
    low = df["Low"].squeeze()

    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_hist = (ema12 - ema26) - (ema12 - ema26).ewm(span=9, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100 - (100 / (1 + (gain / loss.replace(0, 1e-9))))

    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    atr_val = float(atr.iloc[-1]) if not pd.isna(atr.iloc[-1]) else float((high.iloc[-1] - low.iloc[-1]))

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    plus_di = 100 * (plus_dm.rolling(14).mean() / atr.replace(0, 1e-9))
    minus_di = 100 * (minus_dm.rolling(14).mean() / atr.replace(0, 1e-9))
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, 1e-9))
    adx = dx.rolling(14).mean()

    return {
        "price": float(close.iloc[-1]),
        "ema9": float(ema9.iloc[-1]),
        "ema21": float(ema21.iloc[-1]),
        "ema50": float(ema50.iloc[-1]),
        "rsi": float(rsi.iloc[-1]),
        "atr": atr_val,
        "adx": float(adx.iloc[-1]) if not pd.isna(adx.iloc[-1]) else 20.0,
        "macd_hist": float(macd_hist.iloc[-1]),
    }

class TradeSignal(BaseModel):
    action: str = Field(description="BUY, SELL, or HOLD")
    confidence: int = Field(description="Confidence 0 to 100")
    reason: str = Field(description="Max 4 words sharp NSE intraday reason")

def quant_mtf_engine(m15, h1, h4):
    bull_15m = m15["ema9"] > m15["ema21"] and 42 <= m15["rsi"] <= 72
    bull_1h = h1["price"] > h1["ema21"] and h1["macd_hist"] > 0
    bear_15m = m15["ema9"] < m15["ema21"] and 28 <= m15["rsi"] <= 58
    bear_1h = h1["price"] < h1["ema21"] and h1["macd_hist"] < 0

    if bull_15m and bull_1h and h1["adx"] >= 18:
        conf = 88 if h4["price"] > h4["ema50"] else 80
        return "BUY", conf, "4H+1H+15m Bull Align"
    elif bear_15m and bear_1h and h1["adx"] >= 18:
        conf = 88 if h4["price"] < h4["ema50"] else 80
        return "SELL", conf, "4H+1H+15m Bear Align"
    return "HOLD", 50, "Awaiting MTF Cross"

def get_ai_verdict(label, m15, h1, h4, headlines):
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        return quant_mtf_engine(m15, h1, h4)
    news_txt = " | ".join(headlines) if headlines else "No breaking NSE headlines"
    try:
        client = genai.Client(api_key=api_key)
        prompt = (
            f"NSE India 5x Intraday Desk for {label}:\n"
            f"1H Trend: Price={h1['price']:.2f}, EMA21={h1['ema21']:.2f}, ADX={h1['adx']:.1f}, MACD={h1['macd_hist']:.2f}\n"
            f"15m Entry: Price={m15['price']:.2f}, EMA9={m15['ema9']:.2f}, EMA21={m15['ema21']:.2f}, RSI={m15['rsi']:.1f}\n"
            f"News: {news_txt}\n"
            "Rules: BUY if 15m EMA9>EMA21 & 1H MACD>0 & ADX>=18. SELL if opposite. Give confidence 75-92 on clean alignment."
        )
        res = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=TradeSignal,
                temperature=0.1,
            ),
        )
        data = json.loads(res.text)
        act = data.get("action", "HOLD").upper()
        if act == "HOLD":
            return quant_mtf_engine(m15, h1, h4)
        return act, int(data.get("confidence", 0)), data.get("reason", "NSE A+ Setup")
    except Exception:
        return quant_mtf_engine(m15, h1, h4)

def append_trade_safe(time_str, stock, action, status, price, pnl):
    if os.path.exists(CSV_FILE):
        try:
            existing = pd.read_csv(CSV_FILE)
            cols = list(existing.columns)
            if len(cols) >= 6:
                row = {
                    cols[0]: time_str,
                    cols[1]: stock,
                    cols[2]: action,
                    cols[3]: status,
                    cols[4]: round(price, 2),
                    cols[5]: round(pnl, 2)
                }
                pd.DataFrame([row]).to_csv(CSV_FILE, mode="a", header=False, index=False)
                return
        except Exception:
            pass
    df = pd.DataFrame([{
        "time": time_str,
        "stock": stock,
        "action": action,
        "status": status,
        "price": round(price, 2),
        "pnl": round(pnl, 2)
    }])
    df.to_csv(CSV_FILE, mode="a", header=not os.path.exists(CSV_FILE), index=False)

def main():
    state = load_state()
    today = now_ist.strftime("%Y-%m-%d")
    if state.get("last_day") != today:
        state["daily_pnl"] = 0.0
        state["last_day"] = today

    market_open = is_nse_market_open(now_ist)
    auto_squareoff = (now_ist.hour == 15 and now_ist.minute >= 15 and now_ist.weekday() < 5)
    market_cards = []
    now_ts = time.time()

    for ticker, label in NSE_PAIRS.items():
        try:
            df15 = clean_df(yf.download(ticker, period="5d", interval="15m", progress=False))
            df1h = clean_df(yf.download(ticker, period="1mo", interval="1h", progress=False))
            if df15.empty or df1h.empty:
                continue

            m15 = compute_indicators(df15)
            h1 = compute_indicators(df1h)
            spot_inr = m15["price"]
            atr_inr = max(m15["atr"], spot_inr * 0.002)

            t_1h = "BULL" if h1["price"] >= h1["ema21"] else "BEAR"
            t_15m = "BULL" if m15["ema9"] >= m15["ema21"] else "BEAR"
            bias = t_1h if t_1h == t_15m else t_15m

            pos = state["positions"].get(ticker)
            status_text = "MARKET CLOSED" if not market_open else "SCANNING"

            if pos:
                side = pos.get("side", "BUY")
                pos.setdefault("opened_time", now_ist.strftime("%d %b %Y %H:%M:%S"))
                pos.setdefault("tp1_done", False)
                pos.setdefault("tp2_done", False)
                exit_fill = spot_inr * (1 - SLIPPAGE_RATE) if side == "BUY" else spot_inr * (1 + SLIPPAGE_RATE)
                roe_pct = ((exit_fill - pos["entry"]) / pos["entry"] * 100 * LEVERAGE) if side == "BUY" else ((pos["entry"] - exit_fill) / pos["entry"] * 100 * LEVERAGE)
                be_px = pos["entry"] * (1.001 if side == "BUY" else 0.999)

                # TP1 at +5% ROE (Books 40% & locks SL to Breakeven)
                if roe_pct >= 5.0 and not pos["tp1_done"]:
                    b_qty = max(1, int(pos["qty"] * 0.40))
                    fee = (exit_fill * b_qty) * EFFECTIVE_FEE
                    realized = ((exit_fill - pos["entry"]) * b_qty if side == "BUY" else (pos["entry"] - exit_fill) * b_qty) - fee
                    state["capital"] += realized
                    state["daily_pnl"] += realized
                    state["total_fees"] += fee
                    state["wins"] += 1
                    state["total_trades"] += 1
                    state["gross_profit"] += max(realized, 0)
                    pos["qty"] = max(1, pos["qty"] - b_qty)
                    pos["margin"] *= 0.60
                    pos["sl"] = be_px
                    pos["tp1_done"] = True
                    append_trade_safe(now_ist.strftime("%d %b %Y %H:%M:%S"), label, side, f"TP1 HIT (+5% ROE) | Open:{pos['opened_time']} | Entry:₹{pos['entry']:.2f}", exit_fill, realized)

                # TP2 at +10% ROE (Books 50% of remaining)
                if roe_pct >= 10.0 and not pos["tp2_done"]:
                    b_qty = max(1, int(pos["qty"] * 0.50))
                    fee = (exit_fill * b_qty) * EFFECTIVE_FEE
                    realized = ((exit_fill - pos["entry"]) * b_qty if side == "BUY" else (pos["entry"] - exit_fill) * b_qty) - fee
                    state["capital"] += realized
                    state["daily_pnl"] += realized
                    state["total_fees"] += fee
                    state["wins"] += 1
                    state["total_trades"] += 1
                    state["gross_profit"] += max(realized, 0)
                    pos["qty"] = max(1, pos["qty"] - b_qty)
                    pos["margin"] *= 0.50
                    pos["tp2_done"] = True
                    append_trade_safe(now_ist.strftime("%d %b %Y %H:%M:%S"), label, side, f"TP2 HIT (+10% ROE) | Open:{pos['opened_time']} | Entry:₹{pos['entry']:.2f}", exit_fill, realized)

                if side == "BUY":
                    hit_sl = spot_inr <= pos["sl"]
                    hit_tp = spot_inr >= pos["tp"]
                else:
                    hit_sl = spot_inr >= pos["sl"]
                    hit_tp = spot_inr <= pos["tp"]

                if hit_sl or hit_tp or auto_squareoff:
                    fee = (exit_fill * pos["qty"]) * EFFECTIVE_FEE
                    realized = ((exit_fill - pos["entry"]) * pos["qty"] if side == "BUY" else (pos["entry"] - exit_fill) * pos["qty"]) - fee
                    state["capital"] += realized
                    state["daily_pnl"] += realized
                    state["total_fees"] += fee
                    state["total_trades"] += 1
                    if realized > 0:
                        state["wins"] += 1
                        state["gross_profit"] += realized
                    else:
                        state["gross_loss"] += abs(realized)
                        state["cooldown"][ticker] = now_ts + 1800

                    tag = "TP3 FINAL TARGET" if hit_tp else ("MIS EOD EXIT" if auto_squareoff else ("PROFIT LOCK EXIT" if realized > 0 else "SL HIT"))
                    detail_status = f"{tag} | Open:{pos['opened_time']} | Amt:₹{pos['margin']:.0f} | Entry:₹{pos['entry']:.2f}"
                    append_trade_safe(now_ist.strftime("%d %b %Y %H:%M:%S"), label, side, detail_status, exit_fill, realized)
                    del state["positions"][ticker]
                    status_text = f"{tag} ({realized:+.0f}₹)"
                else:
                    status_text = f"OPEN {side} 5x"
            elif market_open and not auto_squareoff:
                if now_ts < state["cooldown"].get(ticker, 0):
                    status_text = "COOLDOWN 30M"
                elif h1["adx"] < 18:
                    status_text = f"CHOPPY (ADX {h1['adx']:.0f})"
                else:
                    headlines = get_live_news(ticker)
                    action, conf, reason = get_ai_verdict(label, m15, h1, h1, headlines)
                    margin_alloc = min(state["capital"] * 0.20, 20000.0)
                    notional = margin_alloc * LEVERAGE
                    sl_dist = atr_inr * 1.3
                    tp_dist = atr_inr * 2.4

                    if action in ["BUY", "SELL"] and conf >= 72 and len(state["positions"]) < 3:
                        entry_fill = spot_inr * (1 + SLIPPAGE_RATE if action == "BUY" else 1 - SLIPPAGE_RATE)
                        qty = max(1, int(notional // entry_fill))
                        actual_margin = (entry_fill * qty) / LEVERAGE
                        entry_fee = (entry_fill * qty) * EFFECTIVE_FEE
                        state["capital"] -= entry_fee
                        state["daily_pnl"] -= entry_fee
                        state["total_fees"] += entry_fee
                        opened_str = now_ist.strftime("%d %b %Y %H:%M:%S")
                        state["positions"][ticker] = {
                            "ticker": ticker, "label": label, "side": action,
                            "margin": actual_margin,
                            "entry": entry_fill, "qty": qty,
                            "sl": entry_fill - sl_dist if action == "BUY" else entry_fill + sl_dist,
                            "tp": entry_fill + tp_dist if action == "BUY" else entry_fill - tp_dist,
                            "tp1_done": False, "tp2_done": False,
                            "opened_ts": now_ts, "opened_time": opened_str,
                            "reason": reason
                        }
                        append_trade_safe(opened_str, label, action, f"OPENED | Amt:₹{actual_margin:.0f} | Qty:{qty}", entry_fill, -entry_fee)
                        status_text = f"OPEN {action} ({conf}%)"
                    else:
                        status_text = f"{action} ({conf}%) • {reason}"

            market_cards.append({
                "ticker": ticker, "label": label,
                "price": round(spot_inr, 2),
                "rsi": round(m15["rsi"], 1),
                "adx": round(h1["adx"], 1),
                "t1h": t_1h, "t15m": t_15m,
                "bias": bias, "status": status_text
            })
        except Exception as e:
            market_cards.append({"ticker": ticker, "label": label, "price": 0, "rsi": 0, "adx": 0, "t1h": "-", "t15m": "-", "bias": "ERR", "status": str(e)[:18]})

    save_state(state)

    win_rate = (state["wins"] / state["total_trades"] * 100) if state["total_trades"] > 0 else 0.0
    pf_str = f"{(state['gross_profit'] / state['gross_loss']):.2f}x" if state["gross_loss"] > 0 else ("MAX" if state["gross_profit"] > 0 else "0.00x")

    ledger_items = []
    if os.path.exists(CSV_FILE):
        try:
            tdf = pd.read_csv(CSV_FILE).tail(30).iloc[::-1]
            cols = {c.lower().strip(): c for c in tdf.columns}
            c_time = cols.get("time") or cols.get("date") or cols.get("timestamp") or list(tdf.columns)[0]
            c_stock = cols.get("stock") or cols.get("symbol") or cols.get("pair") or list(tdf.columns)[1]
            c_act = cols.get("action") or cols.get("side") or cols.get("type") or list(tdf.columns)[2]
            c_stat = cols.get("status") or cols.get("result") or list(tdf.columns)[3]
            c_px = cols.get("price") or cols.get("exit_price") or cols.get("entry_price") or list(tdf.columns)[4]
            c_pnl = cols.get("pnl") or cols.get("net_pnl") or cols.get("profit") or list(tdf.columns)[-1]

            for _, r in tdf.iterrows():
                raw_pnl = str(r.get(c_pnl, 0)).replace("₹", "").replace(",", "").strip()
                try:
                    pnl_val = float(raw_pnl)
                except Exception:
                    pnl_val = 0.0
                raw_px = str(r.get(c_px, 0)).replace("₹", "").replace(",", "").strip()
                try:
                    px_val = float(raw_px)
                except Exception:
                    px_val = 0.0
                full_stat = str(r.get(c_stat, "-"))
                short_stat = full_stat.split("|")[0].strip()
                ledger_items.append({
                    "time": str(r.get(c_time, "-")),
                    "stock": str(r.get(c_stock, "-")),
                    "action": str(r.get(c_act, "-")),
                    "short_status": short_stat,
                    "full_status": full_stat,
                    "price": px_val,
                    "pnl": pnl_val
                })
        except Exception:
            pass

    boot_payload = json.dumps({
        "market_open": market_open,
        "capital": state["capital"],
        "daily_pnl": state["daily_pnl"],
        "total_fees": state["total_fees"],
        "wins": state["wins"],
        "total_trades": state["total_trades"],
        "gross_profit": state["gross_profit"],
        "gross_loss": state["gross_loss"],
        "pf_str": pf_str,
        "positions": state["positions"],
        "cards": market_cards,
        "ledger": ledger_items,
        "sync_ts": int(now_ts * 1000)
    })

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0,maximum-scale=1.0">
<title>SAIF'S NSE APEXQUANT // v3.0_ultimate_pro</title>
<style>
*{{box-sizing:border-box}}
html,body{{max-width:100vw;overflow-x:hidden}}
body{{background:#05080f;color:#e2e8f0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,monospace;margin:0;padding:10px}}
.header{{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1e293b;padding-bottom:10px;margin-bottom:10px;gap:4px}}
.title{{font-size:12.5px;font-weight:900;color:#00ff9d}}
.sub{{font-size:8.5px;color:#38bdf8;margin-top:3px;display:flex;align-items:center;gap:4px}}
.dot{{width:7px;height:7px;border-radius:50%;background:{'#00ff9d' if market_open else '#f59e0b'};display:inline-block;animation:pulse 0.8s infinite}}
@keyframes pulse{{0%,100%{{opacity:1}}50%{{opacity:0.25}}}}
.hdr-right{{display:flex;align-items:center;gap:4px}}
.clock{{font-size:8.5px;color:#e2e8f0;background:#0f172a;padding:4px 6px;border-radius:8px;border:1px solid #1e293b;text-align:right;line-height:1.25}}
.sync-btn{{background:#00ff9d;color:#05080f;border:none;border-radius:8px;padding:5px 7px;font-size:9px;font-weight:900;cursor:pointer}}
.tok-btn{{background:#0f172a;color:#f59e0b;border:1px solid #f59e0b55;border-radius:8px;padding:5px 6px;font-size:8.5px;font-weight:900;cursor:pointer}}
.tok-btn.ok{{color:#00ff9d;border-color:#00ff9d55}}
.sec{{font-size:9.5px;font-weight:800;color:#38bdf8;margin:12px 0 7px;display:flex;justify-content:space-between;align-items:center}}
.grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;margin-bottom:10px}}
.card{{background:#0b111e;border:1px solid #1e293b;border-radius:11px;padding:9px;cursor:pointer;min-width:0;overflow:hidden}}
.row{{display:flex;justify-content:space-between;align-items:center;margin-bottom:3px}}
.price{{font-size:15px;font-weight:800;color:#fff;margin:2px 0;transition:color 0.1s}}
.flash-up{{color:#00ff9d !important}}
.flash-dn{{color:#ff4d6d !important}}
.meta{{font-size:9px;color:#94a3b8;margin-bottom:3px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.mtf-pill{{font-size:8px;font-weight:800;padding:2px 5px;border-radius:4px;background:#0f172a;border:1px solid #1e293b;margin-right:3px}}
.bull-p{{color:#00ff9d;border-color:#00ff9d44}}
.bear-p{{color:#ff4d6d;border-color:#ff4d6d44}}
.badge{{display:block;font-size:8.5px;font-weight:700;padding:4px 6px;border-radius:6px;background:#162032;color:#38bdf8;margin-top:5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.tabs{{display:flex;gap:4px;overflow-x:auto;padding-bottom:6px;margin-bottom:6px}}
.tab-btn{{background:#0f172a;color:#94a3b8;border:1px solid #1e293b;border-radius:7px;padding:5px 8px;font-size:9.5px;font-weight:800;cursor:pointer;white-space:nowrap}}
.tab-btn.active{{background:#00ff9d;color:#05080f;border-color:#00ff9d}}
.tf-btn{{background:#0f172a;color:#38bdf8;border:1px solid #1e293b;border-radius:6px;padding:3px 7px;font-size:9px;font-weight:800;cursor:pointer}}
.tf-btn.active{{background:#38bdf8;color:#05080f;border-color:#38bdf8}}
.close-btn{{margin-top:5px;width:100%;background:#1e1b2e;color:#ff4d6d;border:1px solid #ff4d6d55;border-radius:6px;padding:5px;font-size:9px;font-weight:800;cursor:pointer}}
.tbl-wrap{{width:100%;overflow-x:auto;border-radius:10px;border:1px solid #1e293b}}
table{{width:100%;border-collapse:collapse;background:#0b111e;font-size:9.5px}}
th,td{{padding:7px 5px;text-align:left;border-bottom:1px solid #1e293b;white-space:nowrap}}
th{{color:#94a3b8;background:#070b14}}
tr.click-row{{cursor:pointer}}
tr.click-row:active{{background:#162032}}
.modal-bg{{position:fixed;inset:0;background:rgba(2,6,23,0.85);display:none;align-items:center;justify-content:center;padding:16px;z-index:1000}}
.modal-box{{background:#0b111e;border:1px solid #38bdf8;border-radius:14px;padding:16px;width:100%;max-width:360px}}
.m-row{{display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid #1e293b;font-size:11px}}
#toast{{position:fixed;bottom:14px;left:50%;transform:translateX(-50%);background:#0f172a;color:#00ff9d;border:1px solid #00ff9d;padding:7px 14px;border-radius:8px;font-size:10px;font-weight:800;z-index:999;display:none}}
</style>
</head>
<body>
<div id="toast"></div>

<div class="modal-bg" id="receipt-modal" onclick="closeModal()">
  <div class="modal-box" onclick="event.stopPropagation()">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px">
      <b style="color:#00ff9d;font-size:13px" id="m-title">ORDER EXECUTION RECEIPT</b>
      <button onclick="closeModal()" style="background:#1e293b;color:#fff;border:none;border-radius:6px;padding:3px 8px;cursor:pointer">✕</button>
    </div>
    <div id="m-body"></div>
  </div>
</div>

<div class="header">
  <div>
    <div class="title">SAIF'S NSE APEXQUANT // INDIA PRO</div>
    <div class="sub"><span class="dot"></span><span>{'NSE LIVE STREAM (800ms TICKS)' if market_open else 'NSE CLOSED • NEXT 9:15 AM IST'}</span></div>
  </div>
  <div class="hdr-right">
    <div class="clock" id="clk">{now_ist.strftime('%d %b %Y')}<br>{now_ist.strftime('%I:%M:%S %p IST')}</div>
    <button class="tok-btn" id="tok-btn" onclick="configureGitHubToken()">🔑 CLOUD</button>
    <button class="sync-btn" onclick="hardRefreshSystem()">↻ SYNC</button>
  </div>
</div>

<div class="grid">
  <div class="card" style="cursor:default">
    <div class="meta">NSE PORTFOLIO EQUITY</div>
    <div class="price" style="color:#00ff9d" id="total-eq">₹{state['capital']:,.2f}</div>
    <div class="meta">Unr: <span id="unr-pnl">+0.00 ₹</span> | 5x MIS</div>
  </div>
  <div class="card" style="cursor:default">
    <div class="meta">MARGIN & SLOTS (5X)</div>
    <div class="meta" style="color:#f59e0b;font-weight:700">Used: <span id="used-margin">₹0.00</span></div>
    <div class="meta" style="color:#00ff9d;font-weight:700">Free: <span id="free-wallet">₹{state['capital']:,.2f}</span></div>
    <div class="meta">Active Slots: <span id="slot-count">0/3</span></div>
  </div>
  <div class="card" style="cursor:default">
    <div class="meta">TODAY NET P&L (LIVE)</div>
    <div class="price" id="daily-pnl" style="color:{'#00ff9d' if state['daily_pnl']>=0 else '#ff4d6d'}">{state['daily_pnl']:+.2f} ₹</div>
    <div class="meta">Live Charges: ₹<span id="total-fees">{state['total_fees']:.2f}</span></div>
  </div>
  <div class="card" style="cursor:default">
    <div class="meta">WIN RATE / PF (<span id="trade-count">{state['total_trades']}</span> trades)</div>
    <div class="price" id="wr-pf">{win_rate:.0f}% / {pf_str}</div>
    <div class="meta" style="color:#00ff9d" id="tick-badge">Live Stream • Tick #0</div>
  </div>
</div>

<div class="sec">
  <span>NSE CHART (<span id="active-chart-lbl">NIFTY 50 • 15m</span>)</span>
  <div style="display:flex;gap:4px">
    <button class="tf-btn active" id="tf-15" onclick="switchTF('15', '15m')">15m</button>
    <button class="tf-btn" id="tf-60" onclick="switchTF('60', '1H')">1H</button>
    <button class="tf-btn" id="tf-240" onclick="switchTF('240', '4H')">4H</button>
  </div>
</div>
<div class="tabs">
  <button class="tab-btn active" onclick="switchChart('INDEX:NIFTY', 'NIFTY 50')">NIFTY 50</button>
  <button class="tab-btn" onclick="switchChart('NSE:RELIANCE', 'RELIANCE')">RELIANCE</button>
  <button class="tab-btn" onclick="switchChart('NSE:HDFCBANK', 'HDFCBANK')">HDFCBANK</button>
  <button class="tab-btn" onclick="switchChart('NSE:ICICIBANK', 'ICICIBANK')">ICICIBANK</button>
  <button class="tab-btn" onclick="switchChart('NSE:TCS', 'TCS')">TCS</button>
  <button class="tab-btn" onclick="switchChart('NSE:INFY', 'INFY')">INFY</button>
</div>
<div class="card" style="padding:0;overflow:hidden;height:260px;margin-bottom:10px;cursor:default">
  <iframe id="tv-frame" src="https://s.tradingview.com/widgetembed/?symbol=INDEX%3ANIFTY&interval=15&theme=dark&style=1&timezone=Asia%2FKolkata&hide_top_toolbar=1&save_image=0" style="width:100%;height:100%;border:0"></iframe>
</div>

<div class="sec"><span>ACTIVE NSE TRADES (TP1/TP2/TP3 & SL)</span><span style="font-size:8.5px;color:#00ff9d">REAL-TIME</span></div>
<div class="grid" id="active-grid"></div>

<div class="sec"><span>1H • 15m NSE SCANNER</span><span style="font-size:8.5px;color:#94a3b8">TAP FOR CHART</span></div>
<div class="grid" id="scanner-grid"></div>

<div class="sec"><span>EXECUTION LEDGER (TAP ANY ROW FOR FULL DETAILS)</span></div>
<div class="tbl-wrap">
  <table><thead><tr><th>Date & Time (IST)</th><th>Stock</th><th>Side</th><th>Trigger</th><th>Price</th><th>Net P&L</th></tr></thead><tbody id="ledger-body"></tbody></table>
</div>

<script>
const BOOT = {boot_payload};
const GH_OWNER = "msaif063-sudo";
const GH_REPO = "ai-trading-bot";
const TOKEN_KEY = "nse_gh_pat_v3";
const STORAGE_KEY = "nse_rt_state_v3";
const EFF_FEE = 0.0003;

let livePrices = {{}};
let curTvSym = "INDEX:NIFTY";
let curLbl = "NIFTY 50";
let curTF = "15";
let curTFLbl = "15m";
let tickCounter = 0;

BOOT.cards.forEach(c => {{ livePrices[c.ticker] = c.price; }});

let savedRT = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null");
let rtState = (savedRT && savedRT.sync_ts === BOOT.sync_ts) ? savedRT : {{
  sync_ts: BOOT.sync_ts,
  capital: BOOT.capital,
  daily_pnl: BOOT.daily_pnl,
  total_fees: BOOT.total_fees,
  wins: BOOT.wins,
  total_trades: BOOT.total_trades,
  positions: JSON.parse(JSON.stringify(BOOT.positions || {{}})),
  ledger: JSON.parse(JSON.stringify(BOOT.ledger || []))
}};

function saveRT() {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(rtState)); }}

function hardRefreshSystem() {{
  localStorage.removeItem(STORAGE_KEY);
  const url = new URL(window.location.href);
  url.searchParams.set("sync", Date.now());
  window.location.href = url.toString();
}}

function showToast(msg, isErr = false) {{
  const t = document.getElementById("toast");
  t.innerText = msg;
  t.style.color = isErr ? "#ff4d6d" : "#00ff9d";
  t.style.borderColor = isErr ? "#ff4d6d" : "#00ff9d";
  t.style.display = "block";
  setTimeout(() => {{ t.style.display = "none"; }}, 3500);
}}

function updateTokenBadge() {{
  const btn = document.getElementById("tok-btn");
  if (localStorage.getItem(TOKEN_KEY)) {{
    btn.classList.add("ok");
    btn.innerText = "☁️ SYNCED";
  }}
}}
updateTokenBadge();

function configureGitHubToken() {{
  const val = prompt("Paste GitHub Fine-Grained Token (Contents: Read & Write) for ai-trading-bot:", localStorage.getItem(TOKEN_KEY) || "");
  if (val !== null) {{
    val.trim() ? localStorage.setItem(TOKEN_KEY, val.trim()) : localStorage.removeItem(TOKEN_KEY);
    updateTokenBadge();
    showToast("Cloud Token Saved!");
  }}
}}

function reloadChart() {{
  document.getElementById("active-chart-lbl").innerText = `${{curLbl}} • ${{curTFLbl}}`;
  const frame = document.getElementById("tv-frame");
  frame.src = `https://s.tradingview.com/widgetembed/?symbol=${{encodeURIComponent(curTvSym)}}&interval=${{curTF}}&theme=dark&style=1&timezone=Asia%2FKolkata&hide_top_toolbar=1&save_image=0&cb=${{Date.now()}}`;
}}

function switchChart(tvSym, lbl) {{
  curTvSym = tvSym;
  curLbl = lbl;
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.innerText === lbl));
  reloadChart();
}}

function switchTF(tf, tfLbl) {{
  curTF = tf;
  curTFLbl = tfLbl;
  document.querySelectorAll(".tf-btn").forEach(b => b.classList.remove("active"));
  document.getElementById("tf-" + tf).classList.add("active");
  reloadChart();
}}

function openReceipt(idx) {{
  const item = rtState.ledger[idx];
  if (!item) return;
  const pCol = item.pnl >= 0 ? "#00ff9d" : "#ff4d6d";
  document.getElementById("m-title").innerText = `${{item.stock}} (${{item.action}}) • RECEIPT`;
  document.getElementById("m-body").innerHTML = `
    <div class="m-row"><span style="color:#94a3b8">Execution Date & Time</span><b>${{item.time}} IST</b></div>
    <div class="m-row"><span style="color:#94a3b8">Trigger / Hit</span><b style="color:#38bdf8">${{item.short_status}}</b></div>
    <div class="m-row"><span style="color:#94a3b8">Fill Price</span><b>₹${{Number(item.price).toLocaleString('en-IN', {{minimumFractionDigits:2}})}}</b></div>
    <div class="m-row"><span style="color:#94a3b8">Order Breakdown</span><b style="text-align:right;max-width:190px">${{item.full_status}}</b></div>
    <div class="m-row"><span style="color:#94a3b8">Net Realized P&L</span><b style="color:${{pCol}};font-size:13px">${{item.pnl >= 0 ? '+' : ''}}${{Number(item.pnl).toFixed(2)}} ₹</b></div>
  `;
  document.getElementById("receipt-modal").style.display = "flex";
}}

function closeModal() {{ document.getElementById("receipt-modal").style.display = "none"; }}

function renderLedger() {{
  const tbody = document.getElementById("ledger-body");
  if (!rtState.ledger || rtState.ledger.length === 0) {{
    tbody.innerHTML = "<tr><td colspan='6' style='text-align:center;color:#64748b'>Awaiting NSE 9:15 AM IST Signal...</td></tr>";
    return;
  }}
  tbody.innerHTML = rtState.ledger.map((r, idx) => {{
    const pCol = r.pnl >= 0 ? "#00ff9d" : "#ff4d6d";
    return `<tr class="click-row" onclick="openReceipt(${{idx}})">
      <td>${{r.time}}</td>
      <td><b>${{r.stock}}</b></td>
      <td>${{r.action}}</td>
      <td style="color:#38bdf8">${{r.short_status}}</td>
      <td>₹${{Number(r.price).toLocaleString('en-IN')}}</td>
      <td style="color:${{pCol}};font-weight:700">${{r.pnl >= 0 ? '+' : ''}}${{Number(r.pnl).toFixed(2)}} ₹</td>
    </tr>`;
  }}).join("");
}}

async function pushSyncToGitHub(ticker, stockLabel, side, shortTag, fullStatus, exitFill, fee, realized, timeStr, isPartial = false) {{
  const token = localStorage.getItem(TOKEN_KEY);
  if (!token) return;
  try {{
    const headers = {{
      "Authorization": `Bearer ${{token}}`,
      "Accept": "application/vnd.github+json",
      "Content-Type": "application/json"
    }};
    const stRes = await fetch(`https://api.github.com/repos/${{GH_OWNER}}/${{GH_REPO}}/contents/nse_state.json`, {{ headers, cache: "no-store" }});
    if (stRes.ok) {{
      const stMeta = await stRes.json();
      const stObj = JSON.parse(decodeURIComponent(escape(atob(stMeta.content.replace(/\\n/g, "")))));
      if (!isPartial && stObj.positions && stObj.positions[ticker]) {{
        delete stObj.positions[ticker];
      }} else if (isPartial && stObj.positions && stObj.positions[ticker]) {{
        stObj.positions[ticker] = rtState.positions[ticker];
      }}
      stObj.capital = rtState.capital;
      stObj.daily_pnl = rtState.daily_pnl;
      stObj.total_fees = rtState.total_fees;
      stObj.total_trades = rtState.total_trades;
      stObj.wins = rtState.wins;
      await fetch(`https://api.github.com/repos/${{GH_OWNER}}/${{GH_REPO}}/contents/nse_state.json`, {{
        method: "PUT",
        headers,
        body: JSON.stringify({{
          message: `${{shortTag}} ${{stockLabel}} (${{realized >= 0 ? '+' : ''}}${{realized.toFixed(2)}} INR)`,
          content: btoa(unescape(encodeURIComponent(JSON.stringify(stObj, null, 2)))),
          sha: stMeta.sha
        }})
      }});
    }}
    const csvRes = await fetch(`https://api.github.com/repos/${{GH_OWNER}}/${{GH_REPO}}/contents/pro_paper_trades.csv`, {{ headers, cache: "no-store" }});
    if (csvRes.ok) {{
      const csvMeta = await csvRes.json();
      let csvText = decodeURIComponent(escape(atob(csvMeta.content.replace(/\\n/g, ""))));
      if (!csvText.endsWith("\\n")) csvText += "\\n";
      csvText += `${{timeStr}},${{stockLabel}},${{side}},${{fullStatus.replace(/,/g, ';')}},${{exitFill.toFixed(2)}},${{realized.toFixed(2)}}\\n`;
      await fetch(`https://api.github.com/repos/${{GH_OWNER}}/${{GH_REPO}}/contents/pro_paper_trades.csv`, {{
        method: "PUT",
        headers,
        body: JSON.stringify({{
          message: `Log ${{stockLabel}} ${{shortTag}}`,
          content: btoa(unescape(encodeURIComponent(csvText))),
          sha: csvMeta.sha
        }})
      }});
    }}
    showToast(`☁️ ${{stockLabel}} ${{shortTag}} Synced to GitHub!`);
  }} catch (e) {{}}
}}

function bookPartialNSE(ticker, stage, exitPx, frac) {{
  const pos = rtState.positions[ticker];
  if (!pos) return;
  const exitFill = pos.side === "BUY" ? exitPx * 0.9998 : exitPx * 1.0002;
  const bQty = Math.max(1, Math.floor(pos.qty * frac));
  const fee = (exitFill * bQty) * EFF_FEE;
  const rawPnl = pos.side === "BUY" ? (exitFill - pos.entry) * bQty : (pos.entry - exitFill) * bQty;
  const realized = rawPnl - fee;

  rtState.capital += realized;
  rtState.daily_pnl += realized;
  rtState.total_fees += fee;
  rtState.wins += 1;
  rtState.total_trades += 1;

  pos.qty = Math.max(1, pos.qty - bQty);
  pos.margin *= (1 - frac);
  pos.sl = pos.side === "BUY" ? Math.max(pos.sl, pos.entry * 1.001) : Math.min(pos.sl, pos.entry * 0.999);
  if (stage === 1) pos.tp1_done = true;
  if (stage === 2) pos.tp2_done = true;

  const d = new Date();
  const timeStr = d.toLocaleDateString('en-GB', {{day:'2-digit', month:'short', year:'numeric', timeZone:'Asia/Kolkata'}}) + " " + d.toLocaleTimeString('en-GB', {{hour12:false, timeZone:'Asia/Kolkata'}});
  const shortTag = `TP${{stage}} HIT`;
  const fullStatus = `${{shortTag}} | Open:${{pos.opened_time || timeStr}} | Amt:₹${{pos.margin.toFixed(0)}} | Entry:₹${{pos.entry.toFixed(2)}}`;

  rtState.ledger.unshift({{ time: timeStr, stock: pos.label, action: pos.side, short_status: shortTag, full_status: fullStatus, price: exitFill, pnl: realized }});
  saveRT();
  renderLedger();
  pushSyncToGitHub(ticker, pos.label, pos.side, shortTag, fullStatus, exitFill, fee, realized, timeStr, true);
}}

function closeNSEPosition(ticker, shortTag, exitPx) {{
  const pos = rtState.positions[ticker];
  if (!pos || pos.closing) return;
  pos.closing = true;

  const exitFill = pos.side === "BUY" ? exitPx * 0.9998 : exitPx * 1.0002;
  const fee = (exitFill * pos.qty) * EFF_FEE;
  const rawPnl = pos.side === "BUY" ? (exitFill - pos.entry) * pos.qty : (pos.entry - exitFill) * pos.qty;
  const realized = rawPnl - fee;

  rtState.capital += realized;
  rtState.daily_pnl += realized;
  rtState.total_fees += fee;
  rtState.total_trades += 1;
  if (realized > 0) rtState.wins += 1;

  const d = new Date();
  const timeStr = d.toLocaleDateString('en-GB', {{day:'2-digit', month:'short', year:'numeric', timeZone:'Asia/Kolkata'}}) + " " + d.toLocaleTimeString('en-GB', {{hour12:false, timeZone:'Asia/Kolkata'}});
  const fullStatus = `${{shortTag}} | Open:${{pos.opened_time || timeStr}} | Amt:₹${{pos.margin.toFixed(0)}} | Entry:₹${{pos.entry.toFixed(2)}}`;

  rtState.ledger.unshift({{ time: timeStr, stock: pos.label, action: pos.side, short_status: shortTag, full_status: fullStatus, price: exitFill, pnl: realized }});
  delete rtState.positions[ticker];
  saveRT();
  renderLedger();
  renderDashboard();
  pushSyncToGitHub(ticker, pos.label, pos.side, shortTag, fullStatus, exitFill, fee, realized, timeStr, false);
}}

function renderScanner() {{
  document.getElementById("scanner-grid").innerHTML = BOOT.cards.map(c => {{
    const p = livePrices[c.ticker] || c.price;
    const bCol = c.bias === "BULL" ? "#00ff9d" : "#ff4d6d";
    const c1 = c.t1h === "BULL" ? "bull-p" : "bear-p";
    const c15 = c.t15m === "BULL" ? "bull-p" : "bear-p";
    const tvSym = c.ticker === "^NSEI" ? "INDEX:NIFTY" : "NSE:" + c.label;
    return `
      <div class="card" onclick="switchChart('${{tvSym}}', '${{c.label}}')">
        <div class="row"><b>${{c.label}}</b><span style="color:${{bCol}};font-size:9px;font-weight:900">${{c.bias}}</span></div>
        <div class="price" id="px-${{c.label}}">₹${{p.toLocaleString('en-IN', {{minimumFractionDigits:2, maximumFractionDigits:2}})}}</div>
        <div style="margin:4px 0"><span class="mtf-pill ${{c1}}">1H:${{c.t1h}}</span><span class="mtf-pill ${{c15}}">15m:${{c.t15m}}</span></div>
        <div class="meta">RSI: ${{c.rsi}} | ADX: ${{c.adx}}</div>
        <div class="badge">${{c.status}}</div>
      </div>`;
  }}).join("");
}}

function renderDashboard() {{
  let usedMargin = 0;
  let unrTotal = 0;
  let liveExitFees = 0;
  const posKeys = Object.keys(rtState.positions || {{}});
  const activeGrid = document.getElementById("active-grid");

  if (posKeys.length === 0) {{
    activeGrid.innerHTML = '<div class="card" style="grid-column:1/-1;text-align:center;color:#94a3b8;font-size:10px;cursor:default">Scanning NIFTY 50, RELIANCE, HDFCBANK, ICICIBANK, TCS (0/3 Slots Open)...</div>';
  }} else {{
    let cardsHtml = "";
    for (const k of posKeys) {{
      const p = rtState.positions[k];
      if (!p) continue;
      const curPx = livePrices[k] || p.entry;
      const roe = ((p.side === "BUY" ? (curPx - p.entry) : (p.entry - curPx)) / p.entry) * 100 * 5.0;

      if (roe >= 5.0 && !p.tp1_done) {{ bookPartialNSE(k, 1, curPx, 0.40); continue; }}
      if (roe >= 10.0 && !p.tp2_done) {{ bookPartialNSE(k, 2, curPx, 0.50); continue; }}
      if (p.side === "BUY" && curPx <= p.sl) {{ closeNSEPosition(k, "SL HIT", curPx); continue; }}
      if (p.side === "BUY" && curPx >= p.tp) {{ closeNSEPosition(k, "TP3 FINAL HIT", curPx); continue; }}
      if (p.side === "SELL" && curPx >= p.sl) {{ closeNSEPosition(k, "SL HIT", curPx); continue; }}
      if (p.side === "SELL" && curPx <= p.tp) {{ closeNSEPosition(k, "TP3 FINAL HIT", curPx); continue; }}

      usedMargin += p.margin;
      const estFee = (curPx * p.qty) * EFF_FEE;
      liveExitFees += estFee;
      const netPnl = ((p.side === "BUY" ? (curPx - p.entry) : (p.entry - curPx)) * p.qty) - estFee;
      unrTotal += netPnl;
      const sCol = p.side === "BUY" ? "#00ff9d" : "#f59e0b";
      const pCol = netPnl >= 0 ? "#00ff9d" : "#ff4d6d";
      const tvSym = k === "^NSEI" ? "INDEX:NIFTY" : "NSE:" + p.label;

      cardsHtml += `
        <div class="card" style="border-color:${{sCol}}" onclick="switchChart('${{tvSym}}', '${{p.label}}')">
          <div class="row"><b>${{p.label}}</b><span style="color:${{sCol}};font-size:9.5px;font-weight:800">${{p.side}} (${{p.qty}} Qty)</span></div>
          <div class="price" style="color:${{pCol}}">${{netPnl >= 0 ? '+' : ''}}${{netPnl.toFixed(2)}} ₹ (${{roe >= 0 ? '+' : ''}}${{roe.toFixed(1)}}%)</div>
          <div class="meta">LTP: <b>₹${{curPx.toLocaleString('en-IN', {{minimumFractionDigits:2}})}}</b> | Entry: ₹${{p.entry.toLocaleString('en-IN')}}</div>
          <div class="meta" style="color:#38bdf8">SL: ₹${{p.sl.toFixed(2)}} | TP3: ₹${{p.tp.toFixed(2)}}</div>
          <div class="meta" style="color:#cbd5e1">Open: ${{p.opened_time || 'Today IST'}}</div>
          <button class="close-btn" onclick="event.stopPropagation(); closeNSEPosition('${{k}}', 'MANUAL EXIT', ${{curPx}});">BOOK / CLOSE NOW</button>
        </div>`;
    }}
    activeGrid.innerHTML = cardsHtml;
  }}

  const totalEq = rtState.capital + unrTotal;
  const liveDailyPnl = rtState.daily_pnl + unrTotal;
  const liveTotalFees = rtState.total_fees + liveExitFees;
  const wr = rtState.total_trades > 0 ? (rtState.wins / rtState.total_trades) * 100 : 0;

  document.getElementById("total-eq").innerText = "₹" + totalEq.toLocaleString('en-IN', {{minimumFractionDigits:2, maximumFractionDigits:2}});
  const unrEl = document.getElementById("unr-pnl");
  unrEl.innerText = (unrTotal >= 0 ? "+" : "") + unrTotal.toFixed(2) + " ₹";
  unrEl.style.color = unrTotal >= 0 ? "#00ff9d" : "#ff4d6d";

  document.getElementById("used-margin").innerText = "₹" + usedMargin.toLocaleString('en-IN', {{maximumFractionDigits:2}});
  document.getElementById("free-wallet").innerText = "₹" + Math.max(rtState.capital - usedMargin, 0).toLocaleString('en-IN', {{maximumFractionDigits:2}});
  document.getElementById("slot-count").innerText = `${{Object.keys(rtState.positions).length}}/3`;

  const dpEl = document.getElementById("daily-pnl");
  dpEl.innerText = (liveDailyPnl >= 0 ? "+" : "") + liveDailyPnl.toFixed(2) + " ₹";
  dpEl.style.color = liveDailyPnl >= 0 ? "#00ff9d" : "#ff4d6d";
  document.getElementById("total-fees").innerText = liveTotalFees.toFixed(2);
  document.getElementById("trade-count").innerText = rtState.total_trades;
  document.getElementById("wr-pf").innerText = `${{wr.toFixed(0)}}% / ${{BOOT.pf_str}}`;
}}

const YF_MAP = {{
  "%5ENSEI": "^NSEI",
  "RELIANCE.NS": "RELIANCE.NS",
  "HDFCBANK.NS": "HDFCBANK.NS",
  "ICICIBANK.NS": "ICICIBANK.NS",
  "TCS.NS": "TCS.NS",
  "INFY.NS": "INFY.NS"
}};

async function pollLiveNSETicks() {{
  tickCounter++;
  document.getElementById("tick-badge").innerText = `Live Stream • Tick #${{tickCounter}}`;
  if (!BOOT.market_open) return;

  for (const [encSym, rawSym] of Object.entries(YF_MAP)) {{
    try {{
      const res = await fetch(`https://query1.finance.yahoo.com/v8/finance/chart/${{encSym}}?interval=1m&range=1d`, {{cache: "no-store"}});
      if (res.ok) {{
        const json = await res.json();
        const meta = json?.chart?.result?.[0]?.meta;
        if (meta && meta.regularMarketPrice) {{
          const newPx = parseFloat(meta.regularMarketPrice);
          const oldPx = livePrices[rawSym] || newPx;
          livePrices[rawSym] = newPx;
          const cardObj = BOOT.cards.find(x => x.ticker === rawSym);
          if (cardObj) {{
            const el = document.getElementById("px-" + cardObj.label);
            if (el) {{
              el.innerText = "₹" + newPx.toLocaleString('en-IN', {{minimumFractionDigits:2, maximumFractionDigits:2}});
              el.classList.toggle("flash-up", newPx > oldPx);
              el.classList.toggle("flash-dn", newPx < oldPx);
            }}
          }}
        }}
      }}
    }} catch (e) {{}}
  }}
  renderDashboard();
}}

renderScanner();
renderLedger();
renderDashboard();
setInterval(pollLiveNSETicks, 800);

setInterval(() => {{
  const now = new Date();
  const dStr = now.toLocaleDateString('en-GB', {{day:'2-digit', month:'short', year:'numeric', timeZone:'Asia/Kolkata'}});
  const tStr = now.toLocaleTimeString('en-IN', {{timeZone:'Asia/Kolkata'}});
  document.getElementById("clk").innerHTML = `${{dStr}}<br>${{tStr}} IST`;
}}, 1000);
</script>
</body></html>"""
    with open("index.html", "w") as f:
        f.write(html)
    print("NSE ApexQuant v3.0 Ultimate Pro Updated Successfully!")

if __name__ == "__main__":
    main()
