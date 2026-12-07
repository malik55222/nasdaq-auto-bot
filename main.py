import json
import os
import time
import requests
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime
import pytz

# ================= SETTINGS =================
SYMBOL = "NQ=F"
N8N_WEBHOOK_URL = "https://spaceoc.app.n8n.cloud/webhook/nasdaq-signal"
UAE_TZ = pytz.timezone("Asia/Dubai")
STATE_FILE = "bot_state.json"

PRICE_OFFSET = 0.0

H1_BREAKOUT_LOOKBACK = 10
M15_TRIGGER_LOOKBACK = 4
VOL_AVG_PERIOD = 20

MIN_H1_VOL_RATIO = 1.3
MIN_M15_VOL_RATIO = 1.2
MIN_BODY_RATIO = 0.45

ATR_SL_MULT = 1.5
ATR_TP1_MULT = 2.0
ATR_TP2_MULT = 3.0

MAX_SIGNALS_PER_DAY = 3
CHECK_INTERVAL_SECONDS = 300
# ============================================


def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return (
                    data.get("last_sent_m15_candle"),
                    int(data.get("daily_signal_count", 0)),
                    data.get("current_tracking_date"),
                )
        except Exception as e:
            print(f"State load warning: {e}")
    return None, 0, None


def save_state(last_candle, signal_count, tracking_date):
    try:
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "last_sent_m15_candle": last_candle,
                    "daily_signal_count": signal_count,
                    "current_tracking_date": tracking_date,
                },
                f,
            )
    except Exception as e:
        print(f"State save warning: {e}")


last_sent_m15_candle, daily_signal_count, current_tracking_date = load_state()


def is_market_open(uae_dt):
    weekday = uae_dt.weekday()
    if weekday in (5, 6):
        return False
    return True


def get_session(uae_dt):
    hm = uae_dt.hour + uae_dt.minute / 60.0
    if 11.0 <= hm < 15.0:
        return "LONDON SESSION"
    elif 17.5 <= hm <= 23.0:
        return "US / NY SESSION"
    return None


def add_indicators(df, breakout_lb):
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["EMA200"] = df["Close"].ewm(span=200, adjust=False).mean()

    hl = df["High"] - df["Low"]
    hc = np.abs(df["High"] - df["Close"].shift())
    lc = np.abs(df["Low"] - df["Close"].shift())
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(14).mean()

    df["VolAvg"] = df["Volume"].rolling(VOL_AVG_PERIOD).mean()
    df["VolRatio"] = df["Volume"] / df["VolAvg"]

    df["PrevHigh"] = df["High"].shift(1).rolling(breakout_lb).max()
    df["PrevLow"] = df["Low"].shift(1).rolling(breakout_lb).min()

    candle_range = (df["High"] - df["Low"]).replace(0, np.nan)
    df["BodyRatio"] = np.abs(df["Close"] - df["Open"]) / candle_range
    return df


def fetch_clean(symbol, period, interval):
    df = yf.download(
        symbol,
        period=period,
        interval=interval,
        progress=False,
        auto_adjust=False,
    )
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def scan_market():
    global last_sent_m15_candle, daily_signal_count, current_tracking_date
    now_uae = datetime.now(UAE_TZ)
    today_str = now_uae.strftime("%Y-%m-%d")

    if current_tracking_date != today_str:
        current_tracking_date = today_str
        daily_signal_count = 0
        save_state(last_sent_m15_candle, daily_signal_count, current_tracking_date)

    if not is_market_open(now_uae):
        print(f"[{now_uae.strftime('%a %H:%M')}] Weekend Market Closed. Sleeping...")
        return

    session = get_session(now_uae)
    if not session:
        print(f"[{now_uae.strftime('%H:%M')}] Off-session. Waiting for London/US session...")
        return

    if daily_signal_count >= MAX_SIGNALS_PER_DAY:
        print(f"[{now_uae.strftime('%H:%M')} | {session}] Daily limit ({MAX_SIGNALS_PER_DAY} signals) reached. Protecting capital.")
        return

    try:
        df_1h = fetch_clean(SYMBOL, "30d", "1h")
        df_15m = fetch_clean(SYMBOL, "7d", "15m")
    except Exception as e:
        print(f"[{now_uae.strftime('%H:%M')}] Data fetch error: {e}")
        return

    if df_1h.empty or df_15m.empty or len(df_1h) < 210 or len(df_15m) < 60:
        print(f"[{now_uae.strftime('%H:%M')}] Data incomplete, retrying next cycle...")
        return

    df_1h = add_indicators(df_1h, H1_BREAKOUT_LOOKBACK)
    df_15m = add_indicators(df_15m, M15_TRIGGER_LOOKBACK)

    h1 = df_1h.iloc[-2]
    m15 = df_15m.iloc[-2]
    m15_id = str(df_15m.index[-2])

    if m15_id == last_sent_m15_candle:
        return

    h1_close = float(h1["Close"])
    h1_ema50 = float(h1["EMA50"])
    h1_ema200 = float(h1["EMA200"])
    h1_atr = float(h1["ATR14"])
    h1_vol = float(h1["VolRatio"])
    h1_prev_high = float(h1["PrevHigh"])
    h1_prev_low = float(h1["PrevLow"])

    m15_close = float(m15["Close"])
    m15_open = float(m15["Open"])
    m15_ema50 = float(m15["EMA50"])
    m15_vol = float(m15["VolRatio"])
    m15_prev_high = float(m15["PrevHigh"])
    m15_prev_low = float(m15["PrevLow"])
    m15_body = float(m15["BodyRatio"]) if not pd.isna(m15["BodyRatio"]) else 0.0

    h1_buy = (
        h1_close > h1_ema200
        and h1_close > h1_ema50
        and h1_ema50 > h1_ema200
        and h1_close > h1_prev_high
        and h1_vol >= MIN_H1_VOL_RATIO
    )
    h1_sell = (
        h1_close < h1_ema200
        and h1_close < h1_ema50
        and h1_ema50 < h1_ema200
        and h1_close < h1_prev_low
        and h1_vol >= MIN_H1_VOL_RATIO
    )

    m15_buy = (
        m15_close > m15_ema50
        and m15_close > m15_open
        and m15_close > m15_prev_high
        and m15_vol >= MIN_M15_VOL_RATIO
        and m15_body >= MIN_BODY_RATIO
    )
    m15_sell = (
        m15_close < m15_ema50
        and m15_close < m15_open
        and m15_close < m15_prev_low
        and m15_vol >= MIN_M15_VOL_RATIO
        and m15_body >= MIN_BODY_RATIO
    )

    signal = None
    adjusted_close = m15_close + PRICE_OFFSET

    if h1_buy and m15_buy:
        signal = "BUY"
        entry = round(adjusted_close, 2)
        sl = round(entry - (h1_atr * ATR_SL_MULT), 2)
        tp1 = round(entry + (h1_atr * ATR_TP1_MULT), 2)
        tp2 = round(entry + (h1_atr * ATR_TP2_MULT), 2)

    elif h1_sell and m15_sell:
        signal = "SELL"
        entry = round(adjusted_close, 2)
        sl = round(entry + (h1_atr * ATR_SL_MULT), 2)
        tp1 = round(entry - (h1_atr * ATR_TP1_MULT), 2)
        tp2 = round(entry - (h1_atr * ATR_TP2_MULT), 2)

    if signal:
        sl_points = round(abs(entry - sl), 2)
        tp1_points = round(abs(tp1 - entry), 2)
        tp2_points = round(abs(tp2 - entry), 2)

        payload = {
            "symbol": "NASDAQ (NQ=F / US100)",
            "session": session,
            "framework": "1H Bias + 15m Trigger",
            "signal": signal,
            "entry": entry,
            "sl": sl,
            "tp1": tp1,
            "tp2": tp2,
            "sl_points": sl_points,
            "tp1_points": tp1_points,
            "tp2_points": tp2_points,
            "price_offset": PRICE_OFFSET,
            "h1_ema50": round(h1_ema50 + PRICE_OFFSET, 2),
            "h1_ema200": round(h1_ema200 + PRICE_OFFSET, 2),
            "h1_atr14": round(h1_atr, 2),
            "h1_vol_ratio": round(h1_vol, 2),
            "m15_vol_ratio": round(m15_vol, 2),
            "m15_body_pct": round(m15_body * 100, 1),
            "daily_trade_no": daily_signal_count + 1,
            "time_uae": now_uae.strftime("%Y-%m-%d %H:%M UAE"),
        }
        try:
            r = requests.post(N8N_WEBHOOK_URL, json=payload, timeout=10)
            if r.status_code == 200:
                last_sent_m15_candle = m15_id
                daily_signal_count += 1
                save_state(last_sent_m15_candle, daily_signal_count, current_tracking_date)
                print(
                    f"✅ AUTO SIGNAL #{daily_signal_count} SENT: {signal} @ {entry} | "
                    f"SL: {sl} (-{sl_points} pts) | TP1: {tp1} | TP2: {tp2}"
                )
            else:
                print(f"⚠️ Webhook returned status {r.status_code}: {r.text}")
        except Exception as e:
            print("Webhook Error:", e)
    else:
        print(
            f"[{now_uae.strftime('%H:%M')} | {session}] Scanning... "
            f"1H_Buy:{h1_buy} 15m_Buy:{m15_buy} | 1H_Sell:{h1_sell} 15m_Sell:{m15_sell}"
        )


if __name__ == "__main__":
    print("🚀 NASDAQ Session-Wise Auto Signal Bot (v2 Pro) Started...", flush=True)
    while True:
        scan_market()
        time.sleep(CHECK_INTERVAL_SECONDS)
