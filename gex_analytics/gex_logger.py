# gex_logger.py
# Logs GEX metrics (net_gex, gex_sentiment, gex_ratio) every N minutes for tickers in .env.
#   - Picks same-day + next expiration if available
#   - Appends 1 row per (ticker, expiration) to CSV at LOG_DIR/gex_log.csv
#   - Also writes full per-strike Parquet snapshots you can replay later

import os, sys, time, math, datetime as dt
import pandas as pd
import numpy as np
from dotenv import load_dotenv

from datetime import datetime, timedelta, time as dtime
try:
    from zoneinfo import ZoneInfo  # py>=3.9
except Exception:
    from pytz import timezone as ZoneInfo  # fallback if needed

# ---- import helpers from your dashboard file ----
from gex_dashboard import (
    load_env, auth_headers, get_quote, get_expirations, next_two_expirations,
    get_chain, compute_gex, compute_gex_metrics,
    enrich_snapshot, parquet_path
)

CSV_NAME = "gex_log.csv"

def parse_tickers_from_env() -> list[str]:
    tickers = os.getenv("TICKERS", "SPY,QQQ").strip()
    return [t.strip().upper() for t in tickers.split(",") if t.strip()]

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def now_iso() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")

def log_once(base: str, token: str, tickers: list[str], out_dir: str):
    rows = []
    today = dt.date.today()

    for symbol in tickers:
        try:
            q = get_quote(base, token, symbol)
            spot = float(q.get("last") or q.get("bid") or q.get("close") or 0.0)
            if not spot or math.isnan(spot):
                print(f"[warn] No spot for {symbol}")
                continue

            exps = get_expirations(base, token, symbol)
            targets = next_two_expirations(exps, today)
            if not targets:
                print(f"[warn] No expirations for {symbol}")
                continue

            for exp in targets:
                df_full = get_chain(base, token, symbol, exp)
                if df_full.empty:
                    continue
                df_full = compute_gex(df_full)

                # --- save per-strike snapshot parquet ---
                date_str = dt.datetime.now().strftime("%Y-%m-%d")
                out_root = os.getenv("LOG_DIR", os.path.join(os.getcwd(), "out"))
                snap = enrich_snapshot(df_full, symbol, exp, spot)
                snap_path = parquet_path(out_root, date_str, symbol, exp, snap["snapshot_ts"].iloc[0])
                os.makedirs(os.path.dirname(snap_path), exist_ok=True)
                snap.to_parquet(snap_path, index=False, engine="pyarrow", compression="zstd")

                # --- compute aggregates for the CSV log ---
                metrics = compute_gex_metrics(df_full, spot, exp)
                rows.append({
                    "timestamp": snap["snapshot_ts"].iloc[0],
                    "symbol": symbol,
                    **metrics,  # spot, expiration, call_gex, put_gex, net_gex, gex_ratio, gex_sentiment
                })

        except Exception as e:
            print(f"[err] {symbol}: {e}")

    if not rows:
        print("[info] Nothing to log this tick.")
        return

    ensure_dir(out_dir)
    csv_path = os.path.join(out_dir, CSV_NAME)
    df = pd.DataFrame(rows)

    if not os.path.exists(csv_path):
        df.to_csv(csv_path, index=False)
    else:
        df.to_csv(csv_path, mode="a", header=False, index=False)

    print(f"[logged {len(rows)} rows] {csv_path} @ {rows[0]['timestamp']}")

# ---- Scheduling utilities (anchored to ET slots) ----

def get_tz():
    tzname = os.getenv("TZ", "America/New_York")
    return ZoneInfo(tzname)

def parse_hhmm(s: str) -> dtime:
    hh, mm = s.strip().split(":")
    return dtime(int(hh), int(mm))

def todays_slots_et(tz, interval_min: int, start_hhmm: str, end_hhmm: str) -> list[datetime]:
    """Return a list of datetimes for today in tz: start at HH:MM, step by interval_min, end at HH:MM inclusive."""
    now = datetime.now(tz)
    start_t = parse_hhmm(start_hhmm)
    end_t   = parse_hhmm(end_hhmm)
    day = now.date()
    if hasattr(tz, 'localize'):  # pytz fallback
        cur = tz.localize(datetime.combine(day, start_t))
        end = tz.localize(datetime.combine(day, end_t))
    else:
        cur = datetime.combine(day, start_t, tzinfo=tz)
        end = datetime.combine(day, end_t, tzinfo=tz)

    slots = []
    while cur <= end:
        slots.append(cur)
        cur += timedelta(minutes=interval_min)
    return slots

def next_trading_day(dt_in_tz: datetime) -> datetime:
    """Simple weekday roll (Mon–Fri)."""
    d = dt_in_tz
    while d.weekday() >= 5:  # 5=Sat, 6=Sun
        d += timedelta(days=1)
    return d

def sleep_until(ts: datetime):
    now = datetime.now(ts.tzinfo)
    secs = (ts - now).total_seconds()
    if secs > 0:
        time.sleep(secs)

def run_daily_loop(base, token, tickers, out_dir, interval_min, start_hhmm, end_hhmm):
    tz = get_tz()
    while True:
        now = datetime.now(tz)
        slots = todays_slots_et(tz, interval_min, start_hhmm, end_hhmm)

        # if all slots are in the past, sleep until next day ~1 minute before first slot
        if slots and now > slots[-1]:
            nxt = next_trading_day(now + timedelta(days=1))
            if hasattr(tz, 'localize'):
                first_next = tz.localize(datetime.combine(nxt.date(), parse_hhmm(start_hhmm)))
            else:
                first_next = datetime.combine(nxt.date(), parse_hhmm(start_hhmm), tzinfo=tz)
            sleep_until(first_next - timedelta(minutes=1))
            continue

        # run remaining slots today
        for ts in slots:
            if ts <= now:
                continue
            sleep_until(ts)
            log_once(base, token, tickers, out_dir)

        # then loop will roll to next day

def main():
    load_dotenv()
    base, token = load_env()

    out_dir = os.getenv("LOG_DIR", os.path.join(os.getcwd(), "out"))
    interval_min = int(os.getenv("INTERVAL_MIN", "30"))
    start_hhmm = os.getenv("ANCHOR_START_ET", "09:05")
    end_hhmm = os.getenv("ANCHOR_END_ET", "15:55")
    tickers = parse_tickers_from_env()

    print(f"TICKERS={tickers}")
    print(f"LOG_DIR={out_dir}  TZ={os.getenv('TZ','America/New_York')}")
    print(f"SCHEDULE: every {interval_min}m from {start_hhmm} to {end_hhmm} ET")

    run_daily_loop(base, token, tickers, out_dir, interval_min, start_hhmm, end_hhmm)

if __name__ == "__main__":
    main()
