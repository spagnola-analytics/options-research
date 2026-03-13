"""
0DTE Data Pipeline
==================
Fetches and caches from Polygon:
1. SPY underlying 1m bars (2024-03 to 2026-02)
2. SPY 0DTE options chains: ATM ± N strikes, calls + puts, 1m OHLCV bars
3. VIX proxy (UVXY) 1m bars for intraday vol

Data is cached per-day as parquet files. Concurrent fetching for speed.

Usage:
    python fetch_data.py                          # fetch everything
    python fetch_data.py --underlying-only        # just SPY + UVXY
    python fetch_data.py --start 2025-01-01       # custom date range
    python fetch_data.py --strikes 10             # ATM ± 10 strikes
"""
from __future__ import annotations
import os, sys, json, argparse
import time as tm
from datetime import datetime, date, timedelta, time
from zoneinfo import ZoneInfo
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests

# ─── Config ───
POLYGON_KEY = os.environ.get("POLYGON_API_KEY", "YOUR_POLYGON_API_KEY")
BASE = "https://api.polygon.io"
ET = ZoneInfo("US/Eastern")
MAX_WORKERS = 5  # concurrent requests

SCRIPT_DIR = Path(__file__).parent
DATA_DIR = Path(os.environ.get("ZERO_DTE_DATA_DIR", str(SCRIPT_DIR / "data")))
CACHE_UNDERLYING = DATA_DIR / "underlying"
CACHE_OPTIONS = DATA_DIR / "options"
CACHE_VIX = DATA_DIR / "vix_proxy"

for d in [CACHE_UNDERLYING, CACHE_OPTIONS, CACHE_VIX]:
    d.mkdir(parents=True, exist_ok=True)


def polygon_get(url: str, params: dict) -> dict:
    """Make a Polygon API request with retries."""
    params["apiKey"] = POLYGON_KEY
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=30)
            if r.status_code == 429:
                tm.sleep(12)
                continue
            if r.status_code == 403:
                return {"_error": "forbidden"}
            return r.json()
        except Exception as e:
            if attempt < 2:
                tm.sleep(2 ** (attempt + 1))
    return {}


# ─── Underlying + VIX proxy ───

def fetch_1m_bars(ticker: str, d: date, cache_dir: Path) -> pd.DataFrame:
    """Fetch 1m bars for any ticker on a single day, with caching."""
    cache = cache_dir / f"{ticker}_{d.isoformat()}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)

    ds = d.isoformat()
    data = polygon_get(
        f"{BASE}/v2/aggs/ticker/{ticker}/range/1/minute/{ds}/{ds}",
        {"adjusted": "true", "sort": "asc", "limit": 50000},
    )
    results = data.get("results", [])
    if not results:
        return pd.DataFrame()

    df = pd.DataFrame(results)
    df["ts"] = pd.to_datetime(df["t"], unit="ms").dt.tz_localize("UTC").dt.tz_convert(ET)
    df = df.rename(columns={"o": "o", "h": "h", "l": "l", "c": "c", "v": "vol"})
    t = df["ts"].dt.time
    df = df[(t >= time(9, 30)) & (t < time(16, 0))].copy()
    out_cols = ["ts", "o", "h", "l", "c", "vol"]
    if "vw" in df.columns:
        df = df.rename(columns={"vw": "vwap"})
        out_cols.append("vwap")
    if "n" in df.columns:
        df = df.rename(columns={"n": "trades"})
        out_cols.append("trades")
    df = df[[c for c in out_cols if c in df.columns]].reset_index(drop=True)
    df.to_parquet(cache)
    return df


# ─── Options helpers ───

def build_option_ticker(exp_date: date, strike: float, cp: str) -> str:
    """Build Polygon SPY options ticker: O:SPY{YYMMDD}{C/P}{STRIKE*1000:08d}"""
    return f"O:SPY{exp_date:%y%m%d}{cp.upper()}{int(round(strike * 1000)):08d}"


def get_0dte_strikes(atm_price: float, n_strikes: int = 10, step: float = 1.0) -> list[float]:
    """Generate strike prices around ATM. SPY has $1 increments near ATM."""
    atm = round(atm_price)
    return [atm + i * step for i in range(-n_strikes, n_strikes + 1)]


def fetch_option_bars_batch(tickers: list[str], d: date) -> dict[str, pd.DataFrame]:
    """Fetch 1m bars for multiple option contracts concurrently."""
    ds = d.isoformat()
    results = {}

    def _fetch_one(ticker):
        data = polygon_get(
            f"{BASE}/v2/aggs/ticker/{ticker}/range/1/minute/{ds}/{ds}",
            {"adjusted": "true", "sort": "asc", "limit": 50000},
        )
        rows = data.get("results", [])
        if not rows:
            return ticker, pd.DataFrame()
        df = pd.DataFrame(rows)
        df["ts"] = pd.to_datetime(df["t"], unit="ms").dt.tz_localize("UTC").dt.tz_convert(ET)
        df = df.rename(columns={"o": "o", "h": "h", "l": "l", "c": "c", "v": "vol"})
        if "vw" in df.columns:
            df = df.rename(columns={"vw": "vwap"})
        if "n" in df.columns:
            df = df.rename(columns={"n": "trades"})
        t = df["ts"].dt.time
        df = df[(t >= time(9, 30)) & (t < time(16, 0))].copy()
        keep = [c for c in ["ts", "o", "h", "l", "c", "vol", "vwap", "trades"] if c in df.columns]
        return ticker, df[keep].reset_index(drop=True)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {ex.submit(_fetch_one, t): t for t in tickers}
        for f in as_completed(futures):
            ticker, df = f.result()
            if len(df) > 0:
                results[ticker] = df

    return results


# ─── Day-level chain fetch ───

def fetch_0dte_chain_day(d: date, n_strikes: int = 10) -> bool:
    """Fetch full 0DTE chain for one day. Returns True if data was fetched/cached."""
    cache = CACHE_OPTIONS / f"chain_{d.isoformat()}.parquet"
    if cache.exists():
        return True

    # Get underlying to determine ATM
    und = fetch_1m_bars("SPY", d, CACHE_UNDERLYING)
    if len(und) < 10:
        return False

    # ATM = price at 9:31 (first completed bar)
    atm = und.iloc[min(1, len(und) - 1)]["c"]
    strikes = get_0dte_strikes(atm, n_strikes=n_strikes)

    # Build all option tickers
    tickers = []
    ticker_meta = {}  # ticker -> (strike, cp)
    for strike in strikes:
        for cp in ["C", "P"]:
            t = build_option_ticker(d, strike, cp)
            tickers.append(t)
            ticker_meta[t] = (strike, cp)

    # Fetch all concurrently
    bars_dict = fetch_option_bars_batch(tickers, d)

    if not bars_dict:
        return False

    # Combine into single DataFrame
    all_frames = []
    for ticker, df in bars_dict.items():
        strike, cp = ticker_meta[ticker]
        df = df.copy()
        df["strike"] = strike
        df["cp"] = cp
        df["option_ticker"] = ticker
        all_frames.append(df)

    chain = pd.concat(all_frames, ignore_index=True)

    # Save with metadata
    chain.attrs["atm"] = atm
    chain.attrs["date"] = d.isoformat()
    chain.to_parquet(cache)

    # Also save meta
    meta = {
        "date": d.isoformat(),
        "atm": float(atm),
        "n_contracts": len(bars_dict),
        "n_strikes": len(strikes),
        "strikes": [float(s) for s in strikes],
    }
    meta_path = CACHE_OPTIONS / f"chain_{d.isoformat()}_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f)

    return True


# ─── Trading days ───

def get_trading_days(start: date, end: date) -> list[date]:
    """Get trading days from Polygon daily bars."""
    all_days = []
    # Fetch in chunks (Polygon daily limit is 50000)
    data = polygon_get(
        f"{BASE}/v2/aggs/ticker/SPY/range/1/day/{start.isoformat()}/{end.isoformat()}",
        {"adjusted": "true", "sort": "asc", "limit": 5000},
    )
    for r in data.get("results", []):
        dt = datetime.fromtimestamp(r["t"] / 1000, tz=ET).date()
        all_days.append(dt)
    return all_days


# ─── Main ───

def main():
    parser = argparse.ArgumentParser(description="Fetch 0DTE options data from Polygon")
    parser.add_argument("--start", default="2024-03-01")
    parser.add_argument("--end", default="2026-02-14")
    parser.add_argument("--strikes", type=int, default=10, help="Strikes each side of ATM")
    parser.add_argument("--underlying-only", action="store_true")
    args = parser.parse_args()

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)

    print("=" * 60)
    print(f"  0DTE Data Pipeline")
    print(f"  {start} to {end} | Strikes: ATM ± {args.strikes}")
    print("=" * 60)

    days = get_trading_days(start, end)
    print(f"\n  {len(days)} trading days")

    # Phase 1: Underlying + VIX proxy (fast, ~2 req/day)
    print(f"\n  Phase 1: Fetching SPY + UVXY underlying...")
    t0 = tm.time()
    cached_u = 0
    fetched_u = 0
    for i, d in enumerate(days):
        spy_cache = CACHE_UNDERLYING / f"SPY_{d.isoformat()}.parquet"
        uvxy_cache = CACHE_VIX / f"UVXY_{d.isoformat()}.parquet"

        if spy_cache.exists():
            cached_u += 1
        else:
            fetch_1m_bars("SPY", d, CACHE_UNDERLYING)
            fetched_u += 1

        if not uvxy_cache.exists():
            fetch_1m_bars("UVXY", d, CACHE_VIX)

        if (i + 1) % 50 == 0 or i == len(days) - 1:
            print(f"    {i+1}/{len(days)} | fetched={fetched_u} cached={cached_u} | {tm.time()-t0:.0f}s")

    if args.underlying_only:
        print("  Done (underlying only).")
        return

    # Phase 2: Options chains (heavier, ~42 req/day with 10 strikes)
    n_contracts = (args.strikes * 2 + 1) * 2
    print(f"\n  Phase 2: Fetching 0DTE chains ({n_contracts} contracts/day)...")
    print(f"    Est. total requests: {len(days) * n_contracts:,}")

    t1 = tm.time()
    cached_o = 0
    fetched_o = 0
    failed_o = 0

    for i, d in enumerate(days):
        cache = CACHE_OPTIONS / f"chain_{d.isoformat()}.parquet"
        if cache.exists():
            cached_o += 1
            continue

        ok = fetch_0dte_chain_day(d, n_strikes=args.strikes)
        if ok:
            fetched_o += 1
        else:
            failed_o += 1

        if (i + 1) % 10 == 0 or i == len(days) - 1:
            elapsed = tm.time() - t1
            rate = fetched_o / elapsed * 3600 if elapsed > 0 and fetched_o > 0 else 0
            remaining = len(days) - i - 1 - cached_o
            eta = remaining / (fetched_o / elapsed) if fetched_o > 0 and elapsed > 0 else 0
            print(f"    {i+1}/{len(days)} | fetched={fetched_o} cached={cached_o} failed={failed_o} | "
                  f"{elapsed:.0f}s | ~{eta/60:.0f}m remaining")

    print(f"\n  Done! Fetched: {fetched_o} | Cached: {cached_o} | Failed: {failed_o}")
    print(f"  Total time: {tm.time()-t0:.0f}s")
    print(f"  Data in: {DATA_DIR}")


if __name__ == "__main__":
    main()
