"""
5DTE Data Pipeline
==================
Fetches and caches from Polygon:
  SPY options chains with ~5 DTE: ATM ± N strikes, calls + puts, 1m OHLCV bars

Unlike 0DTE, the expiration date != trade date. For each trade day we find
the next weekly/monthly expiry ~3-7 calendar days out, then pull that chain.

Data is cached per-day as parquet files. Concurrent fetching for speed.

Usage:
    python fetch_5dte.py                          # fetch everything
    python fetch_5dte.py --start 2024-03-01       # custom start
    python fetch_5dte.py --strikes 10             # ATM ± 10 strikes
    python fetch_5dte.py --dte-min 3 --dte-max 7  # custom DTE window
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
MAX_WORKERS = 10

SCRIPT_DIR = Path(__file__).parent
DATA_DIR = Path(os.environ.get("ZERO_DTE_DATA_DIR", str(SCRIPT_DIR / "data")))
CACHE_UNDERLYING = DATA_DIR / "underlying"
CACHE_5DTE = DATA_DIR / "options_5dte"

for d in [CACHE_UNDERLYING, CACHE_5DTE]:
    d.mkdir(parents=True, exist_ok=True)


def polygon_get(url: str, params: dict) -> dict:
    """Make a Polygon API request with retries."""
    params["apiKey"] = POLYGON_KEY
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=30)
            if r.status_code == 429:
                continue
            if r.status_code == 403:
                return {"_error": "forbidden"}
            return r.json()
        except Exception as e:
            if attempt < 2:
                tm.sleep(1)
    return {}


# ─── Underlying ───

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


def get_strikes(atm_price: float, n_strikes: int = 10, step: float = 1.0) -> list[float]:
    """Generate strike prices around ATM."""
    atm = round(atm_price)
    return [atm + i * step for i in range(-n_strikes, n_strikes + 1)]


def fetch_option_bars_batch(tickers: list[str], d: date) -> dict[str, pd.DataFrame]:
    """Fetch 1m bars for multiple option contracts on a given trade day."""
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


# ─── Expiration discovery ───

# SPY options expiry days: Mon(0), Wed(2), Fri(4) weeklies since ~2022.
# We compute algorithmically instead of using the contracts API
# (which only returns currently active contracts, not historical ones).
SPY_EXPIRY_WEEKDAYS = {0, 2, 4}  # Monday, Wednesday, Friday


def find_5dte_expiry(trade_date: date, dte_min: int = 3, dte_max: int = 7) -> date | None:
    """Find the nearest SPY options expiry between dte_min and dte_max calendar days out.

    SPY has Mon/Wed/Fri weeklies, so there's almost always one in the window.
    Computes expiry dates algorithmically instead of API lookup (which fails
    for historical/expired contracts).
    """
    earliest = trade_date + timedelta(days=dte_min)
    latest = trade_date + timedelta(days=dte_max)

    # Scan each day in the window for a valid expiry day
    d = earliest
    while d <= latest:
        if d.weekday() in SPY_EXPIRY_WEEKDAYS:
            return d
        d += timedelta(days=1)

    # Fallback: widen to dte_min-1 through dte_max+2
    d = trade_date + timedelta(days=max(1, dte_min - 1))
    end = trade_date + timedelta(days=dte_max + 2)
    while d <= end:
        if d.weekday() in SPY_EXPIRY_WEEKDAYS:
            return d
        d += timedelta(days=1)

    return None


# Cache expiry lookups to avoid redundant API calls
_expiry_cache: dict[date, date | None] = {}


def get_5dte_expiry_cached(trade_date: date, dte_min: int = 3, dte_max: int = 7) -> date | None:
    """Cached version of find_5dte_expiry."""
    if trade_date not in _expiry_cache:
        _expiry_cache[trade_date] = find_5dte_expiry(trade_date, dte_min, dte_max)
    return _expiry_cache[trade_date]


# ─── Day-level chain fetch ───

def fetch_5dte_chain_day(
    trade_date: date,
    n_strikes: int = 10,
    dte_min: int = 3,
    dte_max: int = 7,
) -> bool:
    """Fetch 5DTE chain for one trade day. Returns True if data was fetched/cached."""
    cache = CACHE_5DTE / f"chain_{trade_date.isoformat()}.parquet"
    if cache.exists():
        return True

    # Find expiry
    exp = get_5dte_expiry_cached(trade_date, dte_min, dte_max)
    if exp is None:
        print(f"    [skip] {trade_date}: no expiry found in {dte_min}-{dte_max} DTE window")
        return False

    dte = (exp - trade_date).days

    # Get underlying to determine ATM
    und = fetch_1m_bars("SPY", trade_date, CACHE_UNDERLYING)
    if len(und) < 10:
        return False

    # ATM = price at 9:31 (first completed bar)
    atm = und.iloc[min(1, len(und) - 1)]["c"]
    strikes = get_strikes(atm, n_strikes=n_strikes)

    # Build all option tickers for this expiry
    tickers = []
    ticker_meta = {}
    for strike in strikes:
        for cp in ["C", "P"]:
            t = build_option_ticker(exp, strike, cp)
            tickers.append(t)
            ticker_meta[t] = (strike, cp)

    # Fetch all bars for trade_date (not expiry date)
    bars_dict = fetch_option_bars_batch(tickers, trade_date)

    if not bars_dict:
        print(f"    [skip] {trade_date}: no option bars returned (exp={exp}, dte={dte})")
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
    chain.to_parquet(cache)

    # Save metadata
    meta = {
        "trade_date": trade_date.isoformat(),
        "expiry_date": exp.isoformat(),
        "dte": dte,
        "atm": float(atm),
        "n_contracts": len(bars_dict),
        "n_strikes": len(strikes),
        "strikes": [float(s) for s in strikes],
    }
    meta_path = CACHE_5DTE / f"chain_{trade_date.isoformat()}_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f)

    return True


# ─── Trading days ───

def get_trading_days(start: date, end: date) -> list[date]:
    """Get trading days from Polygon daily bars."""
    data = polygon_get(
        f"{BASE}/v2/aggs/ticker/SPY/range/1/day/{start.isoformat()}/{end.isoformat()}",
        {"adjusted": "true", "sort": "asc", "limit": 5000},
    )
    return [
        datetime.fromtimestamp(r["t"] / 1000, tz=ET).date()
        for r in data.get("results", [])
    ]


# ─── Main ───

def main():
    parser = argparse.ArgumentParser(description="Fetch 5DTE SPY options data from Polygon")
    parser.add_argument("--start", default="2024-03-01")
    parser.add_argument("--end", default="2026-03-12")
    parser.add_argument("--strikes", type=int, default=10, help="Strikes each side of ATM")
    parser.add_argument("--dte-min", type=int, default=3, help="Min DTE (calendar days)")
    parser.add_argument("--dte-max", type=int, default=7, help="Max DTE (calendar days)")
    args = parser.parse_args()

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)

    print("=" * 60)
    print(f"  5DTE Data Pipeline")
    print(f"  {start} to {end} | Strikes: ATM ± {args.strikes}")
    print(f"  DTE window: {args.dte_min}-{args.dte_max} calendar days")
    print("=" * 60)

    days = get_trading_days(start, end)
    print(f"\n  {len(days)} trading days")

    # Ensure underlying is cached (reuse existing 0DTE underlying cache)
    print(f"\n  Phase 1: Checking SPY underlying...")
    t0 = tm.time()
    cached_u = 0
    fetched_u = 0
    for i, d in enumerate(days):
        spy_cache = CACHE_UNDERLYING / f"SPY_{d.isoformat()}.parquet"
        if spy_cache.exists():
            cached_u += 1
        else:
            fetch_1m_bars("SPY", d, CACHE_UNDERLYING)
            fetched_u += 1
        if (i + 1) % 50 == 0 or i == len(days) - 1:
            print(f"    {i+1}/{len(days)} | fetched={fetched_u} cached={cached_u} | {tm.time()-t0:.0f}s")

    # Phase 2: 5DTE chains
    n_contracts = (args.strikes * 2 + 1) * 2
    print(f"\n  Phase 2: Fetching 5DTE chains ({n_contracts} contracts/day)...")
    print(f"    Est. total requests: {len(days) * n_contracts:,}")

    t1 = tm.time()
    cached_o = 0
    fetched_o = 0
    failed_o = 0

    for i, d in enumerate(days):
        cache = CACHE_5DTE / f"chain_{d.isoformat()}.parquet"
        if cache.exists():
            cached_o += 1
            continue

        ok = fetch_5dte_chain_day(d, n_strikes=args.strikes,
                                   dte_min=args.dte_min, dte_max=args.dte_max)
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
    print(f"  Data in: {CACHE_5DTE}")


if __name__ == "__main__":
    main()
