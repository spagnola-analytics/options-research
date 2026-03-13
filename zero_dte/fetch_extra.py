"""
Extended Data Pipeline — Additional Data Sources
=================================================
Supplements the existing fetch_data.py with:

1. OI Snapshots:    Daily open interest + Greeks per strike from Polygon snapshot API
2. SPY Daily Stats: Previous day VWAP, volume, range (from existing 1m cache)
3. Realized Vol:    Intraday realized volatility computed from SPY 1m bars
4. Earnings Dates:  S&P 500 component earnings calendar from Polygon

Usage:
    python fetch_extra.py                       # fetch all new data
    python fetch_extra.py --oi-only             # just OI snapshots
    python fetch_extra.py --compute-only        # just compute derived features (no API)
    python fetch_extra.py --start 2024-06-01    # custom date range
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time as tm
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

# ─── Config ───
POLYGON_KEY = os.environ.get("POLYGON_API_KEY", "YOUR_POLYGON_API_KEY")
BASE = "https://api.polygon.io"
ET = ZoneInfo("US/Eastern")

SCRIPT_DIR = Path(__file__).parent
DATA_DIR = Path(os.environ.get("ZERO_DTE_DATA_DIR", str(SCRIPT_DIR / "data")))
CACHE_UNDERLYING = DATA_DIR / "underlying"
CACHE_OPTIONS = DATA_DIR / "options"
CACHE_OI = DATA_DIR / "oi_snapshots"
CACHE_DAILY = DATA_DIR / "daily_stats"
CACHE_EARNINGS = DATA_DIR / "earnings"

for d in [CACHE_OI, CACHE_DAILY, CACHE_EARNINGS]:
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
        except Exception:
            if attempt < 2:
                tm.sleep(2 ** (attempt + 1))
    return {}


# ═══════════════════════════════════════════════════════════════════════════════
# 1. OI Snapshots — Open Interest + Greeks per strike
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_oi_snapshot(d: date) -> bool:
    """Fetch OI snapshot for SPY 0DTE options on a given date.

    NOTE: Polygon's snapshot endpoint only returns CURRENT data, not historical.
    For historical OI, we'd need to poll daily. For backtesting, we build OI
    from the snapshot data we've already collected going forward.

    For past dates where we don't have snapshots, we fall back to volume-proxy GEX.

    Returns True if data was fetched/cached.
    """
    cache = CACHE_OI / f"oi_{d.isoformat()}.parquet"
    if cache.exists():
        return True

    # Fetch all 0DTE options for this expiration date
    all_contracts = []
    url = f"{BASE}/v3/snapshot/options/SPY"
    params = {
        "expiration_date": d.isoformat(),
        "limit": 250,
    }

    # Paginate through all contracts
    while url:
        data = polygon_get(url, params)
        results = data.get("results", [])
        if not results:
            break

        for c in results:
            details = c.get("details", {})
            greeks = c.get("greeks", {})
            day_data = c.get("day", {})

            all_contracts.append({
                "strike": details.get("strike_price"),
                "cp": "C" if details.get("contract_type") == "call" else "P",
                "ticker": details.get("ticker", ""),
                "open_interest": c.get("open_interest", 0),
                "volume": day_data.get("volume", 0),
                "close": day_data.get("close", 0),
                "vwap": day_data.get("vwap", 0),
                "iv": greeks.get("implied_volatility"),
                "delta": greeks.get("delta"),
                "gamma": greeks.get("gamma"),
                "theta": greeks.get("theta"),
                "vega": greeks.get("vega"),
            })

        # Check for next page
        next_url = data.get("next_url")
        if next_url:
            url = next_url
            params = {}  # params are in the cursor URL
        else:
            break

    if not all_contracts:
        return False

    df = pd.DataFrame(all_contracts)
    df.to_parquet(cache)

    # Save summary meta
    meta = {
        "date": d.isoformat(),
        "n_contracts": len(df),
        "n_with_oi": int((df["open_interest"] > 0).sum()),
        "total_oi": int(df["open_interest"].sum()),
        "total_volume": int(df["volume"].sum()),
        "n_with_greeks": int(df["iv"].notna().sum()),
    }
    meta_path = CACHE_OI / f"oi_{d.isoformat()}_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f)

    return True


def load_oi_snapshot(d: date) -> pd.DataFrame:
    """Load cached OI snapshot for a day."""
    path = CACHE_OI / f"oi_{d.isoformat()}.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


# ═══════════════════════════════════════════════════════════════════════════════
# 2. SPY Daily Stats — Derived from existing 1m cache
# ═══════════════════════════════════════════════════════════════════════════════

def compute_daily_stats(d: date) -> dict | None:
    """Compute daily stats from cached SPY 1m bars.

    Returns dict with: vwap, total_volume, rth_range, open, close,
    realized_vol_5m, realized_vol_30m, volume_profile (by hour).
    """
    cache = CACHE_DAILY / f"daily_{d.isoformat()}.json"
    if cache.exists():
        with open(cache) as f:
            return json.load(f)

    # Load SPY 1m bars
    spy_path = CACHE_UNDERLYING / f"SPY_{d.isoformat()}.parquet"
    if not spy_path.exists():
        return None

    df = pd.read_parquet(spy_path)
    if df.empty:
        return None

    # Basic stats
    rth_open = float(df.iloc[0]["o"])
    rth_close = float(df.iloc[-1]["c"])
    rth_high = float(df["h"].max())
    rth_low = float(df["l"].min())
    total_vol = int(df["vol"].sum())

    # VWAP (volume-weighted average price)
    if "vwap" in df.columns:
        # Use Polygon's per-bar VWAP, weighted by volume
        vwap = float((df["vwap"] * df["vol"]).sum() / max(df["vol"].sum(), 1))
    else:
        # Compute from typical price
        typical = (df["h"] + df["l"] + df["c"]) / 3
        vwap = float((typical * df["vol"]).sum() / max(df["vol"].sum(), 1))

    # Realized volatility (from 5-minute returns)
    df["ret_1m"] = df["c"].pct_change()
    # 5-minute realized vol (annualized)
    rets_5m = df["c"].pct_change(5).dropna()
    rv_5m = float(rets_5m.std() * np.sqrt(252 * 78)) if len(rets_5m) > 5 else 0.0
    # 30-minute realized vol (annualized)
    rets_30m = df["c"].pct_change(30).dropna()
    rv_30m = float(rets_30m.std() * np.sqrt(252 * 13)) if len(rets_30m) > 5 else 0.0

    # Volume profile by hour
    df["hour"] = df["ts"].dt.hour
    vol_by_hour = df.groupby("hour")["vol"].sum()
    volume_profile = {str(h): int(v) for h, v in vol_by_hour.items()}

    # Intraday range as % of price
    range_pct = (rth_high - rth_low) / rth_open * 100

    stats = {
        "date": d.isoformat(),
        "open": rth_open,
        "close": rth_close,
        "high": rth_high,
        "low": rth_low,
        "vwap": round(vwap, 4),
        "total_volume": total_vol,
        "range_pts": round(rth_high - rth_low, 2),
        "range_pct": round(range_pct, 4),
        "realized_vol_5m": round(rv_5m, 6),
        "realized_vol_30m": round(rv_30m, 6),
        "volume_profile": volume_profile,
    }

    with open(cache, "w") as f:
        json.dump(stats, f)

    return stats


def load_daily_stats(d: date) -> dict | None:
    """Load cached daily stats for a day."""
    path = CACHE_DAILY / f"daily_{d.isoformat()}.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Earnings Calendar — S&P 500 component earnings
# ═══════════════════════════════════════════════════════════════════════════════

# Top 20 SPY holdings that move the index most
SPY_TOP_HOLDINGS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "GOOG", "BRK.B",
    "LLY", "AVGO", "JPM", "TSLA", "UNH", "XOM", "V", "MA", "PG",
    "COST", "JNJ", "HD",
]


def fetch_earnings_calendar(start: date, end: date) -> bool:
    """Fetch earnings dates for top SPY components from Polygon.

    Uses the /vX/reference/financials endpoint to find filing dates.
    Caches as a single JSON file for the date range.
    """
    cache = CACHE_EARNINGS / f"earnings_{start.isoformat()}_{end.isoformat()}.json"
    if cache.exists():
        return True

    all_earnings = []

    for ticker in SPY_TOP_HOLDINGS:
        data = polygon_get(
            f"{BASE}/vX/reference/financials",
            {
                "ticker": ticker,
                "timeframe": "quarterly",
                "order": "desc",
                "limit": 10,
                "filing_date.gte": start.isoformat(),
                "filing_date.lte": end.isoformat(),
            },
        )

        for r in data.get("results", []):
            filing_date = r.get("filing_date")
            if filing_date:
                all_earnings.append({
                    "ticker": ticker,
                    "filing_date": filing_date,
                    "period": r.get("fiscal_period"),
                    "fiscal_year": r.get("fiscal_year"),
                })

        tm.sleep(0.5)  # rate limit courtesy

    if not all_earnings:
        return False

    with open(cache, "w") as f:
        json.dump(all_earnings, f, indent=2)

    return True


def load_earnings_near_date(d: date, window_days: int = 2) -> list[str]:
    """Find tickers with earnings within N days of a given date.

    Returns list of ticker strings that have earnings nearby.
    """
    # Search for cached earnings files that cover this date
    for p in CACHE_EARNINGS.glob("earnings_*.json"):
        with open(p) as f:
            earnings = json.load(f)

        nearby = []
        for e in earnings:
            filing = date.fromisoformat(e["filing_date"])
            if abs((filing - d).days) <= window_days:
                nearby.append(e["ticker"])
        if nearby:
            return nearby

    return []


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def get_available_days() -> list[date]:
    """Get all days with underlying data cached."""
    days = []
    for p in sorted(CACHE_UNDERLYING.glob("SPY_*.parquet")):
        d_str = p.stem.replace("SPY_", "")
        try:
            days.append(date.fromisoformat(d_str))
        except ValueError:
            continue
    return days


def main():
    parser = argparse.ArgumentParser(description="Fetch extended data from Polygon")
    parser.add_argument("--start", default=None, help="Start date (default: earliest cached)")
    parser.add_argument("--end", default=None, help="End date (default: latest cached)")
    parser.add_argument("--oi-only", action="store_true", help="Only fetch OI snapshots")
    parser.add_argument("--compute-only", action="store_true", help="Only compute derived features (no API)")
    args = parser.parse_args()

    available_days = get_available_days()
    if not available_days:
        print("No underlying data found. Run fetch_data.py first.")
        return

    start = date.fromisoformat(args.start) if args.start else available_days[0]
    end = date.fromisoformat(args.end) if args.end else available_days[-1]
    days = [d for d in available_days if start <= d <= end]

    print("=" * 60)
    print("  Extended Data Pipeline")
    print(f"  {start} to {end} | {len(days)} trading days")
    print("=" * 60)

    # ── Phase 1: OI Snapshots (API calls) ──
    if not args.compute_only:
        print(f"\n  Phase 1: OI Snapshots (Polygon /v3/snapshot)...")
        print(f"    NOTE: Only works for dates where market is open TODAY or forward.")
        print(f"    Historical dates will use volume-proxy GEX as fallback.")

        # Only fetch for today/future dates (snapshot is real-time only)
        today = date.today()
        oi_days = [d for d in days if d >= today]

        if oi_days:
            t0 = tm.time()
            fetched = cached = failed = 0
            for i, d in enumerate(oi_days):
                cache = CACHE_OI / f"oi_{d.isoformat()}.parquet"
                if cache.exists():
                    cached += 1
                    continue
                ok = fetch_oi_snapshot(d)
                if ok:
                    fetched += 1
                else:
                    failed += 1
                if (i + 1) % 5 == 0 or i == len(oi_days) - 1:
                    print(f"    {i+1}/{len(oi_days)} | fetched={fetched} cached={cached} | {tm.time()-t0:.0f}s")
            print(f"    Done: fetched={fetched}, cached={cached}, failed={failed}")
        else:
            print(f"    No future dates in range — skipping OI fetch.")
            print(f"    (Run this daily going forward to build OI history)")

        if args.oi_only:
            return

    # ── Phase 2: Daily Stats (computed from existing cache, no API) ──
    print(f"\n  Phase 2: Computing daily stats from cached SPY 1m bars...")
    t1 = tm.time()
    computed = cached_s = 0
    for i, d in enumerate(days):
        cache = CACHE_DAILY / f"daily_{d.isoformat()}.json"
        if cache.exists():
            cached_s += 1
            continue
        stats = compute_daily_stats(d)
        if stats:
            computed += 1
        if (i + 1) % 100 == 0 or i == len(days) - 1:
            print(f"    {i+1}/{len(days)} | computed={computed} cached={cached_s} | {tm.time()-t1:.0f}s")
    print(f"    Done: computed={computed}, cached={cached_s}")

    # ── Phase 3: Earnings Calendar (light API usage) ──
    if not args.compute_only:
        print(f"\n  Phase 3: Earnings calendar for top 20 SPY holdings...")
        t2 = tm.time()
        ok = fetch_earnings_calendar(start, end)
        if ok:
            # Load and count
            for p in CACHE_EARNINGS.glob("earnings_*.json"):
                with open(p) as f:
                    earnings = json.load(f)
                print(f"    Fetched {len(earnings)} earnings events for {len(SPY_TOP_HOLDINGS)} tickers")
                break
        else:
            print(f"    No earnings data available")
        print(f"    Done: {tm.time()-t2:.0f}s")

    # ── Summary ──
    print(f"\n  Summary:")
    oi_count = len(list(CACHE_OI.glob("oi_*.parquet")))
    daily_count = len(list(CACHE_DAILY.glob("daily_*.json")))
    earnings_count = len(list(CACHE_EARNINGS.glob("earnings_*.json")))
    print(f"    OI snapshots:  {oi_count} days")
    print(f"    Daily stats:   {daily_count} days")
    print(f"    Earnings files: {earnings_count}")
    print(f"    Data in: {DATA_DIR}")


if __name__ == "__main__":
    main()
