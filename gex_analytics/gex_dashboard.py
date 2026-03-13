# gex_dashboard.py
# Quick GEX + OI + Volume + Max-Pain dashboard for same-day and next-day expirations (Tradier)
# Usage:
#   python gex_dashboard.py --symbol SPY
# Requirements:
#   pip install requests python-dotenv pandas matplotlib numpy pyarrow

import os
import sys
import math
import time
import argparse
import datetime as dt
from typing import List, Dict, Tuple
from datetime import datetime

import requests
import pandas as pd
import numpy as np
from dotenv import load_dotenv
import matplotlib.pyplot as plt

EPS = 1e-9  # to avoid divide-by-zero

# ----------------------------
# Helpers
# ----------------------------

def load_env():
    load_dotenv()
    token = os.getenv("TRADIER_TOKEN")
    base = os.getenv("TRADIER_BASE", "https://api.tradier.com")
    if not token:
        print("ERROR: TRADIER_TOKEN missing in .env", file=sys.stderr)
        sys.exit(1)
    return base.rstrip("/"), token

def auth_headers(token: str) -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
        "User-Agent": "gex-dashboard/0.1",
    }

def get_quote(base: str, token: str, symbol: str) -> Dict:
    url = f"{base}/v1/markets/quotes?symbols={symbol}"
    r = requests.get(url, headers=auth_headers(token), timeout=20)
    r.raise_for_status()
    q = r.json().get("quotes", {}).get("quote")
    if not q:
        raise RuntimeError(f"No quote for {symbol}")
    if isinstance(q, list):
        q = q[0]
    return q

def get_expirations(base: str, token: str, symbol: str) -> List[str]:
    url = f"{base}/v1/markets/options/expirations"
    params = {"symbol": symbol, "includeAllRoots": "true", "strikes": "false"}
    r = requests.get(url, params=params, headers=auth_headers(token), timeout=20)
    r.raise_for_status()
    exps = r.json().get("expirations", {}).get("date", [])
    if isinstance(exps, str):
        exps = [exps]
    exps = sorted(exps)
    return exps

def next_two_expirations(expirations: List[str], today: dt.date) -> List[str]:
    today_str = today.isoformat()
    later = [e for e in expirations if e >= today_str]
    if not later:
        return []
    if len(later) == 1:
        return [later[0]]
    return [later[0], later[1]]

def get_chain(base: str, token: str, symbol: str, expiration: str) -> pd.DataFrame:
    """
    Returns a DataFrame with flattened greeks:
      columns include: option_type, strike, open_interest, volume, bid, ask,
      delta, gamma, theta, vega, rho, mid (computed), etc.
    """
    url = f"{base}/v1/markets/options/chains"
    params = {"symbol": symbol, "expiration": expiration, "greeks": "true"}
    r = requests.get(url, params=params, headers=auth_headers(token), timeout=30)
    r.raise_for_status()
    options = r.json().get("options", {}).get("option", [])
    if not options:
        return pd.DataFrame()

    df = pd.DataFrame(options)

    # Tradier sometimes returns 'type' instead of 'option_type'
    if "option_type" not in df.columns and "type" in df.columns:
        df = df.rename(columns={"type": "option_type"})

    # Flatten nested greeks dict into columns if present
    if "greeks" in df.columns:
        g = df["greeks"].apply(lambda x: x if isinstance(x, dict) else {})
        gdf = pd.json_normalize(g)
        keep = ["delta", "gamma", "theta", "vega", "rho", "phi", "bid_iv", "mid_iv", "ask_iv"]
        for k in keep:
            if k not in gdf.columns:
                gdf[k] = np.nan
        df = pd.concat([df.drop(columns=["greeks"]), gdf[keep]], axis=1)
    else:
        for col in ["delta", "gamma", "theta", "vega", "rho", "phi", "bid_iv", "mid_iv", "ask_iv"]:
            df[col] = np.nan

    # Dtypes & sanitation
    for col in ["strike", "open_interest", "volume", "bid", "ask", "last",
                "delta", "gamma", "theta", "vega", "rho"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Standardize option_type to 'call'/'put'
    if "option_type" in df.columns:
        df["option_type"] = df["option_type"].astype(str).str.lower()

    # Mid price (fallbacks)
    if "bid" in df.columns and "ask" in df.columns:
        df["mid"] = (df["bid"].fillna(0) + df["ask"].fillna(0)) / 2.0
    else:
        df["mid"] = np.nan

    # Fill missing basics
    for col in ["open_interest", "volume"]:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    return df

def summarize_gex_by_side(df: pd.DataFrame) -> tuple[float, float]:
    """Return (call_gex_total, put_gex_total). Note: puts are negative already."""
    if df.empty:
        return 0.0, 0.0
    calls = df[(df.get("option_type","").astype(str).str.lower()=="call")]
    puts  = df[(df.get("option_type","").astype(str).str.lower()=="put")]
    call_gex = float(calls["gex"].sum()) if "gex" in calls else 0.0
    put_gex  = float(puts["gex"].sum())  if "gex" in puts  else 0.0
    return call_gex, put_gex

def compute_gex_metrics(df_rows: pd.DataFrame, spot: float, expiration: str) -> dict:
    """
    From the *row-level* chain (after compute_gex), compute:
      - net_gex
      - gex_ratio = |call_gex| / |put_gex|
      - gex_sentiment = net_gex / (|call_gex| + |put_gex|) in [-1, +1]
    """
    call_gex, put_gex = summarize_gex_by_side(df_rows)
    net_gex = call_gex + put_gex
    abs_total = abs(call_gex) + abs(put_gex) + EPS
    gex_sentiment = net_gex / abs_total
    gex_ratio = abs(call_gex) / (abs(put_gex) + EPS)

    return {
        "expiration": expiration,
        "spot": float(spot),
        "call_gex": float(call_gex),
        "put_gex": float(put_gex),
        "net_gex": float(net_gex),
        "gex_ratio": float(gex_ratio),
        "gex_sentiment": float(gex_sentiment),
    }

def compute_gex(df: pd.DataFrame) -> pd.DataFrame:
    """
    GEX per row: gamma * OI * 100 * sign(call:+1, put:-1).
    If gamma or OI missing, treat as 0.
    """
    if df.empty:
        return df
    df = df.copy()
    df["oi"] = pd.to_numeric(df.get("open_interest", 0), errors="coerce").fillna(0.0)
    df["vol"] = pd.to_numeric(df.get("volume", 0), errors="coerce").fillna(0.0)
    df["gamma"] = pd.to_numeric(df.get("gamma", 0.0), errors="coerce").fillna(0.0)
    df["sign"] = np.where(df.get("option_type", "").astype(str).str.lower() == "call", 1.0, -1.0)
    df["gex"] = df["gamma"] * df["oi"] * 100.0 * df["sign"]
    return df

def enrich_snapshot(df, symbol, expiration, spot, tz="America/New_York", script_version="0.2"):
    ts = datetime.now().isoformat(timespec="seconds")
    epoch_ms = int(datetime.now().timestamp() * 1000)

    df = df.copy()
    df["snapshot_ts"] = ts
    df["epoch_ms"] = epoch_ms
    df["symbol"] = symbol
    df["expiration"] = expiration
    df["spot"] = float(spot)
    df["contract_multiplier"] = 100.0
    df["notional_multiplier"] = 10.0 if symbol in ("SPX","SPXW") else 1.0
    df["provider"] = "Tradier"
    df["script_version"] = script_version
    df["tz"] = tz

    sign = np.where(df["option_type"].str.lower()=="call", 1.0, -1.0)
    df["gex_raw_row"] = df["gamma"].fillna(0) * df["open_interest"].fillna(0) * 100.0 * sign
    df["gex_notional_row"] = df["gex_raw_row"] * df["spot"] * df["notional_multiplier"]
    df["mid"] = (df["bid"].fillna(0) + df["ask"].fillna(0)) / 2.0
    df["nbbo_spread"] = df["ask"].fillna(0) - df["bid"].fillna(0)
    return df

def parquet_path(base_dir, date_str, symbol, expiration, snapshot_ts):
    # snapshot_ts like '2025-10-09T09:05:00'
    hhmm = snapshot_ts[11:16].replace(":", "")
    return os.path.join(
        base_dir, "chains_parquet",
        f"date={date_str}",
        f"symbol={symbol}",
        f"expiration={expiration}",
        f"part-{date_str.replace('-','') }T{hhmm}.parquet"
    )

def per_strike_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate by strike: GEX (net), OI (total), volume (total), call/put splits.
    """
    if df.empty:
        return df
    agg = df.groupby("strike").agg(
        gex_net=("gex", "sum"),
        oi_total=("oi", "sum"),
        vol_total=("vol", "sum"),
        oi_calls=("oi", lambda x: x[df.loc[x.index, "option_type"]=="call"].sum()),
        oi_puts=("oi", lambda x: x[df.loc[x.index, "option_type"]=="put"].sum())
    ).reset_index()
    return agg.sort_values("strike").reset_index(drop=True)

def compute_max_pain(agg: pd.DataFrame, candidate_prices: np.ndarray) -> Tuple[float, pd.DataFrame]:
    """
    Max pain: choose price P that minimizes total payout to option holders:
      pain(P) = sum_calls OI_call * max(P - K, 0) + sum_puts OI_put * max(K - P, 0)
    Use oi_calls/oi_puts from aggregated per-strike table.
    Returns (best_price, df_curve)
    """
    if agg.empty:
        return (np.nan, pd.DataFrame())
    calls = agg[["strike", "oi_calls"]].fillna(0.0)
    puts = agg[["strike", "oi_puts"]].fillna(0.0)

    pains = []
    for P in candidate_prices:
        call_payout = ((P - calls["strike"]).clip(lower=0.0) * calls["oi_calls"]).sum()
        put_payout = ((puts["strike"] - P).clip(lower=0.0) * puts["oi_puts"]).sum()
        pains.append(call_payout + put_payout)

    curve = pd.DataFrame({"price": candidate_prices, "pain": pains})
    best_idx = curve["pain"].idxmin()
    best_price = float(curve.loc[best_idx, "price"])
    return best_price, curve

def ensure_outdir():
    outdir = os.path.join(os.getcwd(), "out")
    os.makedirs(outdir, exist_ok=True)
    return outdir

def plot_dashboard(symbol: str,
                   expiration: str,
                   spot: float,
                   agg: pd.DataFrame,
                   max_pain_price: float,
                   pain_curve: pd.DataFrame,
                   outdir: str):
    """
    Saves 3 PNGs:
      1) GEX per strike
      2) OI & Volume per strike
      3) Max pain curve
    """
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"{symbol}_{expiration}_{ts}"

    # 1) GEX per strike
    plt.figure(figsize=(10, 5))
    plt.title(f"{symbol} {expiration} — GEX per Strike (spot={spot:.2f})")
    plt.axvline(spot, linestyle="--", linewidth=1)
    if not math.isnan(max_pain_price):
        plt.axvline(max_pain_price, linestyle=":", linewidth=1)
    plt.bar(agg["strike"], agg["gex_net"])
    plt.xlabel("Strike")
    plt.ylabel("Net GEX")
    plt.tight_layout()
    gex_path = os.path.join(outdir, f"{base}_gex.png")
    plt.savefig(gex_path, dpi=144)
    plt.close()

    # 2) OI & Volume per strike (two axes)
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.set_title(f"{symbol} {expiration} — OI & Volume per Strike")
    ax1.set_xlabel("Strike")
    ax1.set_ylabel("Open Interest")
    ax1.bar(agg["strike"], agg["oi_total"])
    ax2 = ax1.twinx()
    ax2.set_ylabel("Volume")
    ax2.plot(agg["strike"], agg["vol_total"], linewidth=2)
    ax1.axvline(spot, linestyle="--", linewidth=1)
    if not math.isnan(max_pain_price):
        ax1.axvline(max_pain_price, linestyle=":", linewidth=1)
    fig.tight_layout()
    oiv_path = os.path.join(outdir, f"{base}_oi_volume.png")
    fig.savefig(oiv_path, dpi=144)
    plt.close(fig)

    # 3) Max pain curve
    if not pain_curve.empty:
        plt.figure(figsize=(8, 5))
        plt.title(f"{symbol} {expiration} — Max Pain Curve")
        plt.plot(pain_curve["price"], pain_curve["pain"], linewidth=2)
        plt.axvline(spot, linestyle="--", linewidth=1)
        if not math.isnan(max_pain_price):
            plt.axvline(max_pain_price, linestyle=":", linewidth=1)
        plt.xlabel("Underlying Price")
        plt.ylabel("Total Option Holder Payout (proxy)")
        plt.tight_layout()
        mp_path = os.path.join(outdir, f"{base}_max_pain.png")
        plt.savefig(mp_path, dpi=144)
        plt.close()

    # Save aggregated CSV too (useful for manual analysis)
    csv_path = os.path.join(outdir, f"{base}_per_strike.csv")
    agg.to_csv(csv_path, index=False)

    print(f"[saved] {gex_path}")
    print(f"[saved] {oiv_path}")
    if not pain_curve.empty:
        print(f"[saved] {mp_path}")
    print(f"[saved] {csv_path}")

# ----------------------------
# Main
# ----------------------------

def main():
    parser = argparse.ArgumentParser(description="Quick GEX/OI/Volume/Max Pain dashboard (Tradier).")
    parser.add_argument("--symbol", type=str, default="SPY", help="Underlying symbol (e.g., SPY, QQQ, NVDA)")
    parser.add_argument("--sleep", type=float, default=0.5, help="Sleep seconds between API calls")
    parser.add_argument("--price_pad", type=float, default=2.0,
                        help="Percent pad around spot for max-pain curve (default 2%%)")
    args = parser.parse_args()

    base, token = load_env()
    outdir = ensure_outdir()

    today = dt.date.today()
    symbol = args.symbol.upper()

    # Get underlying quote/spot (safer extraction)
    quote = get_quote(base, token, symbol)
    spot = float(quote.get("last") or quote.get("bid") or quote.get("close") or 0.0)
    if not spot or math.isnan(spot):
        raise RuntimeError(f"Could not determine spot for {symbol}")

    exps = get_expirations(base, token, symbol)
    targets = next_two_expirations(exps, today)
    if not targets:
        print(f"No upcoming expirations found for {symbol}")
        return

    print(f"{symbol} spot={spot:.2f}")
    print("Expirations considered (same day + next day if available):", targets)

    for expiration in targets:
        time.sleep(args.sleep)
        df = get_chain(base, token, symbol, expiration)
        if df.empty:
            print(f"[warn] Empty chain for {symbol} {expiration}")
            continue

        # 1) compute per-row GEX FIRST
        df = compute_gex(df)

        # 2) metrics (now that 'gex' exists)
        metrics = compute_gex_metrics(df, spot, expiration)
        print("Metrics:", metrics)

        # 3) save full per-strike snapshot for replay later
        date_str = dt.datetime.now().strftime("%Y-%m-%d")
        out_root = os.getenv("LOG_DIR", os.path.join(os.getcwd(), "out"))
        snap = enrich_snapshot(df, symbol, expiration, spot)
        snap_path = parquet_path(out_root, date_str, symbol, expiration, snap["snapshot_ts"].iloc[0])
        os.makedirs(os.path.dirname(snap_path), exist_ok=True)
        snap.to_parquet(snap_path, index=False, engine="pyarrow", compression="zstd")
        print(f"[saved snapshot] {snap_path}")

        # 4) aggregate & plot
        agg = per_strike_aggregates(df)
        lo = spot * (1 - args.price_pad / 100.0)
        hi = spot * (1 + args.price_pad / 100.0)
        candidate_prices = np.linspace(lo, hi, 251)
        max_pain_price, pain_curve = compute_max_pain(agg, candidate_prices)
        plot_dashboard(symbol, expiration, spot, agg, max_pain_price, pain_curve, outdir)

if __name__ == "__main__":
    main()
