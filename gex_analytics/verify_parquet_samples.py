# verify_parquet_samples.py
# Randomly sample saved Parquet snapshots and replot to validate data integrity.
# Requirements:
#   pip install pandas pyarrow numpy matplotlib

import os
import glob
import argparse
import random
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def find_parquet_files(base_dir, symbols_filter=None):
    """
    Finds snapshot parquet files under the partitioned layout:
      base/date=YYYY-MM-DD/symbol=XYZ/expiration=YYYY-MM-DD/part-YYYYMMDDThhmm.parquet
    Returns a list of dicts: {path, date, symbol, expiration, snapshot_ts(hhmm guess)}
    """
    pattern = os.path.join(base_dir, "date=*","symbol=*","expiration=*","part-*.parquet")
    paths = glob.glob(pattern)
    items = []
    for p in paths:
        try:
            parts = p.replace("\\","/").split("/")
            date = parts[-4].split("=")[1]
            symbol = parts[-3].split("=")[1]
            expiration = parts[-2].split("=")[1]
            if symbols_filter and symbol not in symbols_filter:
                continue
            # snapshot time is inside file content; filename has hhmm for uniqueness
            items.append({"path": p, "date": date, "symbol": symbol, "expiration": expiration})
        except Exception:
            continue
    return items

def per_strike_aggregates_from_snapshot(df, use_notional=False):
    """
    Build per-strike aggregates from a snapshot dataframe saved by enrich_snapshot().
    - GEX per row is in gex_raw_row (and optionally gex_notional_row).
    - OI and Volume per row exist; option_type marks call/put.
    """
    if use_notional and "gex_notional_row" in df.columns:
        gex_col = "gex_notional_row"
    else:
        gex_col = "gex_raw_row" if "gex_raw_row" in df.columns else None

    if gex_col is None:
        raise ValueError("Snapshot missing gex_* columns. Expected 'gex_raw_row' or 'gex_notional_row'.")

    # Basic sanitation
    for c in ["strike","open_interest","volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    # Aggregate oi split by call/put
    calls_mask = df["option_type"].astype(str).str.lower().eq("call")
    puts_mask  = df["option_type"].astype(str).str.lower().eq("put")

    agg = df.groupby("strike", as_index=False).agg(
        gex_net=(gex_col, "sum"),
        oi_total=("open_interest","sum"),
        vol_total=("volume","sum"),
        oi_calls=("open_interest", lambda x: x[calls_mask.loc[x.index]].sum()),
        oi_puts=("open_interest", lambda x: x[puts_mask .loc[x.index]].sum())
    ).sort_values("strike").reset_index(drop=True)

    return agg

def compute_max_pain(agg: pd.DataFrame, price_pad: float, spot: float):
    """
    Compute max pain over a grid around spot +/- price_pad (%).
    Returns (max_pain_price, curve_df)
    """
    if agg.empty:
        return (math.nan, pd.DataFrame())
    lo = spot * (1 - price_pad/100.0)
    hi = spot * (1 + price_pad/100.0)
    grid = np.linspace(lo, hi, 251)

    calls = agg[["strike","oi_calls"]].fillna(0.0)
    puts  = agg[["strike","oi_puts"]].fillna(0.0)

    pains = []
    for P in grid:
        call_payout = ((P - calls["strike"]).clip(lower=0.0) * calls["oi_calls"]).sum()
        put_payout  = ((puts["strike"] - P).clip(lower=0.0) * puts["oi_puts"]).sum()
        pains.append(call_payout + put_payout)

    curve = pd.DataFrame({"price": grid, "pain": pains})
    mp = float(curve.loc[curve["pain"].idxmin(), "price"])
    return mp, curve

def plot_snapshot(agg, spot, max_pain_price, pain_curve, meta, outdir):
    """
    Recreate the dashboard’s three charts and save to outdir.
    """
    os.makedirs(outdir, exist_ok=True)
    base = f"{meta['symbol']}_{meta['expiration']}_{meta['date']}_{meta['snapshot_ts'].replace(':','')}"
    # 1) GEX per strike
    plt.figure(figsize=(10,5))
    plt.title(f"{meta['symbol']} {meta['expiration']} — GEX per Strike (spot={spot:.2f}) @ {meta['snapshot_ts']}")
    plt.axvline(spot, linestyle="--", linewidth=1)
    if not math.isnan(max_pain_price):
        plt.axvline(max_pain_price, linestyle=":", linewidth=1)
    plt.bar(agg["strike"], agg["gex_net"])
    plt.xlabel("Strike")
    plt.ylabel("Net GEX")
    plt.tight_layout()
    p1 = os.path.join(outdir, f"{base}_gex.png")
    plt.savefig(p1, dpi=144)
    plt.close()

    # 2) OI & Volume per strike
    fig, ax1 = plt.subplots(figsize=(10,5))
    ax1.set_title(f"{meta['symbol']} {meta['expiration']} — OI & Volume per Strike @ {meta['snapshot_ts']}")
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
    p2 = os.path.join(outdir, f"{base}_oi_volume.png")
    fig.savefig(p2, dpi=144)
    plt.close(fig)

    # 3) Max pain curve
    if not pain_curve.empty:
        plt.figure(figsize=(8,5))
        plt.title(f"{meta['symbol']} {meta['expiration']} — Max Pain Curve @ {meta['snapshot_ts']}")
        plt.plot(pain_curve["price"], pain_curve["pain"], linewidth=2)
        plt.axvline(spot, linestyle="--", linewidth=1)
        if not math.isnan(max_pain_price):
            plt.axvline(max_pain_price, linestyle=":", linewidth=1)
        plt.xlabel("Underlying Price")
        plt.ylabel("Total Option Holder Payout (proxy)")
        plt.tight_layout()
        p3 = os.path.join(outdir, f"{base}_max_pain.png")
        plt.savefig(p3, dpi=144)
        plt.close()

    return [p1, p2] + ([p3] if not pain_curve.empty else [])

def main():
    ap = argparse.ArgumentParser(description="Sample Parquet snapshots and replot GEX/OI/Max-Pain for verification.")
    ap.add_argument("--base", type=str, default="./out/chains_parquet", help="Base dir of partitioned Parquet snapshots")
    ap.add_argument("--samples", type=int, default=3, help="How many random snapshots to plot")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--symbols", type=str, default="", help="Comma list to restrict symbols (e.g., SPY,QQQ)")
    ap.add_argument("--price-pad", type=float, default=2.0, help="Percent pad around spot for max-pain grid")
    ap.add_argument("--use-notional", type=int, default=0, help="1 to plot notional GEX (gex_notional_row) if available")
    ap.add_argument("--out", type=str, default="./out/verify", help="Output directory for plots")
    args = ap.parse_args()

    symbols_filter = [s.strip().upper() for s in args.symbols.split(",") if s.strip()] if args.symbols else None

    items = find_parquet_files(args.base, symbols_filter)
    if not items:
        print(f"No parquet snapshots found under {args.base}")
        return

    random.seed(args.seed)
    picks = random.sample(items, min(args.samples, len(items)))

    print(f"Sampling {len(picks)} snapshots...")
    for it in picks:
        path = it["path"]
        df = pd.read_parquet(path, engine="pyarrow")

        # metadata from snapshot
        # snapshot_ts is stored in each row; take the first unique
        ts_vals = df["snapshot_ts"].dropna().unique()
        snapshot_ts = ts_vals[0] if len(ts_vals) else "unknown"
        spot_vals = pd.to_numeric(df["spot"], errors="coerce").dropna().unique()
        spot = float(spot_vals[0]) if len(spot_vals) else float("nan")

        meta = {"symbol": it["symbol"], "expiration": it["expiration"], "date": it["date"], "snapshot_ts": snapshot_ts}

        # aggregate and plot
        agg = per_strike_aggregates_from_snapshot(df, use_notional=bool(args.use_notional))
        mp, curve = compute_max_pain(agg, args.price_pad, spot if not math.isnan(spot) else agg["strike"].median())
        outputs = plot_snapshot(agg, spot, mp, curve, meta, args.out)
        print(f"[ok] {it['symbol']} {it['expiration']} {it['date']} @ {snapshot_ts} → {', '.join(outputs)}")

if __name__ == "__main__":
    main()
