"""
0DTE Walk-Forward Backtest with Exit Strategy Simulation
=========================================================
Runs a proper walk-forward backtest using actual 1-minute option chain
prices from Polygon. Tests multiple exit strategies (TP, SL, time-based)
against the hold-to-expiry baseline.

Usage:
    python walkforward.py                    # default: AM + PM, 6-month train
    python walkforward.py --session am       # AM only
    python walkforward.py --train-months 8   # 8-month training window
"""
from __future__ import annotations
import argparse
import sys
import os
import time as tm
from datetime import date, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from features import (
    build_dataset, load_chain, load_chain_meta, load_underlying,
    get_available_days,
)
from model import prepare_data, _make_clf, _make_reg, FEATURE_COLS

SCRIPT_DIR = Path(__file__).parent
OUTPUT_DIR = SCRIPT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ─── Constants ──────────────────────────────────────────────────────────────

AM_PRED_MIN = 660   # 11:00 AM ET
PM_PRED_MIN = 780   # 1:00 PM ET
CLOSE_MIN   = 960   # 4:00 PM ET

SPREAD_WIDTH_SIGMA = 0.75   # spread width as fraction of 1σ
MIN_SPREAD_WIDTH   = 1      # at least $1 wide

# Execution friction
SLIPPAGE_PER_LEG    = 0.03  # $0.03 premium slippage per option leg
COMMISSION_PER_LEG  = 0.65  # $0.65 per contract per leg
ENTRY_FRICTION      = (SLIPPAGE_PER_LEG * 2) * 100 + COMMISSION_PER_LEG * 2  # $7.30
EXIT_FRICTION       = ENTRY_FRICTION  # same on exit if actively closed
# Hold-to-expiry: no exit friction (auto-exercises/expires)

# ─── Exit Strategies ────────────────────────────────────────────────────────

EXIT_STRATEGIES = {
    "hold_to_expiry": {},
    "tp_50":      {"take_profit_pct": 0.50},
    "tp_80":      {"take_profit_pct": 0.80},
    "sl_50":      {"stop_loss_pct": 0.50},
    "tp50_sl50":  {"take_profit_pct": 0.50, "stop_loss_pct": 0.50},
    "tp80_sl50":  {"take_profit_pct": 0.80, "stop_loss_pct": 0.50},
    "time_60":    {"time_exit_min": 60},
    "time_120":   {"time_exit_min": 120},
    "close_at_pm": {"close_at_min": PM_PRED_MIN},  # AM trades close at 1 PM
}


# ─── Walk-Forward Train & Predict ───────────────────────────────────────────

def walk_forward_train_predict(
    df: pd.DataFrame,
    pred_time_min: int,
    train_months: int = 6,
    test_months: int = 1,
) -> list[dict]:
    """Walk-forward CV: train on sliding window, return OOS predictions.

    Returns list of dicts with: date, direction, p_big, p_up, p_down, pred_ret
    """
    X, targets = prepare_data(df)
    dates = df.loc[X.index, "date"]

    months = sorted(set((d.year, d.month) for d in dates))
    predictions = []

    for i in range(train_months, len(months) - test_months + 1, test_months):
        train_months_set = set(months[i - train_months:i])
        test_months_set = set(months[i:i + test_months])

        train_mask = dates.apply(lambda d: (d.year, d.month) in train_months_set)
        test_mask = dates.apply(lambda d: (d.year, d.month) in test_months_set)

        X_train_raw, X_test_raw = X[train_mask], X[test_mask]
        if len(X_train_raw) < 30 or len(X_test_raw) < 3:
            continue

        # Fill NaN with train-only medians (no leakage)
        train_medians = X_train_raw.median()
        X_train = X_train_raw.fillna(train_medians)
        X_test = X_test_raw.fillna(train_medians)

        # Train models
        y_big = targets["is_big_move"][train_mask.values]
        y_up = targets["is_big_up"][train_mask.values]
        y_dn = targets["is_big_down"][train_mask.values]
        y_ret = targets["remaining_ret"][train_mask.values]

        clf_big = _make_clf()
        clf_big.fit(X_train.values, y_big)

        clf_up = _make_clf()
        if y_up.sum() >= 3:
            clf_up.fit(X_train.values, y_up)
            has_up = True
        else:
            has_up = False

        clf_dn = _make_clf()
        if y_dn.sum() >= 3:
            clf_dn.fit(X_train.values, y_dn)
            has_dn = True
        else:
            has_dn = False

        reg = _make_reg()
        reg.fit(X_train.values, y_ret)

        # Predict OOS
        probs_big = clf_big.predict_proba(X_test.values)[:, 1]
        probs_up = clf_up.predict_proba(X_test.values)[:, 1] if has_up else np.zeros(len(X_test))
        probs_dn = clf_dn.predict_proba(X_test.values)[:, 1] if has_dn else np.zeros(len(X_test))
        preds_ret = reg.predict(X_test.values)
        test_dates = dates[test_mask].values

        for j in range(len(X_test)):
            pred_ret = preds_ret[j]
            # Direction from pred_ret (primary), classifiers as tiebreaker
            if abs(pred_ret) > 0.05:
                direction = "call" if pred_ret > 0 else "put"
            else:
                direction = "call" if probs_up[j] > probs_dn[j] else "put"

            predictions.append({
                "date": test_dates[j],
                "pred_time_min": pred_time_min,
                "session": "AM" if pred_time_min == AM_PRED_MIN else "PM",
                "direction": direction,
                "p_big": probs_big[j],
                "p_up": probs_up[j],
                "p_down": probs_dn[j],
                "pred_ret": pred_ret,
                "actual_ret": targets["remaining_ret"][test_mask.values][j],
            })

    return predictions


# ─── Spread Entry from Actual Option Bars ────────────────────────────────────

def get_spread_entry(
    d: date,
    pred_time_min: int,
    direction: str,
    chain: pd.DataFrame,
    meta: dict,
    und: pd.DataFrame,
) -> dict | None:
    """Find ATM strike and get actual option prices at entry time.

    Returns dict with: long_strike, short_strike, spread_width,
    entry_debit, entry_idx, long_bars, short_bars, spy_price, atm_iv
    or None if data is insufficient.
    """
    if chain.empty or not meta:
        return None

    strikes = sorted(meta.get("strikes", []))
    if not strikes:
        return None

    # SPY price at prediction time
    pred_t = time(pred_time_min // 60, pred_time_min % 60)
    und_at_t = und[und["ts"].dt.time <= pred_t]
    if len(und_at_t) < 5:
        return None
    spy_price = float(und_at_t.iloc[-1]["c"])

    # Find ATM strike
    atm = min(strikes, key=lambda s: abs(s - spy_price))
    atm_idx = strikes.index(atm)

    # Spread construction
    cp = "C" if direction == "call" else "P"
    if direction == "call":
        long_strike = atm
        # Find short strike (1 strike OTM)
        if atm_idx + 1 >= len(strikes):
            return None
        short_strike = strikes[atm_idx + 1]
    else:
        long_strike = atm
        if atm_idx - 1 < 0:
            return None
        short_strike = strikes[atm_idx - 1]

    spread_width = abs(short_strike - long_strike)

    # Get option bars for both legs
    long_bars = chain[(chain["strike"] == long_strike) & (chain["cp"] == cp)].copy()
    short_bars = chain[(chain["strike"] == short_strike) & (chain["cp"] == cp)].copy()

    if long_bars.empty or short_bars.empty:
        return None

    long_bars = long_bars.sort_values("ts").reset_index(drop=True)
    short_bars = short_bars.sort_values("ts").reset_index(drop=True)

    # Find the bar at prediction time
    entry_mask = long_bars["ts"].dt.time <= pred_t
    if entry_mask.sum() == 0:
        return None
    entry_idx = int(entry_mask.sum()) - 1  # last bar at or before pred_time

    # Entry prices from actual option bars (use close as mid proxy)
    long_entry = float(long_bars.iloc[entry_idx]["c"])
    short_entry = float(short_bars.iloc[entry_idx]["c"])

    if direction == "call":
        entry_debit = long_entry - short_entry
    else:
        entry_debit = long_entry - short_entry

    # Sanity: debit should be positive and less than spread width
    if entry_debit <= 0 or entry_debit >= spread_width:
        # Try using vwap if close gives bad result
        long_vwap = long_bars.iloc[entry_idx].get("vwap", long_entry)
        short_vwap = short_bars.iloc[entry_idx].get("vwap", short_entry)
        if pd.notna(long_vwap) and pd.notna(short_vwap):
            entry_debit = float(long_vwap) - float(short_vwap)
        if entry_debit <= 0 or entry_debit >= spread_width:
            return None

    return {
        "long_strike": long_strike,
        "short_strike": short_strike,
        "spread_width": spread_width,
        "entry_debit": entry_debit,
        "entry_idx": entry_idx,
        "long_bars": long_bars,
        "short_bars": short_bars,
        "spy_price": spy_price,
        "cp": cp,
    }


# ─── Exit Scanner ────────────────────────────────────────────────────────────

def scan_exit(
    long_bars: pd.DataFrame,
    short_bars: pd.DataFrame,
    entry_debit: float,
    spread_width: float,
    direction: str,
    strategy: dict,
    entry_idx: int,
    spy_close: float | None = None,
    long_strike: float = 0,
    short_strike: float = 0,
) -> dict:
    """Scan 1-min bars from entry forward, apply exit rules.

    Returns dict with: exit_idx, exit_value, exit_reason, pnl_per_contract
    """
    max_gain = spread_width - entry_debit

    n_bars = min(len(long_bars), len(short_bars))

    for i in range(entry_idx + 1, n_bars):
        # Spread value at this bar
        long_c = float(long_bars.iloc[i]["c"])
        short_c = float(short_bars.iloc[i]["c"])
        spread_val = long_c - short_c
        spread_val = max(0.0, min(spread_val, spread_width))

        pnl = spread_val - entry_debit

        # Take profit
        if "take_profit_pct" in strategy and max_gain > 0:
            if pnl >= max_gain * strategy["take_profit_pct"]:
                return {
                    "exit_idx": i,
                    "exit_value": spread_val,
                    "exit_reason": "tp",
                    "exit_time": long_bars.iloc[i]["ts"],
                }

        # Stop loss
        if "stop_loss_pct" in strategy:
            if pnl <= -entry_debit * strategy["stop_loss_pct"]:
                return {
                    "exit_idx": i,
                    "exit_value": spread_val,
                    "exit_reason": "sl",
                    "exit_time": long_bars.iloc[i]["ts"],
                }

        # Time-based exit (minutes after entry)
        if "time_exit_min" in strategy:
            mins_held = i - entry_idx
            if mins_held >= strategy["time_exit_min"]:
                return {
                    "exit_idx": i,
                    "exit_value": spread_val,
                    "exit_reason": "time",
                    "exit_time": long_bars.iloc[i]["ts"],
                }

        # Close at specific time of day
        if "close_at_min" in strategy:
            bar_ts = long_bars.iloc[i]["ts"]
            bar_min = bar_ts.hour * 60 + bar_ts.minute
            if bar_min >= strategy["close_at_min"]:
                return {
                    "exit_idx": i,
                    "exit_value": spread_val,
                    "exit_reason": "time_close",
                    "exit_time": long_bars.iloc[i]["ts"],
                }

    # Expiry — calculate intrinsic value
    if spy_close is not None:
        if direction == "call":
            long_intrinsic = max(0, spy_close - long_strike)
            short_intrinsic = max(0, spy_close - short_strike)
        else:
            long_intrinsic = max(0, long_strike - spy_close)
            short_intrinsic = max(0, short_strike - spy_close)
        expiry_value = min(max(long_intrinsic - short_intrinsic, 0), spread_width)
    else:
        # Fallback: use last bar's spread value
        expiry_value = spread_val if n_bars > entry_idx + 1 else 0.0

    return {
        "exit_idx": n_bars - 1,
        "exit_value": expiry_value,
        "exit_reason": "expiry",
        "exit_time": long_bars.iloc[-1]["ts"] if len(long_bars) > 0 else None,
    }


# ─── Trade Simulation ────────────────────────────────────────────────────────

def simulate_trades(
    predictions: list[dict],
    strategies: dict[str, dict],
) -> pd.DataFrame:
    """For each OOS prediction, load actual chain data and simulate all strategies."""
    all_trades = []
    n_preds = len(predictions)
    skipped = 0

    for idx, pred in enumerate(predictions):
        d = pred["date"]
        if isinstance(d, np.datetime64):
            d = pd.Timestamp(d).date()

        if (idx + 1) % 50 == 0 or idx == 0:
            print(f"    Simulating {idx+1}/{n_preds}: {d}")

        # Load data
        chain = load_chain(d)
        meta = load_chain_meta(d)
        und = load_underlying(d)

        if chain.empty or not meta or und.empty:
            skipped += 1
            continue

        # Get spread entry
        entry = get_spread_entry(
            d, pred["pred_time_min"], pred["direction"],
            chain, meta, und,
        )
        if entry is None:
            skipped += 1
            continue

        # SPY close for expiry settlement
        spy_close = float(und.iloc[-1]["c"])

        # Run each exit strategy
        for strat_name, strat_params in strategies.items():
            # Skip "close_at_pm" for PM session (doesn't make sense)
            if strat_name == "close_at_pm" and pred["session"] == "PM":
                continue

            exit_result = scan_exit(
                long_bars=entry["long_bars"],
                short_bars=entry["short_bars"],
                entry_debit=entry["entry_debit"],
                spread_width=entry["spread_width"],
                direction=pred["direction"],
                strategy=strat_params,
                entry_idx=entry["entry_idx"],
                spy_close=spy_close,
                long_strike=entry["long_strike"],
                short_strike=entry["short_strike"],
            )

            # P&L calculation with friction
            pnl_raw = exit_result["exit_value"] - entry["entry_debit"]
            pnl_dollars = pnl_raw * 100  # per contract

            # Apply friction
            if exit_result["exit_reason"] == "expiry":
                friction = ENTRY_FRICTION  # no exit cost
            else:
                friction = ENTRY_FRICTION + EXIT_FRICTION  # round-trip

            pnl_net = pnl_dollars - friction

            all_trades.append({
                "date": d,
                "session": pred["session"],
                "strategy": strat_name,
                "direction": pred["direction"],
                "p_big": pred["p_big"],
                "p_up": pred["p_up"],
                "p_down": pred["p_down"],
                "pred_ret": pred["pred_ret"],
                "actual_ret": pred["actual_ret"],
                "spy_entry": entry["spy_price"],
                "spy_close": spy_close,
                "long_strike": entry["long_strike"],
                "short_strike": entry["short_strike"],
                "spread_width": entry["spread_width"],
                "entry_debit": entry["entry_debit"],
                "exit_value": exit_result["exit_value"],
                "exit_reason": exit_result["exit_reason"],
                "exit_time": exit_result["exit_time"],
                "pnl_raw": pnl_raw,
                "pnl_dollars": pnl_net,
                "friction": friction,
                "directional_correct": (
                    (pred["actual_ret"] > 0) == (pred["direction"] == "call")
                ),
            })

    print(f"    Simulated {len(all_trades)} trades ({skipped} days skipped)")
    return pd.DataFrame(all_trades)


# ─── Statistics ──────────────────────────────────────────────────────────────

def compute_stats(trades_df: pd.DataFrame) -> dict:
    """Compute per-strategy statistics."""
    stats = {}
    for strat in trades_df["strategy"].unique():
        t = trades_df[trades_df["strategy"] == strat]
        pnl = t["pnl_dollars"].values

        if len(pnl) == 0:
            continue

        gross_win = pnl[pnl > 0].sum() if (pnl > 0).any() else 0
        gross_loss = abs(pnl[pnl <= 0].sum()) if (pnl <= 0).any() else 0.001

        # Equity curve for max drawdown
        cum = np.cumsum(pnl)
        hwm = np.maximum.accumulate(cum)
        dd = cum - hwm
        max_dd = dd.min()

        # Daily Sharpe (group by date, sum daily P&L)
        daily_pnl = t.groupby("date")["pnl_dollars"].sum().values
        daily_sharpe = (
            daily_pnl.mean() / daily_pnl.std() * np.sqrt(252)
            if daily_pnl.std() > 0 else 0
        )

        # Exit reason breakdown
        reasons = t["exit_reason"].value_counts().to_dict()

        stats[strat] = {
            "trades": len(pnl),
            "wins": int((pnl > 0).sum()),
            "wr": (pnl > 0).mean(),
            "avg_pnl": pnl.mean(),
            "cum_pnl": pnl.sum(),
            "pf": gross_win / gross_loss,
            "sharpe": daily_sharpe,
            "max_dd": max_dd,
            "best": pnl.max(),
            "worst": pnl.min(),
            "median": np.median(pnl),
            "dir_accuracy": t["directional_correct"].mean(),
            "exit_reasons": reasons,
        }

    return stats


def print_comparison(stats: dict):
    """Print formatted strategy comparison table."""
    print("\n" + "=" * 100)
    print("  EXIT STRATEGY COMPARISON — Walk-Forward OOS (Actual Option Prices)")
    print("=" * 100)
    print(f"  {'Strategy':<16} {'Trades':>6} {'WR':>6} {'AvgP&L':>8} {'CumP&L':>10} "
          f"{'PF':>6} {'Sharpe':>7} {'MaxDD':>9} {'DirAcc':>7} {'Exits':>20}")
    print("  " + "─" * 96)

    # Sort by cum P&L descending
    sorted_strats = sorted(stats.items(), key=lambda x: x[1]["cum_pnl"], reverse=True)

    for strat, s in sorted_strats:
        reasons = s["exit_reasons"]
        exit_str = " ".join(f"{k}={v}" for k, v in sorted(reasons.items()))
        print(f"  {strat:<16} {s['trades']:>6} {s['wr']:>5.0%} ${s['avg_pnl']:>6.0f} "
              f"${s['cum_pnl']:>9,.0f} {s['pf']:>6.2f} {s['sharpe']:>7.2f} "
              f"${s['max_dd']:>8,.0f} {s['dir_accuracy']:>6.0%} {exit_str:>20}")

    # Best strategy highlight
    if sorted_strats:
        best = sorted_strats[0]
        print(f"\n  BEST: {best[0]} — ${best[1]['cum_pnl']:,.0f} cum P&L, "
              f"{best[1]['wr']:.0%} WR, {best[1]['pf']:.2f} PF, "
              f"{best[1]['sharpe']:.2f} Sharpe")


# ─── Plotting ────────────────────────────────────────────────────────────────

def plot_results(trades_df: pd.DataFrame, stats: dict):
    """Generate comparison plots."""

    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    sorted_strats = sorted(stats.items(), key=lambda x: x[1]["cum_pnl"], reverse=True)
    best_strat = sorted_strats[0][0] if sorted_strats else "hold_to_expiry"

    # Color map for strategies
    colors = plt.cm.tab10(np.linspace(0, 1, len(stats)))
    strat_colors = {s: colors[i] for i, s in enumerate(stats.keys())}

    # 1. Equity curves (all strategies overlaid)
    ax = axes[0, 0]
    for strat, s in sorted_strats:
        t = trades_df[trades_df["strategy"] == strat].sort_values("date")
        cum = t["pnl_dollars"].cumsum().values
        lw = 2.5 if strat == best_strat else 1.0
        alpha = 1.0 if strat == best_strat else 0.5
        ax.plot(range(len(cum)), cum, lw=lw, alpha=alpha,
                color=strat_colors[strat], label=f"{strat} (${s['cum_pnl']:,.0f})")
    ax.axhline(0, color="gray", lw=0.5, ls="--")
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Cumulative P&L ($)")
    ax.set_title("Equity Curves — All Exit Strategies")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(True, alpha=0.3)

    # 2. Strategy comparison bar chart
    ax = axes[0, 1]
    strat_names = [s[0] for s in sorted_strats]
    cum_pnls = [s[1]["cum_pnl"] for s in sorted_strats]
    bar_colors = ["forestgreen" if v > 0 else "crimson" for v in cum_pnls]
    bars = ax.barh(range(len(strat_names)), cum_pnls, color=bar_colors, alpha=0.75)
    ax.set_yticks(range(len(strat_names)))
    ax.set_yticklabels(strat_names, fontsize=9)
    ax.axvline(0, color="gray", lw=0.5)
    ax.set_xlabel("Cumulative P&L ($)")
    ax.set_title("Strategy Ranking by Cumulative P&L")
    for i, v in enumerate(cum_pnls):
        ax.text(v + (50 if v >= 0 else -50), i, f"${v:,.0f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=8)
    ax.grid(True, alpha=0.3, axis="x")

    # 3. Best strategy: monthly P&L
    ax = axes[1, 0]
    best_trades = trades_df[trades_df["strategy"] == best_strat].copy()
    best_trades["month"] = best_trades["date"].apply(
        lambda d: f"{d.year}-{d.month:02d}" if isinstance(d, date) else str(d)[:7]
    )
    monthly = best_trades.groupby("month")["pnl_dollars"].sum().reset_index()
    bar_colors = ["forestgreen" if v > 0 else "crimson" for v in monthly["pnl_dollars"]]
    ax.bar(range(len(monthly)), monthly["pnl_dollars"], color=bar_colors, alpha=0.75)
    ax.set_xticks(range(len(monthly)))
    ax.set_xticklabels(monthly["month"], rotation=45, fontsize=7)
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_ylabel("Monthly P&L ($)")
    profitable = (monthly["pnl_dollars"] > 0).sum()
    ax.set_title(f"Monthly P&L — {best_strat} ({profitable}/{len(monthly)} profitable)")
    ax.grid(True, alpha=0.3, axis="y")

    # 4. Win rate vs Sharpe scatter
    ax = axes[1, 1]
    for strat, s in stats.items():
        ax.scatter(s["wr"], s["sharpe"], s=100, color=strat_colors[strat],
                   zorder=5, edgecolors="black", linewidth=0.5)
        ax.annotate(strat, (s["wr"], s["sharpe"]), fontsize=7,
                    textcoords="offset points", xytext=(5, 5))
    ax.axhline(0, color="gray", lw=0.5, ls="--")
    ax.axvline(0.5, color="gray", lw=0.5, ls="--")
    ax.set_xlabel("Win Rate")
    ax.set_ylabel("Daily Sharpe (ann.)")
    ax.set_title("Win Rate vs Sharpe by Strategy")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "walkforward_equity.png", dpi=150)
    plt.close()
    print(f"  Plot saved: {OUTPUT_DIR / 'walkforward_equity.png'}")

    # ── Best strategy detail plot ──
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    best_s = stats[best_strat]
    fig.suptitle(
        f"0DTE Walk-Forward — Best Strategy: {best_strat}\n"
        f"Cum {best_s['cum_pnl']:,.0f} | WR {best_s['wr']:.0%} | PF {best_s['pf']:.2f} | "
        f"Sharpe {best_s['sharpe']:.2f} | MaxDD {best_s['max_dd']:,.0f}",
        fontsize=12, fontweight="bold",
    )

    bt = best_trades.sort_values("date")

    # Equity curve with drawdown
    ax = axes[0, 0]
    cum = bt["pnl_dollars"].cumsum().values
    ax.plot(range(len(cum)), cum, lw=1.5, color="steelblue")
    ax.fill_between(range(len(cum)), cum, alpha=0.15, color="steelblue")
    ax.axhline(0, color="gray", lw=0.5, ls="--")
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Cumulative P&L ($)")
    ax.set_title("Equity Curve")
    ax.grid(True, alpha=0.3)

    # Drawdown
    ax = axes[0, 1]
    hwm = np.maximum.accumulate(cum)
    dd = cum - hwm
    ax.fill_between(range(len(dd)), dd, 0, alpha=0.5, color="crimson")
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Drawdown ($)")
    ax.set_title(f"Drawdown (max ${best_s['max_dd']:,.0f})")
    ax.grid(True, alpha=0.3)

    # P&L distribution
    ax = axes[1, 0]
    ax.hist(bt["pnl_dollars"], bins=40, alpha=0.7, color="steelblue", edgecolor="white")
    ax.axvline(0, color="gray", lw=1)
    ax.axvline(bt["pnl_dollars"].mean(), color="orange", lw=2, ls="--",
               label=f"Mean: ${bt['pnl_dollars'].mean():.0f}")
    ax.set_xlabel("P&L per trade ($)")
    ax.set_title("Trade P&L Distribution")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # P&L vs model confidence
    ax = axes[1, 1]
    sc = ax.scatter(bt["p_big"], bt["pnl_dollars"],
                    c=bt["directional_correct"].astype(float),
                    cmap="RdYlGn", alpha=0.5, s=15, vmin=0, vmax=1)
    ax.axhline(0, color="gray", lw=0.5, ls="--")
    ax.set_xlabel("P(big move)")
    ax.set_ylabel("P&L ($)")
    ax.set_title("P&L vs Model Confidence (green=dir correct)")
    plt.colorbar(sc, ax=ax, label="Directional Correct")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "walkforward_detail.png", dpi=150)
    plt.close()
    print(f"  Plot saved: {OUTPUT_DIR / 'walkforward_detail.png'}")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="0DTE Walk-Forward Backtest")
    parser.add_argument("--session", choices=["am", "pm", "both"], default="both")
    parser.add_argument("--train-months", type=int, default=6)
    args = parser.parse_args()

    sys.stdout = os.fdopen(sys.stdout.fileno(), "w", buffering=1)

    print("=" * 70)
    print("  0DTE Walk-Forward Backtest — Actual Option Prices")
    print("=" * 70)
    t0 = tm.time()

    sessions = []
    if args.session in ("am", "both"):
        sessions.append(("AM", AM_PRED_MIN))
    if args.session in ("pm", "both"):
        sessions.append(("PM", PM_PRED_MIN))

    all_predictions = []
    for session_name, pred_min in sessions:
        hr, mn = pred_min // 60, pred_min % 60
        print(f"\n  Building dataset @ {hr}:{mn:02d} ({session_name})...")
        df = build_dataset(pred_time_min=pred_min, verbose=False)
        if len(df) < 50:
            print(f"    Only {len(df)} days — skipping")
            continue
        print(f"    {len(df)} days, {df['is_big_move'].sum()} big moves "
              f"({df['is_big_move'].mean()*100:.1f}%)")

        print(f"\n  Walk-forward training ({args.train_months}-month window)...")
        preds = walk_forward_train_predict(
            df, pred_time_min=pred_min, train_months=args.train_months,
        )
        print(f"    {len(preds)} OOS predictions")
        all_predictions.extend(preds)

    if not all_predictions:
        print("  No predictions generated. Check data availability.")
        return

    print(f"\n  Total OOS predictions: {len(all_predictions)}")
    print(f"  Simulating {len(EXIT_STRATEGIES)} exit strategies...")

    trades_df = simulate_trades(all_predictions, EXIT_STRATEGIES)

    if trades_df.empty:
        print("  No trades simulated. Check chain data availability.")
        return

    # Save trade log
    csv_path = OUTPUT_DIR / "walkforward_trades.csv"
    trades_df.to_csv(csv_path, index=False)
    print(f"  Trade log saved: {csv_path}")

    # Compute and print stats
    stats = compute_stats(trades_df)
    print_comparison(stats)

    # Plots
    print("\n  Generating plots...")
    plot_results(trades_df, stats)

    # Per-session breakdown
    for session in trades_df["session"].unique():
        session_trades = trades_df[trades_df["session"] == session]
        session_stats = compute_stats(session_trades)
        print(f"\n  ── {session} Session Only ──")
        print_comparison(session_stats)

    # ── Confidence-filtered analysis ──
    print("\n" + "=" * 100)
    print("  CONFIDENCE-FILTERED ANALYSIS (hold_to_expiry only)")
    print("=" * 100)
    analyze_confidence_filters(trades_df)

    # ── Straddle backtest ──
    print("\n" + "=" * 100)
    print("  STRADDLE BACKTEST (non-directional)")
    print("=" * 100)
    straddle_df = simulate_straddles(all_predictions)
    if not straddle_df.empty:
        straddle_stats = compute_stats(straddle_df)
        print_comparison(straddle_stats)

        # Confidence-filtered straddles
        print("\n  ── Straddles filtered by P(big) ──")
        analyze_confidence_filters(straddle_df)

        # Save
        straddle_df.to_csv(OUTPUT_DIR / "walkforward_straddles.csv", index=False)
        print(f"  Straddle log saved: {OUTPUT_DIR / 'walkforward_straddles.csv'}")

        # Combined plot
        plot_straddle_results(straddle_df)

    elapsed = tm.time() - t0
    print(f"\n  Total time: {elapsed:.0f}s")


# ─── Confidence-Filtered Analysis ────────────────────────────────────────────

def analyze_confidence_filters(trades_df: pd.DataFrame):
    """Analyze performance at different confidence thresholds."""
    # Use hold_to_expiry trades only (or all if no strategy column filtering needed)
    if "strategy" in trades_df.columns:
        base = trades_df[trades_df["strategy"] == trades_df["strategy"].iloc[0]].copy()
    else:
        base = trades_df.copy()

    print(f"\n  ── Filter by P(big move) threshold ──")
    print(f"  {'Threshold':>10} {'Trades':>7} {'WR':>6} {'AvgP&L':>8} {'CumP&L':>10} "
          f"{'PF':>6} {'Sharpe':>7} {'DirAcc':>7}")
    print("  " + "─" * 70)

    for thresh in [0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
        filtered = base[base["p_big"] >= thresh]
        if len(filtered) < 10:
            continue
        pnl = filtered["pnl_dollars"].values
        gw = pnl[pnl > 0].sum() if (pnl > 0).any() else 0
        gl = abs(pnl[pnl <= 0].sum()) if (pnl <= 0).any() else 0.001
        daily_pnl = filtered.groupby("date")["pnl_dollars"].sum().values
        sharpe = daily_pnl.mean() / daily_pnl.std() * np.sqrt(252) if daily_pnl.std() > 0 else 0
        dir_acc = filtered["directional_correct"].mean()
        print(f"  {thresh:>10.2f} {len(pnl):>7} {(pnl>0).mean():>5.0%} ${pnl.mean():>6.0f} "
              f"${pnl.sum():>9,.0f} {gw/gl:>6.2f} {sharpe:>7.2f} {dir_acc:>6.0%}")

    print(f"\n  ── Filter by |pred_ret| magnitude ──")
    print(f"  {'MinAbsRet':>10} {'Trades':>7} {'WR':>6} {'AvgP&L':>8} {'CumP&L':>10} "
          f"{'PF':>6} {'Sharpe':>7} {'DirAcc':>7}")
    print("  " + "─" * 70)

    for thresh in [0.0, 0.10, 0.20, 0.30, 0.50, 0.75, 1.00]:
        filtered = base[base["pred_ret"].abs() >= thresh]
        if len(filtered) < 10:
            continue
        pnl = filtered["pnl_dollars"].values
        gw = pnl[pnl > 0].sum() if (pnl > 0).any() else 0
        gl = abs(pnl[pnl <= 0].sum()) if (pnl <= 0).any() else 0.001
        daily_pnl = filtered.groupby("date")["pnl_dollars"].sum().values
        sharpe = daily_pnl.mean() / daily_pnl.std() * np.sqrt(252) if daily_pnl.std() > 0 else 0
        dir_acc = filtered["directional_correct"].mean()
        print(f"  {thresh:>10.2f} {len(pnl):>7} {(pnl>0).mean():>5.0%} ${pnl.mean():>6.0f} "
              f"${pnl.sum():>9,.0f} {gw/gl:>6.2f} {sharpe:>7.2f} {dir_acc:>6.0%}")

    # Regime analysis: high vs low vol days
    print(f"\n  ── By actual move magnitude (regime proxy) ──")
    print(f"  {'AbsRetBin':>12} {'Trades':>7} {'WR':>6} {'AvgP&L':>8} {'CumP&L':>10} {'DirAcc':>7}")
    print("  " + "─" * 55)

    bins = [(0, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 1.5), (1.5, 10)]
    for lo, hi in bins:
        filtered = base[(base["actual_ret"].abs() >= lo) & (base["actual_ret"].abs() < hi)]
        if len(filtered) < 5:
            continue
        pnl = filtered["pnl_dollars"].values
        dir_acc = filtered["directional_correct"].mean()
        label = f"[{lo:.2f},{hi:.2f})"
        print(f"  {label:>12} {len(pnl):>7} {(pnl>0).mean():>5.0%} ${pnl.mean():>6.0f} "
              f"${pnl.sum():>9,.0f} {dir_acc:>6.0%}")


# ─── Straddle Simulation ─────────────────────────────────────────────────────

def get_straddle_entry(
    d: date,
    pred_time_min: int,
    chain: pd.DataFrame,
    meta: dict,
    und: pd.DataFrame,
) -> dict | None:
    """Get ATM straddle entry: buy ATM call + ATM put.

    Returns dict with: atm_strike, call_entry, put_entry, straddle_debit,
    call_bars, put_bars, entry_idx, spy_price
    """
    if chain.empty or not meta:
        return None

    strikes = sorted(meta.get("strikes", []))
    if not strikes:
        return None

    pred_t = time(pred_time_min // 60, pred_time_min % 60)
    und_at_t = und[und["ts"].dt.time <= pred_t]
    if len(und_at_t) < 5:
        return None
    spy_price = float(und_at_t.iloc[-1]["c"])

    atm = min(strikes, key=lambda s: abs(s - spy_price))

    call_bars = chain[(chain["strike"] == atm) & (chain["cp"] == "C")].copy()
    put_bars = chain[(chain["strike"] == atm) & (chain["cp"] == "P")].copy()

    if call_bars.empty or put_bars.empty:
        return None

    call_bars = call_bars.sort_values("ts").reset_index(drop=True)
    put_bars = put_bars.sort_values("ts").reset_index(drop=True)

    entry_mask = call_bars["ts"].dt.time <= pred_t
    if entry_mask.sum() == 0:
        return None
    entry_idx = int(entry_mask.sum()) - 1

    call_entry = float(call_bars.iloc[entry_idx]["c"])
    put_entry = float(put_bars.iloc[entry_idx]["c"])
    straddle_debit = call_entry + put_entry

    if straddle_debit <= 0.05:
        return None

    return {
        "atm_strike": atm,
        "call_entry": call_entry,
        "put_entry": put_entry,
        "straddle_debit": straddle_debit,
        "call_bars": call_bars,
        "put_bars": put_bars,
        "entry_idx": entry_idx,
        "spy_price": spy_price,
    }


def simulate_straddles(predictions: list[dict]) -> pd.DataFrame:
    """Simulate ATM straddle trades using actual option prices.

    Straddle strategies tested:
    - hold_to_expiry: let both legs expire
    - tp_50/tp_100: close when straddle value gains 50%/100% over debit
    - time_60/time_120: close after N minutes
    """
    STRADDLE_STRATEGIES = {
        "straddle_hold":    {},
        "straddle_tp50":    {"take_profit_pct": 0.50},
        "straddle_tp100":   {"take_profit_pct": 1.00},
        "straddle_tp30":    {"take_profit_pct": 0.30},
        "straddle_sl30":    {"stop_loss_pct": 0.30},
        "straddle_tp50_sl30": {"take_profit_pct": 0.50, "stop_loss_pct": 0.30},
        "straddle_time60":  {"time_exit_min": 60},
        "straddle_time120": {"time_exit_min": 120},
    }

    all_trades = []
    skipped = 0
    n_preds = len(predictions)

    for idx, pred in enumerate(predictions):
        d = pred["date"]
        if isinstance(d, np.datetime64):
            d = pd.Timestamp(d).date()

        if (idx + 1) % 100 == 0 or idx == 0:
            print(f"    Straddle sim {idx+1}/{n_preds}: {d}")

        chain = load_chain(d)
        meta = load_chain_meta(d)
        und = load_underlying(d)

        if chain.empty or not meta or und.empty:
            skipped += 1
            continue

        entry = get_straddle_entry(d, pred["pred_time_min"], chain, meta, und)
        if entry is None:
            skipped += 1
            continue

        spy_close = float(und.iloc[-1]["c"])

        for strat_name, strat_params in STRADDLE_STRATEGIES.items():
            exit_result = scan_straddle_exit(
                call_bars=entry["call_bars"],
                put_bars=entry["put_bars"],
                straddle_debit=entry["straddle_debit"],
                atm_strike=entry["atm_strike"],
                strategy=strat_params,
                entry_idx=entry["entry_idx"],
                spy_close=spy_close,
            )

            pnl_raw = exit_result["exit_value"] - entry["straddle_debit"]
            pnl_dollars = pnl_raw * 100

            # Friction: straddle has 4 legs (buy call, buy put, sell call, sell put)
            if exit_result["exit_reason"] == "expiry":
                friction = ENTRY_FRICTION * 2  # 2 legs entry, no exit
            else:
                friction = ENTRY_FRICTION * 2 + EXIT_FRICTION * 2  # round-trip

            pnl_net = pnl_dollars - friction

            all_trades.append({
                "date": d,
                "session": pred["session"],
                "strategy": strat_name,
                "direction": "straddle",
                "p_big": pred["p_big"],
                "p_up": pred["p_up"],
                "p_down": pred["p_down"],
                "pred_ret": pred["pred_ret"],
                "actual_ret": pred["actual_ret"],
                "spy_entry": entry["spy_price"],
                "spy_close": spy_close,
                "long_strike": entry["atm_strike"],
                "short_strike": entry["atm_strike"],
                "spread_width": 999,  # unlimited for straddle
                "entry_debit": entry["straddle_debit"],
                "exit_value": exit_result["exit_value"],
                "exit_reason": exit_result["exit_reason"],
                "exit_time": exit_result["exit_time"],
                "pnl_raw": pnl_raw,
                "pnl_dollars": pnl_net,
                "friction": friction,
                "directional_correct": True,  # N/A for straddle
            })

    print(f"    Straddle: {len(all_trades)} trades ({skipped} days skipped)")
    return pd.DataFrame(all_trades)


def scan_straddle_exit(
    call_bars: pd.DataFrame,
    put_bars: pd.DataFrame,
    straddle_debit: float,
    atm_strike: float,
    strategy: dict,
    entry_idx: int,
    spy_close: float | None = None,
) -> dict:
    """Scan straddle value from entry forward, apply exit rules."""
    n_bars = min(len(call_bars), len(put_bars))

    for i in range(entry_idx + 1, n_bars):
        call_c = float(call_bars.iloc[i]["c"])
        put_c = float(put_bars.iloc[i]["c"])
        straddle_val = call_c + put_c
        pnl = straddle_val - straddle_debit

        # Take profit (as % of debit)
        if "take_profit_pct" in strategy:
            if pnl >= straddle_debit * strategy["take_profit_pct"]:
                return {
                    "exit_idx": i,
                    "exit_value": straddle_val,
                    "exit_reason": "tp",
                    "exit_time": call_bars.iloc[i]["ts"],
                }

        # Stop loss (as % of debit)
        if "stop_loss_pct" in strategy:
            if pnl <= -straddle_debit * strategy["stop_loss_pct"]:
                return {
                    "exit_idx": i,
                    "exit_value": straddle_val,
                    "exit_reason": "sl",
                    "exit_time": call_bars.iloc[i]["ts"],
                }

        # Time exit
        if "time_exit_min" in strategy:
            mins_held = i - entry_idx
            if mins_held >= strategy["time_exit_min"]:
                return {
                    "exit_idx": i,
                    "exit_value": straddle_val,
                    "exit_reason": "time",
                    "exit_time": call_bars.iloc[i]["ts"],
                }

    # Expiry: straddle value = |SPY_close - ATM_strike|
    if spy_close is not None:
        call_intrinsic = max(0, spy_close - atm_strike)
        put_intrinsic = max(0, atm_strike - spy_close)
        expiry_value = call_intrinsic + put_intrinsic
    else:
        expiry_value = straddle_val if n_bars > entry_idx + 1 else 0.0

    return {
        "exit_idx": n_bars - 1,
        "exit_value": expiry_value,
        "exit_reason": "expiry",
        "exit_time": call_bars.iloc[-1]["ts"] if len(call_bars) > 0 else None,
    }


def plot_straddle_results(straddle_df: pd.DataFrame):
    """Plot straddle backtest results."""
    stats = compute_stats(straddle_df)
    sorted_strats = sorted(stats.items(), key=lambda x: x[1]["cum_pnl"], reverse=True)
    best_strat = sorted_strats[0][0] if sorted_strats else None

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    colors = plt.cm.tab10(np.linspace(0, 1, len(stats)))
    strat_colors = {s: colors[i] for i, s in enumerate(stats.keys())}

    # 1. Equity curves
    ax = axes[0, 0]
    for strat, s in sorted_strats:
        t = straddle_df[straddle_df["strategy"] == strat].sort_values("date")
        cum = t["pnl_dollars"].cumsum().values
        lw = 2.5 if strat == best_strat else 1.0
        alpha = 1.0 if strat == best_strat else 0.5
        ax.plot(range(len(cum)), cum, lw=lw, alpha=alpha,
                color=strat_colors[strat], label=f"{strat} ({s['cum_pnl']:,.0f})")
    ax.axhline(0, color="gray", lw=0.5, ls="--")
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Cumulative P&L")
    ax.set_title("Straddle Equity Curves")
    ax.legend(fontsize=7, loc="best")
    ax.grid(True, alpha=0.3)

    # 2. Strategy comparison
    ax = axes[0, 1]
    names = [s[0] for s in sorted_strats]
    vals = [s[1]["cum_pnl"] for s in sorted_strats]
    bar_colors = ["forestgreen" if v > 0 else "crimson" for v in vals]
    ax.barh(range(len(names)), vals, color=bar_colors, alpha=0.75)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.axvline(0, color="gray", lw=0.5)
    ax.set_xlabel("Cumulative P&L")
    ax.set_title("Straddle Strategy Ranking")
    ax.grid(True, alpha=0.3, axis="x")

    # 3. Straddle P&L vs P(big) — does confidence help?
    ax = axes[1, 0]
    best_t = straddle_df[straddle_df["strategy"] == best_strat] if best_strat else straddle_df
    sc = ax.scatter(best_t["p_big"], best_t["pnl_dollars"],
                    c=best_t["actual_ret"].abs(), cmap="YlOrRd", alpha=0.5, s=15)
    ax.axhline(0, color="gray", lw=0.5, ls="--")
    ax.set_xlabel("P(big move)")
    ax.set_ylabel("Straddle P&L")
    ax.set_title(f"Straddle P&L vs Confidence ({best_strat})")
    plt.colorbar(sc, ax=ax, label="|Actual Return| %")
    ax.grid(True, alpha=0.3)

    # 4. Filtered equity: only trade when p_big > threshold
    ax = axes[1, 1]
    if best_strat:
        bt = straddle_df[straddle_df["strategy"] == best_strat].sort_values("date")
        for thresh in [0.0, 0.15, 0.25, 0.35, 0.50]:
            filtered = bt[bt["p_big"] >= thresh]
            if len(filtered) < 10:
                continue
            cum = filtered["pnl_dollars"].cumsum().values
            n = len(filtered)
            cum_pnl = filtered["pnl_dollars"].sum()
            ax.plot(range(len(cum)), cum, lw=1.5,
                    label=f"p_big>={thresh:.2f} (n={n}, cum={cum_pnl:,.0f})")
    ax.axhline(0, color="gray", lw=0.5, ls="--")
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Cumulative P&L")
    ax.set_title("Straddle with Confidence Filter")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "walkforward_straddles.png", dpi=150)
    plt.close()
    print(f"  Plot saved: {OUTPUT_DIR / 'walkforward_straddles.png'}")


if __name__ == "__main__":
    main()
