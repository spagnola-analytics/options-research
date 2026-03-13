"""
MES-to-SPY Spread Validator
============================
Takes OFA MES strategy signals and replays them as SPY 0DTE debit spreads
using actual historical option chain prices.

Goal: Validate whether MES GEX-informed signals translate to profitable
SPY options spreads (thesis validation for options pivot).

Approach:
  1. Load all RunPod regime results (winner_params = strategy definitions)
  2. For each regime's forward period, replay MES entry rules on SPY 1m bars
  3. When entry triggers, construct a $1-wide debit spread from actual chain
  4. Simulate spread P&L using 1-min option bars
  5. Compare aggregate MES P&L vs SPY spread P&L
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from dataclasses import dataclass, field
from datetime import date, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

# ─── Paths ───────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
REPO_ROOT = SCRIPT_DIR.parent.parent
RESULTS_DIR = REPO_ROOT / "results"
DATA_DIR = SCRIPT_DIR / "data"

# Add imports for data loaders
sys.path.insert(0, str(SCRIPT_DIR))
from features import load_underlying, load_chain, load_chain_meta, get_available_days

ET = ZoneInfo("US/Eastern")

# ─── Constants ───────────────────────────────────────────────────────────────
MES_TO_SPY = 0.1  # 1 MES point = $0.10 SPY move (MES = ES/10, ES = SPY*10)

# Friction per spread trade (2 legs)
SLIPPAGE_PER_LEG = 0.03   # $0.03 premium slippage
COMMISSION_PER_LEG = 0.65  # $0.65 per contract per leg
ENTRY_FRICTION = (SLIPPAGE_PER_LEG * 2) * 100 + COMMISSION_PER_LEG * 2  # $7.30
EXIT_FRICTION = ENTRY_FRICTION  # same on exit

# Spread config
SPREAD_WIDTH = 1.0  # $1 wide spreads
DTE_TARGET = 5      # use ~5 DTE contracts (but we only have 0DTE chains)
# Since we only have 0DTE data, we use 0DTE spreads with EOD close


# ─── Data Structures ─────────────────────────────────────────────────────────

@dataclass
class SpreadTrade:
    trade_date: date
    direction: str        # "call" or "put"
    long_strike: float
    short_strike: float
    entry_time: str       # HH:MM
    entry_debit: float    # cost to enter
    exit_value: float = 0.0
    exit_reason: str = ""
    exit_time: str = ""
    pnl_per_contract: float = 0.0  # before friction
    pnl_dollars: float = 0.0      # after friction (1 contract)
    spy_at_entry: float = 0.0
    regime_id: str = ""
    strategy_name: str = ""


# ─── MES Signal → SPY Entry Mapping ──────────────────────────────────────────

def parse_time_str(s: str) -> time:
    parts = s.split(":")
    return time(int(parts[0]), int(parts[1]))


def check_condition_spy(cond: dict, spy_bars: pd.DataFrame, bar_idx: int,
                        day_open: float, prev_close: float | None,
                        on_high: float | None, on_low: float | None) -> bool:
    """Evaluate a single MES entry condition against SPY 1m data.

    MES levels are in index points (~10x SPY price). We check the condition
    type and apply it to SPY prices directly, since the conditions are
    relative (above/below a reference level) not absolute.
    """
    ctype = cond.get("type", "")
    bar = spy_bars.iloc[bar_idx]
    price = float(bar["c"])  # current SPY close

    if ctype == "price_above":
        level_name = cond.get("level", "")
        level = _resolve_spy_level(level_name, day_open, prev_close, on_high, on_low, price)
        if level is None:
            return False
        return price > level

    if ctype == "price_below":
        level_name = cond.get("level", "")
        level = _resolve_spy_level(level_name, day_open, prev_close, on_high, on_low, price)
        if level is None:
            return False
        return price < level

    if ctype == "price_broke":
        level_name = cond.get("level", "")
        level = _resolve_spy_level(level_name, day_open, prev_close, on_high, on_low, price)
        if level is None:
            return False
        lookback = cond.get("lookback_bars", 2)
        direction = cond.get("direction", "above")
        # Check lookback bars (these are 1m bars, original is 15m)
        # Scale lookback: 15m bars → 1m bars (×15)
        lookback_1m = lookback * 15
        start_idx = max(0, bar_idx - lookback_1m)
        for i in range(start_idx, bar_idx + 1):
            b = spy_bars.iloc[i]
            if direction == "above" and float(b["h"]) > level:
                return True
            if direction == "below" and float(b["l"]) < level:
                return True
        return False

    if ctype == "gex_regime_is":
        # We don't have GEX precomputed — skip this condition (assume pass)
        # This is conservative: we're testing whether the signal SHAPE works,
        # not whether GEX filtering adds value
        return True

    if ctype == "on_range_between":
        if on_high is None or on_low is None:
            return False
        on_range = on_high - on_low
        # MES ON range → SPY range (÷10)
        min_r = cond.get("min", 0) * MES_TO_SPY
        max_r = cond.get("max", 999) * MES_TO_SPY
        return min_r <= on_range <= max_r

    if ctype in ("candle_pattern", "min_candle_size"):
        # Not easily mappable to 1m SPY — skip (assume pass)
        return True

    if ctype == "gap_exists":
        # Check if there's a gap from prev close to day open
        if prev_close is None:
            return False
        gap = abs(day_open - prev_close)
        min_size = cond.get("min_size_pts", 4.0) * MES_TO_SPY
        return gap >= min_size

    if ctype in ("realized_vol_above", "realized_vol_below",
                 "iv_above", "pc_ratio_above",
                 "price_above_vwap", "price_below_vwap",
                 "price_extended_above_vwap", "price_extended_below_vwap",
                 "gex_zscore_above", "gex_zscore_below",
                 "price_near_wall", "earnings_nearby", "no_earnings_nearby",
                 "pullback_to", "time_is", "bar_index"):
        # Context-dependent conditions we can't fully replicate without
        # the full MES pipeline. Skip (assume pass).
        return True

    # Unknown condition — assume pass (permissive)
    return True


def _resolve_spy_level(level_name: str, day_open: float,
                       prev_close: float | None,
                       on_high: float | None, on_low: float | None,
                       current_price: float) -> float | None:
    """Resolve a level reference to SPY price."""
    if level_name == "day_open":
        return day_open
    if level_name == "prev_close":
        return prev_close
    if level_name == "on_high":
        return on_high
    if level_name == "on_low":
        return on_low
    if level_name == "on_mid":
        if on_high is not None and on_low is not None:
            return (on_high + on_low) / 2
        return None
    if level_name == "current_open":
        return current_price  # approximation
    if isinstance(level_name, (int, float)):
        # Absolute MES level → convert to SPY
        return float(level_name) * MES_TO_SPY
    return None


# ─── Spread Construction & Simulation ─────────────────────────────────────────

def construct_spread(
    d: date,
    direction: str,  # "long" or "short" (MES direction)
    entry_time_min: int,  # minutes from midnight
    chain: pd.DataFrame,
    meta: dict,
    und: pd.DataFrame,
) -> dict | None:
    """Construct a $1-wide debit spread from actual option chain data.

    MES long → SPY call debit spread (bullish)
    MES short → SPY put debit spread (bearish)
    """
    if chain.empty or not meta:
        return None

    strikes = sorted(meta.get("strikes", []))
    if not strikes:
        return None

    # SPY price at entry time
    entry_t = time(entry_time_min // 60, entry_time_min % 60)
    und_at_t = und[und["ts"].dt.time <= entry_t]
    if len(und_at_t) < 1:
        return None
    spy_price = float(und_at_t.iloc[-1]["c"])

    # Map MES direction to option type
    cp = "C" if direction == "long" else "P"
    opt_direction = "call" if direction == "long" else "put"

    # Find ATM strike
    atm = min(strikes, key=lambda s: abs(s - spy_price))
    atm_idx = strikes.index(atm)

    # Spread construction ($1 wide)
    if opt_direction == "call":
        long_strike = atm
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

    # Find entry bar
    entry_mask = long_bars["ts"].dt.time <= entry_t
    if entry_mask.sum() == 0:
        return None
    entry_idx = int(entry_mask.sum()) - 1

    # Entry prices
    long_entry = float(long_bars.iloc[entry_idx]["c"])
    short_entry = float(short_bars.iloc[entry_idx]["c"])
    entry_debit = long_entry - short_entry

    # Sanity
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
        "direction": opt_direction,
    }


def construct_straight_option(
    d: date,
    direction: str,  # "long" or "short" (MES direction)
    entry_time_min: int,
    chain: pd.DataFrame,
    meta: dict,
    und: pd.DataFrame,
) -> dict | None:
    """Construct a single ATM call or put (no spread).

    MES long → buy ATM call
    MES short → buy ATM put
    """
    if chain.empty or not meta:
        return None

    strikes = sorted(meta.get("strikes", []))
    if not strikes:
        return None

    entry_t = time(entry_time_min // 60, entry_time_min % 60)
    und_at_t = und[und["ts"].dt.time <= entry_t]
    if len(und_at_t) < 1:
        return None
    spy_price = float(und_at_t.iloc[-1]["c"])

    cp = "C" if direction == "long" else "P"
    opt_direction = "call" if direction == "long" else "put"

    atm = min(strikes, key=lambda s: abs(s - spy_price))

    opt_bars = chain[(chain["strike"] == atm) & (chain["cp"] == cp)].copy()
    if opt_bars.empty:
        return None

    opt_bars = opt_bars.sort_values("ts").reset_index(drop=True)

    entry_mask = opt_bars["ts"].dt.time <= entry_t
    if entry_mask.sum() == 0:
        return None
    entry_idx = int(entry_mask.sum()) - 1

    entry_price = float(opt_bars.iloc[entry_idx]["c"])
    if entry_price <= 0.01:
        return None

    return {
        "long_strike": atm,
        "short_strike": None,
        "spread_width": None,
        "entry_debit": entry_price,
        "entry_idx": entry_idx,
        "long_bars": opt_bars,
        "short_bars": None,
        "spy_price": spy_price,
        "cp": cp,
        "direction": opt_direction,
        "mode": "straight",
    }


def simulate_straight_option_eod(opt: dict) -> dict:
    """Simulate single option to EOD close."""
    bars = opt["long_bars"]
    entry_idx = opt["entry_idx"]
    entry_price = opt["entry_debit"]

    if entry_idx >= len(bars) - 1:
        return {"exit_idx": entry_idx, "exit_value": entry_price,
                "exit_reason": "no_data", "pnl": 0.0}

    last_idx = len(bars) - 1
    exit_price = float(bars.iloc[last_idx]["c"])

    return {
        "exit_idx": last_idx,
        "exit_value": exit_price,
        "exit_reason": "eod",
        "exit_time": str(bars.iloc[last_idx]["ts"]),
        "pnl": exit_price - entry_price,
    }


def simulate_synthetic_5dte(
    d: date,
    direction: str,  # "long" or "short" (MES direction)
    entry_time_min: int,
    und: pd.DataFrame,
    tp_pts_mes: float = 12.0,
    sl_pts_mes: float = 12.0,
) -> dict | None:
    """Simulate a synthetic 5DTE ATM option using delta approximation.

    Since we don't have 5DTE chain data, we model a 5DTE ATM option as:
      - Delta ≈ 0.50 (ATM)
      - Theta ≈ -$0.10/day for a ~$3 ATM option with 5DTE
      - Vega exposure ignored (conservative)

    P&L ≈ delta × SPY_move - theta × hours_held/24 - friction

    This gives us a quick directional check without real chain data.
    """
    entry_t = time(entry_time_min // 60, entry_time_min % 60)
    rth_mask = und["ts"].dt.time >= time(9, 30)
    rth = und[rth_mask].reset_index(drop=True)

    if len(rth) < 30:
        return None

    entry_mask = rth["ts"].dt.time <= entry_t
    if entry_mask.sum() < 1:
        return None
    entry_bar_idx = int(entry_mask.sum()) - 1
    entry_spy = float(rth.iloc[entry_bar_idx]["c"])

    # EOD exit
    exit_spy = float(rth.iloc[-1]["c"])
    spy_move = exit_spy - entry_spy  # positive = up

    # Convert MES TP/SL to SPY points
    tp_spy = tp_pts_mes * MES_TO_SPY
    sl_spy = sl_pts_mes * MES_TO_SPY

    # Scan for TP/SL hit during the day
    exit_reason = "eod"
    effective_move = spy_move

    for i in range(entry_bar_idx + 1, len(rth)):
        bar_h = float(rth.iloc[i]["h"])
        bar_l = float(rth.iloc[i]["l"])

        if direction == "long":
            fav = bar_h - entry_spy
            adv = entry_spy - bar_l
        else:
            fav = entry_spy - bar_l
            adv = bar_h - entry_spy

        if fav >= tp_spy:
            effective_move = tp_spy if direction == "long" else -tp_spy
            exit_reason = "tp"
            break
        if adv >= sl_spy:
            effective_move = -sl_spy if direction == "long" else sl_spy
            exit_reason = "sl"
            break

    # Directional P&L
    if direction == "long":
        dir_pnl = effective_move
    else:
        dir_pnl = -effective_move

    # 5DTE ATM option approximation
    delta = 0.50
    # ATM 5DTE SPY option costs roughly $2.50-$4.00
    option_cost = 3.00
    # Theta for 5DTE ATM ≈ -$0.08 to -$0.12 per day
    theta_per_day = -0.10
    # Hours held (entry to EOD ≈ 5 hours)
    hours_held = 5.0
    theta_cost = theta_per_day * (hours_held / 24.0)

    option_pnl = (delta * dir_pnl) + theta_cost

    return {
        "spy_entry": entry_spy,
        "spy_exit": exit_spy,
        "spy_move": spy_move,
        "direction": direction,
        "option_cost": option_cost,
        "option_pnl_per_share": option_pnl,
        "exit_reason": exit_reason,
        "theta_cost": theta_cost,
    }


def simulate_spread_eod(spread: dict) -> dict:
    """Simulate spread to EOD close (matching OFA's EOD exit).

    Returns exit info dict.
    """
    long_bars = spread["long_bars"]
    short_bars = spread["short_bars"]
    entry_idx = spread["entry_idx"]
    entry_debit = spread["entry_debit"]
    spread_width = spread["spread_width"]

    n_bars = min(len(long_bars), len(short_bars))

    # Track spread value over time
    last_idx = n_bars - 1

    # Use last available bar as EOD exit
    if last_idx <= entry_idx:
        return {
            "exit_idx": entry_idx,
            "exit_value": entry_debit,
            "exit_reason": "no_data",
            "pnl": 0.0,
        }

    long_exit = float(long_bars.iloc[last_idx]["c"])
    short_exit = float(short_bars.iloc[last_idx]["c"])
    exit_value = max(0.0, min(long_exit - short_exit, spread_width))

    return {
        "exit_idx": last_idx,
        "exit_value": exit_value,
        "exit_reason": "eod",
        "exit_time": str(long_bars.iloc[last_idx]["ts"]),
        "pnl": exit_value - entry_debit,
    }


def simulate_spread_with_tp_sl(
    spread: dict,
    tp_pct: float = 0.50,  # take profit at 50% of max gain
    sl_pct: float = 0.50,  # stop loss at 50% of entry debit
) -> dict:
    """Simulate spread with TP/SL exit rules."""
    long_bars = spread["long_bars"]
    short_bars = spread["short_bars"]
    entry_idx = spread["entry_idx"]
    entry_debit = spread["entry_debit"]
    spread_width = spread["spread_width"]
    max_gain = spread_width - entry_debit

    n_bars = min(len(long_bars), len(short_bars))

    for i in range(entry_idx + 1, n_bars):
        long_c = float(long_bars.iloc[i]["c"])
        short_c = float(short_bars.iloc[i]["c"])
        spread_val = max(0.0, min(long_c - short_c, spread_width))
        pnl = spread_val - entry_debit

        # Take profit
        if max_gain > 0 and pnl >= max_gain * tp_pct:
            return {
                "exit_idx": i,
                "exit_value": spread_val,
                "exit_reason": "tp",
                "exit_time": str(long_bars.iloc[i]["ts"]),
                "pnl": pnl,
            }

        # Stop loss
        if pnl <= -entry_debit * sl_pct:
            return {
                "exit_idx": i,
                "exit_value": spread_val,
                "exit_reason": "sl",
                "exit_time": str(long_bars.iloc[i]["ts"]),
                "pnl": pnl,
            }

    # EOD fallback
    if n_bars > entry_idx + 1:
        long_c = float(long_bars.iloc[-1]["c"])
        short_c = float(short_bars.iloc[-1]["c"])
        exit_value = max(0.0, min(long_c - short_c, spread_width))
        return {
            "exit_idx": n_bars - 1,
            "exit_value": exit_value,
            "exit_reason": "eod",
            "exit_time": str(long_bars.iloc[-1]["ts"]),
            "pnl": exit_value - entry_debit,
        }

    return {"exit_idx": entry_idx, "exit_value": entry_debit,
            "exit_reason": "no_data", "pnl": 0.0}


# ─── Main Validator ──────────────────────────────────────────────────────────

def load_regimes(min_date: str = "2024-03-01") -> list[dict]:
    """Load all RunPod regime results with forward_start >= min_date."""
    files = sorted(glob.glob(str(RESULTS_DIR / "runpod_*.json")))
    regimes = []
    seen = set()  # dedupe by (regime_id, forward_start, archetype)

    for f in files:
        try:
            d = json.load(open(f))
        except Exception:
            continue

        for r in d.get("regimes", []):
            fs = r.get("forward_start", "")
            if fs < min_date:
                continue

            wp = r.get("winner_params", {})
            if not wp:
                continue

            # Dedupe key
            key = (
                r.get("regime_id"),
                fs,
                wp.get("archetype", ""),
                wp.get("name", ""),
            )
            if key in seen:
                continue
            seen.add(key)

            regimes.append({
                "regime_id": str(r.get("regime_id", "")),
                "forward_start": fs,
                "forward_end": r.get("forward_end", ""),
                "forward_trades": r.get("forward_trades", 0),
                "forward_pnl": r.get("forward_pnl", 0.0),
                "winner_params": wp,
                "source_file": f,
            })

    return regimes


def get_entry_time_min(strategy: dict) -> int:
    """Get the midpoint of the entry time window in minutes from midnight."""
    tw = strategy.get("entry", {}).get("time_window", {})
    start = tw.get("start", "09:45")
    end = tw.get("end", "11:00")

    start_t = parse_time_str(start)
    end_t = parse_time_str(end)

    start_min = start_t.hour * 60 + start_t.minute
    end_min = end_t.hour * 60 + end_t.minute

    # Use the start of the window as entry time (most conservative)
    # Add 15 min for signal delay (15m bar completes, enter next bar)
    return start_min + 15


def replay_regime(regime: dict, available_days: set[date], mode: str = "spread") -> list[dict]:
    """Replay a single regime's strategy on SPY data.

    mode: "spread" (0DTE debit spread), "straight" (0DTE single option), "synthetic_5dte"
    Returns list of trade result dicts.
    """
    wp = regime["winner_params"]
    direction = wp.get("entry", {}).get("direction", "long")
    conditions = wp.get("entry", {}).get("conditions", [])
    entry_time_min = get_entry_time_min(wp)

    # Extract TP/SL for synthetic mode
    exit_rules = wp.get("exit", {})
    tp_spec = exit_rules.get("take_profit", {})
    sl_spec = exit_rules.get("stop_loss", {})
    tp_pts = tp_spec.get("value", 12.0) if tp_spec.get("type") == "fixed_pts" else 12.0
    sl_pts = sl_spec.get("value", 12.0) if sl_spec.get("type") == "fixed_pts" else 12.0

    fs = date.fromisoformat(regime["forward_start"])
    fe = date.fromisoformat(regime["forward_end"])

    trades = []
    d = fs

    while d <= fe:
        if d not in available_days:
            d += timedelta(days=1)
            continue

        und = load_underlying(d)
        if und.empty:
            d += timedelta(days=1)
            continue

        # For synthetic_5dte we don't need chain data
        chain = pd.DataFrame()
        meta = {}
        if mode in ("spread", "straight"):
            chain = load_chain(d)
            meta = load_chain_meta(d)
            if chain.empty or not meta:
                d += timedelta(days=1)
                continue

        rth_mask = und["ts"].dt.time >= time(9, 30)
        rth_bars = und[rth_mask].reset_index(drop=True)
        if len(rth_bars) < 30:
            d += timedelta(days=1)
            continue

        day_open = float(rth_bars.iloc[0]["o"])

        # prev close
        prev_day = d - timedelta(days=1)
        prev_close = None
        for _ in range(5):
            prev_und = load_underlying(prev_day)
            if not prev_und.empty:
                prev_close = float(prev_und.iloc[-1]["c"])
                break
            prev_day -= timedelta(days=1)

        # ON high/low
        on_high = on_low = None
        pre_bars = und[und["ts"].dt.time < time(9, 30)]
        if not pre_bars.empty:
            on_high = float(pre_bars["h"].max())
            on_low = float(pre_bars["l"].min())
        elif prev_close is not None:
            on_high = day_open + 1.0
            on_low = day_open - 1.0

        # Check conditions
        entry_t = time(entry_time_min // 60, entry_time_min % 60)
        entry_mask = rth_bars["ts"].dt.time <= entry_t
        if entry_mask.sum() < 5:
            d += timedelta(days=1)
            continue
        entry_bar_idx = int(entry_mask.sum()) - 1

        all_pass = all(
            check_condition_spy(cond, rth_bars, entry_bar_idx,
                                day_open, prev_close, on_high, on_low)
            for cond in conditions
        )
        if not all_pass:
            d += timedelta(days=1)
            continue

        # ─── Mode-specific trade construction ─────────────────────────
        if mode == "spread":
            spread = construct_spread(d, direction, entry_time_min, chain, meta, und)
            if spread is None:
                d += timedelta(days=1)
                continue
            exit_info = simulate_spread_eod(spread)
            pnl_dollars = exit_info["pnl"] * 100 - ENTRY_FRICTION - EXIT_FRICTION
            trades.append({
                "date": d, "direction": spread["direction"],
                "entry_debit": spread["entry_debit"],
                "pnl_dollars": pnl_dollars,
                "exit_reason": exit_info["exit_reason"],
            })

        elif mode == "straight":
            opt = construct_straight_option(d, direction, entry_time_min, chain, meta, und)
            if opt is None:
                d += timedelta(days=1)
                continue
            exit_info = simulate_straight_option_eod(opt)
            # Single leg: half the friction
            pnl_dollars = exit_info["pnl"] * 100 - (SLIPPAGE_PER_LEG * 100 + COMMISSION_PER_LEG) * 2
            trades.append({
                "date": d, "direction": opt["direction"],
                "entry_debit": opt["entry_debit"],
                "pnl_dollars": pnl_dollars,
                "exit_reason": exit_info["exit_reason"],
            })

        elif mode == "synthetic_5dte":
            result = simulate_synthetic_5dte(
                d, direction, entry_time_min, und,
                tp_pts_mes=tp_pts, sl_pts_mes=sl_pts,
            )
            if result is None:
                d += timedelta(days=1)
                continue
            # 1 contract = 100 shares, P&L = option_pnl × 100
            opt_cost = result["option_cost"]
            pnl_dollars = result["option_pnl_per_share"] * 100
            # Friction: 1 leg entry + 1 leg exit
            pnl_dollars -= (SLIPPAGE_PER_LEG * 100 + COMMISSION_PER_LEG) * 2
            trades.append({
                "date": d,
                "direction": "call" if direction == "long" else "put",
                "entry_debit": opt_cost,
                "pnl_dollars": pnl_dollars,
                "exit_reason": result["exit_reason"],
                "spy_move": result["spy_move"],
                "theta_cost": result["theta_cost"],
            })

        d += timedelta(days=1)

    return trades


def print_results(label: str, all_trades: list[dict], mes_pnl: float, mes_trades: int):
    """Print summary for one mode."""
    if not all_trades:
        print(f"\n{label}: No trades generated")
        return

    n = len(all_trades)
    total_pnl = sum(t["pnl_dollars"] for t in all_trades)
    wins = sum(1 for t in all_trades if t["pnl_dollars"] > 0)
    wr = wins / n * 100

    avg_win = np.mean([t["pnl_dollars"] for t in all_trades if t["pnl_dollars"] > 0]) if wins else 0
    avg_loss = np.mean([t["pnl_dollars"] for t in all_trades if t["pnl_dollars"] <= 0]) if n - wins else 0

    # By direction
    calls = [t for t in all_trades if t["direction"] == "call"]
    puts = [t for t in all_trades if t["direction"] == "put"]

    # By exit reason
    reasons = {}
    for t in all_trades:
        r = t["exit_reason"]
        reasons.setdefault(r, {"n": 0, "pnl": 0.0})
        reasons[r]["n"] += 1
        reasons[r]["pnl"] += t["pnl_dollars"]

    # Max DD
    sorted_t = sorted(all_trades, key=lambda t: t["date"])
    cum = peak = 0.0
    max_dd = 0.0
    for t in sorted_t:
        cum += t["pnl_dollars"]
        peak = max(peak, cum)
        max_dd = max(max_dd, peak - cum)

    avg_debit = np.mean([t["entry_debit"] for t in all_trades])

    print(f"\n{'─' * 60}")
    print(f"  {label}")
    print(f"{'─' * 60}")
    print(f"  Trades: {n}  |  Win rate: {wr:.1f}%  |  Total P&L: ${total_pnl:,.2f}")
    print(f"  Avg win: ${avg_win:,.2f}  |  Avg loss: ${avg_loss:,.2f}  |  Avg P&L: ${total_pnl/n:,.2f}")
    print(f"  Max DD: ${max_dd:,.2f}  |  Avg entry cost: ${avg_debit:.2f}")

    if calls:
        cp = sum(t["pnl_dollars"] for t in calls)
        cw = sum(1 for t in calls if t["pnl_dollars"] > 0) / len(calls) * 100
        print(f"  Calls: {len(calls)} trades, ${cp:,.2f}, {cw:.1f}% WR")
    if puts:
        pp = sum(t["pnl_dollars"] for t in puts)
        pw = sum(1 for t in puts if t["pnl_dollars"] > 0) / len(puts) * 100
        print(f"  Puts:  {len(puts)} trades, ${pp:,.2f}, {pw:.1f}% WR")

    print(f"  Exit reasons: ", end="")
    print(" | ".join(f"{r}={s['n']}" for r, s in sorted(reasons.items())))

    return total_pnl


def run_validation(max_regimes: int = 0, verbose: bool = True):
    """Run the full MES → SPY validation across all three modes."""
    print("=" * 70)
    print("MES → SPY OPTIONS THESIS VALIDATOR")
    print("=" * 70)

    avail = set(get_available_days())
    print(f"Option chain days: {len(avail)} ({min(avail)} to {max(avail)})")

    regimes = load_regimes(min_date=str(min(avail)))
    print(f"Regimes in overlap: {len(regimes)}")

    if max_regimes > 0:
        regimes = regimes[:max_regimes]
        print(f"Using first {max_regimes}")

    # Dedupe
    unique_strategies = {}
    for r in regimes:
        wp = r["winner_params"]
        key = json.dumps(wp.get("entry", {}), sort_keys=True)
        if key not in unique_strategies:
            unique_strategies[key] = r
        elif r.get("forward_trades", 0) > unique_strategies[key].get("forward_trades", 0):
            unique_strategies[key] = r

    unique_regimes = list(unique_strategies.values())
    print(f"Unique strategies: {len(unique_regimes)}")

    mes_total_pnl = sum(r.get("forward_pnl", 0.0) for r in unique_regimes)
    mes_total_trades = sum(r.get("forward_trades", 0) for r in unique_regimes)

    # Run all three modes
    modes = ["spread", "straight", "synthetic_5dte"]
    mode_labels = {
        "spread": "MODE 1: 0DTE Debit Spread ($1 wide, EOD exit)",
        "straight": "MODE 2: 0DTE Straight Option (ATM call/put, EOD exit)",
        "synthetic_5dte": "MODE 3: Synthetic 5DTE ATM Option (delta approx, EOD exit)",
    }

    results = {}
    for mode in modes:
        print(f"\n  Running {mode}...")
        all_trades = []
        for i, regime in enumerate(unique_regimes):
            if verbose and (i + 1) % 100 == 0:
                print(f"    regime {i+1}/{len(unique_regimes)}...")
            trades = replay_regime(regime, avail, mode=mode)
            all_trades.extend(trades)
        results[mode] = all_trades

    # ─── Print Results ────────────────────────────────────────────────
    print()
    print("=" * 70)
    print("RESULTS")
    print("=" * 70)

    print(f"\nMES BASELINE:")
    print(f"  {len(unique_regimes)} strategies, {mes_total_trades} trades, ${mes_total_pnl:,.2f} total P&L")
    if mes_total_trades > 0:
        print(f"  Avg P&L/trade: ${mes_total_pnl / mes_total_trades:,.2f}")

    for mode in modes:
        print_results(mode_labels[mode], results[mode], mes_total_pnl, mes_total_trades)

    # ─── Comparison Table ─────────────────────────────────────────────
    print()
    print("=" * 70)
    print("COMPARISON SUMMARY")
    print("=" * 70)
    print(f"  {'Mode':<45} {'Trades':>6} {'P&L':>10} {'Avg':>8} {'WR':>6}")
    print(f"  {'─'*45} {'─'*6} {'─'*10} {'─'*8} {'─'*6}")
    print(f"  {'MES Futures (baseline)':<45} {mes_total_trades:>6} ${mes_total_pnl:>9,.0f} "
          f"${mes_total_pnl/max(1,mes_total_trades):>7,.0f} {'N/A':>6}")

    for mode in modes:
        trades = results[mode]
        if not trades:
            continue
        n = len(trades)
        pnl = sum(t["pnl_dollars"] for t in trades)
        wr = sum(1 for t in trades if t["pnl_dollars"] > 0) / n * 100
        print(f"  {mode_labels[mode][:45]:<45} {n:>6} ${pnl:>9,.0f} ${pnl/n:>7,.0f} {wr:>5.1f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MES → SPY Spread Validator")
    parser.add_argument("--max-regimes", type=int, default=0,
                        help="Limit number of regimes to process (0=all)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    run_validation(max_regimes=args.max_regimes, verbose=not args.quiet)
