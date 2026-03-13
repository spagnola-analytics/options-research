"""
0DTE Feature Engineering
========================
Builds feature matrix from cached data for ML prediction.

Features are split into:
- PRE-OPEN features (known before 9:30): overnight gap, prior vol, VIX, calendar
- POST-OPEN features (known at prediction time T): first N min return, options IV/flow

The prediction time T is configurable (default: 10:00 AM, 30 min after open).
We predict the remaining-day move from T to close.

All features use only past data — no lookahead.
"""
from __future__ import annotations
import os, json
from datetime import date, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from bsm import implied_vol, time_to_expiry_intraday

ET = ZoneInfo("US/Eastern")
SCRIPT_DIR = Path(__file__).parent
DATA_DIR = Path(os.environ.get("ZERO_DTE_DATA_DIR", str(SCRIPT_DIR / "data")))
CACHE_UNDERLYING = DATA_DIR / "underlying"
CACHE_OPTIONS = DATA_DIR / "options"
CACHE_VIX = DATA_DIR / "vix_proxy"


def load_underlying(d: date) -> pd.DataFrame:
    """Load cached SPY 1m bars for a day."""
    path = CACHE_UNDERLYING / f"SPY_{d.isoformat()}.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def load_vix_proxy(d: date) -> pd.DataFrame:
    """Load cached UVXY 1m bars for a day."""
    path = CACHE_VIX / f"UVXY_{d.isoformat()}.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def load_chain(d: date) -> pd.DataFrame:
    """Load cached options chain for a day."""
    path = CACHE_OPTIONS / f"chain_{d.isoformat()}.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def load_chain_meta(d: date) -> dict:
    """Load chain metadata (ATM, strikes, etc.)."""
    path = CACHE_OPTIONS / f"chain_{d.isoformat()}_meta.json"
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def get_available_days() -> list[date]:
    """Get all days with underlying data cached."""
    days = []
    for p in sorted(CACHE_UNDERLYING.glob("SPY_*.parquet")):
        d_str = p.stem.replace("SPY_", "")
        days.append(date.fromisoformat(d_str))
    return days


def minutes_from_midnight(t: time) -> float:
    return t.hour * 60 + t.minute


# ─── Feature builders ───

def build_pre_open_features(day_idx: int, days: list[date],
                            underlying_cache: dict[date, pd.DataFrame]) -> dict:
    """Features known before the market opens."""
    d = days[day_idx]
    feat = {}

    # Current day underlying (first bar for gap calc)
    und = underlying_cache.get(d, pd.DataFrame())
    if len(und) < 10:
        return {}

    open_price = und.iloc[0]["o"]

    # Prior day close
    if day_idx == 0:
        return {}
    prev_d = days[day_idx - 1]
    prev_und = underlying_cache.get(prev_d, pd.DataFrame())
    if len(prev_und) < 10:
        return {}
    prev_close = prev_und.iloc[-1]["c"]

    # Gap
    gap = (open_price - prev_close) / prev_close * 100
    feat["gap_pct"] = gap
    feat["gap_abs"] = abs(gap)
    feat["gap_dir"] = 1.0 if gap > 0 else (-1.0 if gap < 0 else 0.0)

    # Prior day return
    prev_open = prev_und.iloc[0]["o"]
    prev_ret = (prev_close - prev_open) / prev_open * 100
    feat["prev_day_ret"] = prev_ret
    feat["prev_day_abs_ret"] = abs(prev_ret)

    # Prior day range (high - low) / open
    prev_h = prev_und["h"].max()
    prev_l = prev_und["l"].min()
    feat["prev_day_range"] = (prev_h - prev_l) / prev_open * 100

    # Realized vol (N-day lookbacks)
    for lookback in [5, 10, 20]:
        if day_idx >= lookback:
            rets = []
            for j in range(day_idx - lookback, day_idx):
                u = underlying_cache.get(days[j], pd.DataFrame())
                if len(u) >= 10:
                    rets.append((u.iloc[-1]["c"] - u.iloc[0]["o"]) / u.iloc[0]["o"])
            if len(rets) >= lookback // 2:
                feat[f"rvol_{lookback}d"] = np.std(rets) * np.sqrt(252) * 100
            else:
                feat[f"rvol_{lookback}d"] = np.nan
        else:
            feat[f"rvol_{lookback}d"] = np.nan

    # Vol of vol (std of daily ranges)
    if day_idx >= 10:
        ranges = []
        for j in range(day_idx - 10, day_idx):
            u = underlying_cache.get(days[j], pd.DataFrame())
            if len(u) >= 10:
                r = (u["h"].max() - u["l"].min()) / u.iloc[0]["o"] * 100
                ranges.append(r)
        if len(ranges) >= 5:
            feat["vol_of_vol_10d"] = np.std(ranges)
        else:
            feat["vol_of_vol_10d"] = np.nan
    else:
        feat["vol_of_vol_10d"] = np.nan

    # Calendar
    feat["dow"] = d.weekday()  # 0=Mon, 4=Fri
    feat["is_friday"] = 1.0 if d.weekday() == 4 else 0.0
    feat["is_monday"] = 1.0 if d.weekday() == 0 else 0.0
    feat["month"] = d.month
    feat["dom"] = d.day  # day of month (for month-end effects)

    # Multi-day momentum
    if day_idx >= 5:
        five_day_rets = []
        for j in range(day_idx - 5, day_idx):
            u = underlying_cache.get(days[j], pd.DataFrame())
            if len(u) >= 10:
                five_day_rets.append((u.iloc[-1]["c"] - u.iloc[0]["o"]) / u.iloc[0]["o"])
        if five_day_rets:
            feat["mom_5d"] = sum(five_day_rets) * 100
            feat["streak"] = sum(1 if r > 0 else -1 for r in five_day_rets)
        else:
            feat["mom_5d"] = np.nan
            feat["streak"] = np.nan
    else:
        feat["mom_5d"] = np.nan
        feat["streak"] = np.nan

    return feat


def build_post_open_features(d: date, pred_time_min: int,
                             und: pd.DataFrame,
                             uvxy: pd.DataFrame,
                             chain: pd.DataFrame,
                             meta: dict) -> dict:
    """Features known at prediction time T (e.g., 10:00 AM = 600 min from midnight)."""
    feat = {}

    # Filter to bars before pred_time
    und_pre = und[und["ts"].dt.time <= time(pred_time_min // 60, pred_time_min % 60)]
    if len(und_pre) < 5:
        return {}

    open_price = und.iloc[0]["o"]
    current_price = und_pre.iloc[-1]["c"]

    # First N minutes return
    elapsed_min = pred_time_min - 570  # 570 = 9:30 in min from midnight
    feat["first_nm_ret"] = (current_price - open_price) / open_price * 100
    feat["first_nm_abs_ret"] = abs(feat["first_nm_ret"])

    # VWAP deviation
    if "vwap" in und_pre.columns:
        vwap = und_pre["vwap"].iloc[-1]
        feat["vwap_dev"] = (current_price - vwap) / vwap * 100
    else:
        # Compute from OHLCV
        typical = (und_pre["h"] + und_pre["l"] + und_pre["c"]) / 3
        vwap = (typical * und_pre["vol"]).sum() / und_pre["vol"].sum() if und_pre["vol"].sum() > 0 else current_price
        feat["vwap_dev"] = (current_price - vwap) / vwap * 100

    # First 30 min range (capped at pred_time to avoid lookahead)
    or_end_min = min(600, pred_time_min)  # 10:00 AM or pred_time, whichever is earlier
    first_30 = und[und["ts"].dt.time <= time(or_end_min // 60, or_end_min % 60)]
    if len(first_30) > 0:
        or_h = first_30["h"].max()
        or_l = first_30["l"].min()
        feat["or_range"] = (or_h - or_l) / open_price * 100
        feat["or_range_vs_rvol"] = feat["or_range"]  # will be combined with rvol later
    else:
        feat["or_range"] = np.nan
        feat["or_range_vs_rvol"] = np.nan

    # Volume profile
    total_vol = und_pre["vol"].sum()
    feat["first_nm_vol"] = total_vol
    feat["vol_acceleration"] = 0.0
    if len(und_pre) >= 10:
        first_half = und_pre.iloc[:len(und_pre)//2]["vol"].sum()
        second_half = und_pre.iloc[len(und_pre)//2:]["vol"].sum()
        if first_half > 0:
            feat["vol_acceleration"] = (second_half - first_half) / first_half

    # Intraday high-low vs direction (is price trending or ranging?)
    feat["intraday_efficiency"] = abs(current_price - open_price) / (und_pre["h"].max() - und_pre["l"].min() + 0.01)

    # UVXY proxy for VIX
    if len(uvxy) > 0:
        uvxy_pre = uvxy[uvxy["ts"].dt.time <= time(pred_time_min // 60, pred_time_min % 60)]
        if len(uvxy_pre) >= 2:
            uvxy_ret = (uvxy_pre.iloc[-1]["c"] - uvxy_pre.iloc[0]["o"]) / uvxy_pre.iloc[0]["o"] * 100
            feat["uvxy_ret"] = uvxy_ret
            feat["uvxy_abs_ret"] = abs(uvxy_ret)
        else:
            feat["uvxy_ret"] = np.nan
            feat["uvxy_abs_ret"] = np.nan
    else:
        feat["uvxy_ret"] = np.nan
        feat["uvxy_abs_ret"] = np.nan

    # ─── Options-derived features ───
    if len(chain) > 0 and meta:
        atm = meta.get("atm", current_price)
        pred_t = time(pred_time_min // 60, pred_time_min % 60)

        # Get options bars at prediction time
        chain_at_t = chain[chain["ts"].dt.time <= pred_t]
        if len(chain_at_t) > 0:
            # Latest bar per contract
            latest = chain_at_t.sort_values("ts").groupby(["strike", "cp"]).last().reset_index()

            # Compute IV for ATM options
            atm_calls = latest[(latest["cp"] == "C") & (abs(latest["strike"] - current_price) <= 3)]
            atm_puts = latest[(latest["cp"] == "P") & (abs(latest["strike"] - current_price) <= 3)]

            # Time to expiry
            T_minutes = minutes_from_midnight(pred_t)
            T_years = time_to_expiry_intraday(np.array([T_minutes]))[0]
            r = 0.05  # approximate risk-free rate

            if len(atm_calls) > 0:
                # Use mid of close prices as option price
                c_prices = atm_calls["c"].values
                c_strikes = atm_calls["strike"].values
                c_iv = implied_vol(c_prices, np.full_like(c_prices, current_price),
                                   c_strikes, np.full_like(c_prices, T_years), r,
                                   np.ones_like(c_prices))
                valid_iv = c_iv[np.isfinite(c_iv)]
                if len(valid_iv) > 0:
                    feat["atm_call_iv"] = float(np.median(valid_iv))
                else:
                    feat["atm_call_iv"] = np.nan
            else:
                feat["atm_call_iv"] = np.nan

            if len(atm_puts) > 0:
                p_prices = atm_puts["c"].values  # 'c' = close price of option bar
                p_strikes = atm_puts["strike"].values
                p_iv = implied_vol(p_prices, np.full_like(p_prices, current_price),
                                   p_strikes, np.full_like(p_prices, T_years), r,
                                   -np.ones_like(p_prices))
                valid_iv = p_iv[np.isfinite(p_iv)]
                if len(valid_iv) > 0:
                    feat["atm_put_iv"] = float(np.median(valid_iv))
                else:
                    feat["atm_put_iv"] = np.nan
            else:
                feat["atm_put_iv"] = np.nan

            # IV skew: OTM put IV vs OTM call IV
            otm_puts = latest[(latest["cp"] == "P") & (latest["strike"] < current_price - 5)]
            otm_calls = latest[(latest["cp"] == "C") & (latest["strike"] > current_price + 5)]

            if len(otm_puts) > 0 and len(otm_calls) > 0:
                op_prices = otm_puts["c"].values
                op_strikes = otm_puts["strike"].values
                op_iv = implied_vol(op_prices, np.full_like(op_prices, current_price),
                                    op_strikes, np.full_like(op_prices, T_years), r,
                                    -np.ones_like(op_prices))
                oc_prices = otm_calls["c"].values
                oc_strikes = otm_calls["strike"].values
                oc_iv = implied_vol(oc_prices, np.full_like(oc_prices, current_price),
                                    oc_strikes, np.full_like(oc_prices, T_years), r,
                                    np.ones_like(oc_prices))
                valid_op = op_iv[np.isfinite(op_iv)]
                valid_oc = oc_iv[np.isfinite(oc_iv)]
                if len(valid_op) > 0 and len(valid_oc) > 0:
                    feat["iv_skew"] = float(np.median(valid_op) - np.median(valid_oc))
                else:
                    feat["iv_skew"] = np.nan
            else:
                feat["iv_skew"] = np.nan

            # Put/Call volume ratio
            call_vol = latest[latest["cp"] == "C"]["vol"].sum()
            put_vol = latest[latest["cp"] == "P"]["vol"].sum()
            if call_vol > 0:
                feat["pc_ratio"] = put_vol / call_vol
            else:
                feat["pc_ratio"] = np.nan

            # Total options volume (activity level)
            feat["total_opt_vol"] = float(call_vol + put_vol)

            # ─── IV Surface shape features ───
            # Compute IV across all strikes to characterize the smile/skew shape
            all_calls = latest[latest["cp"] == "C"].sort_values("strike")
            all_puts = latest[latest["cp"] == "P"].sort_values("strike")

            # Moneyness-normalized IV curve (use OTM options: puts below ATM, calls above)
            otm_options = pd.concat([
                all_puts[all_puts["strike"] <= current_price],
                all_calls[all_calls["strike"] > current_price],
            ]).sort_values("strike")

            if len(otm_options) >= 5:
                otm_cp = np.where(otm_options["strike"] <= current_price, -1.0, 1.0)
                otm_prices = otm_options["c"].values
                otm_strikes = otm_options["strike"].values
                otm_iv = implied_vol(
                    otm_prices,
                    np.full(len(otm_prices), current_price),
                    otm_strikes,
                    np.full(len(otm_prices), T_years),
                    r, otm_cp,
                )
                valid_mask = np.isfinite(otm_iv)
                if valid_mask.sum() >= 4:
                    iv_valid = otm_iv[valid_mask]
                    moneyness = (otm_strikes[valid_mask] - current_price) / current_price

                    # IV smile level (mean across strikes)
                    feat["iv_surface_level"] = float(np.mean(iv_valid))

                    # IV smile slope (linear regression: how skewed)
                    if len(moneyness) >= 3:
                        coeffs = np.polyfit(moneyness, iv_valid, 1)
                        feat["iv_smile_slope"] = float(coeffs[0])  # negative = put skew
                    else:
                        feat["iv_smile_slope"] = np.nan

                    # IV smile curvature (quadratic term = convexity of smile)
                    if len(moneyness) >= 5:
                        coeffs2 = np.polyfit(moneyness, iv_valid, 2)
                        feat["iv_smile_curvature"] = float(coeffs2[0])  # positive = smile shape
                    else:
                        feat["iv_smile_curvature"] = np.nan

                    # IV range across strikes (width of smile)
                    feat["iv_range"] = float(np.max(iv_valid) - np.min(iv_valid))

                    # Wing asymmetry: left wing IV vs right wing IV
                    left = iv_valid[moneyness < -0.005]
                    right = iv_valid[moneyness > 0.005]
                    if len(left) > 0 and len(right) > 0:
                        feat["iv_wing_asymmetry"] = float(np.mean(left) - np.mean(right))
                    else:
                        feat["iv_wing_asymmetry"] = np.nan

                    # Net gamma exposure estimate (volume-weighted gamma across strikes)
                    otm_vols = otm_options["vol"].values[valid_mask]
                    if otm_vols.sum() > 0:
                        gamma_vals = 1.0 / (iv_valid * np.sqrt(T_years) * current_price)  # simplified gamma proxy
                        feat["net_gamma_proxy"] = float(np.sum(gamma_vals * otm_vols * np.sign(moneyness)))
                    else:
                        feat["net_gamma_proxy"] = np.nan
                else:
                    for k in ["iv_surface_level", "iv_smile_slope", "iv_smile_curvature",
                              "iv_range", "iv_wing_asymmetry", "net_gamma_proxy"]:
                        feat[k] = np.nan
            else:
                for k in ["iv_surface_level", "iv_smile_slope", "iv_smile_curvature",
                          "iv_range", "iv_wing_asymmetry", "net_gamma_proxy"]:
                    feat[k] = np.nan

            # ─── IV velocity: how fast is ATM IV changing? ───
            # Compare IV at prediction time vs 15 min earlier
            early_t = time(max(9, (pred_time_min - 15) // 60), (pred_time_min - 15) % 60)
            chain_early = chain[(chain["ts"].dt.time >= early_t) & (chain["ts"].dt.time < pred_t)]
            if len(chain_early) > 0:
                early_latest = chain_early.sort_values("ts").groupby(["strike", "cp"]).last().reset_index()
                early_atm_calls = early_latest[(early_latest["cp"] == "C") & (abs(early_latest["strike"] - current_price) <= 3)]
                if len(early_atm_calls) > 0:
                    T_early = time_to_expiry_intraday(np.array([minutes_from_midnight(early_t)]))[0]
                    early_iv = implied_vol(
                        early_atm_calls["c"].values,
                        np.full(len(early_atm_calls), current_price),
                        early_atm_calls["strike"].values,
                        np.full(len(early_atm_calls), T_early),
                        r, np.ones(len(early_atm_calls)),
                    )
                    valid_early = early_iv[np.isfinite(early_iv)]
                    if len(valid_early) > 0 and "atm_call_iv" in feat and np.isfinite(feat["atm_call_iv"]):
                        feat["iv_velocity"] = feat["atm_call_iv"] - float(np.median(valid_early))
                    else:
                        feat["iv_velocity"] = np.nan
                else:
                    feat["iv_velocity"] = np.nan
            else:
                feat["iv_velocity"] = np.nan

        else:
            for k in ["atm_call_iv", "atm_put_iv", "iv_skew", "pc_ratio", "total_opt_vol",
                       "iv_surface_level", "iv_smile_slope", "iv_smile_curvature",
                       "iv_range", "iv_wing_asymmetry", "net_gamma_proxy", "iv_velocity"]:
                feat[k] = np.nan
    else:
        for k in ["atm_call_iv", "atm_put_iv", "iv_skew", "pc_ratio", "total_opt_vol",
                   "iv_surface_level", "iv_smile_slope", "iv_smile_curvature",
                   "iv_range", "iv_wing_asymmetry", "net_gamma_proxy", "iv_velocity"]:
            feat[k] = np.nan

    return feat


def build_target(d: date, pred_time_min: int, und: pd.DataFrame) -> dict:
    """Build target variables: what happens after prediction time."""
    pred_t = time(pred_time_min // 60, pred_time_min % 60)

    # Price at prediction time
    und_at_t = und[und["ts"].dt.time <= pred_t]
    und_after_t = und[und["ts"].dt.time > pred_t]

    if len(und_at_t) < 5 or len(und_after_t) < 5:
        return {}

    price_at_t = und_at_t.iloc[-1]["c"]
    close_price = und.iloc[-1]["c"]
    open_price = und.iloc[0]["o"]

    # Remaining day return (from pred time to close)
    remaining_ret = (close_price - price_at_t) / price_at_t * 100

    # Full day return
    full_day_ret = (close_price - open_price) / open_price * 100

    # Maximum favorable/adverse after prediction time
    after_high = und_after_t["h"].max()
    after_low = und_after_t["l"].min()
    mfe = (after_high - price_at_t) / price_at_t * 100
    mae = (price_at_t - after_low) / price_at_t * 100

    # Big move classification
    big_move_threshold = 0.75  # % move from pred time to close
    is_big_up = remaining_ret >= big_move_threshold
    is_big_down = remaining_ret <= -big_move_threshold
    is_big_move = is_big_up or is_big_down

    return {
        "remaining_ret": remaining_ret,
        "remaining_abs_ret": abs(remaining_ret),
        "full_day_ret": full_day_ret,
        "mfe_pct": mfe,
        "mae_pct": mae,
        "max_move": max(mfe, mae),
        "is_big_move": int(is_big_move),
        "is_big_up": int(is_big_up),
        "is_big_down": int(is_big_down),
        "move_dir": 1 if remaining_ret > 0 else (-1 if remaining_ret < 0 else 0),
    }


# ─── Main: build full feature matrix ───

def build_dataset(pred_time_min: int = 600, verbose: bool = True) -> pd.DataFrame:
    """Build complete feature matrix for all available days.

    Args:
        pred_time_min: prediction time in minutes from midnight (600 = 10:00 AM)

    Returns:
        DataFrame with one row per trading day, features + targets.
    """
    days = get_available_days()
    if verbose:
        print(f"Building dataset: {len(days)} days, pred_time={pred_time_min//60}:{pred_time_min%60:02d}")

    # Pre-load all underlying data
    und_cache = {}
    for d in days:
        und_cache[d] = load_underlying(d)

    rows = []
    for i, d in enumerate(days):
        und = und_cache.get(d, pd.DataFrame())
        if len(und) < 30:
            continue

        # Pre-open features
        pre = build_pre_open_features(i, days, und_cache)
        if not pre:
            continue

        # Post-open features
        uvxy = load_vix_proxy(d)
        chain = load_chain(d)
        meta = load_chain_meta(d)
        post = build_post_open_features(d, pred_time_min, und, uvxy, chain, meta)
        if not post:
            continue

        # Targets
        tgt = build_target(d, pred_time_min, und)
        if not tgt:
            continue

        row = {"date": d, **pre, **post, **tgt}
        rows.append(row)

        if verbose and (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(days)} processed")

    df = pd.DataFrame(rows)
    if verbose:
        print(f"  Dataset: {len(df)} rows, {len(df.columns)} columns")
        if "is_big_move" in df.columns:
            print(f"  Big moves: {df['is_big_move'].sum()} ({df['is_big_move'].mean()*100:.1f}%)")
    return df


if __name__ == "__main__":
    df = build_dataset()
    out = SCRIPT_DIR / "outputs" / "features.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    print(f"Saved to {out}")
    print(df.describe().to_string())
