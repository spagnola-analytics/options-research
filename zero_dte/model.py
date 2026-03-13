"""
0DTE Prediction Model v2
========================
Upgrades over v1:
1. IV surface shape features (smile slope, curvature, wing asymmetry, IV velocity)
2. Separate big-up / big-down directional classifiers
3. Straddle backtest: buy ATM straddle when model predicts big move
4. Probability-bucketed analysis

Models: LightGBM with walk-forward temporal CV.
No future data leakage — train window slides forward.

Usage:
    python model.py
"""
from __future__ import annotations
import os, sys
import time as tm
from pathlib import Path
from datetime import date

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).parent
OUTPUT_DIR = SCRIPT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

try:
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                 f1_score, roc_auc_score, classification_report,
                                 mean_absolute_error, r2_score)
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


# ─── Feature columns (v2: includes IV surface features) ───

FEATURE_COLS = [
    # Pre-open
    "gap_pct", "gap_abs", "gap_dir",
    "prev_day_ret", "prev_day_abs_ret", "prev_day_range",
    "rvol_5d", "rvol_10d", "rvol_20d", "vol_of_vol_10d",
    "dow", "is_friday", "is_monday", "month",
    "mom_5d", "streak",
    # Post-open
    "first_nm_ret", "first_nm_abs_ret",
    "vwap_dev", "or_range",
    "vol_acceleration", "intraday_efficiency",
    "uvxy_ret", "uvxy_abs_ret",
    # Options basic
    "atm_call_iv", "atm_put_iv", "iv_skew",
    "pc_ratio", "total_opt_vol",
    # IV surface shape (new)
    "iv_surface_level", "iv_smile_slope", "iv_smile_curvature",
    "iv_range", "iv_wing_asymmetry", "net_gamma_proxy",
    "iv_velocity",
]


def _make_clf():
    if HAS_LGB:
        return lgb.LGBMClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.08,
            subsample=0.8, colsample_bytree=0.7,
            min_child_samples=10, reg_alpha=0.1, reg_lambda=1.0,
            verbosity=-1, random_state=42,
        )
    return GradientBoostingClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.1,
        subsample=0.8, random_state=42,
    )


def _make_reg():
    if HAS_LGB:
        return lgb.LGBMRegressor(
            n_estimators=150, max_depth=4, learning_rate=0.08,
            subsample=0.8, colsample_bytree=0.7,
            min_child_samples=10, verbosity=-1, random_state=42,
        )
    return GradientBoostingRegressor(
        n_estimators=100, max_depth=3, learning_rate=0.1,
        subsample=0.8, random_state=42,
    )


def prepare_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Prepare feature matrix and multiple targets.

    NOTE: Does NOT fill NaN — that must happen inside each CV fold
    using train-only medians to avoid leakage. Returns X with NaN
    still present; callers must fill per-fold.
    """
    # Only use features that exist in the dataframe
    available = [c for c in FEATURE_COLS if c in df.columns]
    X = df[available].copy()

    # Drop rows with >30% NaN features
    valid_rows = X.notna().mean(axis=1) >= 0.7
    df_clean = df[valid_rows].copy()
    X_clean = df_clean[available].copy()

    # Do NOT fill NaN here — must be done per-fold in CV to avoid leakage

    targets = {
        "is_big_move": df_clean["is_big_move"].values,
        "is_big_up": df_clean["is_big_up"].values,
        "is_big_down": df_clean["is_big_down"].values,
        "remaining_ret": df_clean["remaining_ret"].values,
        "remaining_abs_ret": df_clean["remaining_abs_ret"].values,
        "mfe_pct": df_clean["mfe_pct"].values,
        "mae_pct": df_clean["mae_pct"].values,
    }

    return X_clean, targets


# ─── Walk-Forward Temporal CV ───

def walk_forward_cv(df: pd.DataFrame, train_months: int = 6, test_months: int = 1,
                    verbose: bool = True) -> dict:
    """Walk-forward with big-move, big-up, big-down classifiers + regression."""
    X, targets = prepare_data(df)
    dates = df.loc[X.index, "date"]

    months = sorted(set((d.year, d.month) for d in dates))
    if verbose:
        print(f"  {len(X)} samples, {len(months)} months ({months[0]} to {months[-1]})")
        print(f"  Big moves: {targets['is_big_move'].sum()} ({targets['is_big_move'].mean()*100:.1f}%)")
        print(f"  Big up: {targets['is_big_up'].sum()} | Big down: {targets['is_big_down'].sum()}")
        print(f"  Features: {X.shape[1]}")

    # Collectors
    oos = {k: [] for k in [
        "dates", "probs_big", "probs_up", "probs_down",
        "preds_ret", "actual_big", "actual_up", "actual_down",
        "actual_ret", "actual_abs_ret", "actual_mfe", "actual_mae",
    ]}
    window_results = []

    for i in range(train_months, len(months) - test_months + 1, test_months):
        train_months_set = set(months[i - train_months:i])
        test_months_set = set(months[i:i + test_months])

        train_mask = dates.apply(lambda d: (d.year, d.month) in train_months_set)
        test_mask = dates.apply(lambda d: (d.year, d.month) in test_months_set)

        X_train_raw, X_test_raw = X[train_mask], X[test_mask]
        if len(X_train_raw) < 30 or len(X_test_raw) < 5:
            continue

        test_dates = dates[test_mask].values

        # Fill NaN using train-only medians (no leakage)
        train_medians = X_train_raw.median()
        X_train = X_train_raw.fillna(train_medians)
        X_test = X_test_raw.fillna(train_medians)

        # 1. Big move classifier
        y_big_tr = targets["is_big_move"][train_mask.values]
        y_big_te = targets["is_big_move"][test_mask.values]
        clf_big = _make_clf()
        clf_big.fit(X_train.values, y_big_tr)
        probs_big = clf_big.predict_proba(X_test.values)[:, 1]

        # 2. Big UP classifier (conditional: was there a big move upward?)
        y_up_tr = targets["is_big_up"][train_mask.values]
        y_up_te = targets["is_big_up"][test_mask.values]
        clf_up = _make_clf()
        if y_up_tr.sum() >= 3:
            clf_up.fit(X_train.values, y_up_tr)
            probs_up = clf_up.predict_proba(X_test.values)[:, 1]
        else:
            probs_up = np.full(len(X_test), 0.0)

        # 3. Big DOWN classifier
        y_dn_tr = targets["is_big_down"][train_mask.values]
        y_dn_te = targets["is_big_down"][test_mask.values]
        clf_dn = _make_clf()
        if y_dn_tr.sum() >= 3:
            clf_dn.fit(X_train.values, y_dn_tr)
            probs_down = clf_dn.predict_proba(X_test.values)[:, 1]
        else:
            probs_down = np.full(len(X_test), 0.0)

        # 4. Return regression
        y_ret_tr = targets["remaining_ret"][train_mask.values]
        y_ret_te = targets["remaining_ret"][test_mask.values]
        reg = _make_reg()
        reg.fit(X_train.values, y_ret_tr)
        preds_ret = reg.predict(X_test.values)

        # Store
        oos["dates"].extend(test_dates)
        oos["probs_big"].extend(probs_big)
        oos["probs_up"].extend(probs_up)
        oos["probs_down"].extend(probs_down)
        oos["preds_ret"].extend(preds_ret)
        oos["actual_big"].extend(y_big_te)
        oos["actual_up"].extend(y_up_te)
        oos["actual_down"].extend(y_dn_te)
        oos["actual_ret"].extend(y_ret_te)
        oos["actual_abs_ret"].extend(targets["remaining_abs_ret"][test_mask.values])
        oos["actual_mfe"].extend(targets["mfe_pct"][test_mask.values])
        oos["actual_mae"].extend(targets["mae_pct"][test_mask.values])

        test_label = f"{list(test_months_set)[0][0]}-{list(test_months_set)[0][1]:02d}"
        window_results.append({
            "window": test_label, "n": len(X_test),
            "big_actual": int(y_big_te.sum()), "up_actual": int(y_up_te.sum()),
            "dn_actual": int(y_dn_te.sum()),
        })

        if verbose:
            print(f"    OOS {test_label}: {len(X_test)} days | "
                  f"big={int(y_big_te.sum())} up={int(y_up_te.sum())} dn={int(y_dn_te.sum())}")

    # Convert to arrays
    for k in oos:
        oos[k] = np.array(oos[k])

    # Metrics
    results = {"n_oos": len(oos["actual_big"]), "windows": window_results}

    # Big move AUC
    if len(np.unique(oos["actual_big"])) > 1:
        results["auc_big"] = roc_auc_score(oos["actual_big"], oos["probs_big"])
    else:
        results["auc_big"] = np.nan

    # Big UP AUC
    if len(np.unique(oos["actual_up"])) > 1 and np.any(oos["probs_up"] > 0):
        results["auc_up"] = roc_auc_score(oos["actual_up"], oos["probs_up"])
    else:
        results["auc_up"] = np.nan

    # Big DOWN AUC
    if len(np.unique(oos["actual_down"])) > 1 and np.any(oos["probs_down"] > 0):
        results["auc_down"] = roc_auc_score(oos["actual_down"], oos["probs_down"])
    else:
        results["auc_down"] = np.nan

    # Classification metrics (big move at 0.5 threshold)
    preds_big = (oos["probs_big"] >= 0.5).astype(int)
    results["accuracy"] = accuracy_score(oos["actual_big"], preds_big)
    results["precision"] = precision_score(oos["actual_big"], preds_big, zero_division=0)
    results["recall"] = recall_score(oos["actual_big"], preds_big, zero_division=0)
    results["f1"] = f1_score(oos["actual_big"], preds_big, zero_division=0)
    results["big_move_rate"] = oos["actual_big"].mean()

    # Regression metrics
    results["ret_mae"] = mean_absolute_error(oos["actual_ret"], oos["preds_ret"])
    results["ret_r2"] = r2_score(oos["actual_ret"], oos["preds_ret"])
    dir_correct = np.sign(oos["preds_ret"]) == np.sign(oos["actual_ret"])
    results["dir_accuracy"] = dir_correct.mean()

    # Direction from directional classifiers
    dir_from_clf = np.where(oos["probs_up"] > oos["probs_down"], 1, -1)
    actual_dir = np.sign(oos["actual_ret"])
    nonzero = actual_dir != 0
    if nonzero.sum() > 0:
        results["dir_clf_accuracy"] = (dir_from_clf[nonzero] == actual_dir[nonzero]).mean()
    else:
        results["dir_clf_accuracy"] = np.nan

    # Store raw OOS for plotting
    results["oos"] = oos

    return results


def print_results(results: dict):
    print("\n" + "=" * 60)
    print("  Walk-Forward OOS Results (v2)")
    print("=" * 60)
    print(f"  OOS samples: {results['n_oos']}")
    print(f"  Big move base rate: {results['big_move_rate']*100:.1f}%")
    print(f"\n  Classification (big move):")
    print(f"    AUC (big move): {results['auc_big']:.3f}")
    print(f"    AUC (big UP):   {results['auc_up']:.3f}")
    print(f"    AUC (big DOWN): {results['auc_down']:.3f}")
    print(f"    Precision: {results['precision']*100:.1f}%")
    print(f"    Recall:    {results['recall']*100:.1f}%")
    print(f"    F1:        {results['f1']:.3f}")
    print(f"\n  Direction:")
    print(f"    Regression dir accuracy: {results['dir_accuracy']*100:.1f}%")
    print(f"    Classifier dir accuracy: {results['dir_clf_accuracy']*100:.1f}%")
    print(f"\n  Regression:")
    print(f"    MAE: {results['ret_mae']:.3f}%")
    print(f"    R²:  {results['ret_r2']:.3f}")


# ─── Straddle Backtest ───

def straddle_backtest(results: dict, prob_thresholds: list[float] = None,
                      verbose: bool = True) -> dict:
    """Backtest buying ATM straddles when model predicts big move.

    Uses the actual MFE/MAE and remaining return to simulate straddle P&L.
    Straddle cost ≈ 2 * ATM_IV * S * sqrt(T) / sqrt(2π) (BSM at-the-money approx)
    Straddle payoff = |remaining move| - straddle cost

    Simplified: we use the remaining_abs_ret as the straddle payoff proxy,
    minus an estimated cost based on typical ATM straddle pricing.
    """
    if prob_thresholds is None:
        prob_thresholds = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

    oos = results["oos"]
    probs_big = oos["probs_big"]
    actual_abs_ret = oos["actual_abs_ret"]
    actual_ret = oos["actual_ret"]
    actual_mfe = oos["actual_mfe"]
    actual_mae = oos["actual_mae"]
    actual_big = oos["actual_big"]

    # Straddle cost estimate: typical 0DTE ATM straddle costs ~0.5-0.8% of underlying
    # at 10 AM (with ~6 hours to expiry). We'll test a few cost assumptions.
    straddle_costs = [0.4, 0.5, 0.6, 0.7]

    if verbose:
        print("\n" + "=" * 60)
        print("  Straddle Backtest")
        print("=" * 60)

    bt_results = {}
    for cost in straddle_costs:
        if verbose:
            print(f"\n  Straddle cost = {cost:.1f}% of underlying:")
            print(f"    {'Threshold':>10} {'Trades':>7} {'WinRate':>8} {'AvgP&L':>8} "
                  f"{'CumP&L':>8} {'PF':>6} {'Sharpe':>7}")

        best_pf = 0
        best_thresh = None
        for thresh in prob_thresholds:
            mask = probs_big >= thresh
            n_trades = mask.sum()
            if n_trades < 10:
                continue

            # Straddle payoff = max(MFE, MAE) - cost
            # More precise: straddle payoff = max(|close - strike|, 0) * 2 contracts / strike
            # Simplified: actual_abs_ret - cost (as % of underlying)
            straddle_pnl = actual_abs_ret[mask] - cost

            cum_pnl = straddle_pnl.sum()
            avg_pnl = straddle_pnl.mean()
            win_rate = (straddle_pnl > 0).mean()
            gross_win = straddle_pnl[straddle_pnl > 0].sum() if (straddle_pnl > 0).any() else 0
            gross_loss = abs(straddle_pnl[straddle_pnl <= 0].sum()) if (straddle_pnl <= 0).any() else 0.01
            pf = gross_win / gross_loss if gross_loss > 0.01 else 999.0
            sharpe = straddle_pnl.mean() / straddle_pnl.std() * np.sqrt(252) if straddle_pnl.std() > 0 else 0

            if verbose:
                print(f"    {thresh:>10.2f} {n_trades:>7} {win_rate:>7.1%} {avg_pnl:>7.3f}% "
                      f"{cum_pnl:>7.1f}% {pf:>6.2f} {sharpe:>7.2f}")

            if pf > best_pf:
                best_pf = pf
                best_thresh = thresh
                bt_results[cost] = {
                    "threshold": thresh, "n_trades": n_trades,
                    "win_rate": win_rate, "avg_pnl": avg_pnl,
                    "cum_pnl": cum_pnl, "pf": pf, "sharpe": sharpe,
                    "pnl_series": straddle_pnl,
                    "trade_mask": mask,
                }

    # Also test directional plays: buy calls when P(up) > P(down), puts otherwise
    if verbose:
        print(f"\n  Directional plays (long call when P(up)>P(down), long put otherwise):")
        print(f"    {'BigThresh':>10} {'Trades':>7} {'WinRate':>8} {'AvgP&L':>8} "
              f"{'CumP&L':>8} {'PF':>6}")

    probs_up = oos["probs_up"]
    probs_down = oos["probs_down"]
    for thresh in prob_thresholds:
        mask = probs_big >= thresh
        n_trades = mask.sum()
        if n_trades < 10:
            continue

        # If we pick direction from classifier:
        # Long call when P(up) > P(down) → payoff = max(ret, 0) - cost/2
        # Long put when P(down) > P(up) → payoff = max(-ret, 0) - cost/2
        is_up_pred = probs_up[mask] > probs_down[mask]
        rets = actual_ret[mask]
        cost_per = 0.3  # single leg costs ~0.3% of underlying
        directional_pnl = np.where(
            is_up_pred,
            np.maximum(rets, 0) - cost_per,     # call payoff
            np.maximum(-rets, 0) - cost_per,     # put payoff
        )

        cum_pnl = directional_pnl.sum()
        avg_pnl = directional_pnl.mean()
        win_rate = (directional_pnl > 0).mean()
        gross_win = directional_pnl[directional_pnl > 0].sum() if (directional_pnl > 0).any() else 0
        gross_loss = abs(directional_pnl[directional_pnl <= 0].sum()) if (directional_pnl <= 0).any() else 0.01
        pf = gross_win / gross_loss if gross_loss > 0.01 else 999.0

        if verbose:
            dir_acc = (is_up_pred == (rets > 0)).mean()
            print(f"    {thresh:>10.2f} {n_trades:>7} {win_rate:>7.1%} {avg_pnl:>7.3f}% "
                  f"{cum_pnl:>7.1f}% {pf:>6.2f}  (DirAcc={dir_acc:.1%})")

    return bt_results


# ─── Combined Strategy Backtest (v3) ───

def combined_strategy_backtest(results: dict, df: pd.DataFrame,
                               pred_time_min: int = 660,
                               verbose: bool = True) -> dict:
    """Backtest the all-spreads 0DTE strategy.

    Tiered approach based on model confidence:
      BASE (all days):                  1x debit spread, 0.75σ wide
      HIGH conviction (P(big) >= 0.20): +2x extra debit spreads (same width)

    No naked options. Direction from pred_ret (regression model).
    Dynamic sizing from ATM IV at signal time.

    Returns dict with per-trade P&L, equity curve, drawdown, monthly stats.
    """
    from pathlib import Path

    oos = results["oos"]
    n = len(oos["probs_big"])
    probs_big = oos["probs_big"]
    preds_ret = oos["preds_ret"]
    actual_ret = oos["actual_ret"]
    actual_abs = oos["actual_abs_ret"]
    oos_dates = oos["dates"]

    # ── Align IV + prices at prediction time ──
    # Convert pred_time to bar index: bar 0 = 9:30, so bar = pred_time_min - 570
    pred_bar = pred_time_min - 570
    df_idx = df.set_index("date")
    atm_iv = np.array([
        np.nanmean([df_idx.loc[d, "atm_call_iv"], df_idx.loc[d, "atm_put_iv"]])
        if d in df_idx.index else np.nan
        for d in oos_dates
    ])

    underlying_dir = Path(__file__).parent / "data" / "underlying"
    spy_prices = np.full(n, np.nan)
    for i, d in enumerate(oos_dates):
        f = underlying_dir / f"SPY_{d.strftime('%Y-%m-%d')}.parquet"
        if f.exists():
            udf = pd.read_parquet(f)
            if len(udf) > pred_bar:
                # Use close price at prediction time (what you'd actually see)
                spy_prices[i] = udf["c"].iloc[pred_bar]

    valid = np.isfinite(spy_prices) & np.isfinite(atm_iv)

    # ── Constants ──
    pred_bar = pred_time_min - 570
    HOURS_REM = (16 * 60 - pred_time_min) / 60       # hours from pred_time to 4PM
    T_FRAC = HOURS_REM / (24 * 365)
    ATM_COST_MULT = np.sqrt(2 / np.pi) / 2          # ≈ 0.399
    BIG_THRESH = 0.20                                 # high-conviction threshold
    DEBIT_WIDTH_SIGMA = 0.75                          # spread width
    HIGH_CONV_EXTRA = 2                               # +2x extra spreads on high-conviction

    # Execution friction (per contract, per spread)
    SLIPPAGE_PER_LEG = 0.03  # $0.03 option premium slippage per leg
    COMMISSION_PER_LEG = 0.65  # $0.65 flat commission per contract per leg
    # Slippage: premium-based → ×100 multiplier. Commissions: flat per-contract.
    FRICTION_PER_SPREAD = (SLIPPAGE_PER_LEG * 2) * 100 + COMMISSION_PER_LEG * 2
    # = $6.00 slippage + $1.30 commissions = $7.30 per spread contract

    sigma_dollars = atm_iv * np.sqrt(T_FRAC) * spy_prices  # 1σ expected move ($)
    is_bullish = preds_ret > 0

    # ── Per-trade simulation ──
    trades = []
    for i in range(n):
        if not valid[i]:
            continue

        price = spy_prices[i]
        sig = sigma_dollars[i]
        iv = atm_iv[i]
        d = oos_dates[i]
        bull = is_bullish[i]
        spy_move = actual_ret[i] / 100 * price
        directional_move = spy_move if bull else -spy_move

        # Base trade: debit spread (every day)
        width = DEBIT_WIDTH_SIGMA * sig
        atm_prem = ATM_COST_MULT * sig
        d_otm = DEBIT_WIDTH_SIGMA  # in σ units
        otm_prem = sig * np.exp(-d_otm**2 / 2) / np.sqrt(2 * np.pi)
        debit = (atm_prem - otm_prem) * 100
        payoff = min(max(directional_move, 0), width) * 100
        spread_pnl = payoff - debit - FRICTION_PER_SPREAD

        # Base contracts: 1x spread every day
        # High conviction: +extra spreads (same width, same P&L per contract)
        high_conv = probs_big[i] >= BIG_THRESH
        total_contracts = 1 + (HIGH_CONV_EXTRA if high_conv else 0)

        trades.append({
            "date": d, "type": "debit_spread", "direction": "call" if bull else "put",
            "p_big": probs_big[i], "pred_ret": preds_ret[i],
            "actual_ret": actual_ret[i], "spy_price": price,
            "iv": iv, "sigma": sig, "cost": debit, "pnl": spread_pnl,
            "contracts": total_contracts, "high_conviction": high_conv,
        })

    tdf = pd.DataFrame(trades)
    tdf["dollar_pnl"] = tdf["pnl"] * tdf["contracts"]

    # ── Aggregate by date (daily P&L) ──
    daily = tdf.groupby("date").agg(
        dollar_pnl=("dollar_pnl", "sum"),
        n_trades=("pnl", "count"),
        high_conv=("high_conviction", "any"),
    ).reset_index()
    daily = daily.sort_values("date").reset_index(drop=True)

    # ── Equity curve ──
    daily["cum_pnl"] = daily["dollar_pnl"].cumsum()
    daily["high_water"] = daily["cum_pnl"].cummax()
    daily["drawdown"] = daily["cum_pnl"] - daily["high_water"]

    # ── Monthly breakdown ──
    tdf["month"] = tdf["date"].apply(lambda d: f"{d.year}-{d.month:02d}")
    monthly = tdf.groupby("month").agg(
        n_trades=("pnl", "count"),
        n_high_conv=("high_conviction", "sum"),
        gross_pnl=("dollar_pnl", "sum"),
        wins=("dollar_pnl", lambda x: (x > 0).sum()),
    ).reset_index()
    monthly["wr"] = monthly["wins"] / monthly["n_trades"]

    # ── Summary stats ──
    all_pnl = tdf["dollar_pnl"].values
    base_pnl = tdf[~tdf["high_conviction"]]["dollar_pnl"].values
    hc_pnl = tdf[tdf["high_conviction"]]["dollar_pnl"].values

    def _stats(arr, label):
        if len(arr) == 0:
            return {}
        gw = arr[arr > 0].sum() if (arr > 0).any() else 0
        gl = abs(arr[arr <= 0].sum()) if (arr <= 0).any() else 0.001
        return {
            "label": label, "trades": len(arr),
            "cum": arr.sum(), "avg": arr.mean(),
            "wr": (arr > 0).mean(), "pf": gw / gl,
            "best": arr.max(), "worst": arr.min(), "median": np.median(arr),
        }

    # Sharpe on daily aggregated P&L (not per-trade, which overstates)
    daily_pnl = daily["dollar_pnl"].values
    daily_sharpe = (daily_pnl.mean() / daily_pnl.std() * np.sqrt(252)
                    if daily_pnl.std() > 0 else 0)

    stats = {
        "combined": _stats(all_pnl, "Combined"),
        "base": _stats(base_pnl, "Base (1x spread)"),
        "high_conv": _stats(hc_pnl, "High Conv (+extra)"),
        "daily": daily,
        "monthly": monthly,
        "trades": tdf,
        "daily_sharpe": daily_sharpe,
        "max_dd": daily["drawdown"].min(),
        "max_dd_pct": (daily["drawdown"].min() / daily["high_water"].replace(0, np.nan)).min()
                       if (daily["high_water"] > 0).any() else np.nan,
    }

    # ── Direction accuracy ──
    dir_correct = tdf.apply(
        lambda r: (r["actual_ret"] > 0) == (r["direction"] == "call"), axis=1
    )
    stats["dir_accuracy"] = dir_correct.mean()

    # ── Print ──
    if verbose:
        print("\n" + "=" * 70)
        print("  ALL-SPREADS 0DTE STRATEGY BACKTEST (walk-forward OOS)")
        print("=" * 70)
        print(f"  OOS period: {daily['date'].iloc[0]} → {daily['date'].iloc[-1]}")
        print(f"  Trading days: {len(daily)} | Total trades: {len(tdf)}")
        print(f"  Direction accuracy: {stats['dir_accuracy']:.1%}")
        print(f"  Daily Sharpe (ann): {daily_sharpe:.2f}")

        for key in ["combined", "base", "high_conv"]:
            s = stats[key]
            if not s:
                continue
            print(f"\n  ── {s['label']} ──")
            print(f"    Trades: {s['trades']}")
            print(f"    Win rate: {s['wr']:.1%}")
            print(f"    PF: {s['pf']:.2f}")
            print(f"    Avg P&L: ${s['avg']:.0f}/trade")
            print(f"    Cum P&L: ${s['cum']:,.0f}")
            print(f"    Best: ${s['best']:.0f} | Worst: ${s['worst']:.0f} | Median: ${s['median']:.0f}")

        print(f"\n  ── Drawdown ──")
        print(f"    Max DD: ${stats['max_dd']:,.0f}")
        dd_recovery = None
        if (daily["drawdown"] < 0).any():
            dd_start = daily.loc[daily["drawdown"].idxmin(), "date"]
            post_dd = daily[daily.index >= daily["drawdown"].idxmin()]
            recovered = post_dd[post_dd["drawdown"] >= 0]
            if len(recovered) > 0:
                dd_recovery = (recovered.iloc[0]["date"] - dd_start).days
                print(f"    Max DD started: {dd_start} | Recovered in {dd_recovery} calendar days")
            else:
                print(f"    Max DD started: {dd_start} | NOT YET RECOVERED")

        print(f"\n  ── Monthly Breakdown ──")
        print(f"    {'Month':>8} {'Trades':>7} {'HiConv':>7} {'P&L':>10} {'WR':>6}")
        for _, row in monthly.iterrows():
            print(f"    {row['month']:>8} {row['n_trades']:>7} {int(row['n_high_conv']):>7} "
                  f"${row['gross_pnl']:>9,.0f} {row['wr']:>5.0%}")
        print(f"    {'─'*44}")
        print(f"    {'TOTAL':>8} {monthly['n_trades'].sum():>7} {int(monthly['n_high_conv'].sum()):>7} "
              f"${monthly['gross_pnl'].sum():>9,.0f} "
              f"{(tdf['dollar_pnl']>0).mean():>5.0%}")
        avg_monthly = monthly["gross_pnl"].mean()
        print(f"    Avg month: ${avg_monthly:,.0f} | "
              f"Profitable months: {(monthly['gross_pnl']>0).sum()}/{len(monthly)}")

        # Win/loss streaks
        wins = (daily["dollar_pnl"] > 0).astype(int).values
        max_win_streak = max_loss_streak = cur_win = cur_loss = 0
        for w in wins:
            if w:
                cur_win += 1; cur_loss = 0
            else:
                cur_loss += 1; cur_win = 0
            max_win_streak = max(max_win_streak, cur_win)
            max_loss_streak = max(max_loss_streak, cur_loss)
        print(f"\n  ── Streaks ──")
        print(f"    Max winning streak: {max_win_streak} days")
        print(f"    Max losing streak:  {max_loss_streak} days")

    return stats


def plot_combined_backtest(stats: dict, fname: str = "combined_v3.png"):
    """Plot equity curve, drawdown, monthly P&L, and trade distribution."""
    daily = stats["daily"]
    monthly = stats["monthly"]
    tdf = stats["trades"]

    fig, axes = plt.subplots(3, 2, figsize=(18, 14))
    cs = stats["combined"]
    fig.suptitle(
        f"0DTE Combined Strategy — Walk-Forward OOS\n"
        f"Cum {cs['cum']:,.0f} | WR {cs['wr']:.0%} | PF {cs['pf']:.2f} | "
        f"DailySharpe {stats['daily_sharpe']:.2f} | MaxDD {stats['max_dd']:,.0f}",
        fontsize=13, fontweight="bold",
    )

    # 1. Equity curve
    ax = axes[0, 0]
    ax.plot(daily["date"], daily["cum_pnl"], lw=1.5, color="steelblue")
    ax.fill_between(daily["date"], daily["cum_pnl"], alpha=0.15, color="steelblue")
    ax.axhline(0, color="gray", lw=0.5, ls="--")
    # Mark high-conviction days
    hc_days = daily[daily["high_conv"]]
    if len(hc_days) > 0:
        ax.scatter(hc_days["date"], hc_days["cum_pnl"],
                   marker="^", s=30, color="orange", zorder=5, label="High conv (3x)")
        ax.legend(fontsize=8)
    ax.set_ylabel("Cumulative P&L ($)")
    ax.set_title("Equity Curve")
    ax.grid(True, alpha=0.3)

    # 2. Drawdown
    ax = axes[0, 1]
    ax.fill_between(daily["date"], daily["drawdown"], 0, alpha=0.5, color="crimson")
    ax.set_ylabel("Drawdown ($)")
    ax.set_title(f"Drawdown (max ${stats['max_dd']:,.0f})")
    ax.grid(True, alpha=0.3)

    # 3. Monthly P&L bars
    ax = axes[1, 0]
    colors = ["forestgreen" if v > 0 else "crimson" for v in monthly["gross_pnl"]]
    ax.bar(range(len(monthly)), monthly["gross_pnl"], color=colors, alpha=0.75)
    ax.set_xticks(range(len(monthly)))
    ax.set_xticklabels(monthly["month"], rotation=45, fontsize=7)
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_ylabel("Monthly P&L ($)")
    ax.set_title(f"Monthly P&L ({(monthly['gross_pnl']>0).sum()}/{len(monthly)} profitable)")
    ax.grid(True, alpha=0.3, axis="y")

    # 4. Trade P&L distribution
    ax = axes[1, 1]
    base_trades = tdf[~tdf["high_conviction"]]["dollar_pnl"]
    hc_trades = tdf[tdf["high_conviction"]]["dollar_pnl"]
    if len(base_trades) > 0:
        ax.hist(base_trades, bins=40, alpha=0.6, label=f"Base 1x (n={len(base_trades)})",
                color="steelblue")
    if len(hc_trades) > 0:
        ax.hist(hc_trades, bins=20, alpha=0.6, label=f"High conv 3x (n={len(hc_trades)})",
                color="orange")
    ax.axvline(0, color="gray", lw=0.5)
    ax.set_xlabel("P&L ($)")
    ax.set_title("Trade P&L Distribution")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 5. Daily P&L scatter colored by confidence
    ax = axes[2, 0]
    spread_only = tdf[tdf["type"] == "debit_spread"]
    sc = ax.scatter(spread_only["p_big"], spread_only["dollar_pnl"],
                    c=spread_only["actual_ret"], cmap="RdYlGn", alpha=0.5, s=15,
                    vmin=-2, vmax=2)
    ax.axhline(0, color="gray", lw=0.5, ls="--")
    ax.axvline(0.20, color="orange", lw=1, ls=":", label="High conv threshold")
    ax.set_xlabel("P(big move)")
    ax.set_ylabel("Spread P&L ($)")
    ax.set_title("P&L vs Model Confidence")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.colorbar(sc, ax=ax, label="Actual Return %")

    # 6. Rolling 20-day P&L
    ax = axes[2, 1]
    if len(daily) >= 20:
        rolling = daily["dollar_pnl"].rolling(20).sum()
        ax.plot(daily["date"], rolling, lw=1.2, color="steelblue")
        ax.fill_between(daily["date"], rolling, 0,
                        where=(rolling > 0), alpha=0.2, color="forestgreen")
        ax.fill_between(daily["date"], rolling, 0,
                        where=(rolling <= 0), alpha=0.2, color="crimson")
        ax.axhline(0, color="gray", lw=0.5, ls="--")
    ax.set_ylabel("Rolling 20-day P&L ($)")
    ax.set_title("20-Day Rolling P&L")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / fname, dpi=150)
    plt.close()
    print(f"  Plot saved to {OUTPUT_DIR / fname}")


# ─── Probability-bucketed analysis ───

def prob_bucket_analysis(results: dict, verbose: bool = True):
    """Analyze model performance by probability bucket."""
    oos = results["oos"]
    probs = oos["probs_big"]
    actual_big = oos["actual_big"]
    actual_abs = oos["actual_abs_ret"]

    if verbose:
        print("\n" + "=" * 60)
        print("  Probability-Bucketed Analysis")
        print("=" * 60)
        print(f"    {'Bucket':>12} {'N':>5} {'ActBig%':>8} {'AvgAbsRet':>10} {'MedianAbs':>10}")

    buckets = [(0, 0.15), (0.15, 0.25), (0.25, 0.35), (0.35, 0.50), (0.50, 1.01)]
    for lo, hi in buckets:
        mask = (probs >= lo) & (probs < hi)
        n = mask.sum()
        if n == 0:
            continue
        big_rate = actual_big[mask].mean()
        avg_abs = actual_abs[mask].mean()
        med_abs = np.median(actual_abs[mask])
        if verbose:
            label = f"[{lo:.2f}, {hi:.2f})"
            print(f"    {label:>12} {n:>5} {big_rate:>7.1%} {avg_abs:>9.3f}% {med_abs:>9.3f}%")


# ─── Plotting ───

def plot_results_v2(results: dict, bt_results: dict, fname: str = "model_v2.png"):
    """Plot comprehensive v2 results."""
    oos = results["oos"]
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(
        f"0DTE Prediction Model v2 — Walk-Forward OOS\n"
        f"AUC(big)={results['auc_big']:.3f} | AUC(up)={results['auc_up']:.3f} | "
        f"AUC(down)={results['auc_down']:.3f} | DirClf={results['dir_clf_accuracy']*100:.1f}%",
        fontsize=12,
    )

    # 1. Predicted vs actual returns
    ax = axes[0, 0]
    ax.scatter(oos["actual_ret"], oos["preds_ret"], alpha=0.4, s=10, c=oos["actual_big"],
               cmap="coolwarm")
    lims = [min(oos["actual_ret"].min(), oos["preds_ret"].min()),
            max(oos["actual_ret"].max(), oos["preds_ret"].max())]
    ax.plot(lims, lims, "r--", lw=0.5)
    ax.axhline(0, color="gray", lw=0.5); ax.axvline(0, color="gray", lw=0.5)
    ax.set_xlabel("Actual Return %"); ax.set_ylabel("Predicted Return %")
    ax.set_title("Predicted vs Actual (red=big move)")
    ax.grid(True, alpha=0.3)

    # 2. Probability calibration
    ax = axes[0, 1]
    probs = oos["probs_big"]
    actuals = oos["actual_big"]
    bins = np.linspace(0, 1, 11)
    bin_means, bin_true, bin_n = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi)
        if mask.sum() > 0:
            bin_means.append((lo + hi) / 2)
            bin_true.append(actuals[mask].mean())
            bin_n.append(mask.sum())
    ax.plot([0, 1], [0, 1], "r--", lw=0.5, label="Perfect")
    ax.scatter(bin_means, bin_true, s=[max(n*2, 20) for n in bin_n], zorder=5)
    for bm, bt, bn in zip(bin_means, bin_true, bin_n):
        ax.annotate(f"n={bn}", (bm, bt), fontsize=7, ha="center", va="bottom")
    ax.set_xlabel("Predicted P(big move)"); ax.set_ylabel("Actual Rate")
    ax.set_title("Probability Calibration"); ax.legend(); ax.grid(True, alpha=0.3)

    # 3. Straddle cumulative P&L (best cost scenario)
    ax = axes[0, 2]
    if bt_results:
        best_cost = min(bt_results.keys(), key=lambda c: -bt_results[c].get("pf", 0))
        best = bt_results[best_cost]
        cum_pnl = np.cumsum(best["pnl_series"])
        ax.plot(cum_pnl, lw=1.2)
        ax.axhline(0, color="gray", lw=0.5, ls="--")
        ax.set_xlabel("Trade #"); ax.set_ylabel("Cumulative P&L %")
        ax.set_title(f"Straddle (cost={best_cost:.1f}%, thresh={best['threshold']:.2f})")
        ax.text(0.05, 0.95,
                f"Trades: {best['n_trades']}\nWR: {best['win_rate']:.1%}\n"
                f"PF: {best['pf']:.2f}\nSharpe: {best['sharpe']:.2f}\nCum: {best['cum_pnl']:.1f}%",
                transform=ax.transAxes, va="top", fontsize=8,
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No straddle results", ha="center", va="center", transform=ax.transAxes)

    # 4. Directional classifier: P(up) vs P(down) scatter
    ax = axes[1, 0]
    ax.scatter(oos["probs_up"], oos["probs_down"], alpha=0.4, s=10,
               c=np.sign(oos["actual_ret"]), cmap="RdYlGn", vmin=-1, vmax=1)
    ax.plot([0, 1], [0, 1], "k--", lw=0.5)
    ax.set_xlabel("P(big UP)"); ax.set_ylabel("P(big DOWN)")
    ax.set_title("Directional Probs (green=up, red=down)")
    ax.grid(True, alpha=0.3)

    # 5. Abs return distribution by model confidence
    ax = axes[1, 1]
    low_conf = probs < 0.25
    mid_conf = (probs >= 0.25) & (probs < 0.45)
    high_conf = probs >= 0.45
    labels_masks = [("Low (<0.25)", low_conf), ("Mid (0.25-0.45)", mid_conf), ("High (>=0.45)", high_conf)]
    for label, mask in labels_masks:
        if mask.sum() > 0:
            ax.hist(oos["actual_abs_ret"][mask], bins=25, alpha=0.5,
                    label=f"{label} (n={mask.sum()}, med={np.median(oos['actual_abs_ret'][mask]):.2f}%)")
    ax.axvline(0.75, color="red", ls="--", lw=0.5, label="Big move threshold")
    ax.set_xlabel("|Return| %"); ax.set_title("Abs Return by Confidence")
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    # 6. Rolling window AUC
    ax = axes[1, 2]
    windows = results["windows"]
    if len(windows) > 0:
        labels = [w["window"] for w in windows]
        big_actual = [w["big_actual"] for w in windows]
        ns = [w["n"] for w in windows]
        big_rate = [b/n if n > 0 else 0 for b, n in zip(big_actual, ns)]
        ax.bar(range(len(labels)), big_rate, alpha=0.5, label="Big move rate")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, fontsize=7)
        ax.set_ylabel("Big Move Rate")
        ax.set_title("Big Move Rate by Window")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / fname, dpi=150)
    plt.close()
    print(f"  Plot saved to {OUTPUT_DIR / fname}")


# ─── Feature importance ───

def get_feature_importance(df: pd.DataFrame) -> pd.DataFrame:
    X, targets = prepare_data(df)
    X = X.fillna(X.median())
    clf = _make_clf()
    clf.fit(X.values, targets["is_big_move"])
    imp = pd.DataFrame({
        "feature": X.columns.tolist(),
        "importance": clf.feature_importances_,
    }).sort_values("importance", ascending=False)
    return imp


# ─── Main ───

def main():
    from features import build_dataset

    sys.stdout = os.fdopen(sys.stdout.fileno(), "w", buffering=1)

    print("=" * 60)
    print("  0DTE Prediction Model v2")
    print("=" * 60)

    t0 = tm.time()

    # Informational: compare prediction times (NOT used to select which to trade)
    PROD_PRED_MIN = 660  # 11:00 AM — fixed production time, avoids selection bias
    for pred_min in [585, 600, 630, 660]:
        hr, mn = pred_min // 60, pred_min % 60
        print(f"\n  Building dataset @ {hr}:{mn:02d}...")
        df = build_dataset(pred_time_min=pred_min, verbose=False)
        if len(df) < 50:
            print(f"    Only {len(df)} days — skipping")
            continue

        print(f"    {len(df)} days, {df['is_big_move'].sum()} big moves ({df['is_big_move'].mean()*100:.1f}%)")
        results = walk_forward_cv(df, train_months=6, test_months=1, verbose=False)

        auc_big = results["auc_big"]
        auc_up = results.get("auc_up", 0)
        auc_dn = results.get("auc_down", 0)
        tag = " ← PRODUCTION" if pred_min == PROD_PRED_MIN else ""
        print(f"    AUC(big)={auc_big:.3f} AUC(up)={auc_up:.3f} AUC(dn)={auc_dn:.3f} "
              f"DirClf={results['dir_clf_accuracy']*100:.1f}% "
              f"DirReg={results['dir_accuracy']*100:.1f}% R²={results['ret_r2']:.3f}{tag}")

    # Use fixed production time for all reporting (no selection bias)
    print(f"\n  Production prediction time: {PROD_PRED_MIN // 60}:{PROD_PRED_MIN % 60:02d}")
    best_df = build_dataset(pred_time_min=PROD_PRED_MIN, verbose=False)
    best_results = walk_forward_cv(best_df, train_months=6, test_months=1, verbose=False)
    best_pred_min = PROD_PRED_MIN

    if best_results is None:
        print("  No valid results. Need more data.")
        return

    # Full analysis on production time
    print_results(best_results)
    prob_bucket_analysis(best_results)
    bt_results = straddle_backtest(best_results)
    plot_results_v2(best_results, bt_results)

    # Combined strategy backtest
    combo_stats = combined_strategy_backtest(best_results, best_df,
                                             pred_time_min=PROD_PRED_MIN)
    plot_combined_backtest(combo_stats)

    # Feature importance
    print("\n  Feature importance (full dataset):")
    imp = get_feature_importance(best_df)
    for _, row in imp.head(20).iterrows():
        bar = "█" * int(row["importance"] / imp["importance"].max() * 30)
        print(f"    {row['feature']:<25} {bar} {int(row['importance'])}")

    # Save features
    best_df.to_parquet(OUTPUT_DIR / "features_v2.parquet")

    print(f"\n  Total time: {tm.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
