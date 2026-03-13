"""
0DTE Strategy C — Live Trader (Dual-Session)
=============================================
Runs the dual-session 0DTE strategy on SPY options via Tradier paper trading:

  - AM session (11:00 AM ET): 1x debit spread (ATM call/put, 0.75σ wide)
  - PM session ( 1:00 PM ET): 1x debit spread (independent signal)

Two independent signals per day. Direction from pred_ret regressor.
Spread width dynamically sized from ATM IV and hours remaining.
Separate model sets trained for each session's prediction time.

Daily flow:
  1. 11:00 AM — fetch data, run AM model, execute AM spread
  2.  1:00 PM — fetch data, run PM model, execute PM spread
  3.  3:55 PM — log EOD settlement (SPY close, spread P&L)
  4. Log everything as NDJSON for trade reconstruction

Usage:
    # Standalone
    python live_trader.py

    # As service via entrypoint.py
    (registered automatically when ZERO_DTE_ENABLED=true)
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import pickle
import sys
import time as tm
from collections import deque
from datetime import datetime, date, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

# Add project paths
_SCRIPT_DIR = Path(__file__).parent
_REPO_ROOT = _SCRIPT_DIR.parent.parent
sys.path.insert(0, str(_SCRIPT_DIR))
sys.path.insert(0, str(_REPO_ROOT / "current" / "order_tool"))

from bsm import implied_vol, time_to_expiry_intraday, bs_price
from features import (
    build_pre_open_features, build_post_open_features,
    get_available_days, load_underlying, load_chain, load_chain_meta,
    load_vix_proxy, minutes_from_midnight,
)
from model import FEATURE_COLS, _make_clf, _make_reg, prepare_data
from features import build_dataset

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

ET = ZoneInfo("US/Eastern")
logger = logging.getLogger("zero_dte")
logger.setLevel(logging.DEBUG)
if not logger.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s - %(message)s"
    ))
    logger.addHandler(h)

# ─── Config ──────────────────────────────────────────────────────────────────

POLYGON_KEY = os.environ.get(
    "POLYGON_API_KEY",
    os.environ.get("POLYGON_API_KY", "YOUR_POLYGON_API_KEY"),
)
POLYGON_BASE = "https://api.polygon.io"

# Tradier paper trading uses sandbox (separate keys from production)
SANDBOX_TRADIER_BASE_URL = "https://sandbox.tradier.com"
SANDBOX_TRADIER_API_KEY = os.environ.get("SANDBOX_TRADIER_API_KEY", "")
SANDBOX_TRADIER_ACCOUNT_ID = os.environ.get("SANDBOX_TRADIER_ACCOUNT_ID", "")

# Session times (Strategy C: dual-session)
PRED_TIME_MIN    = 660        # AM session: 11:00 AM ET
PM_PRED_TIME_MIN = 780        # PM session:  1:00 PM ET
CLOSE_TIME_MIN   = 955        # 3:55 PM ET — log settlement before expiry

# Position sizing — 1x debit spread per session, no tiering
SPREAD_CONTRACTS = int(os.environ.get("ZERO_DTE_SPREAD_CONTRACTS", "1"))
DEBIT_WIDTH_SIGMA = float(os.environ.get("ZERO_DTE_DEBIT_WIDTH_SIGMA", "0.75"))


def _hours_remaining(pred_time_min: int) -> float:
    """Hours from prediction time to 4 PM (960 min from midnight)."""
    return (960 - pred_time_min) / 60.0

DRY_RUN = os.environ.get("ZERO_DTE_DRY_RUN", "true").lower() == "true"

# Log paths — use persistent disk on Render so logs survive restarts
LOG_DIR = Path(os.environ.get("ZERO_DTE_DATA_DIR", str(_SCRIPT_DIR / "data"))) / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
TRADE_LOG = LOG_DIR / "trades.ndjson"
EVENT_LOG = LOG_DIR / "events.ndjson"


# ─── NDJSON Logging ─────────────────────────────────────────────────────────

def _log_ndjson(path: Path, data: dict):
    data["ts"] = datetime.now(ET).isoformat()
    with open(path, "a") as f:
        f.write(json.dumps(data, default=str) + "\n")


def log_trade(trade: dict):
    _log_ndjson(TRADE_LOG, trade)


def log_event(event: dict):
    _log_ndjson(EVENT_LOG, event)


# ─── Polygon Live Data ──────────────────────────────────────────────────────

def _polygon_get(url: str, params: dict) -> dict:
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


def fetch_live_bars(ticker: str, d: date) -> pd.DataFrame:
    """Fetch today's 1m bars from Polygon (no caching — live data)."""
    ds = d.isoformat()
    data = _polygon_get(
        f"{POLYGON_BASE}/v2/aggs/ticker/{ticker}/range/1/minute/{ds}/{ds}",
        {"adjusted": "true", "sort": "asc", "limit": 50000},
    )
    results = data.get("results", [])
    if not results:
        return pd.DataFrame()

    df = pd.DataFrame(results)
    df["ts"] = pd.to_datetime(df["t"], unit="ms").dt.tz_localize("UTC").dt.tz_convert(ET)
    df = df.rename(columns={"o": "o", "h": "h", "l": "l", "c": "c", "v": "vol"})
    if "vw" in df.columns:
        df = df.rename(columns={"vw": "vwap"})
    if "n" in df.columns:
        df = df.rename(columns={"n": "trades"})
    t = df["ts"].dt.time
    df = df[(t >= time(9, 30)) & (t < time(16, 0))].copy()
    keep = [c for c in ["ts", "o", "h", "l", "c", "vol", "vwap", "trades"] if c in df.columns]
    return df[keep].reset_index(drop=True)


def fetch_live_options_chain(d: date, atm_price: float, n_strikes: int = 10) -> tuple[pd.DataFrame, dict]:
    """Fetch today's 0DTE options chain from Polygon."""
    atm = round(atm_price)
    strikes = [atm + i for i in range(-n_strikes, n_strikes + 1)]

    tickers = []
    ticker_meta = {}
    for strike in strikes:
        for cp in ["C", "P"]:
            t = f"O:SPY{d:%y%m%d}{cp}{int(round(strike * 1000)):08d}"
            tickers.append(t)
            ticker_meta[t] = (strike, cp)

    all_frames = []
    for ticker in tickers:
        ds = d.isoformat()
        data = _polygon_get(
            f"{POLYGON_BASE}/v2/aggs/ticker/{ticker}/range/1/minute/{ds}/{ds}",
            {"adjusted": "true", "sort": "asc", "limit": 50000},
        )
        rows = data.get("results", [])
        if not rows:
            continue
        df = pd.DataFrame(rows)
        df["ts"] = pd.to_datetime(df["t"], unit="ms").dt.tz_localize("UTC").dt.tz_convert(ET)
        df = df.rename(columns={"o": "o", "h": "h", "l": "l", "c": "c", "v": "vol"})
        if "vw" in df.columns:
            df = df.rename(columns={"vw": "vwap"})
        t = df["ts"].dt.time
        df = df[(t >= time(9, 30)) & (t < time(16, 0))].copy()
        keep = [c for c in ["ts", "o", "h", "l", "c", "vol", "vwap"] if c in df.columns]
        df = df[keep].reset_index(drop=True)
        strike, cp = ticker_meta[ticker]
        df["strike"] = strike
        df["cp"] = cp
        df["option_ticker"] = ticker
        all_frames.append(df)

    if not all_frames:
        return pd.DataFrame(), {}

    chain = pd.concat(all_frames, ignore_index=True)
    meta = {
        "date": d.isoformat(),
        "atm": float(atm),
        "n_contracts": len(all_frames),
        "n_strikes": len(strikes),
        "strikes": [float(s) for s in strikes],
    }
    return chain, meta


# ─── Tradier Client (Paper Trading) ─────────────────────────────────────────

class TradierPaperClient:
    """Simplified Tradier client for SPY 0DTE options on paper trading."""

    def __init__(self, api_key: str, account_id: str,
                 base_url: str = "https://sandbox.tradier.com"):
        self.api_key = api_key
        self.account_id = account_id
        self.base_url = base_url
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
        })
        self._calls: deque = deque()

    def _rate_limit(self):
        now = tm.time()
        while self._calls and self._calls[0] < now - 60:
            self._calls.popleft()
        if len(self._calls) >= 55:
            wait = 60 - (now - self._calls[0]) + 0.5
            tm.sleep(max(0, wait))
        self._calls.append(tm.time())

    def _request(self, method: str, path: str,
                 params: dict = None, data: dict = None) -> dict:
        self._rate_limit()
        url = f"{self.base_url}{path}"
        for attempt in range(3):
            try:
                resp = self.session.request(method, url, params=params,
                                            data=data, timeout=15)
            except requests.RequestException as e:
                logger.warning(f"Tradier request failed (attempt {attempt+1}): {e}")
                if attempt < 2:
                    tm.sleep(2 ** (attempt + 1))
                    continue
                raise
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 429:
                wait = int(resp.headers.get("Retry-After", 10))
                tm.sleep(wait)
                continue
            if resp.status_code >= 500:
                tm.sleep(2 ** (attempt + 1))
                continue
            raise RuntimeError(f"Tradier {resp.status_code}: {resp.text[:300]}")
        raise RuntimeError(f"Tradier max retries on {path}")

    def get_quote(self, symbol: str = "SPY") -> dict:
        data = self._request("GET", "/v1/markets/quotes",
                             params={"symbols": symbol})
        quote = data.get("quotes", {}).get("quote", {})
        if isinstance(quote, list):
            quote = quote[0]
        return quote

    def get_option_chain(self, expiration: str) -> list[dict]:
        data = self._request("GET", "/v1/markets/options/chains",
                             params={"symbol": "SPY", "expiration": expiration,
                                     "greeks": "true"})
        options = data.get("options", {}).get("option", [])
        if isinstance(options, dict):
            options = [options]
        return options or []

    def buy_option(self, option_symbol: str, quantity: int = 1,
                   price: float = None, tag: str = "") -> str:
        form = {
            "class": "option",
            "symbol": "SPY",
            "option_symbol": option_symbol,
            "side": "buy_to_open",
            "quantity": str(quantity),
            "type": "limit" if price else "market",
            "duration": "day",
        }
        if price is not None:
            form["price"] = f"{price:.2f}"
        if tag:
            form["tag"] = tag

        data = self._request("POST",
                              f"/v1/accounts/{self.account_id}/orders",
                              data=form)
        order = data.get("order", {})
        order_id = str(order.get("id", ""))
        logger.info(f"Tradier BUY: {order_id} | {option_symbol} @ ${price}")
        return order_id

    def sell_option(self, option_symbol: str, quantity: int = 1,
                    price: float = None, tag: str = "") -> str:
        form = {
            "class": "option",
            "symbol": "SPY",
            "option_symbol": option_symbol,
            "side": "sell_to_open",
            "quantity": str(quantity),
            "type": "limit" if price else "market",
            "duration": "day",
        }
        if price is not None:
            form["price"] = f"{price:.2f}"
        if tag:
            form["tag"] = tag

        data = self._request("POST",
                              f"/v1/accounts/{self.account_id}/orders",
                              data=form)
        order = data.get("order", {})
        order_id = str(order.get("id", ""))
        logger.info(f"Tradier SELL: {order_id} | {option_symbol} @ ${price}")
        return order_id

    def place_iron_condor(self, expiration: str, spy_price: float,
                          otm_strikes: int = 3, wing_width: int = 3,
                          quantity: int = 1, tag: str = "") -> dict:
        """Place iron condor as a multi-leg order.

        IC structure:
          - Sell OTM put  (ATM - otm_strikes)
          - Buy OTM put   (ATM - otm_strikes - wing_width)
          - Sell OTM call  (ATM + otm_strikes)
          - Buy OTM call   (ATM + otm_strikes + wing_width)
        """
        atm = round(spy_price)
        short_put = atm - otm_strikes
        long_put = short_put - wing_width
        short_call = atm + otm_strikes
        long_call = short_call + wing_width

        # Build Tradier option symbols: SPY{YYMMDD}{C/P}{STRIKE*1000:08d}
        def _sym(strike, cp):
            exp_dt = datetime.strptime(expiration, "%Y-%m-%d")
            return f"SPY{exp_dt:%y%m%d}{cp}{int(strike * 1000):08d}"

        sym_sp = _sym(short_put, "P")
        sym_lp = _sym(long_put, "P")
        sym_sc = _sym(short_call, "C")
        sym_lc = _sym(long_call, "C")

        form = {
            "class": "multileg",
            "symbol": "SPY",
            "type": "credit",
            "duration": "day",
            # Leg 0: sell put
            "option_symbol[0]": sym_sp,
            "side[0]": "sell_to_open",
            "quantity[0]": str(quantity),
            # Leg 1: buy put
            "option_symbol[1]": sym_lp,
            "side[1]": "buy_to_open",
            "quantity[1]": str(quantity),
            # Leg 2: sell call
            "option_symbol[2]": sym_sc,
            "side[2]": "sell_to_open",
            "quantity[2]": str(quantity),
            # Leg 3: buy call
            "option_symbol[3]": sym_lc,
            "side[3]": "buy_to_open",
            "quantity[3]": str(quantity),
        }
        if tag:
            form["tag"] = tag

        data = self._request("POST",
                              f"/v1/accounts/{self.account_id}/orders",
                              data=form)
        order = data.get("order", {})
        order_id = str(order.get("id", ""))
        logger.info(f"Tradier IC: {order_id} | "
                     f"SP={sym_sp} LP={sym_lp} SC={sym_sc} LC={sym_lc}")

        return {
            "order_id": order_id,
            "short_put": short_put,
            "long_put": long_put,
            "short_call": short_call,
            "long_call": long_call,
            "sym_sp": sym_sp,
            "sym_lp": sym_lp,
            "sym_sc": sym_sc,
            "sym_lc": sym_lc,
            "max_loss": (wing_width - 0) * 100 * quantity,  # approx, credit reduces it
        }

    def get_order(self, order_id: str) -> dict:
        data = self._request("GET",
                              f"/v1/accounts/{self.account_id}/orders/{order_id}")
        return data.get("order", {})

    def close_position(self, option_symbol: str, quantity: int = 1) -> str:
        """Close an open position at market."""
        form = {
            "class": "option",
            "symbol": "SPY",
            "option_symbol": option_symbol,
            "side": "sell_to_close",
            "quantity": str(quantity),
            "type": "market",
            "duration": "day",
        }
        data = self._request("POST",
                              f"/v1/accounts/{self.account_id}/orders",
                              data=form)
        order = data.get("order", {})
        return str(order.get("id", ""))


# ─── Model Training ─────────────────────────────────────────────────────────

class ZeroDTEModels:
    """Holds trained models for live inference."""

    # Cache trained models to persistent disk so restarts skip retraining
    _MODEL_CACHE_DIR = Path(os.environ.get(
        "ZERO_DTE_DATA_DIR", str(_SCRIPT_DIR / "data"))) / "model_cache"

    def __init__(self):
        self.clf_big = None
        self.clf_up = None
        self.clf_down = None
        self.reg_ret = None
        self.feature_cols = []
        self.feature_medians = {}
        self.trained_on = 0

    def _cache_path(self, pred_time_min: int) -> Path:
        session = "am" if pred_time_min == PRED_TIME_MIN else "pm"
        return self._MODEL_CACHE_DIR / f"models_{session}.pkl"

    def _save_models(self, pred_time_min: int):
        """Pickle trained models + metadata to disk."""
        self._MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "clf_big": self.clf_big,
            "clf_up": self.clf_up,
            "clf_down": self.clf_down,
            "reg_ret": self.reg_ret,
            "feature_cols": self.feature_cols,
            "feature_medians": self.feature_medians,
            "trained_on": self.trained_on,
        }
        with open(self._cache_path(pred_time_min), "wb") as f:
            pickle.dump(payload, f)
        logger.info(f"Saved model cache ({self.trained_on} days)")

    def _load_cached_models(self, pred_time_min: int) -> bool:
        """Load cached models if they exist and are reasonably fresh.

        Returns True if cache was loaded (skip training), False otherwise.
        """
        path = self._cache_path(pred_time_min)
        if not path.exists():
            return False

        try:
            with open(path, "rb") as f:
                payload = pickle.load(f)
            cached_days = payload.get("trained_on", 0)

            # Check freshness: if available data grew >10 days since cache,
            # retrain to incorporate new data
            available = len(get_available_days())
            if available > cached_days + 10:
                logger.info(f"Model cache stale ({cached_days} days, "
                            f"now {available} available) — retraining")
                return False

            self.clf_big = payload["clf_big"]
            self.clf_up = payload["clf_up"]
            self.clf_down = payload["clf_down"]
            self.reg_ret = payload["reg_ret"]
            self.feature_cols = payload["feature_cols"]
            self.feature_medians = payload["feature_medians"]
            self.trained_on = cached_days
            logger.info(f"Loaded cached models ({cached_days} days) — skipping training")
            session = "AM" if pred_time_min == PRED_TIME_MIN else "PM"
            log_event({
                "event_type": "model_cache_loaded",
                "session": session,
                "n_days": cached_days,
                "n_features": len(self.feature_cols),
            })
            return True
        except Exception as e:
            logger.warning(f"Failed to load model cache: {e}")
            return False

    def train(self, pred_time_min: int = 660):
        """Train on all available historical data.

        If no cached data exists (e.g., fresh Render deploy), fetches
        recent history from Polygon first (~6 months minimum).
        Saves trained models to disk so subsequent restarts skip training.
        """
        # Try loading cached models first
        if self._load_cached_models(pred_time_min):
            return

        logger.info("Training models on historical data...")
        t0 = tm.time()

        # Check if we have enough cached data; if not, bootstrap from Polygon
        available = get_available_days()
        if len(available) < 50:
            logger.info(f"Only {len(available)} cached days — bootstrapping from Polygon...")
            self._bootstrap_historical_data()

        # Build dataset from cached data
        df = build_dataset(pred_time_min=pred_time_min, verbose=False)
        if len(df) < 50:
            raise RuntimeError(f"Only {len(df)} training days — need at least 50")

        X, targets = prepare_data(df)
        self.feature_cols = list(X.columns)

        # Store medians for filling NaN at inference time, then fill for training
        self.feature_medians = {col: float(X[col].median()) for col in X.columns}
        X = X.fillna(self.feature_medians)

        # Train all models on full data
        self.clf_big = _make_clf()
        self.clf_big.fit(X.values, targets["is_big_move"])

        self.clf_up = _make_clf()
        if targets["is_big_up"].sum() >= 3:
            self.clf_up.fit(X.values, targets["is_big_up"])
        else:
            self.clf_up = None

        self.clf_down = _make_clf()
        if targets["is_big_down"].sum() >= 3:
            self.clf_down.fit(X.values, targets["is_big_down"])
        else:
            self.clf_down = None

        self.reg_ret = _make_reg()
        self.reg_ret.fit(X.values, targets["remaining_ret"])

        self.trained_on = len(df)
        elapsed = tm.time() - t0
        logger.info(f"Models trained on {len(df)} days in {elapsed:.1f}s")
        logger.info(f"  Big moves: {targets['is_big_move'].sum()} "
                     f"({targets['is_big_move'].mean()*100:.1f}%)")
        logger.info(f"  Features: {len(self.feature_cols)}")

        log_event({
            "event_type": "model_trained",
            "session": "AM" if pred_time_min == PRED_TIME_MIN else "PM",
            "pred_time_min": pred_time_min,
            "n_days": len(df),
            "n_big_moves": int(targets["is_big_move"].sum()),
            "n_features": len(self.feature_cols),
            "elapsed_s": round(elapsed, 1),
        })

        # Cache to disk so next restart skips training
        self._save_models(pred_time_min)

    def _bootstrap_historical_data(self):
        """Fetch historical SPY + UVXY + options data from Polygon for training.

        Fetches ~12 months of data. This is slow (~10-20 min) but only
        happens once on a fresh deploy. Data is cached to disk afterward.
        """
        from fetch_data import (
            fetch_1m_bars, fetch_0dte_chain_day, get_trading_days,
            CACHE_UNDERLYING, CACHE_VIX,
        )

        end = date.today() - timedelta(days=1)
        start = end - timedelta(days=400)  # ~13 months to get ~260 trading days

        logger.info(f"Fetching trading days {start} to {end}...")
        days = get_trading_days(start, end)
        logger.info(f"Found {len(days)} trading days to fetch")

        for i, d in enumerate(days):
            # Underlying + VIX proxy
            fetch_1m_bars("SPY", d, CACHE_UNDERLYING)
            fetch_1m_bars("UVXY", d, CACHE_VIX)

            # Options chain (slower — ~42 API calls per day)
            fetch_0dte_chain_day(d, n_strikes=10)

            if (i + 1) % 25 == 0:
                logger.info(f"  Bootstrap: {i+1}/{len(days)} days fetched")

        logger.info(f"Bootstrap complete: {len(days)} days")

    def predict(self, features: dict) -> dict:
        """Run inference on a single day's features."""
        # Build feature vector
        X = np.array([features.get(col, self.feature_medians.get(col, 0.0))
                       for col in self.feature_cols]).reshape(1, -1)

        # Replace NaN with median
        for i, col in enumerate(self.feature_cols):
            if np.isnan(X[0, i]):
                X[0, i] = self.feature_medians.get(col, 0.0)

        result = {
            "p_big": float(self.clf_big.predict_proba(X)[0, 1]),
        }
        if self.clf_up is not None:
            result["p_up"] = float(self.clf_up.predict_proba(X)[0, 1])
        else:
            result["p_up"] = 0.0
        if self.clf_down is not None:
            result["p_down"] = float(self.clf_down.predict_proba(X)[0, 1])
        else:
            result["p_down"] = 0.0
        result["pred_ret"] = float(self.reg_ret.predict(X)[0])

        return result


# ─── Live Feature Computation ───────────────────────────────────────────────

def compute_live_features(today: date, pred_time_min: int,
                          und: pd.DataFrame, uvxy: pd.DataFrame,
                          chain: pd.DataFrame, meta: dict,
                          historical_days: list[date],
                          und_cache: dict) -> dict:
    """Compute features for today using live data + historical cache."""
    # Find where today sits in the historical sequence
    all_days = sorted(set(historical_days + [today]))
    day_idx = all_days.index(today)

    # Need a combined cache: historical + today's live data
    combined_cache = dict(und_cache)
    combined_cache[today] = und

    # Pre-open features
    pre = build_pre_open_features(day_idx, all_days, combined_cache)
    if not pre:
        logger.warning("Failed to compute pre-open features")
        return {}

    # Post-open features
    post = build_post_open_features(today, pred_time_min, und, uvxy, chain, meta)
    if not post:
        logger.warning("Failed to compute post-open features")
        return {}

    features = {**pre, **post}
    logger.info(f"Computed {len(features)} features for {today}")
    return features


# ─── Main Trader Class ──────────────────────────────────────────────────────

class ZeroDTELiveTrader:
    """Live trader for Strategy C (dual-session AM + PM)."""

    TRADE_LOG_FILE = str(TRADE_LOG)
    EVENT_LOG_FILE = str(EVENT_LOG)

    def __init__(self, dry_run: bool = True):
        self.dry_run = dry_run
        self.am_models = ZeroDTEModels()
        self.pm_models = ZeroDTEModels()
        self.tradier = None
        self.am_signal = None
        self.pm_signal = None
        self.today_trades = []
        self._eod_logged = False
        self._historical_days = []
        self._und_cache = {}

    async def initialize(self):
        """Train AM + PM models and set up Tradier client."""
        logger.info("=" * 50)
        logger.info("0DTE Strategy C (Dual-Session) — Initializing")
        logger.info(f"  Mode: {'DRY RUN' if self.dry_run else 'LIVE PAPER'}")
        logger.info(f"  AM session: {PRED_TIME_MIN // 60}:{PRED_TIME_MIN % 60:02d} ET "
                     f"({_hours_remaining(PRED_TIME_MIN):.0f}h remaining)")
        logger.info(f"  PM session: {PM_PRED_TIME_MIN // 60}:{PM_PRED_TIME_MIN % 60:02d} ET "
                     f"({_hours_remaining(PM_PRED_TIME_MIN):.0f}h remaining)")
        logger.info(f"  Each session: {SPREAD_CONTRACTS}x debit spread, {DEBIT_WIDTH_SIGMA}σ wide")
        logger.info("=" * 50)

        # Train models sequentially to avoid OOM on Render (512MB limit).
        # Each training loads all cached data into memory; running both
        # concurrently doubles peak usage and crashes the container.
        loop = asyncio.get_event_loop()
        logger.info("Training AM models...")
        await loop.run_in_executor(None, self.am_models.train, PRED_TIME_MIN)
        logger.info("Training PM models...")
        await loop.run_in_executor(None, self.pm_models.train, PM_PRED_TIME_MIN)

        # Load historical underlying for feature lookbacks
        self._historical_days = get_available_days()
        recent_days = self._historical_days[-25:]
        for d in recent_days:
            self._und_cache[d] = load_underlying(d)
        logger.info(f"Loaded {len(recent_days)} recent days for lookback features")

        # Set up Tradier (sandbox for paper trading)
        if not self.dry_run and SANDBOX_TRADIER_API_KEY and SANDBOX_TRADIER_ACCOUNT_ID:
            self.tradier = TradierPaperClient(
                api_key=SANDBOX_TRADIER_API_KEY,
                account_id=SANDBOX_TRADIER_ACCOUNT_ID,
                base_url=SANDBOX_TRADIER_BASE_URL,
            )
            logger.info(f"Tradier sandbox connected: {SANDBOX_TRADIER_BASE_URL}")
        else:
            logger.info("Tradier: DRY RUN mode (no orders will be placed)")

        log_event({
            "event_type": "trader_initialized",
            "dry_run": self.dry_run,
            "am_model_days": self.am_models.trained_on,
            "pm_model_days": self.pm_models.trained_on,
            "tradier_url": SANDBOX_TRADIER_BASE_URL,
        })

    async def run_session_signal(self, session: str,
                                models: ZeroDTEModels,
                                pred_time_min: int) -> dict | None:
        """Fetch live data, compute features, run model for one session.

        Args:
            session: "AM" or "PM"
            models: the ZeroDTEModels trained for this session's pred_time
            pred_time_min: minutes from midnight (660 for AM, 780 for PM)
        """
        today = datetime.now(ET).date()
        logger.info(f"[{session}] Running signal for {today}...")

        # Fetch live data from Polygon
        loop = asyncio.get_event_loop()
        und = await loop.run_in_executor(None, fetch_live_bars, "SPY", today)
        if len(und) < 10:
            logger.warning(f"[{session}] Not enough SPY bars for {today}: {len(und)}")
            return None

        uvxy = await loop.run_in_executor(None, fetch_live_bars, "UVXY", today)
        current_price = und.iloc[-1]["c"]
        logger.info(f"[{session}] SPY @ ${current_price:.2f} | {len(und)} bars")

        # Fetch options chain
        chain, meta = await loop.run_in_executor(
            None, fetch_live_options_chain, today, current_price
        )
        logger.info(f"[{session}] Options chain: {len(chain)} bars, "
                     f"{meta.get('n_contracts', 0)} contracts")

        # Compute features at this session's prediction time
        features = await loop.run_in_executor(
            None, compute_live_features,
            today, pred_time_min, und, uvxy, chain, meta,
            self._historical_days, self._und_cache,
        )
        if not features:
            logger.error(f"[{session}] Feature computation failed")
            return None

        # Run model
        prediction = models.predict(features)
        p_big = prediction["p_big"]
        p_up = prediction["p_up"]
        p_down = prediction["p_down"]
        pred_ret = prediction["pred_ret"]

        # Direction from pred_ret (primary), p_up/p_down as tiebreaker
        if abs(pred_ret) > 0.05:
            direction = "call" if pred_ret > 0 else "put"
        else:
            direction = "call" if p_up > p_down else "put"

        # Dynamic spread sizing based on IV and hours remaining
        avg_iv = np.nanmean([
            features.get("atm_call_iv", np.nan),
            features.get("atm_put_iv", np.nan),
        ])
        hours_rem = _hours_remaining(pred_time_min)
        t_frac = hours_rem / (24 * 365)
        sigma_dollars = avg_iv * np.sqrt(t_frac) * current_price if np.isfinite(avg_iv) else 1.5
        spread_width = round(DEBIT_WIDTH_SIGMA * sigma_dollars)
        spread_width = max(spread_width, 1)  # at least $1 wide

        signal = {
            "action": "DEBIT_SPREAD",
            "session": session,
            "pred_time_min": pred_time_min,
            "hours_remaining": hours_rem,
            "direction": direction,
            "p_big": p_big,
            "p_up": p_up,
            "p_down": p_down,
            "pred_ret": pred_ret,
            "spy_price": current_price,
            "atm_iv": avg_iv,
            "sigma_dollars": sigma_dollars,
            "spread_width": spread_width,
            "contracts": SPREAD_CONTRACTS,
        }

        # Store on the right session slot
        if session == "AM":
            self.am_signal = signal
        else:
            self.pm_signal = signal

        logger.info(f"[{session}] Signal: {direction.upper()} spread "
                     f"${spread_width} wide | P(big)={p_big:.3f} "
                     f"P(up)={p_up:.3f} P(down)={p_down:.3f} "
                     f"PredRet={pred_ret:+.3f}%")

        log_event({
            "event_type": "signal",
            "session": session,
            "date": today.isoformat(),
            **signal,
            "features_computed": len(features),
            "all_features": {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                             for k, v in features.items()},
        })

        return signal

    async def execute_signal(self, signal: dict):
        """Execute one session's debit spread signal."""
        today = datetime.now(ET).date()
        expiration = today.isoformat()
        await self._execute_debit_spread(signal, expiration)

    def _build_option_sym(self, expiration: str, strike: int, cp: str) -> str:
        """Build OCC option symbol: SPY{YYMMDD}{C/P}{STRIKE*1000:08d}."""
        exp_dt = datetime.strptime(expiration, "%Y-%m-%d")
        return f"SPY{exp_dt:%y%m%d}{cp}{int(strike * 1000):08d}"

    async def _place_and_fill(self, option_sym: str, quantity: int,
                              tag: str, expiration: str) -> dict:
        """Place limit order at ask, wait for fill, fallback to market.

        Returns dict with order_id, entry_price, status.
        """
        result = {"status": "pending"}
        chain = self.tradier.get_option_chain(expiration)
        match = [o for o in chain if o.get("symbol") == option_sym]
        if not match:
            result["status"] = "not_found"
            logger.warning(f"Option {option_sym} not found in chain")
            return result

        ask = match[0].get("ask", 0)
        if ask <= 0:
            result["status"] = "no_ask"
            logger.warning(f"No ask price for {option_sym}")
            return result

        # Place limit order at ask
        order_id = self.tradier.buy_option(
            option_sym, quantity=quantity, price=ask, tag=tag,
        )
        result["order_id"] = order_id
        result["limit_price"] = ask

        # Wait for fill (up to 30s)
        for _ in range(15):
            tm.sleep(2)
            order_info = self.tradier.get_order(order_id)
            status = order_info.get("status", "")
            if status == "filled":
                result["entry_price"] = float(order_info.get("avg_fill_price", ask))
                result["status"] = "filled"
                return result
            elif status in ("canceled", "rejected", "expired"):
                result["status"] = status
                return result

        # Cancel limit, retry as market
        logger.warning(f"Limit not filled in 30s, switching to market")
        try:
            self.tradier._request(
                "DELETE",
                f"/v1/accounts/{self.tradier.account_id}/orders/{order_id}",
            )
        except Exception:
            pass

        mkt_id = self.tradier.buy_option(
            option_sym, quantity=quantity, price=None, tag=f"{tag}_MKT",
        )
        result["order_id"] = mkt_id
        for _ in range(10):
            tm.sleep(1)
            order_info = self.tradier.get_order(mkt_id)
            if order_info.get("status") == "filled":
                result["entry_price"] = float(order_info.get("avg_fill_price", ask))
                result["status"] = "filled"
                return result

        result["status"] = "unfilled"
        return result

    async def _execute_debit_spread(self, signal: dict, expiration: str):
        """Buy ATM call/put spread (debit spread), width from IV."""
        spy_price = signal["spy_price"]
        direction = signal["direction"]
        spread_width = signal["spread_width"]
        qty = signal.get("contracts", SPREAD_CONTRACTS)
        atm = round(spy_price)
        cp = "C" if direction == "call" else "P"

        # For call spread: buy ATM call, sell OTM call (atm + width)
        # For put spread: buy ATM put, sell OTM put (atm - width)
        long_strike = atm
        short_strike = atm + spread_width if direction == "call" else atm - spread_width

        long_sym = self._build_option_sym(expiration, long_strike, cp)
        short_sym = self._build_option_sym(expiration, short_strike, cp)

        session = signal.get("session", "AM")
        logger.info(f"[{session}] DEBIT SPREAD: {qty}x {cp} {long_strike}/{short_strike} "
                     f"(width=${spread_width}) | σ=${signal['sigma_dollars']:.2f} "
                     f"| IV={signal.get('atm_iv', 0):.3f}")

        trade = {
            "strategy": "debit_spread",
            "session": session,
            "pred_time_min": signal.get("pred_time_min"),
            "hours_remaining": signal.get("hours_remaining"),
            "direction": direction,
            "long_symbol": long_sym,
            "short_symbol": short_sym,
            "long_strike": long_strike,
            "short_strike": short_strike,
            "spread_width": spread_width,
            "spy_price": spy_price,
            "p_big": signal["p_big"],
            "p_up": signal.get("p_up"),
            "p_down": signal.get("p_down"),
            "pred_ret": signal["pred_ret"],
            "atm_iv": signal.get("atm_iv"),
            "sigma_dollars": signal.get("sigma_dollars"),
            "contracts": qty,
            "status": "pending",
        }

        if self.dry_run or self.tradier is None:
            trade["status"] = "dry_run"
            trade["signal_time"] = datetime.now(ET).isoformat()

            # Estimate theoretical debit using BSM
            atm_iv = signal.get("atm_iv", 0.15)
            hours_rem = signal.get("hours_remaining", 5.0)
            T = hours_rem / (24 * 365)  # annualized
            r = 0.05
            cp_sign = 1.0 if direction == "call" else -1.0
            long_price = float(bs_price(spy_price, long_strike, T, r, atm_iv, cp_sign))
            short_price = float(bs_price(spy_price, short_strike, T, r, atm_iv, cp_sign))
            theoretical_debit = round(max(long_price - short_price, 0.01), 4)
            trade["theoretical_debit"] = theoretical_debit
            trade["entry_price"] = theoretical_debit  # use as entry for P&L calc

            logger.info(f"[{session}] DRY RUN — would buy {qty}x "
                         f"{cp} {long_strike}/{short_strike} spread "
                         f"(est. debit ${theoretical_debit:.2f})")
        else:
            try:
                # Place as multi-leg debit order
                form = {
                    "class": "multileg",
                    "symbol": "SPY",
                    "type": "debit",
                    "duration": "day",
                    "option_symbol[0]": long_sym,
                    "side[0]": "buy_to_open",
                    "quantity[0]": str(qty),
                    "option_symbol[1]": short_sym,
                    "side[1]": "sell_to_open",
                    "quantity[1]": str(qty),
                }
                data = self.tradier._request(
                    "POST",
                    f"/v1/accounts/{self.tradier.account_id}/orders",
                    data=form,
                )
                order = data.get("order", {})
                order_id = str(order.get("id", ""))
                trade["order_id"] = order_id
                trade["signal_time"] = datetime.now(ET).isoformat()

                # Wait for fill
                for _ in range(15):
                    tm.sleep(2)
                    order_info = self.tradier.get_order(order_id)
                    status = order_info.get("status", "")
                    if status == "filled":
                        trade["entry_price"] = float(
                            order_info.get("avg_fill_price", 0))
                        trade["status"] = "filled"
                        logger.info(f"[{session}] Spread filled @ ${trade['entry_price']}")
                        break
                    elif status in ("canceled", "rejected", "expired"):
                        trade["status"] = status
                        logger.warning(f"[{session}] Spread order {order_id} {status}")
                        break
                else:
                    trade["status"] = "pending"
                    logger.warning(f"[{session}] Spread order {order_id} still pending after 30s")
            except Exception as e:
                trade["status"] = "error"
                trade["error"] = str(e)
                logger.error(f"[{session}] Debit spread order failed: {e}")

        self.today_trades.append(trade)
        log_trade(trade)

    async def _log_eod_settlement(self):
        """At EOD, calculate spread settlement for each trade and log results.

        Enhanced logging includes:
        - Theoretical debit for dry_run P&L calculation
        - SPY move from signal time to close (magnitude + direction accuracy)
        - Intraday high-water mark: peak favorable/adverse SPY move after signal
        - Whether the model's big-move prediction was correct
        """
        today = datetime.now(ET).date()

        # Fetch full day of SPY bars for high-water mark calculation
        loop = asyncio.get_event_loop()
        try:
            und = await loop.run_in_executor(None, fetch_live_bars, "SPY", today)
            spy_close = und.iloc[-1]["c"] if len(und) > 0 else None
        except Exception as e:
            logger.warning(f"Could not fetch SPY close for EOD settlement: {e}")
            und = pd.DataFrame()
            spy_close = None

        for trade in self.today_trades:
            if trade.get("status") not in ("filled", "dry_run"):
                continue

            session = trade.get("session", "AM")
            direction = trade["direction"]
            long_strike = trade["long_strike"]
            short_strike = trade["short_strike"]
            entry_price = trade.get("entry_price")
            spy_at_signal = trade.get("spy_price")
            pred_time_min = trade.get("pred_time_min", PRED_TIME_MIN)

            # ── Spread settlement P&L ───────────────────────────────
            if spy_close is not None:
                if direction == "call":
                    long_intrinsic = max(0, spy_close - long_strike)
                    short_intrinsic = max(0, spy_close - short_strike)
                else:  # put
                    long_intrinsic = max(0, long_strike - spy_close)
                    short_intrinsic = max(0, short_strike - spy_close)

                spread_value = min(max(long_intrinsic - short_intrinsic, 0),
                                   trade["spread_width"])
                pnl_per = spread_value - (entry_price or 0)
                pnl_dollars = pnl_per * 100 * trade["contracts"]
                expired_itm = spread_value > 0
            else:
                spread_value = pnl_per = pnl_dollars = None
                expired_itm = None

            # ── SPY move: signal → close ────────────────────────────
            spy_move = spy_move_pct = None
            directional_correct = None
            if spy_close is not None and spy_at_signal is not None:
                spy_move = round(spy_close - spy_at_signal, 4)
                spy_move_pct = round(spy_move / spy_at_signal * 100, 4)
                # Was directional call correct?
                if direction == "call":
                    directional_correct = spy_move > 0
                else:
                    directional_correct = spy_move < 0

            # ── Big move accuracy ───────────────────────────────────
            big_move_predicted = trade.get("p_big", 0) >= 0.20
            big_move_actual = None
            if spy_move_pct is not None:
                big_move_actual = abs(spy_move_pct) >= 0.20  # same threshold as model

            # ── Intraday high-water mark ────────────────────────────
            spy_high_after = spy_low_after = None
            peak_favorable = peak_adverse = None
            if len(und) > 0 and spy_at_signal is not None:
                # Filter bars after signal time
                signal_time = time(pred_time_min // 60, pred_time_min % 60)
                after_signal = und[und["ts"].dt.time >= signal_time]
                if len(after_signal) > 0:
                    spy_high_after = round(float(after_signal["h"].max()), 2)
                    spy_low_after = round(float(after_signal["l"].min()), 2)

                    if direction == "call":
                        peak_favorable = round(spy_high_after - spy_at_signal, 4)
                        peak_adverse = round(spy_at_signal - spy_low_after, 4)
                    else:  # put — favorable = price drops
                        peak_favorable = round(spy_at_signal - spy_low_after, 4)
                        peak_adverse = round(spy_high_after - spy_at_signal, 4)

            log_event({
                "event_type": "trade_eod",
                "session": session,
                "date": today.isoformat(),
                "direction": direction,
                "long_strike": long_strike,
                "short_strike": short_strike,
                # Settlement
                "spy_close": spy_close,
                "entry_price": entry_price,
                "theoretical_debit": trade.get("theoretical_debit"),
                "spread_value_at_expiry": spread_value,
                "pnl_per_contract": pnl_per,
                "pnl_dollars": pnl_dollars,
                "expired_itm": expired_itm,
                "contracts": trade["contracts"],
                # SPY move
                "spy_at_signal": spy_at_signal,
                "spy_move": spy_move,
                "spy_move_pct": spy_move_pct,
                "directional_correct": directional_correct,
                # Big move accuracy
                "big_move_predicted": big_move_predicted,
                "big_move_actual": big_move_actual,
                "p_big": trade.get("p_big"),
                # High-water mark
                "spy_high_after_signal": spy_high_after,
                "spy_low_after_signal": spy_low_after,
                "peak_favorable_move": peak_favorable,
                "peak_adverse_move": peak_adverse,
            })

            pnl_str = f"${pnl_dollars:.0f}" if pnl_dollars is not None else "N/A"
            val_str = f"${spread_value:.2f}" if spread_value is not None else "N/A"
            close_str = f"${spy_close:.2f}" if spy_close is not None else "N/A"
            move_str = f"{spy_move:+.2f} ({spy_move_pct:+.3f}%)" if spy_move is not None else "N/A"
            dir_str = "CORRECT" if directional_correct else "WRONG" if directional_correct is not None else "?"
            hwm_str = f"peak fav=${peak_favorable:.2f} adv=${peak_adverse:.2f}" if peak_favorable is not None else ""
            logger.info(
                f"[{session}] EOD: SPY @ {close_str} (move={move_str} {dir_str}) | "
                f"{direction.upper()} {long_strike}/{short_strike} | "
                f"Value={val_str} | P&L={pnl_str} | {hwm_str}"
            )

    async def _wait_until(self, target_min: int):
        """Sleep until target time (minutes from midnight ET)."""
        while True:
            now = datetime.now(ET)
            current_min = now.hour * 60 + now.minute
            if current_min >= target_min:
                return
            wait = (target_min - current_min) * 60 - now.second
            wait = max(1, min(wait, 300))  # cap at 5 min between checks
            logger.debug(f"Waiting {wait}s until {target_min // 60}:{target_min % 60:02d} ET "
                          f"(now {now.strftime('%H:%M:%S')} ET)")
            await asyncio.sleep(wait)

    def _is_trading_day(self) -> bool:
        """Check if today is a weekday (crude check — doesn't handle holidays)."""
        return datetime.now(ET).weekday() < 5

    async def run_loop(self):
        """Main trading loop — dual session (AM + PM) per day."""
        while True:
            now = datetime.now(ET)

            # ── Weekend check ──────────────────────────────────────────
            if not self._is_trading_day():
                logger.info(f"Weekend ({now.strftime('%A')}) — sleeping until Monday")
                days_until_monday = (7 - now.weekday()) % 7 or 7
                next_monday = now.replace(hour=0, minute=0, second=0) + timedelta(days=days_until_monday)
                await asyncio.sleep((next_monday - now).total_seconds())
                continue

            current_min = now.hour * 60 + now.minute

            # ── Past close: EOD settlement, reset, sleep ───────────────
            if current_min >= CLOSE_TIME_MIN:
                if not self._eod_logged:
                    await self._log_eod_settlement()
                    log_event({
                        "event_type": "day_summary",
                        "date": now.date().isoformat(),
                        "am_signal": self.am_signal,
                        "pm_signal": self.pm_signal,
                        "n_trades": len(self.today_trades),
                    })
                    self._eod_logged = True

                logger.info("Past close — resetting for tomorrow")
                self.am_signal = None
                self.pm_signal = None
                self.today_trades = []
                self._eod_logged = False
                tomorrow = now.replace(hour=1, minute=0, second=0) + timedelta(days=1)
                await asyncio.sleep((tomorrow - now).total_seconds())
                continue

            # ── AM Session (11:00 AM) ──────────────────────────────────
            if current_min < PRED_TIME_MIN:
                logger.info(f"Waiting for AM session "
                             f"({PRED_TIME_MIN // 60}:{PRED_TIME_MIN % 60:02d} ET)...")
                await self._wait_until(PRED_TIME_MIN)

            if self.am_signal is None:
                try:
                    signal = await self.run_session_signal(
                        "AM", self.am_models, PRED_TIME_MIN)
                    if signal:
                        await self.execute_signal(signal)
                    else:
                        logger.warning("[AM] No signal — will retry in 5 min")
                        await asyncio.sleep(300)
                        continue
                except Exception as e:
                    logger.error(f"[AM] Signal/execution error: {e}", exc_info=True)
                    log_event({"event_type": "error", "session": "AM", "error": str(e)})
                    await asyncio.sleep(300)
                    continue

            # ── PM Session (1:00 PM) ──────────────────────────────────
            current_min = datetime.now(ET).hour * 60 + datetime.now(ET).minute
            if current_min < PM_PRED_TIME_MIN:
                logger.info(f"Waiting for PM session "
                             f"({PM_PRED_TIME_MIN // 60}:{PM_PRED_TIME_MIN % 60:02d} ET)...")
                await self._wait_until(PM_PRED_TIME_MIN)

            if self.pm_signal is None:
                try:
                    signal = await self.run_session_signal(
                        "PM", self.pm_models, PM_PRED_TIME_MIN)
                    if signal:
                        await self.execute_signal(signal)
                    else:
                        logger.warning("[PM] No signal — skipping PM today")
                        self.pm_signal = {"session": "PM", "status": "skipped"}
                except Exception as e:
                    logger.error(f"[PM] Signal/execution error: {e}", exc_info=True)
                    log_event({"event_type": "error", "session": "PM", "error": str(e)})
                    self.pm_signal = {"session": "PM", "status": "error", "error": str(e)}

            # ── Wait for close ─────────────────────────────────────────
            logger.info(f"Both sessions done. Waiting for close "
                         f"({CLOSE_TIME_MIN // 60}:{CLOSE_TIME_MIN % 60:02d} ET)...")
            await self._wait_until(CLOSE_TIME_MIN)


# ─── Entry points ────────────────────────────────────────────────────────────

async def async_main(args=None, start_server: bool = False):
    """Entry point for service registry integration."""
    dry_run = DRY_RUN
    if args and hasattr(args, "dry_run"):
        dry_run = args.dry_run

    trader = ZeroDTELiveTrader(dry_run=dry_run)
    await trader.initialize()
    await trader.run_loop()


def main():
    """Standalone entry point."""
    import argparse
    parser = argparse.ArgumentParser(description="0DTE Strategy C — Dual-Session Live Trader")
    parser.add_argument("--live", action="store_true",
                        help="Run with actual paper trading (default: dry run)")
    parser.add_argument("--signal-now", action="store_true",
                        help="Generate both AM + PM signals immediately")
    args = parser.parse_args()

    if args.live:
        os.environ["ZERO_DTE_DRY_RUN"] = "false"

    async def _run():
        trader = ZeroDTELiveTrader(dry_run=not args.live)
        await trader.initialize()

        if args.signal_now:
            sessions = [
                ("AM", trader.am_models, PRED_TIME_MIN),
                ("PM", trader.pm_models, PM_PRED_TIME_MIN),
            ]
            for session, models, pred_min in sessions:
                signal = await trader.run_session_signal(session, models, pred_min)
                if signal:
                    print(f"\n[{session}] Signal: {signal['action']}")
                    print(f"  Direction:    {signal['direction'].upper()}")
                    print(f"  P(big)={signal['p_big']:.3f}  "
                          f"P(up)={signal['p_up']:.3f}  "
                          f"P(down)={signal['p_down']:.3f}")
                    print(f"  PredRet:      {signal['pred_ret']:+.3f}%")
                    print(f"  Spread width: ${signal.get('spread_width', '?')}")
                    print(f"  σ expected:   ${signal.get('sigma_dollars', 0):.2f}")
                    print(f"  Hours remain: {signal.get('hours_remaining', 0):.1f}")
                    if args.live:
                        await trader.execute_signal(signal)
                else:
                    print(f"\n[{session}] No signal generated")
            if not args.live:
                print("\n  (DRY RUN — use --live to execute)")
        else:
            await trader.run_loop()

    asyncio.run(_run())


if __name__ == "__main__":
    main()
