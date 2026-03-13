# Options Research

Options analytics and systematic 0DTE strategies — gamma exposure (GEX) monitoring, max pain computation, and ML-driven options signal models.

## `gex_analytics/` — Gamma Exposure Monitoring Platform

Real-time GEX analytics pipeline built on the Tradier options API. Tracks gamma exposure, open interest, and max pain across major equity ETFs and indices (SPY, QQQ, NVDA, TSLA, AAPL, AMD, AMZN, MSFT, GOOGL, SPX, NDX).

**Core components:**
- **`gex_dashboard.py`** — One-shot snapshot generator: pulls full options chains, computes per-strike GEX, aggregates net GEX/sentiment, calculates max pain, and exports PNG dashboards + CSV
- **`gex_logger.py`** — Scheduled intraday logger: runs every N minutes during market hours, persists GEX metrics to CSV and full chain snapshots to partitioned Parquet (Zstd compressed)
- **`verify_parquet_samples.py`** — Data integrity tool: randomly samples saved snapshots and regenerates GEX/OI/max-pain plots for validation
- **`GEXter.ipynb`** — Research notebook: builds a 2nd-order ODE price model using GEX as a forcing function, with trailing MA equilibrium and expanding z-score normalization (no-leak validation)

**GEX computation:**
```
gex = gamma × open_interest × 100 × sign(call: +1, put: −1)
sentiment = net_gex / (|call_gex| + |put_gex|)  ∈ [−1, +1]
```

**Sub-notebooks:**
- `smc/` — Smart Money Concepts backtesting on MES 15m data (14 plotted trades)
- `fvg_testing/` — Fair Value Gap analysis on MES 15m bars

## `zero_dte/` — 0DTE SPY Options Strategy

Systematic 0-days-to-expiration SPY options strategy using ML signal models and walk-forward backtesting.

**Pipeline:**
1. **Data fetch** (`fetch_data.py`, `fetch_5dte.py`) — Pulls SPY options chains and underlying price data from Polygon.io
2. **Feature engineering** (`features.py`) — Extracts signal features from price action, volatility, and Greeks
3. **Model training** (`model.py`) — LightGBM regression with walk-forward validation
4. **Backtesting** (`walkforward.py`) — Dual-session execution (11 AM + 1 PM), 1x debit spreads per signal, multiple exit strategies (TP, SL, time-based) vs. hold-to-expiry baseline
5. **Live trading** (`live_trader.py`) — Production execution via Tradier API
6. **Pricing** (`bsm.py`) — Black-Scholes-Merton option pricing for spread valuation

## Setup

```bash
# GEX analytics
export TRADIER_TOKEN=your_token
export TRADIER_BASE=https://api.tradier.com
python gex_analytics/gex_logger.py

# 0DTE backtest
export POLYGON_API_KEY=your_key
python zero_dte/walkforward.py
```

## Stack

- Python 3.11+
- pandas, numpy, matplotlib, pyarrow
- LightGBM, scikit-learn
- Tradier API (options chains + execution)
- Polygon.io (historical data)
