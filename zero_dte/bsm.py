"""
Black-Scholes-Merton IV and Greeks computation
===============================================
For European-style options (SPY options are technically American, but
for 0DTE the early exercise premium is negligible — they behave like
European options because there's no time for dividends to matter).

All functions are vectorized with numpy for speed.
"""
from __future__ import annotations
import numpy as np
from scipy.stats import norm


def bs_price(S: np.ndarray, K: np.ndarray, T: np.ndarray, r: float,
             sigma: np.ndarray, cp: np.ndarray) -> np.ndarray:
    """Black-Scholes option price.

    Args:
        S: underlying price
        K: strike price
        T: time to expiry in years (e.g., 0.5/252 for half a trading day)
        r: risk-free rate (annualized)
        sigma: implied volatility (annualized)
        cp: 1 for calls, -1 for puts
    """
    S, K, T, sigma, cp = [np.asarray(x, dtype=float) for x in [S, K, T, sigma, cp]]

    # Guard against T=0 or sigma=0
    T = np.maximum(T, 1e-10)
    sigma = np.maximum(sigma, 1e-6)

    sqrt_T = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T

    price = cp * (S * norm.cdf(cp * d1) - K * np.exp(-r * T) * norm.cdf(cp * d2))
    return np.maximum(price, 0.0)


def implied_vol(price: np.ndarray, S: np.ndarray, K: np.ndarray,
                T: np.ndarray, r: float, cp: np.ndarray,
                max_iter: int = 50, tol: float = 1e-6) -> np.ndarray:
    """Compute implied volatility via Newton-Raphson.

    Returns IV or NaN where convergence fails or price is below intrinsic.
    """
    price, S, K, T, cp = [np.asarray(x, dtype=float) for x in [price, S, K, T, cp]]
    T = np.maximum(T, 1e-10)

    # Check intrinsic value
    intrinsic = np.maximum(cp * (S - K), 0.0)
    # If price <= intrinsic, IV is essentially 0 or undefined
    valid = (price > intrinsic + 0.01) & (price > 0.05) & (T > 0)

    # Initial guess: use Brenner-Subrahmanyam approximation
    sigma = np.where(valid, np.sqrt(2 * np.pi / T) * price / S, np.nan)
    sigma = np.clip(sigma, 0.01, 5.0)

    for _ in range(max_iter):
        # Only iterate on valid entries
        mask = valid & ~np.isnan(sigma)
        if not mask.any():
            break

        bs_p = bs_price(S[mask], K[mask], T[mask], r, sigma[mask], cp[mask])
        vega = bs_vega(S[mask], K[mask], T[mask], r, sigma[mask])

        diff = bs_p - price[mask]
        vega_safe = np.where(np.abs(vega) > 1e-10, vega, 1e-10)
        update = diff / vega_safe

        new_sigma = sigma[mask] - update
        new_sigma = np.clip(new_sigma, 0.001, 10.0)

        converged = np.abs(diff) < tol
        sigma[mask] = new_sigma
        valid[mask] = valid[mask] & ~converged

    # Mark non-converged as NaN
    sigma[~np.isfinite(sigma)] = np.nan
    sigma[(sigma < 0.001) | (sigma > 10.0)] = np.nan

    return sigma


def bs_delta(S, K, T, r, sigma, cp):
    """Black-Scholes delta."""
    S, K, T, sigma, cp = [np.asarray(x, dtype=float) for x in [S, K, T, sigma, cp]]
    T = np.maximum(T, 1e-10)
    sigma = np.maximum(sigma, 1e-6)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return cp * norm.cdf(cp * d1)


def bs_gamma(S, K, T, r, sigma):
    """Black-Scholes gamma (same for calls and puts)."""
    S, K, T, sigma = [np.asarray(x, dtype=float) for x in [S, K, T, sigma]]
    T = np.maximum(T, 1e-10)
    sigma = np.maximum(sigma, 1e-6)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return norm.pdf(d1) / (S * sigma * np.sqrt(T))


def bs_vega(S, K, T, r, sigma):
    """Black-Scholes vega (per 1.0 change in sigma, not per 1%)."""
    S, K, T, sigma = [np.asarray(x, dtype=float) for x in [S, K, T, sigma]]
    T = np.maximum(T, 1e-10)
    sigma = np.maximum(sigma, 1e-6)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return S * norm.pdf(d1) * np.sqrt(T)


def bs_theta(S, K, T, r, sigma, cp):
    """Black-Scholes theta (per year — divide by 252 for daily)."""
    S, K, T, sigma, cp = [np.asarray(x, dtype=float) for x in [S, K, T, sigma, cp]]
    T = np.maximum(T, 1e-10)
    sigma = np.maximum(sigma, 1e-6)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    term1 = -S * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
    term2 = cp * r * K * np.exp(-r * T) * norm.cdf(cp * d2)
    return term1 - term2


def compute_greeks(S, K, T, r, sigma, cp):
    """Compute all Greeks at once. Returns dict of arrays."""
    return {
        "delta": bs_delta(S, K, T, r, sigma, cp),
        "gamma": bs_gamma(S, K, T, r, sigma),
        "vega": bs_vega(S, K, T, r, sigma),
        "theta": bs_theta(S, K, T, r, sigma, cp),
        "iv": sigma,
    }


def time_to_expiry_intraday(current_time_min: np.ndarray, close_min: float = 960.0) -> np.ndarray:
    """Convert intraday minute offset (from midnight) to T in years.

    For 0DTE: expiry is at 16:00 ET = 960 minutes from midnight.
    Trading day = 6.5 hours = 390 minutes.
    Annualize: T = remaining_minutes / (390 * 252)

    Args:
        current_time_min: minutes from midnight (e.g., 570 = 9:30 AM)
        close_min: market close in minutes from midnight (960 = 4:00 PM)
    """
    remaining = np.maximum(close_min - current_time_min, 1.0)  # at least 1 min
    return remaining / (390.0 * 252.0)
