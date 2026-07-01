"""
Option Greeks via Finite-Difference Bumping on Monte Carlo Pricing.

This module computes the five primary option Greeks (sensitivities) using
numerical finite differences applied to Monte Carlo-priced European options.

The Greeks measure how the option price changes with respect to small
perturbations in the underlying parameters:

    Delta (Δ) — Sensitivity to the underlying stock price S.
    Gamma (Γ) — Second-order sensitivity to S (rate of change of Delta).
    Vega  (ν) — Sensitivity to implied volatility sigma.
    Theta (Θ) — Sensitivity to the passage of time (time decay).
    Rho   (ρ) — Sensitivity to the risk-free interest rate r.

Method: Finite Differences
--------------------------
Rather than deriving analytical Greeks (which are available for
Black-Scholes but not for exotic Monte Carlo pricers), we use numerical
differentiation:

    **Central difference** (for Delta, Vega, Rho):
        dV/dx ≈ [V(x + h) - V(x - h)] / (2h)
        Error: O(h^2), more accurate than forward difference.

    **Central difference for second derivative** (Gamma):
        d²V/dx² ≈ [V(x + h) - 2V(x) + V(x - h)] / h²

    **Forward difference** (for Theta):
        Theta = [V(T - dT) - V(T)] / dT
        This captures the decay as time passes (T decreases).

Key Implementation Detail: **Same-seed simulation**
    All bumped evaluations use the identical random seed, ensuring the
    same random draws Z are used. This eliminates noise from different
    random samples and isolates the effect of the parameter change,
    dramatically reducing the number of simulations needed for stable
    Greek estimates.

Dependencies:
    numpy, option_pricing
"""

import numpy as np

from option_pricing import monte_carlo_european


def compute_delta(S0, K, r, sigma, T, n_sims=100000, option_type='call',
                  bump_pct=0.01, seed=42):
    """
    Compute Delta — the first derivative of option price with respect to
    the underlying stock price S.

    Delta represents the hedge ratio: the number of shares of stock
    needed to hedge one option position. For a call, Delta ∈ [0, 1];
    for a put, Delta ∈ [-1, 0].

    Uses central finite difference:

        Δ = [V(S0 + dS) - V(S0 - dS)] / (2 * dS)

    where dS = bump_pct * S0.

    Parameters
    ----------
    S0 : float
        Current stock price.
    K : float
        Strike price.
    r : float
        Risk-free rate.
    sigma : float
        Volatility.
    T : float
        Time to maturity in years.
    n_sims : int, optional
        Number of MC simulations. Default 100,000.
    option_type : str, optional
        'call' or 'put'. Default 'call'.
    bump_pct : float, optional
        Fractional bump size for S0. Default 0.01 (1%).
    seed : int, optional
        Random seed (same for both bumped simulations). Default 42.

    Returns
    -------
    float
        Estimated Delta.
    """
    dS = bump_pct * S0
    price_up = monte_carlo_european(S0 + dS, K, r, sigma, T, n_sims, option_type, seed)['price']
    price_down = monte_carlo_european(S0 - dS, K, r, sigma, T, n_sims, option_type, seed)['price']
    return (price_up - price_down) / (2.0 * dS)


def compute_gamma(S0, K, r, sigma, T, n_sims=100000, option_type='call',
                  bump_pct=0.01, seed=42):
    """
    Compute Gamma — the second derivative of option price with respect
    to the stock price S.

    Gamma measures the convexity of the option value as a function of
    the underlying price, i.e., how quickly Delta changes. High Gamma
    means the hedge (Delta) must be rebalanced frequently.

    Uses the central finite difference for the second derivative:

        Γ = [V(S0 + dS) - 2 * V(S0) + V(S0 - dS)] / dS²

    Parameters
    ----------
    S0 : float
        Current stock price.
    K : float
        Strike price.
    r : float
        Risk-free rate.
    sigma : float
        Volatility.
    T : float
        Time to maturity in years.
    n_sims : int, optional
        Number of MC simulations. Default 100,000.
    option_type : str, optional
        'call' or 'put'. Default 'call'.
    bump_pct : float, optional
        Fractional bump size. Default 0.01 (1%).
    seed : int, optional
        Random seed. Default 42.

    Returns
    -------
    float
        Estimated Gamma.
    """
    dS = bump_pct * S0
    price_up = monte_carlo_european(S0 + dS, K, r, sigma, T, n_sims, option_type, seed)['price']
    price_mid = monte_carlo_european(S0, K, r, sigma, T, n_sims, option_type, seed)['price']
    price_down = monte_carlo_european(S0 - dS, K, r, sigma, T, n_sims, option_type, seed)['price']
    return (price_up - 2.0 * price_mid + price_down) / (dS ** 2)


def compute_vega(S0, K, r, sigma, T, n_sims=100000, option_type='call',
                 bump=0.01, seed=42):
    """
    Compute Vega — the sensitivity of option price to changes in
    implied volatility sigma.

    Vega is not a Greek letter but is universally used. It measures how
    much the option price changes when volatility moves by one unit.
    Both calls and puts have positive Vega (higher volatility increases
    option value).

    Uses central finite difference:

        ν = [V(σ + dσ) - V(σ - dσ)] / (2 * dσ)

    Parameters
    ----------
    S0 : float
        Current stock price.
    K : float
        Strike price.
    r : float
        Risk-free rate.
    sigma : float
        Volatility.
    T : float
        Time to maturity in years.
    n_sims : int, optional
        Number of MC simulations. Default 100,000.
    option_type : str, optional
        'call' or 'put'. Default 'call'.
    bump : float, optional
        Absolute bump in volatility. Default 0.01 (1 percentage point).
    seed : int, optional
        Random seed. Default 42.

    Returns
    -------
    float
        Estimated Vega.
    """
    d_sigma = bump
    price_up = monte_carlo_european(S0, K, r, sigma + d_sigma, T, n_sims, option_type, seed)['price']
    price_down = monte_carlo_european(S0, K, r, sigma - d_sigma, T, n_sims, option_type, seed)['price']
    return (price_up - price_down) / (2.0 * d_sigma)


def compute_theta(S0, K, r, sigma, T, n_sims=100000, option_type='call',
                  bump=1 / 365, seed=42):
    """
    Compute Theta — the rate of time decay of the option price.

    Theta measures how much value the option loses as one day passes,
    all else equal. For most options (especially near expiry), Theta
    is negative: the option loses value as time passes ("time decay").

    Computed as a forward difference in time:

        Θ = [V(T - dT) - V(T)] / dT

    This formulation gives a negative value for time decay (the option
    with less time to expiry T - dT is worth less). The bump dT is
    typically 1/365 (one calendar day).

    Parameters
    ----------
    S0 : float
        Current stock price.
    K : float
        Strike price.
    r : float
        Risk-free rate.
    sigma : float
        Volatility.
    T : float
        Time to maturity in years.
    n_sims : int, optional
        Number of MC simulations. Default 100,000.
    option_type : str, optional
        'call' or 'put'. Default 'call'.
    bump : float, optional
        Time decrement in years. Default 1/365 (one day).
    seed : int, optional
        Random seed. Default 42.

    Returns
    -------
    float
        Estimated Theta (typically negative).
    """
    dT = bump
    # Ensure T - dT remains positive
    T_bumped = max(T - dT, 1e-10)
    price_shorter = monte_carlo_european(S0, K, r, sigma, T_bumped, n_sims, option_type, seed)['price']
    price_base = monte_carlo_european(S0, K, r, sigma, T, n_sims, option_type, seed)['price']
    return (price_shorter - price_base) / dT


def compute_rho(S0, K, r, sigma, T, n_sims=100000, option_type='call',
                bump=0.001, seed=42):
    """
    Compute Rho — the sensitivity of option price to changes in the
    risk-free interest rate r.

    Rho is typically the least important Greek for short-dated options
    but becomes significant for longer maturities. Calls have positive
    Rho (higher rates increase call values via lower present value of
    the strike); puts have negative Rho.

    Uses central finite difference:

        ρ = [V(r + dr) - V(r - dr)] / (2 * dr)

    Parameters
    ----------
    S0 : float
        Current stock price.
    K : float
        Strike price.
    r : float
        Risk-free rate.
    sigma : float
        Volatility.
    T : float
        Time to maturity in years.
    n_sims : int, optional
        Number of MC simulations. Default 100,000.
    option_type : str, optional
        'call' or 'put'. Default 'call'.
    bump : float, optional
        Absolute bump in the interest rate. Default 0.001 (10 bps).
    seed : int, optional
        Random seed. Default 42.

    Returns
    -------
    float
        Estimated Rho.
    """
    dr = bump
    price_up = monte_carlo_european(S0, K, r + dr, sigma, T, n_sims, option_type, seed)['price']
    price_down = monte_carlo_european(S0, K, r - dr, sigma, T, n_sims, option_type, seed)['price']
    return (price_up - price_down) / (2.0 * dr)


def compute_all_greeks(S0, K, r, sigma, T, n_sims=100000, option_type='call', seed=42):
    """
    Compute all five Greeks and the base option price in a single call.

    This is a convenience function that calls each individual Greek
    function and assembles the results. All computations use the same
    seed to ensure consistency.

    Parameters
    ----------
    S0 : float
        Current stock price.
    K : float
        Strike price.
    r : float
        Risk-free rate.
    sigma : float
        Volatility.
    T : float
        Time to maturity in years.
    n_sims : int, optional
        Number of MC simulations per pricing call. Default 100,000.
    option_type : str, optional
        'call' or 'put'. Default 'call'.
    seed : int, optional
        Random seed. Default 42.

    Returns
    -------
    dict
        {
            'price': float,  # Base option price from MC
            'delta': float,  # dV/dS
            'gamma': float,  # d²V/dS²
            'vega':  float,  # dV/dσ
            'theta': float,  # dV/dT (time decay)
            'rho':   float,  # dV/dr
        }

    Examples
    --------
    >>> greeks = compute_all_greeks(100, 100, 0.05, 0.2, 1.0)
    >>> sorted(greeks.keys())
    ['delta', 'gamma', 'price', 'rho', 'theta', 'vega']
    """
    base_price = monte_carlo_european(S0, K, r, sigma, T, n_sims, option_type, seed)['price']

    return {
        'price': base_price,
        'delta': compute_delta(S0, K, r, sigma, T, n_sims, option_type, seed=seed),
        'gamma': compute_gamma(S0, K, r, sigma, T, n_sims, option_type, seed=seed),
        'vega': compute_vega(S0, K, r, sigma, T, n_sims, option_type, seed=seed),
        'theta': compute_theta(S0, K, r, sigma, T, n_sims, option_type, seed=seed),
        'rho': compute_rho(S0, K, r, sigma, T, n_sims, option_type, seed=seed),
    }
