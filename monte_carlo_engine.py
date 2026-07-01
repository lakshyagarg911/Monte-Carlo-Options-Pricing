"""
Monte Carlo Simulation Engine for Geometric Brownian Motion (GBM).

This module provides functions to simulate stock price paths under the
risk-neutral measure using the exact solution to the GBM stochastic
differential equation:

    dS = r * S * dt + sigma * S * dW

where:
    S     = stock price
    r     = risk-free interest rate (annualized, continuous compounding)
    sigma = volatility of the stock (annualized)
    dW    = increment of a standard Wiener process (Brownian motion)

The exact (log-normal) solution avoids discretization bias:

    S(t + dt) = S(t) * exp((r - sigma^2 / 2) * dt + sigma * sqrt(dt) * Z)

where Z ~ N(0, 1).

Two simulation modes are provided:
    1. Standard Monte Carlo with independent random draws.
    2. Antithetic variates — a variance-reduction technique that pairs
       each simulated path with its "mirror" path (using -Z), exploiting
       the negative correlation between the pair to reduce estimator
       variance without additional computational cost per pair.

Dependencies:
    numpy
"""

import numpy as np


def simulate_gbm(S0, r, sigma, T, n_steps, n_sims, seed=None):
    """
    Simulate stock price paths using Geometric Brownian Motion (GBM)
    under the risk-neutral measure.

    The simulation uses the exact solution to the GBM SDE rather than
    an Euler-Maruyama discretization. For each time step dt:

        S(t + dt) = S(t) * exp((r - 0.5 * sigma^2) * dt + sigma * sqrt(dt) * Z)

    where Z ~ N(0, 1) i.i.d. across steps and paths.

    This formulation is exact because log(S) follows an arithmetic
    Brownian motion with drift (r - sigma^2/2) and diffusion sigma.
    The term -sigma^2/2 is the Itô correction that ensures E[S(T)] = S0 * exp(r*T)
    under the risk-neutral measure, consistent with no-arbitrage pricing.

    Parameters
    ----------
    S0 : float
        Initial stock price at time t = 0. Must be positive.
    r : float
        Risk-free interest rate, annualized and continuously compounded.
        For example, 0.05 represents 5% per annum.
    sigma : float
        Volatility of the underlying asset, annualized. For example,
        0.20 represents 20% annual volatility.
    T : float
        Time to maturity in years. For example, 1.0 for a one-year option.
    n_steps : int
        Number of discrete time steps to simulate. The time increment is
        dt = T / n_steps. For European options a single step suffices;
        for path-dependent options use n_steps >= 50 (often 252 for
        daily granularity).
    n_sims : int
        Number of independent Monte Carlo simulation paths.
    seed : int or None, optional
        Random seed for numpy's random number generator to ensure
        reproducibility. Default is None (non-deterministic).

    Returns
    -------
    paths : np.ndarray, shape (n_sims, n_steps + 1)
        Simulated price paths. Each row is one path, and column j
        corresponds to time t_j = j * dt. Column 0 is S0 for all paths.

    Examples
    --------
    >>> paths = simulate_gbm(S0=100, r=0.05, sigma=0.2, T=1.0, n_steps=252, n_sims=10000, seed=42)
    >>> paths.shape
    (10000, 253)
    >>> np.allclose(paths[:, 0], 100.0)
    True
    """
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random.default_rng()

    dt = T / n_steps

    # Pre-compute the deterministic drift component per step and the
    # stochastic scaling factor to avoid redundant computation inside loops.
    drift = (r - 0.5 * sigma ** 2) * dt
    diffusion = sigma * np.sqrt(dt)

    # Draw all random increments at once: shape (n_sims, n_steps)
    Z = rng.standard_normal((n_sims, n_steps))

    # Log-returns for each step
    log_returns = drift + diffusion * Z  # shape (n_sims, n_steps)

    # Cumulative sum of log-returns gives log(S(t)/S0)
    cumulative_log_returns = np.cumsum(log_returns, axis=1)

    # Build the full path array including the initial price
    paths = np.empty((n_sims, n_steps + 1))
    paths[:, 0] = S0
    paths[:, 1:] = S0 * np.exp(cumulative_log_returns)

    return paths


def simulate_gbm_antithetic(S0, r, sigma, T, n_steps, n_sims, seed=None):
    """
    Simulate GBM paths using antithetic variates for variance reduction.

    Antithetic variates exploit the symmetry of the normal distribution.
    For each random draw Z, we also use -Z to create a "mirror" path.
    Because the paths driven by Z and -Z are negatively correlated,
    their average has lower variance than two independent paths:

        Var((X + X') / 2) = (Var(X) + Var(X') + 2*Cov(X, X')) / 4

    Since Cov(X, X') < 0 for negatively correlated pairs, the combined
    variance is reduced. This gives a ~30-50% variance reduction for
    typical option pricing problems at essentially zero extra cost.

    Implementation:
        - Generate n_half = ceil(n_sims / 2) standard normal draws Z.
        - Compute n_half paths using +Z (standard paths).
        - Compute n_half paths using -Z (antithetic paths).
        - Stack both sets to produce n_sims total paths (or n_sims + 1
          if n_sims is odd, then truncated back to n_sims).

    Parameters
    ----------
    S0 : float
        Initial stock price. Must be positive.
    r : float
        Risk-free interest rate (annualized, continuous compounding).
    sigma : float
        Annualized volatility.
    T : float
        Time to maturity in years.
    n_steps : int
        Number of discrete time steps.
    n_sims : int
        Total number of simulation paths desired. Half will be standard
        paths and half will be antithetic (mirrored) paths.
    seed : int or None, optional
        Random seed for reproducibility.

    Returns
    -------
    paths : np.ndarray, shape (n_sims, n_steps + 1)
        Simulated price paths combining standard and antithetic paths.
        Column 0 is S0 for all paths.

    Notes
    -----
    If n_sims is odd, we generate ceil(n_sims/2) standard paths and
    ceil(n_sims/2) antithetic paths (total = n_sims + 1), then truncate
    to exactly n_sims rows.

    Examples
    --------
    >>> paths = simulate_gbm_antithetic(100, 0.05, 0.2, 1.0, 252, 10000, seed=42)
    >>> paths.shape
    (10000, 253)
    """
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random.default_rng()

    # Number of base (non-mirrored) paths
    n_half = int(np.ceil(n_sims / 2))

    dt = T / n_steps
    drift = (r - 0.5 * sigma ** 2) * dt
    diffusion = sigma * np.sqrt(dt)

    # Generate random increments for the base paths
    Z = rng.standard_normal((n_half, n_steps))

    # Log-returns for standard and antithetic paths
    log_returns_pos = drift + diffusion * Z
    log_returns_neg = drift + diffusion * (-Z)  # antithetic: negate Z

    # Cumulative log-returns
    cum_log_pos = np.cumsum(log_returns_pos, axis=1)
    cum_log_neg = np.cumsum(log_returns_neg, axis=1)

    # Build paths for both sets
    paths_pos = np.empty((n_half, n_steps + 1))
    paths_pos[:, 0] = S0
    paths_pos[:, 1:] = S0 * np.exp(cum_log_pos)

    paths_neg = np.empty((n_half, n_steps + 1))
    paths_neg[:, 0] = S0
    paths_neg[:, 1:] = S0 * np.exp(cum_log_neg)

    # Stack and trim to exactly n_sims paths
    all_paths = np.vstack([paths_pos, paths_neg])
    return all_paths[:n_sims]
