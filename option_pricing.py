"""
Option Pricing Models — Analytical and Monte Carlo Methods.

This module implements a suite of option pricing functions covering both
closed-form solutions and Monte Carlo simulation approaches for a variety
of option types:

    1. **Black-Scholes** (analytical) — Closed-form European call/put prices.
    2. **European Monte Carlo** — Standard MC pricing for vanilla European
       calls and puts using simulated terminal stock prices.
    3. **American (Longstaff-Schwartz LSM)** — Least Squares Monte Carlo for
       American options with early exercise, using backward induction and
       polynomial regression of continuation values.
    4. **Asian Monte Carlo** — Path-dependent options whose payoff depends on
       the arithmetic or geometric average of the stock price over the life
       of the option.
    5. **Barrier Monte Carlo** — Path-dependent options that are activated
       or knocked out when the stock price crosses a specified barrier level.
    6. **Lookback Monte Carlo** — Floating-strike lookback options whose
       payoff depends on the minimum or maximum stock price along the path.

All Monte Carlo pricing functions return a standardized dictionary:
    {
        'price':    float,   # Discounted expected payoff estimate
        'std_error': float,  # Standard error of the MC estimate
        'ci_lower': float,   # Lower bound of 95% confidence interval
        'ci_upper': float,   # Upper bound of 95% confidence interval
    }

Financial Background
--------------------
Under the risk-neutral measure Q, the price of any derivative is the
discounted expectation of its payoff:

    V(0) = exp(-r * T) * E^Q[ payoff(S) ]

Monte Carlo estimates this expectation by averaging simulated payoffs.
The Central Limit Theorem guarantees convergence at rate O(1/sqrt(N)),
and the standard error quantifies the remaining sampling uncertainty.

Dependencies:
    numpy, scipy, monte_carlo_engine
"""

import numpy as np
from scipy.stats import norm

from monte_carlo_engine import simulate_gbm


# ---------------------------------------------------------------------------
# Helper: Construct the standard MC result dictionary
# ---------------------------------------------------------------------------

def _mc_result(payoffs):
    """
    Compute Monte Carlo pricing statistics from an array of discounted payoffs.

    Parameters
    ----------
    payoffs : np.ndarray, shape (n_sims,)
        Discounted payoff for each simulation path.

    Returns
    -------
    dict
        'price'    : Mean of discounted payoffs (point estimate).
        'std_error': Standard error = std(payoffs) / sqrt(n_sims).
        'ci_lower' : Lower 95% CI = price - 1.96 * std_error.
        'ci_upper' : Upper 95% CI = price + 1.96 * std_error.
    """
    price = np.mean(payoffs)
    std_error = np.std(payoffs, ddof=1) / np.sqrt(len(payoffs))
    return {
        'price': float(price),
        'std_error': float(std_error),
        'ci_lower': float(price - 1.96 * std_error),
        'ci_upper': float(price + 1.96 * std_error),
    }


# ---------------------------------------------------------------------------
# 1. Black-Scholes Closed-Form
# ---------------------------------------------------------------------------

def black_scholes(S0, K, r, sigma, T, option_type='call'):
    """
    Compute the Black-Scholes closed-form price for a European option.

    The Black-Scholes-Merton (1973) model assumes the stock follows a
    Geometric Brownian Motion under the risk-neutral measure:

        dS = r * S * dt + sigma * S * dW

    The resulting closed-form prices are:

        Call:  C = S0 * N(d1) - K * exp(-r*T) * N(d2)
        Put:   P = K * exp(-r*T) * N(-d2) - S0 * N(-d1)

    where N(·) is the standard normal CDF and:

        d1 = [ln(S0/K) + (r + sigma^2/2) * T] / (sigma * sqrt(T))
        d2 = d1 - sigma * sqrt(T)

    These formulas follow from evaluating E^Q[max(S_T - K, 0)] under
    the log-normal distribution of S_T, using the change-of-numeraire
    technique (or direct integration).

    Parameters
    ----------
    S0 : float
        Current stock price (spot price). Must be positive.
    K : float
        Strike price of the option. Must be positive.
    r : float
        Risk-free interest rate (annualized, continuously compounded).
    sigma : float
        Annualized volatility of the underlying asset.
    T : float
        Time to maturity in years. Must be positive.
    option_type : str, optional
        'call' for a European call, 'put' for a European put.
        Default is 'call'.

    Returns
    -------
    float
        The Black-Scholes option price.

    Raises
    ------
    ValueError
        If option_type is not 'call' or 'put'.

    Examples
    --------
    >>> round(black_scholes(100, 100, 0.05, 0.2, 1.0, 'call'), 4)
    10.4506
    >>> round(black_scholes(100, 100, 0.05, 0.2, 1.0, 'put'), 4)
    5.5735
    """
    if option_type not in ('call', 'put'):
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")

    d1 = (np.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == 'call':
        price = S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)

    return float(price)


# ---------------------------------------------------------------------------
# 2. Monte Carlo European Option
# ---------------------------------------------------------------------------

def monte_carlo_european(S0, K, r, sigma, T, n_sims=100000, option_type='call', seed=42):
    """
    Price a European option using Monte Carlo simulation.

    For a European option, only the terminal stock price S_T matters.
    We simulate S_T directly in a single step using the exact GBM solution:

        S_T = S0 * exp((r - sigma^2/2)*T + sigma*sqrt(T)*Z),   Z ~ N(0,1)

    The option price is then:

        V = exp(-r*T) * (1/N) * sum_i max(phi * (S_T^i - K), 0)

    where phi = +1 for calls and phi = -1 for puts.

    Parameters
    ----------
    S0 : float
        Initial stock price.
    K : float
        Strike price.
    r : float
        Risk-free rate (annualized).
    sigma : float
        Volatility (annualized).
    T : float
        Time to maturity in years.
    n_sims : int, optional
        Number of Monte Carlo simulation paths. Default 100,000.
    option_type : str, optional
        'call' or 'put'. Default 'call'.
    seed : int or None, optional
        Random seed. Default 42.

    Returns
    -------
    dict
        {'price', 'std_error', 'ci_lower', 'ci_upper'}
    """
    if option_type not in ('call', 'put'):
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")

    # Single-step GBM gives terminal prices directly
    paths = simulate_gbm(S0, r, sigma, T, n_steps=1, n_sims=n_sims, seed=seed)
    S_T = paths[:, -1]

    # Compute payoffs
    if option_type == 'call':
        payoffs = np.maximum(S_T - K, 0.0)
    else:
        payoffs = np.maximum(K - S_T, 0.0)

    # Discount to present value
    discounted_payoffs = np.exp(-r * T) * payoffs

    return _mc_result(discounted_payoffs)


# ---------------------------------------------------------------------------
# 3. American Option — Longstaff-Schwartz Least Squares Monte Carlo (LSM)
# ---------------------------------------------------------------------------

def monte_carlo_american_lsm(S0, K, r, sigma, T, n_steps=50, n_sims=100000,
                              option_type='put', seed=42):
    """
    Price an American option using the Longstaff-Schwartz (2001) Least
    Squares Monte Carlo (LSM) algorithm.

    American options can be exercised at any time before expiry. The LSM
    algorithm determines the optimal exercise strategy by backward
    induction along simulated paths:

    Algorithm
    ---------
    1. **Forward pass**: Simulate n_sims stock price paths with n_steps
       time steps using GBM.

    2. **Initialize at maturity**: Set the cashflow at time T to the
       intrinsic value: max(phi * (S_T - K), 0), where phi = +1 (call)
       or phi = -1 (put).

    3. **Backward induction** (from step n_steps-1 down to step 1):
       a. Identify **in-the-money (ITM)** paths at the current step.
       b. For ITM paths, compute the **continuation value**: the
          discounted future cashflow that would be received if the
          holder does NOT exercise now.
       c. **Regress** the continuation values on a polynomial basis of
          the current stock price (degree-3 polynomial via np.polyfit)
          to estimate the expected continuation value E[cont | S_t].
       d. **Exercise decision**: If intrinsic value > estimated
          continuation, exercise now. Update the cashflow to the
          intrinsic value at this step and zero out all future cashflows.

    4. **Price**: Discount all cashflows to time 0 and average.

    The polynomial regression approximates E^Q[V(t+1) | S_t] for the
    in-the-money paths, which is the key innovation of LSM. Using only
    ITM paths avoids wasting regression degrees of freedom on paths
    where exercise is clearly suboptimal.

    Parameters
    ----------
    S0 : float
        Initial stock price.
    K : float
        Strike price.
    r : float
        Risk-free rate (annualized).
    sigma : float
        Volatility (annualized).
    T : float
        Time to maturity in years.
    n_steps : int, optional
        Number of time steps for the path simulation. Default 50.
    n_sims : int, optional
        Number of simulation paths. Default 100,000.
    option_type : str, optional
        'call' or 'put'. Default 'put' (American puts are the most
        common use case since American calls on non-dividend-paying
        stocks are never optimal to exercise early).
    seed : int or None, optional
        Random seed. Default 42.

    Returns
    -------
    dict
        {'price', 'std_error', 'ci_lower', 'ci_upper'}

    References
    ----------
    Longstaff, F. A., & Schwartz, E. S. (2001). "Valuing American options
    by simulation: A simple least-squares approach." The Review of
    Financial Studies, 14(1), 113-147.
    """
    if option_type not in ('call', 'put'):
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")

    dt = T / n_steps
    discount_factor = np.exp(-r * dt)

    # Step 1: Simulate full stock price paths
    paths = simulate_gbm(S0, r, sigma, T, n_steps, n_sims, seed=seed)

    # Intrinsic value function
    if option_type == 'call':
        intrinsic = lambda S: np.maximum(S - K, 0.0)
    else:
        intrinsic = lambda S: np.maximum(K - S, 0.0)

    # Step 2: Initialize cashflow matrix at maturity
    # cashflows[i] = the (undiscounted) cashflow path i receives at its
    # exercise time. Initially set to the payoff at maturity.
    cashflows = intrinsic(paths[:, -1])

    # exercise_time[i] = the step at which path i exercises.
    # Initialize to the last step (maturity).
    exercise_time = np.full(n_sims, n_steps)

    # Step 3: Backward induction
    for t in range(n_steps - 1, 0, -1):
        S_t = paths[:, t]
        iv = intrinsic(S_t)

        # Identify in-the-money paths
        itm = iv > 0
        if np.sum(itm) == 0:
            continue

        # Continuation value: discount future cashflows back to step t
        # For each path, the cashflow occurs at exercise_time[i], so we
        # discount from exercise_time[i] to t.
        steps_ahead = exercise_time[itm] - t
        continuation = cashflows[itm] * np.exp(-r * dt * steps_ahead)

        # Polynomial regression of continuation value on current stock price
        # Using degree-3 polynomial for a good bias-variance tradeoff
        S_itm = S_t[itm]
        try:
            coeffs = np.polyfit(S_itm, continuation, deg=3)
            estimated_continuation = np.polyval(coeffs, S_itm)
        except (np.linalg.LinAlgError, ValueError):
            # If regression fails (e.g., too few points), skip this step
            continue

        # Exercise decision: exercise if intrinsic > estimated continuation
        exercise_mask = iv[itm] > estimated_continuation

        # Update cashflows and exercise times for paths that exercise
        itm_indices = np.where(itm)[0]
        exercise_indices = itm_indices[exercise_mask]

        cashflows[exercise_indices] = iv[exercise_indices]
        exercise_time[exercise_indices] = t

    # Step 4: Discount all cashflows to time 0
    discounted_payoffs = cashflows * np.exp(-r * dt * exercise_time)

    return _mc_result(discounted_payoffs)


# ---------------------------------------------------------------------------
# 4. Asian Option — Monte Carlo
# ---------------------------------------------------------------------------

def monte_carlo_asian(S0, K, r, sigma, T, n_steps=252, n_sims=100000,
                      avg_type='arithmetic', option_type='call', seed=42):
    """
    Price an Asian (average price) option using Monte Carlo simulation.

    Asian options have payoffs that depend on the average stock price over
    the life of the option, making them path-dependent. The averaging
    reduces the impact of stock price manipulation at expiry and lowers
    the option price relative to a vanilla European option (since the
    variance of the average is lower than the variance of the terminal
    price by Jensen's inequality).

    Two averaging methods:

        **Arithmetic average**:
            A = (1/n) * sum_{i=0}^{n} S(t_i)
            Payoff: max(phi * (A - K), 0)
            No closed-form solution exists; must be priced via MC.

        **Geometric average**:
            G = exp( (1/n) * sum_{i=0}^{n} ln(S(t_i)) )
            Payoff: max(phi * (G - K), 0)
            A closed-form solution exists (the geometric average of
            log-normal r.v.s is log-normal), making it useful as a
            control variate for the arithmetic Asian.

    Parameters
    ----------
    S0 : float
        Initial stock price.
    K : float
        Strike price.
    r : float
        Risk-free rate (annualized).
    sigma : float
        Volatility (annualized).
    T : float
        Time to maturity in years.
    n_steps : int, optional
        Number of time steps (monitoring dates). Default 252 (daily).
    n_sims : int, optional
        Number of MC paths. Default 100,000.
    avg_type : str, optional
        'arithmetic' or 'geometric'. Default 'arithmetic'.
    option_type : str, optional
        'call' or 'put'. Default 'call'.
    seed : int or None, optional
        Random seed. Default 42.

    Returns
    -------
    dict
        {'price', 'std_error', 'ci_lower', 'ci_upper'}
    """
    if option_type not in ('call', 'put'):
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")
    if avg_type not in ('arithmetic', 'geometric'):
        raise ValueError(f"avg_type must be 'arithmetic' or 'geometric', got '{avg_type}'")

    # Simulate full paths
    paths = simulate_gbm(S0, r, sigma, T, n_steps, n_sims, seed=seed)

    # Compute the average along each path (including S0)
    if avg_type == 'arithmetic':
        avg_prices = np.mean(paths, axis=1)
    else:
        # Geometric average = exp(mean of log prices)
        avg_prices = np.exp(np.mean(np.log(paths), axis=1))

    # Compute payoffs
    if option_type == 'call':
        payoffs = np.maximum(avg_prices - K, 0.0)
    else:
        payoffs = np.maximum(K - avg_prices, 0.0)

    # Discount to present value
    discounted_payoffs = np.exp(-r * T) * payoffs

    return _mc_result(discounted_payoffs)


# ---------------------------------------------------------------------------
# 5. Barrier Option — Monte Carlo
# ---------------------------------------------------------------------------

def monte_carlo_barrier(S0, K, r, sigma, T, n_steps=252, n_sims=100000,
                        barrier=120, barrier_type='up-and-out',
                        option_type='call', seed=42):
    """
    Price a barrier option using Monte Carlo simulation.

    Barrier options are path-dependent options that are either activated
    ("knock-in") or extinguished ("knock-out") when the underlying
    stock price crosses a predetermined barrier level during the option's
    life.

    Barrier types:
        **up-and-out**: Option expires worthless if S ever rises above
            the barrier. The holder benefits only if the barrier is
            never breached.
        **up-and-in**: Option only becomes active if S rises above the
            barrier at some point. Before that, the option has zero value.
        **down-and-out**: Option expires worthless if S ever falls below
            the barrier.
        **down-and-in**: Option only activates if S falls below the barrier.

    The in/out pairs satisfy parity: V_in + V_out = V_vanilla, which can
    serve as a sanity check.

    Note: This discrete-monitoring simulation is subject to barrier-shift
    bias. For high-frequency monitoring, the Broadie-Glasserman-Kou (1997)
    continuity correction can improve accuracy.

    Parameters
    ----------
    S0 : float
        Initial stock price.
    K : float
        Strike price.
    r : float
        Risk-free rate.
    sigma : float
        Volatility.
    T : float
        Time to maturity in years.
    n_steps : int, optional
        Number of monitoring steps. Default 252.
    n_sims : int, optional
        Number of MC paths. Default 100,000.
    barrier : float
        Barrier level.
    barrier_type : str, optional
        One of 'up-and-out', 'up-and-in', 'down-and-out', 'down-and-in'.
        Default 'up-and-out'.
    option_type : str, optional
        'call' or 'put'. Default 'call'.
    seed : int or None, optional
        Random seed. Default 42.

    Returns
    -------
    dict
        {'price', 'std_error', 'ci_lower', 'ci_upper'}
    """
    valid_barrier_types = ('up-and-out', 'up-and-in', 'down-and-out', 'down-and-in')
    if barrier_type not in valid_barrier_types:
        raise ValueError(f"barrier_type must be one of {valid_barrier_types}, got '{barrier_type}'")
    if option_type not in ('call', 'put'):
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")

    # Simulate full paths
    paths = simulate_gbm(S0, r, sigma, T, n_steps, n_sims, seed=seed)
    S_T = paths[:, -1]

    # Determine whether each path has crossed the barrier
    if barrier_type.startswith('up'):
        # Barrier is above: check if any price along the path >= barrier
        crossed = np.any(paths >= barrier, axis=1)
    else:
        # Barrier is below: check if any price along the path <= barrier
        crossed = np.any(paths <= barrier, axis=1)

    # Compute vanilla payoffs at maturity
    if option_type == 'call':
        vanilla_payoffs = np.maximum(S_T - K, 0.0)
    else:
        vanilla_payoffs = np.maximum(K - S_T, 0.0)

    # Apply barrier condition
    if barrier_type.endswith('out'):
        # Knock-out: payoff is zero if barrier was crossed
        payoffs = np.where(crossed, 0.0, vanilla_payoffs)
    else:
        # Knock-in: payoff is non-zero only if barrier was crossed
        payoffs = np.where(crossed, vanilla_payoffs, 0.0)

    # Discount to present value
    discounted_payoffs = np.exp(-r * T) * payoffs

    return _mc_result(discounted_payoffs)


# ---------------------------------------------------------------------------
# 6. Lookback Option — Monte Carlo (Floating Strike)
# ---------------------------------------------------------------------------

def monte_carlo_lookback(S0, K, r, sigma, T, n_steps=252, n_sims=100000,
                         option_type='call', seed=42):
    """
    Price a floating-strike lookback option using Monte Carlo simulation.

    Lookback options have payoffs that depend on the extreme values of the
    stock price over the option's life. The floating-strike variant
    adjusts the effective strike to be the most favorable price observed:

        **Lookback call** (buy at the lowest):
            Payoff = S_T - S_min

        **Lookback put** (sell at the highest):
            Payoff = S_max - S_T

    where:
        S_T   = stock price at maturity
        S_min = minimum stock price over the path
        S_max = maximum stock price over the path

    These payoffs are always non-negative, so lookback options are always
    worth at least as much as the corresponding vanilla option (they
    dominate vanilla options). The strike K parameter is not used in
    the floating-strike lookback payoff but is retained in the function
    signature for API consistency.

    Note: Discrete-monitoring introduces a downward bias for the call
    (S_min is overestimated) and similarly for the put. Using more time
    steps (n_steps) reduces this bias.

    Parameters
    ----------
    S0 : float
        Initial stock price.
    K : float
        Strike price (not used in floating-strike payoff; retained for
        API consistency).
    r : float
        Risk-free rate.
    sigma : float
        Volatility.
    T : float
        Time to maturity in years.
    n_steps : int, optional
        Number of time steps. Default 252 (daily monitoring).
    n_sims : int, optional
        Number of MC paths. Default 100,000.
    option_type : str, optional
        'call' or 'put'. Default 'call'.
    seed : int or None, optional
        Random seed. Default 42.

    Returns
    -------
    dict
        {'price', 'std_error', 'ci_lower', 'ci_upper'}
    """
    if option_type not in ('call', 'put'):
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")

    # Simulate full paths
    paths = simulate_gbm(S0, r, sigma, T, n_steps, n_sims, seed=seed)
    S_T = paths[:, -1]

    if option_type == 'call':
        # Buy at the lowest price observed
        S_min = np.min(paths, axis=1)
        payoffs = S_T - S_min  # Always >= 0
    else:
        # Sell at the highest price observed
        S_max = np.max(paths, axis=1)
        payoffs = S_max - S_T  # Always >= 0

    # Discount to present value
    discounted_payoffs = np.exp(-r * T) * payoffs

    return _mc_result(discounted_payoffs)
