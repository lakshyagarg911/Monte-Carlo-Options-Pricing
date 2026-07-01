"""
Variance Reduction Techniques and Convergence Analysis for Monte Carlo
Option Pricing.

This module implements two classical variance reduction methods and a
convergence analysis utility:

1. **Antithetic Variates** (for European options):
   Exploits the symmetry of the normal distribution by pairing each
   simulated path with its "mirror" path (using -Z instead of Z).
   The negative correlation between paired payoffs reduces the variance
   of the combined estimator.

2. **Control Variates** (for Arithmetic Asian options):
   Uses the geometric Asian option (which has a known closed-form price
   via the Kemna-Vorst formula) as a control variate to reduce the
   variance of the arithmetic Asian MC estimate. The idea is:

       C_cv = C_arith_mc - beta * (C_geom_mc - C_geom_exact)

   Since C_geom_mc and C_arith_mc are computed from the *same* paths,
   they are highly correlated. The correction term beta * (C_geom_mc -
   C_geom_exact) removes much of the sampling noise.

3. **Convergence Analysis**:
   Runs a pricing function at increasing simulation counts to
   empirically demonstrate the O(1/sqrt(N)) convergence rate of
   Monte Carlo estimators.

Financial Background
--------------------
Variance reduction is critical in Monte Carlo pricing because the
standard error scales as O(1/sqrt(N)). To halve the standard error
naively, one must quadruple the number of simulations. Variance
reduction techniques achieve the same accuracy with fewer simulations
by exploiting problem structure (e.g., symmetry, known benchmarks).

Dependencies:
    numpy, scipy, monte_carlo_engine, option_pricing
"""

import numpy as np
from scipy.stats import norm

from monte_carlo_engine import simulate_gbm, simulate_gbm_antithetic
from option_pricing import monte_carlo_european, monte_carlo_asian


# ---------------------------------------------------------------------------
# 1. European Option with Antithetic Variates
# ---------------------------------------------------------------------------

def european_antithetic(S0, K, r, sigma, T, n_sims=100000, option_type='call', seed=42):
    """
    Price a European option using antithetic variates for variance reduction.

    For each base random draw Z, we simulate two terminal stock prices:

        S_T^+  = S0 * exp((r - σ²/2)*T + σ*√T * Z)     (standard)
        S_T^-  = S0 * exp((r - σ²/2)*T + σ*√T * (-Z))   (antithetic)

    The antithetic estimator averages the payoffs from both paths:

        V_pair = [payoff(S_T^+) + payoff(S_T^-)] / 2

    The final price is exp(-rT) * mean(V_pair). Because S_T^+ and S_T^-
    are negatively correlated (when one is high, the other tends to be
    low), the variance of V_pair is lower than that of two independent
    samples:

        Var(V_pair) = [Var(V) + Cov(V^+, V^-)] / 2 < Var(V)

    since Cov(V^+, V^-) < 0. Typical variance reduction is 30-50%.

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
        Total number of simulation paths. Half will be standard, half
        antithetic. Default 100,000.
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

    # Use antithetic GBM engine with a single time step for European pricing
    paths = simulate_gbm_antithetic(S0, r, sigma, T, n_steps=1, n_sims=n_sims, seed=seed)
    S_T = paths[:, -1]

    # Compute payoffs
    if option_type == 'call':
        payoffs = np.maximum(S_T - K, 0.0)
    else:
        payoffs = np.maximum(K - S_T, 0.0)

    # Average paired payoffs (first half are standard, second half antithetic)
    n_half = len(payoffs) // 2
    paired_payoffs = (payoffs[:n_half] + payoffs[n_half:2 * n_half]) / 2.0

    # Discount to present value
    discounted = np.exp(-r * T) * paired_payoffs

    price = np.mean(discounted)
    std_error = np.std(discounted, ddof=1) / np.sqrt(len(discounted))

    return {
        'price': float(price),
        'std_error': float(std_error),
        'ci_lower': float(price - 1.96 * std_error),
        'ci_upper': float(price + 1.96 * std_error),
    }


# ---------------------------------------------------------------------------
# 2. Arithmetic Asian Option with Geometric Asian Control Variate
# ---------------------------------------------------------------------------

def _geometric_asian_exact(S0, K, r, sigma, T, option_type='call'):
    """
    Compute the closed-form price of a geometric Asian option using the
    Kemna-Vorst (1990) formula (continuous-monitoring approximation).

    The geometric average of a log-normal process is itself log-normal,
    which allows a Black-Scholes-like closed-form solution. For
    continuous monitoring:

        σ_g = σ / √3
        r_g = 0.5 * (r - σ²/6 + σ_g²)

    The adjusted drift r_g accounts for the fact that the geometric
    average grows at a rate between 0 and r, and the adjusted volatility
    σ_g reflects the variance reduction from averaging.

    The price is then computed using the standard Black-Scholes formula
    with the adjusted parameters (S0, K, r_g, σ_g, T).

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
        Time to maturity.
    option_type : str
        'call' or 'put'.

    Returns
    -------
    float
        Closed-form geometric Asian option price.

    References
    ----------
    Kemna, A. G. Z., & Vorst, A. C. F. (1990). "A pricing method for
    options based on average asset values." Journal of Banking & Finance,
    14(1), 113-129.
    """
    # Adjusted volatility for continuous geometric average
    sigma_g = sigma / np.sqrt(3.0)

    # Adjusted risk-neutral drift
    r_g = 0.5 * (r - sigma ** 2 / 6.0 + sigma_g ** 2)

    # Black-Scholes with adjusted parameters
    d1 = (np.log(S0 / K) + (r_g + 0.5 * sigma_g ** 2) * T) / (sigma_g * np.sqrt(T))
    d2 = d1 - sigma_g * np.sqrt(T)

    if option_type == 'call':
        price = S0 * np.exp((r_g - r) * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S0 * np.exp((r_g - r) * T) * norm.cdf(-d1)

    return float(max(price, 0.0))


def asian_control_variate(S0, K, r, sigma, T, n_steps=252, n_sims=100000,
                          option_type='call', seed=42):
    """
    Price an arithmetic Asian option using the geometric Asian option
    as a control variate.

    The arithmetic Asian option has no closed-form solution, but the
    geometric Asian does (Kemna-Vorst). Since both depend on the same
    path, their MC estimates are highly correlated. The control variate
    technique exploits this:

        C_cv = C_arith_mc - β * (C_geom_mc - C_geom_exact)

    where:
        C_arith_mc  = naive MC estimate of the arithmetic Asian price
        C_geom_mc   = MC estimate of the geometric Asian from the same paths
        C_geom_exact = Kemna-Vorst closed-form geometric Asian price
        β = Cov(C_arith, C_geom) / Var(C_geom)

    The correction term β * (C_geom_mc - C_geom_exact) has zero
    expectation but is correlated with the estimation error in
    C_arith_mc, so subtracting it reduces variance.

    The optimal β minimizes Var(C_cv) and is estimated from the
    simulated sample itself.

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
        Number of monitoring dates. Default 252 (daily).
    n_sims : int, optional
        Number of MC paths. Default 100,000.
    option_type : str, optional
        'call' or 'put'. Default 'call'.
    seed : int or None, optional
        Random seed. Default 42.

    Returns
    -------
    dict
        {
            'price':          float,  # Control-variate adjusted price
            'std_error':      float,  # Standard error of CV estimate
            'ci_lower':       float,  # Lower 95% CI
            'ci_upper':       float,  # Upper 95% CI
            'variance_ratio': float,  # Var(naive) / Var(CV), >1 means CV helped
        }

    References
    ----------
    Glasserman, P. (2003). "Monte Carlo Methods in Financial Engineering."
    Springer. Chapter 4: Variance Reduction Techniques.
    """
    if option_type not in ('call', 'put'):
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")

    # Simulate full paths from the same seed
    paths = simulate_gbm(S0, r, sigma, T, n_steps, n_sims, seed=seed)

    # Compute arithmetic average along each path (all n_steps+1 prices)
    arith_avg = np.mean(paths, axis=1)

    # Compute geometric average along each path
    geom_avg = np.exp(np.mean(np.log(paths), axis=1))

    # Compute payoffs for both averaging methods
    if option_type == 'call':
        arith_payoffs = np.maximum(arith_avg - K, 0.0)
        geom_payoffs = np.maximum(geom_avg - K, 0.0)
    else:
        arith_payoffs = np.maximum(K - arith_avg, 0.0)
        geom_payoffs = np.maximum(K - geom_avg, 0.0)

    # Discount both to present value
    discount = np.exp(-r * T)
    disc_arith = discount * arith_payoffs
    disc_geom = discount * geom_payoffs

    # Exact geometric Asian price (Kemna-Vorst)
    geom_exact = _geometric_asian_exact(S0, K, r, sigma, T, option_type)

    # Compute optimal beta = Cov(arith, geom) / Var(geom)
    cov_matrix = np.cov(disc_arith, disc_geom)
    var_geom = cov_matrix[1, 1]

    if var_geom > 0:
        beta = cov_matrix[0, 1] / var_geom
    else:
        beta = 0.0

    # Control variate adjusted payoffs
    cv_payoffs = disc_arith - beta * (disc_geom - geom_exact)

    # Statistics
    price = np.mean(cv_payoffs)
    std_error = np.std(cv_payoffs, ddof=1) / np.sqrt(n_sims)

    # Variance ratio: how much better is CV vs naive?
    naive_var = np.var(disc_arith, ddof=1)
    cv_var = np.var(cv_payoffs, ddof=1)
    variance_ratio = naive_var / cv_var if cv_var > 0 else float('inf')

    return {
        'price': float(price),
        'std_error': float(std_error),
        'ci_lower': float(price - 1.96 * std_error),
        'ci_upper': float(price + 1.96 * std_error),
        'variance_ratio': float(variance_ratio),
    }


# ---------------------------------------------------------------------------
# 3. Convergence Analysis
# ---------------------------------------------------------------------------

def convergence_analysis(pricer_func, pricer_params, sim_counts=None,
                         n_trials=20, seed=42):
    """
    Analyze the convergence of a Monte Carlo pricer as the number of
    simulations increases.

    Monte Carlo estimators converge at rate O(1/√N) by the Central Limit
    Theorem. This function empirically demonstrates that convergence by
    running the pricer multiple times at each simulation count with
    different seeds, collecting price distributions, and computing
    summary statistics.

    At each simulation count N, the function runs n_trials independent
    trials (each with a unique seed derived from the base seed) and
    records the price from each trial. The mean and standard deviation
    across trials approximate the bias and sampling variability of the
    estimator at that simulation count.

    Parameters
    ----------
    pricer_func : callable
        A pricing function that accepts keyword arguments including
        'n_sims' and 'seed', and returns a dict with key 'price'.
        Examples: monte_carlo_european, european_antithetic, etc.
    pricer_params : dict
        Dictionary of fixed parameters to pass to pricer_func.
        Must NOT include 'n_sims' or 'seed' (these are varied
        internally).
    sim_counts : list of int or None, optional
        Simulation counts to test. Default:
        [100, 500, 1000, 5000, 10000, 50000, 100000].
    n_trials : int, optional
        Number of independent pricing trials at each sim count.
        Default 20. More trials give smoother convergence curves.
    seed : int, optional
        Base random seed. Trial seeds are derived as seed + trial_index.
        Default 42.

    Returns
    -------
    dict
        {
            'sim_counts':  list[int],    # Simulation counts tested
            'mean_prices': list[float],  # Mean price across trials
            'std_prices':  list[float],  # Std dev of prices across trials
            'ci_lower':    list[float],  # mean - 1.96 * std
            'ci_upper':    list[float],  # mean + 1.96 * std
        }

    Examples
    --------
    >>> from option_pricing import monte_carlo_european
    >>> params = {'S0': 100, 'K': 100, 'r': 0.05, 'sigma': 0.2, 'T': 1.0}
    >>> result = convergence_analysis(monte_carlo_european, params, n_trials=5)
    >>> len(result['sim_counts'])
    7
    >>> all(s > 0 for s in result['std_prices'])
    True
    """
    if sim_counts is None:
        sim_counts = [100, 500, 1000, 5000, 10000, 50000, 100000]

    mean_prices = []
    std_prices = []
    ci_lower = []
    ci_upper = []

    for n_sims in sim_counts:
        trial_prices = []
        for trial in range(n_trials):
            trial_seed = seed + trial
            result = pricer_func(**pricer_params, n_sims=n_sims, seed=trial_seed)
            trial_prices.append(result['price'])

        trial_prices = np.array(trial_prices)
        mean_p = np.mean(trial_prices)
        std_p = np.std(trial_prices, ddof=1)

        mean_prices.append(float(mean_p))
        std_prices.append(float(std_p))
        ci_lower.append(float(mean_p - 1.96 * std_p))
        ci_upper.append(float(mean_p + 1.96 * std_p))

    return {
        'sim_counts': list(sim_counts),
        'mean_prices': mean_prices,
        'std_prices': std_prices,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
    }
