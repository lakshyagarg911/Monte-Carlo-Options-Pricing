"""
Monte Carlo Options Pricing — Visualization Module
====================================================

Publication-quality matplotlib visualizations for Monte Carlo simulations,
option pricing convergence, Greeks sensitivity analysis, and variance
reduction comparisons.

All functions return the matplotlib Figure object and optionally save to disk.

Functions
---------
plot_price_paths           Simulated GBM stock price paths with mean ± 1σ bands.
plot_payoff_distribution   Histogram of terminal option payoffs with MC / BS annotations.
plot_convergence           MC price convergence vs simulation count with 95% CI.
plot_greeks_vs_spot        2×3 subplot grid of all Greeks as a function of spot price.
plot_variance_reduction_comparison
                           Bar chart comparing std errors across variance-reduction methods.
plot_american_vs_european  American vs European put prices with early-exercise premium shading.
"""

from __future__ import annotations

import warnings
from typing import Callable, Dict, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# ---------------------------------------------------------------------------
# Style & palette setup
# ---------------------------------------------------------------------------
_STYLE_CANDIDATES = ["seaborn-v0_8-darkgrid", "seaborn-darkgrid", "ggplot"]
for _style in _STYLE_CANDIDATES:
    try:
        plt.style.use(_style)
        break
    except OSError:
        continue

# Consistent colour palette (pleasant, high-contrast, colour-blind friendly)
COLORS = {
    "primary": "#2196F3",      # blue
    "secondary": "#FF9800",    # orange
    "accent": "#4CAF50",       # green
    "danger": "#F44336",       # red
    "purple": "#9C27B0",       # purple
    "teal": "#009688",         # teal
    "grey": "#607D8B",         # blue-grey
    "dark": "#263238",         # dark slate
}

_GREEK_COLORS = [
    COLORS["primary"],
    COLORS["secondary"],
    COLORS["accent"],
    COLORS["purple"],
    COLORS["danger"],
    COLORS["teal"],
]

# ---------------------------------------------------------------------------
# Imports from project modules
# ---------------------------------------------------------------------------
from monte_carlo_engine import simulate_gbm
from option_pricing import (
    black_scholes,
    monte_carlo_european,
)
from greeks import compute_all_greeks
from variance_reduction import (
    european_antithetic,
    asian_control_variate,
    convergence_analysis,
)


# ===================================================================
# Helper
# ===================================================================
def _save_fig(fig: plt.Figure, save_path: Optional[str]) -> None:
    """Save *fig* to *save_path* if provided."""
    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")


# ===================================================================
# 1. Price-path fan chart
# ===================================================================
def plot_price_paths(
    S0: float,
    r: float,
    sigma: float,
    T: float,
    n_steps: int = 252,
    n_paths: int = 50,
    n_sims: int = 1000,
    seed: int = 42,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Simulate GBM paths and plot a fan chart.

    Parameters
    ----------
    S0 : float
        Initial stock price.
    r : float
        Risk-free interest rate.
    sigma : float
        Volatility (annualised).
    T : float
        Time horizon in years.
    n_steps : int
        Number of time steps per path.
    n_paths : int
        Number of individual paths to draw.
    n_sims : int
        Total number of simulations (>= *n_paths*).
    seed : int
        Random seed for reproducibility.
    save_path : str or None
        If given, save the figure to this path.

    Returns
    -------
    matplotlib.figure.Figure
    """
    paths = simulate_gbm(S0, r, sigma, T, n_steps, n_sims, seed=seed)
    t_axis = np.linspace(0, T, n_steps + 1)

    # Randomly select n_paths indices
    rng = np.random.default_rng(seed)
    idx = rng.choice(n_sims, size=min(n_paths, n_sims), replace=False)

    mean_path = paths.mean(axis=0)
    std_path = paths.std(axis=0)

    fig, ax = plt.subplots(figsize=(12, 6))

    # Individual paths (semi-transparent)
    for i in idx:
        ax.plot(t_axis, paths[i], alpha=0.25, linewidth=0.6, color=COLORS["primary"])

    # ±1σ band
    ax.fill_between(
        t_axis,
        mean_path - std_path,
        mean_path + std_path,
        alpha=0.25,
        color=COLORS["secondary"],
        label="±1σ band",
    )

    # Mean path
    ax.plot(t_axis, mean_path, color=COLORS["danger"], linewidth=2.5, label="Mean path")

    # Horizontal reference at S0
    ax.axhline(S0, color=COLORS["grey"], linestyle="--", linewidth=1.2, label=f"S₀ = {S0:.0f}")

    ax.set_title("Monte Carlo Simulated Stock Price Paths", fontsize=15, fontweight="bold")
    ax.set_xlabel("Time (years)", fontsize=12)
    ax.set_ylabel("Stock Price ($)", fontsize=12)
    ax.legend(loc="upper left", fontsize=10)
    ax.tick_params(labelsize=10)

    fig.tight_layout()
    _save_fig(fig, save_path)
    return fig


# ===================================================================
# 2. Payoff distribution histogram
# ===================================================================
def plot_payoff_distribution(
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    n_sims: int = 100_000,
    option_type: str = "call",
    seed: int = 42,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Histogram of terminal option payoffs with MC / BS price annotations.

    Parameters
    ----------
    S0, K, r, sigma, T : float
        Standard option / market parameters.
    n_sims : int
        Number of Monte Carlo simulations.
    option_type : {'call', 'put'}
        Option type.
    seed : int
        Random seed.
    save_path : str or None
        If given, save the figure to this path.

    Returns
    -------
    matplotlib.figure.Figure
    """
    paths = simulate_gbm(S0, r, sigma, T, 1, n_sims, seed=seed)
    S_T = paths[:, -1]

    if option_type == "call":
        payoffs = np.maximum(S_T - K, 0.0)
    else:
        payoffs = np.maximum(K - S_T, 0.0)

    disc_payoffs = np.exp(-r * T) * payoffs

    mc_price = disc_payoffs.mean()
    bs_price = black_scholes(S0, K, r, sigma, T, option_type=option_type)
    p5, p95 = np.percentile(disc_payoffs, [5, 95])

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.hist(
        disc_payoffs,
        bins=100,
        density=True,
        alpha=0.7,
        color=COLORS["primary"],
        edgecolor="white",
        linewidth=0.4,
        label="Discounted payoffs",
    )

    ax.axvline(mc_price, color=COLORS["danger"], linewidth=2, linestyle="-", label=f"MC mean = {mc_price:.4f}")
    ax.axvline(p5, color=COLORS["purple"], linewidth=1.5, linestyle="--", label=f"5th pctl = {p5:.4f}")
    ax.axvline(p95, color=COLORS["purple"], linewidth=1.5, linestyle="-.", label=f"95th pctl = {p95:.4f}")

    # Annotation box
    textstr = (
        f"MC Price:  ${mc_price:.4f}\n"
        f"BS Price:  ${bs_price:.4f}\n"
        f"Diff:      ${abs(mc_price - bs_price):.4f}"
    )
    props = dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.85, edgecolor=COLORS["grey"])
    ax.text(0.97, 0.95, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment="top", horizontalalignment="right", bbox=props, family="monospace")

    ax.set_title(f"Option Payoff Distribution ({option_type.title()})", fontsize=15, fontweight="bold")
    ax.set_xlabel("Discounted Payoff ($)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.legend(loc="upper left", fontsize=10)
    ax.tick_params(labelsize=10)

    fig.tight_layout()
    _save_fig(fig, save_path)
    return fig


# ===================================================================
# 3. Convergence analysis
# ===================================================================
def plot_convergence(
    pricer_func: Callable,
    pricer_params: Dict,
    true_price: Optional[float] = None,
    sim_counts: Optional[Sequence[int]] = None,
    n_trials: int = 20,
    seed: int = 42,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot Monte Carlo price convergence vs number of simulations.

    Parameters
    ----------
    pricer_func : callable
        A pricing function whose first positional parameter set is given
        by *pricer_params* and that accepts ``n_sims`` and ``seed`` kwargs.
    pricer_params : dict
        Keyword arguments forwarded to *pricer_func* (except ``n_sims``/``seed``).
    true_price : float or None
        Analytical reference price (e.g. Black-Scholes).
    sim_counts : sequence of int or None
        Simulation counts to test.  ``None`` uses the default from
        :func:`convergence_analysis`.
    n_trials : int
        Independent repetitions per simulation count.
    seed : int
        Base random seed.
    save_path : str or None
        If given, save the figure to this path.

    Returns
    -------
    matplotlib.figure.Figure
    """
    results = convergence_analysis(
        pricer_func,
        pricer_params,
        sim_counts=sim_counts,
        n_trials=n_trials,
        seed=seed,
    )

    counts = np.asarray(results["sim_counts"])
    means = np.asarray(results["mean_prices"])
    ci_lo = np.asarray(results["ci_lower"])
    ci_hi = np.asarray(results["ci_upper"])

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.fill_between(counts, ci_lo, ci_hi, alpha=0.25, color=COLORS["primary"], label="95% CI")
    ax.plot(counts, means, "o-", color=COLORS["primary"], linewidth=2, markersize=5, label="Mean price")

    if true_price is not None:
        ax.axhline(true_price, color=COLORS["danger"], linewidth=1.8, linestyle="--",
                   label=f"Analytical = {true_price:.4f}")

    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

    ax.set_title("Monte Carlo Price Convergence", fontsize=15, fontweight="bold")
    ax.set_xlabel("Number of Simulations", fontsize=12)
    ax.set_ylabel("Option Price ($)", fontsize=12)
    ax.legend(fontsize=10)
    ax.tick_params(labelsize=10)

    fig.tight_layout()
    _save_fig(fig, save_path)
    return fig


# ===================================================================
# 4. Greeks vs Spot
# ===================================================================
def plot_greeks_vs_spot(
    K: float,
    r: float,
    sigma: float,
    T: float,
    spot_range: Tuple[float, float] = (50, 150),
    n_points: int = 50,
    n_sims: int = 50_000,
    option_type: str = "call",
    seed: int = 42,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """2×3 subplot grid showing each Greek as a function of spot price.

    Parameters
    ----------
    K, r, sigma, T : float
        Strike and market parameters (spot varies).
    spot_range : tuple of float
        (low, high) range for spot prices.
    n_points : int
        Number of spot-price evaluation points.
    n_sims : int
        MC simulations per point.
    option_type : {'call', 'put'}
        Option type.
    seed : int
        Random seed.
    save_path : str or None
        If given, save the figure to this path.

    Returns
    -------
    matplotlib.figure.Figure
    """
    spots = np.linspace(spot_range[0], spot_range[1], n_points)
    greek_names = ["price", "delta", "gamma", "vega", "theta", "rho"]
    greek_labels = ["Price ($)", "Delta (Δ)", "Gamma (Γ)", "Vega (ν)", "Theta (Θ)", "Rho (ρ)"]

    # Pre-allocate
    data = {g: np.empty(n_points) for g in greek_names}

    for i, s in enumerate(spots):
        res = compute_all_greeks(s, K, r, sigma, T, n_sims=n_sims, option_type=option_type, seed=seed)
        for g in greek_names:
            data[g][i] = res[g]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()

    for idx, (gname, glabel) in enumerate(zip(greek_names, greek_labels)):
        ax = axes[idx]
        ax.plot(spots, data[gname], color=_GREEK_COLORS[idx], linewidth=2)
        ax.set_xlabel("Spot Price ($)", fontsize=10)
        ax.set_ylabel(glabel, fontsize=10)
        ax.set_title(glabel, fontsize=12, fontweight="bold")
        ax.axvline(K, color=COLORS["grey"], linestyle=":", linewidth=1, alpha=0.7)
        ax.tick_params(labelsize=9)

    fig.suptitle(
        f"Option Greeks vs Spot Price ({option_type.title()}, K={K:.0f})",
        fontsize=15,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    _save_fig(fig, save_path)
    return fig


# ===================================================================
# 5. Variance-reduction comparison
# ===================================================================
def plot_variance_reduction_comparison(
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    n_sims: int = 100_000,
    seed: int = 42,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Bar chart comparing standard errors of naive, antithetic, and control-variate MC.

    Parameters
    ----------
    S0, K, r, sigma, T : float
        Standard option / market parameters.
    n_sims : int
        Number of Monte Carlo simulations per method.
    seed : int
        Random seed.
    save_path : str or None
        If given, save the figure to this path.

    Returns
    -------
    matplotlib.figure.Figure
    """
    naive_res = monte_carlo_european(S0, K, r, sigma, T, n_sims=n_sims, option_type="call", seed=seed)
    anti_res = european_antithetic(S0, K, r, sigma, T, n_sims=n_sims, option_type="call", seed=seed)
    cv_res = asian_control_variate(S0, K, r, sigma, T, n_sims=n_sims, option_type="call", seed=seed)

    methods = ["Naive MC", "Antithetic", "Control Variate\n(Asian)"]
    prices = [naive_res["price"], anti_res["price"], cv_res["price"]]
    errors = [naive_res["std_error"], anti_res["std_error"], cv_res["std_error"]]
    bar_colors = [COLORS["primary"], COLORS["secondary"], COLORS["accent"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # --- Left panel: standard-error bar chart ---
    bars = ax1.bar(methods, errors, color=bar_colors, edgecolor="white", width=0.55)
    for bar, val in zip(bars, errors):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(errors) * 0.02,
            f"{val:.6f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax1.set_ylabel("Standard Error ($)", fontsize=12)
    ax1.set_title("Standard Error Comparison", fontsize=13, fontweight="bold")
    ax1.tick_params(labelsize=10)

    # --- Right panel: price estimates with error bars ---
    x_pos = np.arange(len(methods))
    ax2.bar(
        x_pos,
        prices,
        yerr=[1.96 * e for e in errors],
        capsize=6,
        color=bar_colors,
        edgecolor="white",
        width=0.55,
        alpha=0.85,
    )
    for xi, p in zip(x_pos, prices):
        ax2.text(xi, p + max(prices) * 0.005, f"${p:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(methods)
    ax2.set_ylabel("Option Price ($)", fontsize=12)
    ax2.set_title("Price Estimates (95% CI error bars)", fontsize=13, fontweight="bold")
    ax2.tick_params(labelsize=10)

    fig.suptitle("Variance Reduction Comparison", fontsize=15, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_fig(fig, save_path)
    return fig


# ===================================================================
# 6. American vs European put prices
# ===================================================================
def plot_american_vs_european(
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    n_steps: int = 50,
    n_sims: int = 100_000,
    seed: int = 42,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Compare American and European put prices across spot prices.

    The early-exercise premium (American − European) is shaded.

    Parameters
    ----------
    S0 : float
        Reference spot (used only for centering the range).
    K, r, sigma, T : float
        Standard option / market parameters.
    n_steps : int
        Number of time steps in the LSM algorithm.
    n_sims : int
        Number of Monte Carlo simulations.
    seed : int
        Random seed.
    save_path : str or None
        If given, save the figure to this path.

    Returns
    -------
    matplotlib.figure.Figure
    """
    from option_pricing import monte_carlo_american_lsm, monte_carlo_european

    spots = np.linspace(K * 0.80, K * 1.20, 21)

    am_prices = np.empty_like(spots)
    eu_mc_prices = np.empty_like(spots)
    bs_prices = np.empty_like(spots)

    for i, s in enumerate(spots):
        am_res = monte_carlo_american_lsm(
            s, K, r, sigma, T, n_steps=n_steps, n_sims=n_sims, option_type="put", seed=seed
        )
        eu_res = monte_carlo_european(s, K, r, sigma, T, n_sims=n_sims, option_type="put", seed=seed)
        am_prices[i] = am_res["price"]
        eu_mc_prices[i] = eu_res["price"]
        bs_prices[i] = black_scholes(s, K, r, sigma, T, option_type="put")

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(spots, am_prices, "o-", color=COLORS["danger"], linewidth=2.2, markersize=4, label="American Put (LSM)")
    ax.plot(spots, eu_mc_prices, "s-", color=COLORS["primary"], linewidth=2.2, markersize=4, label="European Put (MC)")
    ax.plot(spots, bs_prices, "--", color=COLORS["grey"], linewidth=1.8, label="European Put (BS)")

    # Shade early-exercise premium
    ax.fill_between(
        spots,
        eu_mc_prices,
        am_prices,
        where=(am_prices >= eu_mc_prices),
        interpolate=True,
        alpha=0.25,
        color=COLORS["secondary"],
        label="Early-exercise premium",
    )

    ax.axvline(K, color=COLORS["grey"], linestyle=":", linewidth=1, alpha=0.6, label=f"K = {K:.0f}")

    ax.set_title("American vs European Put Option Prices", fontsize=15, fontweight="bold")
    ax.set_xlabel("Spot Price ($)", fontsize=12)
    ax.set_ylabel("Option Price ($)", fontsize=12)
    ax.legend(fontsize=10)
    ax.tick_params(labelsize=10)

    fig.tight_layout()
    _save_fig(fig, save_path)
    return fig
