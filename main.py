#!/usr/bin/env python3
"""Monte Carlo Options Pricing — Main Demo Script

Runs all pricing models, computes Greeks, performs convergence analysis,
and generates publication-quality matplotlib visualizations.

Usage:
    python main.py
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

# ── Project imports ───────────────────────────────────────────────────
from monte_carlo_engine import simulate_gbm
from option_pricing import (
    black_scholes,
    monte_carlo_european,
    monte_carlo_american_lsm,
    monte_carlo_asian,
    monte_carlo_barrier,
    monte_carlo_lookback,
)
from greeks import compute_all_greeks
from variance_reduction import (
    european_antithetic,
    asian_control_variate,
    convergence_analysis,
)
from visualizations import (
    plot_price_paths,
    plot_payoff_distribution,
    plot_convergence,
    plot_greeks_vs_spot,
    plot_variance_reduction_comparison,
    plot_american_vs_european,
)

# ── Output directory ──────────────────────────────────────────────────
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ======================================================================
#  Formatting helpers
# ======================================================================
BANNER_WIDTH = 72


def banner(title: str) -> None:
    """Print a prominent section banner."""
    print()
    print("=" * BANNER_WIDTH)
    print(f"  {title}")
    print("=" * BANNER_WIDTH)


def sub_banner(title: str) -> None:
    """Print a lighter sub-section header."""
    print(f"\n--- {title} {'-' * max(0, BANNER_WIDTH - len(title) - 5)}")


def fmt_price(val: float) -> str:
    """Format a price value."""
    return f"${val:>10.4f}"


def fmt_pct(val: float) -> str:
    """Format a percentage value."""
    return f"{val:>8.2%}"


def print_mc_result(label: str, res: dict, bs_ref: float | None = None) -> None:
    """Pretty-print a Monte Carlo pricing result dictionary."""
    print(f"  {label:<26s} Price: {fmt_price(res['price'])}  |  "
          f"SE: {res['std_error']:.6f}  |  "
          f"95% CI: [{res['ci_lower']:.4f}, {res['ci_upper']:.4f}]", end="")
    if bs_ref is not None:
        diff = res["price"] - bs_ref
        print(f"  |  BS: {fmt_price(bs_ref)}  Δ: {diff:+.4f}", end="")
    print()


def elapsed(t0: float) -> str:
    """Return formatted elapsed time since *t0*."""
    return f"{time.perf_counter() - t0:.2f}s"


# ======================================================================
#  Market parameters
# ======================================================================
S0 = 100       # Initial stock price
K = 100        # Strike price (ATM)
r = 0.05       # Risk-free rate
sigma = 0.20   # Volatility (20%)
T = 1.0        # 1 year to maturity
n_sims = 100_000


# ======================================================================
#  MAIN
# ======================================================================
def main() -> None:
    """Run the complete Monte Carlo Options Pricing demo."""
    total_t0 = time.perf_counter()

    # ------------------------------------------------------------------
    # 0. Header
    # ------------------------------------------------------------------
    print()
    print("╔" + "═" * (BANNER_WIDTH - 2) + "╗")
    print("║" + " Monte Carlo Options Pricing Engine ".center(BANNER_WIDTH - 2) + "║")
    print("║" + " Comprehensive Analysis & Visualization ".center(BANNER_WIDTH - 2) + "║")
    print("╚" + "═" * (BANNER_WIDTH - 2) + "╝")

    sub_banner("Market Parameters")
    print(f"  Spot (S₀)    = ${S0:.2f}")
    print(f"  Strike (K)   = ${K:.2f}")
    print(f"  Risk-free (r)= {r:.2%}")
    print(f"  Volatility   = {sigma:.2%}")
    print(f"  Maturity (T) = {T:.1f} year(s)")
    print(f"  Simulations  = {n_sims:,}")

    # ------------------------------------------------------------------
    # 1. European Options
    # ------------------------------------------------------------------
    banner("1. EUROPEAN OPTION PRICING")
    t0 = time.perf_counter()

    bs_call = black_scholes(S0, K, r, sigma, T, option_type="call")
    bs_put = black_scholes(S0, K, r, sigma, T, option_type="put")
    mc_call = monte_carlo_european(S0, K, r, sigma, T, n_sims=n_sims, option_type="call", seed=42)
    mc_put = monte_carlo_european(S0, K, r, sigma, T, n_sims=n_sims, option_type="put", seed=42)

    sub_banner("Call Option")
    print(f"  {'Method':<18s} {'Price':>10s}    {'Std Error':>10s}    {'95% CI':>22s}")
    print(f"  {'─' * 18} {'─' * 10}    {'─' * 10}    {'─' * 22}")
    print(f"  {'Black-Scholes':<18s} {fmt_price(bs_call)}    {'—':>10s}    {'—':>22s}")
    print(f"  {'Monte Carlo':<18s} {fmt_price(mc_call['price'])}    "
          f"{mc_call['std_error']:>10.6f}    "
          f"[{mc_call['ci_lower']:.4f}, {mc_call['ci_upper']:.4f}]")
    print(f"  Difference: {mc_call['price'] - bs_call:+.4f}")

    sub_banner("Put Option")
    print(f"  {'Method':<18s} {'Price':>10s}    {'Std Error':>10s}    {'95% CI':>22s}")
    print(f"  {'─' * 18} {'─' * 10}    {'─' * 10}    {'─' * 22}")
    print(f"  {'Black-Scholes':<18s} {fmt_price(bs_put)}    {'—':>10s}    {'—':>22s}")
    print(f"  {'Monte Carlo':<18s} {fmt_price(mc_put['price'])}    "
          f"{mc_put['std_error']:>10.6f}    "
          f"[{mc_put['ci_lower']:.4f}, {mc_put['ci_upper']:.4f}]")
    print(f"  Difference: {mc_put['price'] - bs_put:+.4f}")

    sub_banner("Put-Call Parity Check")
    parity_lhs = mc_call["price"] - mc_put["price"]
    parity_rhs = S0 - K * np.exp(-r * T)
    print(f"  C − P             = {parity_lhs:>10.4f}")
    print(f"  S₀ − K·e^(−rT)   = {parity_rhs:>10.4f}")
    print(f"  Parity error      = {abs(parity_lhs - parity_rhs):>10.6f}")
    print(f"  [Time] {elapsed(t0)}")

    # ------------------------------------------------------------------
    # 2. American Options (LSM)
    # ------------------------------------------------------------------
    banner("2. AMERICAN OPTION PRICING (Longstaff-Schwartz)")
    t0 = time.perf_counter()

    am_put = monte_carlo_american_lsm(S0, K, r, sigma, T, n_steps=50, n_sims=n_sims, option_type="put", seed=42)
    eu_put_ref = mc_put

    sub_banner("American Put vs European Put")
    print(f"  {'Metric':<28s} {'Value':>12s}")
    print(f"  {'─' * 28} {'─' * 12}")
    print(f"  {'American Put (LSM)':<28s} {fmt_price(am_put['price'])}")
    print(f"  {'European Put (MC)':<28s} {fmt_price(eu_put_ref['price'])}")
    print(f"  {'European Put (BS)':<28s} {fmt_price(bs_put)}")
    premium = am_put["price"] - eu_put_ref["price"]
    print(f"  {'Early-exercise premium':<28s} {fmt_price(premium)}")
    if eu_put_ref["price"] > 0:
        print(f"  {'Premium (% of European)':<28s} {premium / eu_put_ref['price']:>11.2%}")
    print(f"  [Time] {elapsed(t0)}")

    # ------------------------------------------------------------------
    # 3. Exotic Options
    # ------------------------------------------------------------------
    banner("3. EXOTIC OPTION PRICING")
    t0 = time.perf_counter()

    sub_banner("Asian Options")
    asian_arith = monte_carlo_asian(S0, K, r, sigma, T, n_steps=252, n_sims=n_sims,
                                    avg_type="arithmetic", option_type="call", seed=42)
    asian_geom = monte_carlo_asian(S0, K, r, sigma, T, n_steps=252, n_sims=n_sims,
                                   avg_type="geometric", option_type="call", seed=42)
    print_mc_result("Asian (arithmetic avg)", asian_arith)
    print_mc_result("Asian (geometric avg)", asian_geom)
    print(f"  Note: Asian < European ({fmt_price(asian_arith['price'])} vs {fmt_price(mc_call['price'])}) "
          "due to averaging effect.")

    sub_banner("Barrier Option (Up-and-Out Call)")
    barrier_level = 120.0
    barrier_res = monte_carlo_barrier(S0, K, r, sigma, T, n_steps=252, n_sims=n_sims,
                                      barrier=barrier_level, barrier_type="up-and-out",
                                      option_type="call", seed=42)
    print_mc_result(f"Barrier (B={barrier_level:.0f})", barrier_res, bs_ref=bs_call)
    print(f"  Barrier discount: {(1 - barrier_res['price'] / mc_call['price']):.2%} vs vanilla call")

    sub_banner("Lookback Option (Call)")
    lookback_res = monte_carlo_lookback(S0, K, r, sigma, T, n_steps=252, n_sims=n_sims,
                                        option_type="call", seed=42)
    print_mc_result("Lookback call", lookback_res, bs_ref=bs_call)
    print(f"  Lookback premium over vanilla: "
          f"{fmt_price(lookback_res['price'] - mc_call['price'])}")

    print(f"\n  [Time] Exotic pricing total: {elapsed(t0)}")

    # ------------------------------------------------------------------
    # 4. Greeks
    # ------------------------------------------------------------------
    banner("4. OPTION GREEKS (Finite-Difference MC)")
    t0 = time.perf_counter()

    greeks_call = compute_all_greeks(S0, K, r, sigma, T, n_sims=n_sims, option_type="call", seed=42)
    greeks_put = compute_all_greeks(S0, K, r, sigma, T, n_sims=n_sims, option_type="put", seed=42)

    # Analytical BS Greeks for comparison (calls)
    from scipy.stats import norm
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    bs_delta_call = norm.cdf(d1)
    bs_gamma = norm.pdf(d1) / (S0 * sigma * np.sqrt(T))
    bs_vega_val = S0 * norm.pdf(d1) * np.sqrt(T) / 100  # per 1% vol
    bs_theta_call = (-(S0 * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
                     - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
    bs_rho_call = K * T * np.exp(-r * T) * norm.cdf(d2) / 100  # per 1% rate

    print(f"\n  {'Greek':<10s} {'MC Call':>12s} {'BS Call':>12s} {'MC Put':>12s}")
    print(f"  {'─' * 10} {'─' * 12} {'─' * 12} {'─' * 12}")
    print(f"  {'Price':<10s} {greeks_call['price']:>12.4f} {bs_call:>12.4f} {greeks_put['price']:>12.4f}")
    print(f"  {'Delta':<10s} {greeks_call['delta']:>12.4f} {bs_delta_call:>12.4f} {greeks_put['delta']:>12.4f}")
    print(f"  {'Gamma':<10s} {greeks_call['gamma']:>12.4f} {bs_gamma:>12.4f} {greeks_put['gamma']:>12.4f}")
    print(f"  {'Vega':<10s} {greeks_call['vega']:>12.4f} {bs_vega_val:>12.4f} {greeks_put['vega']:>12.4f}")
    print(f"  {'Theta':<10s} {greeks_call['theta']:>12.4f} {bs_theta_call:>12.4f} {greeks_put['theta']:>12.4f}")
    print(f"  {'Rho':<10s} {greeks_call['rho']:>12.4f} {bs_rho_call:>12.4f} {greeks_put['rho']:>12.4f}")

    print(f"\n  [Time] {elapsed(t0)}")

    # ------------------------------------------------------------------
    # 5. Variance Reduction
    # ------------------------------------------------------------------
    banner("5. VARIANCE REDUCTION TECHNIQUES")
    t0 = time.perf_counter()

    naive = monte_carlo_european(S0, K, r, sigma, T, n_sims=n_sims, option_type="call", seed=42)
    anti = european_antithetic(S0, K, r, sigma, T, n_sims=n_sims, option_type="call", seed=42)
    cv = asian_control_variate(S0, K, r, sigma, T, n_sims=n_sims, option_type="call", seed=42)

    sub_banner("European Call — Naive vs Antithetic")
    print(f"  {'Method':<22s} {'Price':>10s}   {'Std Error':>10s}   {'Reduction':>10s}")
    print(f"  {'─' * 22} {'─' * 10}   {'─' * 10}   {'─' * 10}")
    print(f"  {'Naive MC':<22s} {fmt_price(naive['price'])}   {naive['std_error']:>10.6f}   {'baseline':>10s}")

    anti_reduction = 1 - anti["std_error"] / naive["std_error"] if naive["std_error"] > 0 else 0
    print(f"  {'Antithetic':<22s} {fmt_price(anti['price'])}   {anti['std_error']:>10.6f}   "
          f"{anti_reduction:>9.1%}")

    sub_banner("Asian Call — Control Variate")
    naive_asian = monte_carlo_asian(S0, K, r, sigma, T, n_sims=n_sims, option_type="call", seed=42)
    cv_reduction = 1 - cv["std_error"] / naive_asian["std_error"] if naive_asian["std_error"] > 0 else 0
    print(f"  {'Naive Asian MC':<22s} {fmt_price(naive_asian['price'])}   {naive_asian['std_error']:>10.6f}   "
          f"{'baseline':>10s}")
    print(f"  {'Control Variate':<22s} {fmt_price(cv['price'])}   {cv['std_error']:>10.6f}   "
          f"{cv_reduction:>9.1%}")
    if "variance_ratio" in cv:
        print(f"  Variance ratio (CV / naive): {cv['variance_ratio']:.4f}")

    print(f"\n  [Time] {elapsed(t0)}")

    # ------------------------------------------------------------------
    # 6. Convergence Analysis
    # ------------------------------------------------------------------
    banner("6. CONVERGENCE ANALYSIS")
    t0 = time.perf_counter()

    sim_counts = [500, 1000, 2000, 5000, 10_000, 25_000, 50_000, 100_000]
    conv = convergence_analysis(
        monte_carlo_european,
        {"S0": S0, "K": K, "r": r, "sigma": sigma, "T": T, "option_type": "call"},
        sim_counts=sim_counts,
        n_trials=20,
        seed=42,
    )

    print(f"\n  {'N sims':>10s}   {'Mean Price':>10s}   {'Std':>8s}   {'95% CI':>22s}   {'Error vs BS':>12s}")
    print(f"  {'─' * 10}   {'─' * 10}   {'─' * 8}   {'─' * 22}   {'─' * 12}")
    for i, n in enumerate(conv["sim_counts"]):
        mean_p = conv["mean_prices"][i]
        std_p = conv["std_prices"][i]
        ci_l = conv["ci_lower"][i]
        ci_h = conv["ci_upper"][i]
        err = abs(mean_p - bs_call)
        print(f"  {n:>10,d}   ${mean_p:>9.4f}   {std_p:>8.4f}   "
              f"[{ci_l:.4f}, {ci_h:.4f}]   {err:>11.4f}")

    print(f"\n  BS reference price: {fmt_price(bs_call)}")
    print(f"  [Time] {elapsed(t0)}")

    # ------------------------------------------------------------------
    # 7. Generate All Plots
    # ------------------------------------------------------------------
    banner("7. GENERATING VISUALIZATIONS")
    t0 = time.perf_counter()

    plot_list = []

    def track_plot(name: str, func, **kwargs):
        """Run a plotting function, track its save path, and report timing."""
        pt0 = time.perf_counter()
        save = os.path.join(OUTPUT_DIR, f"{name}.png")
        func(save_path=save, **kwargs)
        plot_list.append(save)
        print(f"  [OK] {save:<45s}  ({elapsed(pt0)})")

    print()
    track_plot(
        "price_paths",
        plot_price_paths,
        S0=S0, r=r, sigma=sigma, T=T, n_steps=252, n_paths=50, n_sims=1000, seed=42,
    )
    track_plot(
        "payoff_distribution_call",
        plot_payoff_distribution,
        S0=S0, K=K, r=r, sigma=sigma, T=T, n_sims=n_sims, option_type="call", seed=42,
    )
    track_plot(
        "payoff_distribution_put",
        plot_payoff_distribution,
        S0=S0, K=K, r=r, sigma=sigma, T=T, n_sims=n_sims, option_type="put", seed=42,
    )
    track_plot(
        "convergence",
        plot_convergence,
        pricer_func=monte_carlo_european,
        pricer_params={"S0": S0, "K": K, "r": r, "sigma": sigma, "T": T, "option_type": "call"},
        true_price=bs_call,
        sim_counts=sim_counts,
        n_trials=20,
        seed=42,
    )
    track_plot(
        "greeks_vs_spot_call",
        plot_greeks_vs_spot,
        K=K, r=r, sigma=sigma, T=T, spot_range=(50, 150), n_points=30,
        n_sims=50_000, option_type="call", seed=42,
    )
    track_plot(
        "greeks_vs_spot_put",
        plot_greeks_vs_spot,
        K=K, r=r, sigma=sigma, T=T, spot_range=(50, 150), n_points=30,
        n_sims=50_000, option_type="put", seed=42,
    )
    track_plot(
        "variance_reduction",
        plot_variance_reduction_comparison,
        S0=S0, K=K, r=r, sigma=sigma, T=T, n_sims=n_sims, seed=42,
    )
    track_plot(
        "american_vs_european",
        plot_american_vs_european,
        S0=S0, K=K, r=r, sigma=sigma, T=T, n_steps=50, n_sims=n_sims, seed=42,
    )

    # Close all figures to free memory
    import matplotlib.pyplot as plt
    plt.close("all")

    print(f"\n  [Time] All plots generated in {elapsed(t0)}")

    # ------------------------------------------------------------------
    # 8. Summary
    # ------------------------------------------------------------------
    banner("SUMMARY")
    total_elapsed = time.perf_counter() - total_t0

    print(f"""
  Market:  S₀=${S0}, K=${K}, r={r:.1%}, σ={sigma:.1%}, T={T}y
  ─────────────────────────────────────────────────────

  European Call  (BS)  = {fmt_price(bs_call)}
  European Call  (MC)  = {fmt_price(mc_call['price'])}
  European Put   (BS)  = {fmt_price(bs_put)}
  European Put   (MC)  = {fmt_price(mc_put['price'])}
  American Put   (LSM) = {fmt_price(am_put['price'])}
  Asian Call (arith)   = {fmt_price(asian_arith['price'])}
  Barrier Call (UO)    = {fmt_price(barrier_res['price'])}
  Lookback Call        = {fmt_price(lookback_res['price'])}

  Plots generated: {len(plot_list)}
  Total runtime:   {total_elapsed:.1f}s

  [OK] All plots saved to {OUTPUT_DIR}/
  [OK] Analysis complete!
""")


# ======================================================================
if __name__ == "__main__":
    main()
