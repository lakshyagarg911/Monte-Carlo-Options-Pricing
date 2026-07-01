# Monte Carlo Options Pricing

A comprehensive Python implementation of **Monte Carlo simulation** for pricing financial options. This project covers European, American, and exotic options with variance reduction techniques, Greeks computation, and convergence analysis.

## Features

### Option Pricing Models
| Model | Method | Description |
|---|---|---|
| **European** | Monte Carlo + Black-Scholes | Call & put options with analytical benchmark |
| **American** | Longstaff-Schwartz (LSM) | Least Squares Monte Carlo for early exercise |
| **Asian** | Arithmetic & Geometric Average | Path-dependent options on average price |
| **Barrier** | Up/Down, In/Out | Knock-in and knock-out barrier options |
| **Lookback** | Floating Strike | Options on path extrema |

### Greeks (Finite-Difference)
- **Delta** (Δ) — Price sensitivity to underlying
- **Gamma** (Γ) — Rate of change of Delta
- **Vega** (ν) — Sensitivity to volatility
- **Theta** (Θ) — Time decay
- **Rho** (ρ) — Sensitivity to interest rate

### Variance Reduction
- **Antithetic Variates** — Mirror random draws to reduce variance
- **Control Variates** — Use geometric Asian (closed-form) to correct arithmetic Asian estimates
- **Convergence Analysis** — Track price convergence with confidence intervals

## Mathematical Background

### Geometric Brownian Motion (Risk-Neutral)

Stock prices are simulated under the risk-neutral measure:

$$S(t + \Delta t) = S(t) \cdot \exp\left[\left(r - \frac{\sigma^2}{2}\right)\Delta t + \sigma\sqrt{\Delta t}\,Z\right], \quad Z \sim \mathcal{N}(0,1)$$

### Black-Scholes Formula (Benchmark)

$$C = S_0 \, N(d_1) - K \, e^{-rT} \, N(d_2)$$

$$d_1 = \frac{\ln(S_0/K) + (r + \sigma^2/2)T}{\sigma\sqrt{T}}, \qquad d_2 = d_1 - \sigma\sqrt{T}$$

### Longstaff-Schwartz Algorithm (American Options)

At each exercise date (working backwards from maturity):

1. Identify in-the-money paths
2. Regress discounted continuation value on polynomial basis of current stock price
3. Exercise if intrinsic value > estimated continuation value
4. Discount optimal cashflows to present

### Control Variate for Asian Options

$$\hat{C}_{\text{CV}} = \hat{C}_{\text{arith}} - \hat{\beta}\left(\hat{C}_{\text{geom, MC}} - C_{\text{geom, exact}}\right)$$

where the geometric Asian has a closed-form solution (Kemna-Vorst), providing an ideal control.

## Project Structure

```
Monte-Carlo-Stock-Options/
├── monte_carlo_engine.py    # GBM simulation engine
├── option_pricing.py        # All option pricing models
├── greeks.py                # Finite-difference Greeks computation
├── variance_reduction.py    # Antithetic, control variates, convergence
├── visualizations.py        # Matplotlib plotting functions
├── main.py                  # Demo runner — generates all results
├── requirements.txt         # Python dependencies
├── LICENSE                  # MIT License
└── README.md                # This file
```

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/Monte-Carlo-Stock-Options.git
cd Monte-Carlo-Stock-Options

# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate    # Linux/Mac
venv\Scripts\activate       # Windows

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Run the Full Demo

```bash
python main.py
```

This will:
1. Price European calls & puts (MC vs Black-Scholes comparison)
2. Price American puts using Longstaff-Schwartz
3. Price exotic options (Asian, Barrier, Lookback)
4. Compute all Greeks via finite-difference
5. Demonstrate variance reduction techniques
6. Run convergence analysis
7. Generate all plots → saved to `output/`

### Use as a Library

```python
from option_pricing import black_scholes, monte_carlo_european, monte_carlo_american_lsm
from greeks import compute_all_greeks

# Market parameters
S0, K, r, sigma, T = 100, 100, 0.05, 0.20, 1.0

# Black-Scholes benchmark
bs_price = black_scholes(S0, K, r, sigma, T, option_type='call')
print(f"Black-Scholes Call: ${bs_price:.4f}")

# Monte Carlo European
mc_result = monte_carlo_european(S0, K, r, sigma, T, n_sims=100000)
print(f"MC Call: ${mc_result['price']:.4f} ± {mc_result['std_error']:.4f}")

# American put (Longstaff-Schwartz)
am_result = monte_carlo_american_lsm(S0, K, r, sigma, T, option_type='put')
print(f"American Put: ${am_result['price']:.4f}")

# Greeks
greeks = compute_all_greeks(S0, K, r, sigma, T, option_type='call')
print(f"Delta: {greeks['delta']:.4f}, Gamma: {greeks['gamma']:.4f}")
```

## Sample Output

```
╔══════════════════════════════════════════════════════════════════════╗
║                  Monte Carlo Options Pricing Engine                  ║
║                Comprehensive Analysis & Visualization                ║
╚══════════════════════════════════════════════════════════════════════╝

--- Market Parameters --------------------------------------------------
  Spot (S₀)    = $100.00
  Strike (K)   = $100.00
  Risk-free (r)= 5.00%
  Volatility   = 20.00%
  Maturity (T) = 1.0 year(s)
  Simulations  = 100,000

========================================================================
  1. EUROPEAN OPTION PRICING
========================================================================

--- Call Option --------------------------------------------------------
  Method                  Price     Std Error                    95% CI
  ────────────────── ──────────    ──────────    ──────────────────────
  Black-Scholes      $   10.4506             —                         —
  Monte Carlo        $   10.4205      0.046770    [10.3289, 10.5122]
  Difference: -0.0300

--- Put Option ---------------------------------------------------------
  Method                  Price     Std Error                    95% CI
  ────────────────── ──────────    ──────────    ──────────────────────
  Black-Scholes      $    5.5735             —                         —
  Monte Carlo        $    5.6122      0.027520    [5.5583, 5.6661]
  Difference: +0.0387

========================================================================
  2. AMERICAN OPTION PRICING (Longstaff-Schwartz)
========================================================================

--- American Put vs European Put ---------------------------------------
  Metric                              Value
  ──────────────────────────── ────────────
  American Put (LSM)           $    6.0465
  European Put (MC)            $    5.6122
  European Put (BS)            $    5.5735
  Early-exercise premium       $    0.4343
  Premium (% of European)            7.74%

========================================================================
  4. OPTION GREEKS (Finite-Difference MC)
========================================================================

  Greek           MC Call      BS Call       MC Put
  ────────── ──────────── ──────────── ────────────
  Price           10.4205      10.4506       5.6122
  Delta            0.6346       0.6368      -0.3648
  Gamma            0.0186       0.0188       0.0186
  Vega            37.4718       0.3752      37.7296
  Theta           -6.4024      -0.0176      -1.6717
  Rho             53.0329       0.5323     -42.0901

========================================================================
  5. VARIANCE REDUCTION TECHNIQUES
========================================================================

--- European Call — Naive vs Antithetic --------------------------------
  Method                      Price    Std Error    Reduction
  ────────────────────── ──────────   ──────────   ──────────
  Naive MC               $   10.4205     0.046770     baseline
  Antithetic             $   10.4673     0.033077       29.3%

--- Asian Call — Control Variate ---------------------------------------
  Naive Asian MC         $    5.7703     0.025307     baseline
  Control Variate        $    6.1748     0.000706       97.2%
  Variance ratio (CV / naive): 1285.9873
```

## Key Financial Concepts

- **Risk-Neutral Pricing**: All simulations use the risk-neutral measure where the expected return equals the risk-free rate. This is the foundation of derivative pricing.
- **Monte Carlo Method**: The option price is the discounted expected payoff under the risk-neutral measure. We estimate this expectation by averaging over many simulated paths.
- **Early Exercise (American)**: American options allow exercise before maturity. The LSM algorithm determines the optimal exercise boundary via regression.
- **Variance Reduction**: Techniques to reduce the standard error of MC estimates without increasing the number of simulations.

## Dependencies

- **NumPy** ≥ 1.24 — Array operations and random number generation
- **SciPy** ≥ 1.10 — Normal distribution CDF for Black-Scholes
- **Matplotlib** ≥ 3.7 — Plotting and visualization

## References

1. Black, F. & Scholes, M. (1973). *The Pricing of Options and Corporate Liabilities*. Journal of Political Economy.
2. Longstaff, F.A. & Schwartz, E.S. (2001). *Valuing American Options by Simulation: A Simple Least-Squares Approach*. Review of Financial Studies.
3. Kemna, A.G.Z. & Vorst, A.C.F. (1990). *A Pricing Method for Options Based on Average Asset Values*. Journal of Banking & Finance.
4. Glasserman, P. (2003). *Monte Carlo Methods in Financial Engineering*. Springer.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
