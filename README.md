# vanilla-option-pricers

**Numba-vectorised Black-Scholes-Merton and Bachelier prices, Greeks, and implied-volatility fits over NumPy arrays for quantitative research pipelines**

You supply forwards, discount factors, maturities and market conventions.

**Install:** `pip install vanilla-option-pricers` · **Import:** `vanilla_option_pricers` · **Status:** Beta

[![PyPI](https://img.shields.io/pypi/v/vanilla-option-pricers?style=flat-square)](https://pypi.org/project/vanilla-option-pricers/)
[![Python](https://img.shields.io/pypi/pyversions/vanilla-option-pricers?style=flat-square)](https://pypi.org/project/vanilla-option-pricers/)
[![CI](https://github.com/ArturSepp/VanillaOptionPricers/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ArturSepp/VanillaOptionPricers/actions/workflows/ci.yml)
[![Docs](https://readthedocs.org/projects/vanillaoptionpricers/badge/?version=latest)](https://vanillaoptionpricers.readthedocs.io/en/latest/)
[![License](https://img.shields.io/github/license/ArturSepp/VanillaOptionPricers.svg?style=flat-square)](LICENSE.txt)
[![Downloads](https://static.pepy.tech/badge/vanilla-option-pricers)](https://pepy.tech/project/vanilla-option-pricers)
[![Monthly](https://static.pepy.tech/badge/vanilla-option-pricers/month)](https://pepy.tech/project/vanilla-option-pricers)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ArturSepp/VanillaOptionPricers/blob/main/notebooks/offline_quickstart_colab.ipynb)

**Documentation:** [vanillaoptionpricers.readthedocs.io](https://vanillaoptionpricers.readthedocs.io/en/latest/) ·
[package-root API](docs/api.md) · [Bachelier convention](docs/bachelier_convention.md) ·
[package comparison](docs/package_comparison.md)

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2024-06-08](https://github.com/ArturSepp/VanillaOptionPricers/commit/31caec51af9d4ef61d4f40b5b0d88303c49d950d)*

Implemented in [VanillaOptionPricers](https://github.com/ArturSepp/VanillaOptionPricers).
Software citation: [CITATION.cff](https://github.com/ArturSepp/VanillaOptionPricers/blob/main/CITATION.cff).

[Publications and BibTeX](https://artursepp.github.io/ArturSepp/publications/?utm_source=github&utm_medium=readme&utm_campaign=VanillaOptionPricers&utm_content=publications) · [Research, talks and slides](https://artursepp.com/research/?utm_source=github&utm_medium=readme&utm_campaign=VanillaOptionPricers&utm_content=research)

---

## Why vanilla-option-pricers

Use the same forward and discount factor to compare Black-Scholes-Merton (BSM) and
Bachelier prices. Start with one strike, then move to an expiry slice or an option chain.

### Key differentiators

- **Call from compiled code.** The price, Greek and scalar IV kernels are Numba dispatchers
  callable from [your own `@njit` function](docs/array_shapes_and_numba.md#calling-from-your-own-numba-function).
  The two chain IV solvers are Python wrappers around dispatchers and remain callable from
  compiled code. Use the strike conversions and five `*_vector` wrappers from Python.
- **Volatility units.** BSM uses annualised lognormal volatility. The
  [Bachelier model](docs/bachelier_convention.md) uses annualised absolute volatility
  in the units of the forward and strike, including for negative forwards.
- **Implied volatility.** Invert a single price, a slice of prices or a chain with
  different strike counts at each expiry.
- **Inverse and premium-adjusted quotes.** Use `compute_bsm_inverse_price`,
  `infer_bsm_implied_vol_from_inverse_price` and `compute_bsm_premium_adjusted_delta`
  for [coin premiums and hedges](docs/inverse_options.md) in the forward numeraire.
- **Runtime dependencies.** The package requires only NumPy and Numba.

### When to use it — and when not

Use `vanilla-option-pricers` for forward-based vanilla prices, Greeks, and implied-volatility
fits inside option-chain processing, volatility-surface preprocessing, simulation
post-processing, calibration objectives, and numerical experiments or teaching examples built
around explicit model inputs.

It is deliberately not a derivatives framework: it does not construct spots, forwards, discount
curves, calendars, or settlement conventions, and it does not price American, exotic, or
stochastic-volatility models. For pricing and calibration under stochastic volatility, use
[`stochvolmodels`](https://github.com/ArturSepp/StochVolModels); for portfolio-level analytics
and reporting, use [`qis`](https://github.com/ArturSepp/QuantInvestStrats).

## Installation

```bash
pip install vanilla-option-pricers
```

Upgrade using

```bash
pip install --upgrade vanilla-option-pricers
```

Core dependencies:
- `python >= 3.10`
- `numba >= 0.60.0`
- `numpy >= 2.0`

The two runtime dependencies are NumPy and Numba. There is no dependency on any higher-level
analytics package.

## Table of contents

1. [Why vanilla-option-pricers](#why-vanilla-option-pricers)
2. [Installation](#installation)
3. [Statement of need](#statement-of-need)
4. [Overview](#overview)
5. [Five-minute quickstart](#five-minute-quickstart)
6. [Examples](#examples)
7. [Testing](#testing)
8. [Changelog](#changelog)
9. [Feedback & contributing](#feedback-contributing)
10. [Citation](#citation)
11. [Ecosystem](#ecosystem)
12. [License](#license)
13. [Disclaimer](#disclaimer)

## Statement of need

Option-chain analysis and volatility calibration both require forward prices, Greeks
and a consistent way to recover volatility from a quote. `option-chain-analytics`
and `stochvolmodels` use this package for those calculations. For options quoted
in the underlying coin, the price and hedge depend on the choice of numeraire.

| Paper | Implemented analytics | Where |
|---|---|---|
| Lucic, V. and Sepp, A. (2024), [*Valuation and Hedging of Cryptocurrency Inverse Options*](https://www.tandfonline.com/doi/full/10.1080/14697688.2024.2364804), Quantitative Finance 24(7), 851–869 | `compute_bsm_inverse_price`, `infer_bsm_implied_vol_from_inverse_price` and `compute_bsm_premium_adjusted_delta` | [inverse options](docs/inverse_options.md) |

## Overview

The [API reference](docs/api.md) covers 45 functions. Compiled signatures are
[cached on disk](docs/array_shapes_and_numba.md#first-call-compilation). A new
signature can still require compilation.

**Accuracy.** The [numerical tests](src/vanilla_option_pricers/tests/test_numerical_stability.py)
check 194 cases against references computed at 110 decimal digits. The price tolerance is
3e-13 relative. Implied volatility tolerances are 5e-12 relative and 2e-13 absolute.
See [conditioning and numerical limits](docs/numerical_accuracy_and_performance.md).

**Timing.** On 30 December 2026, [`bsm_speed.py`](examples/performance/bsm_speed.py)
measured **3,535,351 option prices per second** for a warm BSM slice of 61 calls,
or 17.254 microseconds per slice (median of five repeats of 1,000 slices).
This run used an Intel Core Ultra 7 155U, Windows-11-10.0.26300-SP0, Python 3.12.7,
NumPy 2.5.2 and Numba 0.67.0.

### Function map

| Task | BSM, one option | BSM, strikes at one expiry | BSM, list of expiries | Bachelier, one option | Bachelier, strikes at one expiry | Bachelier, list of expiries |
|---|---|---|---|---|---|---|
| Price | `compute_bsm_vanilla_price` | `compute_bsm_vanilla_slice_prices` | none | `compute_normal_price` | `compute_normal_slice_prices` | none |
| Delta | `compute_bsm_vanilla_delta` | `compute_bsm_vanilla_slice_deltas` | `compute_bsm_vanilla_deltas_ttms` | `compute_normal_delta` | `compute_normal_slice_deltas` | `compute_normal_deltas_ttms` |
| Vega | `compute_bsm_vanilla_vega` | `compute_bsm_slice_vegas` | `compute_bsm_vegas_ttms` | `compute_normal_vega` | `compute_normal_slice_vegas` | `compute_normal_vegas_ttms` |
| Gamma | `compute_bsm_vanilla_gamma` | none | none | `compute_normal_gamma` | none | none |
| Theta | `compute_bsm_vanilla_theta` | none | none | `compute_normal_theta` | none | none |
| Implied volatility | `infer_bsm_implied_vol` | `infer_bsm_ivols_from_slice_prices`, `infer_bsm_ivols_from_model_slice_prices` | `infer_bsm_ivols_from_model_chain_prices` | `infer_normal_implied_vol` | `infer_normal_ivols_from_slice_prices`, `infer_normal_ivols_from_model_slice_prices` | `infer_normal_ivols_from_chain_prices` |
| Strike from delta | `compute_bsm_strike_from_delta` | none | none | `compute_normal_delta_to_strike` | none | none |
| Coin price | `compute_bsm_inverse_price` | none | none | none | none | none |
| IV from a coin price | `infer_bsm_implied_vol_from_inverse_price` | none | none | none | none | none |
| Premium-adjusted delta | `compute_bsm_premium_adjusted_delta` | none | none | none | none | none |

For one option across forwards use `compute_bsm_forward_grid_prices` and
`compute_bsm_vanilla_grid_deltas`. For cash digitals use `compute_bsm_digital_price`
and `compute_bsm_digital_delta`. The historical name `compute_normal_delta_from_lognormal_vol`
takes a price. The distribution helpers are `ncdf` and `npdf`.

For NumPy broadcasting, use `compute_bsm_vanilla_price_vector`,
`compute_bsm_vanilla_delta_vector`, `compute_bsm_vanilla_vega_vector`,
`compute_bsm_vanilla_gamma_vector` or `compute_bsm_vanilla_theta_vector`.

Use `C` and `P` for calls and puts. The `IC` and `IP` branches in vanilla pricers
use regular prices. The explicit coin functions and scalar Bachelier vega, gamma
and theta require version 2.4.0 or its development source.

### Analytics at a glance

| Area | What the package computes |
|---|---|
| Black-Scholes-Merton | Forward-based vanilla prices and Greeks from forward, strike, maturity, volatility, option type and discount factor (`compute_bsm_vanilla_price` and the aligned-array and chain helpers); see [pricing and Greeks](docs/pricing_and_greeks.md) |
| Bachelier | Absolute-normal prices, Greeks and forward-delta strike conversion (`compute_normal_price`, `compute_normal_slice_prices`) in annualised absolute normal volatility, the same units as the forward and strike, including negative forwards; see the [Bachelier convention](docs/bachelier_convention.md) |
| Implied volatility | Scalar, slice and chain inversion of caller-supplied prices (`infer_bsm_implied_vol`, `infer_normal_implied_vol`); see [implied volatility](docs/implied_volatility.md) |
| Bachelier Greeks | `compute_normal_vega` and `compute_normal_theta` accept a discount factor. `compute_normal_gamma` gives undiscounted forward gamma. |
| Inverse and premium-adjusted quotes | `compute_bsm_inverse_price` quotes a premium in coin, `infer_bsm_implied_vol_from_inverse_price` recovers volatility and `compute_bsm_premium_adjusted_delta` gives the net hedge. |
| Execution tiers | Scalar Numba kernels, compiled slice/grid/chain loops, and five `numpy.vectorize` wrappers |

## Five-minute quickstart

Price a half-year BSM slice, recover its annualised volatilities and compute
undiscounted forward deltas. The middle strike is also priced individually.

```python
import numpy as np
import vanilla_option_pricers as vop

forward, discfactor, ttm = 100.0, 0.98, 0.5
strikes = np.array([90.0, 100.0, 110.0])
optiontypes = np.array(["P", "C", "C"])
vols = np.array([0.22, 0.20, 0.19])

prices = vop.compute_bsm_vanilla_slice_prices(ttm=ttm, forward=forward, strikes=strikes, vols=vols,
                                              optiontypes=optiontypes, discfactor=discfactor)
implied_vols = vop.infer_bsm_ivols_from_slice_prices(ttm=ttm, forward=forward, discfactor=discfactor,
                                                     strikes=strikes, optiontypes=optiontypes,
                                                     model_prices=prices)
deltas = vop.compute_bsm_vanilla_slice_deltas(ttm=ttm, forward=forward, strikes=strikes, vols=vols,
                                              optiontypes=optiontypes)
one_price = vop.compute_bsm_vanilla_price(forward=forward, strike=100.0, ttm=ttm, vol=0.20,
                                          optiontype="C", discfactor=discfactor)
print("prices:      ", np.round(prices, 4))
print("implied vols:", np.round(implied_vols, 6))
print("deltas:      ", np.round(deltas, 4))
print(f"one option:   {one_price:.4f}")
```

```text
prices:       [2.1435 5.5245 1.9393]
implied vols: [0.22 0.2  0.19]
deltas:       [-0.2251  0.5282  0.2604]
one option:   5.5245
```

Functions with `slice` in the name take arrays for one expiry. The other
pricing function in this example takes one option.

## Examples

### Highlighted examples

For arrays, chains, parity checks, and the Bachelier convention, clone the repository and use the
authoritative deterministic
[pricing and IV script](https://github.com/ArturSepp/VanillaOptionPricers/blob/main/examples/getting_started/pricing_and_iv.py).
It prices one aligned BSM slice, recovers the input implied volatilities, checks put-call parity,
demonstrates the absolute Bachelier volatility convention, and reports cold and warm execution
separately:

```bash
python examples/getting_started/pricing_and_iv.py
```

The [rendered quickstart](https://vanillaoptionpricers.readthedocs.io/en/stable/getting_started.html)
includes that source directly and explains its inputs and output. The script requires no market
data, network access, credentials, or optional dependencies.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ArturSepp/VanillaOptionPricers/blob/main/notebooks/offline_quickstart_colab.ipynb)

The Colab entry point installs the latest release from public PyPI, reports its exact version and
import path, and runs the same mechanically checked workflow with no saved notebook outputs.

### Runnable examples

Deterministic, offline-first examples live in [`examples/`](examples/) (see
[`examples/README.md`](examples/README.md)):

- [`getting_started/pricing_and_iv.py`](examples/getting_started/pricing_and_iv.py) — the
  shortest BSM/Bachelier first-success workflow.
- [`getting_started/normal_vol_workflow.py`](examples/getting_started/normal_vol_workflow.py) —
  absolute-normal units, price-to-IV recovery, forward-delta strike conversion, slice prices,
  deltas, vegas, and a negative-forward rate example.
- [`performance/bsm_speed.py`](examples/performance/bsm_speed.py) — how fast one ordinary
  Black-Scholes-Merton call chain is priced on the running machine.

## Testing

```bash
uv sync --locked --group test
uv run --no-sync pytest
uv run --locked --only-group lint ruff check src/vanilla_option_pricers/ examples/
```

The suite needs no market data, network access or optional dependencies. See
[`CONTRIBUTING.md`](CONTRIBUTING.md) for the development commands and numerical-change rules.

## Changelog

Release history is maintained in [CHANGELOG.md](CHANGELOG.md).

## Feedback & contributing <a name="feedback-contributing"></a>

- **Bug or unsupported edge case:** [open the bug-report form](https://github.com/ArturSepp/VanillaOptionPricers/issues/new?template=bug_report.yml)
  with the package/Python versions, platform, quote convention, inputs, expected result, and actual
  result.
- **Feature:** [open the feature-request form](https://github.com/ArturSepp/VanillaOptionPricers/issues/new?template=feature_request.yml)
  with the payoff, quote convention, or model edge case that is unsupported, your current
  workaround, and the smallest useful API.
- **Question or methodology:** search or open an [issue](https://github.com/ArturSepp/VanillaOptionPricers/issues)
  and name the function, quote convention, or model involved.
- **Contribution:** read [`CONTRIBUTING.md`](CONTRIBUTING.md), then browse
  [`good first issue`](https://github.com/ArturSepp/VanillaOptionPricers/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22good%20first%20issue%22)
  or [`help wanted`](https://github.com/ArturSepp/VanillaOptionPricers/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22help%20wanted%22)
  work.

## Citation

A machine-readable citation is available in [`CITATION.cff`](CITATION.cff).

If you use VanillaOptionPricers in your research, please cite it as:

```bibtex
@software{sepp2026vanillaoptionpricers,
  title={VanillaOptionPricers: Numba-vectorised Black-Scholes-Merton and Bachelier prices, Greeks, and implied-volatility fits over NumPy arrays},
  author={Sepp, Artur},
  year={2026},
  version={2.4.0},
  url={https://github.com/ArturSepp/VanillaOptionPricers},
  note={Python package for forward-based vanilla option pricing and implied-volatility fitting}
}
```

```bibtex
@article{lucicsepp2024,
  title={Valuation and hedging of cryptocurrency inverse options},
  author={Lucic, Vladimir and Sepp, Artur},
  journal={Quantitative Finance},
  volume={24},
  number={7},
  pages={851--869},
  year={2024},
  note={Preprint: https://ssrn.com/abstract=4606748},
  doi={10.1080/14697688.2024.2364804},
  url={https://www.tandfonline.com/doi/full/10.1080/14697688.2024.2364804}
}
```

## Ecosystem

This package is part of an open-source Python stack for quantitative finance. The
[ArturSepp profile](https://github.com/ArturSepp) is the canonical catalogue:

| Package | Purpose |
|---|---|
| [`qis`](https://github.com/ArturSepp/QuantInvestStrats) | Performance analytics, backtesting, and factsheet reporting |
| [`optimalportfolios`](https://github.com/ArturSepp/OptimalPortfolios) | Portfolio construction and rolling backtesting |
| [`factorlasso`](https://github.com/ArturSepp/factorlasso) | Sparse factor-model estimation |
| [`bbg-fetch`](https://github.com/ArturSepp/BloombergFetch) | Bloomberg data in pandas DataFrames |
| [`option-chain-analytics`](https://github.com/ArturSepp/OptionChainAnalytics) | Point-in-time option-chain data and queries |
| [`vanilla-option-pricers`](https://github.com/ArturSepp/VanillaOptionPricers) *(this package)* | Numba-vectorised BSM and Bachelier pricing |
| [`stochvolmodels`](https://github.com/ArturSepp/StochVolModels) | Stochastic-volatility pricing and calibration |
| [`vol-trading-strats`](https://github.com/ArturSepp/VolTradingStrats) | Option strategy backtests with delta hedging and P&L attribution |
| [`trendfollowing`](https://github.com/ArturSepp/TrendFollowingSystems) | Closed-form trend-following analytics |
| [`privateassets`](https://github.com/ArturSepp/privateassets) | Multi-factor PME for private assets |
| [`goal-based-allocation`](https://github.com/ArturSepp/GoalBasedAllocation) | Goal-based allocation under regime-switching jump-diffusions |

`vanilla-option-pricers` is standalone and depends only on NumPy and Numba. It supplies the
vanilla pricing layer used by `option-chain-analytics` and `stochvolmodels`; those packages own
point-in-time chain workflows and stochastic-volatility models respectively.

## License

MIT — see [LICENSE.txt](LICENSE.txt).

## Disclaimer

`vanilla-option-pricers` is distributed FREE & WITHOUT ANY WARRANTY under the MIT License. See
[LICENSE.txt](LICENSE.txt) in the release for details. Use the routes in
[Feedback & contributing](#feedback-contributing) for bugs, feature requests and
methodology questions.
