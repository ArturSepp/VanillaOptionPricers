---
myst:
  html_meta:
    description: >-
      Install vanilla-option-pricers from PyPI and run the offline first example: a
      Black-Scholes-Merton slice priced and inverted to implied volatility, a put-call parity
      check, and a Bachelier call in normal volatility.
---

# Installation and a first result

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-08-16](https://github.com/ArturSepp/VanillaOptionPricers/commit/ebf17a911688c0820c5082d66df3cd9131d554af)*

Implemented in [VanillaOptionPricers](https://github.com/ArturSepp/VanillaOptionPricers).
Software citation: [CITATION.cff](https://github.com/ArturSepp/VanillaOptionPricers/blob/main/CITATION.cff).

## Install

```console
python -m pip install vanilla-option-pricers
```

The runtime dependencies are NumPy and Numba. Start with a half-year
Black-Scholes-Merton (BSM) slice. Prices include the 0.98 discount factor.
The slice deltas are undiscounted forward deltas.

## Price and invert an expiry slice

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

Functions with `slice` in the name take arrays for one expiry. The last
pricing call takes one option. The three implied volatilities recover the
annualised lognormal inputs.

## Run the authoritative offline example

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ArturSepp/VanillaOptionPricers/blob/main/notebooks/offline_quickstart_colab.ipynb)

The repository's
[pricing and IV script](https://github.com/ArturSepp/VanillaOptionPricers/blob/main/examples/getting_started/pricing_and_iv.py)
uses deterministic inputs and runs offline. It needs only the installed package,
NumPy and Numba.

From a source checkout with the package installed, run:

```console
python examples/getting_started/pricing_and_iv.py
```

The wheel intentionally excludes repository examples. After installing from PyPI, download or
copy the linked script and run it from any directory.

For a zero-local-setup trial, the Colab notebook installs the latest released distribution from
the official PyPI index, prints its distribution version and import path, and runs the exact same
workflow below. The committed notebook contains no execution output.

```{literalinclude} ../examples/getting_started/pricing_and_iv.py
:language: python
:linenos:
```

The script prices one aligned BSM slice, recovers all four input volatilities, and checks the
same-strike call/put pair against forward put-call parity. It also prices and inverts one
Bachelier call with annualised absolute normal volatility in the same units as the
forward and strike.

Successful output reports package version and import path; input/output shapes; option codes and
prices; maximum IV and parity errors; one first-call duration; the mean of ten warm repeats;
and the Bachelier result. Timing values are machine-dependent and are not a benchmark. The
verified numerical errors are required to remain below the explicit thresholds in the script.

Start adaptation with the final `change_first` line: `forward`, `discfactor`, `ttm`, `strikes`,
`option_types`, and `model_convention`. Preserve the stated units and alignment contracts when
substituting market inputs.

## Next steps and boundaries

Use the package-root functions for stable user examples. Array helpers have distinct scalar,
aligned-array, grid, and per-expiry contracts; arbitrary broadcasting is not promised. The first
call can compile a signature or load it from the disk cache.

Continue with [pricing and Greeks](pricing_and_greeks.md),
[implied volatility](implied_volatility.md),
[Bachelier units](bachelier_convention.md), and
[array shapes and Numba](array_shapes_and_numba.md). Use the
[issue tracker](https://github.com/ArturSepp/VanillaOptionPricers/issues) for support.

<a id="release-boundary-and-reproducible-first-use"></a>

[Stable documentation](https://vanillaoptionpricers.readthedocs.io/en/stable/) describes
the release channel and [latest](https://vanillaoptionpricers.readthedocs.io/en/latest/)
follows development on main.
