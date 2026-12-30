---
myst:
  html_meta:
    description: >-
      Find Python signatures and examples for Black-Scholes and Bachelier option prices, forward Greeks and implied volatility, from a single strike to an option chain.
standalone-title: true
---

# Python API for option prices, Greeks and implied volatility

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-08-16](https://github.com/ArturSepp/VanillaOptionPricers/commit/ae0e184c55b30824bfc957ffd7eb7e3d0a9749d5)*

Implemented in [VanillaOptionPricers](https://github.com/ArturSepp/VanillaOptionPricers).
Software citation: [CITATION.cff](https://github.com/ArturSepp/VanillaOptionPricers/blob/main/CITATION.cff).

<a id="package-root-api"></a>

Price a European call under the Bachelier model using a forward and strike of 100,
a half-year maturity, a discount factor of 0.98 and annual absolute normal
volatility of 5 price units:

```python
from vanilla_option_pricers import compute_normal_price

price = compute_normal_price(
    forward=100.0, strike=100.0, ttm=0.5, vol=5.0, discfactor=0.98, optiontype="C",
)
print(f"{price:.6f}")
```

The call costs **1.382264** in forward price units.

## Function map

Choose a model and an input shape. The package exports 45 callable names. The
coin quotes and scalar Bachelier vega, gamma and theta require version 2.4.0
or its development source.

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

For one contract across forwards use the [BSM grid helpers](#bsm-array-and-chain-helpers).
Both models take time in years. BSM uses annualised lognormal volatility and
Bachelier uses annualised absolute volatility. See [pricing and Greeks](pricing_and_greeks.md)
for discounting and [array shapes](array_shapes_and_numba.md) for the container types.

## Look up a signature

```python
import inspect

from vanilla_option_pricers import compute_bsm_vanilla_price

print(inspect.signature(compute_bsm_vanilla_price))
```

The package supports Python 3.10 to 3.14. The signature is

```text
(forward: float, strike: float, ttm: float, vol: float, optiontype: str = 'C', discfactor: float = 1.0) -> float
```

For units, shapes, interpretation, and failure behaviour, start with
[pricing and Greeks](pricing_and_greeks.md) or [implied volatility](implied_volatility.md).

## BSM scalar pricing, Greeks, and digitals

```{eval-rst}
.. autofunction:: vanilla_option_pricers.compute_bsm_vanilla_price

.. autofunction:: vanilla_option_pricers.compute_bsm_vanilla_delta

.. autofunction:: vanilla_option_pricers.compute_bsm_vanilla_vega

.. autofunction:: vanilla_option_pricers.compute_bsm_vanilla_gamma

.. autofunction:: vanilla_option_pricers.compute_bsm_vanilla_theta

.. autofunction:: vanilla_option_pricers.compute_bsm_digital_price

.. autofunction:: vanilla_option_pricers.compute_bsm_digital_delta

.. autofunction:: vanilla_option_pricers.compute_bsm_strike_from_delta

```

## Inverse and premium-adjusted quotes

See the [coin quote and hedge example](inverse_options.md).

```{eval-rst}
.. autofunction:: vanilla_option_pricers.compute_bsm_inverse_price

.. autofunction:: vanilla_option_pricers.infer_bsm_implied_vol_from_inverse_price

.. autofunction:: vanilla_option_pricers.compute_bsm_premium_adjusted_delta

```

## BSM array and chain helpers

The five `numpy.vectorize` wrappers accept the corresponding scalar arguments.

- `compute_bsm_vanilla_price_vector(*args, **kwargs)` — `numpy.vectorize` price convenience.
- `compute_bsm_vanilla_delta_vector(*args, **kwargs)` — `numpy.vectorize` delta convenience.
- `compute_bsm_vanilla_vega_vector(*args, **kwargs)` — `numpy.vectorize` vega convenience.
- `compute_bsm_vanilla_gamma_vector(*args, **kwargs)` — `numpy.vectorize` gamma convenience.
- `compute_bsm_vanilla_theta_vector(*args, **kwargs)` — `numpy.vectorize` theta convenience.

```{eval-rst}
.. autofunction:: vanilla_option_pricers.compute_bsm_vanilla_slice_prices

.. autofunction:: vanilla_option_pricers.compute_bsm_vanilla_slice_deltas

.. autofunction:: vanilla_option_pricers.compute_bsm_slice_vegas

.. autofunction:: vanilla_option_pricers.compute_bsm_forward_grid_prices

.. autofunction:: vanilla_option_pricers.compute_bsm_vanilla_grid_deltas

.. autofunction:: vanilla_option_pricers.compute_bsm_vanilla_deltas_ttms

.. autofunction:: vanilla_option_pricers.compute_bsm_vegas_ttms

```

## BSM implied volatility

```{eval-rst}
.. autofunction:: vanilla_option_pricers.infer_bsm_implied_vol

.. autofunction:: vanilla_option_pricers.infer_bsm_ivols_from_model_slice_prices

.. autofunction:: vanilla_option_pricers.infer_bsm_ivols_from_slice_prices

.. autofunction:: vanilla_option_pricers.infer_bsm_ivols_from_model_chain_prices

```

## Bachelier pricing and Greeks

```{eval-rst}
.. autofunction:: vanilla_option_pricers.compute_normal_price

.. autofunction:: vanilla_option_pricers.compute_normal_delta

.. autofunction:: vanilla_option_pricers.compute_normal_delta_from_lognormal_vol

.. autofunction:: vanilla_option_pricers.compute_normal_delta_to_strike

.. autofunction:: vanilla_option_pricers.compute_normal_slice_prices

.. autofunction:: vanilla_option_pricers.compute_normal_slice_deltas

.. autofunction:: vanilla_option_pricers.compute_normal_slice_vegas

.. autofunction:: vanilla_option_pricers.compute_normal_deltas_ttms

.. autofunction:: vanilla_option_pricers.compute_normal_vegas_ttms

```

## One-option Bachelier vega, gamma and theta

```{eval-rst}
.. autofunction:: vanilla_option_pricers.compute_normal_vega

.. autofunction:: vanilla_option_pricers.compute_normal_gamma

.. autofunction:: vanilla_option_pricers.compute_normal_theta

```

## Bachelier implied volatility

```{eval-rst}
.. autofunction:: vanilla_option_pricers.infer_normal_implied_vol

.. autofunction:: vanilla_option_pricers.infer_normal_ivols_from_model_slice_prices

.. autofunction:: vanilla_option_pricers.infer_normal_ivols_from_slice_prices

.. autofunction:: vanilla_option_pricers.infer_normal_ivols_from_chain_prices

```

## Distribution helpers

```{eval-rst}
.. autofunction:: vanilla_option_pricers.ncdf

.. autofunction:: vanilla_option_pricers.npdf

```

The callable list is defined by the
[package root](https://github.com/ArturSepp/VanillaOptionPricers/blob/main/src/vanilla_option_pricers/__init__.py).
Unsupported option codes, unaligned bulk inputs, unbracketed prices, low-vega regimes, and Numba
container typing are described on the two task pages rather than repeated for every signature.
