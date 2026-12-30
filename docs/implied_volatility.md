---
myst:
  html_meta:
    description: >-
      Recover implied volatility from option prices in Python. Compare Black-Scholes percentage volatility with Bachelier absolute volatility and run scalar, slice and chain examples.
standalone-title: true
---

# Calculate Black-Scholes and Bachelier implied volatility in Python

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-08-16](https://github.com/ArturSepp/VanillaOptionPricers/commit/ae0e184c55b30824bfc957ffd7eb7e3d0a9749d5)*

Implemented in [VanillaOptionPricers](https://github.com/ArturSepp/VanillaOptionPricers).
Software citation: [CITATION.cff](https://github.com/ArturSepp/VanillaOptionPricers/blob/main/CITATION.cff).

<a id="implied-volatility"></a>

Use implied-volatility functions when an observed or model price, forward, discount factor,
maturity, strike, and option type are already expressed in one consistent convention. BSM returns
annualised lognormal volatility. Bachelier returns annualised absolute normal volatility in the
same units as the forward and strike.

For a call with a forward of 101.25, strike of 105, a quarter-year to expiry
and a discount factor of 0.99, generate one price under each model. Invert each
price under the same model and with the same contract terms:

```python
import vanilla_option_pricers as vop

terms = dict(forward=101.25, strike=105.0, ttm=0.25, discfactor=0.99, optiontype="C")
bsm_price = vop.compute_bsm_vanilla_price(vol=0.20, **terms)
bsm_iv = vop.infer_bsm_implied_vol(given_price=bsm_price, **terms)
normal_price = vop.compute_normal_price(vol=20.0, **terms)
normal_iv = vop.infer_normal_implied_vol(given_price=normal_price, **terms)
print(f"BSM price={bsm_price:.6f}, implied vol={bsm_iv:.2%}")
print(f"Bachelier price={normal_price:.6f}, absolute normal vol={normal_iv:.2f}")
```

```text
BSM price=2.481051, implied vol=20.00%
Bachelier price=2.367771, absolute normal vol=20.00
```

The BSM function returns `0.20`, an annualised lognormal volatility displayed as
20%. Bachelier returns `20.0` in forward-price units per square root of a year.
These are separate model prices and volatility inputs. See the
[Bachelier unit conventions](bachelier_convention.md) when converting a market quote.

## Scalar solver contract

The Black solver uses Peter Jaeckel's transformed rational initial guess followed by
Householder refinement, adapted from [Let's Be Rational](http://www.jaeckel.org/LetsBeRational.pdf),
reference revision 1520 (2024). It normally needs two corrections; exactly ATM prices use an
inverse-error-function formula. The Bachelier solver retains safeguarded Newton iteration with
bisection fallback. `tol` is an absolute volatility-step tolerance, not a price or relative-error
tolerance. `max_iters` limits refinements; an exhausted limit returns the last iterate and does
not certify convergence. The Black initial guess is independent of the caller's bounds, which
are applied to the resulting volatility. The Black solver and tail-pricing changes shipped in version 2.3.0.

| Argument | BSM default | Normal default | Meaning |
|---|---:|---:|---|
| `tol` | `1e-8` | `1e-8` | Absolute volatility-step convergence tolerance. |
| `vol_lower` | `0.01` | `1e-8` | Lower bracket endpoint. |
| `vol_upper` | `5.0` | `1e4` | Upper bracket endpoint. |
| `max_iters` | `100` | `100` | Maximum iterative corrections. |
| `is_bounds_to_nan` | `True` | `True` | Return `nan` for an unbracketed/non-positive target; when `False`, return the violated bracket bound. |

In-the-money prices are transformed to their out-of-the-money counterparts using
put-call parity for all four codes. Both solvers then evaluate the OTM formula directly.
Use [`infer_bsm_implied_vol_from_inverse_price`](inverse_options.md) when the premium
is in units of the underlying coin. No solver can recover time value already lost when an ITM input price was rounded.

<a id="scalar-slice-and-chain-example"></a>

## Slice and chain example

The example uses `numba.typed.List` strings. Fixed-width NumPy Unicode option-code arrays are
also supported by the compiled price and IV loops, including the `"IC"` and `"IP"` codes.

```python
import numpy as np
from numba.typed import List

from vanilla_option_pricers import (
    compute_bsm_vanilla_slice_prices,
    infer_bsm_ivols_from_model_chain_prices,
    infer_bsm_ivols_from_slice_prices,
)

forward, discfactor, ttm = 101.25, 0.99, 0.25
strikes = np.array([95.0, 101.25, 105.0])
vols = np.array([0.18, 0.20, 0.22])
price_types = np.array(["P", "C", "C"])
solve_types = List(["P", "C", "C"])
prices = compute_bsm_vanilla_slice_prices(
    ttm=ttm, forward=forward, strikes=strikes, vols=vols, optiontypes=price_types,
    discfactor=discfactor
)
slice_iv = infer_bsm_ivols_from_slice_prices(
    ttm=ttm, forward=forward, discfactor=discfactor, strikes=strikes,
    optiontypes=solve_types, model_prices=prices
)

ttms = np.array([0.25, 0.75])
forwards = np.array([101.25, 103.0])
discfactors = np.array([0.99, 0.97])
target_vols = [np.array([0.18, 0.22]), np.array([0.19, 0.24])]
strike_arrays = [np.array([95.0, 105.0]), np.array([90.0, 110.0])]
type_arrays = [np.array(["P", "C"]), np.array(["P", "C"])]

strikes_ttms = List()
optiontypes_ttms = List()
prices_ttms = List()
for T, F, D, K, sigma, optiontype in zip(
    ttms, forwards, discfactors, strike_arrays, target_vols, type_arrays
):
    strikes_ttms.append(K)
    optiontypes_ttms.append(List(optiontype.tolist()))
    prices_ttms.append(
        compute_bsm_vanilla_slice_prices(ttm=T, forward=F, strikes=K, vols=sigma,
                                         optiontypes=optiontype, discfactor=D)
    )

chain_iv = infer_bsm_ivols_from_model_chain_prices(
    ttms=ttms, forwards=forwards, discfactors=discfactors,
    strikes_ttms=strikes_ttms, optiontypes_ttms=optiontypes_ttms, model_prices_ttms=prices_ttms,
)

print("slice_iv=" + np.array2string(slice_iv, precision=8))
print("chain_iv=" + str([np.round(np.asarray(x), 8).tolist() for x in chain_iv]))
```

Expected output:

```text
slice_iv=[0.18 0.2  0.22]
chain_iv=[[0.18, 0.22], [0.19, 0.24]]
```

For these synthetic inputs the recovered scalar, slice and chain volatilities agree
with their respective inputs to within `1e-10` in each model's volatility units.
Low-vega options are more sensitive to rounding in the input prices.

## Choose the inversion workflow

| Workflow | BSM | Bachelier | Container/default behaviour |
|---|---|---|---|
| Scalar | `infer_bsm_implied_vol` | `infer_normal_implied_vol` | Exposes tolerance, bracket, iteration limit, and bound-to-`nan` policy. |
| Slice, configurable | `infer_bsm_ivols_from_model_slice_prices` | `infer_normal_ivols_from_model_slice_prices` | Aligned one-expiry inputs. BSM exposes bracket/iteration/bound controls; normal uses scalar defaults. |
| Slice, discfactor-first | `infer_bsm_ivols_from_slice_prices` | `infer_normal_ivols_from_slice_prices` | Aligned one-expiry convenience ordering; uses scalar defaults. |
| Chain | `infer_bsm_ivols_from_model_chain_prices` | `infer_normal_ivols_from_chain_prices` | One forward/discount factor per expiry and one typed container per expiry; uses scalar defaults. |

`ttms`, `forwards`, and `discfactors` must have matching expiry order. Each per-expiry strike,
option-code, and price container must be aligned. Both chain solvers return a typed list of
`float64` arrays. Unequal expiry counts or unequal lengths within an expiry raise
`ValueError`. The outer strike, code and price lists can also be Python lists of arrays.

## Failure behaviour and conditioning

- A `nan`, non-positive, or unbracketed scalar target returns `nan` when
  `is_bounds_to_nan=True`. With it disabled, the scalar solver returns `vol_lower` or `vol_upper`.
  An executed BSM target price of `1e6` returned `nan` by default. With `is_bounds_to_nan=False` it returned the upper
  bound `5.0`.
- `infer_bsm_ivols_from_model_slice_prices` maps `nan` and near-zero prices to `nan` (or the lower
  bound). The normal slice helpers delegate each element to the scalar normal solver.
- Deep in/out-of-the-money, very short-maturity, or nearly intrinsic prices have low vega. A small
  price error can then imply a large volatility error, and a tight `tol` does not create missing
  information.
- A too-narrow bracket is an input-policy failure, not evidence that the market has no implied
  volatility. Expand it deliberately and retain economically meaningful bounds.
- Invalid option codes or incompatible array/string container types fail in the underlying pricer
  or during Numba compilation. Validate them before bulk inversion.

See the [complete API inventory](api.md),
[BSM source](https://github.com/ArturSepp/VanillaOptionPricers/blob/main/src/vanilla_option_pricers/black_scholes.py),
and [Bachelier source](https://github.com/ArturSepp/VanillaOptionPricers/blob/main/src/vanilla_option_pricers/bachelier.py).
