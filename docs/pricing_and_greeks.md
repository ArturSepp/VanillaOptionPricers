---
myst:
  html_meta:
    description: >-
      Price Black-Scholes-Merton and Bachelier vanilla options and compute forward Greeks with
      vanilla-option-pricers.
---

# Pricing and Greeks

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-08-16](https://github.com/ArturSepp/VanillaOptionPricers/commit/ae0e184c55b30824bfc957ffd7eb7e3d0a9749d5)*

Implemented in [VanillaOptionPricers](https://github.com/ArturSepp/VanillaOptionPricers).
Software citation: [CITATION.cff](https://github.com/ArturSepp/VanillaOptionPricers/blob/main/CITATION.cff).

Use this page when you already have a forward, discount factor, maturity, strike, volatility, and
option type. The package prices the supplied forward payoff; it does not build spots, forwards,
rates, dividends, discount curves, calendars, or settlement conventions.

## Inputs and conventions

| Input | Type and units | Contract |
|---|---|---|
| `forward` | `float`, price units | Caller-supplied forward (F). BSM requires a positive forward; Bachelier also supports zero and negative forwards. |
| `strike` | `float`, same units as `forward` | Strike (K). BSM requires a positive strike. |
| `ttm` | `float`, years | Time to maturity (T). Documented examples use positive values. |
| `vol` for BSM | `float`, annualised decimal | Lognormal volatility; `0.20` means 20%. |
| `vol` for Bachelier | positive `float`, annualised price/rate units | Absolute normal volatility; the period standard deviation is $\sigma_N\sqrt{T}$. |
| `discfactor` | `float`, default `1.0` | Discount factor (D), conventionally $\exp(-rT)$. |
| `optiontype` | `str` | Use `"C"` or `"P"` for vanilla options. See [coin quotes](inverse_options.md) for `"IC"` and `"IP"`. |
| `discount_rate` | `float`, default `0.0` | Annual continuously compounded rate $r$ for BSM and normal theta. |

Black-Scholes-Merton uses $D(FN(d_1)-KN(d_2))$ for a call and the corresponding put expression.
Bachelier uses annualised absolute normal volatility. Both models satisfy
$C-P=D(F-K)$ for consistent inputs.

## First pricing and Greek result

This example constructs a zero-dividend forward and discount factor outside the package, then
uses only package-root functions.

```python
import numpy as np

from vanilla_option_pricers import (
    compute_bsm_vanilla_delta,
    compute_bsm_vanilla_gamma,
    compute_bsm_vanilla_price,
    compute_bsm_vanilla_slice_prices,
    compute_bsm_vanilla_theta,
    compute_bsm_vanilla_vega,
    compute_normal_price,
)

spot = 100.0
rate = 0.04
ttm = 0.50
forward = spot * np.exp(rate * ttm)
discfactor = np.exp(-rate * ttm)
strike = 105.0
vol = 0.20

terms = dict(forward=forward, strike=strike, ttm=ttm)
call = compute_bsm_vanilla_price(vol=vol, optiontype="C", discfactor=discfactor, **terms)
put = compute_bsm_vanilla_price(vol=vol, optiontype="P", discfactor=discfactor, **terms)
delta_f = compute_bsm_vanilla_delta(vol=vol, optiontype="C", discfactor=discfactor, **terms)
vega = compute_bsm_vanilla_vega(vol=vol, discfactor=discfactor, **terms)
gamma_f = compute_bsm_vanilla_gamma(vol=vol, **terms)
theta = compute_bsm_vanilla_theta(
    vol=vol, optiontype="C", discfactor=discfactor, discount_rate=rate, **terms
)
normal_call = compute_normal_price(vol=20.0, discfactor=discfactor, optiontype="C", **terms)

strikes = np.array([95.0, 100.0, 105.0])
vols = np.array([0.18, 0.20, 0.22])
optiontypes = np.array(["P", "C", "C"])
slice_prices = compute_bsm_vanilla_slice_prices(
    ttm=ttm, forward=forward, strikes=strikes, vols=vols, optiontypes=optiontypes,
    discfactor=discfactor
)

print(f"forward={forward:.4f} discount={discfactor:.6f}")
print(f"call={call:.4f} put={put:.4f} delta_F={delta_f:.6f}")
print(f"vega={vega:.4f} gamma_F={gamma_f:.8f} theta={theta:.4f}")
print(f"normal_call={normal_call:.4f}")
print("slice=" + np.array2string(slice_prices, precision=4))
```

Expected output:

```text
forward=102.0201 discount=0.980199
call=4.3770 put=7.2979 delta_F=0.438295
vega=27.9616 gamma_F=0.02740790 theta=-7.2058
normal_call=4.1921
slice=[2.2069 6.6271 4.9371]
```

`delta_F` is the derivative of the discounted price with respect to the supplied forward. If the
caller uses $F=S\exp((r-q)T)$, the corresponding spot derivative is
`delta_F * exp((r - q) * ttm)`. `compute_bsm_vanilla_gamma` is an undiscounted forward gamma, so
the second derivative of the discounted price is `discfactor * gamma_F`.

Both scalar vegas accept `discfactor`, with default `1.0`. Both scalar forward
gammas are undiscounted. BSM
`compute_bsm_slice_vegas` and `compute_bsm_vegas_ttms`, and normal
`compute_normal_slice_vegas` and `compute_normal_vegas_ttms`, are undiscounted. Multiply their
results by the applicable discount factor when the required derivative is of the discounted
price. For both models, theta is the negative maturity derivative at fixed spot.
The example uses the consistent zero-dividend forward and supplies `rate` explicitly.

## Choose the execution shape

| Shape | Functions | Input contract |
|---|---|---|
| Scalar | `compute_bsm_vanilla_price`, scalar BSM Greeks and digitals; `compute_normal_price`, `compute_normal_delta`, `compute_normal_vega`, `compute_normal_gamma`, `compute_normal_theta` | Scalar values; Numba-compiled. |
| Convenience vector | Five BSM `*_vector` names | `numpy.vectorize` wrappers around scalar functions. They are convenience dispatchers, not compiled array kernels or a performance guarantee. |
| Expiry slice | BSM and normal `*_slice_*` names | One expiry and forward; aligned strike, volatility, and option-code arrays. Use arrays of equal length. |
| Forward grid | `compute_bsm_forward_grid_prices`, `compute_bsm_vanilla_grid_deltas` | One strike/vol/type evaluated across a forward array. |
| Expiry chain | BSM and normal `*_ttms` names | `ttms` and `forwards` aligned by expiry, with one `numba.typed.List` array per expiry. |

Arbitrary broadcasting is not part of the package contract. Prefer the named scalar, aligned
slice, grid, or chain helper that matches the data layout.

<a id="failure-behavior-and-independent-checks"></a>

## Failure behaviour and independent checks

- The vanilla prices and deltas raise `NotImplementedError("optiontype")` for unknown
  codes. At positive maturity and volatility, the BSM vanilla delta is zero for
  `IC` and `IP`. At the intrinsic limit it follows the corresponding call or put.
  Normal scalar and slice deltas return NaN for both inverse codes.
- BSM prices use intrinsic value for `ttm <= 0`, `vol <= 0` or NaN volatility.
  Bachelier prices return discounted intrinsic for non-positive maturity or
  volatility. A missing normal volatility at positive maturity gives NaN.
- The [aligned loops](array_shapes_and_numba.md#shape-contract) raise `ValueError`
  for mismatched lengths. Prices, deltas and implied volatilities use `float64`
  output arrays. Numba can reuse compiled signatures from disk.

Check put-call parity with the forward and discount factor above. For a numerical
theta check, vary maturity and recompute both the forward and discount factor
at fixed spot. For a gamma check, perturb the forward at fixed maturity and
compare the second difference with the discounted gamma.

See the [complete API inventory](api.md),
[BSM source](https://github.com/ArturSepp/VanillaOptionPricers/blob/main/src/vanilla_option_pricers/black_scholes.py),
and [Bachelier source](https://github.com/ArturSepp/VanillaOptionPricers/blob/main/src/vanilla_option_pricers/bachelier.py).
