---
myst:
  html_meta:
    description: >-
      Use annualised absolute Bachelier normal volatility correctly with
      vanilla-option-pricers.
---

# Bachelier normal-volatility convention

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-08-16](https://github.com/ArturSepp/VanillaOptionPricers/commit/3ca1ad578ae13f4452a50e905429ae9f48082154)*

Implemented in [VanillaOptionPricers](https://github.com/ArturSepp/VanillaOptionPricers).
Software citation: [CITATION.cff](https://github.com/ArturSepp/VanillaOptionPricers/blob/main/CITATION.cff).

Use this page before passing a normal volatility to `compute_normal_price` or an
`infer_normal_*` function.

```{important}
`vol` is annualised **absolute normal volatility**. It has the same units as `forward`
and `strike`; it is not a dimensionless lognormal or relative-normal volatility.
```

The package defines

$$
sdev = vol\sqrt{T},
$$

where `vol` is the annualised absolute normal volatility in price units per square-root
year and `sdev` is the standard deviation over the option's maturity.

## Convert an external quote

| Starting quote | Package input |
|---|---|
| Absolute normal volatility $\sigma_N$ | `vol = sigma_n` |
| Maturity standard deviation `sdev` | `vol = sdev / sqrt(ttm)` |
| Relative normal volatility $\sigma_N/F$ | `vol = relative_vol * forward` |

The package does not infer units or inspect vendor metadata. A quote of `150` basis points
on a rate expressed as `0.04` is `vol=0.015`; a normal volatility of `5.0` on an equity
forward is `vol=5.0`.

## Executed reference checks

```python
from vanilla_option_pricers import (
    compute_normal_delta,
    compute_normal_price,
    infer_normal_implied_vol,
)

forward = 100.0
strike = 102.0
ttm = 0.50
discfactor = 0.98
vol = 5.0

terms = dict(strike=strike, ttm=ttm, vol=vol, discfactor=discfactor)
call = compute_normal_price(forward=forward, optiontype="C", **terms)
put = compute_normal_price(forward=forward, optiontype="P", **terms)
delta = compute_normal_delta(forward=forward, optiontype="C", **terms)

h = 1e-4
price_up = compute_normal_price(forward=forward + h, optiontype="C", **terms)
price_down = compute_normal_price(forward=forward - h, optiontype="C", **terms)
delta_fd = (price_up - price_down) / (2.0 * h)

implied = infer_normal_implied_vol(
    forward=forward, ttm=ttm, strike=strike, given_price=call, discfactor=discfactor, optiontype="C"
)

print(f"absolute_normal_vol={vol:.4f}")
print(
    f"call={call:.8f} put={put:.8f} "
    f"parity_ok={abs(call - put - discfactor * (forward - strike)) < 1e-12}"
)
print(f"delta={delta:.8f} finite_difference={delta_fd:.8f}")
print(f"implied_absolute={implied:.10f} iv_ok={abs(implied - vol) < 1e-8}")
```

The independent checks are put-call parity, a central delta difference with absolute
normal volatility held fixed, and a price-to-IV round trip. The normal IV solver's
default absolute-volatility bracket is `[1e-8, 1e4]`; use narrower market-specific bounds
when appropriate.

## Domain and failure boundaries

- `compute_normal_price` returns discounted intrinsic value for `ttm <= 0` or
  `vol <= 0`. At positive maturity a NaN volatility gives NaN.
- `compute_normal_vega`, `compute_normal_gamma` and `compute_normal_theta` return
  zero for non-positive maturity or volatility. Vega and theta accept a discount
  factor. Forward gamma and slice vegas are undiscounted.
- Use positive maturity and volatility for `compute_normal_delta`.
- Zero and negative forwards are supported because the volatility scale does not depend
  on the forward.
- Prices, strikes, forwards, and `vol` must share one price unit. Scaling only one of them
  changes the problem.
- The package returns absolute normal implied volatility in the same units.
- `IC`/`IP` do not add inverse settlement conversion. See the
  [inverse-option workflow](inverse_options.md).

See the [pricing guide](pricing_and_greeks.md), [implied-volatility guide](implied_volatility.md),
[API inventory](api.md), and
[Bachelier source](https://github.com/ArturSepp/VanillaOptionPricers/blob/main/src/vanilla_option_pricers/bachelier.py).
