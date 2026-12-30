---
myst:
  html_meta:
    description: >-
      Price European options, compute forward Greeks and recover implied volatility in Python. Start with a runnable Black-Scholes example and the Bachelier and NumPy APIs.
standalone-title: true
---

# Vanilla option pricing in Python with Black-Scholes and Bachelier

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-08-16](https://github.com/ArturSepp/VanillaOptionPricers/commit/ebf17a911688c0820c5082d66df3cd9131d554af)*

Implemented in [VanillaOptionPricers](https://github.com/ArturSepp/VanillaOptionPricers).
Software citation: [CITATION.cff](https://github.com/ArturSepp/VanillaOptionPricers/blob/main/CITATION.cff).

<a id="vanilla-option-pricers"></a>

Use `vanilla-option-pricers` to price European calls and puts from a forward
and discount factor, compute forward Greeks, or infer volatility from a price.
It implements Black-Scholes-Merton (BSM) and Bachelier for individual options,
strike arrays and multi-expiry chains.

Install with `python -m pip install vanilla-option-pricers`. This half-year call
has a forward and strike of 100, a discount factor of 0.98 and annual lognormal
volatility of 20%. Compute its price and discounted forward delta, then recover
the volatility from that price:

```python
import vanilla_option_pricers as vop

terms = dict(forward=100.0, strike=100.0, ttm=0.5, discfactor=0.98, optiontype="C")
price = vop.compute_bsm_vanilla_price(vol=0.20, **terms)
delta = vop.compute_bsm_vanilla_delta(vol=0.20, **terms)
iv = vop.infer_bsm_implied_vol(given_price=price, **terms)
print(f"price={price:.4f}  forward delta={delta:.4f}  implied volatility={iv:.2%}")
```

```text
price=5.5245  forward delta=0.5176  implied volatility=20.00%
```

Choose a model and input shape in the [function map](api.md#function-map),
browse the [Python API for prices, Greeks and implied volatility](api.md) or
[run the offline four-option quickstart](getting_started.md).

Continue with the task guide that matches your workflow:

- [Price options and compute Greeks](pricing_and_greeks.md)
- [Recover implied volatility](implied_volatility.md)

Use the convention and trust guides before adapting market data or measuring performance:

- [Convert Bachelier normal-volatility units](bachelier_convention.md)
- [Price inverse options and compute premium-adjusted deltas](inverse_options.md)
- [Choose array shapes and understand Numba behaviour](array_shapes_and_numba.md)
- [Interpret numerical accuracy and timing](numerical_accuracy_and_performance.md)
- [Compare package scope and choose a tool](package_comparison.md)

## Scope

The package covers:

- forward-based Black-Scholes-Merton and Bachelier vanilla pricing;
- selected Greeks;
- scalar, aligned-array, grid, and per-expiry execution paths; and
- implied-volatility fitting from caller-supplied option prices.

It does not construct spots, forwards, discount curves, calendars, or settlement conventions. It
does not price American, exotic, path-dependent, or stochastic-volatility models. Use the [explicit coin functions](inverse_options.md) for forward-numeraire
quotes and premium-adjusted hedges. The `IC` and `IP` labels alone leave vanilla prices in
regular units.

## Project resources

- [PyPI package](https://pypi.org/project/vanilla-option-pricers/)
- [Source repository](https://github.com/ArturSepp/VanillaOptionPricers)
- [Issue tracker](https://github.com/ArturSepp/VanillaOptionPricers/issues)
- [Changelog](https://github.com/ArturSepp/VanillaOptionPricers/blob/main/CHANGELOG.md)
- [Citation metadata](https://github.com/ArturSepp/VanillaOptionPricers/blob/main/CITATION.cff)

```{toctree}
:maxdepth: 2
:caption: Documentation

getting_started
pricing_and_greeks
implied_volatility
api
bachelier_convention
inverse_options
array_shapes_and_numba
numerical_accuracy_and_performance
package_comparison
```
