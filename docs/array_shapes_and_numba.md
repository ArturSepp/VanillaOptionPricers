---
myst:
  html_meta:
    description: >-
      Price multiple strikes at one expiry in Python. Compare NumPy broadcasting with compiled Numba slice, grid and chain functions and check the input shapes each needs.
standalone-title: true
---

# Vectorized option pricing in Python with NumPy and Numba

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-08-16](https://github.com/ArturSepp/VanillaOptionPricers/commit/3ca1ad578ae13f4452a50e905429ae9f48082154)*

Implemented in [VanillaOptionPricers](https://github.com/ArturSepp/VanillaOptionPricers).
Software citation: [CITATION.cff](https://github.com/ArturSepp/VanillaOptionPricers/blob/main/CITATION.cff).

<a id="array-shapes-and-numba-behavior"></a>

For several strikes at one expiry, pass one forward and maturity plus aligned
strike, volatility and option-type arrays to the Numba-compiled slice pricer.
Here the forward is 100, maturity is half a year, annual lognormal volatility is
20% and the discount factor is 1. The output prices follow the input strike order.

```python
import numpy as np
from vanilla_option_pricers import compute_bsm_vanilla_slice_prices

strikes = np.array([90.0, 100.0, 110.0])
prices = compute_bsm_vanilla_slice_prices(
    ttm=0.5, forward=100.0, strikes=strikes, vols=np.full(3, 0.20),
    optiontypes=np.array(["P", "C", "C"]), discfactor=1.0,
)
print(np.round(prices, 4))
```

```text
[1.7725 5.6372 2.2112]
```

Use the five BSM `*_vector` wrappers for NumPy broadcasting. They call a scalar
function element by element through `numpy.vectorize`. The slice, forward-grid
and chain helpers use compiled Numba code with the shapes listed below.

## Shape contract

| Path | Inputs | Output | Execution behaviour |
|---|---|---|---|
| Scalar | Python/NumPy scalars plus one Python option-code string | Scalar | Numba compiles a signature on first use. |
| Five BSM `*_vector` wrappers | NumPy-broadcastable scalar arguments | Broadcast array | `numpy.vectorize` calls the scalar dispatcher element by element. |
| Slice | One scalar maturity/forward plus aligned 1-D strike, vol, type, or price containers | One array aligned with the strikes | Numba-compiled loop or array expression. |
| Forward grid | One option contract plus a 1-D forward array | Array shaped like `forwards` | Numba-compiled loop. |
| Chain | Aligned `ttms`, `forwards`, and sometimes `discfactors`; one typed slice per expiry | `numba.typed.List` of arrays | Numba-compiled outer and inner loops. |

Price, delta and implied-volatility arrays use `float64`, including for integer
or `float32` strikes and forward grids. Use one-dimensional `float64` inputs to
preserve precision before the call.

The slice pricers, BSM delta slice, slice IV solvers and all chain loops check
lengths before iterating. Unequal lengths raise `ValueError`, including a mismatch
inside an expiry. The array expressions for normal slice delta and slice vegas
still require compatible shapes. Both chain IV solvers also accept Python lists
of per-expiry arrays and convert the outer lists for Numba.

## Executed shape example

```python
import numpy as np
from numba.typed import List

from vanilla_option_pricers import (
    compute_bsm_forward_grid_prices,
    compute_bsm_vanilla_deltas_ttms,
    compute_bsm_vanilla_price_vector,
)

forward_matrix = np.array([[95.0], [105.0]])
strike_matrix = np.array([[90.0, 100.0, 110.0]])
vector_prices = compute_bsm_vanilla_price_vector(
    forward=forward_matrix, strike=strike_matrix, ttm=0.5, vol=0.2, optiontype="C", discfactor=1.0
)

grid_prices = compute_bsm_forward_grid_prices(
    ttm=0.5, forwards=np.array([95.0, 100.0, 105.0]), strike=100.0, vol=0.2, optiontype="C"
)

ttms = np.array([0.25, 0.50])
forwards = np.array([100.0, 101.0])
strikes_ttms = List()
vols_ttms = List()
optiontypes_ttms = List()
for strike_slice, vol_slice, type_slice in (
    (np.array([95.0, 105.0]), np.array([0.2, 0.2]), np.array(["P", "C"])),
    (
        np.array([90.0, 100.0, 110.0]),
        np.array([0.2, 0.2, 0.2]),
        np.array(["P", "C", "C"]),
    ),
):
    strikes_ttms.append(strike_slice)
    vols_ttms.append(vol_slice)
    optiontypes_ttms.append(type_slice)

chain_deltas = compute_bsm_vanilla_deltas_ttms(
    ttms=ttms, forwards=forwards, strikes_ttms=strikes_ttms,
    vols_ttms=vols_ttms, optiontypes_ttms=optiontypes_ttms
)

print(
    f"vector_shape={vector_prices.shape} "
    f"grid_shape={grid_prices.shape}"
)
print("chain_shapes=" + str([np.asarray(x).shape for x in chain_deltas]))
print(
    f"dtypes={vector_prices.dtype},{grid_prices.dtype}"
)
```

Expected output:

```text
vector_shape=(2, 3) grid_shape=(3,)
chain_shapes=[(2,), (3,)]
dtypes=float64,float64
```

Only the five BSM `*_vector` wrappers use ordinary NumPy broadcasting in this example. A
`numpy.vectorize` wrapper is a convenience loop, not a compiled array kernel and not evidence of
a speed advantage. Slice, grid, and chain helpers have the explicit layouts in the table.

## Option-code containers

- Scalar kernels take a Python string such as `"C"` or `"P"`.
- Pricing slice helpers accept one option code per strike; fixed-width NumPy Unicode arrays work
  in the currently tested price paths.
- BSM and Bachelier IV loops accept fixed-width NumPy Unicode arrays or dynamic strings
  in a `numba.typed.List`. For multiple expiries, pass one option-code sequence per expiry
  in an outer typed list. See the [IV example](implied_volatility.md).
- Unknown option codes raise `NotImplementedError("optiontype")` in the vanilla
  price and delta kernels. See the [delta conventions](inverse_options.md#what-ic-and-ip-actually-change)
  for `IC` and `IP`.

## Calling from your own Numba function

Compile the loop around the pricer when a calibration objective evaluates many
strikes. This example sums squared errors in price units squared for three calls
with a common annualised volatility and a discount factor of one.

```python
import numpy as np
from numba import njit
import vanilla_option_pricers as vop

@njit
def squared_error(vol: float, forward: float, strikes: np.ndarray,
                  ttm: float, quotes: np.ndarray) -> float:
    """Sum squared call price errors at one expiry in years."""
    error = 0.0
    for i in range(strikes.size):
        price = vop.compute_bsm_vanilla_price(
            forward=forward, strike=strikes[i], ttm=ttm, vol=vol, optiontype="C", discfactor=1.0
        )
        error += (price - quotes[i]) ** 2
    return error

value = squared_error(vol=0.2, forward=100.0, strikes=np.array([90.0, 100.0, 110.0]),
                      ttm=0.5, quotes=np.array([11.8, 5.6, 2.2]))
print(f"{value:.10f}")
```

```text
0.0022690989
```

The scalar pricing, Greek and IV kernels are Numba dispatchers. Call
`compute_bsm_strike_from_delta`, `compute_normal_delta_to_strike` and the five
BSM `*_vector` conveniences from Python. They are ordinary Python functions or
NumPy wrappers. The public chain IV functions `infer_bsm_ivols_from_model_chain_prices`
and `infer_normal_ivols_from_chain_prices` are also Python wrappers. Both remain
callable inside your own `@njit` function with typed containers. The distribution
function `ncdf` is a Numba vectorised ufunc.

## First-call compilation

Numba caches compiled signatures on disk, usually under `__pycache__` next to the
source or in a user cache for a read-only installation. Set `NUMBA_CACHE_DIR`
before importing the package to choose a writable directory outside the source tree.
Changing an argument dtype or a container type can require a new signature.
A fresh process can load a matching cached signature. No kernel uses `fastmath`.

Numba may reuse a compiled caller after you edit a callee in a different file.
Clear this project's Numba cache after changing shared kernels, particularly
`_black.py`, `_black_special.py` or `utils.py`. Use a fresh cache to measure
compilation separately from [warm execution](numerical_accuracy_and_performance.md).

See the [pricing guide](pricing_and_greeks.md), [API inventory](api.md),
[BSM source](https://github.com/ArturSepp/VanillaOptionPricers/blob/main/src/vanilla_option_pricers/black_scholes.py),
and [Bachelier source](https://github.com/ArturSepp/VanillaOptionPricers/blob/main/src/vanilla_option_pricers/bachelier.py).
