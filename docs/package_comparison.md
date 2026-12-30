---
myst:
  html_meta:
    description: >-
      Compare vanilla-option-pricers, PyFENG, QuantLib-Python, vollib, py-vollib-vectorized
      and fast-vollib by pricing model, volatility units, array inputs and dependencies.
---

# Choosing a vanilla-option pricing package

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-08-16](https://github.com/ArturSepp/VanillaOptionPricers/commit/99e5366bace9f2729cf0d49ce99e71f2f6f4d020)*

Implemented in [VanillaOptionPricers](https://github.com/ArturSepp/VanillaOptionPricers).
Software citation: [CITATION.cff](https://github.com/ArturSepp/VanillaOptionPricers/blob/main/CITATION.cff).

For a strip of Bachelier options, check the volatility units first. In
`vanilla-option-pricers`, pass annualised absolute volatility. QuantLib's
`bachelierBlackFormula` takes the standard deviation to expiry. PyFENG offers
both Bachelier and Black-Scholes-Merton (BSM) pricing through model classes
that accept NumPy arrays. [Q3, P1]

The tables compare documented interfaces. “Not documented” means the cited sources
do not specify that capability. The keys refer to the [primary sources](#primary-sources).

## Release snapshot

Audited **2026-12-30**. The dates below are the first uploads of the listed releases
on PyPI, in UTC. The capability tables describe this repository at **2.4.0**.
Its inverse-quote functions, scalar Bachelier vega, gamma and theta, and on-disk
Numba cache require 2.4.0. The published version at the audit date was **2.3.0.post1**.

| PyPI | `vanilla-option-pricers` | PyFENG | QuantLib-Python | `vollib` | `py-vollib-vectorized` | `fast-vollib` |
|---|---|---|---|---|---|---|
| Version and date | 2.3.0.post1, 2026-12-21 [A1] | 0.5.0, 2026-05-26 [P2] | 1.44.1, 2026-12-17 [Q1] | 1.0.11, 2026-06-01 [V2] | 1.0.0, 2026-11-30 [PV3] | 0.2.51, 2026-12-11 [F3] |

## Model and valuation surface

Black implied volatility (IV) is usually quoted as an annualised fraction. A Black
formula that returns implied standard deviation gives IV times the square root of the
time to expiry in years. [Q3]

| Capability | `vanilla-option-pricers` | PyFENG | QuantLib-Python | `vollib` | `py-vollib-vectorized` | `fast-vollib` |
|---|---|---|---|---|---|---|
| Model scope | European options on a supplied forward. | BSM, displaced BSM, Bachelier, CEV, SABR and Heston, among others. [P1] | Instruments, stochastic processes and pricing engines. [Q2, Q4, Q5] | Black-76, Black-Scholes and BSM. [V1] | Vectorised Black-76, Black-Scholes and BSM. [PV2] | Black-76, Black-Scholes and BSM, plus simulation and IV surfaces. [F1] |
| BSM and Black-76 | Supply the forward and discount factor to the BSM functions. | The BSM example uses spot, interest and dividend rates. A separate Black-76 API is not documented. [P1] | Black formula and Black-Scholes-Merton process. [Q3, Q4] | Separate formula modules. [V1] | Separate vectorised functions. [PV2] | Separate pricing functions. [F1] |
| Bachelier | Pass annualised [absolute volatility](bachelier_convention.md) in forward price units. | Analytic normal option prices. [P1] | Pass `absolute_vol * sqrt(T)` to the pricing formula. [Q3] | Not documented. [V1] | Not documented. [PV2] | Not documented. [F1] |
| Greeks | BSM and normal delta, vega, gamma and theta. The [API](api.md) includes `compute_normal_vega`, `compute_normal_gamma` and `compute_normal_theta`. | Analytic BSM and Bachelier Greeks. [P1] | Delta, forward delta, gamma, theta, vega and rho on one-asset options. [Q5] | Analytical and numerical Greeks. [V1] | Delta, gamma, theta, rho and vega. [PV1] | Delta, gamma, theta, rho and vega. [F1] |
| Implied volatility | Black inversion uses a transformed rational guess and Householder steps. Normal IV uses safeguarded Newton steps and bisection. See [solver limits](numerical_accuracy_and_performance.md#implied-volatility-solver-limits). | Both BSM and normal IV. [P1] | Black implied standard deviation, Bachelier IV and instrument-level IV. [Q3, Q5] | Jäckel's LetsBeRational. [V1] | Vectorised inversion from a transformed rational guess. [PV2] | Halley by default for functional calls. Jäckel's Let's Be Rational is selectable. [F4, F5] |
| Inverse option quotes | Use `compute_bsm_inverse_price`, `infer_bsm_implied_vol_from_inverse_price` and `compute_bsm_premium_adjusted_delta` in the [forward numeraire](inverse_options.md). | Not documented. [P1] | Not documented. [Q3, Q5] | Not documented. [V1] | Not documented. [PV1, PV2] | Not documented. [F1] |
| Calendars, curves and instruments | Supply maturity, forward and discount factor directly. | A calendar and curve framework is not documented. [P1] | Calendars, yield term structures and option objects. [Q5, Q6] | Not documented. [V1] | Not documented. [PV1, PV2] | Contract objects, bonds and discount curves. [F1] |

The 2026 fast-vollib paper describes the vectorised Let's Be Rational solver as
experimental. The current guide documents `solver="jackel"` for NumPy, PyTorch
and JAX and marks the direct `jackel_iv_triton` kernel as experimental. [F4, F5]

## Inputs, dependencies, and execution

| Capability | `vanilla-option-pricers` | PyFENG | QuantLib-Python | `vollib` | `py-vollib-vectorized` | `fast-vollib` |
|---|---|---|---|---|---|---|
| Scalar and batch inputs | Scalar kernels, five `*_vector` wrappers and explicit slice, grid and chain helpers. | Python model classes accept NumPy arrays. [P1] | Scalar formula arguments and instrument objects. [Q3, Q5] | Scalar examples. A batch interface is not documented. [V1] | Scalars, tuples, lists, NumPy arrays and pandas inputs. Optional Polars expressions. [PV1] | Scalars, arrays, tensors and a pandas DataFrame helper. [F1] |
| Broadcasting and alignment | The five wrappers broadcast. Other array helpers require [specific shapes](array_shapes_and_numba.md#shape-contract). | The BSM example combines two volatilities and three strikes into a 2 × 3 result. [P1] | NumPy broadcasting is not documented. [Q3, Q5] | Not documented. [V1] | Automatic broadcasting. Pandas results retain the input index. [PV1, PV2] | The example combines scalar spot with arrays of strikes and option flags. [F1] |
| Core dependencies | NumPy and Numba. | NumPy, SciPy, pandas and mathpf. [P2] | Python bindings to the QuantLib C++ library. [Q1, Q2] | NumPy, SciPy, pandas, simplejson and the rational approximation support packages. [V2] | vollib, Numba, NumPy and pandas. [PV3] | NumPy, SciPy, pandas, joblib and psutil. [F2] |
| CPU and GPU backends | NumPy and Numba on the CPU. | NumPy arrays. A GPU backend is not documented. [P1] | C++ via SWIG. A GPU backend is not documented for these formulae. [Q2, Q3] | GPU support is not documented. [V1] | Numba. GPU support is not documented. [PV1] | NumPy by default, PyTorch with CUDA or JAX. [F1, F2] |
| Compilation and reuse | Numba [caches compiled signatures on disk](array_shapes_and_numba.md#first-call-compilation). A new signature may need compilation. | PyFENG describes its own code as pure Python without compiled C/C++ extensions. [P1] | Compiled wheels. Python JIT behaviour is not documented. [Q1, Q2] | JIT behaviour is not documented. [V1] | Numba is required. The optional Polars interface uses a compiled plugin. [PV1, PV3] | JAX supports JIT compilation. Numba is optional. [F1, F2] |
| Intended use | Calibration and surface fitting with caller-supplied market inputs. | Reference models for academic research. [P1] | Valuation with dated instruments and curves. [Q2, Q5, Q6] | Scalar formula calls. [V1] | Vectorised functions and tabular workflows. [PV1] | Array and tensor workflows, simulation and surface analysis. [F1] |

## Workflow-based choice guide

- Choose **`vanilla-option-pricers`** for calibration loops that already have forwards,
  discount factors and aligned strikes. For premiums in coin, use the explicit inverse
  functions. The `IC` and `IP` codes alone do not convert the quote.
- Choose **PyFENG** for academic work that compares reference models through a
  class-based NumPy interface, for example BSM and Bachelier alongside SABR. [P1]
- Choose **QuantLib-Python** when you need to build the schedule and curves as well as
  value the instrument. You can also pass the resulting forwards and discount factors
  to a separate pricing function. [Q2, Q5, Q6]
- Choose **`vollib`** for scalar Black-family prices, implied volatilities and
  analytical or numerical Greeks. [V1]
- Choose **`py-vollib-vectorized`** for broadcasting over arrays or working with pandas
  or Polars. Importing it patches `vollib` throughout the process by default. You can
  disable the patch and still call the vectorised functions directly. [PV1, PV2]
- Choose **`fast-vollib`** when a workflow needs PyTorch or JAX tensors, simulation
  or IV surface diagnostics alongside vanilla pricing. [F1, F4]

## Comparison limits

This audit covers the public documentation, project repositories and release metadata.
No other package was installed, imported, timed or used as a numerical reference.
Project documentation can change independently of PyPI releases. Check the units,
array shapes and optional dependencies for the version you use.

## Primary sources

- **A1:** [vanilla-option-pricers on PyPI](https://pypi.org/project/vanilla-option-pricers/) — published release.
- **P1:** [PyFENG documentation](https://pyfeng.readthedocs.io/) — models, academic use,
  Python classes, implementation and NumPy examples.
- **P2:** [PyFENG on PyPI](https://pypi.org/project/pyfeng/) and
  [0.5.0 metadata](https://pypi.org/pypi/pyfeng/0.5.0/json) — release and dependencies.
- **Q1:** [QuantLib on PyPI](https://pypi.org/project/QuantLib/) — release and binary wheels.
- **Q2:** [QuantLib](https://www.quantlib.org/) and
  [QuantLib-SWIG](https://github.com/lballabio/QuantLib-SWIG) — C++ library and Python bindings.
- **Q3:** QuantLib [Black and Bachelier formulae](https://github.com/lballabio/QuantLib/blob/master/ql/pricingengines/blackformula.hpp)
  and [bindings](https://github.com/lballabio/QuantLib-SWIG/blob/master/SWIG/blackformula.i) — volatility units and inversion.
- **Q4:** QuantLib [stochastic processes](https://github.com/lballabio/QuantLib-SWIG/blob/master/SWIG/stochasticprocess.i) — Black and BSM processes.
- **Q5:** QuantLib [option bindings](https://github.com/lballabio/QuantLib-SWIG/blob/master/SWIG/options.i) — instruments, Greeks, engines and IV.
- **Q6:** QuantLib [calendars](https://github.com/lballabio/QuantLib-SWIG/blob/master/SWIG/calendars.i)
  and [term structures](https://github.com/lballabio/QuantLib-SWIG/blob/master/SWIG/termstructures.i).
- **V1:** [vollib repository](https://github.com/vollib/py_vollib) — scalar examples,
  models, Greeks and LetsBeRational.
- **V2:** [vollib on PyPI](https://pypi.org/project/vollib/) and
  [1.0.11 metadata](https://pypi.org/pypi/vollib/1.0.11/json) — release and dependencies.
- **PV1:** [py-vollib-vectorized repository](https://github.com/marcdemers/py_vollib_vectorized)
  — process-wide patch, arrays, pandas, Polars and Greeks.
- **PV2:** py-vollib-vectorized [pricing functions](https://github.com/marcdemers/py_vollib_vectorized/blob/main/py_vollib_vectorized/models.py)
  and [IV functions](https://github.com/marcdemers/py_vollib_vectorized/blob/main/py_vollib_vectorized/implied_volatility.py) — models, broadcasting and inversion.
- **PV3:** [py-vollib-vectorized on PyPI](https://pypi.org/project/py-vollib-vectorized/) and
  [1.0.0 metadata](https://pypi.org/pypi/py-vollib-vectorized/1.0.0/json) — release and dependencies.
- **F1:** [fast-vollib 0.2.51](https://github.com/raeidsaqur/fast-vollib/blob/v0.2.51/README.md) — models, contracts,
  arrays, backends, Greeks and IV surfaces.
- **F2:** [fast-vollib 0.2.51 metadata](https://pypi.org/pypi/fast-vollib/0.2.51/json) — dependencies and extras.
- **F3:** [fast-vollib on PyPI](https://pypi.org/project/fast-vollib/) — release history.
- **F4:** [fast-vollib Jäckel IV guide](https://raeidsaqur.github.io/fast-vollib/jackel/) — solver choices and experimental kernel.
- **F5:** Saqur, R. (2026), [Fast-Vollib](https://arxiv.org/abs/2604.27210), arXiv:2604.27210 — software paper and original solver description.
