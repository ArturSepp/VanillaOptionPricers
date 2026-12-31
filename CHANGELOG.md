# Changelog

Entries start at 1.2.4. For earlier releases see the git log.

## [2.4.0] - 2026-12-30

Slice, grid and chain helpers now return `float64` arrays for integer and `float32` inputs.
Helpers raise `ValueError` when input lengths differ. Delta functions raise
`NotImplementedError("optiontype")` for unknown codes, and `compute_normal_slice_deltas`
returns NaN for `IC` and `IP`. No function is compiled with `fastmath`. Bachelier slice and
chain results can therefore differ in the last digits. At positive maturity, a NaN
volatility gives a NaN Bachelier price regardless of which function ran first.
Numba caches compiled functions on disk.

### Added

- `compute_bsm_inverse_price`, `infer_bsm_implied_vol_from_inverse_price` and
  `compute_bsm_premium_adjusted_delta` price, invert and hedge coin quotes in the
  forward numeraire without a discount factor.
- `compute_normal_vega`, `compute_normal_gamma` and `compute_normal_theta` return
  one-option Bachelier sensitivities. Vega and theta take a discount factor.
  Forward gamma is undiscounted.

### Changed

- The README and getting-started guide demonstrate `compute_bsm_vanilla_slice_prices`,
  `infer_bsm_ivols_from_slice_prices` and `compute_bsm_vanilla_slice_deltas`.
  The examples and matching Colab workflow use keyword arguments.
- The API reference renders the exported functions' docstrings, including
  `compute_bsm_inverse_price` and `compute_normal_vega`. Tests run the examples in the
  guides and check their printed results.
- All Numba-compiled functions, including `compute_bsm_vanilla_price` and
  `compute_normal_price`, cache compiled signatures on disk for reuse across processes.
- Require Docutils 0.23.1 or later to address CVE-2026-144963 and CVE-2026-144966.
  Documentation builds use Python 3.13. Runtime Python support is unchanged.
- `compute_bsm_vanilla_delta`, `compute_normal_delta` and `compute_normal_slice_deltas`
  raise `NotImplementedError("optiontype")` for unknown codes. The normal delta slice
  returns NaN for `IC` and `IP`, including through `compute_normal_deltas_ttms`.
- Removed Numba fast maths from the Bachelier helpers and `npdf`. Bachelier slice and
  chain results can change in the last digits. A missing volatility now gives NaN in
  `compute_normal_price` at positive maturity regardless of compilation order.
- `infer_bsm_ivols_from_model_chain_prices` and `infer_normal_ivols_from_chain_prices`
  accept Python lists of arrays without Numba list reflection. Both stay callable from
  `@njit` code.

### Fixed

- `compute_bsm_vanilla_slice_prices`, `compute_bsm_forward_grid_prices`,
  `compute_bsm_vanilla_slice_deltas`, `compute_bsm_vanilla_grid_deltas`,
  `compute_normal_slice_prices` and both models' slice and chain implied volatility
  solvers return float64 arrays even for integer or float32 strikes and forwards.
  Corrected the return annotation of `infer_normal_ivols_from_slice_prices`.
- The slice pricers, `compute_bsm_vanilla_slice_deltas`, both models' slice and chain
  volatility solvers, `compute_bsm_vanilla_deltas_ttms`, `compute_bsm_vegas_ttms`,
  `compute_normal_deltas_ttms` and `compute_normal_vegas_ttms` raise `ValueError`
  for unequal lengths, including within each expiry.

## [2.3.0.post1] - 2026-12-21

### Fixed

- Link directly to the [documentation](https://vanillaoptionpricers.readthedocs.io/en/latest/) from PyPI.
  This post-release leaves the public API, calculations and dependencies unchanged.

## [2.3.0] - 2026-10-25

### Changed

- `compute_bsm_vanilla_price` and `infer_bsm_implied_vol` use internal Numba kernels adapted from Peter
  Jaeckel's Let's Be Rational revision 1520 (2024): stable normalized OTM pricing,
  rational initial guesses, transformed tail objectives, and Householder refinement.
  ATM pricing/inversion use the error function and its inverse. Public signatures,
  default volatility bounds, option codes, and NumPy/Numba dependencies are unchanged.
- Documentation builds retain their own stable/latest canonical URLs and show the package
  version in the site title. Reader pages include verified author/date and software-citation links.

### Fixed

- `compute_normal_price` evaluates the OTM time value without subtracting the CDF from one,
  eliminating negative and inaccurate far-OTM put prices. `infer_bsm_implied_vol` and
  `infer_normal_implied_vol` evaluate the OTM counterpart after removing observed intrinsic value.
- Zero-diffusion `compute_bsm_vanilla_price` and `compute_normal_price` return discounted
  intrinsic value.

### Added

- Independent 110-digit price and IV fixtures covering tails, region boundaries,
  tiny total volatility, scale changes, inverse option codes, and near-maximum prices.
- A reproducible compiled-batch benchmark against a preserved pre-change Black solver;
  initialization/compilation are excluded and accuracy is reported alongside timing.
- Scoped third-party attribution and license notices are included in both source and wheel
  distributions.


## [2.2.1] - 2026-10-07

### Fixed

- Titled documentation pages other than the homepage `<page title> - vanilla-option-pricers`
  instead of ending every title with the full site title, which search results cut off.

- Made documentation pages built for the `stable` version name their `latest` address as
  canonical, so search engines no longer see each page twice. Numbered versions keep their own
  address, and the homepage names the site root rather than `index.html`. No signature or
  computed value changes.

- Added the missing meta description to the getting-started page.

## [2.2.0] - 2026-09-08

### Added

- Added explicit stack dependency and optional-import boundary checks, including
  isolated maintainer adapters, plus a fresh Python 3.10 lowest-direct dependency CI lane.

- Added tag-driven PyPI Trusted Publishing with release-identity and distribution
  validation; creating a GitHub Release remains optional.

### Changed

- Migrated project licence metadata to PEP 639 using the SPDX expression `MIT` and
  declared `LICENSE.txt` as the licence file.

- Aligned package summaries, software citations, README navigation, and documentation
  landing pages with the canonical package identity and Read the Docs documentation.

### Removed

- Retired the contributor-facing `dev` extra in favor of PEP 735 `test` and `lint`
  dependency groups; the user-facing `docs` extra remains available.

## [2.1.0] - 2026-08-20

### Added
- Added a dedicated Bachelier workflow example covering absolute-normal quote conversion,
  scalar pricing and inversion, delta-to-strike conversion, aligned slice Greeks, and negative
  rate forwards.

### Changed
- Reworked `examples/performance/bsm_speed.py` into a plain 61-strike call-chain example with
  sample prices, human-readable cold/warm timing, throughput, and an equal-input comparison of
  the compiled Numba batch function with the `numpy.vectorize` wrapper. It records environment
  metadata and explicitly opts out of pytest collection.
- `erfcc` and `ncdf` now call the platform `erfc` implementation directly from Numba and evaluate
  the normal CDF in a lower-tail-stable form, removing the former `1.2e-7` approximation ceiling
  and the discontinuity at zero.
- `inv_erf` and `ncdf_inv` now use an Acklam piecewise rational quantile with a lower-tail Halley
  refinement and stable central/tail mappings. Independent checks cover probabilities to
  `1e-300` with near-double-precision agreement, improving `compute_bsm_strike_from_delta` and
  `compute_normal_delta_to_strike` without adding a dependency or changing their signatures.

## [2.0.0] - 2026-08-18

### Changed
- **Breaking:** all public Bachelier functions now consume and return annualised absolute normal
  volatility in forward/strike units. Version 1.x used dimensionless relative normal volatility
  with `absolute_vol = forward * vol`.
- `compute_normal_price`, normal delta/strike and vega helpers, and every normal implied-volatility
  inverter now use `sdev = vol * sqrt(ttm)` consistently. Zero and negative forwards are valid.
- `infer_normal_implied_vol` defaults now bracket absolute volatility on `[1e-8, 1e4]`.

### Fixed
- Removed the forward multiplier from absolute-normal vegas and safeguarded-Newton derivatives,
  aligning analytic Greeks and implied-volatility inversion with the standard Bachelier formula.
- Black and normal chain IV solvers now accept the fixed-width NumPy option-code arrays used by
  compiled SVM option chains without a Numba string-lowering failure.

## [1.3.1] - 2026-08-16

### Added
- Added a thin, output-free Colab entry point that installs the latest public PyPI release and is
  mechanically checked against the authoritative offline quickstart.
- Added one authoritative offline pricing and implied-volatility quickstart under root
  `examples/`, included directly in the hosted documentation and exercised from a clean wheel on
  Linux, Windows, and macOS CI.

### Changed
- Aligned the package metadata, README, citation title, and software BibTeX entry on one scope:
  Numba-vectorised Black-Scholes-Merton and Bachelier prices, Greeks, and implied-volatility
  fits over NumPy arrays for quantitative research pipelines.
- Clarified that the public pricing API consumes caller-supplied forwards and discount factors,
  and bounded the `IC`/`IP`, array execution, and performance descriptions to behavior supported
  by the current API.

## [1.3.0] - 2026-07-22

### Changed
- `infer_bsm_implied_vol` and `infer_normal_implied_vol` now solve by safeguarded Newton
  (Newton-Raphson with bisection fallback) using the analytic vega, converging in roughly
  5-8 pricer evaluations instead of the previous fixed bisection sweep. Implied vols are
  unchanged where the volatility is identifiable; terminal precision is bounded by `ncdf`
  (~1e-7), which dominates only in the degenerate near-zero-vega regime (deep in/out of the
  money), where vol is not recoverable from a price.
- `infer_bsm_implied_vol`: `tol` now measures convergence on the implied vol (default
  `1e-8`) rather than on the price residual (was `1e-16`, unreachable); default `max_iters`
  is `100` (was `200`).
- `infer_normal_implied_vol`: signature aligned with `infer_bsm_implied_vol` -- adds
  `vol_lower`, `vol_upper`, `max_iters`; `is_bounds_to_nan` now defaults to `True` (was
  `False`); `tol` now measures convergence on the vol (default `1e-8`, was `1e-12` on the
  price residual). A price outside the achievable range returns `nan` instead of silently
  returning a bracket bound.
- Both inverters invert the out-of-the-money counterpart of a vanilla in-the-money option
  via put-call parity `C - P = discfactor*(F - K)` for conditioning; the returned implied
  vol is unchanged.
- `compute_bsm_vanilla_vega` (and `compute_bsm_vanilla_vega_vector`) take an optional
  `discfactor` (default `1.0`) and return `discfactor * F * n(d1) * sqrt(ttm)`. The default
  reproduces the prior undiscounted output exactly.

### Added
- `compute_bsm_digital_price` and `compute_bsm_digital_delta` are now exported from the
  package root.
- `vanilla_option_pricers/tests/test_bachelier.py`: numpy-only put-call parity,
  finite-difference greek, implied-vol round-trip, and delta-to-strike tests for the
  Bachelier model.
- NumPy-style docstrings on every function and a module header on `black_scholes`,
  `bachelier` and `utils`, including the `ncdf`/`ncdf_inv` accuracy contract.

### Removed
- Internal helpers `compute_bsm_vanilla_slice_vegas` and `compute_bsm_vanilla_vegas_ttms`,
  byte-for-byte duplicates of the exported `compute_bsm_slice_vegas` and
  `compute_bsm_vegas_ttms`. Neither was exported.

### Fixed
- `compute_normal_delta_to_strike` called `ncdf_inv.ppf(...)`, but `ncdf_inv` is a numba
  function with no `.ppf` attribute, so the function raised `AttributeError` on every call.
  It now calls `ncdf_inv` directly.
- `inv_erf` (and therefore `ncdf_inv`, `compute_bsm_strike_from_delta` and
  `compute_normal_delta_to_strike`) was both sign-wrong -- it dropped the `sign(x)` factor,
  so it returned `|erf^{-1}(x)|` and mapped a probability `p` and `1-p` to the same value --
  and magnitude-wrong -- it squared `2/(pi*a) + ln(1-x^2)` instead of
  `2/(pi*a) + ln(1-x^2)/2`. Strikes from deltas away from 0.5 were wrong in sign and size;
  `ncdf_inv` now matches the true quantile to the Winitzki bound (~1.3e-4).

## [1.2.4] - 2026-07-22

### Fixed
- `compute_bsm_vanilla_theta` (and `compute_bsm_vanilla_theta_vector`): the volatility-decay
  term was 4x too large -- `vol/(0.5*sqrt(ttm))` instead of `vol/(2*sqrt(ttm))` -- and omitted
  the leading `discfactor`, so theta was wrong in every regime for both calls and puts.
  Contributed by @gaoflow (#1).

### Added
- Scalar greeks `compute_bsm_vanilla_vega`, `compute_bsm_vanilla_gamma` and
  `compute_bsm_vanilla_theta` are now exported from the package root, matching the already
  exported `compute_bsm_vanilla_delta` and the `_vector` wrappers.
- `vanilla_option_pricers/tests/test_black_scholes.py`: put-call parity and finite-difference
  checks of delta, gamma, vega and theta against the pricer. Contributed by @gaoflow (#1).
