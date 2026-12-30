"""Check forward-numeraire coin quotes and the premium-adjusted hedge.

Time is in years and volatility is annualised. No spot or discount conversion is applied.
"""

import numpy as np
import pytest
from numba import njit

import vanilla_option_pricers as vop

F = 50_000.
T = 7 / 365
VOL = 0.60


@pytest.mark.parametrize("strike, call, put, dc, dp", [
    (50_000., 0.0331389684, 0.0331389684, 0.4834305158, -0.5165694842),
    (55_000., 0.0054411330, 0.1054411330, 0.1290276131, -0.9709723869),
])
def test_hand_quotes(strike: float, call: float, put: float, dc: float, dp: float) -> None:
    """Compare one-week coin premiums and adjusted deltas with hand values."""
    for q, price, delta in [("C", call, dc), ("P", put, dp)]:
        args = dict(forward=F, strike=strike, ttm=T, vol=VOL, optiontype=q)
        assert vop.compute_bsm_inverse_price(**args) == pytest.approx(price, abs=1e-9)
        assert vop.compute_bsm_premium_adjusted_delta(**args) == pytest.approx(delta, abs=1e-9)


@pytest.mark.parametrize("strike", [45_000., 50_000., 55_000.])
@pytest.mark.parametrize("ttm", [T, 0.25, 1.0])
@pytest.mark.parametrize("vol", [0.45, VOL, 1.0])
def test_quote_identities(strike: float, ttm: float, vol: float) -> None:
    """Check parity, delta minus premium, F times the quote derivative and IV."""
    args = dict(ttm=ttm, strike=strike, vol=vol)
    call = vop.compute_bsm_inverse_price(forward=F, optiontype="C", **args)
    put = vop.compute_bsm_inverse_price(forward=F, optiontype="P", **args)
    assert call - put == pytest.approx(1. - strike / F, abs=1e-12)
    for code, price in (("C", call), ("P", put)):
        adjusted = vop.compute_bsm_premium_adjusted_delta(forward=F, optiontype=code, **args)
        delta = vop.compute_bsm_vanilla_delta(forward=F, optiontype=code, discfactor=1., **args)
        assert adjusted == pytest.approx(delta - price, abs=1e-12)
        h = 1e-6 * F
        up = vop.compute_bsm_inverse_price(forward=F + h, optiontype=code, **args)
        down = vop.compute_bsm_inverse_price(forward=F - h, optiontype=code, **args)
        assert adjusted == pytest.approx(F * (up - down) / (2 * h), rel=1e-7, abs=0.)
        if vop.compute_bsm_vanilla_vega(forward=F, **args) / F > 1e-4:
            iv = vop.infer_bsm_implied_vol_from_inverse_price(
                forward=F, ttm=ttm, strike=strike, given_price=price, optiontype=code)
            assert iv == pytest.approx(vol, abs=1e-10)


@pytest.mark.parametrize("code, strike, price, delta", [
    ("C", 45_000., 0.1, 0.9), ("P", 55_000., 0.1, -1.1),
    ("P", 45_000., 0., 0.), ("C", 55_000., 0., 0.),
    ("C", F, 0., 1.), ("P", F, 0., -1.),
])
def test_intrinsic_quotes(code: str, strike: float, price: float, delta: float) -> None:
    """Include the strike in the intrinsic limit on both sides."""
    for ttm, vol in [(0., VOL), (T, 0.), (T, np.nan)]:
        args = dict(forward=F, strike=strike, ttm=ttm, vol=vol, optiontype=code)
        assert vop.compute_bsm_inverse_price(**args) == pytest.approx(price, abs=1e-12)
        assert vop.compute_bsm_premium_adjusted_delta(**args) == pytest.approx(delta, abs=1e-12)


def _quotes(forward: float, strike: float, code: str) -> tuple[float, float, float]:
    """Evaluate one option through each public entry point."""
    args = dict(forward=forward, ttm=T, strike=strike, optiontype=code)
    quote = vop.compute_bsm_inverse_price(vol=VOL, **args)
    iv = vop.infer_bsm_implied_vol_from_inverse_price(given_price=quote, **args)
    delta = vop.compute_bsm_premium_adjusted_delta(vol=VOL, **args)
    return quote, iv, delta


@pytest.mark.parametrize("code", ["C", "P"])
def test_aliases_and_domain(code: str) -> None:
    """Aliases agree and non-positive forwards or strikes give NaN."""
    assert _quotes(F, 55_000., code) == _quotes(F, 55_000., "I" + code)
    for f, k in [(0., F), (F, 0.), (-1., F), (F, -1.)]:
        assert np.isnan(_quotes(f, k, code)).all()


def test_unknown_code() -> None:
    """Reject unknown codes even when the quote has no time value."""
    args = dict(forward=F, strike=F, ttm=T, optiontype="X")
    for fn in (vop.compute_bsm_inverse_price, vop.compute_bsm_premium_adjusted_delta):
        with pytest.raises(NotImplementedError, match="^optiontype$"):
            fn(vol=VOL, **args)
    with pytest.raises(NotImplementedError, match="^optiontype$"):
        vop.infer_bsm_implied_vol_from_inverse_price(given_price=0., **args)


def test_solver_controls() -> None:
    """Forward custom bounds, iteration limits and the out-of-range policy."""
    args = dict(forward=F, ttm=T, strike=F)
    quote = vop.compute_bsm_inverse_price(vol=VOL, **args)
    solve = vop.infer_bsm_implied_vol_from_inverse_price
    assert np.isnan(solve(given_price=quote, vol_upper=0.4, **args))
    assert solve(given_price=quote, vol_upper=0.4, is_bounds_to_nan=False, **args) == 0.4
    assert solve(given_price=quote, vol_lower=0.2, vol_upper=0.8, max_iters=0, **args) == 0.5


@njit
def _compiled_quotes(strikes: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Evaluate a batch of quotes from a compiled caller with fixed-width strings."""
    result = np.empty((len(strikes), 3))
    for i, strike in enumerate(strikes):
        price = vop.compute_bsm_inverse_price(forward=F, strike=strike, ttm=T, vol=VOL,
                                              optiontype=codes[i])
        result[i, 0] = price
        result[i, 1] = vop.infer_bsm_implied_vol_from_inverse_price(
            forward=F, ttm=T, strike=strike, given_price=price, optiontype=codes[i])
        result[i, 2] = vop.compute_bsm_premium_adjusted_delta(
            ttm=T, forward=F, strike=strike, vol=VOL, optiontype=codes[i])
    return result


def test_compiled_quotes() -> None:
    """Compare the compiled loop to separate Python calls."""
    strikes = np.array([45_000., F, 55_000., 55_000.])
    codes = np.array(["P", "IC", "IP", "C"])
    expected = [_quotes(F, k, str(q)) for k, q in zip(strikes, codes)]
    np.testing.assert_array_equal(_compiled_quotes(strikes, codes), expected)
