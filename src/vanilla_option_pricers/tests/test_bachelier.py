"""
numerical tests for the Bachelier (normal) model in vanilla_option_pricers.bachelier.

Mirrors test_black_scholes.py: put-call parity, finite-difference checks of the
greeks, and an implied-vol round-trip. numpy and pytest only (no scipy). Run with
`pytest src/vanilla_option_pricers/tests/ -v`.
"""

# packages
import numpy as np
import pytest
from numba.typed import List

# vanilla_option_pricers
from vanilla_option_pricers.bachelier import (
    compute_normal_delta,
    compute_normal_delta_to_strike,
    compute_normal_price,
    compute_normal_vega,
    compute_normal_gamma,
    compute_normal_theta,
    compute_normal_slice_prices,
    compute_normal_slice_vegas,
    infer_normal_implied_vol,
    infer_normal_ivols_from_chain_prices,
)

# (forward, strike, ttm, vol, discfactor)
CASES = [
    (100.0, 100.0, 1.0, 20.0, 1.0),
    (100.0, 110.0, 0.5, 25.0, 0.98),
    (100.0, 90.0, 2.0, 15.0, 0.95),
    (5000.0, 5200.0, 0.5, 1000.0, 0.99),
    (5000.0, 4800.0, 1.0, 1500.0, 0.97),
    (0.04, 0.042, 2.0, 0.012, 0.99),
]


def test_normal_volatility_is_absolute_and_forward_invariant_at_the_money():
    """An ATM Bachelier price depends on absolute vol, not the forward level."""
    ttm = 0.75
    vol = 5.0
    low_forward = compute_normal_price(100.0, 100.0, ttm, vol)
    high_forward = compute_normal_price(200.0, 200.0, ttm, vol)

    assert low_forward == pytest.approx(high_forward, abs=1e-12)


@pytest.mark.parametrize("forward,strike", [(0.0, 0.0), (-0.01, 0.0)])
def test_zero_and_negative_forwards_are_supported(forward, strike):
    """Absolute normal volatility remains valid when a rate forward is non-positive."""
    vol = 0.01
    call = compute_normal_price(forward, strike, 1.0, vol, 1.0, "C")
    put = compute_normal_price(forward, strike, 1.0, vol, 1.0, "P")

    assert np.isfinite(call)
    assert np.isfinite(put)
    assert call - put == pytest.approx(forward - strike, abs=1e-10)


@pytest.mark.parametrize("forward, strike, ttm, vol, discfactor", CASES)
def test_put_call_parity(forward, strike, ttm, vol, discfactor):
    """C - P = discfactor * (F - K)."""
    call = compute_normal_price(forward, strike, ttm, vol, discfactor, 'C')
    put = compute_normal_price(forward, strike, ttm, vol, discfactor, 'P')
    assert call - put == pytest.approx(discfactor * (forward - strike), abs=1e-6)


@pytest.mark.parametrize("forward, strike, ttm, vol, discfactor", CASES)
@pytest.mark.parametrize("optiontype", ['C', 'P'])
def test_delta_finite_difference(forward, strike, ttm, vol, discfactor, optiontype):
    """compute_normal_delta matches d(price)/d(forward) at fixed normal vol."""
    h = 1e-4 * forward

    def price_at(fwd: float) -> float:
        return compute_normal_price(fwd, strike, ttm, vol, discfactor, optiontype)

    fd = (price_at(forward + h) - price_at(forward - h)) / (2.0 * h)
    analytic = compute_normal_delta(ttm, forward, strike, vol, optiontype, discfactor)
    assert analytic == pytest.approx(fd, abs=1e-5)


@pytest.mark.parametrize("forward, strike, ttm, vol, discfactor", CASES)
def test_vega_finite_difference(forward, strike, ttm, vol, discfactor):
    """discfactor * slice_vega matches d(price)/d(vol).

    For absolute normal volatility, slice_vega = n(d) * sqrt(ttm), so the discounted
    price sensitivity is discfactor * slice_vega.
    """
    h = 1e-5
    up = compute_normal_price(forward, strike, ttm, vol + h, discfactor, 'C')
    dn = compute_normal_price(forward, strike, ttm, vol - h, discfactor, 'C')
    fd = (up - dn) / (2.0 * h)
    slice_vega = compute_normal_slice_vegas(ttm, forward, np.array([strike]), np.array([vol]))[0]
    analytic = discfactor * slice_vega
    assert analytic == pytest.approx(fd, rel=1e-4)


@pytest.mark.parametrize("forward, strike, ttm, vol, discfactor", CASES)
@pytest.mark.parametrize("optiontype", ['C', 'P'])
def test_implied_vol_roundtrip(forward, strike, ttm, vol, discfactor, optiontype):
    """price -> infer_normal_implied_vol recovers the input vol (identifiable regime)."""
    price = compute_normal_price(forward, strike, ttm, vol, discfactor, optiontype)
    iv = infer_normal_implied_vol(forward=forward, ttm=ttm, strike=strike,
                                  given_price=price, discfactor=discfactor, optiontype=optiontype)
    assert iv == pytest.approx(vol, abs=1e-6)


def test_implied_vol_out_of_range_is_nan():
    """an unreachable price returns nan rather than a silent bracket bound."""
    iv = infer_normal_implied_vol(forward=100.0, ttm=1.0, strike=100.0,
                                  given_price=1.0e6, discfactor=1.0, optiontype='C')
    assert np.isnan(iv)


def test_delta_to_strike_roundtrip():
    """compute_normal_delta_to_strike inverts compute_normal_delta (ncdf_inv-limited)."""
    forward, ttm, vol = 100.0, 1.0, 20.0
    for target_delta in (0.25, 0.5, 0.75, -0.25, -0.5):
        strike = compute_normal_delta_to_strike(
            ttm=ttm, forward=forward, delta=target_delta, vol=vol
        )
        optiontype = 'C' if target_delta > 0.0 else 'P'
        recovered = compute_normal_delta(ttm, forward, strike, vol, optiontype, 1.0)
        assert recovered == pytest.approx(target_delta, abs=1e-3)


def test_chain_iv_solver_accepts_fixed_width_optiontype_arrays():
    """Rate option chains pass NumPy ``<U1`` option codes through Numba typed lists."""
    ttm = 1.0
    forward = 0.04
    vol = 0.015
    strikes = np.array([0.025, 0.035, 0.04, 0.045, 0.055])
    optiontypes = np.where(strikes >= forward, "C", "P")
    prices = compute_normal_slice_prices(
        ttm=ttm,
        forward=forward,
        strikes=strikes,
        vols=np.full_like(strikes, vol),
        optiontypes=optiontypes,
    )

    strikes_ttms = List()
    strikes_ttms.append(strikes)
    optiontypes_ttms = List()
    optiontypes_ttms.append(optiontypes)
    prices_ttms = List()
    prices_ttms.append(prices)

    inferred = infer_normal_ivols_from_chain_prices(
        ttms=np.array([ttm]),
        forwards=np.array([forward]),
        discfactors=np.array([1.0]),
        strikes_ttms=strikes_ttms,
        optiontypes_ttms=optiontypes_ttms,
        model_prices_ttms=prices_ttms,
    )

    np.testing.assert_allclose(inferred[0], vol, rtol=0.0, atol=2.0e-7)


def test_scalar_greek_values() -> None:
    """Check absolute vega, undiscounted gamma and theta at two rates."""
    args = dict(ttm=0.5, forward=100., strike=102., vol=5.)
    assert compute_normal_vega(**args) == pytest.approx(0.2403853247, abs=1e-9)
    assert compute_normal_gamma(**args) == pytest.approx(0.0961541299, abs=1e-9)
    args["discfactor"] = 0.98
    assert compute_normal_vega(**args) == pytest.approx(0.2355776182, abs=1e-9)
    theta = compute_normal_theta(optiontype="C", **args)
    assert theta == pytest.approx(-1.1778880911, abs=1e-9)
    for code, expected in (("C", -2.2735305712), ("P", 1.7248694288)):
        value = compute_normal_theta(optiontype=code, discount_rate=0.04, **args)
        assert value == pytest.approx(expected, abs=1e-9)
        assert compute_normal_theta(optiontype="I" + code, discount_rate=0.04, **args) == value
    with pytest.raises(NotImplementedError, match="^optiontype$"):
        compute_normal_theta(optiontype="X", **args)


@pytest.mark.parametrize("ttm, vol", [(0., 5.), (1., 0.), (-1., 5.), (1., -5.), (1., np.nan)])
def test_scalar_greek_limits(ttm: float, vol: float) -> None:
    """Preserve the normal model's NaN and zero-diffusion conventions."""
    args = dict(ttm=ttm, forward=100., strike=102., vol=vol)
    values = (compute_normal_vega(**args), compute_normal_gamma(**args),
              compute_normal_theta(optiontype="P", discount_rate=0.04, **args))
    if np.isnan(vol):
        assert np.isnan(values).all()
    else:
        assert values == (0., 0., 0.)


@pytest.mark.parametrize("forward, strike, ttm, vol, discfactor",
                         CASES + [(-0.01, 0., 1., 0.01, 0.99)])
def test_scalar_vega_gamma_differences(forward: float,
                                       strike: float,
                                       ttm: float,
                                       vol: float,
                                       discfactor: float) -> None:
    """Differentiate the discounted price in vol and the undiscounted price twice in F."""
    args = dict(forward=forward, ttm=ttm, strike=strike, vol=vol)
    slice_vega = compute_normal_slice_vegas(ttm=ttm, forward=forward,
                                           strikes=np.array([strike]), vols=np.array([vol]))
    assert compute_normal_vega(**args) == slice_vega[0]
    h = vol * 1e-5
    prices = [compute_normal_price(forward=forward, strike=strike, ttm=ttm, vol=v,
                                   discfactor=discfactor) for v in (vol - h, vol + h)]
    vega = (prices[1] - prices[0]) / (2 * h)
    assert compute_normal_vega(discfactor=discfactor, **args) == pytest.approx(vega, rel=3.4e-8)
    h = 3e-4 * vol * np.sqrt(ttm)
    down, mid, up = [compute_normal_price(forward=f, strike=strike, ttm=ttm, vol=vol)
                     for f in (forward - h, forward, forward + h)]
    gamma = (up - 2 * mid + down) / h**2
    assert compute_normal_gamma(**args) == pytest.approx(gamma, rel=4.6e-7)


@pytest.mark.parametrize("forward, strike, ttm, vol, discfactor", CASES)
def test_theta_parity_and_difference(forward: float,
                                     strike: float,
                                     ttm: float,
                                     vol: float,
                                     discfactor: float) -> None:
    """At fixed spot, theta(call) - theta(put) = -r D K."""
    rate = -np.log(discfactor) / ttm
    spot = forward * discfactor
    args = dict(ttm=ttm, forward=forward, strike=strike, vol=vol, discfactor=discfactor,
                discount_rate=rate)
    call = compute_normal_theta(optiontype="C", **args)
    put = compute_normal_theta(optiontype="P", **args)
    assert call - put == pytest.approx(-rate * discfactor * strike, abs=1e-12)
    h = 1e-5 * ttm
    for code, theta in (("C", call), ("P", put)):
        down, up = [compute_normal_price(forward=spot * np.exp(rate * t), ttm=t, vol=vol,
                                         strike=strike, optiontype=code,
                                         discfactor=np.exp(-rate * t))
                    for t in (ttm - h, ttm + h)]
        assert theta == pytest.approx((down - up) / (2 * h), rel=4.9e-8)
