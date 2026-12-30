"""Array helpers preserve scalar prices, volatilities and forward sensitivities.

Use annualised vols and maturities in years. Only scalar calls supply the numerical
cross-checks here. Independent high-precision references live in test_numerical_stability.
"""

from collections.abc import Callable

import numpy as np
import pytest
from numba.typed import List

import vanilla_option_pricers as vop

STRIKES = np.array([90., 100., 110.])
CODES = np.array(["P", "C", "C"])
FORWARDS = np.array([95., 100., 105.])
DISCOUNT = 0.98


def _check(actual: np.ndarray, expected: list[float]) -> None:
    """Compare with the float64 scalar evaluation at exactly representable inputs."""
    assert actual.dtype == np.float64
    assert actual.shape == (3,)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("dtype", [np.float64, np.int64, np.float32])
@pytest.mark.parametrize("normal", [False, True])
def test_slice_and_chain_dtype(dtype: type, normal: bool) -> None:
    """Compare both IV argument orders and chain inversion with scalar inversion."""
    if normal:
        vol = 5.0
        price = vop.compute_normal_price
        prices = vop.compute_normal_slice_prices
        invert = vop.infer_normal_implied_vol
        solvers = (vop.infer_normal_ivols_from_slice_prices,
                   vop.infer_normal_ivols_from_model_slice_prices)
        chain = vop.infer_normal_ivols_from_chain_prices
        hand = [0.0023961557, 1.3822644797, 0.0023961557]
    else:
        vol = 0.2
        price = vop.compute_bsm_vanilla_price
        prices = vop.compute_bsm_vanilla_slice_prices
        invert = vop.infer_bsm_implied_vol
        solvers = (vop.infer_bsm_ivols_from_slice_prices,
                   vop.infer_bsm_ivols_from_model_slice_prices)
        chain = vop.infer_bsm_ivols_from_model_chain_prices
        hand = [1.7370020785, 5.5244538241, 2.1670215049]

    strikes = STRIKES.astype(dtype)
    common = dict(ttm=0.5, forward=100., discfactor=DISCOUNT)
    expected = [price(strike=k, vol=vol, optiontype=str(q), **common)
                for k, q in zip(STRIKES, CODES)]
    actual = prices(strikes=strikes, vols=np.full(3, vol), optiontypes=CODES, **common)
    _check(actual, expected)
    np.testing.assert_allclose(actual, hand, rtol=0, atol=1e-9)

    ivs = [invert(strike=k, given_price=p, optiontype=str(q), **common)
           for k, q, p in zip(STRIKES, CODES, expected)]
    for solve in solvers:
        result = solve(strikes=strikes, optiontypes=CODES, model_prices=actual, **common)
        _check(result, ivs)
        if not normal:
            np.testing.assert_allclose(result, vol, rtol=0, atol=1e-9)
    result = chain(ttms=np.array([0.5]), forwards=np.array([100.]),
                   discfactors=np.array([DISCOUNT]), strikes_ttms=[strikes],
                   optiontypes_ttms=[CODES], model_prices_ttms=[actual])
    _check(result[0], ivs)


@pytest.mark.parametrize("dtype", [np.float64, np.int64, np.float32])
def test_grid_and_delta_dtype(dtype: type) -> None:
    """The forward grid takes a discount factor. The delta slice uses unity."""
    grid = dict(ttm=0.5, strike=100., vol=0.2, optiontype="C", discfactor=DISCOUNT)
    prices = vop.compute_bsm_forward_grid_prices(forwards=FORWARDS.astype(dtype), **grid)
    deltas = vop.compute_bsm_vanilla_grid_deltas(forwards=FORWARDS.astype(dtype), **grid)
    _check(prices, [vop.compute_bsm_vanilla_price(forward=f, **grid) for f in FORWARDS])
    _check(deltas, [vop.compute_bsm_vanilla_delta(forward=f, **grid) for f in FORWARDS])
    np.testing.assert_allclose(prices, [3.2861166203, 5.5244538241, 8.4456143694],
                               rtol=0, atol=1e-9)
    np.testing.assert_allclose(deltas, [0.3774450596, 0.5176222691, 0.6479648374],
                               rtol=0, atol=1e-9)
    sliced = vop.compute_bsm_vanilla_slice_deltas(ttm=0.5, forward=100.,
                                                 strikes=STRIKES.astype(dtype),
                                                 vols=np.full(3, 0.2), optiontypes=CODES)
    _check(sliced, [vop.compute_bsm_vanilla_delta(ttm=0.5, forward=100., strike=k,
                                                 vol=0.2, optiontype=str(q))
                    for k, q in zip(STRIKES, CODES)])
    np.testing.assert_allclose(sliced, [-0.2073295684, 0.5281859889, 0.2731764940],
                               rtol=0, atol=1e-9)


@pytest.mark.parametrize("function, values", [
    (vop.compute_bsm_vanilla_slice_prices, "vols"),
    (vop.compute_normal_slice_prices, "vols"),
    (vop.compute_bsm_vanilla_slice_deltas, "vols"),
    (vop.infer_bsm_ivols_from_slice_prices, "model_prices"),
    (vop.infer_bsm_ivols_from_model_slice_prices, "model_prices"),
    (vop.infer_normal_ivols_from_slice_prices, "model_prices"),
    (vop.infer_normal_ivols_from_model_slice_prices, "model_prices"),
])
def test_slice_lengths(function: Callable, values: str) -> None:
    """Reject a short volatility, price or code array before zip truncates it."""
    args = dict(ttm=0.5, forward=100., strikes=STRIKES, optiontypes=CODES)
    if values == "model_prices":
        args["discfactor"] = DISCOUNT
    with pytest.raises(ValueError, match=values):
        function(**args, **{values: np.ones(2)})
    args["optiontypes"] = CODES[:2]
    with pytest.raises(ValueError, match="optiontypes"):
        function(**args, **{values: np.ones(3)})


@pytest.mark.parametrize("function, values", [
    (vop.compute_bsm_vanilla_deltas_ttms, "vols_ttms"),
    (vop.compute_bsm_vegas_ttms, "vols_ttms"),
    (vop.compute_normal_deltas_ttms, "vols_ttms"),
    (vop.compute_normal_vegas_ttms, "vols_ttms"),
    (vop.infer_bsm_ivols_from_model_chain_prices, "model_prices_ttms"),
    (vop.infer_normal_ivols_from_chain_prices, "model_prices_ttms"),
])
def test_chain_lengths(function: Callable, values: str) -> None:
    """Check both expiry counts and the last expiry of an otherwise valid chain."""
    args = dict(ttms=np.array([0.25, 0.5]), forwards=np.full(2, 100.),
                strikes_ttms=List([STRIKES] * 3), optiontypes_ttms=List([CODES] * 2))
    if values == "model_prices_ttms":
        args["discfactors"] = np.full(2, DISCOUNT)
    args[values] = List([np.ones(3)] * 2)
    with pytest.raises(ValueError, match="strikes_ttms"):
        function(**args)
    args["strikes_ttms"] = List([STRIKES] * 2)
    args[values] = List([np.ones(3), np.ones(2)])
    with pytest.raises(ValueError, match=values):
        function(**args)


@pytest.mark.parametrize("normal", [False, True])
def test_chain_greeks(normal: bool) -> None:
    """Compare undiscounted chain Greeks with the scalar delta and vega."""
    vol = 5. if normal else 0.2
    delta = vop.compute_normal_delta if normal else vop.compute_bsm_vanilla_delta
    deltas = vop.compute_normal_deltas_ttms if normal else vop.compute_bsm_vanilla_deltas_ttms
    vegas = vop.compute_normal_vegas_ttms if normal else vop.compute_bsm_vegas_ttms
    args = dict(ttms=np.array([0.5]), forwards=np.array([100.]), strikes_ttms=List([STRIKES]),
                vols_ttms=List([np.full(3, vol)]), optiontypes_ttms=List([CODES]))
    _check(deltas(**args)[0], [delta(ttm=0.5, forward=100., strike=k, vol=vol, optiontype=str(q))
                               for k, q in zip(STRIKES, CODES)])
    if normal:
        expected = [np.sqrt(0.5) * vop.npdf((100. - k) / (vol * np.sqrt(0.5))) for k in STRIKES]
    else:
        expected = [vop.compute_bsm_vanilla_vega(ttm=0.5, forward=100., strike=k, vol=vol)
                    for k in STRIKES]
    _check(vegas(**args)[0], expected)


@pytest.mark.parametrize("normal", [False, True])
def test_delta_codes(normal: bool) -> None:
    """Only C, P, IC and IP have defined delta conventions."""
    codes = np.array(["C", "P", "IC", "IP"])
    if normal:
        scalar = vop.compute_normal_delta
        sliced = vop.compute_normal_slice_deltas
        vol = 5.
        hand = [0.0770766115, -0.9029233885, np.nan, np.nan]
        slice_hand = hand
        kwargs = dict(discfactor=DISCOUNT)
    else:
        scalar = vop.compute_bsm_vanilla_delta
        sliced = vop.compute_bsm_vanilla_slice_deltas
        vol = 0.2
        hand = [0.3840930645, -0.5959069355, 0., 0.]
        slice_hand = [0.3919316984, -0.6080683016, 0., 0.]
        kwargs = {}
    one = dict(ttm=0.5, forward=100., strike=105., vol=vol)
    many = dict(ttm=0.5, forward=100., strikes=np.full(4, 105.), vols=np.full(4, vol))
    actual = [scalar(optiontype=str(q), discfactor=DISCOUNT, **one) for q in codes]
    np.testing.assert_allclose(actual, hand, rtol=0, atol=1e-9)
    result = sliced(optiontypes=codes, **many, **kwargs)
    np.testing.assert_allclose(result, slice_hand, rtol=0, atol=1e-9)
    np.testing.assert_allclose(result, [scalar(optiontype=str(q), **one, **kwargs) for q in codes],
                               rtol=0, atol=1e-12)
    with pytest.raises(NotImplementedError, match="^optiontype$"):
        scalar(optiontype="X" if normal else "c", discfactor=DISCOUNT, **one)
    codes[1] = "X"
    with pytest.raises(NotImplementedError, match="^optiontype$"):
        sliced(optiontypes=codes, **many, **kwargs)


def test_intrinsic_delta_codes() -> None:
    """Preserve both BSM inverse limits at the strike."""
    args = dict(ttm=0., forward=100., strike=100., vol=0.2)
    assert vop.compute_bsm_vanilla_delta(optiontype="IC", **args) == 1.
    assert vop.compute_bsm_vanilla_delta(optiontype="IP", **args) == -1.
    with pytest.raises(NotImplementedError, match="^optiontype$"):
        vop.compute_bsm_vanilla_delta(optiontype="X", **args)
