"""Chain inversion accepts Python and Numba containers without list reflection."""

import numpy as np
import pytest
from numba import njit
from numba.typed import List

from vanilla_option_pricers import (
    compute_bsm_vanilla_slice_prices,
    compute_normal_slice_prices,
    infer_bsm_ivols_from_model_chain_prices,
    infer_normal_ivols_from_chain_prices,
)


@pytest.mark.filterwarnings("error::numba.core.errors.NumbaPendingDeprecationWarning")
@pytest.mark.parametrize(
    "price, solve",
    [
        (compute_bsm_vanilla_slice_prices, infer_bsm_ivols_from_model_chain_prices),
        (compute_normal_slice_prices, infer_normal_ivols_from_chain_prices),
    ],
)
def test_chain_inversion_accepts_python_and_typed_lists(price, solve):
    """Ragged slices give the same implied vols from Python and compiled callers."""
    ttms = np.array([0.25, 1.0])
    forwards = np.array([1.0, 1.1])
    discounts = np.array([0.99, 0.96])
    strikes = [np.array([0.95, 1.05]), np.array([1.0, 1.1, 1.2])]
    codes = [np.array(["P", "C"]), np.array(["P", "C", "C"])]
    vols = [np.array([0.25, 0.21]), np.array([0.28, 0.24, 0.23])]
    prices = [
        price(t, f, k, v, c, d)
        for t, f, k, v, c, d in zip(ttms, forwards, strikes, vols, codes, discounts)
    ]

    @njit
    def compiled(t, f, d, k, c, p):
        return solve(t, f, d, k, c, p)

    plain = solve(ttms=ttms, forwards=forwards, discfactors=discounts,
                  strikes_ttms=strikes, optiontypes_ttms=codes, model_prices_ttms=prices)
    mixed = solve(ttms, forwards, discounts, List(strikes), List(codes), prices)
    typed = compiled(ttms, forwards, discounts, List(strikes), List(codes), List(prices))

    assert isinstance(plain, List)
    assert len(plain) == len(mixed) == len(typed) == len(vols)
    for i, expected in enumerate(vols):
        np.testing.assert_allclose(plain[i], expected, rtol=0.0, atol=2e-7)
        np.testing.assert_array_equal(plain[i], mixed[i])
        np.testing.assert_array_equal(plain[i], typed[i])
