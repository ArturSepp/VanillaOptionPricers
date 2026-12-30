"""Practical Bachelier workflows using annualised absolute normal volatility."""

from enum import Enum

import numpy as np

import vanilla_option_pricers as vop


class Locals(Enum):
    """Available local normal-volatility workflows."""

    EQUITY_FORWARD = 1
    NEGATIVE_RATE_SLICE = 2
    ALL_WORKFLOWS = 3


def run_equity_forward_example() -> None:
    """Convert a relative normal quote, then price and invert one call."""
    forward = 100.0
    strike = 102.0
    ttm = 0.5
    discfactor = 0.98

    relative_normal_vol = 0.05
    absolute_normal_vol = relative_normal_vol * forward
    price = vop.compute_normal_price(
        forward=forward,
        strike=strike,
        ttm=ttm,
        vol=absolute_normal_vol,
        discfactor=discfactor,
        optiontype="C",
    )
    discounted_delta = vop.compute_normal_delta(
        ttm=ttm,
        forward=forward,
        strike=strike,
        vol=absolute_normal_vol,
        optiontype="C",
        discfactor=discfactor,
    )
    implied_vol = vop.infer_normal_implied_vol(
        forward=forward,
        ttm=ttm,
        strike=strike,
        given_price=price,
        discfactor=discfactor,
        optiontype="C",
    )

    target_forward_delta = 0.25
    delta_strike = vop.compute_normal_delta_to_strike(
        ttm=ttm,
        forward=forward,
        delta=target_forward_delta,
        vol=absolute_normal_vol,
    )
    recovered_forward_delta = vop.compute_normal_delta(
        ttm=ttm,
        forward=forward,
        strike=delta_strike,
        vol=absolute_normal_vol,
        optiontype="C",
        discfactor=1.0,
    )

    if abs(implied_vol - absolute_normal_vol) > 1e-7:
        raise RuntimeError("Equity-style normal-volatility inversion failed")
    if abs(recovered_forward_delta - target_forward_delta) > 1e-12:
        raise RuntimeError("Normal forward-delta strike conversion failed")

    print("equity_forward_example")
    print(
        f"relative_normal_vol={relative_normal_vol:.4%} "
        f"absolute_normal_vol={absolute_normal_vol:.6f}"
    )
    print(
        f"call_price={price:.8f} discounted_delta={discounted_delta:.8f} "
        f"implied_vol={implied_vol:.8f}"
    )
    print(
        f"target_forward_delta={target_forward_delta:.4f} "
        f"strike={delta_strike:.8f} recovered_delta={recovered_forward_delta:.8f}"
    )


def run_negative_rate_slice_example() -> None:
    """Mark and invert an OTM option slice when the forward rate is negative."""
    forward = -0.0025
    ttm = 2.0
    discfactor = 0.985
    strikes = np.array([-0.0150, -0.0100, -0.0050, 0.0000, 0.0050, 0.0100])
    absolute_normal_vols = np.array([0.0090, 0.0085, 0.0080, 0.0078, 0.0080, 0.0085])
    option_types = np.where(strikes < forward, "P", "C")

    prices = vop.compute_normal_slice_prices(
        ttm=ttm,
        forward=forward,
        strikes=strikes,
        vols=absolute_normal_vols,
        optiontypes=option_types,
        discfactor=discfactor,
    )
    deltas = vop.compute_normal_slice_deltas(
        ttm=ttm,
        forward=forward,
        strikes=strikes,
        vols=absolute_normal_vols,
        optiontypes=option_types,
        discfactor=discfactor,
    )
    discounted_vegas = discfactor * vop.compute_normal_slice_vegas(
        ttm=ttm,
        forward=forward,
        strikes=strikes,
        vols=absolute_normal_vols,
        optiontypes=option_types,
    )
    implied_vols = vop.infer_normal_ivols_from_slice_prices(
        ttm=ttm,
        forward=forward,
        discfactor=discfactor,
        strikes=strikes,
        optiontypes=option_types,
        model_prices=prices,
    )

    max_iv_error = float(np.max(np.abs(implied_vols - absolute_normal_vols)))
    parity_strike = 0.0
    call = vop.compute_normal_price(
        forward=forward,
        strike=parity_strike,
        ttm=ttm,
        vol=0.0080,
        discfactor=discfactor,
        optiontype="C",
    )
    put = vop.compute_normal_price(
        forward=forward,
        strike=parity_strike,
        ttm=ttm,
        vol=0.0080,
        discfactor=discfactor,
        optiontype="P",
    )
    parity_error = float(call - put - discfactor * (forward - parity_strike))

    if max_iv_error > 2e-7:
        raise RuntimeError(f"Rate-slice implied-volatility recovery failed: {max_iv_error}")
    if abs(parity_error) > 1e-12:
        raise RuntimeError(f"Bachelier put-call parity failed: {parity_error}")

    print("negative_rate_slice_example")
    print(f"forward={forward:.6f} ttm={ttm:.2f} discfactor={discfactor:.6f}")
    print("strikes=" + np.array2string(strikes, precision=6))
    print("option_types=" + str(option_types.tolist()))
    print("absolute_normal_vols=" + np.array2string(absolute_normal_vols, precision=6))
    print("prices=" + np.array2string(prices, precision=8))
    print("discounted_deltas=" + np.array2string(deltas, precision=8))
    print("discounted_vegas=" + np.array2string(discounted_vegas, precision=8))
    print(f"max_iv_error={max_iv_error:.3e} parity_error={parity_error:.3e}")


def run_local(local: Locals) -> None:
    """Run the selected normal-volatility workflow."""
    if local in (Locals.EQUITY_FORWARD, Locals.ALL_WORKFLOWS):
        run_equity_forward_example()
    if local == Locals.ALL_WORKFLOWS:
        print()
    if local in (Locals.NEGATIVE_RATE_SLICE, Locals.ALL_WORKFLOWS):
        run_negative_rate_slice_example()


if __name__ == "__main__":
    run_local(local=Locals.ALL_WORKFLOWS)
