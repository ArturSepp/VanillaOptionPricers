---
myst:
  html_meta:
    description: >-
      Price a Black option in units of the underlying coin, recover implied volatility and
      compute the premium-adjusted forward delta in Python.
---

# Inverse-option normalisation

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-08-16](https://github.com/ArturSepp/VanillaOptionPricers/commit/3ca1ad578ae13f4452a50e905429ae9f48082154)*

Implemented in [VanillaOptionPricers](https://github.com/ArturSepp/VanillaOptionPricers).
Software citation: [CITATION.cff](https://github.com/ArturSepp/VanillaOptionPricers/blob/main/CITATION.cff).

<a id="inverse-option-normalization"></a>

For a premium quoted in the underlying coin, use `compute_bsm_inverse_price`.
Pass that quote directly to `infer_bsm_implied_vol_from_inverse_price`. Use
`compute_bsm_premium_adjusted_delta` for the hedge net of the premium.
These functions use the forward numeraire and take no discount factor.
The labels `IC` and `IP` alone select payoff branches in the vanilla pricers.

## Paper convention and required conversion

Lucic and Sepp, *Valuation and Hedging of Cryptocurrency Inverse Options*, Quantitative Finance
24(7), 851-869 (2024), defines the coin payoffs in Eq. (2):

$$
r_C(S_T)=\frac{(S_T-K)^+}{S_T}, \qquad
r_P(S_T)=\frac{(K-S_T)^+}{S_T}.
$$

Equation (8) values that payoff under the inverse measure. The change-of-numeraire result in
Eq. (10) is the operational conversion

$$
V_t^{currency}=S_t\,\widetilde V_t^{coin}.
$$

Equation (12) gives the premium-adjusted hedge in inverse-futures contract units:

$$
\widetilde\Delta_t=\Delta_t-\frac{V_t^{currency}}{S_t}.
$$

For the paper's futures-based Black convention, Eq. (13) is the regular currency value
$P(t,T)[F_tN(d_1)-KN(d_2)]$. The paper sets $S_t=P(t,T)F_t$, so the same coin quote can be
normalised in either consistent representation:

| Representation | Before pricing or IV | Convert package price back to coin |
|---|---|---|
| Forward numeraire, `discfactor=1.0` | `regular_value = forward * coin_quote` | `coin_quote = regular_value / forward` |
| Discounted currency value | `regular_value = spot * coin_quote` | `coin_quote = regular_value / spot` |

In the second row, `forward`, `spot`, and `discfactor` must follow one caller-owned carry model;
the paper's Black setup uses `spot = discfactor * forward`. Do not multiply a coin quote by spot
and then also treat it as the undiscounted forward-numeraire value.

## Executed forward-numeraire workflow

Consider a seven-day call with forward and strike both 50,000 and annualised
lognormal volatility of 60%. The regular value below uses a discount factor
of one. The final two checks apply Eqs. (10) and (12) by hand.

```python
import vanilla_option_pricers as vop

forward = 50_000.0
terms = dict(forward=forward, strike=50_000.0, ttm=7 / 365, optiontype="C")
vol = 0.60
coin = vop.compute_bsm_inverse_price(vol=vol, **terms)
implied = vop.infer_bsm_implied_vol_from_inverse_price(given_price=coin, **terms)
adjusted = vop.compute_bsm_premium_adjusted_delta(vol=vol, **terms)

regular = vop.compute_bsm_vanilla_price(vol=vol, discfactor=1.0, **terms)
black = vop.compute_bsm_vanilla_delta(vol=vol, discfactor=1.0, **terms)
by_hand = black - regular / forward
assert abs(coin - regular / forward) < 1e-12
assert abs(adjusted - by_hand) < 1e-12
print(f"regular_value={regular:.8f} coin_quote={coin:.10f} iv={implied:.10f}")
print(f"black_delta={black:.8f} premium_adjusted={adjusted:.8f} by_hand={by_hand:.8f}")
```

```text
regular_value=1656.94841776 coin_quote=0.0331389684 iv=0.6000000000
black_delta=0.51656948 premium_adjusted=0.48343052 by_hand=0.48343052
```

The premium funds part of the call hedge. For $s=\sigma\sqrt{T}$,
$d_2=\log(F/K)/s-s/2$ and $\phi=+1$ for a call or $-1$ for a put, the
closed form is $\phi(K/F)N(\phi d_2)$. Here $N$ is the standard normal
distribution function.

## What `IC` and `IP` actually change

| Function or branch | `C` and `P` | `IC` and `IP` |
|---|---|---|
| Vanilla BSM and normal prices | Ordinary call and put | Same price in forward-price units |
| Vanilla implied volatility | Invert the regular price | Same inversion, including parity removal of intrinsic value |
| BSM vanilla delta with positive maturity and volatility | Discounted forward delta with the supplied discount factor | Zero |
| BSM vanilla delta at the intrinsic limit | Raw call or put limit | Same limit |
| Normal scalar and slice delta | Normal forward delta | NaN |
| BSM and normal theta, BSM digitals | Call and put branches | Same branches |
| Explicit coin price, coin IV and premium-adjusted delta | Call and put in the forward numeraire | Same results |

Unknown codes raise `NotImplementedError("optiontype")` in the vanilla deltas and
the explicit coin functions. Slice and chain calls inherit the delta conventions.
Vega and gamma are independent of option type.

## Independent paper and model cross-check

The normalisation above was checked against the
[published article](https://doi.org/10.1080/14697688.2024.2364804) and its
[SSRN record](https://ssrn.com/abstract=4606748), using payoff Eq. (2), inverse valuation Eq. (8),
value conversion Eq. (10), hedge Eq. (12), and Black value Eq. (13).

The independent `stochvolmodels` implementation keeps the missing responsibilities explicit:

- its [Monte Carlo payoff branch](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/utils/mc_payoffs.py#L74-L86)
  divides `IC`/`IP` terminal payoffs by terminal spot;
- its [log-SV simulation](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/pricers/logsv_pricer.py#L1032-L1045)
  changes the drift under the inverse measure; and
- its [Fourier payoff path](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/utils/mgf_pricer.py#L193-L221)
  has separate spot- and inverse-measure transforms.

`vanilla-option-pricers` deliberately does none of those stochastic-model operations. Use
`stochvolmodels` when the task requires stochastic-volatility valuation rather than a normalised
Black/Bachelier kernel.

See the [pricing guide](pricing_and_greeks.md), [implied-volatility guide](implied_volatility.md),
[API inventory](api.md), and
[BSM source](https://github.com/ArturSepp/VanillaOptionPricers/blob/main/src/vanilla_option_pricers/black_scholes.py).
