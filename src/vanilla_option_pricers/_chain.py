"""Adapt Python option-chain inputs before Numba infers the kernel signature."""

from functools import wraps

from numba.extending import register_jitable
from numba.typed import List


@register_jitable
def _typed_slices(slices):
    """Keep typed containers and reuse each array when converting an outer Python list."""
    return List(slices) if isinstance(slices, list) else slices


def _chain_iv_inputs(kernel):
    """Avoid reflected lists in Python calls and support calls from compiled code."""
    @register_jitable
    @wraps(kernel, updated=())
    def solve(ttms, forwards, discfactors, strikes_ttms, optiontypes_ttms, model_prices_ttms):
        return kernel(
            ttms, forwards, discfactors,
            _typed_slices(strikes_ttms),
            _typed_slices(optiontypes_ttms),
            _typed_slices(model_prices_ttms),
        )

    return solve
