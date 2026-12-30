"""Check Numba compilation options and first-call effects in the pricing modules.

Use fresh processes for call-order checks. Numerical accuracy is covered separately.
"""

import ast
import os
from pathlib import Path
import subprocess
import sys
from collections.abc import Iterator


def _decorators() -> Iterator[tuple[str, dict[str, ast.expr]]]:
    """Read both bare and parameterised decorators in the package source."""
    for path in Path(__file__).resolve().parents[1].glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            for decorator in node.decorator_list:
                call = decorator if isinstance(decorator, ast.Call) else None
                func = call.func if call else decorator
                name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
                if name in {"njit", "vectorize"}:
                    options = {kw.arg: kw.value for kw in call.keywords} if call else {}
                    yield f"{path.name}:{node.name}", options


def test_no_fastmath() -> None:
    """A caller's fastmath setting can propagate into a compiled callee."""
    decorators = list(_decorators())
    assert decorators
    assert not [name for name, options in decorators if "fastmath" in options]


def _run(script: str, tmp_path: Path) -> None:
    """Isolate compilation from the calling process and the machine cache."""
    subprocess.run([sys.executable, "-B", "-c", script], check=True,
                   env={**os.environ, "NUMBA_CACHE_DIR": str(tmp_path)})


def test_normal_nan_after_slice(tmp_path: Path) -> None:
    """A missing volatility must still propagate after the first slice."""
    _run("""
import numpy as np
import vanilla_option_pricers as vop

vop.compute_normal_slice_prices(ttm=0.5, forward=100., strikes=np.array([90.]),
                                vols=np.array([5.]), optiontypes=np.array(["C"]))
price = vop.compute_normal_price(forward=100., strike=90., ttm=0.5, vol=np.nan)
assert np.isnan(price), price
""", tmp_path)


def test_cache_enabled() -> None:
    """Every pricing-module dispatcher and ufunc must opt into disk caching."""
    decorators = list(_decorators())
    assert decorators
    assert not [name for name, options in decorators
                if getattr(options.get("cache"), "value", None) is not True]


def test_cross_process_cache_hits(tmp_path: Path) -> None:
    """A second interpreter loads each requested signature without a cache miss."""
    script = """
import os
from pathlib import Path

import numpy as np
import vanilla_option_pricers as vop

marker = Path(os.environ["NUMBA_CACHE_DIR"]) / "first_run"
args = dict(forward=100., strike=100., ttm=0.5, optiontype="C", discfactor=0.98)
price = vop.compute_bsm_vanilla_price(vol=0.2, **args)
vop.infer_bsm_implied_vol(given_price=price, **args)
vop.compute_normal_price(vol=5., **args)
strikes = np.array([100.])
codes = np.array(["C"])
prices = vop.compute_bsm_vanilla_slice_prices(ttm=0.5, forward=100., strikes=strikes,
                                             vols=np.array([0.2]), optiontypes=codes,
                                             discfactor=0.98)
solve = vop.infer_bsm_ivols_from_model_chain_prices
solve(ttms=np.array([0.5]), forwards=np.array([100.]), discfactors=np.array([0.98]),
      strikes_ttms=[strikes], optiontypes_ttms=[codes], model_prices_ttms=[prices])
if marker.exists():
    for dispatcher in (vop.compute_bsm_vanilla_price, vop.infer_bsm_implied_vol,
                       vop.compute_normal_price, vop.compute_bsm_vanilla_slice_prices,
                       solve.__wrapped__):
        stats = dispatcher.stats
        assert sum(stats.cache_hits.values()) >= 1, (dispatcher, stats)
        assert not sum(stats.cache_misses.values()), (dispatcher, stats)
    marker.unlink()
else:
    marker.touch()
"""
    _run(script, tmp_path)
    assert (tmp_path / "first_run").exists()
    _run(script, tmp_path)
    assert not (tmp_path / "first_run").exists()
