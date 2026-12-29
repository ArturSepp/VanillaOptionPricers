## Python environment (mandatory)

- On this Windows workspace, always use **uv-managed Python 3.12** to create or repair
  environments, including build and test environments. Never use a Codex runtime, system
  Python, the `py` launcher or a bare `python` command as the base interpreter.
- In PowerShell set
  `$base = Join-Path $env:APPDATA 'uv\python\cpython-3.12-windows-x86_64-none\python.exe'`.
  If missing, run `uv python install 3.12` and recheck. If uv is off PATH, use
  `C:\Python\ArturSepp312\Scripts\uv.exe`. Stop if the managed runtime is unavailable.
- Keep environments under `C:\Python`. Never create, use or install into an environment in
  OneDrive. Report any existing OneDrive environment for removal.
- If the environment is missing, run `& $base -m venv C:\Python\VanillaOptionPricers312` before
  invoking any setup helper that requires the environment to exist.
- For repairs, back up `pyvenv.cfg` and the launchers. Preserve installed packages. For a
  standard Python 3.12 venv run `& $base -m venv --upgrade --without-pip C:\Python\VanillaOptionPricers312`.
  For a uv-created 3.12 environment (`uv =` in `pyvenv.cfg`), update only `home` to the
  directory returned by `Split-Path -Parent $base`. Preserve uv's launchers and settings.
- After creation or repair, run the environment's `Scripts\python.exe` with
  `-I -B -c "import encodings, sys; print(sys.version, sys.prefix, sys.base_prefix)"`.
  Verify Python 3.12, the intended environment and the managed base directory before proceeding.
- Use `C:\Python\VanillaOptionPricers312\Scripts\python.exe` for Python, tests, lint and package installation.
  Before any uv project command, set `$env:UV_PROJECT_ENVIRONMENT = 'C:\Python\VanillaOptionPricers312'`
  in the same shell. Never let uv create a checkout-local `.venv`. For `uv pip`, pass
  `--python C:\Python\VanillaOptionPricers312\Scripts\python.exe`.
- Run standard portfolio tasks through
  `& "$env:USERPROFILE\OneDrive\analytics\my_github\ArturSepp\scripts\repo_governance\Invoke-Repo.ps1" -Task verify`.
  Use `-Task check` or `-Task test` for a narrower run. The launcher selects this repository's
  external interpreter and routes generated state to C:.

<!-- BEGIN PRIVATE CI -->
## Local verification and private CI

- Run focused checks locally while editing. Before an authorised push, run the repository's
  local verification (use `Invoke-Repo.ps1 -Task verify` where registered). Batch related,
  verified commits into one push per milestone. Keep unrelated changes separate.
- The $12 monthly GitHub Free compute allowance is shared across each billing owner's
  private repositories. Keep paid usage at $0 with the spending limit enabled.
  Keep standard public CI intact. It does not consume this allowance.
- Before triggering private CI, check the owner's remaining allowance against the estimated
  cost of all jobs, using recent runtimes and accounting for runs in flight.
  Reserve room for required checks. Defer optional runs if usage is unknown. When the
  remaining allowance cannot cover a run, continue locally and report CI as pending
  until the allowance resets.
- Check the exact commit for queued, running or successful checks before dispatching.
  Avoid duplicate runs and empty trigger commits. Diagnose failures locally and retry
  only affected jobs when possible. Retry a billing failure only after the block clears.
- Preserve required PR, packaging and release checks. Report local results separately
  from hosted CI. Never bypass checks, enable paid usage or change repository visibility
  to work around a limit.
<!-- END PRIVATE CI -->

<!-- BEGIN ENVIRONMENT REUSE -->
## Environment reuse and cleanup on Windows

- Reuse `C:\Python\VanillaOptionPricers312` across branches, worktrees, tests, examples,
  documentation and retries. Check `sys.prefix` and the imported source path. Never
  repoint a shared editable install to another checkout. Use a fresh process or output
  directory for repeat runs. Do not create persistent environments per stage or task.
- Preserve explicitly required paper, production, candidate and rollback environments.
  Historical run instructions do not authorise recreating them. Never replace a missing
  production environment with a different version. Follow its qualification procedure.
- For a required clean install, use approved inputs locally or in an existing CI job.
  Locally use at most one temporary `C:\Python\VanillaOptionPricersCheck312`. Run independent profiles
  sequentially from empty installs. Keep all existing test and isolation requirements.
  Never nest environments or accumulate package copies inside an existing environment.
- If the temporary path is occupied, report it and stop that check. Never choose another
  name or clear a pre-existing path. Set `UV_PROJECT_ENVIRONMENT` to the exact target
  and use its explicit interpreter. Save versions, artifact hashes and results before cleanup.
- In `finally` restore prior settings and remove only the temporary installation created by
  this run, including on failure. First verify ownership, the resolved absolute path, absence
  of links or junctions that could redirect deletion, and that no process is using it.
  Preserve shared caches. Removing any pre-existing environment needs explicit approval.
- Compare `C:\Python` before and after installation or release work. Report any residue.
  A completed check leaves no new temporary environment, package tree or build directory.
<!-- END ENVIRONMENT REUSE -->

<!-- BEGIN LOCAL RUNNERS -->
## Local Python runners (mandatory)

- Every local runner, including research scripts, backtests, diagnostics, examples and
  paper replication scripts, must define `class Locals(Enum)` and `run_local(local: Locals)`.
  This applies in every directory, even for a single case. Keep any additional parameters.
- The `if __name__ == '__main__':` guard must contain only a direct call to
  `run_local(local=Locals.<CASE>)` with an explicit enum member. Preserve the user's selected
  case and settings when editing. Put any run-all logic inside the dispatcher.
- Never replace `Locals` or `run_local` with `main()`, wrap the local entry point in `main()`,
  or route it through a command-line parser. If a CLI is needed, keep it separate and
  have it call `run_local(local=...)`.
<!-- END LOCAL RUNNERS -->

# AGENTS.md

Guidance for AI coding agents working in the **VanillaOptionPricers** repository.

## OSS documentation standard

- Before creating or substantively revising reader-facing documentation, read the
  [shared OSS documentation standard](https://github.com/ArturSepp/ArturSepp/blob/main/docs/documentation_standard.md).
  It owns the common layout, author/date attribution, portable Markdown mathematics,
  references, reproducible figures, and review requirements.
- Apply this repository's API, docstring, data, build, and validation conventions alongside
  that guide. Keep package-specific procedures here or in the local documentation supplement;
  update common rules in the shared guide instead of maintaining another copy.
- Linking the standard does not mark legacy pages migrated or reviewed. Preserve explicit
  pending work and record checks actually performed.
- In README.md the attribution block follows the Documentation line. Each human-authored
  page uses the linked Artur Sepp author/date header followed by the repository and software-citation
  block shown in `docs/api.md`. Link to `https://github.com/ArturSepp/VanillaOptionPricers` and
  its `blob/main/CITATION.cff` file using ordinary Markdown links.
- Each First recorded date uses that page's earliest verified committer date and links its full
  commit SHA, following renames and earlier source formats. Confirm that the commit contains
  the source. A new uncommitted page keeps the author-only byline until commit evidence exists.

## Project overview

`vanilla-option-pricers` provides fast, vectorised pricers and implied volatility
fitters for vanilla options under the Black-Scholes-Merton and Bachelier (normal)
models. Explicit BSM coin prices, inverse IV and premium-adjusted deltas use the forward
numeraire. The existing `IC`/`IP` price branches retain regular units. Scalar kernels and
slice/grid/chain helpers are `numba`-compiled, while five convenience wrappers use
`numpy.vectorize`. The only runtime dependencies are numpy and numba.

The design goal is minimalism and speed inside calibration loops and surface fitters —
it is deliberately not a derivatives framework. Distribution name
`vanilla-option-pricers`; import name `vanilla_option_pricers`. Licensed MIT
(`LICENSE.txt`).

## Ecosystem position

This package is one of ten public Python libraries maintained at
[github.com/ArturSepp](https://github.com/ArturSepp). Check the owning package before
adding a capability or copying code between repositories.

| Package | Repository | Purpose |
|---|---|---|
| `qis` | QuantInvestStrats | performance analytics, backtesting, and factsheet reporting |
| `optimalportfolios` | OptimalPortfolios | portfolio construction and rolling backtesting |
| `factorlasso` | FactorLasso | sparse factor-model estimation |
| `bbg-fetch` | BloombergFetch | Bloomberg data in pandas DataFrames |
| `stochvolmodels` | StochVolModels | stochastic-volatility pricing and calibration |
| `trendfollowing` | TrendFollowingSystems | closed-form trend-following analytics |
| `privateassets` | PrivateAssets | multi-factor PME for private assets |
| `goal-based-allocation` | GoalBasedAllocation | goal-based allocation under regime-switching jump-diffusions |
| `vanilla-option-pricers` | VanillaOptionPricers | Numba-vectorised BSM and Bachelier pricing |
| `option-chain-analytics` | OptionChainAnalytics | point-in-time option-chain data and queries |

Core dependency edges: `optimalportfolios` consumes `qis` and `factorlasso`;
`trendfollowing` and `privateassets` consume `qis`; `stochvolmodels` consumes
`vanilla-option-pricers`; `option-chain-analytics` consumes `qis` and
`vanilla-option-pricers`. The remaining packages have no core stack dependencies.

Optional edges: PrivateAssets' `factors` extra adds `factorlasso`; StochVolModels'
`research` extra adds `qis` and `option-chain-analytics`; OCA's `bloomberg` and `all`
extras add `bbg-fetch`. Core imports must work without optional dependencies.
OCA never imports StochVolModels or the private SigmaStrats consumer. Exact
maintainer-tool exceptions are recorded in `.github/stack-policy.json`; they do
not authorise adding those dependencies to core or importing them at package root.

## Repository layout

```
src/vanilla_option_pricers/
  __init__.py              package-root public exports
  black_scholes.py         BSM pricing, inverse quotes, Greeks and implied volatility
  bachelier.py             normal pricing, Greeks and implied volatility
  _black.py                normalised Black pricing and inversion
  _black_special.py        special functions for stable tail calculations
  _chain.py                Python and Numba chain IV input adapters
  utils.py                 shared numerical helpers
  tests/
    _numerical_reference.py
    test_bachelier.py, test_black_scholes.py, test_inverse_quotes.py
    test_chain_inputs.py, test_input_contracts.py, test_numerical_stability.py
    test_utils.py, test_numba_decorators.py, test_module_layout.py
    test_docs_site.py, test_docs_sitemap.py, test_docs_snippets.py
    test_colab_quickstart.py
docs/                      MyST task guides and generated Sphinx API reference
examples/
  getting_started/         offline pricing and normal volatility workflows
  performance/             manual timing diagnostics
notebooks/                 Colab mirror of the authoritative pricing and IV script
scripts/                   independent numerical reference generator
```

## Commands

```bash
uv sync --locked --group test
uv run --no-sync pytest                              # correctness checks, as CI runs them
python examples/performance/bsm_speed.py             # optional local timing diagnostic
uv run --locked --only-group lint ruff check src/vanilla_option_pricers/ examples/
```

Pytest's configured `testpaths` points at `src/vanilla_option_pricers/tests/`. Supported Python
is >= 3.10. CI runs the correctness suite on Python 3.10 - 3.14 under Ubuntu and Python 3.12
under Windows and macOS. Root `examples/` is repository-only and excluded from the wheel.

## Conventions

- Use NumPy-style docstrings. The API reference renders them with autodoc and Napoleon.
- Use keyword arguments for package calls in documentation and examples
  (`tests/test_docs_snippets.py`). The single argument of `ncdf` or `npdf` may be positional.
- Every `@njit` and `@vectorize` in package code carries `cache=True` and none carries
  `fastmath` (`tests/test_numba_decorators.py`). Leave `@register_jitable` unchanged.
  Empty the project Numba cache after editing `_black.py`, `_black_special.py` or `utils.py`.
  Numba can reuse a caller after a callee in another file changes.
- The chain IV exports are Python wrappers callable from `@njit`. Their Numba dispatchers
  are available via `__wrapped__`.
- Line length 100 (`ruff`, rules `E`, `F`, `W`).
- `pyproject.toml` contains narrow per-file waivers for pre-existing lint debt in the unchanged
  numerical modules and package re-exports. Do not expand those waivers for new code.
- Scalar pricing functions are Numba dispatchers. Explicit slice, grid, and chain helpers use
  compiled loops over aligned arrays; five `*_vector` conveniences use `numpy.vectorize`.
- Option type selection is by the string codes `C`, `P`, `IC`, and `IP`; there is no exported
  option-type enum.
- Do not promise arbitrary broadcasting. Scalar functions, `numpy.vectorize` wrappers, aligned
  slice/grid arrays, and per-expiry chain containers are distinct public paths.
- There is no object model, calendar handling, or pandas integration.
- Repository examples define a `Locals` enum and a `run_local(local=...)` dispatcher. Their
  `__main__` guards contain only that call with one explicit enum member.
- New functionality should come with a numerical check against a reference value or
  against put-call parity.

## Constraints — do not do these

- Do not add runtime dependencies. numpy and numba only — in particular, do not import
  `scipy` (for example for root finding in the implied volatility fitters) or `pandas`.
  The two-dependency footprint is the reason this package exists.
- Do not add American, exotic, or path-dependent payoffs, term structures, settlement
  conventions, or stochastic volatility. Those belong in `stochvolmodels`.
- Do not introduce Python-level loops over strikes or expiries in place of vectorised
  operations.
- Do not wrap the functions in classes; the API is deliberately function-based.

## Repository-specific agent artefacts

<!-- ===== SHARED AGENT CORE (standalone variant) — begin =====
     Generated from SHARED_AGENT_CORE.md in the maintainer's project knowledge. Do not hand-edit
     between these markers — propose the change to the maintainer instead. Variants: builder
     (qis) / consumer / standalone. Centred EW variance from agent core v1.9.
     Last synced 2026-12-29, agent core v1.8; scoped VanillaOptionPricers amendment -->

## Domain invariants

- **EW variances follow one convention.** Centre on the weighted mean at the estimation
  date, normalise the weights by their actual sum and divide the weighted sum of squares
  by `W - Q / W`. The rule covers a variance, a covariance and the residual variance that
  enters a covariance `B F B' + D` built with the same fitted loadings: the loadings
  already carry the noise that the fit absorbed, so a deduction for fitted slopes counts
  it twice. A divisor `W - h` with the weighted hat trace, or an effective-dof divisor,
  estimates the error variance for standard errors and GLS weights only. The centred
  estimate equals `pandas.ewm().var()` and `.cov()`. Subtracting `qis.compute_ewm(x)` from
  `x` and then taking a second moment understates a variance by `(N-1)^2 / (N (N+1))` and
  is not used. Betas and correlations do not depend on the level.
- Conventions are stated, never implied: volatility quotation, rate and dividend conventions,
  annualisation. One convention per concept across the stack — if this package and a sibling
  disagree, that is a bug to report, not a difference to accommodate.

## Dependency surface

This package is standalone: it imports nothing from the stack, and its two-dependency runtime
surface — numpy, numba — is the reason it exists. Ask before adding any dependency.

**Never invent a symbol.** Set `$py` to the repository’s Python executable.
This package has no root `__all__`. The command below prints the path to `__init__.py`.
Follow its re-exports to check a name. If the package adds `__all__`, the command lists it.
`& $py -c "import vanilla_option_pricers as p; print(getattr(p, '__all__', p.__file__))"`
Check keyword arguments against the callable’s signature. Report missing symbols
before writing code that depends on them.

## Verification loop

- Plan → patch → verify. Name the verification command and its result when proposing a patch.
- A second pass is mandatory where a plausible patch can be numerically wrong and still run
  clean: pricing formulas, implied-volatility inversion, greeks. Put-call parity and reference
  values are the checks computed a different way — verify against them and say so.
- Prove a new test fails before trusting that it passes: reintroduce the defect, watch it fail,
  restore.

## Escalation and scope

- Stop and propose before proceeding when a change would exceed roughly five files, alter a
  public signature, or touch a numerical path.
- Never change numerical results, random seeds, or computed values unless the change is the
  request.
- A public-signature change carries a `CHANGELOG.md` entry and a version bump in the same
  change. Removing a keyword argument from a function taking `**kwargs` is a silent break — the
  caller's keyword is swallowed and nothing raises. Treat it as breaking.
- Do not refactor beyond the requested scope. Propose the wider change; do not perform it.

## Concurrent sessions

More than one agent or session may work on this checkout at the same time, so a file can change
between your read of it and your write.

- Re-read a file from disk immediately before editing it. Never write a file from an earlier
  read: a whole-file write from a stale copy silently reverts another session's work.
- Prefer minimal anchored edits over whole-file replacement. If the on-disk content is not what
  you expected, stop and reconcile your change onto the current content rather than overwrite.

## Agent-generated artifacts

All agent-generated roadmaps, execution plans, audits, reports, handoffs, and other working
outputs live under the repository-root `agents/` directory, which is local and ignored by Git.
Never create `ROADMAP_*.md`, `Claude outputs/`, `Codex outputs/`, or similar agent-output
artifacts at the repository root. Name feature roadmaps `agents/ROADMAP_<feature>.md`. An
execution request names the file and stage. A stage is complete when its stated verification
command passes; its out-of-scope list is binding.

<!-- ===== SHARED AGENT CORE — end ===== -->

## Release checklist

A release touches three version locations. All three must agree:

1. `version` in `pyproject.toml`
2. `version` and `date-released` in `CITATION.cff`
3. the software BibTeX entry in `README.md` (if it pins a version)

For an authorized publication: commit, tag that exact main-reachable commit as
`v<version>`, then build, verify and publish its artifacts. Frequent PyPI updates are
supported. A GitHub Release page is optional and created only when requested; it is not
required for a local build, pip installation or routine package publication. Development
versions on main may be ahead of PyPI. Do not publish or bump a version for unrelated work.

### Retire the temporary `stable` branch at the next release

The `stable` branch at `e7dad41` serves the 2.4.0 documentation fixes and overrides
automatic tag tracking on Read the Docs. Leave `v2.4.0` unchanged.

1. After pushing the next stable release tag, confirm its commit includes `e7dad41`.
   Fetch from `origin` and check `git rev-list --count main..origin/stable` and
   `git rev-list --count main..stable`. If either branch has unique commits, stop
   and preserve them before deleting anything.
2. With explicit approval, delete the `stable` branch on `origin` and locally.
   Confirm both branches are gone and let Read the Docs synchronise versions.
3. Verify that Read the Docs automatically selected the new tag. The
   [stable version API](https://app.readthedocs.org/api/v3/projects/vanillaoptionpricers/versions/stable/)
   must report `type` as `tag`, `ref` as `v<version>` and `identifier` equal to
   `git rev-parse 'v<version>^{commit}'`.
4. Confirm the new `stable` build succeeds at that commit. Check the release snapshot
   in `/en/stable/package_comparison.html` and the `# Version:` header in
   `/en/stable/objects.inv` against the new release. Report any mismatch.

## Known issues

No Python 3.14 compatibility exclusion is active. The installed package uses the standard
`src/vanilla_option_pricers/` layout; repository-only examples live under root `examples/`.
