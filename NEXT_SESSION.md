# NEXT_SESSION

## Last completed (session 13, 2026-11-28)
**T-052 resolved.** RC1's layout model lost `page_number` (0/27) because pixel-mean cross-entropy gives a ≈24-pixel class ≈0.004% of the gradient, so training from scratch never learns it.
- Proven with overfit traces (`scripts/layout_overfit_trace.py`).
- Recipe fix: `data.loss_reduction: pixel_plus_class_mean` with `data.class_mean_mix: 0.2`, chosen on validation.
- Held-out test: page_number **0.963** (RC1 0.000), overall F 0.946, not worse in the paired test vs RC1 or the active model, no collapse warning.
- This is now the **RC2 layout recipe**. The model `0.1.0+layout-pixclass20-r2-20261128-053758` stays experimental: production models come from a clean-commit RC build.

Also added:
- per-class validation F logged during training;
- RC plan tests that validate overrides.

## Branch / working tree
- `master` @ `8df84b2` plus **uncommitted** session 4–13 changes. Do not commit unless the user asks.
- Experimental, inactive layout models from the investigation: weighted-r2, classmean-r2, pixclass-r2 (all rejected) and pixclass20-r2 (accepted recipe, not activated).

## Tests executed (exact)
- `.venv/bin/python -m pytest -q -p no:cacheprovider` → `346 passed, 9 warnings in 157.55s`
- `.venv/bin/ruff check strataocr tests scripts studio/e2e` → All checks passed
- `.venv/bin/mypy strataocr` → `Success: no issues found in 101 source files`
- `.venv/bin/strataocr release check` → `production_ready: False (26/35 required gates)`, P7 OK
- Studio was not changed this session (last run: 120 unit tests, 9 e2e journeys).

## Next three actions
1. **Commit (user)**, then build RC2 (`strataocr release build-rc --plan configs/release/rc2.yaml`, detached). Its layout model uses the T-052 recipe. Read the decisions with the paired evidence; the collapse block is active.
2. **Replacement policy (user decision, now concrete):** RC2's layout will probably be within noise of the active model (as the 0.2-mix experiment was, −0.009, p = 0.16). Under the strict rule it would not replace a model that is fine on aggregate. The options remain: keep strict, or "paired CI not worse + no collapse", optionally with a tolerance.
3. MFA (T-049) after the dependency decision (ADR-0024). Real held-out data (T-016) via the annotation workflow.

## Outstanding decisions for the user
- Commit the session 4–13 work.
- The replacement policy (see 2).
- Approve `cryptography` for MFA (ADR-0024).
- Real documents for held-out evaluation; Docker Desktop for `make docker-build`.
