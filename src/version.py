"""Single source of truth for the ZeroAPI AutoEDA application version (EDA-M05).

`APP_VERSION` is the human-facing release identifier written into quality and experiment
reports and shown in the UI. `pyproject.toml` declares the PEP 440 normalised form
(`1.0.0rc1`); `tests/test_release_engineering.py` asserts that both denote the same version.

Application-version changes never invalidate cleaning recipes: recipe compatibility is governed
solely by `ENGINE_VERSION` / `RECIPE_SCHEMA_VERSION` / `FINGERPRINT_SCHEMA_VERSION` in
`src/transformation_recipe.py`, which remain unchanged.
"""

APP_VERSION = "1.0.0-rc.1"
