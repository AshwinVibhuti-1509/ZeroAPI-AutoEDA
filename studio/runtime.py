"""
Explicit, documented, fail-safe runtime presentation policy for ZeroAPI AutoEDA Studio 2.0.

Controls Local Workstation vs. Hosted Demo Mode strictly via an explicit environment
variable (`ZEROAPI_AUTOEDA_RUNTIME_MODE`), never via guessed hostname detection.
Fails safe toward Hosted Demo Mode when unset or unrecognized so a public deployment
never falsely claims visitor-device execution or permits arbitrary file/recipe uploads.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Literal, Mapping

RuntimeMode = Literal["local", "hosted"]

RUNTIME_ENV_VAR = "ZEROAPI_AUTOEDA_RUNTIME_MODE"
HOSTED_DEFAULT_MEMORY_BUDGET_MIB = 512


@dataclass(frozen=True)
class RuntimePolicy:
    """Immutable description of active runtime execution and upload capabilities."""

    mode: RuntimeMode
    source: str
    badge_label: str
    short_label: str
    summary_caption: str
    privacy_disclosure: str
    allow_file_upload: bool
    allow_recipe_upload: bool
    recommended_budget_mib: int | None
    config_warning: str | None = None

    @property
    def is_local(self) -> bool:
        return self.mode == "local"

    @property
    def is_hosted(self) -> bool:
        return self.mode == "hosted"


def _build_local_policy(source: str, config_warning: str | None = None) -> RuntimePolicy:
    return RuntimePolicy(
        mode="local",
        source=source,
        badge_label="LOCAL MODE",
        short_label="Local Workstation",
        summary_caption="Local Python Engine · Loopback 127.0.0.1 · Zero External APIs",
        privacy_disclosure=(
            "Data is processed in-memory by the local Python application on your machine "
            "(localhost-only binding when launched via run_app.ps1 / run_app.sh or "
            ".streamlit/config.local.toml). Zero external analytical APIs and zero remote assets."
        ),
        allow_file_upload=True,
        allow_recipe_upload=True,
        recommended_budget_mib=None,
        config_warning=config_warning,
    )


def _build_hosted_policy(source: str, config_warning: str | None = None) -> RuntimePolicy:
    return RuntimePolicy(
        mode="hosted",
        source=source,
        badge_label="HOSTED DEMO",
        short_label="Hosted Demo Server",
        summary_caption="Remote Hosting Server · Synthetic Demo Datasets · Zero External LLM APIs",
        privacy_disclosure=(
            "Hosted Demo Mode: computations run on a remote hosting server, NOT on your local "
            "device. Arbitrary dataset and JSON recipe uploads are disabled in this public "
            "demonstration; use built-in synthetic datasets for exploration, modeling, and "
            "synthetic-data report downloads. Zero external AI/LLM APIs are called. For private "
            "local CSV/XLSX analysis on 127.0.0.1, run the main branch locally."
        ),
        allow_file_upload=False,
        allow_recipe_upload=False,
        recommended_budget_mib=HOSTED_DEFAULT_MEMORY_BUDGET_MIB,
        config_warning=config_warning,
    )


def resolve_runtime_policy(environ: Mapping[str, str] | None = None) -> RuntimePolicy:
    """
    Resolve runtime mode explicitly from `ZEROAPI_AUTOEDA_RUNTIME_MODE`.

    - `"local"` -> Local Workstation Mode (uploads & recipe replay enabled).
    - `"hosted"` -> Hosted Demo Mode (remote-server disclosure, uploads disabled).
    - Unset / empty -> Fail-safe default to Hosted Demo Mode so public deployments never
      misrepresent remote execution as local.
    - Unrecognized value -> Fail-safe fallback to Hosted Demo Mode with an explicit warning.
    """
    env = os.environ if environ is None else environ
    raw = env.get(RUNTIME_ENV_VAR)
    if raw is None or not raw.strip():
        return _build_hosted_policy(source="default:hosted_fail_safe")

    normalized = raw.strip().lower()
    if normalized == "local":
        return _build_local_policy(source=f"env:{RUNTIME_ENV_VAR}=local")
    if normalized == "hosted":
        return _build_hosted_policy(source=f"env:{RUNTIME_ENV_VAR}=hosted")

    return _build_hosted_policy(
        source="fallback:invalid_env",
        config_warning=(
            f"Unrecognized {RUNTIME_ENV_VAR}={raw!r}; fell back fail-safely to Hosted Demo Mode. "
            "Accepted values are 'local' or 'hosted'."
        ),
    )


def is_upload_permitted(policy: RuntimePolicy, kind: Literal["dataset", "recipe"]) -> bool:
    """Explicit gate checked before processing any uploaded dataset or JSON recipe."""
    if kind == "dataset":
        return bool(policy.allow_file_upload)
    if kind == "recipe":
        return bool(policy.allow_recipe_upload)
    raise ValueError(f"Unsupported upload kind: {kind!r}")
