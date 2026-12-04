"""Provider key validator with structured return so callers can
distinguish 401/403 (user error → block) from 5xx/network (tolerate).

Project-service only handles the five user-facing providers (openai,
anthropic, google, openrouter, berget); no Mistral endpoint handling.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

import requests

logger = logging.getLogger(__name__)

HARD_FAIL_STATUSES = {401, 403}

# Berget AI has no key-authenticated read endpoint: GET /v1/models is public
# (200 for any key, or none), and its account endpoints (/v1/users/me,
# /v1/api-keys) want a console session, so they 401 even for a good API key.
# The one probe that checks an API key is an inference call, so validation is
# a 1-token chat completion on the cheapest model (~14 tokens, well under a
# thousandth of a euro cent, billed to the key being validated).
#
# Measured against api.berget.ai on 2026-12-03:
#   good key                    → 200
#   malformed key               → 401 invalid_api_key ("Invalid API key format")
#   well-formed, unknown key    → 402 WALLET_NOT_SETUP ("No subscription found
#                                 for this API key")
# 402 is therefore a rejection of the key for Berget (no account will ever pay
# for it), not a transient failure; see _PROVIDER_EXTRA_REJECT_STATUSES.
BERGET_DEFAULT_API_BASE = "https://api.berget.ai/v1"
BERGET_PROBE_MODEL = "zai-org/GLM-5.3-Flash"

# Per-provider statuses that, on top of HARD_FAIL_STATUSES, mean "this key
# cannot be used" and must block the save rather than store a dead row.
_PROVIDER_EXTRA_REJECT_STATUSES: dict[str, frozenset[int]] = {
    "berget": frozenset({402}),
}


@dataclass
class ValidationResult:
    ok: bool
    provider_status: int | None
    error: str | None
    # Set when the provider rejected the key with a status outside
    # HARD_FAIL_STATUSES that still means the key is unusable (Berget's 402).
    key_rejected: bool = False


def is_hard_fail(result: ValidationResult) -> bool:
    """True when the upstream provider explicitly rejected the key."""
    if result.ok:
        return False
    return result.provider_status in HARD_FAIL_STATUSES or result.key_rejected


def validate_provider_key(provider: str, api_key: str) -> ValidationResult:
    """Call the provider's lightweight auth/list endpoint to verify the key."""
    if provider == "berget":
        return _validate_berget(api_key)

    endpoint, headers = _endpoint_for(provider, api_key)
    if endpoint is None:
        return ValidationResult(ok=True, provider_status=None, error=None)

    try:
        resp = requests.get(endpoint, headers=headers, timeout=10)
    except requests.RequestException as exc:
        logger.warning("Provider validation network error (%s): %s", provider, exc)
        return ValidationResult(ok=False, provider_status=None, error=str(exc))

    if resp.status_code == 200:
        return ValidationResult(ok=True, provider_status=200, error=None)
    return ValidationResult(
        ok=False,
        provider_status=resp.status_code,
        error=f"Provider returned {resp.status_code}",
    )


def _validate_berget(api_key: str) -> ValidationResult:
    """1-token chat completion against Berget (see the module-level note)."""
    # Same base override the LLM calls honour (agentic registers the berget
    # provider with api_base_env=BERGET_API_BASE), so a key is validated
    # against the endpoint it will actually be used with.
    base = (os.environ.get("BERGET_API_BASE") or BERGET_DEFAULT_API_BASE).rstrip("/")
    try:
        resp = requests.post(
            f"{base}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": BERGET_PROBE_MODEL,
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 1,
            },
            timeout=20,
        )
    except requests.RequestException as exc:
        logger.warning("Provider validation network error (berget): %s", exc)
        return ValidationResult(ok=False, provider_status=None, error=str(exc))

    if resp.status_code == 200:
        return ValidationResult(ok=True, provider_status=200, error=None)

    error = f"Provider returned {resp.status_code}"
    detail = _upstream_error_message(resp)
    if detail:
        error = f"{error}: {detail}"
    return ValidationResult(
        ok=False,
        provider_status=resp.status_code,
        error=error,
        key_rejected=resp.status_code in _PROVIDER_EXTRA_REJECT_STATUSES["berget"],
    )


def _upstream_error_message(resp: requests.Response) -> str | None:
    """Return the OpenAI-style ``error.message`` of a failed response, if any.

    Berget's messages ("Invalid API key format", "No subscription found for
    this API key") tell the user what to fix and never echo the key.
    """
    try:
        body: Any = resp.json()
    except ValueError:
        return None
    if not isinstance(body, dict):
        return None
    err = body.get("error")
    msg = err.get("message") if isinstance(err, dict) else None
    if not isinstance(msg, str) or not msg.strip():
        return None
    return msg.strip()[:200]


def _endpoint_for(provider: str, api_key: str) -> tuple[str | None, dict[str, str]]:
    if provider == "openai":
        return "https://api.openai.com/v1/models", {"Authorization": f"Bearer {api_key}"}
    if provider == "anthropic":
        return "https://api.anthropic.com/v1/models", {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
    if provider == "google":
        return f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}", {}
    if provider == "openrouter":
        return "https://openrouter.ai/api/v1/auth/key", {"Authorization": f"Bearer {api_key}"}
    # Unknown providers — no validator, treat as OK
    return None, {}
