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
# Berget authenticates the key BEFORE it looks at the model or the body
# (measured against api.berget.ai on 2026-12-03/04), so every status from the
# probe says something definite about the key:
#   200                          → valid
#   401 invalid_api_key / 403    → rejected ("Invalid API key format")
#   402 WALLET_NOT_SETUP         → rejected: Berget's answer for a well-formed
#                                  key it has no account for ("No subscription
#                                  found for this API key")
#   any other 402                → valid: the key authenticated, the account
#                                  just can't pay right now (e.g. out of funds);
#                                  logged as a warning
#   400 / 404                    → valid: the key authenticated and the probe
#                                  itself is broken (probe model renamed or
#                                  removed → 404 model_not_found, body rejected
#                                  → 400); logged at ERROR so it gets fixed
#   429 / 5xx / network/timeout  → soft fail, like every other provider (row
#                                  stored with is_valid=False)
# The control plane's Berget validator (agentic-monorepo) applies the same
# rules, base URL and timeout, so a key the CP accepts is accepted here too.
BERGET_DEFAULT_API_BASE = "https://api.berget.ai/v1"
BERGET_PROBE_MODEL = "zai-org/GLM-5.3-Flash"
BERGET_PROBE_TIMEOUT_SECONDS = 20
# Berget's error.code on a 402 for a key it has no account for.
BERGET_UNKNOWN_KEY_CODE = "WALLET_NOT_SETUP"
# Probe statuses that can only come after the key authenticated.
_BERGET_PROBE_BROKEN_STATUSES = frozenset({400, 404})


@dataclass
class ValidationResult:
    ok: bool
    provider_status: int | None
    error: str | None
    # Set when the provider rejected the key with a status outside
    # HARD_FAIL_STATUSES that still means the key is unusable (Berget's
    # 402 WALLET_NOT_SETUP).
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


def _berget_api_base() -> str:
    # Same base override the LLM calls honour (agentic registers the berget
    # provider with api_base_env=BERGET_API_BASE), so a key is validated
    # against the endpoint it will actually be used with. Empty → default.
    return (os.environ.get("BERGET_API_BASE", "").strip() or BERGET_DEFAULT_API_BASE).rstrip("/")


def _validate_berget(api_key: str) -> ValidationResult:
    """1-token chat completion against Berget (see the module-level note)."""
    try:
        resp = requests.post(
            f"{_berget_api_base()}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": BERGET_PROBE_MODEL,
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 1,
            },
            timeout=BERGET_PROBE_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        logger.warning("Provider validation network error (berget): %s", exc)
        return ValidationResult(ok=False, provider_status=None, error=str(exc))

    status = resp.status_code
    if status == 200:
        return ValidationResult(ok=True, provider_status=200, error=None)

    code, message = _upstream_error(resp)
    error = f"Provider returned {status}"
    if message:
        error = f"{error}: {message}"

    if status == 402:
        if code == BERGET_UNKNOWN_KEY_CODE:
            return ValidationResult(ok=False, provider_status=402, error=error, key_rejected=True)
        logger.warning(
            "Berget key authenticated but the account cannot pay (402 %s); storing it as valid: %s",
            code,
            message,
        )
        return ValidationResult(ok=True, provider_status=402, error=None)

    if status in _BERGET_PROBE_BROKEN_STATUSES:
        logger.error(
            "Berget validation probe is broken (HTTP %s %s on model %s): the key "
            "authenticated, so it is stored as valid; fix BERGET_PROBE_MODEL: %s",
            status,
            code,
            BERGET_PROBE_MODEL,
            message,
        )
        return ValidationResult(ok=True, provider_status=status, error=None)

    # 401/403 → hard fail via HARD_FAIL_STATUSES; 429/5xx/anything else → soft.
    return ValidationResult(ok=False, provider_status=status, error=error)


def _upstream_error(resp: requests.Response) -> tuple[str | None, str | None]:
    """Return the OpenAI-style ``(error.code, error.message)`` of a failed
    response; either is None when absent.

    Berget's messages ("Invalid API key format", "No subscription found for
    this API key") tell the user what to fix and never echo the key.
    """
    try:
        body: Any = resp.json()
    except ValueError:
        return None, None
    err = body.get("error") if isinstance(body, dict) else None
    if not isinstance(err, dict):
        return None, None
    code = err.get("code")
    msg = err.get("message")
    code = code if isinstance(code, str) and code else None
    msg = msg.strip()[:200] if isinstance(msg, str) and msg.strip() else None
    return code, msg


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
