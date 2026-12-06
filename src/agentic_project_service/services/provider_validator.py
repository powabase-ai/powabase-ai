"""Provider key validator with structured return so callers can
distinguish 401/403 (user error → block) from 5xx/network (tolerate).

Project-service only handles the six user-facing providers (openai,
anthropic, google, openrouter, berget, lyceum); no Mistral endpoint handling.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

import requests

logger = logging.getLogger(__name__)

HARD_FAIL_STATUSES = {401, 403}

# Every validator below is called with redirects off: a 3xx is not the
# provider's verdict on the key, so it is a soft failure. Followed, a redirect
# to another host that answers 200 would make any key valid, and requests only
# drops the Authorization header on a host change (not x-api-key, nor a key in
# the query string).

# Berget AI has no key-authenticated read endpoint: GET /v1/models is public
# (200 for any key, or none), and its account endpoints (/v1/users/me,
# /v1/api-keys) want a console session, so they 401 even for a good API key.
# The one probe that checks an API key is an inference call, so validation is
# a 1-token chat completion on the cheapest model (~14 tokens, well under a
# thousandth of a euro cent, billed to the key being validated).
#
# Berget authenticates the key BEFORE it looks at the model or the body
# (measured against api.berget.ai on 2026-12-03/04), so Berget's own JSON
# answer to the probe says something definite about the key:
#   200                          → valid
#   401 invalid_api_key / 403    → rejected ("Invalid API key format")
#   402 WALLET_NOT_SETUP         → rejected: Berget's answer for a well-formed
#                                  key it has no account for ("No subscription
#                                  found for this API key")
#   any other JSON 402 with an   → valid: the key authenticated, the account
#   ``error`` object               just can't pay right now (e.g. out of funds);
#                                  logged as a warning
#   402 without an ``error``     → soft fail: not Berget's own answer, so it
#   object / not JSON              says nothing about the key
#   404 model_not_found          → valid: the key authenticated and the probe
#   400 VALIDATION_ERROR           itself is broken (probe model renamed or
#                                  removed, body rejected); logged at ERROR so
#                                  it gets fixed
#   any other 400 / 404          → soft fail, logged at ERROR: not JSON, or no
#   (not JSON, other/no code)      such code, means something answered before
#                                  Berget checked the key — typically a wrong
#                                  BERGET_API_BASE (e.g. missing /v1 → plain-text
#                                  404 "Not Found" for any key)
#   429 / 5xx / network/timeout  → soft fail, like every other provider (row
#                                  stored with is_valid=False)
BERGET_DEFAULT_API_BASE = "https://api.berget.ai/v1"
BERGET_PROBE_MODEL = "zai-org/GLM-5.3-Flash"
BERGET_PROBE_TIMEOUT_SECONDS = 20
# Berget's error.code on a 402 for a key it has no account for.
BERGET_UNKNOWN_KEY_CODE = "WALLET_NOT_SETUP"
# Probe answers that can only come after the key authenticated: status →
# Berget's error.code (verified live 2026-12-04). Any other 400/404 is not
# Berget judging the probe (e.g. a wrong BERGET_API_BASE) → soft fail.
_BERGET_PROBE_BROKEN_CODES = {404: "model_not_found", 400: "VALIDATION_ERROR"}

# Lyceum (OpenAI-compatible) does have a key-authenticated read endpoint:
# GET /models needs a key, so listing the models checks one without spending
# tokens. Its errors are JSON ``{"error": {"message", "type", "param"}}`` with
# no ``code`` field, so the verdict is read from ``error.type`` (measured
# against api.lyceum.technology on 2026-12-06):
#   200 with the model list      → valid
#   401 unauthorized_error       → rejected: Lyceum's answer for a bad or
#                                  unknown key, and for a missing one
#   anything else                → soft fail (row stored with is_valid=False).
#                                  That covers a 401/403 without that JSON
#                                  type and a 200 that is not a model list
#                                  (a proxy, or a wrong LYCEUM_API_BASE
#                                  answering in Lyceum's place), 404 (what a
#                                  base URL without /openai/v1 gets for any
#                                  key), a 3xx (redirects are not followed),
#                                  400, 402, 429, 5xx, and a network error or
#                                  timeout. None of them says anything about
#                                  the key, so none can make it valid, and
#                                  none blocks the save.
#   A 200 whose ``data`` is an empty list is valid: the key authenticated.
LYCEUM_DEFAULT_API_BASE = "https://api.lyceum.technology/openai/v1"
LYCEUM_VALIDATION_TIMEOUT_SECONDS = 10
# Lyceum's error.type on the 401 it answers for a key it does not accept.
LYCEUM_BAD_KEY_TYPE = "unauthorized_error"


def key_format_error(api_key: str) -> str | None:
    """Why ``api_key`` cannot be a provider key, or None when its format is fine.

    Call it on the key with its leading and trailing whitespace already
    stripped. Every provider's keys are one line of printable ASCII, so a key
    that still holds whitespace, a control character or a non-ASCII character
    was mangled on the way in (a key wrapped across lines, an invisible
    zero-width space picked up by a copy). Such a key is refused before any
    HTTP request: it cannot work, and requests and http.client put a header
    value they refuse, i.e. the key, into their exception text.

    The answer names the kind of character, never the character or the key.
    """
    for ch in api_key:
        if ch.isspace():
            what = "whitespace (a space or a line break)"
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            what = "a control character"
        elif ord(ch) > 0x7E:
            what = "a non-ASCII character (for example an invisible zero-width space)"
        else:
            continue
        return (
            f"The API key contains {what}. Provider keys are a single line of "
            f"plain ASCII characters: copy the key again and paste it without "
            f"spaces or line breaks."
        )
    return None


@dataclass
class ValidationResult:
    ok: bool
    provider_status: int | None
    error: str | None
    # Set when the provider rejected the key with a status outside
    # HARD_FAIL_STATUSES that still means the key is unusable (Berget's
    # 402 WALLET_NOT_SETUP).
    key_rejected: bool = False
    # Set when the status is in HARD_FAIL_STATUSES but the answer is not the
    # provider's own verdict on the key (Lyceum: a 401/403 without its JSON
    # ``unauthorized_error``). is_hard_fail() is then False. Only ever True
    # together with ok=False.
    not_a_key_verdict: bool = False


def is_hard_fail(result: ValidationResult) -> bool:
    """True when the upstream provider explicitly rejected the key."""
    if result.ok or result.not_a_key_verdict:
        return False
    return result.provider_status in HARD_FAIL_STATUSES or result.key_rejected


def validate_provider_key(provider: str, api_key: str) -> ValidationResult:
    """Call the provider's lightweight auth/list endpoint to verify the key.

    A key :func:`key_format_error` refuses is rejected without a request.
    """
    format_error = key_format_error(api_key)
    if format_error:
        return ValidationResult(
            ok=False, provider_status=None, error=format_error, key_rejected=True
        )
    if provider == "berget":
        return _validate_berget(api_key)
    if provider == "lyceum":
        return _validate_lyceum(api_key)

    endpoint, headers = _endpoint_for(provider, api_key)
    if endpoint is None:
        return ValidationResult(ok=True, provider_status=None, error=None)

    try:
        resp = requests.get(endpoint, headers=headers, timeout=10, allow_redirects=False)
    except _REQUEST_FAILURES as exc:
        return _request_failed(provider, exc)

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
            allow_redirects=False,
        )
    except _REQUEST_FAILURES as exc:
        return _request_failed("berget", exc, base_env="BERGET_API_BASE")

    status = resp.status_code
    if status == 200:
        return ValidationResult(ok=True, provider_status=200, error=None)

    has_error, code, message = _upstream_error(resp)
    error = f"Provider returned {status}"
    if message:
        error = f"{error}: {message}"

    if status == 402:
        if code == BERGET_UNKNOWN_KEY_CODE:
            return ValidationResult(ok=False, provider_status=402, error=error, key_rejected=True)
        if not has_error:
            # Not Berget's own JSON error, so it says nothing about the key.
            logger.warning(
                "Berget key validation: 402 without a JSON error object from %s; "
                "key stored as not validated",
                _berget_api_base(),
            )
            return ValidationResult(ok=False, provider_status=402, error=error)
        logger.warning(
            "Berget key authenticated but the account cannot pay (402 %s); storing it as valid: %s",
            code,
            message,
        )
        return ValidationResult(ok=True, provider_status=402, error=None)

    if status in _BERGET_PROBE_BROKEN_CODES:
        if code == _BERGET_PROBE_BROKEN_CODES[status]:
            logger.error(
                "Berget validation probe is broken (HTTP %s %s on model %s): the key "
                "authenticated, so it is stored as valid; fix BERGET_PROBE_MODEL: %s",
                status,
                code,
                BERGET_PROBE_MODEL,
                message,
            )
            return ValidationResult(ok=True, provider_status=status, error=None)
        logger.error(
            "Berget key validation: HTTP %s (code %s) from %s/chat/completions is not "
            "Berget's answer to the probe; is BERGET_API_BASE wrong (it must end in "
            "/v1)? Key stored as not validated",
            status,
            code,
            _berget_api_base(),
        )
        return ValidationResult(ok=False, provider_status=status, error=error)

    # 401/403 → hard fail via HARD_FAIL_STATUSES; 429/5xx/anything else → soft.
    return ValidationResult(ok=False, provider_status=status, error=error)


def _lyceum_api_base() -> str:
    # Same base override the LLM calls honour (LYCEUM_API_BASE), so a key is
    # validated against the endpoint it will actually be used with. Empty →
    # default.
    return (os.environ.get("LYCEUM_API_BASE", "").strip() or LYCEUM_DEFAULT_API_BASE).rstrip("/")


def _validate_lyceum(api_key: str) -> ValidationResult:
    """List Lyceum's models with the key (see the module-level note)."""
    url = f"{_lyceum_api_base()}/models"
    try:
        resp = requests.get(
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=LYCEUM_VALIDATION_TIMEOUT_SECONDS,
            allow_redirects=False,
        )
    except _REQUEST_FAILURES as exc:
        return _request_failed("lyceum", exc, base_env="LYCEUM_API_BASE")

    status = resp.status_code
    body = _json_body(resp)
    if status == 200:
        if isinstance(body, dict) and isinstance(body.get("data"), list):
            return ValidationResult(ok=True, provider_status=200, error=None)
        # A 200 that is not a model list did not come from Lyceum's /models,
        # so it would be given for any key.
        logger.error(
            "Lyceum key validation: HTTP 200 from %s is not a model list; is "
            "LYCEUM_API_BASE wrong (it must end in /openai/v1)? Key stored as not validated",
            url,
        )
        return ValidationResult(
            ok=False,
            provider_status=200,
            error="Provider returned 200 without a model list",
        )

    err = body.get("error") if isinstance(body, dict) else None
    err = err if isinstance(err, dict) else {}
    error_type = _text(err.get("type"))
    message = _text(err.get("message"))
    error = f"Provider returned {status}"
    if message:
        error = f"{error}: {message}"

    if status == 401 and error_type == LYCEUM_BAD_KEY_TYPE:
        # Hard fail via HARD_FAIL_STATUSES.
        return ValidationResult(ok=False, provider_status=401, error=error)

    if status == 404 or (status in HARD_FAIL_STATUSES and not error_type):
        # GET /models never answers 404 at the right base, and Lyceum's own
        # errors always carry error.type: this answer came from something else.
        logger.error(
            "Lyceum key validation: HTTP %s (type %s) from %s is not an answer "
            "Lyceum gives at its /models endpoint; is LYCEUM_API_BASE wrong (it "
            "must end in /openai/v1)? Key stored as not validated",
            status,
            error_type,
            url,
        )
    elif status in HARD_FAIL_STATUSES:
        # A JSON error with a type, so most likely Lyceum's own answer, but
        # not its verdict on a bad key (401 unauthorized_error).
        logger.warning(
            "Lyceum key validation: HTTP %s (type %s) from %s is not Lyceum's answer "
            "to a bad key (401 %s); key stored as not validated",
            status,
            error_type,
            url,
            LYCEUM_BAD_KEY_TYPE,
        )
    # Everything that is not Lyceum's own 401: soft, 401/403 included.
    return ValidationResult(
        ok=False,
        provider_status=status,
        error=error,
        not_a_key_verdict=status in HARD_FAIL_STATUSES,
    )


# What a validation request can raise before or instead of an answer. Besides
# requests' own errors, http.client raises a plain ValueError for a header
# value it refuses and str.encode a UnicodeEncodeError (a ValueError) for a
# non-latin-1 one; key_format_error keeps a key from getting that far.
_REQUEST_FAILURES = (requests.RequestException, ValueError)

# The errors requests raises for a base URL it cannot use at all (no scheme,
# an unknown scheme, no host): an operator's *_API_BASE, not the network.
_BAD_URL_ERRORS = (
    requests.exceptions.MissingSchema,
    requests.exceptions.InvalidSchema,
    requests.exceptions.InvalidURL,
)


def _request_failed(provider: str, exc: Exception, base_env: str | None = None) -> ValidationResult:
    """The soft failure for a validation request that got no answer.

    Logs and returns the exception's type name only, never its text: requests
    and http.client put the request's URL or header values, i.e. the key, into
    the text of some of their exceptions.
    """
    name = type(exc).__name__
    if base_env and isinstance(exc, _BAD_URL_ERRORS):
        logger.error(
            "Provider key validation (%s): the URL built from %s is not usable (%s); "
            "is %s wrong (it must be a full https:// URL)? Key stored as not validated",
            provider,
            base_env,
            name,
            base_env,
        )
    else:
        logger.warning("Provider validation network error (%s): %s", provider, name)
    return ValidationResult(
        ok=False,
        provider_status=None,
        error=f"Could not reach the provider to check the key ({name})",
    )


def _json_body(resp: requests.Response) -> Any:
    """The response body parsed as JSON, or None when it is not JSON."""
    try:
        return resp.json()
    except ValueError:
        return None


def _text(value: Any) -> str | None:
    """A provider-supplied string, trimmed and capped; None when absent."""
    return value.strip()[:200] if isinstance(value, str) and value.strip() else None


def _upstream_error(resp: requests.Response) -> tuple[bool, str | None, str | None]:
    """Return ``(has_error_object, error.code, error.message)`` of a failed
    response, reading the OpenAI-style ``{"error": {...}}`` body. The flag is
    False when the body is not JSON or carries no ``error`` object; code and
    message are None when absent.

    Berget's messages ("Invalid API key format", "No subscription found for
    this API key") tell the user what to fix and never echo the key.
    """
    body = _json_body(resp)
    err = body.get("error") if isinstance(body, dict) else None
    if not isinstance(err, dict):
        return False, None, None
    code = err.get("code")
    code = code if isinstance(code, str) and code else None
    return True, code, _text(err.get("message"))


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
