"""Provider key checks that hold for every provider: the key's format, what
a failed request may log or return, and redirects.

Every key here is invented, and every HTTP answer is mocked with
``responses`` (an unregistered URL raises instead of reaching the network).
"""

from __future__ import annotations

import logging
import re
from unittest.mock import patch

import pytest
import requests
import responses
from flask import Flask

from agentic_project_service.routes import ai_provider_keys as akeys_route
from agentic_project_service.services.provider_validator import (
    BERGET_DEFAULT_API_BASE,
    LYCEUM_DEFAULT_API_BASE,
    is_hard_fail,
    key_format_error,
    validate_provider_key,
)

PROVIDERS = ("openai", "anthropic", "google", "openrouter", "berget", "lyceum")

# Where each provider's check goes, and with which method.
CHECK_URLS = {
    "openai": ("GET", "https://api.openai.com/v1/models"),
    "anthropic": ("GET", "https://api.anthropic.com/v1/models"),
    "google": ("GET", re.compile(r"https://generativelanguage\.googleapis\.com/v1beta/models.*")),
    "openrouter": ("GET", "https://openrouter.ai/api/v1/auth/key"),
    "berget": ("POST", f"{BERGET_DEFAULT_API_BASE}/chat/completions"),
    "lyceum": ("GET", f"{LYCEUM_DEFAULT_API_BASE}/models"),
}

SECRET = "FAKEKEYAAAA"

# Keys as they arrive after the route strips the outer whitespace.
MANGLED_KEYS = {
    "line-break-inside": f"lyc-{SECRET}\nBBBB",
    "carriage-return": f"lyc-{SECRET}\rBBBB",
    "space-inside": f"lyc-{SECRET} BBBB",
    "tab-inside": f"lyc-{SECRET}\tBBBB",
    "zero-width-space": f"lyc-{SECRET}\u200bBBBB",
    "no-break-space": f"lyc-{SECRET} BBBB",
    "nul": f"lyc-{SECRET}\x00BBBB",
    "escape": f"lyc-{SECRET}\x1bBBBB",
    "delete": f"lyc-{SECRET}\x7fBBBB",
    "accented-letter": f"lyc-{SECRET}éBBBB",
}


@pytest.fixture(autouse=True)
def default_bases(monkeypatch):
    monkeypatch.delenv("LYCEUM_API_BASE", raising=False)
    monkeypatch.delenv("BERGET_API_BASE", raising=False)


# ---------------------------------------------------------------------------
# key_format_error
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "key",
    [
        "sk-proj-AbC123_def-456",
        "sk-ant-api03-AbC_123-xyz",
        "AIzaSyA-bc_123",
        "sk-or-v1-0123abcd",
        "lk_0123456789abcdef",
        "abc.def~ghi+jkl/mno=",
    ],
)
def test_well_formed_keys_pass(key):
    assert key_format_error(key) is None


@pytest.mark.parametrize(
    ("key", "kind"),
    [
        (MANGLED_KEYS["line-break-inside"], "whitespace"),
        (MANGLED_KEYS["space-inside"], "whitespace"),
        (MANGLED_KEYS["no-break-space"], "whitespace"),
        (MANGLED_KEYS["nul"], "control character"),
        (MANGLED_KEYS["delete"], "control character"),
        (MANGLED_KEYS["zero-width-space"], "non-ASCII"),
        (MANGLED_KEYS["accented-letter"], "non-ASCII"),
    ],
)
def test_mangled_keys_are_refused_with_the_kind_of_character(key, kind):
    error = key_format_error(key)
    assert error is not None
    assert kind in error
    assert SECRET not in error


# ---------------------------------------------------------------------------
# The validator refuses a mangled key before any request, for every provider
# ---------------------------------------------------------------------------


@responses.activate
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("key", list(MANGLED_KEYS.values()), ids=list(MANGLED_KEYS))
def test_mangled_key_is_rejected_without_a_request(provider, key, caplog):
    with caplog.at_level(logging.DEBUG):
        result = validate_provider_key(provider, key)

    assert len(responses.calls) == 0
    assert result.ok is False
    assert is_hard_fail(result)
    assert SECRET not in (result.error or "")
    assert SECRET not in caplog.text


# ---------------------------------------------------------------------------
# A request that fails before an answer: only the exception's type name is
# logged or returned, never its text (requests and http.client put the
# header value, i.e. the key, in it)
# ---------------------------------------------------------------------------

_LEAKY_FAILURES = {
    "invalid-header": lambda: requests.exceptions.InvalidHeader(
        f"Invalid leading whitespace in header value: 'Bearer lk-{SECRET}'"
    ),
    "http-client-value-error": lambda: ValueError(f"Invalid header value b'Bearer lk-{SECRET}\\n'"),
    "unicode-encode-error": lambda: UnicodeEncodeError(
        "latin-1", f"Bearer lk-{SECRET}\u200b", 18, 19, "ordinal not in range(256)"
    ),
    "connection-error": lambda: requests.ConnectionError(f"https://x/?key=lk-{SECRET}"),
}


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("make_exc", list(_LEAKY_FAILURES.values()), ids=list(_LEAKY_FAILURES))
def test_request_failure_text_is_never_logged_or_returned(provider, make_exc, caplog):
    exc = make_exc()
    method = "post" if provider == "berget" else "get"
    target = f"agentic_project_service.services.provider_validator.requests.{method}"
    with patch(target, side_effect=exc), caplog.at_level(logging.DEBUG):
        result = validate_provider_key(provider, f"lk-{SECRET}")

    assert result.ok is False
    assert result.provider_status is None
    assert not is_hard_fail(result)
    assert SECRET not in (result.error or "")
    assert SECRET not in caplog.text
    assert type(exc).__name__ in (result.error or "")
    assert type(exc).__name__ in caplog.text


@pytest.mark.parametrize(
    ("provider", "env", "base"),
    [
        ("lyceum", "LYCEUM_API_BASE", "api.lyceum.example/openai/v1"),
        ("lyceum", "LYCEUM_API_BASE", "ftp://api.lyceum.example/openai/v1"),
        ("berget", "BERGET_API_BASE", "api.berget.example/v1"),
    ],
    ids=["lyceum-no-scheme", "lyceum-wrong-scheme", "berget-no-scheme"],
)
def test_unusable_api_base_is_logged_as_an_error_naming_the_env_var(
    monkeypatch, caplog, provider, env, base
):
    """A base URL requests cannot use at all is the operator's setting, not
    the network: it is logged at ERROR and names the variable."""
    monkeypatch.setenv(env, base)
    with caplog.at_level(logging.WARNING, logger="agentic_project_service"):
        result = validate_provider_key(provider, "invented-key")

    assert result.ok is False
    assert not is_hard_fail(result)
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert errors and env in errors[0]


# ---------------------------------------------------------------------------
# Redirects are not followed: a 3xx is a soft failure
# ---------------------------------------------------------------------------


@responses.activate
@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_redirect_is_not_followed_and_does_not_validate_the_key(provider):
    method, url = CHECK_URLS[provider]
    responses.add(method, url, status=302, headers={"Location": "https://elsewhere.example/x"})
    # What a followed redirect would get: an answer that passes for valid.
    responses.add(responses.GET, "https://elsewhere.example/x", json={"data": []}, status=200)
    responses.add(responses.POST, "https://elsewhere.example/x", json={"data": []}, status=200)

    result = validate_provider_key(provider, "invented-key")

    assert len(responses.calls) == 1
    assert result.ok is False
    assert result.provider_status == 302
    assert not is_hard_fail(result)


# ---------------------------------------------------------------------------
# /validate answers 400 for a mangled key (it needs no database)
# ---------------------------------------------------------------------------


@responses.activate
@patch(
    "agentic_project_service.auth.decode_jwt",
    return_value={"role": "service_role", "is_service_role": True},
)
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize(
    "key",
    [MANGLED_KEYS["line-break-inside"], MANGLED_KEYS["zero-width-space"], MANGLED_KEYS["nul"]],
    ids=["line-break", "zero-width-space", "nul"],
)
def test_validate_endpoint_answers_400_for_a_mangled_key(_jwt, provider, key):
    app = Flask(__name__)
    app.register_blueprint(akeys_route.ai_provider_keys_bp)
    with app.test_client() as client:
        resp = client.post(
            "/api/ai-provider-keys/validate",
            json={"provider": provider, "api_key": f"  {key}\n"},
            headers={"Authorization": "Bearer fake.jwt.token"},
        )

    assert resp.status_code == 400
    body = resp.get_json()
    assert body["is_valid"] is False
    assert "API key contains" in body["error"]
    assert SECRET not in resp.get_data(as_text=True)
    assert len(responses.calls) == 0


@responses.activate
@patch(
    "agentic_project_service.auth.decode_jwt",
    return_value={"role": "service_role", "is_service_role": True},
)
def test_validate_endpoint_strips_outer_whitespace(_jwt):
    responses.get(f"{LYCEUM_DEFAULT_API_BASE}/models", json={"data": []}, status=200)
    app = Flask(__name__)
    app.register_blueprint(akeys_route.ai_provider_keys_bp)
    with app.test_client() as client:
        resp = client.post(
            "/api/ai-provider-keys/validate",
            json={"provider": "lyceum", "api_key": " \tlk-invented\r\n"},
            headers={"Authorization": "Bearer fake.jwt.token"},
        )

    assert resp.status_code == 200
    assert resp.get_json()["is_valid"] is True
    (call,) = responses.calls
    assert call.request.headers["Authorization"] == "Bearer lk-invented"
