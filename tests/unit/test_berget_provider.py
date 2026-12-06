"""Berget AI provider: key routing, key validation, picker and model metadata.

Berget (EU-hosted, OpenAI-compatible) has no provider of its own in litellm.
powabase-agentic registers ``berget`` as an openai_like provider plus the two
models below (powabase-agentic >= 0.8.0), so these tests run against
litellm's real resolution, cost and capability lookups.
"""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from unittest.mock import patch

import litellm
import pytest
import requests
import responses
from flask import Flask

from agentic_project_service.routes import ai_provider_keys as akeys_route
from agentic_project_service.services import ai_provider_keys_resolver, llm_availability
from agentic_project_service.services.ai_provider_keys_resolver import (
    ProviderKeyDecryptDropped,
    ProviderKeyMissing,
    get_all_user_provider_keys,
    project_has_byok_for_model,
    resolve_api_key_for_model,
    resolve_api_key_or_raise_for_drop_using,
)
from agentic_project_service.services.provider_validator import (
    BERGET_DEFAULT_API_BASE,
    BERGET_PROBE_MODEL,
    BERGET_PROBE_TIMEOUT_SECONDS,
    ValidationResult,
    is_hard_fail,
    validate_provider_key,
)
from agentic_project_service.services.settings_registry import (
    _LLM_MODEL_CHOICES,
    SETTINGS_REGISTRY,
    validate_setting,
)

FLASH = "berget/zai-org/GLM-5.3-Flash"
KIMI = "berget/moonshotai/Kimi-K3.1-Pro"
BERGET_MODELS = (FLASH, KIMI)
CHAT_URL = f"{BERGET_DEFAULT_API_BASE}/chat/completions"


@pytest.fixture
def no_berget_env(monkeypatch):
    monkeypatch.delenv("BERGET_API_KEY", raising=False)
    monkeypatch.delenv("BERGET_API_BASE", raising=False)


# ---------------------------------------------------------------------------
# Provider resolution and key routing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", BERGET_MODELS)
def test_litellm_resolves_berget_provider(model):
    _, provider, _, api_base = litellm.get_llm_provider(model)
    assert provider == "berget"
    assert api_base.rstrip("/") == BERGET_DEFAULT_API_BASE


@pytest.mark.parametrize("model", BERGET_MODELS)
def test_env_key_is_used_without_byok(model, monkeypatch):
    """Billing-disabled BYOC: the operator's pod env key runs Berget models."""
    monkeypatch.setenv("BERGET_API_KEY", "env-berget-key")
    assert resolve_api_key_for_model(model, {}) == "env-berget-key"


def test_byok_row_wins_over_env_key(monkeypatch):
    monkeypatch.setenv("BERGET_API_KEY", "env-berget-key")
    assert resolve_api_key_for_model(FLASH, {"berget": "byok-berget-key"}) == "byok-berget-key"


def test_other_providers_keys_are_not_used_for_berget(no_berget_env):
    """No Berget key: the resolver refuses rather than answer None, which
    would let litellm send the request with OPENAI_API_KEY."""
    keys = {"openai": "sk-openai", "openrouter": "sk-or"}
    with pytest.raises(ProviderKeyMissing) as exc_info:
        resolve_api_key_for_model(KIMI, keys)
    assert exc_info.value.provider == "berget"


def test_dropped_berget_key_raises_actionable_error(no_berget_env):
    with pytest.raises(ProviderKeyDecryptDropped) as exc_info:
        resolve_api_key_or_raise_for_drop_using(FLASH, {}, ["berget"])
    assert exc_info.value.provider == "berget"


def test_dropped_berget_key_does_not_raise_when_env_key_covers_it(monkeypatch):
    monkeypatch.setenv("BERGET_API_KEY", "env-berget-key")
    assert resolve_api_key_or_raise_for_drop_using(FLASH, {}, ["berget"]) == "env-berget-key"


def test_project_has_byok_for_berget_model():
    with patch.object(llm_availability, "list_byok_providers", return_value=frozenset({"berget"})):
        assert project_has_byok_for_model(KIMI) is True
    with patch.object(
        llm_availability, "list_byok_providers", return_value=frozenset({"openrouter"})
    ):
        assert project_has_byok_for_model(KIMI) is False


def test_check_model_available_admits_env_key(monkeypatch):
    """No BYOK row, BERGET_API_KEY on the pod → the run is not blocked."""
    monkeypatch.setenv("BERGET_API_KEY", "env-berget-key")
    with patch.object(llm_availability, "list_byok_providers", return_value=frozenset()):
        llm_availability.check_model_available(FLASH)


def test_check_model_available_admits_byok_row(no_berget_env):
    with patch.object(llm_availability, "list_byok_providers", return_value=frozenset({"berget"})):
        llm_availability.check_model_available(KIMI)


def test_check_model_available_rejects_without_any_key(no_berget_env):
    app = Flask(__name__)
    with (
        patch.object(llm_availability, "list_byok_providers", return_value=frozenset()),
        app.test_request_context("/"),
        pytest.raises(Exception) as exc_info,
    ):
        llm_availability.check_model_available(FLASH)
    assert getattr(exc_info.value, "code", None) == 400
    assert "berget" in (getattr(exc_info.value, "description", "") or "")


def test_berget_is_a_storable_byok_provider():
    assert "berget" in akeys_route.ALLOWED_PROVIDERS


@patch(
    "agentic_project_service.auth.decode_jwt",
    return_value={"role": "service_role", "is_service_role": True},
)
def test_platform_supported_lists_berget_when_env_key_set(_jwt, monkeypatch):
    for env in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY",
        "LYCEUM_API_KEY",
    ):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setenv("BERGET_API_KEY", "env-berget-key")
    app = Flask(__name__)
    app.register_blueprint(akeys_route.ai_provider_keys_bp)
    with app.test_client() as client:
        resp = client.get(
            "/api/ai-provider-keys/platform_supported",
            headers={"Authorization": "Bearer fake.jwt.token"},
        )
    assert resp.status_code == 200
    assert resp.get_json()["providers"] == ["berget"]


# ---------------------------------------------------------------------------
# Key validation — Berget's /v1/models is public, so the probe is a 1-token
# chat completion (statuses below are the ones measured live on 2026-12-03).
# ---------------------------------------------------------------------------


@responses.activate
def test_validate_good_key(no_berget_env):
    responses.post(CHAT_URL, json={"choices": [{"message": {"content": "p"}}]}, status=200)

    result = validate_provider_key("berget", "good-key")

    assert result.ok is True
    assert result.provider_status == 200
    assert not is_hard_fail(result)
    (call,) = responses.calls
    assert call.request.headers["Authorization"] == "Bearer good-key"
    body = json.loads(call.request.body)
    assert body["model"] == BERGET_PROBE_MODEL
    assert body["max_tokens"] == 1


@responses.activate
def test_validate_malformed_key_is_hard_fail(no_berget_env):
    responses.post(
        CHAT_URL,
        json={
            "error": {
                "code": "invalid_api_key",
                "message": "Invalid API key format",
                "type": "authentication_error",
            }
        },
        status=401,
    )

    result = validate_provider_key("berget", "garbage")

    assert result.ok is False
    assert result.provider_status == 401
    assert is_hard_fail(result)
    assert "Invalid API key format" in result.error


@responses.activate
def test_validate_unknown_key_402_is_hard_fail(no_berget_env):
    """A well-formed key Berget has no account for answers 402, not 401."""
    responses.post(
        CHAT_URL,
        json={
            "error": {
                "code": "WALLET_NOT_SETUP",
                "message": "No subscription found for this API key.",
                "type": "insufficient_quota",
            }
        },
        status=402,
    )

    result = validate_provider_key("berget", "well-formed-but-unknown")

    assert result.provider_status == 402
    assert is_hard_fail(result)
    assert "No subscription found" in result.error


def _berget_error(code, message, type_="invalid_request_error"):
    return {"error": {"code": code, "message": message, "type": type_, "param": None}}


@responses.activate
def test_validate_403_is_hard_fail(no_berget_env):
    responses.post(CHAT_URL, json=_berget_error("forbidden", "Forbidden"), status=403)

    result = validate_provider_key("berget", "some-key")

    assert result.ok is False
    assert is_hard_fail(result)


@responses.activate
@pytest.mark.parametrize(
    "body",
    [
        _berget_error("insufficient_funds", "Your wallet is empty.", "insufficient_quota"),
        _berget_error(None, "Payment required.", "insufficient_quota"),
    ],
    ids=["other-code", "no-code"],
)
def test_validate_other_402_is_valid_with_warning(no_berget_env, caplog, body):
    """Berget checks the key first: a JSON 402 error other than
    WALLET_NOT_SETUP means the key authenticated and the account can't pay
    right now. The key is stored as valid (so BYOK keeps winning once it is
    topped up), with a warning."""
    responses.post(CHAT_URL, json=body, status=402)

    with caplog.at_level(logging.WARNING, logger="agentic_project_service"):
        result = validate_provider_key("berget", "real-but-broke")

    assert result.ok is True
    assert result.provider_status == 402
    assert not is_hard_fail(result)
    assert any(r.levelno == logging.WARNING and "402" in r.getMessage() for r in caplog.records)


@responses.activate
@pytest.mark.parametrize(
    ("status", "body"),
    [
        (404, _berget_error("model_not_found", f"Model '{BERGET_PROBE_MODEL}' not found")),
        (400, _berget_error("VALIDATION_ERROR", "body/messages Required")),
    ],
    ids=["404-model-gone", "400-body-rejected"],
)
def test_validate_probe_400_404_is_valid_and_logged_as_error(no_berget_env, caplog, status, body):
    """A 400/404 can only come after the key authenticated: the probe model
    was renamed/removed or the body is broken. The key is valid; the probe is
    what needs fixing, so it is logged at ERROR, not turned into a soft fail."""
    responses.post(CHAT_URL, json=body, status=status)

    with caplog.at_level(logging.ERROR, logger="agentic_project_service"):
        result = validate_provider_key("berget", "good-key")

    assert result.ok is True
    assert result.provider_status == status
    assert not is_hard_fail(result)
    assert any(
        r.levelno == logging.ERROR and "probe is broken" in r.getMessage() for r in caplog.records
    )


@responses.activate
@pytest.mark.parametrize(
    "kwargs",
    [
        {"body": "Payment Required", "content_type": "text/plain"},
        {"json": {"message": "Payment required"}},
    ],
    ids=["not-json", "no-error-object"],
)
def test_validate_402_without_berget_error_is_soft_fail(no_berget_env, kwargs):
    """A 402 that isn't Berget's JSON error (a proxy, a wrong base) says
    nothing about the key: soft fail, not valid and not rejected."""
    responses.post(CHAT_URL, status=402, **kwargs)

    result = validate_provider_key("berget", "some-key")

    assert result.ok is False
    assert result.provider_status == 402
    assert not is_hard_fail(result)


@responses.activate
@pytest.mark.parametrize(
    ("status", "kwargs"),
    [
        # What api.berget.ai answers, for any key, when BERGET_API_BASE lacks
        # /v1 (POST https://api.berget.ai/chat/completions, seen 2026-12-04).
        (404, {"body": "Not Found", "content_type": "text/plain; charset=utf-8"}),
        (404, {"json": _berget_error("not_found", "Not found")}),
        (400, {"json": _berget_error("context_length_exceeded", "Too long")}),
        (400, {"json": _berget_error(None, "body/reasoning_effort Invalid option")}),
        (400, {"body": "Bad Request", "content_type": "text/plain"}),
    ],
    ids=["404-plain-text", "404-other-code", "400-other-code", "400-no-code", "400-plain-text"],
)
def test_validate_400_404_without_probe_broken_code_is_soft_fail(
    no_berget_env, caplog, status, kwargs
):
    """Only 404 model_not_found / 400 VALIDATION_ERROR prove the key
    authenticated. Anything else (e.g. the plain-text 404 a base URL without
    /v1 gets) is a soft fail, logged at ERROR pointing at BERGET_API_BASE."""
    responses.post(CHAT_URL, status=status, **kwargs)

    with caplog.at_level(logging.ERROR, logger="agentic_project_service"):
        result = validate_provider_key("berget", "garbage")

    assert result.ok is False
    assert result.provider_status == status
    assert not is_hard_fail(result)
    assert any(
        r.levelno == logging.ERROR and "BERGET_API_BASE" in r.getMessage() for r in caplog.records
    )


@responses.activate
def test_validate_wrong_berget_api_base_does_not_accept_any_key(monkeypatch):
    monkeypatch.setenv("BERGET_API_BASE", "https://api.berget.ai")
    responses.post(
        "https://api.berget.ai/chat/completions",
        body="Not Found",
        status=404,
        content_type="text/plain; charset=utf-8",
    )

    result = validate_provider_key("berget", "garbage")

    assert result.ok is False
    assert not is_hard_fail(result)


@responses.activate
@pytest.mark.parametrize("status", [429, 500, 502, 503])
def test_validate_rate_limit_and_5xx_are_soft_fail(no_berget_env, status):
    responses.post(CHAT_URL, body="upstream trouble", status=status)

    result = validate_provider_key("berget", "some-key")

    assert result.ok is False
    assert result.provider_status == status
    assert not is_hard_fail(result)


@responses.activate
@pytest.mark.parametrize(
    "exc",
    [requests.ConnectionError("unreachable"), requests.Timeout("read timed out")],
    ids=["network", "timeout"],
)
def test_validate_network_error_and_timeout_are_soft_fail(no_berget_env, exc):
    responses.post(CHAT_URL, body=exc)

    result = validate_provider_key("berget", "some-key")

    assert result.ok is False
    assert result.provider_status is None
    assert not is_hard_fail(result)


def test_validate_uses_a_20s_timeout(no_berget_env):
    """The probe gives Berget 20 seconds to answer."""
    assert BERGET_PROBE_TIMEOUT_SECONDS == 20
    with patch("agentic_project_service.services.provider_validator.requests.post") as post:
        post.return_value.status_code = 200
        validate_provider_key("berget", "good-key")
    assert post.call_args.kwargs["timeout"] == 20


@responses.activate
def test_validate_honours_berget_api_base(monkeypatch):
    monkeypatch.setenv("BERGET_API_BASE", "https://berget-proxy.example/v1/")
    responses.post("https://berget-proxy.example/v1/chat/completions", json={}, status=200)

    assert validate_provider_key("berget", "good-key").ok is True


@responses.activate
@pytest.mark.parametrize("value", ["", "   "])
def test_validate_empty_berget_api_base_falls_back_to_default(monkeypatch, value):
    monkeypatch.setenv("BERGET_API_BASE", value)
    responses.post(CHAT_URL, json={}, status=200)

    assert validate_provider_key("berget", "good-key").ok is True
    (call,) = responses.calls
    assert call.request.url == CHAT_URL


def test_soft_failed_byok_row_is_ignored_and_env_key_runs_the_model(monkeypatch):
    """Pins today's resolver behaviour: a soft fail (429/5xx/timeout) stores the
    BYOK row with is_valid=False, and the resolver reads only valid rows, so a
    pod that also has BERGET_API_KEY runs the project on the platform key until
    the user re-saves the BYOK key. (Berget's own 404 model_not_found / 400
    VALIDATION_ERROR / JSON 402 other than WALLET_NOT_SETUP don't land here:
    those count as valid.)"""
    rows = [
        SimpleNamespace(provider="berget", api_key_encrypted="byok-berget-key", is_valid=False),
        SimpleNamespace(provider="openai", api_key_encrypted="sk-openai", is_valid=True),
    ]

    def filter_by(**criteria):
        hits = [r for r in rows if all(getattr(r, k) == v for k, v in criteria.items())]
        return SimpleNamespace(all=lambda: hits)

    monkeypatch.setenv("BERGET_API_KEY", "env-berget-key")
    with (
        patch.object(ai_provider_keys_resolver, "AIProviderKey") as model,
        patch.object(ai_provider_keys_resolver, "decrypt_api_key", side_effect=lambda c: c),
    ):
        model.query.filter_by.side_effect = filter_by
        keys = get_all_user_provider_keys()

    assert keys == {"openai": "sk-openai"}
    assert resolve_api_key_for_model(FLASH, keys) == "env-berget-key"


@pytest.mark.parametrize(
    ("result", "is_valid"),
    [
        (ValidationResult(ok=False, provider_status=429, error="Provider returned 429"), False),
        (ValidationResult(ok=True, provider_status=404, error=None), True),
        (ValidationResult(ok=True, provider_status=402, error=None), True),
    ],
    ids=["429-soft-fail", "404-probe-broken", "402-not-wallet"],
)
def test_upsert_stores_berget_row_validity_from_the_probe(result, is_valid):
    """The save path stores what the validator decided: only a soft fail
    leaves an is_valid=False row behind."""
    with (
        patch.object(akeys_route, "validate_provider_key", return_value=result),
        patch.object(akeys_route, "encrypt_api_key", return_value="enc"),
        patch.object(akeys_route, "db") as db,
        patch.object(akeys_route, "AIProviderKey") as model,
    ):
        db.session.query.return_value.filter_by.return_value.first.return_value = None
        _, created, _ = akeys_route._upsert_key("berget", "berget-key")

    assert created is True
    assert model.call_args.kwargs["is_valid"] is is_valid
    assert (model.call_args.kwargs["last_validated_at"] is not None) is is_valid


def test_402_is_not_a_hard_fail_for_other_providers():
    """The 402 rule is Berget-specific; other providers keep 401/403 only."""
    with patch("agentic_project_service.services.provider_validator.requests.get") as get:
        get.return_value.status_code = 402
        result = validate_provider_key("openrouter", "sk-or")
    assert result.provider_status == 402
    assert not is_hard_fail(result)


# ---------------------------------------------------------------------------
# Model pickers, cost, context window
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", BERGET_MODELS)
def test_berget_models_are_offered_in_the_shared_picker(model):
    assert model in _LLM_MODEL_CHOICES


@pytest.mark.parametrize(
    "key",
    [
        "AGENT_DEFAULT_MODEL",
        "VISION_MODEL",
        "PAGEINDEX_INDEXING_MODEL",
        "GRAPHINDEX_INDEXING_MODEL",
        "GRAPHINDEX_ENRICHMENT_MODEL",
        "FULLDOC_SUMMARY_MODEL",
        "DOC2JSON_EXTRACTION_MODEL",
        "PAGEINDEX_RETRIEVAL_MODEL",
        "QUERY_ENRICHMENT_DEFAULT_MODEL",
        "METADATA_ENRICHMENT_DEFAULT_MODEL",
    ],
)
@pytest.mark.parametrize("model", BERGET_MODELS)
def test_berget_models_pass_model_setting_validation(key, model):
    ok, msg = validate_setting(key, model)
    assert ok, msg


@pytest.mark.parametrize("model", BERGET_MODELS)
def test_berget_models_are_kept_out_of_the_copilot_setting(model):
    """On purpose, pending a product decision: the workflow copilot does not
    offer Berget (nor do COPILOT_MODEL_OPTIONS, which the boot cost guard
    checks). Every other shared-picker model stays available to it."""
    ok, _ = validate_setting("copilot_model", model)
    assert not ok
    assert model not in SETTINGS_REGISTRY["copilot_model"].choices


def test_copilot_setting_keeps_every_non_berget_non_lyceum_model():
    assert SETTINGS_REGISTRY["copilot_model"].choices == [
        m for m in _LLM_MODEL_CHOICES if not m.startswith(("berget/", "lyceum/"))
    ]


def test_copilot_options_do_not_list_berget():
    from agentic_project_service.services.copilot_config import COPILOT_MODEL_OPTIONS

    assert not [m for _label, m in COPILOT_MODEL_OPTIONS if m.startswith("berget/")]


def test_completion_cost_uses_berget_prices():
    """USD per token, converted from EUR at 1.17 (GLM 0.25/0.50, Kimi 3.00/10.00)."""
    flash_in, flash_out = litellm.cost_per_token(
        model=FLASH, prompt_tokens=1_000_000, completion_tokens=1_000_000
    )
    kimi_in, kimi_out = litellm.cost_per_token(
        model=KIMI, prompt_tokens=1_000_000, completion_tokens=1_000_000
    )
    assert flash_in == pytest.approx(0.2925)
    assert flash_out == pytest.approx(0.585)
    assert kimi_in == pytest.approx(3.51)
    assert kimi_out == pytest.approx(11.70)


def test_completion_sets_response_cost(monkeypatch):
    """A (mocked, no network) litellm call on a Berget model comes back priced —
    the response_cost the cloud billing logger charges from."""
    monkeypatch.setenv("BERGET_API_KEY", "env-berget-key")
    resp = litellm.completion(
        model=FLASH, messages=[{"role": "user", "content": "hi"}], mock_response="hello"
    )
    cost = litellm.completion_cost(completion_response=resp)
    expected = resp.usage.prompt_tokens * 0.2925e-6 + resp.usage.completion_tokens * 0.585e-6
    assert cost == pytest.approx(expected)
    assert cost > 0


@pytest.mark.parametrize("model", BERGET_MODELS)
def test_berget_capabilities(model):
    assert litellm.supports_function_calling(model=model)
    assert litellm.supports_vision(model=model)
    assert litellm.supports_reasoning(model=model)


@pytest.mark.parametrize(
    ("model", "window"),
    [(FLASH, 1_048_576), (KIMI, 320_000)],
)
def test_context_window_resolves_from_litellm(model, window):
    """agentic's compaction budget for the Berget ids comes from litellm's
    registry (OpenRouter's catalogue does not list them). GLM: 1048576, per
    Berget's overflow error; Kimi: 320000, a margin under Berget's 327680."""
    from agentic.agent import model_registry

    with patch.object(model_registry, "_openrouter_registry", return_value={}):
        assert model_registry.resolve_context_window(model) == window


def test_picker_takes_the_ids_agentic_exports():
    from agentic.llm.setup import BERGET_MODEL_IDS

    assert tuple(BERGET_MODEL_IDS) == BERGET_MODELS
    assert set(BERGET_MODEL_IDS) <= set(_LLM_MODEL_CHOICES)


# ---------------------------------------------------------------------------
# reasoning_effort — litellm drops it for an openai_like provider unless it is
# allow-listed. agentic's reasoning_call_kwargs adds the allow-list; the
# service's direct litellm calls must take their reasoning kwargs from it.
# ---------------------------------------------------------------------------


def test_litellm_drops_reasoning_effort_for_berget_unless_allow_listed():
    from litellm.utils import get_optional_params

    common = {
        "model": "zai-org/GLM-5.3-Flash",
        "custom_llm_provider": "berget",
        "reasoning_effort": "high",
        "drop_params": True,
    }
    assert "reasoning_effort" not in get_optional_params(**common)
    kept = get_optional_params(**common, allowed_openai_params=["reasoning_effort"])
    assert kept["reasoning_effort"] == "high"


@pytest.mark.parametrize("model", BERGET_MODELS)
def test_reasoning_call_kwargs_allow_lists_reasoning_effort_for_berget(model):
    from agentic.llm.routing import maybe_route_through_responses, reasoning_call_kwargs

    routed = maybe_route_through_responses(model, "high")
    assert routed == model
    kwargs = reasoning_call_kwargs("high", routed)
    assert kwargs["reasoning_effort"] == "high"
    assert kwargs["allowed_openai_params"] == ["reasoning_effort"]


def test_query_enrichment_forwards_reasoning_effort_for_berget(monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace

    from agentic_project_service.services import query_enrichment

    @contextmanager
    def fake_key(model):
        yield "berget-key"

    captured = {}

    def fake_completion(**kwargs):
        captured.update(kwargs)
        message = SimpleNamespace(content='{"enriched_query": "q", "keyword_query": "k"}')
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )

    monkeypatch.setattr(query_enrichment, "with_llm_key", fake_key)
    monkeypatch.setattr(litellm, "completion", fake_completion)

    query_enrichment.enrich_query(
        "what is the notice period?", "hybrid", model=FLASH, reasoning_effort="high"
    )

    assert captured["model"] == FLASH
    assert captured["api_key"] == "berget-key"
    assert captured["reasoning_effort"] == "high"
    assert captured["allowed_openai_params"] == ["reasoning_effort"]


def test_no_direct_litellm_call_passes_reasoning_effort_itself():
    """Every litellm.(a)completion call in the service must take reasoning
    params from agentic's reasoning_call_kwargs (``**kwargs``), never as a
    literal ``reasoning_effort=`` keyword: a literal one is silently dropped
    for Berget, which needs ``allowed_openai_params`` alongside it.

    Literal ``reasoning_effort=`` keyword only: this does NOT catch
    ``**{"reasoning_effort": ...}``, a hand-built ``completion(**kw)``, an
    aliased import (``acompletion as ac``), ``functools.partial`` or
    ``extra_body``. None of those exist in the service today."""
    import ast
    from pathlib import Path

    import agentic_project_service

    root = Path(agentic_project_service.__file__).parent
    offenders = []
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if name not in ("completion", "acompletion"):
                continue
            if any(kw.arg == "reasoning_effort" for kw in node.keywords):
                offenders.append(f"{path.relative_to(root)}:{node.lineno}")
    assert not offenders, f"pass reasoning via reasoning_call_kwargs instead: {offenders}"


@pytest.mark.parametrize("model", BERGET_MODELS)
def test_berget_declares_every_reasoning_effort_it_accepts(model):
    """Berget accepts exactly these values (anything else → 400), so each is
    sent as requested rather than rounded onto a narrower ladder."""
    from agentic.llm.routing import reasoning_call_kwargs, supported_reasoning_efforts

    levels = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
    assert set(litellm.get_model_info(model)["reasoning_effort_levels"]) == levels
    assert supported_reasoning_efforts(model) == levels
    for effort in ("medium", "xhigh", "max"):
        assert reasoning_call_kwargs(effort, model)["reasoning_effort"] == effort
