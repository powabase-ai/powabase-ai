"""Berget AI provider: key routing, key validation, picker and model metadata.

Berget (EU-hosted, OpenAI-compatible) has no provider of its own in litellm.
powabase-agentic registers ``berget`` as an openai_like provider plus the two
models below; ``tests/conftest.py`` stands that registration in when the
installed agentic predates it (tests/support/berget_registration.py), so these
tests run against litellm's real resolution, cost and capability lookups.
"""

from __future__ import annotations

import json
from unittest.mock import patch

import litellm
import pytest
import requests
import responses
from flask import Flask

from agentic_project_service.routes import ai_provider_keys as akeys_route
from agentic_project_service.services import llm_availability
from agentic_project_service.services.ai_provider_keys_resolver import (
    ProviderKeyDecryptDropped,
    project_has_byok_for_model,
    resolve_api_key_for_model,
    resolve_api_key_or_raise_for_drop_using,
)
from agentic_project_service.services.provider_validator import (
    BERGET_DEFAULT_API_BASE,
    BERGET_PROBE_MODEL,
    is_hard_fail,
    validate_provider_key,
)
from agentic_project_service.services.settings_registry import (
    _LLM_MODEL_CHOICES,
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
    keys = {"openai": "sk-openai", "openrouter": "sk-or"}
    assert resolve_api_key_for_model(KIMI, keys) is None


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
    for env in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "OPENROUTER_API_KEY"):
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


@responses.activate
def test_validate_upstream_5xx_is_soft_fail(no_berget_env):
    responses.post(CHAT_URL, body="bad gateway", status=502)

    result = validate_provider_key("berget", "some-key")

    assert result.ok is False
    assert result.provider_status == 502
    assert not is_hard_fail(result)


@responses.activate
def test_validate_network_error_is_soft_fail(no_berget_env):
    responses.post(CHAT_URL, body=requests.ConnectionError("unreachable"))

    result = validate_provider_key("berget", "some-key")

    assert result.ok is False
    assert result.provider_status is None
    assert not is_hard_fail(result)


@responses.activate
def test_validate_honours_berget_api_base(monkeypatch):
    monkeypatch.setenv("BERGET_API_BASE", "https://berget-proxy.example/v1/")
    responses.post("https://berget-proxy.example/v1/chat/completions", json={}, status=200)

    assert validate_provider_key("berget", "good-key").ok is True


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


@pytest.mark.parametrize("model", BERGET_MODELS)
def test_context_window_resolves_to_320k(model):
    """agentic's compaction budget for the Berget ids comes from litellm's
    registry (OpenRouter's catalogue does not list them)."""
    from agentic.agent import model_registry

    with patch.object(model_registry, "_openrouter_registry", return_value={}):
        assert model_registry.resolve_context_window(model) == 320_000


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
    for Berget, which needs ``allowed_openai_params`` alongside it."""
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
