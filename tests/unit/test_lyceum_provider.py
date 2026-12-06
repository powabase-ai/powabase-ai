"""Lyceum provider: key routing, key validation, pickers and model metadata.

Lyceum (OpenAI-compatible) has no provider of its own in litellm.
powabase-agentic registers ``lyceum`` as an openai_like provider plus the
three models below, as it does for Berget, so these tests run against
litellm's real resolution, cost and capability lookups. Nothing here touches
the network: every HTTP answer is mocked.
"""

from __future__ import annotations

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
    LYCEUM_BAD_KEY_TYPE,
    LYCEUM_DEFAULT_API_BASE,
    LYCEUM_VALIDATION_TIMEOUT_SECONDS,
    ValidationResult,
    is_hard_fail,
    validate_provider_key,
)
from agentic_project_service.services.settings_registry import (
    _LLM_MODEL_CHOICES,
    SETTINGS_REGISTRY,
    validate_setting,
)

KIMI = "lyceum/moonshotai/kimi-k3.1-pro"
GLM = "lyceum/z-ai/glm-5.3"
FLASH = "lyceum/z-ai/glm-5.3-flash"
LYCEUM_MODELS = (KIMI, GLM, FLASH)
# GLM-5.3 takes text only; the other two also take images.
VISION_MODELS = (KIMI, FLASH)
MODELS_URL = f"{LYCEUM_DEFAULT_API_BASE}/models"
MODEL_LIST = {"object": "list", "data": [{"id": "z-ai/glm-5.3", "object": "model"}]}


def _lyceum_error(type_, message="x"):
    """Lyceum's error body: message, type and param, and no ``code``."""
    return {"error": {"message": message, "type": type_, "param": None}}


BAD_KEY = _lyceum_error(LYCEUM_BAD_KEY_TYPE, "not authenticated")


@pytest.fixture
def no_lyceum_env(monkeypatch):
    monkeypatch.delenv("LYCEUM_API_KEY", raising=False)
    monkeypatch.delenv("LYCEUM_API_BASE", raising=False)


# ---------------------------------------------------------------------------
# Provider resolution and key routing
# ---------------------------------------------------------------------------


def test_default_api_base():
    assert LYCEUM_DEFAULT_API_BASE == "https://api.lyceum.technology/openai/v1"


@pytest.mark.parametrize("model", LYCEUM_MODELS)
def test_litellm_resolves_lyceum_provider(model, no_lyceum_env):
    _, provider, _, api_base = litellm.get_llm_provider(model)
    assert provider == "lyceum"
    assert api_base.rstrip("/") == LYCEUM_DEFAULT_API_BASE


@pytest.mark.parametrize("model", LYCEUM_MODELS)
def test_env_key_is_used_without_byok(model, monkeypatch):
    """The pod's LYCEUM_API_KEY runs Lyceum models when no BYOK row exists."""
    monkeypatch.setenv("LYCEUM_API_KEY", "env-lyceum-key")
    assert resolve_api_key_for_model(model, {}) == "env-lyceum-key"


def test_byok_row_wins_over_env_key(monkeypatch):
    monkeypatch.setenv("LYCEUM_API_KEY", "env-lyceum-key")
    assert resolve_api_key_for_model(GLM, {"lyceum": "byok-lyceum-key"}) == "byok-lyceum-key"


def test_other_providers_keys_are_not_used_for_lyceum(no_lyceum_env, monkeypatch):
    """No Lyceum key: the resolver refuses rather than answer None, which
    would let litellm send the request with OPENAI_API_KEY."""
    monkeypatch.setenv("BERGET_API_KEY", "env-berget-key")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-platform-openai")
    keys = {"openai": "sk-openai", "openrouter": "sk-or", "berget": "berget-key"}
    with pytest.raises(ProviderKeyMissing) as exc_info:
        resolve_api_key_for_model(KIMI, keys)
    assert exc_info.value.provider == "lyceum"
    assert exc_info.value.code == "provider_key_missing"
    assert "Settings → LLM Provider Keys" in str(exc_info.value)


def test_lyceum_key_is_not_used_for_other_providers(monkeypatch):
    monkeypatch.setenv("LYCEUM_API_KEY", "env-lyceum-key")
    monkeypatch.delenv("BERGET_API_KEY", raising=False)
    with pytest.raises(ProviderKeyMissing) as exc_info:
        resolve_api_key_for_model("berget/zai-org/GLM-5.3-Flash", {"lyceum": "byok"})
    assert exc_info.value.provider == "berget"


def test_dropped_lyceum_key_raises_actionable_error(no_lyceum_env):
    with pytest.raises(ProviderKeyDecryptDropped) as exc_info:
        resolve_api_key_or_raise_for_drop_using(FLASH, {}, ["lyceum"])
    assert exc_info.value.provider == "lyceum"


def test_dropped_lyceum_key_does_not_raise_when_env_key_covers_it(monkeypatch):
    monkeypatch.setenv("LYCEUM_API_KEY", "env-lyceum-key")
    assert resolve_api_key_or_raise_for_drop_using(FLASH, {}, ["lyceum"]) == "env-lyceum-key"


def test_project_has_byok_for_lyceum_model():
    with patch.object(llm_availability, "list_byok_providers", return_value=frozenset({"lyceum"})):
        assert project_has_byok_for_model(KIMI) is True
    with patch.object(llm_availability, "list_byok_providers", return_value=frozenset({"berget"})):
        assert project_has_byok_for_model(KIMI) is False


def test_check_model_available_admits_env_key(monkeypatch):
    """No BYOK row, LYCEUM_API_KEY on the pod → the run is not blocked."""
    monkeypatch.setenv("LYCEUM_API_KEY", "env-lyceum-key")
    with patch.object(llm_availability, "list_byok_providers", return_value=frozenset()):
        llm_availability.check_model_available(FLASH)


def test_check_model_available_admits_byok_row(no_lyceum_env):
    with patch.object(llm_availability, "list_byok_providers", return_value=frozenset({"lyceum"})):
        llm_availability.check_model_available(KIMI)


def test_check_model_available_rejects_without_any_key(no_lyceum_env):
    app = Flask(__name__)
    with (
        patch.object(llm_availability, "list_byok_providers", return_value=frozenset()),
        app.test_request_context("/"),
        pytest.raises(Exception) as exc_info,
    ):
        llm_availability.check_model_available(GLM)
    assert getattr(exc_info.value, "code", None) == 400
    assert "lyceum" in (getattr(exc_info.value, "description", "") or "")


def test_lyceum_is_a_storable_byok_provider():
    assert "lyceum" in akeys_route.ALLOWED_PROVIDERS


@patch(
    "agentic_project_service.auth.decode_jwt",
    return_value={"role": "service_role", "is_service_role": True},
)
def test_platform_supported_lists_lyceum_when_env_key_set(_jwt, monkeypatch):
    for env in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "OPENROUTER_API_KEY",
        "BERGET_API_KEY",
    ):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setenv("LYCEUM_API_KEY", "env-lyceum-key")
    app = Flask(__name__)
    app.register_blueprint(akeys_route.ai_provider_keys_bp)
    with app.test_client() as client:
        resp = client.get(
            "/api/ai-provider-keys/platform_supported",
            headers={"Authorization": "Bearer fake.jwt.token"},
        )
    assert resp.status_code == 200
    assert resp.get_json()["providers"] == ["lyceum"]


# ---------------------------------------------------------------------------
# Key validation — Lyceum's GET /models needs a key, so the check lists the
# models. Only a 200 carrying the list is "valid"; only Lyceum's own 401
# (error.type unauthorized_error, there is no error.code) is "invalid";
# everything else is a soft failure. Bodies and statuses below are the ones
# measured live on 2026-12-06.
# ---------------------------------------------------------------------------


@responses.activate
def test_validate_good_key_lists_models_and_spends_no_tokens(no_lyceum_env):
    responses.get(MODELS_URL, json=MODEL_LIST, status=200)

    result = validate_provider_key("lyceum", "lk_good")

    assert result == ValidationResult(ok=True, provider_status=200, error=None)
    assert not is_hard_fail(result)
    (call,) = responses.calls
    assert call.request.method == "GET"
    assert call.request.url == MODELS_URL
    assert call.request.headers["Authorization"] == "Bearer lk_good"
    assert not call.request.body


@responses.activate
def test_validate_empty_model_list_is_valid(no_lyceum_env):
    """A 200 whose data is an empty list is still Lyceum's /models answering:
    the key authenticated."""
    responses.get(MODELS_URL, json={"object": "list", "data": []}, status=200)

    result = validate_provider_key("lyceum", "lk_good")

    assert result == ValidationResult(ok=True, provider_status=200, error=None)


@responses.activate
def test_validate_bad_key_type_with_padding_is_still_a_hard_fail(no_lyceum_env):
    responses.get(MODELS_URL, json=_lyceum_error(f" {LYCEUM_BAD_KEY_TYPE} "), status=401)

    assert is_hard_fail(validate_provider_key("lyceum", "lk_bad"))


@responses.activate
def test_validate_bad_key_is_hard_fail(no_lyceum_env):
    """Lyceum's answer for a bad, unknown or missing key."""
    responses.get(MODELS_URL, json=BAD_KEY, status=401)

    result = validate_provider_key("lyceum", "lk_bad")

    assert result.ok is False
    assert result.provider_status == 401
    assert is_hard_fail(result)
    assert result.error == "Provider returned 401: not authenticated"


@responses.activate
@pytest.mark.parametrize(
    ("status", "kwargs"),
    [
        # A 401/403 that is not Lyceum's own unauthorized_error (a proxy, a
        # wrong LYCEUM_API_BASE) is not a verdict on the key.
        (401, {"body": "Unauthorized", "content_type": "text/plain"}),
        (401, {"json": _lyceum_error("invalid_request_error")}),
        (401, {"json": {"message": "Unauthorized"}}),
        (401, {"json": {"error": "Unauthorized"}}),
        (401, {"json": {"error": {"message": "x", "code": LYCEUM_BAD_KEY_TYPE}}}),
        (401, {"json": [LYCEUM_BAD_KEY_TYPE]}),
        (403, {"json": _lyceum_error(LYCEUM_BAD_KEY_TYPE)}),
        (403, {"body": "Forbidden", "content_type": "text/plain"}),
        (400, {"json": _lyceum_error("bad_request_error")}),
        # GET https://api.lyceum.technology/openai/models (no /v1), any key.
        (404, {"json": _lyceum_error("not_found_error", "not found")}),
        # GET https://api.lyceum.technology/models (no /openai/v1), any key.
        (404, {"json": {"detail": "Not Found"}}),
        (404, {"body": "Not Found", "content_type": "text/plain"}),
        (402, {"json": _lyceum_error("payment_required_error")}),
        (429, {"body": "slow down", "content_type": "text/plain"}),
        (500, {"body": "upstream trouble", "content_type": "text/plain"}),
        (502, {"body": "<html>Bad Gateway</html>", "content_type": "text/html"}),
        (503, {"json": _lyceum_error("service_unavailable_error")}),
    ],
    ids=[
        "401-plain-text",
        "401-other-type",
        "401-no-error-object",
        "401-error-is-a-string",
        "401-type-in-code-field",
        "401-json-list",
        "403-unauthorized-error",
        "403-plain-text",
        "400-bad-request",
        "404-not-found-error",
        "404-detail-not-found",
        "404-plain-text",
        "402",
        "429",
        "500",
        "502-html",
        "503",
    ],
)
def test_validate_any_other_answer_is_a_soft_fail_never_valid(no_lyceum_env, status, kwargs):
    responses.get(MODELS_URL, status=status, **kwargs)

    result = validate_provider_key("lyceum", "lk_some")

    assert result.ok is False
    assert result.provider_status == status
    assert str(status) in result.error
    assert not is_hard_fail(result)


@responses.activate
@pytest.mark.parametrize(
    "kwargs",
    [
        {"body": "OK", "content_type": "text/plain"},
        {"body": "<html>Welcome</html>", "content_type": "text/html"},
        {"json": {"status": "ok"}},
        {"json": {"data": "not-a-list"}},
        {"json": ["z-ai/glm-5.3"]},
    ],
    ids=["plain-text", "html", "json-without-data", "data-not-a-list", "json-list"],
)
def test_validate_200_that_is_not_a_model_list_is_a_soft_fail(no_lyceum_env, caplog, kwargs):
    """A 200 from something other than Lyceum's /models (a landing page, a
    proxy, a wrong LYCEUM_API_BASE) would be given for any key, so it never
    makes one valid."""
    responses.get(MODELS_URL, status=200, **kwargs)

    with caplog.at_level(logging.ERROR, logger="agentic_project_service"):
        result = validate_provider_key("lyceum", "lk_some")

    assert result.ok is False
    assert result.provider_status == 200
    assert not is_hard_fail(result)
    assert any(
        r.levelno == logging.ERROR and "LYCEUM_API_BASE" in r.getMessage() for r in caplog.records
    )


@responses.activate
@pytest.mark.parametrize(
    ("base", "body"),
    [
        ("https://api.lyceum.technology", {"detail": "Not Found"}),
        ("https://api.lyceum.technology/openai", _lyceum_error("not_found_error", "not found")),
    ],
    ids=["no-openai-v1", "no-v1"],
)
def test_validate_wrong_lyceum_api_base_does_not_accept_or_reject_any_key(monkeypatch, base, body):
    monkeypatch.setenv("LYCEUM_API_BASE", base)
    responses.get(f"{base}/models", json=body, status=404)

    result = validate_provider_key("lyceum", "lk_garbage")

    assert result.ok is False
    assert not is_hard_fail(result)


@responses.activate
@pytest.mark.parametrize("status", [401, 403, 404])
def test_validate_unexpected_401_403_404_is_logged_pointing_at_the_base(
    no_lyceum_env, caplog, status
):
    responses.get(MODELS_URL, body="nope", status=status, content_type="text/plain")

    with caplog.at_level(logging.ERROR, logger="agentic_project_service"):
        validate_provider_key("lyceum", "lk_some")

    assert any(
        r.levelno == logging.ERROR and "LYCEUM_API_BASE" in r.getMessage() for r in caplog.records
    )


@responses.activate
@pytest.mark.parametrize(
    ("status", "body"),
    [
        (403, _lyceum_error("forbidden_error", "not allowed")),
        (401, _lyceum_error("invalid_request_error")),
    ],
    ids=["403-forbidden-error", "401-other-type"],
)
def test_validate_lyceum_json_refusal_is_a_warning_not_a_base_url_error(
    no_lyceum_env, caplog, status, body
):
    """A 401/403 with a typed JSON error is most likely Lyceum itself refusing
    the check: logged as a WARNING, without blaming LYCEUM_API_BASE."""
    responses.get(MODELS_URL, json=body, status=status)

    with caplog.at_level(logging.WARNING, logger="agentic_project_service"):
        result = validate_provider_key("lyceum", "lk_some")

    assert not is_hard_fail(result)
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    (warning,) = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert str(status) in warning.getMessage()
    assert "LYCEUM_API_BASE" not in warning.getMessage()


@responses.activate
@pytest.mark.parametrize(
    "exc",
    [requests.ConnectionError("unreachable"), requests.Timeout("read timed out")],
    ids=["network", "timeout"],
)
def test_validate_network_error_and_timeout_are_soft_fail(no_lyceum_env, exc):
    responses.get(MODELS_URL, body=exc)

    result = validate_provider_key("lyceum", "lk_some")

    assert result.ok is False
    assert result.provider_status is None
    assert not is_hard_fail(result)


def test_validate_uses_a_10s_timeout(no_lyceum_env):
    assert LYCEUM_VALIDATION_TIMEOUT_SECONDS == 10
    with patch("agentic_project_service.services.provider_validator.requests.get") as get:
        get.return_value.status_code = 200
        get.return_value.json.return_value = MODEL_LIST
        assert validate_provider_key("lyceum", "lk_good").ok is True
    assert get.call_args.kwargs["timeout"] == 10


@responses.activate
def test_validate_honours_lyceum_api_base(monkeypatch):
    monkeypatch.setenv("LYCEUM_API_BASE", "https://lyceum-proxy.example/openai/v1/")
    responses.get("https://lyceum-proxy.example/openai/v1/models", json=MODEL_LIST, status=200)

    assert validate_provider_key("lyceum", "lk_good").ok is True


@responses.activate
@pytest.mark.parametrize("value", ["", "   "])
def test_validate_empty_lyceum_api_base_falls_back_to_default(monkeypatch, value):
    monkeypatch.setenv("LYCEUM_API_BASE", value)
    responses.get(MODELS_URL, json=MODEL_LIST, status=200)

    assert validate_provider_key("lyceum", "lk_good").ok is True
    (call,) = responses.calls
    assert call.request.url == MODELS_URL


@responses.activate
@pytest.mark.parametrize(
    ("status", "kwargs"),
    [
        (200, {"body": "OK", "content_type": "text/plain"}),
        (401, {"json": BAD_KEY}),
        (403, {"body": "Forbidden", "content_type": "text/plain"}),
        (404, {"json": {"detail": "Not Found"}}),
        (500, {"body": "upstream trouble", "content_type": "text/plain"}),
    ],
    ids=["200-not-a-list", "401-bad-key", "403", "404", "500"],
)
def test_validate_never_logs_or_returns_the_key(no_lyceum_env, caplog, status, kwargs):
    responses.get(MODELS_URL, status=status, **kwargs)

    with caplog.at_level(logging.DEBUG):
        result = validate_provider_key("lyceum", "lk_secret_value")

    assert "lk_secret_value" not in caplog.text
    assert "lk_secret_value" not in (result.error or "")


@pytest.mark.parametrize("status", [401, 403])
def test_plain_401_403_still_hard_fails_for_other_providers(status):
    """Reading the verdict from the error body is Lyceum-specific; the other
    providers keep failing hard on any 401/403."""
    with patch("agentic_project_service.services.provider_validator.requests.get") as get:
        get.return_value.status_code = status
        get.return_value.json.side_effect = ValueError("not json")
        result = validate_provider_key("openrouter", "sk-or")
    assert result.provider_status == status
    assert is_hard_fail(result)


def test_soft_failed_byok_row_is_ignored_and_env_key_runs_the_model(monkeypatch):
    """A soft fail stores the BYOK row with is_valid=False, and the resolver
    reads only valid rows, so a pod that also has LYCEUM_API_KEY runs the
    project on the platform key until the user re-saves the BYOK key. Same as
    every other provider."""
    rows = [
        SimpleNamespace(provider="lyceum", api_key_encrypted="byok-lyceum-key", is_valid=False),
        SimpleNamespace(provider="openai", api_key_encrypted="sk-openai", is_valid=True),
    ]

    def filter_by(**criteria):
        hits = [r for r in rows if all(getattr(r, k) == v for k, v in criteria.items())]
        return SimpleNamespace(all=lambda: hits)

    monkeypatch.setenv("LYCEUM_API_KEY", "env-lyceum-key")
    with (
        patch.object(ai_provider_keys_resolver, "AIProviderKey") as model,
        patch.object(ai_provider_keys_resolver, "decrypt_api_key", side_effect=lambda c: c),
    ):
        model.query.filter_by.side_effect = filter_by
        keys = get_all_user_provider_keys()

    assert keys == {"openai": "sk-openai"}
    assert resolve_api_key_for_model(FLASH, keys) == "env-lyceum-key"


def _upsert_with(result):
    with (
        patch.object(akeys_route, "validate_provider_key", return_value=result),
        patch.object(akeys_route, "encrypt_api_key", return_value="enc"),
        patch.object(akeys_route, "db") as db,
        patch.object(akeys_route, "AIProviderKey") as model,
    ):
        db.session.query.return_value.filter_by.return_value.first.return_value = None
        _, created, _ = akeys_route._upsert_key("lyceum", "lk_key")
    return created, model.call_args.kwargs


@pytest.mark.parametrize(
    ("result", "is_valid"),
    [
        (ValidationResult(ok=True, provider_status=200, error=None), True),
        (ValidationResult(ok=False, provider_status=429, error="Provider returned 429"), False),
        (ValidationResult(ok=False, provider_status=404, error="Provider returned 404"), False),
        (
            ValidationResult(
                ok=False,
                provider_status=401,
                error="Provider returned 401",
                not_a_key_verdict=True,
            ),
            False,
        ),
        (
            ValidationResult(ok=False, provider_status=200, error="Provider returned 200"),
            False,
        ),
    ],
    ids=["200-valid", "429-soft", "404-soft", "401-not-lyceums-answer", "200-not-a-list"],
)
def test_upsert_stores_lyceum_row_validity_from_the_check(result, is_valid):
    """The save path stores what the validator decided: a soft fail saves the
    row as not validated, and only a 200 with the model list saves it valid."""
    created, stored = _upsert_with(result)

    assert created is True
    assert stored["is_valid"] is is_valid
    assert (stored["last_validated_at"] is not None) is is_valid


def test_upsert_rejects_a_key_lyceum_does_not_accept():
    result = ValidationResult(
        ok=False, provider_status=401, error="Provider returned 401: not authenticated"
    )
    with pytest.raises(ValueError, match="not authenticated"):
        _upsert_with(result)


# ---------------------------------------------------------------------------
# Model pickers, capabilities, cost, context window
# ---------------------------------------------------------------------------


def test_picker_takes_the_ids_agentic_exports():
    from agentic.llm.setup import LYCEUM_MODEL_IDS

    assert set(LYCEUM_MODEL_IDS) == set(LYCEUM_MODELS)
    assert set(LYCEUM_MODEL_IDS) <= set(_LLM_MODEL_CHOICES)


@pytest.mark.parametrize("model", LYCEUM_MODELS)
def test_lyceum_models_are_offered_in_the_shared_picker(model):
    assert model in _LLM_MODEL_CHOICES


@pytest.mark.parametrize(
    "key",
    [
        "AGENT_DEFAULT_MODEL",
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
@pytest.mark.parametrize("model", LYCEUM_MODELS)
def test_lyceum_models_pass_model_setting_validation(key, model):
    ok, msg = validate_setting(key, model)
    assert ok, msg


@pytest.mark.parametrize("model", LYCEUM_MODELS)
def test_lyceum_capabilities(model):
    assert litellm.supports_function_calling(model=model)
    assert litellm.supports_reasoning(model=model)
    assert litellm.supports_vision(model=model) is (model in VISION_MODELS)


@pytest.mark.parametrize("model", VISION_MODELS)
def test_vision_setting_offers_the_lyceum_models_that_take_images(model):
    ok, msg = validate_setting("VISION_MODEL", model)
    assert ok, msg


def test_vision_setting_does_not_offer_text_only_glm():
    """lyceum/z-ai/glm-5.3 answers 400 to an image part, so it is not a
    choice for the model that analyses images."""
    ok, _ = validate_setting("VISION_MODEL", GLM)
    assert not ok
    assert GLM not in SETTINGS_REGISTRY["VISION_MODEL"].choices


def test_vision_setting_keeps_every_other_shared_picker_model():
    assert SETTINGS_REGISTRY["VISION_MODEL"].choices == [m for m in _LLM_MODEL_CHOICES if m != GLM]


def test_vision_setting_follows_what_agentic_declares_for_each_lyceum_model():
    """The picker reads agentic's own entries (LYCEUM_MODELS), not litellm's
    model map, whose entry for a model can come from litellm itself."""
    from agentic.llm.setup import LYCEUM_MODELS as declared

    offered = SETTINGS_REGISTRY["VISION_MODEL"].choices
    assert set(declared) == set(LYCEUM_MODELS)
    for model, entry in declared.items():
        assert (model in offered) is entry["supports_vision"]


@pytest.mark.parametrize("model", LYCEUM_MODELS)
def test_lyceum_models_are_kept_out_of_the_copilot_setting(model):
    """As for Berget, pending a product decision: the workflow copilot does
    not offer Lyceum (nor do COPILOT_MODEL_OPTIONS, which the boot cost guard
    checks)."""
    ok, _ = validate_setting("copilot_model", model)
    assert not ok
    assert model not in SETTINGS_REGISTRY["copilot_model"].choices


def test_copilot_options_do_not_list_lyceum():
    from agentic_project_service.services.copilot_config import COPILOT_MODEL_OPTIONS

    assert not [m for _label, m in COPILOT_MODEL_OPTIONS if m.startswith("lyceum/")]


@pytest.mark.parametrize(
    ("model", "usd_in", "usd_cached_in", "usd_out"),
    [
        (KIMI, 2.00, 0.20, 10.00),
        (GLM, 1.40, 0.26, 4.40),
        (FLASH, 0.20, 0.05, 0.50),
    ],
)
def test_cost_uses_lyceum_list_prices(model, usd_in, usd_cached_in, usd_out):
    """USD per 1M tokens as Lyceum lists them (no conversion)."""
    cost_in, cost_out = litellm.cost_per_token(
        model=model, prompt_tokens=1_000_000, completion_tokens=1_000_000
    )
    assert cost_in == pytest.approx(usd_in)
    assert cost_out == pytest.approx(usd_out)
    info = litellm.get_model_info(model)
    assert info["cache_read_input_token_cost"] * 1_000_000 == pytest.approx(usd_cached_in)


def test_completion_sets_response_cost(monkeypatch):
    """A (mocked, no network) litellm call on a Lyceum model comes back
    priced — the response_cost a billing logger would charge from."""
    monkeypatch.setenv("LYCEUM_API_KEY", "env-lyceum-key")
    resp = litellm.completion(
        model=FLASH, messages=[{"role": "user", "content": "hi"}], mock_response="hello"
    )
    cost = litellm.completion_cost(completion_response=resp)
    expected = resp.usage.prompt_tokens * 0.20e-6 + resp.usage.completion_tokens * 0.50e-6
    assert cost == pytest.approx(expected)
    assert cost > 0


@pytest.mark.parametrize("model", LYCEUM_MODELS)
def test_context_window_and_max_output(model):
    """agentic's compaction budget for the Lyceum ids comes from litellm's
    registry (OpenRouter's catalogue does not list them). The window is the
    1000000 tokens the API enforces, not the 1048576 its model list states;
    max output is 65536 for all three."""
    from agentic.agent import model_registry

    with patch.object(model_registry, "_openrouter_registry", return_value={}):
        assert model_registry.resolve_context_window(model) == 1_000_000
    assert litellm.get_model_info(model)["max_output_tokens"] == 65_536


# ---------------------------------------------------------------------------
# reasoning_effort — litellm drops it for an openai_like provider unless it is
# allow-listed. agentic's reasoning_call_kwargs adds the allow-list; the
# service's direct litellm calls take their reasoning kwargs from it (the AST
# guard in test_berget_provider.py covers every call site).
# ---------------------------------------------------------------------------


def test_litellm_drops_reasoning_effort_for_lyceum_unless_allow_listed():
    from litellm.utils import get_optional_params

    common = {
        "model": "z-ai/glm-5.3",
        "custom_llm_provider": "lyceum",
        "reasoning_effort": "high",
        "drop_params": True,
    }
    assert "reasoning_effort" not in get_optional_params(**common)
    kept = get_optional_params(**common, allowed_openai_params=["reasoning_effort"])
    assert kept["reasoning_effort"] == "high"


@pytest.mark.parametrize("model", LYCEUM_MODELS)
def test_reasoning_call_kwargs_allow_lists_reasoning_effort_for_lyceum(model):
    from agentic.llm.routing import maybe_route_through_responses, reasoning_call_kwargs

    routed = maybe_route_through_responses(model, "high")
    assert routed == model
    kwargs = reasoning_call_kwargs("high", routed)
    assert kwargs["reasoning_effort"] == "high"
    assert kwargs["allowed_openai_params"] == ["reasoning_effort"]


GLM_EFFORTS = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
KIMI_EFFORTS = {"none", "low", "medium", "high", "max"}


@pytest.mark.parametrize(
    ("model", "levels"),
    [(KIMI, KIMI_EFFORTS), (GLM, GLM_EFFORTS), (FLASH, GLM_EFFORTS)],
)
def test_lyceum_declares_every_reasoning_effort_it_accepts(model, levels):
    """Each model's accepted values (anything else → 400) are declared, so an
    accepted one is sent as requested."""
    from agentic.llm.routing import reasoning_call_kwargs, supported_reasoning_efforts

    assert set(litellm.get_model_info(model)["reasoning_effort_levels"]) == levels
    assert supported_reasoning_efforts(model) == levels
    for effort in levels - {"none"}:
        assert reasoning_call_kwargs(effort, model)["reasoning_effort"] == effort


@pytest.mark.parametrize("effort", ["minimal", "xhigh"])
def test_kimi_is_never_sent_an_effort_lyceum_rejects(effort):
    """Kimi on Lyceum answers 400 to ``minimal`` and ``xhigh``; a request for
    either goes out as a level it accepts."""
    from agentic.llm.routing import reasoning_call_kwargs

    assert reasoning_call_kwargs(effort, KIMI)["reasoning_effort"] in KIMI_EFFORTS


def test_query_enrichment_forwards_reasoning_effort_for_lyceum(monkeypatch):
    from contextlib import contextmanager

    from agentic_project_service.services import query_enrichment

    @contextmanager
    def fake_key(model):
        yield "lyceum-key"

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
        "what is the notice period?", "hybrid", model=GLM, reasoning_effort="high"
    )

    assert captured["model"] == GLM
    assert captured["api_key"] == "lyceum-key"
    assert captured["reasoning_effort"] == "high"
    assert captured["allowed_openai_params"] == ["reasoning_effort"]


def test_the_stand_in_is_deleted_once_agentic_ships_lyceum():
    """tests/support/lyceum_registration.py stands in for agentic 0.10.0 and
    does nothing once that release is installed, so nothing else would notice
    it outliving the re-lock."""
    from tests.support import lyceum_registration

    if lyceum_registration.installed_agentic_has_lyceum():
        pytest.fail(
            "The installed powabase-agentic registers Lyceum itself: delete "
            "tests/support/lyceum_registration.py, its call in tests/conftest.py "
            "and this test."
        )
