"""Provider keys a run's caller supplies (services/run_provider_keys).

The request field is validated and taken out of the body; inside the run's
scope every key resolution answers the caller's key for a named provider
(never the project's or the platform's: no fallback); the billing adapter is
told which providers are on the caller's keys and every charge says so; and
the keys are redacted from responses, streamed chunks, stored errors and log
records. The keys in this file are obviously fake.
"""

from __future__ import annotations

import json
import logging
import pickle
from unittest.mock import MagicMock, patch

import pytest
from flask import Flask, Response, jsonify, request

from agentic_project_service.services import billing_port
from agentic_project_service.services import run_provider_keys as rpk
from agentic_project_service.services.ai_provider_keys_resolver import (
    ProviderKeyMissing,
    resolve_api_key_for_model,
    resolve_api_key_or_raise_for_drop_using,
)
from agentic_project_service.services.run_provider_keys import (
    RunKeyRequestError,
    accepts_run_provider_keys,
    caller_key_providers,
    in_run_key_scope,
    redact,
    refuses_run_provider_keys,
    run_key_scope,
    take_run_provider_keys,
)
from tests.support.billing import RecordingBillingAdapter

RUN_KEY = "sk-test-run-key-0000000000000000"
RUN_KEY_ANTHROPIC = "sk-test-run-key-anthropic-000000"
PROJECT_KEY = "sk-test-project-key-1111111111111"
ENV_KEY = "sk-test-env-key-22222222222222222"


@pytest.fixture(autouse=True)
def _noop_billing():
    saved = billing_port.get_billing_adapter()
    billing_port.set_billing_adapter(billing_port.NoopBillingAdapter())
    yield
    billing_port.set_billing_adapter(saved)


def _take(body, *, service=True, headers=None):
    return take_run_provider_keys(body, is_service_role=service, headers=headers)


# ===== The request field =====


@pytest.mark.parametrize("body", [{}, {"provider_keys": None}, {"provider_keys": {}}])
def test_absent_null_or_empty_means_no_caller_keys(body):
    assert _take(dict(body)) is None


def test_the_field_is_taken_out_of_the_body():
    body = {"message": "hi", "provider_keys": {"openai": RUN_KEY}}
    keys = _take(body)
    assert body == {"message": "hi"}
    assert keys.providers == frozenset({"openai"})
    assert keys.key_for_provider("openai") == RUN_KEY
    assert RUN_KEY not in repr(keys)
    with pytest.raises(TypeError):
        pickle.dumps(keys)


def test_provider_names_and_keys_are_normalized():
    keys = _take({"provider_keys": {" OpenAI ": f"  {RUN_KEY}\n"}})
    assert keys.key_for_provider("openai") == RUN_KEY


def test_an_end_user_may_not_send_keys():
    with pytest.raises(RunKeyRequestError) as raised:
        _take({"provider_keys": {"openai": RUN_KEY}}, service=False)
    assert raised.value.status == 403
    assert raised.value.code == "provider_keys_forbidden"


@pytest.mark.parametrize(
    "value",
    [
        "not-an-object",
        ["openai", RUN_KEY],
        {"openai": 12345678},
        {"openai": "short"},
        {"openai": "x" * 1025},
        {"openai": "sk-test-with space-000000"},
        {"openai": "sk-test-zero\u200bwidth-00000"},
        {"not-a-provider": RUN_KEY},
        {RUN_KEY: "openai"},  # name and key swapped
        {"openai": RUN_KEY, "OpenAI": RUN_KEY},
        {"openai": 'sk-test-quote"-0000000'},
        {"openai": "sk-test-backslash\\-00000"},
        {name: RUN_KEY for name in [*rpk.RUN_KEY_PROVIDERS, "extra"]},
    ],
)
def test_malformed_keys_are_refused_without_echoing_them(value):
    with pytest.raises(RunKeyRequestError) as raised:
        _take({"provider_keys": value})
    assert raised.value.status == 400
    body = json.dumps(raised.value.response_body())
    assert RUN_KEY not in body
    assert "not-a-provider" not in body


def test_known_providers_cover_every_project_key_provider():
    from agentic_project_service.routes.ai_provider_keys import ALLOWED_PROVIDERS

    assert ALLOWED_PROVIDERS <= rpk.RUN_KEY_PROVIDERS


def test_https_is_required_when_the_operator_says_so(monkeypatch):
    body = {"provider_keys": {"openai": RUN_KEY}}
    # Off by default: a plain-HTTP hop is allowed (local development).
    assert _take(dict(body), headers={"X-Forwarded-Proto": "http"}) is not None
    monkeypatch.setenv(rpk.REQUIRE_HTTPS_ENV, "true")
    with pytest.raises(RunKeyRequestError) as raised:
        _take(dict(body), headers={"X-Forwarded-Proto": "http"})
    assert raised.value.code == "provider_keys_require_https"
    assert _take(dict(body), headers={"X-Forwarded-Proto": "https"}) is not None


def test_an_adapter_that_cannot_meter_caller_keys_refuses_them():
    """A billing adapter without caller_keys_scope would charge the run's model
    calls as if the platform paid; the run is refused instead (501)."""

    class OldAdapter:
        def charge(self, **_):
            return billing_port.ChargeOutcome(charged=True)

    billing_port.set_billing_adapter(OldAdapter())
    assert billing_port.supports_caller_keys() is False
    with pytest.raises(RunKeyRequestError) as raised:
        _take({"provider_keys": {"openai": RUN_KEY}})
    assert raised.value.status == 501
    billing_port.set_billing_adapter(RecordingBillingAdapter())
    assert billing_port.supports_caller_keys() is True


# ===== Key resolution: the caller's key, never a fallback =====


def _keys(**kw):
    return _take({"provider_keys": kw})


def test_the_callers_key_wins_over_the_project_and_platform_keys(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", ENV_KEY)
    project = {"openai": PROJECT_KEY}
    with run_key_scope(_keys(openai=RUN_KEY)):
        assert resolve_api_key_for_model("gpt-4o-mini", project) == RUN_KEY
        assert resolve_api_key_for_model("openai/gpt-4o-mini", {}) == RUN_KEY
        assert resolve_api_key_or_raise_for_drop_using("gpt-4o-mini", project, ["openai"]) == (
            RUN_KEY
        )
    assert resolve_api_key_for_model("gpt-4o-mini", project) == PROJECT_KEY


def test_a_provider_the_caller_did_not_name_keeps_the_project_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", ENV_KEY)
    with run_key_scope(_keys(openai=RUN_KEY)):
        assert (
            resolve_api_key_for_model("anthropic/claude-sonnet-4-5", {"anthropic": PROJECT_KEY})
            == PROJECT_KEY
        )
        assert resolve_api_key_for_model("anthropic/claude-sonnet-4-5", {}) == ENV_KEY


def test_google_covers_gemini_and_vertex_models():
    """Neither Google route falls back to the project's stored google key."""
    project = {"google": PROJECT_KEY}
    with run_key_scope(_keys(google=RUN_KEY)):
        assert resolve_api_key_for_model("gemini/gemini-2.5-flash", project) == RUN_KEY
        assert resolve_api_key_for_model("vertex_ai/gemini-2.5-flash", project) == RUN_KEY


def test_an_openai_like_provider_needs_no_project_key(monkeypatch):
    monkeypatch.delenv("LYCEUM_API_KEY", raising=False)
    with pytest.raises(ProviderKeyMissing):
        resolve_api_key_for_model("lyceum/z-ai/glm-5.3-flash", {})
    with run_key_scope(_keys(lyceum=RUN_KEY)):
        assert resolve_api_key_for_model("lyceum/z-ai/glm-5.3-flash", {}) == RUN_KEY


def test_with_llm_key_yields_the_callers_key():
    """Tool and retrieval LLM calls (image analysis, query enrichment) resolve
    through with_llm_key."""
    from agentic_project_service.services import llm_call

    with patch.object(llm_call, "get_all_user_provider_keys", return_value={"openai": PROJECT_KEY}):
        with run_key_scope(_keys(openai=RUN_KEY)), llm_call.with_llm_key("gpt-4o-mini") as key:
            assert key == RUN_KEY
        with llm_call.with_llm_key("gpt-4o-mini") as key:
            assert key == PROJECT_KEY


def test_a_model_on_a_callers_key_is_available_without_any_other_key(monkeypatch):
    from werkzeug.exceptions import BadRequest

    from agentic_project_service.services import llm_availability

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with patch.object(llm_availability, "list_byok_providers", return_value=frozenset()):
        app = Flask(__name__)
        with app.test_request_context():
            with pytest.raises(BadRequest):
                llm_availability.check_model_available("openrouter/x-ai/grok-4")
            with run_key_scope(_keys(openrouter=RUN_KEY)):
                llm_availability.check_model_available("openrouter/x-ai/grok-4")


def test_query_embeddings_use_the_callers_key():
    from agentic_project_service.services import knowledge_search

    assert knowledge_search.query_embedding_key_kwargs("text-embedding-3-small") == {}
    fake = MagicMock()
    fake.data = [{"embedding": [0.1, 0.2]}]
    with (
        patch("litellm.embedding", return_value=fake) as embedding,
        run_key_scope(_keys(openai=RUN_KEY)),
    ):
        emb, dims = knowledge_search._embed_query_for_floor(
            "q", {"embedding_model": "text-embedding-3-small"}
        )
    assert (emb, dims) == ([0.1, 0.2], 2)
    assert embedding.call_args.kwargs["api_key"] == RUN_KEY


def test_query_embeddings_of_an_uncovered_provider_are_unchanged():
    from agentic_project_service.services import knowledge_search

    with run_key_scope(_keys(anthropic=RUN_KEY_ANTHROPIC)):
        assert knowledge_search.query_embedding_key_kwargs("text-embedding-3-small") == {}


def test_reranking_uses_the_callers_key():
    from agentic.knowledge.reranker import LiteLLMReranker

    fake = MagicMock()
    fake.results = [{"index": 0, "relevance_score": 0.5}]
    with patch("litellm.rerank", return_value=fake) as rerank, run_key_scope(_keys(cohere=RUN_KEY)):
        LiteLLMReranker(model="cohere/rerank-v3.5").rerank("q", ["d"])
    assert rerank.call_args.kwargs["api_key"] == RUN_KEY


# ===== Billing =====


def test_the_billing_adapter_is_told_which_providers_are_on_caller_keys():
    rec = RecordingBillingAdapter()
    billing_port.set_billing_adapter(rec)
    with run_key_scope(_keys(openai=RUN_KEY, anthropic=RUN_KEY_ANTHROPIC)):
        assert rec.active_caller_key_providers() == frozenset({"openai", "anthropic"})
    assert rec.caller_key_scopes == [frozenset({"openai", "anthropic"})]
    assert rec.active_caller_key_providers() == frozenset()


def test_charges_inside_a_caller_key_run_are_flagged_without_the_key():
    rec = RecordingBillingAdapter()
    billing_port.set_billing_adapter(rec)
    with run_key_scope(_keys(openai=RUN_KEY)):
        billing_port.charge(action="agent_run", metadata={"model": "gpt-4o-mini"})
        billing_port.charge(action="vector_search")
    billing_port.charge(action="agent_run")
    flagged, plain, outside = rec.charges
    assert flagged["metadata"] == {"model": "gpt-4o-mini", "caller_key_providers": ["openai"]}
    assert plain["metadata"] == {"caller_key_providers": ["openai"]}
    assert outside["metadata"] is None
    assert RUN_KEY not in json.dumps(rec.charges, default=str)


def test_the_noop_adapter_accepts_the_scope():
    assert billing_port.supports_caller_keys() is True
    with billing_port.caller_keys_scope(frozenset({"openai"})):
        pass


# ===== Scope lifetime and redaction =====


def test_caller_key_providers_is_none_outside_a_run():
    assert caller_key_providers() is None
    with run_key_scope(_keys(openai=RUN_KEY, google=RUN_KEY_ANTHROPIC)):
        assert caller_key_providers() == ["google", "openai"]


def test_in_run_key_scope_keeps_the_keys_redacted_after_the_request_scope_ends():
    """A run that finishes after its client disconnected still redacts."""
    import contextvars
    import threading

    started, release, seen = threading.Event(), threading.Event(), {}

    def finish():
        started.set()
        release.wait(5)
        seen["redacted"] = redact(f"bad key {RUN_KEY}")
        seen["providers"] = caller_key_providers()

    with run_key_scope(_keys(openai=RUN_KEY)):
        target = in_run_key_scope(finish)
        ctx = contextvars.copy_context()
        t = threading.Thread(target=lambda: ctx.run(target))
        t.start()
        started.wait(5)
    release.set()
    t.join(5)
    assert seen == {"redacted": "bad key [REDACTED]", "providers": ["openai"]}


def test_log_records_never_carry_the_key(caplog):
    import agentic_project_service.main  # noqa: F401  installs the redaction

    log = logging.getLogger("agentic_project_service.tests")
    with caplog.at_level(logging.INFO), run_key_scope(_keys(openai=RUN_KEY)):
        log.warning("provider said %s", f"Incorrect API key provided: {RUN_KEY}")
    assert RUN_KEY not in caplog.text
    assert "[REDACTED]" in caplog.text


# ===== The route decorators =====


def _app(view, decorator=accepts_run_provider_keys):
    app = Flask(__name__)
    app.add_url_rule("/run", "run", decorator(view), methods=["POST"])
    return app


@pytest.fixture
def service_role():
    with patch("agentic_project_service.auth.is_service_role_request", return_value=True):
        yield


def test_the_view_runs_in_the_scope_and_sees_no_keys_in_the_body(service_role):
    seen = {}

    def view():
        seen["body"] = dict(request.get_json())
        seen["providers"] = caller_key_providers()
        seen["key"] = resolve_api_key_for_model("gpt-4o-mini", {})
        return jsonify({"error": f"upstream: {RUN_KEY}"}), 500

    resp = (
        _app(view)
        .test_client()
        .post("/run", json={"message": "hi", "provider_keys": {"openai": RUN_KEY}})
    )
    assert seen == {"body": {"message": "hi"}, "providers": ["openai"], "key": RUN_KEY}
    assert resp.status_code == 500
    assert RUN_KEY not in resp.get_data(as_text=True)
    assert "[REDACTED]" in resp.get_data(as_text=True)


def test_a_streamed_body_runs_in_the_scope_and_is_redacted(service_role):
    def view():
        def generate():
            yield f"data: {json.dumps({'providers': caller_key_providers()})}\n\n"
            yield f"data: error with {RUN_KEY}\n\n".encode()

        return Response(generate(), mimetype="text/event-stream")

    resp = _app(view).test_client().post("/run", json={"provider_keys": {"openai": RUN_KEY}})
    body = resp.get_data(as_text=True)
    assert '"providers": ["openai"]' in body
    assert RUN_KEY not in body
    assert "[REDACTED]" in body
    assert caller_key_providers() is None


def test_a_client_disconnect_leaves_the_scope_open_for_the_streams_cleanup(service_role):
    """On a disconnect the server closes the response; the stream's
    GeneratorExit handler (which hands the run to a background thread) must
    still run inside the scope, so that thread keeps the keys, their
    redaction and the billing scope."""
    from werkzeug.test import EnvironBuilder

    seen = {}

    def view():
        def generate():
            try:
                yield "data: first\n\n"
                yield "data: second\n\n"
            except GeneratorExit:
                seen["providers"] = caller_key_providers()
                seen["redacted"] = redact(RUN_KEY)
                seen["finish_wrapped"] = hasattr(in_run_key_scope(lambda: None), "__wrapped__")
                raise

        return Response(generate(), mimetype="text/event-stream")

    app = _app(view)
    environ = EnvironBuilder(
        path="/run", method="POST", json={"provider_keys": {"openai": RUN_KEY}}
    ).get_environ()
    body = app.wsgi_app(environ, lambda status, headers, exc_info=None: None)
    assert next(iter(body)) == b"data: first\n\n"
    body.close()  # the client went away

    assert seen["providers"] == ["openai"]
    assert seen["redacted"] == "[REDACTED]"
    assert seen["finish_wrapped"] is True
    assert caller_key_providers() is None
    assert redact(RUN_KEY) == RUN_KEY


def test_a_refused_field_answers_before_the_view(service_role):
    view = MagicMock(return_value=("never", 200))
    resp = _app(view).test_client().post("/run", json={"provider_keys": {"nope": RUN_KEY}})
    assert resp.status_code == 400
    assert resp.get_json()["code"] == "invalid_provider_keys"
    view.assert_not_called()


def test_a_body_without_keys_runs_the_view_as_before(service_role):
    resp = _app(lambda: ("ok", 200)).test_client().post("/run", json={"message": "hi"})
    assert resp.get_data(as_text=True) == "ok"


def test_a_route_that_does_not_take_keys_refuses_them_rather_than_ignore_them():
    view = MagicMock(return_value=("ran", 200))
    app = _app(view, decorator=refuses_run_provider_keys)
    resp = app.test_client().post("/run", json={"provider_keys": {"openai": RUN_KEY}})
    assert resp.status_code == 400
    assert resp.get_json()["code"] == "provider_keys_not_supported_here"
    view.assert_not_called()
    assert app.test_client().post("/run", json={"input": {}}).get_data(as_text=True) == "ran"


def _decorators(view) -> list[str]:
    chain, fn = [], view
    while fn is not None:
        chain.append(fn.__code__.co_qualname)
        fn = getattr(fn, "__wrapped__", None)
    return chain


def test_the_workflow_execute_routes_refuse_keys():
    from agentic_project_service.routes import workflows

    for view in (workflows.execute_workflow, workflows.execute_workflow_stream):
        assert "refuses_run_provider_keys.<locals>.decorated" in _decorators(view)


def test_the_run_routes_take_keys():
    from agentic_project_service.routes import agents, orchestrations

    for view in (
        agents.run_agent,
        agents.run_agent_stream,
        orchestrations.run_orchestration_stream,
    ):
        assert "accepts_run_provider_keys.<locals>.decorated" in _decorators(view)


# ===== Migration =====


def test_migration_0037_follows_0036():
    from tests.support.citation_schema import load_migration

    migration = load_migration("0037")
    assert (migration.revision, migration.down_revision) == ("0037", "0036")
