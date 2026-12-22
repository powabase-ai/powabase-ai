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

import httpx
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
RUN_KEY_GOOGLE = "test-google-run-key-000000000000"
RUN_KEY_COHERE = "test-cohere-run-key-000000000000"


@pytest.fixture(autouse=True)
def _noop_billing():
    saved = billing_port.get_billing_adapter()
    billing_port.set_billing_adapter(billing_port.NoopBillingAdapter())
    yield
    billing_port.set_billing_adapter(saved)


def _take(body, *, service=True, headers=None):
    return take_run_provider_keys(body, is_service_role=service, headers=headers)


# ----------------------------------------------------------------------------
# The wire: every HTTP request litellm sends, answered in its provider's shape.


def _key_of(request: httpx.Request) -> str | None:
    value = request.headers.get("authorization")
    if value and value.lower().startswith("bearer "):
        return value[7:]
    return request.headers.get("x-api-key") or request.url.params.get("key")


class _Wire:
    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.status = 200

    def keys(self):
        return [_key_of(r) for r in self.requests]

    def send(self, request):
        if request.method == "GET" and "/models" in str(request.url):
            return httpx.Response(200, json={"data": []}, request=request)
        self.requests.append(request)
        if self.status != 200:
            return httpx.Response(
                self.status,
                json={"error": {"message": f"Incorrect API key provided: {_key_of(request)}"}},
                request=request,
            )
        path = request.url.path
        if path.endswith("/embeddings"):
            body = {
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                "model": "text-embedding-3-small",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            }
        elif path.endswith("/rerank"):
            body = {"id": "r", "results": [{"index": 1, "relevance_score": 0.9}], "meta": {}}
        else:
            body = {
                "id": "c",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": '{"enriched_query": "better", "keyword_query": "kw"}',
                        },
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        return httpx.Response(200, json=body, request=request)


@pytest.fixture
def wire():
    w = _Wire()

    def send(self, request, *args, **kwargs):
        return w.send(request)

    async def asend(self, request, *args, **kwargs):
        return w.send(request)

    with (
        patch.object(httpx.Client, "send", send),
        patch.object(httpx.AsyncClient, "send", asend),
    ):
        yield w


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
        {"openai": 12345678901234567890123},
        {"openai": "short-key-1"},
        {"openai": "sk-test-letters-only-no-digits-here"},
        {"openai": "000000000000000000000000000"},
        {"openai": "x1" * 513},
        {"openai": "sk-test-with space-000000000000"},
        {"openai": "sk-test-zero\u200bwidth-0000000000"},
        {"openai": 'sk-test-quote"-0000000000000000'},
        {"openai": "sk-test-backslash\\-0000000000000"},
        {"not-a-provider": RUN_KEY},
        {RUN_KEY: "openai"},  # name and key swapped
        {"openai": RUN_KEY, "OpenAI": RUN_KEY},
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


@pytest.mark.parametrize("switch", ["1", "true", "YES", "on"])
def test_https_is_required_when_the_operator_says_so(monkeypatch, switch):
    body = {"provider_keys": {"openai": RUN_KEY}}
    # Off by default: a plain-HTTP hop is allowed (local development).
    assert _take(dict(body), headers={"X-Forwarded-Proto": "http"}) is not None
    monkeypatch.setenv(rpk.REQUIRE_HTTPS_ENV, switch)
    for headers in ({"X-Forwarded-Proto": "http"}, {}, {"X-Forwarded-Proto": "ws"}):
        with pytest.raises(RunKeyRequestError) as raised:
            _take(dict(body), headers=headers)
        assert raised.value.code == "provider_keys_require_https"
    assert _take(dict(body), headers={"X-Forwarded-Proto": "https"}) is not None
    assert _take(dict(body), headers={"X-Forwarded-Proto": "https, http"}) is not None


class _NoFlagAdapter:
    def charge(self, **_):
        return billing_port.ChargeOutcome(charged=True)

    def caller_keys_scope(self, providers):
        import contextlib

        return contextlib.nullcontext()


class _ChargingNoop(billing_port.NoopBillingAdapter):
    """Inherits the hook and the flag, but does not declare the flag itself."""

    def charge(self, **_):
        return billing_port.ChargeOutcome(charged=True)


@pytest.mark.parametrize("adapter", [_NoFlagAdapter, _ChargingNoop, MagicMock])
def test_an_adapter_that_does_not_declare_caller_key_metering_refuses_them(adapter):
    """Without the flag on its own class the adapter would charge the run's
    model calls as if the platform paid; the run is refused instead (501)."""
    billing_port.set_billing_adapter(adapter())
    assert billing_port.supports_caller_keys() is False
    with pytest.raises(RunKeyRequestError) as raised:
        _take({"provider_keys": {"openai": RUN_KEY}})
    assert raised.value.status == 501
    billing_port.set_billing_adapter(RecordingBillingAdapter())
    assert billing_port.supports_caller_keys() is True
    billing_port.set_billing_adapter(billing_port.NoopBillingAdapter())
    assert billing_port.supports_caller_keys() is True


def test_checks_run_in_order_403_then_501_then_validation():
    billing_port.set_billing_adapter(_NoFlagAdapter())
    with pytest.raises(RunKeyRequestError) as raised:
        _take({"provider_keys": {"openai": "bad"}}, service=False)
    assert raised.value.status == 403
    with pytest.raises(RunKeyRequestError) as raised:
        _take({"provider_keys": {"openai": "bad"}})
    assert raised.value.status == 501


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


def test_google_covers_gemini_and_refuses_vertex():
    from agentic.llm.provider_keys import ProviderKeyScopeError

    project = {"google": PROJECT_KEY}
    with run_key_scope(_keys(google=RUN_KEY_GOOGLE)):
        assert resolve_api_key_for_model("gemini/gemini-2.5-flash", project) == RUN_KEY_GOOGLE
        for model in ("vertex_ai/gemini-2.5-flash", "gemini-2.5-pro"):
            with pytest.raises(ProviderKeyScopeError):
                resolve_api_key_for_model(model, project)


def test_a_vertex_model_is_unavailable_in_a_google_run():
    from werkzeug.exceptions import BadRequest

    from agentic_project_service.services import llm_availability

    app = Flask(__name__)
    with app.test_request_context(), run_key_scope(_keys(google=RUN_KEY_GOOGLE)):
        with pytest.raises(BadRequest) as raised:
            llm_availability.check_model_available("vertex_ai/gemini-2.5-flash")
        assert "authenticates without an API key" in raised.value.description
        llm_availability.check_model_available("gemini/gemini-2.5-flash")


def test_an_openai_like_provider_needs_no_project_key(monkeypatch):
    monkeypatch.delenv("LYCEUM_API_KEY", raising=False)
    with pytest.raises(ProviderKeyMissing):
        resolve_api_key_for_model("lyceum/z-ai/glm-5.3-flash", {})
    with run_key_scope(_keys(lyceum=RUN_KEY)):
        assert resolve_api_key_for_model("lyceum/z-ai/glm-5.3-flash", {}) == RUN_KEY


def test_with_llm_key_yields_the_callers_key_without_reading_project_keys():
    """Tool and retrieval LLM calls (image analysis, query enrichment) resolve
    through with_llm_key; when the caller's key wins the project keys are not
    read at all."""
    from agentic_project_service.services import llm_call

    unreadable = MagicMock(side_effect=RuntimeError("project keys are unreadable"))
    with (
        patch.object(llm_call, "get_all_user_provider_keys", unreadable),
        run_key_scope(_keys(openai=RUN_KEY)),
        llm_call.with_llm_key("gpt-4o-mini") as key,
    ):
        assert key == RUN_KEY
    unreadable.assert_not_called()
    with (
        patch.object(llm_call, "get_all_user_provider_keys", return_value={"openai": PROJECT_KEY}),
        llm_call.with_llm_key("gpt-4o-mini") as key,
    ):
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


# ===== Retrieval inside a run, on the wire =====


def test_query_embeddings_send_the_callers_key(wire, monkeypatch):
    from agentic_project_service.services import knowledge_search

    monkeypatch.setenv("OPENAI_API_KEY", ENV_KEY)
    with run_key_scope(_keys(openai=RUN_KEY)):
        emb, dims = knowledge_search._embed_query_for_floor(
            "q", {"embedding_model": "text-embedding-3-small"}
        )
    knowledge_search._embed_query_for_floor("q", {"embedding_model": "text-embedding-3-small"})
    assert (emb, dims) == ([0.1, 0.2], 2)
    assert wire.keys() == [RUN_KEY, ENV_KEY]


def test_query_embeddings_of_an_uncovered_provider_are_unchanged():
    from agentic_project_service.services import knowledge_search

    with run_key_scope(_keys(anthropic=RUN_KEY_ANTHROPIC)):
        assert knowledge_search.query_embedding_key_kwargs("text-embedding-3-small") == {}


def _items():
    from agentic.knowledge.models import RetrievedItem

    return [
        RetrievedItem(
            item_id=f"i{n}",
            text=f"t{n}",
            score=1.0 - n / 10,
            source_id=None,
            knowledge_base_id="kb",
            meta={},
        )
        for n in range(2)
    ]


def test_reranking_sends_the_callers_key_and_fails_the_run_when_it_is_rejected(wire, monkeypatch):
    from agentic_project_service.services import knowledge_search

    monkeypatch.setenv("COHERE_API_KEY", ENV_KEY)
    config = {"model": "cohere/rerank-v3.5"}
    with run_key_scope(_keys(cohere=RUN_KEY_COHERE)):
        reranked = knowledge_search._apply_reranking("q", _items(), config, 2)
    assert [i.item_id for i in reranked] == ["i1"]
    assert wire.keys() == [RUN_KEY_COHERE]

    wire.status = 401
    with run_key_scope(_keys(cohere=RUN_KEY_COHERE)), pytest.raises(Exception) as raised:
        knowledge_search._apply_reranking("q", _items(), config, 2)
    assert "401" in str(raised.value) or "Authentication" in type(raised.value).__name__
    # Outside a caller-key run the same failure keeps the original order.
    assert [i.item_id for i in knowledge_search._apply_reranking("q", _items(), config, 2)] == [
        "i0",
        "i1",
    ]


def test_a_rejected_key_for_a_provider_the_caller_did_not_name_still_degrades(wire, monkeypatch):
    """Cohere rerank on the platform's key, in a run whose caller named only
    openai: a rejection keeps the original order, as before."""
    from agentic_project_service.services import knowledge_search

    monkeypatch.setenv("COHERE_API_KEY", ENV_KEY)
    wire.status = 401
    with run_key_scope(_keys(openai=RUN_KEY)):
        reranked = knowledge_search._apply_reranking(
            "q", _items(), {"model": "cohere/rerank-v3.5"}, 2
        )
    assert [i.item_id for i in reranked] == ["i0", "i1"]
    assert wire.keys() == [ENV_KEY]


def test_errors_that_name_no_provider_are_not_caller_key_rejections():
    from agentic_project_service.services.run_provider_keys import caller_key_rejected

    class StorageError(Exception):
        status_code = 401

    with run_key_scope(_keys(openai=RUN_KEY)):
        assert caller_key_rejected(StorageError("storage said 401")) is False


def test_query_enrichment_sends_the_callers_key_and_fails_the_run_when_rejected(wire):
    from agentic_project_service.services.query_enrichment import enrich_query

    with run_key_scope(_keys(openai=RUN_KEY)):
        result = enrich_query("what is the refund policy", "vector_search", model="gpt-4o-mini")
    assert result["enriched_query"] == "better"
    assert set(wire.keys()) == {RUN_KEY}

    wire.status = 401
    with run_key_scope(_keys(openai=RUN_KEY)), pytest.raises(Exception) as raised:
        enrich_query("what is the refund policy", "vector_search", model="gpt-4o-mini")
    assert "Authentication" in type(raised.value).__name__


def test_a_failed_enrichment_outside_a_caller_run_still_degrades(wire, monkeypatch):
    from agentic_project_service.services.query_enrichment import enrich_query

    monkeypatch.setenv("OPENAI_API_KEY", ENV_KEY)
    wire.status = 500
    result = enrich_query("what is the refund policy", "vector_search", model="gpt-4o-mini")
    assert result["enriched_query"] == "what is the refund policy"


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


# ===== Redaction =====


def test_stored_events_are_redacted_value_by_value_and_only_with_this_runs_keys():
    """Another run's key never touches this run's rows, and numbers are never
    rewritten (serialized-text redaction could break the JSON)."""
    import contextvars

    from agentic_project_service.services.session import _safe_json_dumps

    events = [{"error": f"bad {RUN_KEY}", "usage": {"total_tokens": 123456789}}]
    other = contextvars.copy_context()
    other_scope = run_key_scope(_keys(voyage="test-voyage-run-key-00000000001"))
    other.run(other_scope.__enter__)
    try:
        with run_key_scope(_keys(openai=RUN_KEY)):
            stored = json.loads(_safe_json_dumps(redact(events), "[]"))
            mine = redact("other run: test-voyage-run-key-00000000001")
    finally:
        other.run(other_scope.__exit__, None, None, None)
    assert stored == [{"error": "bad [REDACTED]", "usage": {"total_tokens": 123456789}}]
    assert mine == "other run: test-voyage-run-key-00000000001"


def test_caller_key_providers_is_none_outside_a_run():
    assert caller_key_providers() is None
    with run_key_scope(_keys(openai=RUN_KEY, google=RUN_KEY_GOOGLE)):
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


def test_a_streamed_body_never_writes_the_server_threads_context(service_role):
    """The scope is opened around each step and closed again: between chunks
    the thread that iterates the response holds no keys."""
    from agentic.llm.provider_keys import current_provider_keys
    from werkzeug.test import EnvironBuilder

    inside = []

    def view():
        def generate():
            for n in range(3):
                inside.append(caller_key_providers())
                yield f"data: {json.dumps({'n': n, 'error': f'bad {RUN_KEY}', 'tokens': 123456789})}\n\n"

        return Response(generate(), mimetype="text/event-stream")

    environ = EnvironBuilder(
        path="/run", method="POST", json={"provider_keys": {"openai": RUN_KEY}}
    ).get_environ()
    body = _app(view).wsgi_app(environ, lambda status, headers, exc_info=None: None)
    seen_outside, chunks = [], []
    for chunk in body:
        chunks.append(chunk.decode())
        seen_outside.append(current_provider_keys())
    body.close()
    assert inside == [["openai"]] * 3
    assert seen_outside == [None] * 3
    events = [json.loads(c[len("data: ") :]) for c in chunks]
    assert events[0] == {"n": 0, "error": "bad [REDACTED]", "tokens": 123456789}


def test_a_json_answer_is_redacted_value_by_value(service_role):
    def view():
        return jsonify({"error": f"x {RUN_KEY}", "total_tokens": 123456789})

    resp = _app(view).test_client().post("/run", json={"provider_keys": {"openai": RUN_KEY}})
    assert resp.get_json() == {"error": "x [REDACTED]", "total_tokens": 123456789}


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
