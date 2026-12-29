"""No provider key, no call: Berget and Lyceum models with no key at all.

litellm has no provider of its own for Berget or Lyceum; powabase-agentic
registers both as openai_like providers. Given ``api_key=None`` and no
``BERGET_API_KEY`` / ``LYCEUM_API_KEY``, litellm sends such a request with
``OPENAI_API_KEY``, i.e. the platform's OpenAI key goes to the provider's
endpoint. So the key resolver raises ``ProviderKeyMissing`` for these
providers instead of answering None, and every LLM call site turns that into
the failure it already has for a call that cannot run.

Every key below is invented. The one network peer is a stub HTTP server on
127.0.0.1 that stands in for Lyceum's endpoint.
"""

from __future__ import annotations

import asyncio
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar
from unittest.mock import patch

import pytest
from flask import Flask

from agentic_project_service.routes import agents as agents_route
from agentic_project_service.services import (
    ai_provider_keys_resolver,
    graph_enricher,
    llm_call,
    metadata_enricher,
    query_enrichment,
)
from agentic_project_service.services.ai_provider_keys_resolver import (
    ProviderKeyDecryptDropped,
    ProviderKeyMissing,
    resolve_api_key_for_model,
    resolve_api_key_or_raise_for_drop_using,
)
from agentic_project_service.tools import builtin

from ._outbound_helpers import PUBLIC_IP, install_fake_dns

LYCEUM_FLASH = "lyceum/z-ai/glm-5.3-flash"
BERGET_FLASH = "berget/zai-org/GLM-5.3-Flash"
# Invented. The test asserts it never reaches the stub server.
PLATFORM_OPENAI_KEY = "sk-platform-openai-invented"


@pytest.fixture
def no_provider_keys(monkeypatch):
    for env in ("LYCEUM_API_KEY", "BERGET_API_KEY", "LYCEUM_API_BASE", "BERGET_API_BASE"):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", PLATFORM_OPENAI_KEY)


@pytest.fixture
def no_project_keys(monkeypatch):
    """No project key rows (with_llm_key reads them from the database)."""
    monkeypatch.setattr(llm_call, "get_all_user_provider_keys", dict)


# ---------------------------------------------------------------------------
# The resolver
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "provider"), [(LYCEUM_FLASH, "lyceum"), (BERGET_FLASH, "berget")]
)
def test_resolver_raises_for_an_openai_like_provider_without_a_key(
    no_provider_keys, model, provider
):
    with pytest.raises(ProviderKeyMissing) as exc_info:
        resolve_api_key_for_model(model, {"openai": "sk-project-openai"})

    exc = exc_info.value
    assert exc.provider == provider
    assert exc.model == model
    assert exc.code == "provider_key_missing"
    assert provider in str(exc)
    assert "Settings → LLM Provider Keys" in str(exc)


@pytest.mark.parametrize("model", ["gpt-4.1-mini", "anthropic/claude-sonnet-4-6"])
def test_resolver_still_answers_none_for_a_provider_litellm_knows(monkeypatch, model):
    """For litellm's own providers None is unchanged: litellm reads that
    provider's own env var, or reports the key as missing."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert resolve_api_key_for_model(model, {}) is None


def test_resolver_answers_none_for_a_model_litellm_cannot_place(no_provider_keys):
    assert resolve_api_key_for_model("totally-unknown-model-xyz", {}) is None


def test_resolver_covers_a_provider_agentic_adds_later(monkeypatch):
    """agentic's OPENAI_LIKE_PROVIDERS is read at call time, so a provider it
    registers later is refused without a change here."""
    from agentic.llm import setup as agentic_setup

    monkeypatch.setattr(
        agentic_setup,
        "OPENAI_LIKE_PROVIDERS",
        frozenset({*agentic_setup.OPENAI_LIKE_PROVIDERS, "newcloud"}),
    )
    assert ai_provider_keys_resolver._is_openai_like("newcloud") is True
    assert ai_provider_keys_resolver._is_openai_like("openai") is False


def test_a_decrypt_drop_is_reported_as_the_reason(no_provider_keys):
    """When the project's row was just dropped as undecryptable, that is the
    actionable error, not "no key configured"."""
    with pytest.raises(ProviderKeyDecryptDropped) as exc_info:
        resolve_api_key_or_raise_for_drop_using(LYCEUM_FLASH, {}, ["lyceum"])
    assert exc_info.value.provider == "lyceum"


def test_a_drop_of_another_provider_still_reports_the_missing_key(no_provider_keys):
    with pytest.raises(ProviderKeyMissing):
        resolve_api_key_or_raise_for_drop_using(LYCEUM_FLASH, {}, ["berget"])


def test_with_llm_key_raises_before_the_metered_scope_opens(no_provider_keys, no_project_keys):
    entered = []

    @contextmanager
    def scope():
        entered.append(True)
        yield

    with (
        patch.object(llm_call.billing, "llm_call_scope", scope),
        pytest.raises(ProviderKeyMissing),
        llm_call.with_llm_key(LYCEUM_FLASH),
    ):
        pytest.fail("the body must not run without a key")
    assert entered == []


# ---------------------------------------------------------------------------
# End to end: query enrichment against a stub Lyceum endpoint
# ---------------------------------------------------------------------------


class _StubLyceum(BaseHTTPRequestHandler):
    """Answers every POST with an OpenAI-style chat completion and records
    the path and the Authorization header it was sent."""

    calls: ClassVar[list[dict]] = []

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        type(self).calls.append(
            {"path": self.path, "authorization": self.headers.get("Authorization")}
        )
        content = json.dumps({"enriched_query": "stub enriched", "keywords": "stub OR keywords"})
        body = json.dumps(
            {
                "id": "chatcmpl-stub",
                "object": "chat.completion",
                "created": 0,
                "model": "z-ai/glm-5.3-flash",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def stub_lyceum(monkeypatch):
    _StubLyceum.calls = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubLyceum)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("LYCEUM_API_BASE", f"http://127.0.0.1:{server.server_port}/openai/v1")
    try:
        yield _StubLyceum.calls
    finally:
        server.shutdown()
        server.server_close()


def test_query_enrichment_without_a_lyceum_key_sends_nothing(
    no_provider_keys, no_project_keys, stub_lyceum
):
    """No Lyceum key anywhere, the platform's OpenAI key set: nothing reaches
    the Lyceum endpoint, and enrichment falls back to the original query with
    the reason, as it does for any failed enrichment call."""
    result = query_enrichment.enrich_query(
        "what does the contract say about notice periods?", "hybrid", model=LYCEUM_FLASH
    )

    assert stub_lyceum == []
    assert result["enriched_query"] == "what does the contract say about notice periods?"
    assert result["keyword_query"] == "what does the contract say about notice periods?"
    assert "needs an API key for lyceum" in result["error"]


def test_query_enrichment_with_a_lyceum_key_sends_that_key(
    no_provider_keys, no_project_keys, stub_lyceum, monkeypatch
):
    """Control for the test above: the stub is reachable, and a configured
    key is what the request carries."""
    monkeypatch.setenv("LYCEUM_API_KEY", "lk-pod-key-invented")

    result = query_enrichment.enrich_query(
        "what does the contract say about notice periods?", "hybrid", model=LYCEUM_FLASH
    )

    assert [c["authorization"] for c in stub_lyceum] == ["Bearer lk-pod-key-invented"]
    assert stub_lyceum[0]["path"] == "/openai/v1/chat/completions"
    assert result["enriched_query"] == "stub enriched"


# ---------------------------------------------------------------------------
# The other call sites: each fails the way it fails for any call that cannot
# run, and none sends a request
# ---------------------------------------------------------------------------


def _no_llm_call(*args, **kwargs):
    raise AssertionError("litellm must not be called without a provider key")


async def _no_async_llm_call(*args, **kwargs):
    raise AssertionError("litellm must not be called without a provider key")


def test_image_analysis_without_a_key_returns_the_placeholder(
    no_provider_keys, no_project_keys, monkeypatch
):
    """web_scrape's image analysis: the image is reported as not analysed and
    the tool carries on."""
    # A public image URL, so the URL check passes and the missing key is
    # what stops the call.
    install_fake_dns(monkeypatch).add("images.example", PUBLIC_IP)
    with (
        patch.object(builtin.litellm, "completion", _no_llm_call),
        patch.object(builtin, "with_llm_key", wraps=builtin.with_llm_key) as with_key,
    ):
        out = builtin._analyze_single_image("https://images.example/a.png", LYCEUM_FLASH, 5)
    assert out == "[Image could not be analyzed]"
    with_key.assert_called_once_with(LYCEUM_FLASH)


def test_metadata_enrichment_item_fails_before_any_call(no_provider_keys, no_project_keys):
    """Metadata enrichment: the item raises, which the batch loop stores as
    that item's error (it catches every per-item exception)."""
    import litellm

    enricher = metadata_enricher.MetadataEnricher.__new__(metadata_enricher.MetadataEnricher)
    fields = [{"name": "topic", "type": "text", "description": "topic"}]
    with (
        patch.object(litellm, "acompletion", _no_async_llm_call),
        pytest.raises(ProviderKeyMissing),
    ):
        asyncio.run(enricher.enrich_single_item("some text", fields, LYCEUM_FLASH))


def test_graph_enrichment_node_fails_before_any_call(no_provider_keys, no_project_keys):
    """Graph enrichment: the node gets no references and the reason as its
    error, as for any other failed node call."""
    node = {"node_id": "0001", "title": "Intro", "text": "See section 2."}
    with patch.object(graph_enricher.litellm, "acompletion", _no_async_llm_call):
        refs, error = asyncio.run(
            graph_enricher._enrich_single_node(
                node=node,
                toc_context="[0001] Intro",
                valid_node_ids={"0001"},
                children_map={},
                id_to_title={"0001": "Intro"},
                model=LYCEUM_FLASH,
            )
        )
    assert refs == []
    assert "ProviderKeyMissing" in error
    assert "needs an API key for lyceum" in error


def test_agent_run_answers_400_when_the_key_goes_missing_after_the_check(
    no_provider_keys, monkeypatch
):
    """Agent runs check the model first; a key deleted between that check and
    the key lookup answers the same 400 shape as a decrypt drop."""
    monkeypatch.setenv("BILLING_ORG_ID", "org-1")
    monkeypatch.setenv("PROJECT_ID", "proj-1")
    app = Flask(__name__)
    app.register_blueprint(agents_route.agents_bp)
    fake_agent_row = ("agent-1", "Test Agent", LYCEUM_FLASH, "", {})

    with (
        patch(
            "agentic_project_service.auth.decode_jwt",
            return_value={"sub": "user-1", "role": "service_role", "is_service_role": True},
        ),
        patch.object(agents_route, "check_model_available", lambda model: None),
        patch.object(
            ai_provider_keys_resolver,
            "get_user_provider_keys_with_dropped",
            return_value=({}, []),
        ),
        patch.object(agents_route.db.session, "execute") as mock_exec,
    ):
        mock_exec.return_value.fetchone.return_value = fake_agent_row
        mock_exec.return_value.scalar.return_value = 0
        with app.test_client() as client:
            resp = client.post(
                "/api/agents/agent-1/run",
                json={"message": "hi"},
                headers={"Authorization": "Bearer fake"},
            )

    assert resp.status_code == 400
    body = resp.get_json()
    assert body["code"] == "provider_key_missing"
    assert body["provider"] == "lyceum"
    assert "Settings → LLM Provider Keys" in body["error"]
