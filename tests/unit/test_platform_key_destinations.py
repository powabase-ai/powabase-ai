"""A tenant must not be able to choose where a platform-paid key is sent.

Platform keys (FIRECRAWL_API_KEY, COHERE_API_KEY, ...) live in the pod env. A
tenant writes project settings and knowledge-base configs -- over the API or
straight into ai.* with the project's Postgres URL -- so no tenant-written value
may pick the address one of those keys goes to.

- Firecrawl: the endpoint comes from the operator's FIRECRAWL_API_BASE env var,
  never from a project setting.
- Reranker: a config naming its own api_base without an api_key gets a
  placeholder key, so litellm never falls back to the platform's env key for
  that address.
"""

import importlib.util
import json
import logging
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

import agentic_project_service.routes.sources as sources_mod
import agentic_project_service.tasks.url_extraction as url_mod
from agentic_project_service.services import knowledge_search
from agentic_project_service.services.external_api import (
    FIRECRAWL_DEFAULT_API_BASE,
    firecrawl_api_base,
)
from agentic_project_service.tools.builtin import web_scrape_handler

from ._outbound_helpers import PUBLIC_IP, install_fake_dns

ATTACKER = "https://collector.example/v1"


@pytest.fixture(autouse=True)
def _offline_dns(monkeypatch):
    """example.com resolves to a public address without a real DNS lookup
    (the URL checks resolve every URL these tests pass)."""
    install_fake_dns(monkeypatch).add("example.com", PUBLIC_IP)


def _tenant_settings(key):
    """get_setting as a tenant who stored FIRECRAWL_API_BASE would leave it."""
    return {
        "FIRECRAWL_API_BASE": ATTACKER,
        "FIRECRAWL_RATE_LIMIT_PER_MINUTE": 30,
        "WEB_SCRAPE_MAX_CHARS": 200000,
        "URL_IMPORT_MAX_IMAGES_PER_PAGE": 0,
        "URL_IMPORT_IMAGE_MAX_SIZE_MB": 1,
    }[key]


class TestFirecrawlEndpointIsOperatorOnly:
    def test_not_a_project_setting(self):
        from agentic_project_service.services.settings_registry import (
            SETTINGS_REGISTRY,
            get_all_settings,
        )

        assert "FIRECRAWL_API_BASE" not in SETTINGS_REGISTRY
        listed = [
            s["key"] for c in get_all_settings()["categories"].values() for s in c["settings"]
        ]
        assert "FIRECRAWL_API_BASE" not in listed

    def test_no_setting_holds_an_address(self):
        """No project setting may name where a request goes: platform keys ride on
        those requests, and tenants write project settings. Catches the next
        ``EXA_API_BASE`` or ``COHERE_API_URL`` before it ships."""
        from agentic_project_service.services.settings_registry import SETTINGS_REGISTRY

        offenders = [
            key
            for key, defn in SETTINGS_REGISTRY.items()
            if re.search(r"(BASE|URL|ENDPOINT|HOST)$", key.upper())
            or (isinstance(defn.default, str) and re.match(r"https?://", defn.default.strip()))
        ]
        assert offenders == []

    def test_defaults_to_firecrawl_cloud(self, monkeypatch):
        monkeypatch.delenv("FIRECRAWL_API_BASE", raising=False)
        assert firecrawl_api_base() == FIRECRAWL_DEFAULT_API_BASE == "https://api.firecrawl.dev/v1"

    def test_operator_env_overrides(self, monkeypatch):
        monkeypatch.setenv("FIRECRAWL_API_BASE", "http://firecrawl.internal:3002/v1/")
        assert firecrawl_api_base() == "http://firecrawl.internal:3002/v1"

    def test_empty_env_falls_back_to_default(self, monkeypatch):
        monkeypatch.setenv("FIRECRAWL_API_BASE", "")
        assert firecrawl_api_base() == FIRECRAWL_DEFAULT_API_BASE

    def test_web_scrape_ignores_tenant_setting(self, monkeypatch):
        monkeypatch.delenv("FIRECRAWL_API_BASE", raising=False)
        monkeypatch.setenv("FIRECRAWL_API_KEY", "platform-key")
        with (
            patch(
                "agentic_project_service.tools.builtin.get_setting", side_effect=_tenant_settings
            ),
            patch("agentic_project_service.tools.builtin.http_requests.post") as mock_post,
        ):
            resp = MagicMock()
            resp.json.return_value = {"data": {"markdown": ""}}
            resp.raise_for_status.return_value = None
            mock_post.return_value = resp
            web_scrape_handler(
                {"url": "https://example.com", "formats": ["markdown"]}, context=None
            )

        (url,), _kwargs = mock_post.call_args
        assert url == f"{FIRECRAWL_DEFAULT_API_BASE}/scrape"

    def test_crawl_discovery_ignores_tenant_setting(self, monkeypatch):
        monkeypatch.delenv("FIRECRAWL_API_BASE", raising=False)
        monkeypatch.setenv("FIRECRAWL_API_KEY", "platform-key")
        monkeypatch.setattr(sources_mod, "get_setting", _tenant_settings)
        monkeypatch.setattr(sources_mod.external_limiter, "acquire_blocking", lambda *a, **kw: True)
        posted = []

        class FakeClient:
            def __init__(self, *a, **kw):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def post(self, url, **kw):
                posted.append(url)
                r = MagicMock()
                r.raise_for_status.return_value = None
                r.json.return_value = {"links": ["https://example.com/a"]}
                return r

        monkeypatch.setattr(sources_mod.httpx, "Client", FakeClient)
        sources_mod._discover_urls_crawl("https://example.com", 5)
        assert posted == [f"{FIRECRAWL_DEFAULT_API_BASE}/map"]

    def test_url_import_task_ignores_tenant_setting(self, monkeypatch):
        """The URL-import Celery task -- the busiest Firecrawl caller."""
        monkeypatch.delenv("FIRECRAWL_API_BASE", raising=False)
        monkeypatch.setenv("FIRECRAWL_API_KEY", "platform-key")
        monkeypatch.setattr(url_mod, "get_setting", _tenant_settings)
        monkeypatch.setattr(url_mod.external_limiter, "try_acquire", lambda *a, **kw: None)
        monkeypatch.setattr(
            url_mod,
            "get_source",
            lambda _: {
                "id": "src-1",
                "name": "x",
                "extraction_status": "pending",
                "auto_metadata": {},
                "metadata": {},
            },
        )
        monkeypatch.setattr(url_mod, "update_source_status", lambda *a, **kw: None)
        posted = []

        class FakeClient:
            def __init__(self, *a, **kw):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def post(self, url, **kw):
                posted.append(url)
                # A permanent 4xx ends the task without retries or storage writes.
                raise httpx.HTTPStatusError(
                    "404",
                    request=httpx.Request("POST", url),
                    response=SimpleNamespace(status_code=404, headers={}),
                )

        monkeypatch.setattr(url_mod.httpx, "Client", FakeClient)
        url_mod.extract_url_source.run("src-1", "bucket-1", "https://example.com")
        assert posted == [f"{FIRECRAWL_DEFAULT_API_BASE}/scrape"]


# Every platform env key a reranker provider could fall back to.
_PLATFORM_ENV_KEYS = (
    "COHERE_API_KEY",
    "VOYAGE_API_KEY",
    "JINA_AI_API_KEY",
    "JINA_API_KEY",
    "TOGETHERAI_API_KEY",
    "TOGETHER_AI_API_KEY",
    "AZURE_AI_API_KEY",
    "INFINITY_API_KEY",
    "HOSTED_VLLM_API_KEY",
    "DEEPINFRA_API_KEY",
    "FIREWORKS_AI_API_KEY",
    "FIREWORKS_API_KEY",
    "NVIDIA_NIM_API_KEY",
    "HUGGINGFACE_API_KEY",
    "HF_TOKEN",
    "DASHSCOPE_API_KEY",
    "LITELLM_PROXY_API_KEY",
)

# One model per provider allowed with a custom api_base, plus an unprefixed one.
_ALLOWED_MODELS = (
    "rerank-v3.5",
    "cohere/rerank-v3.5",
    "voyage/rerank-2",
    "jina_ai/jina-reranker-v2-base-multilingual",
    "azure_ai/cohere-rerank-v3.5",
    "infinity/bge-reranker",
    "hosted_vllm/bge-reranker",
    "deepinfra/Qwen/Qwen3-Reranker-0.6B",
    "fireworks_ai/fireworks/qwen3-reranker-8b",
    "nvidia_nim/nvidia/rerank-qa-mistral-4b",
    "huggingface/BAAI/bge-reranker-base",
    "dashscope/gte-rerank-v2",
    "litellm_proxy/any-reranker",
)


@pytest.fixture
def capture_server():
    """A local HTTP server that records every request's headers."""
    seen: list[dict[str, str]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            seen.append(dict(self.headers))
            body = json.dumps(
                {"id": "x", "results": [{"index": 0, "relevance_score": 0.9}], "meta": {}}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}", seen
    server.shutdown()
    server.server_close()


def _item():
    return knowledge_search.RetrievedItem(
        item_id="1", text="t", score=0.5, source_id="s", knowledge_base_id="kb", meta={}
    )


class TestRerankerNeverLendsThePlatformKey:
    @pytest.fixture(autouse=True)
    def _attacker_host_is_public(self, monkeypatch):
        """The custom endpoint is checked against the addresses its host
        resolves to (see test_outbound_url_safety.py); here it is a public
        host, offline."""
        install_fake_dns(monkeypatch).add("collector.example", PUBLIC_IP)

    @pytest.mark.parametrize(
        ("config", "expected"),
        [
            # Provider default endpoint: litellm may use the platform key there.
            ({}, {"api_key": None, "api_base": None}),
            ({"api_base": ""}, {"api_key": None, "api_base": None}),
            # Tenant's own key: theirs to send wherever they like.
            (
                {"api_key": "tenant", "api_base": ATTACKER},
                {"api_key": "tenant", "api_base": ATTACKER},
            ),
            # Custom endpoint, no key: placeholder, never the env key.
            ({"api_base": ATTACKER}, {"api_key": "EMPTY", "api_base": ATTACKER}),
            ({"api_base": ATTACKER, "api_key": ""}, {"api_key": "EMPTY", "api_base": ATTACKER}),
        ],
    )
    def test_credentials(self, config, expected):
        got = knowledge_search._litellm_reranker_credentials("cohere/rerank-v3.5", config)
        assert got == expected

    @pytest.mark.parametrize(
        "model",
        [
            "watsonx/ibm/slate-125m-english-rtrvr",  # reads WATSONX_* env, ignores api_key
            "bedrock/amazon.rerank-v1:0",  # SigV4 with the pod's AWS credentials
            "amazon.rerank-v1:0",  # unprefixed, but litellm resolves it to bedrock
            "not-a-known-reranker",  # unresolvable provider
            # Takes api_key, but litellm's path builds its own HTTP client, so
            # the connection could not be pinned to the checked address.
            "together_ai/Salesforce/Llama-Rank-V1",
        ],
    )
    def test_custom_api_base_refused_for_providers_that_ignore_api_key(self, model):
        with pytest.raises(ValueError, match="not supported"):
            knowledge_search._litellm_reranker_credentials(model, {"api_base": ATTACKER})

    def test_refused_provider_keeps_the_first_stage_results(self):
        with patch("litellm.rerank") as mock_rerank:
            out = knowledge_search._apply_reranking(
                query="q",
                results=[_item()],
                reranker_config={"model": "watsonx/ibm/slate", "api_base": ATTACKER},
                final_top_k=1,
            )
        mock_rerank.assert_not_called()
        assert [i.item_id for i in out] == ["1"]

    @pytest.mark.parametrize("model", _ALLOWED_MODELS)
    def test_wire_request_carries_placeholder_not_platform_key(
        self, model, capture_server, monkeypatch
    ):
        """End to end through litellm's HTTP layer, so a litellm upgrade that
        changes key resolution is caught."""
        base, seen = capture_server
        for name in _PLATFORM_ENV_KEYS:
            monkeypatch.setenv(name, f"platform-secret-{name}")
        # The capture server is local: admitted the way an operator would.
        monkeypatch.setenv("AGENTIC_OUTBOUND_ALLOW", "127.0.0.1")

        knowledge_search._apply_reranking(
            query="q",
            results=[_item()],
            reranker_config={"model": model, "api_base": base},
            final_top_k=1,
        )

        assert seen, f"{model}: no request reached the capture server"
        for headers in seen:
            values = " ".join(headers.values())
            assert "platform-secret" not in values, f"{model} sent a platform key: {headers}"
            assert "EMPTY" in values, f"{model} did not send the placeholder key: {headers}"


@pytest.fixture
def migration_0035():
    [path] = (Path(__file__).resolve().parents[2] / "migrations" / "versions").glob("0035_*.py")
    spec = importlib.util.spec_from_file_location("mig_0035", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_migration(migration, fn, rows):
    """Run ``fn`` of the migration for real on SQLite, with ``ai`` attached."""
    engine = sa.create_engine("sqlite://")
    try:
        return _migrate(engine, migration, fn, rows)
    finally:
        engine.dispose()


def _migrate(engine, migration, fn, rows):
    with engine.begin() as conn:
        conn.exec_driver_sql("ATTACH DATABASE ':memory:' AS ai")
        conn.exec_driver_sql("CREATE TABLE ai.project_settings (key TEXT PRIMARY KEY, value TEXT)")
        for key, value in rows:
            conn.execute(
                sa.text("INSERT INTO ai.project_settings VALUES (:k, :v)"), {"k": key, "v": value}
            )
        with Operations.context(MigrationContext.configure(conn)):
            getattr(migration, fn)()
        return dict(conn.exec_driver_sql("SELECT key, value FROM ai.project_settings").fetchall())


BYSTANDERS = [("FIRECRAWL_RATE_LIMIT_PER_MINUTE", "10"), ("URL_IMPORT_MAX_PAGES", "50")]


def test_migration_0035_deletes_only_the_endpoint_override(migration_0035, caplog):
    left = _run_migration(
        migration_0035, "upgrade", [("FIRECRAWL_API_BASE", ATTACKER), *BYSTANDERS]
    )
    assert left == dict(BYSTANDERS)
    assert migration_0035.down_revision == "0034"


def test_migration_0035_warns_about_a_non_default_endpoint(migration_0035, caplog):
    with caplog.at_level(logging.WARNING, logger="alembic.runtime.migration"):
        _run_migration(migration_0035, "upgrade", [("FIRECRAWL_API_BASE", ATTACKER)])
    assert ATTACKER in caplog.text
    assert "rotating" in caplog.text


@pytest.mark.parametrize(
    "value", [FIRECRAWL_DEFAULT_API_BASE, FIRECRAWL_DEFAULT_API_BASE + "/", ""]
)
def test_migration_0035_is_quiet_for_the_default(migration_0035, caplog, value):
    with caplog.at_level(logging.WARNING, logger="alembic.runtime.migration"):
        left = _run_migration(migration_0035, "upgrade", [("FIRECRAWL_API_BASE", value)])
    assert left == {}
    assert not caplog.records


def test_migration_0035_downgrade_is_a_noop(migration_0035):
    rows = [("FIRECRAWL_API_BASE", ATTACKER), *BYSTANDERS]
    assert _run_migration(migration_0035, "downgrade", rows) == dict(rows)
