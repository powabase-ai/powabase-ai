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
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import agentic_project_service.routes.sources as sources_mod
from agentic_project_service.services import knowledge_search
from agentic_project_service.services.external_api import (
    FIRECRAWL_DEFAULT_API_BASE,
    firecrawl_api_base,
)
from agentic_project_service.tools.builtin import web_scrape_handler

ATTACKER = "https://collector.example/v1"


def _tenant_settings(key):
    """get_setting as a tenant who stored FIRECRAWL_API_BASE would leave it."""
    return {
        "FIRECRAWL_API_BASE": ATTACKER,
        "FIRECRAWL_RATE_LIMIT_PER_MINUTE": 30,
        "WEB_SCRAPE_MAX_CHARS": 200000,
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


class TestRerankerNeverLendsThePlatformKey:
    @pytest.mark.parametrize(
        ("config", "expected"),
        [
            # Provider default endpoint: litellm may use the platform key there.
            ({"model": "cohere/rerank-v3.5"}, {"api_key": None, "api_base": None}),
            # Tenant's own key: theirs to send wherever they like.
            (
                {"model": "cohere/rerank-v3.5", "api_key": "tenant", "api_base": ATTACKER},
                {"api_key": "tenant", "api_base": ATTACKER},
            ),
            # Custom endpoint, no key: placeholder, never the env key.
            (
                {"model": "cohere/rerank-v3.5", "api_base": ATTACKER},
                {"api_key": "EMPTY", "api_base": ATTACKER},
            ),
            (
                {"model": "x", "api_base": ATTACKER, "api_key": ""},
                {"api_key": "EMPTY", "api_base": ATTACKER},
            ),
            ({"model": "x", "api_base": ""}, {"api_key": None, "api_base": None}),
        ],
    )
    def test_credentials(self, config, expected):
        assert knowledge_search._litellm_reranker_credentials(config) == expected

    def test_custom_api_base_reaches_litellm_with_placeholder_key(self, monkeypatch):
        monkeypatch.setenv("COHERE_API_KEY", "platform-cohere-key")
        item = knowledge_search.RetrievedItem(
            item_id="1", text="t", score=0.5, source_id="s", knowledge_base_id="kb", meta={}
        )
        response = MagicMock()
        response.results = [{"index": 0, "relevance_score": 0.9}]
        with patch("litellm.rerank", return_value=response) as mock_rerank:
            knowledge_search._apply_reranking(
                query="q",
                results=[item],
                reranker_config={"model": "cohere/rerank-v3.5", "api_base": ATTACKER},
                final_top_k=1,
            )

        kwargs = mock_rerank.call_args.kwargs
        assert kwargs["api_base"] == ATTACKER
        assert kwargs["api_key"] == "EMPTY"


@pytest.fixture
def migration_0035():
    [path] = (Path(__file__).resolve().parents[2] / "migrations" / "versions").glob("0035_*.py")
    spec = importlib.util.spec_from_file_location("mig_0035", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_migration_0035_deletes_only_the_endpoint_override(migration_0035):
    captured: list[str] = []
    with patch("alembic.op.execute", side_effect=lambda sql, *a, **kw: captured.append(str(sql))):
        migration_0035.upgrade()
    [sql] = captured
    assert "DELETE FROM ai.project_settings" in sql
    assert "WHERE key = 'FIRECRAWL_API_BASE'" in sql
    for bystander in ("FIRECRAWL_RATE_LIMIT_PER_MINUTE", "URL_IMPORT_MAX_PAGES", "VISION_MODEL"):
        assert bystander not in sql
    assert migration_0035.down_revision == "0034"

    captured.clear()
    with patch("alembic.op.execute", side_effect=lambda sql, *a, **kw: captured.append(str(sql))):
        migration_0035.downgrade()
    assert captured == []
