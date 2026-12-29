"""_discover_urls_crawl skips Firecrawl /map when the limiter denies."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import agentic_project_service.routes.sources as sources_mod

from ._outbound_helpers import PUBLIC_IP, install_fake_dns


@pytest.fixture(autouse=True)
def _dns(monkeypatch):
    """example.com resolves to a public address without a real DNS lookup."""
    install_fake_dns(monkeypatch).add("example.com", PUBLIC_IP)


def _page(html):
    return SimpleNamespace(text=html, raise_for_status=lambda: None)


def _settings(key):
    return {
        "FIRECRAWL_RATE_LIMIT_PER_MINUTE": 30,
    }[key]


def test_denied_limiter_skips_map_and_uses_fallback(monkeypatch):
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fake-key")
    monkeypatch.setattr(sources_mod, "get_setting", _settings)
    monkeypatch.setattr(sources_mod.external_limiter, "acquire_blocking", lambda *a, **kw: False)

    calls = []

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, url, **kw):
            calls.append(("post", url))
            raise AssertionError("must not call Firecrawl /map when denied")

    def fake_fetch(method, url, **kw):
        calls.append((method.lower(), url))
        return _page('<a href="https://example.com/page1">x</a>')

    monkeypatch.setattr(sources_mod.httpx, "Client", FakeClient)
    # The HTML fallback fetches the tenant's URL through the checked request.
    monkeypatch.setattr(sources_mod, "fetch", fake_fetch)
    urls = sources_mod._discover_urls_crawl("https://example.com", 10)
    assert ("get", "https://example.com") in calls
    assert all(kind != "post" for kind, _ in calls)
    assert "https://example.com/page1" in urls


def test_allowed_limiter_calls_map(monkeypatch):
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fake-key")
    monkeypatch.setattr(sources_mod, "get_setting", _settings)
    monkeypatch.setattr(sources_mod.external_limiter, "acquire_blocking", lambda *a, **kw: True)

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, url, **kw):
            r = MagicMock()
            r.raise_for_status.return_value = None
            r.json.return_value = {"links": ["https://example.com/a"]}
            return r

    monkeypatch.setattr(sources_mod.httpx, "Client", FakeClient)
    urls = sources_mod._discover_urls_crawl("https://example.com", 10)
    assert urls == ["https://example.com/a"]


def test_map_auth_failure_logs_error(monkeypatch, caplog):
    """A 401/403 from Firecrawl /map means the platform key is bad —
    that must be loud (ERROR), not a silent WARNING-level fallback."""
    import httpx as _httpx

    monkeypatch.setenv("FIRECRAWL_API_KEY", "revoked-key")
    monkeypatch.setattr(sources_mod, "get_setting", _settings)
    monkeypatch.setattr(sources_mod.external_limiter, "acquire_blocking", lambda *a, **kw: True)

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, url, **kw):
            raise _httpx.HTTPStatusError(
                "401",
                request=_httpx.Request("POST", url),
                response=type("R", (), {"status_code": 401})(),
            )

    def fake_fetch(method, url, **kw):
        return _page('<a href="https://example.com/page1">x</a>')

    monkeypatch.setattr(sources_mod.httpx, "Client", FakeClient)
    monkeypatch.setattr(sources_mod, "fetch", fake_fetch)
    urls = sources_mod._discover_urls_crawl("https://example.com", 10)
    assert "https://example.com/page1" in urls  # fallback still works
    assert any(r.levelname == "ERROR" for r in caplog.records), (
        "auth failure against Firecrawl must log at ERROR level"
    )
