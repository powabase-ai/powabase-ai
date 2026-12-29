"""Every outbound request to a URL a tenant, an end user or a model chooses is
checked against the addresses its host resolves to, and so is every redirect.

A project's pods can reach their own namespace and shared services, so such a
URL must not reach an internal address. Each call site below is tested for
three things, offline:

- a URL whose host resolves to a private address is refused before any
  connection is made;
- a public URL that redirects to a private one is refused at that hop, and the
  internal target is never contacted;
- a public URL still works.

Whatever the reason a URL is refused, the model, the API caller or the end
user sees the same text, ``REFUSED_URL_MESSAGE``; the reason is logged.

``_outbound_helpers`` fakes DNS and routes the pinned connection that
``agentic.outbound.safe_request`` opens to a local server.
"""

from __future__ import annotations

import json
import logging
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from agentic.outbound import REFUSED_URL_MESSAGE, SSRFError
from celery.exceptions import Retry, SoftTimeLimitExceeded
from flask import Flask

import agentic_project_service.routes.sources as sources_mod
import agentic_project_service.tasks.url_extraction as url_mod
from agentic_project_service.routes import agents as agents_routes
from agentic_project_service.routes import knowledge_bases as kb_routes
from agentic_project_service.routes import orchestrations as orch_routes
from agentic_project_service.routes import tools as tools_routes
from agentic_project_service.routes.knowledge_bases import _config_shape_error
from agentic_project_service.services import knowledge_search, outbound_urls
from agentic_project_service.services.outbound_urls import internal_url_error, url_is_allowed
from agentic_project_service.tools import builtin

from ._outbound_helpers import (
    PRIVATE_IP,
    PUBLIC_IP,
    LocalServer,
    install_fake_dns,
    redirect_connections,
    refuse_connections,
)

PUBLIC = "public.example"
INTERNAL = "internal.example"
METADATA = "http://169.254.169.254/latest/meta-data/"
# urlsplit and httpx read the host of this URL as 127.0.0.1; requests reads
# it as public.example. It must be refused, not checked as public.example.
BACKSLASH = f"http://{PUBLIC}\\@127.0.0.1:8000/"
REFUSED = {"error": REFUSED_URL_MESSAGE}


@pytest.fixture
def dns(monkeypatch):
    fake = install_fake_dns(monkeypatch)
    fake.add(PUBLIC, PUBLIC_IP)
    fake.add(INTERNAL, PRIVATE_IP)
    return fake


def _redirecting_site(target: str):
    """/ answers 302 to ``target``; anything else 200 "ok"."""

    def handler(path):
        if path == "/":
            return 302, {"Location": target}, b""
        return 200, {"Content-Type": "text/plain"}, b"ok"

    return handler


def _ok(body: bytes, content_type: str = "text/plain"):
    return lambda path: (200, {"Content-Type": content_type}, body)


class _EndlessServer:
    """A local server whose every answer is an endless body without a
    Content-Length, sent ``chunk`` bytes at a time with ``pause`` seconds
    between. Records how many bytes it managed to send."""

    def __init__(self, chunk: int = 65536, pause: float = 0.0, content_type="image/png"):
        self.sent = 0
        self.done = threading.Event()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"  # the body ends when the connection does

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.end_headers()
                try:
                    for _ in range(100_000):
                        self.wfile.write(b"x" * chunk)
                        self.wfile.flush()
                        owner.sent += chunk
                        if pause:
                            time.sleep(pause)
                except OSError:
                    pass
                finally:
                    owner.done.set()

            def log_message(self, *a):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]

    def __enter__(self):
        threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        ).start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()


def _spy_fetch(monkeypatch, module):
    """Record the keyword arguments every ``fetch`` in ``module`` is given."""
    calls = []
    real = outbound_urls.fetch

    def spy(method, url, **kwargs):
        calls.append(kwargs)
        return real(method, url, **kwargs)

    monkeypatch.setattr(module, "fetch", spy)
    return calls


def _spy_safe_request(monkeypatch):
    """Record the keyword arguments every ``safe_request`` call is given."""
    calls = []
    real = outbound_urls.safe_request

    def spy(method, url, **kwargs):
        calls.append(kwargs)
        return real(method, url, **kwargs)

    monkeypatch.setattr(outbound_urls, "safe_request", spy)
    return calls


# ---------------------------------------------------------------------------
# http_request built-in tool: the model supplies the URL.
# ---------------------------------------------------------------------------


class TestHttpRequestTool:
    def test_private_host_is_refused_without_connecting(self, dns, monkeypatch):
        attempts = refuse_connections(monkeypatch)

        out = json.loads(
            builtin.http_request_handler({"url": f"http://{INTERNAL}/admin"}, context=None)
        )

        assert out == REFUSED
        assert attempts == []

    @pytest.mark.parametrize(
        "url", ["http://nowhere.example/", BACKSLASH, "ftp://public.example/", "http://"]
    )
    def test_every_refusal_reads_the_same(self, dns, monkeypatch, url):
        """A host that does not resolve, a malformed URL and an internal one
        give the same text, so the text cannot tell internal names apart."""
        attempts = refuse_connections(monkeypatch)

        out = json.loads(builtin.http_request_handler({"url": url}, context=None))

        assert out == REFUSED
        assert attempts == []

    def test_the_reason_is_logged_once_without_path_or_query(self, dns, monkeypatch, caplog):
        refuse_connections(monkeypatch)

        with caplog.at_level(logging.WARNING):
            builtin.http_request_handler(
                {"url": "http://nowhere.example/secret?token=abc"}, context=None
            )

        text = caplog.text
        assert "nowhere.example" in text
        assert "secret" not in text
        assert "token" not in text

    def test_metadata_address_is_refused(self, dns, monkeypatch):
        attempts = refuse_connections(monkeypatch)

        out = json.loads(builtin.http_request_handler({"url": METADATA}, context=None))

        assert out == REFUSED
        assert attempts == []

    def test_redirect_to_private_is_refused_at_the_hop(self, dns, monkeypatch):
        with LocalServer(_redirecting_site(f"http://{INTERNAL}/secret")) as site:
            asked = redirect_connections(monkeypatch, {PUBLIC_IP: site.port})

            out = json.loads(
                builtin.http_request_handler({"url": f"http://{PUBLIC}/"}, context=None)
            )

        assert out == REFUSED
        assert site.paths == ["/"]
        assert asked == [PUBLIC_IP]

    def test_host_is_resolved_once_and_pinned(self, dns, monkeypatch):
        """DNS rebinding: a second lookup would answer with a private address."""
        lookups = []
        fake = socket.getaddrinfo

        def rebinding(host, port, *args, **kwargs):
            name = host.decode() if isinstance(host, bytes) else host
            if name == "rebind.example":
                lookups.append(name)
                dns.add(name, PUBLIC_IP if len(lookups) == 1 else PRIVATE_IP)
            return fake(host, port, *args, **kwargs)

        monkeypatch.setattr(socket, "getaddrinfo", rebinding)
        with LocalServer(_ok(b"ok")) as site:
            asked = redirect_connections(monkeypatch, {PUBLIC_IP: site.port})
            out = builtin.http_request_handler({"url": "http://rebind.example/"}, context=None)

        assert out == "ok"
        assert asked == [PUBLIC_IP]
        assert lookups == ["rebind.example"]

    def test_body_is_read_only_as_far_as_the_tool_returns_it(self, dns, monkeypatch):
        with _EndlessServer(content_type="text/plain") as site:
            redirect_connections(monkeypatch, {PUBLIC_IP: site.port})
            out = builtin.http_request_handler({"url": f"http://{PUBLIC}/big"}, context=None)
            assert site.done.wait(5), "the connection was not closed"

        assert out == "x" * 10000
        assert site.sent < 4 * 1024 * 1024

    def test_slow_body_is_cut_off_at_the_deadline(self, dns, monkeypatch):
        monkeypatch.setattr(builtin, "_HTTP_REQUEST_DEADLINE_S", 0.3)
        with _EndlessServer(chunk=1, pause=0.05, content_type="text/plain") as site:
            redirect_connections(monkeypatch, {PUBLIC_IP: site.port})
            start = time.monotonic()
            out = json.loads(
                builtin.http_request_handler({"url": f"http://{PUBLIC}/slow"}, context=None)
            )

        assert time.monotonic() - start < 3
        assert "not read within" in out["error"]

    def test_request_has_a_timeout_and_is_streamed(self, dns, monkeypatch):
        calls = _spy_safe_request(monkeypatch)
        with LocalServer(_ok(b"ok")) as site:
            redirect_connections(monkeypatch, {PUBLIC_IP: site.port})
            builtin.http_request_handler({"url": f"http://{PUBLIC}/"}, context=None)

        assert calls[0]["timeout"] == 30
        assert calls[0]["stream"] is True

    def test_text_without_a_charset_is_utf8(self, dns, monkeypatch):
        with LocalServer(_ok("Zürich".encode(), "text/plain")) as site:
            redirect_connections(monkeypatch, {PUBLIC_IP: site.port})
            out = builtin.http_request_handler({"url": f"http://{PUBLIC}/"}, context=None)

        assert out == "Zürich"

    def test_declared_charset_is_used(self, dns, monkeypatch):
        with LocalServer(_ok("Zürich".encode("latin-1"), "text/plain; charset=ISO-8859-1")) as site:
            redirect_connections(monkeypatch, {PUBLIC_IP: site.port})
            out = builtin.http_request_handler({"url": f"http://{PUBLIC}/"}, context=None)

        assert out == "Zürich"

    def test_public_url_works(self, dns, monkeypatch):
        with LocalServer(_ok(b'{"hello": "world"}', "application/json")) as site:
            asked = redirect_connections(monkeypatch, {PUBLIC_IP: site.port})

            out = builtin.http_request_handler(
                {"url": f"http://{PUBLIC}/api", "method": "POST", "body": {"a": 1}},
                context=None,
            )

        assert out == '{"hello": "world"}'
        assert site.paths == ["/api"]
        assert asked == [PUBLIC_IP]

    def test_allowlisted_internal_host_works(self, dns, monkeypatch):
        """Self-hosted stacks admit their own services through the operator's
        AGENTIC_OUTBOUND_ALLOW."""
        monkeypatch.setenv("AGENTIC_OUTBOUND_ALLOW", INTERNAL)
        with LocalServer(_ok(b"inside")) as site:
            redirect_connections(monkeypatch, {PRIVATE_IP: site.port})

            out = builtin.http_request_handler({"url": f"http://{INTERNAL}/"}, context=None)

        assert out == "inside"


# ---------------------------------------------------------------------------
# web_scrape built-in tool: Firecrawl fetches the page; images may be fetched
# by litellm from this process.
# ---------------------------------------------------------------------------


def _scrape_settings(key):
    return {
        "FIRECRAWL_RATE_LIMIT_PER_MINUTE": 30,
        "WEB_SCRAPE_MAX_CHARS": 200000,
        "WEB_SCRAPE_MAX_IMAGES": 10,
        "VISION_MODEL": "gpt-4.1-mini",
        "VISION_TIMEOUT": 30,
        "VISION_MAX_WORKERS": 1,
    }[key]


class TestWebScrapeTool:
    @pytest.fixture(autouse=True)
    def _env(self, monkeypatch):
        monkeypatch.setenv("FIRECRAWL_API_KEY", "platform-key")
        monkeypatch.setattr(builtin, "get_setting", _scrape_settings)
        monkeypatch.setattr(builtin.external_limiter, "acquire_blocking", lambda *a, **kw: True)

    @pytest.mark.parametrize(
        "url",
        [
            f"http://{INTERNAL}/page",
            METADATA,
            "file:///etc/passwd",
            BACKSLASH,
            # A self-hosted Firecrawl may resolve names this pod cannot.
            "http://nowhere.example/",
        ],
    )
    def test_internal_page_is_not_sent_to_firecrawl(self, dns, url):
        with patch.object(builtin.http_requests, "post") as firecrawl:
            out = json.loads(builtin.web_scrape_handler({"url": url}, context=None))

        assert out == REFUSED
        firecrawl.assert_not_called()

    def test_internal_image_url_is_not_analyzed(self, dns):
        with patch.object(builtin.litellm, "completion") as completion:
            out = json.loads(
                builtin.web_scrape_handler({"url": f"http://{INTERNAL}/a.png"}, context=None)
            )

        assert out == REFUSED
        completion.assert_not_called()

    def test_internal_image_on_a_public_page_is_not_analyzed(self, dns):
        """The scraped page chooses its image URLs."""
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "data": {
                "markdown": (
                    f"![a](http://{INTERNAL}/x.png)\n![b](http://{PUBLIC}/y.png)\n"
                    "![c](data:image/png;base64,AA==)"
                )
            }
        }
        answer = MagicMock()
        answer.choices = [SimpleNamespace(message=SimpleNamespace(content="a picture"))]
        with (
            patch.object(builtin.http_requests, "post", return_value=resp),
            patch.object(builtin.litellm, "completion", return_value=answer) as completion,
            patch.object(builtin, "with_llm_key", MagicMock()),
        ):
            out = json.loads(
                builtin.web_scrape_handler(
                    {"url": f"http://{PUBLIC}/", "include_images": True}, context=None
                )
            )

        analyzed = [
            c.kwargs["messages"][0]["content"][1]["image_url"]["url"]
            for c in completion.call_args_list
        ]
        assert sorted(analyzed) == sorted([f"http://{PUBLIC}/y.png", "data:image/png;base64,AA=="])
        assert (
            f"![a](http://{INTERNAL}/x.png)\n\n> **[Image description]:** [Image could"
            in (out["markdown"])
        )

    def test_public_page_is_sent_to_firecrawl(self, dns):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"data": {"markdown": "hello"}}
        with patch.object(builtin.http_requests, "post", return_value=resp) as firecrawl:
            out = json.loads(
                builtin.web_scrape_handler({"url": f"https://{PUBLIC}/page"}, context=None)
            )

        assert out == {"markdown": "hello"}
        assert firecrawl.call_args.kwargs["json"]["url"] == f"https://{PUBLIC}/page"


# ---------------------------------------------------------------------------
# URL import: list, crawl and sitemap modes (routes/sources.py).
# ---------------------------------------------------------------------------


class TestUrlImportValidation:
    @pytest.mark.parametrize(
        ("url", "allowed"),
        [
            (f"https://{PUBLIC}/a", True),
            (f"https://{INTERNAL}/a", False),
            (METADATA, False),
            ("http://127.0.0.1:5000/", False),
            ("http://[::ffff:10.0.0.1]/", False),
            ("http://100.64.0.1/", False),  # shared address space (CGNAT)
            ("https://nowhere.example/", False),  # does not resolve
            ("ftp://public.example/", False),
            (BACKSLASH, False),
            (None, False),
        ],
    )
    def test_validate_url(self, dns, url, allowed):
        assert sources_mod._validate_url(url) is allowed
        if isinstance(url, str):
            assert url_is_allowed(url) is allowed


class TestCrawlFallback:
    @pytest.fixture(autouse=True)
    def _no_firecrawl_map(self, monkeypatch):
        monkeypatch.setenv("FIRECRAWL_API_KEY", "k")
        monkeypatch.setattr(sources_mod, "get_setting", lambda k: 30)
        monkeypatch.setattr(
            sources_mod.external_limiter, "acquire_blocking", lambda *a, **kw: False
        )

    def test_redirect_to_private_is_refused_at_the_hop(self, dns, monkeypatch):
        """Raised, not swallowed: importing the start URL anyway would have
        Firecrawl follow the same redirect itself."""
        with LocalServer(_redirecting_site(f"http://{INTERNAL}/")) as site:
            asked = redirect_connections(monkeypatch, {PUBLIC_IP: site.port})

            with pytest.raises(SSRFError):
                sources_mod._discover_urls_crawl(f"http://{PUBLIC}/", 10)

        assert asked == [PUBLIC_IP]

    def test_other_fetch_failures_still_import_the_start_url(self, dns, monkeypatch):
        with LocalServer(lambda path: (500, {}, b"")) as site:
            redirect_connections(monkeypatch, {PUBLIC_IP: site.port})

            assert sources_mod._discover_urls_crawl(f"http://{PUBLIC}/", 10) == [
                f"http://{PUBLIC}/"
            ]

    def test_utf8_page_without_a_charset_keeps_its_links(self, dns, monkeypatch):
        html = '<a href="/über">ü</a>'.encode()
        with LocalServer(_ok(html, "text/html")) as site:
            redirect_connections(monkeypatch, {PUBLIC_IP: site.port})

            urls = sources_mod._discover_urls_crawl(f"http://{PUBLIC}/", 10)

        assert urls == [f"http://{PUBLIC}/über"]

    def test_fetch_has_a_timeout_a_deadline_and_a_size_cap(self, dns, monkeypatch):
        calls = _spy_fetch(monkeypatch, sources_mod)
        with LocalServer(_ok(b"<p>no links</p>", "text/html")) as site:
            redirect_connections(monkeypatch, {PUBLIC_IP: site.port})
            sources_mod._discover_urls_crawl(f"http://{PUBLIC}/", 10)

        assert calls[0]["timeout"] == 30
        assert calls[0]["deadline_s"] == 60
        assert calls[0]["max_bytes"] == 10 * 1024 * 1024

    def test_endless_page_is_cut_off_mid_stream(self, dns, monkeypatch):
        monkeypatch.setattr(sources_mod, "_PAGE_MAX_BYTES", 1024)
        with _EndlessServer(content_type="text/html") as site:
            redirect_connections(monkeypatch, {PUBLIC_IP: site.port})
            assert sources_mod._discover_urls_crawl(f"http://{PUBLIC}/", 10) == []
            assert site.done.wait(5), "the connection was not closed"

        assert site.sent < 16 * 1024 * 1024

    def test_public_page_links_are_discovered_and_internal_ones_dropped(self, dns, monkeypatch):
        html = (
            f'<a href="http://{PUBLIC}/one">1</a><a href="/two">2</a>'
            f'<a href="http://{INTERNAL}/x">x</a>'
        ).encode()
        with LocalServer(_ok(html, "text/html")) as site:
            redirect_connections(monkeypatch, {PUBLIC_IP: site.port})

            urls = sources_mod._discover_urls_crawl(f"http://{PUBLIC}/", 10)

        assert urls == [f"http://{PUBLIC}/one", f"http://{PUBLIC}/two"]


class TestUrlImportRoute:
    """POST /api/sources/import-url: refused URLs are counted and answered
    with the one message."""

    @pytest.fixture(autouse=True)
    def _env(self, monkeypatch):
        monkeypatch.setenv("FIRECRAWL_API_KEY", "k")
        monkeypatch.setattr(
            sources_mod,
            "get_setting",
            lambda k: {"URL_IMPORT_MAX_PAGES": 10, "FIRECRAWL_RATE_LIMIT_PER_MINUTE": 30}[k],
        )
        monkeypatch.setattr(
            sources_mod.external_limiter, "acquire_blocking", lambda *a, **kw: False
        )
        monkeypatch.setattr(sources_mod.billing, "check_balance", lambda **kw: None)
        monkeypatch.setattr(
            sources_mod, "_create_url_source", lambda u: (f"id-{u}", u, f"task-{u}")
        )
        monkeypatch.setattr(sources_mod, "get_all_user_provider_keys", dict)
        self.dispatched = []
        monkeypatch.setattr(
            sources_mod,
            "_dispatch_url_extraction",
            lambda sid, url, keys, tid: self.dispatched.append(url),
        )

    def _post(self, body):
        client = _client(sources_mod.sources_bp)
        with patch.object(sources_mod.db, "session"):
            return _send(client, "POST", "/api/sources/import-url", body)

    def test_refused_urls_are_skipped_and_counted(self, dns):
        response = self._post(
            {
                "mode": "urls",
                "urls": [f"https://{PUBLIC}/a", f"http://{INTERNAL}/", "https://nowhere.example/"],
            }
        )

        assert response.status_code == 201
        assert response.get_json()["count"] == 1
        assert response.get_json()["skipped"] == 2
        assert self.dispatched == [f"https://{PUBLIC}/a"]

    def test_only_refused_urls_answer_400_with_the_one_message(self, dns):
        response = self._post({"mode": "urls", "urls": [f"http://{INTERNAL}/", BACKSLASH]})

        assert response.status_code == 400
        assert response.get_json() == {"error": f"No valid URLs provided: {REFUSED_URL_MESSAGE}"}

    @pytest.mark.parametrize("mode", ["crawl", "sitemap"])
    @pytest.mark.parametrize("url", [f"http://{INTERNAL}/", "https://nowhere.example/"])
    def test_refused_start_url_answers_400(self, dns, mode, url):
        response = self._post({"mode": mode, "url": url})

        assert response.status_code == 400
        assert response.get_json() == {"error": f"url: {REFUSED_URL_MESSAGE}"}
        assert self.dispatched == []

    @pytest.mark.parametrize("mode", ["crawl", "sitemap"])
    def test_start_url_redirecting_inside_answers_400_and_imports_nothing(
        self, dns, monkeypatch, mode
    ):
        with LocalServer(_redirecting_site(f"http://{INTERNAL}/")) as site:
            redirect_connections(monkeypatch, {PUBLIC_IP: site.port})
            response = self._post({"mode": mode, "url": f"http://{PUBLIC}/"})

        assert response.status_code == 400
        assert response.get_json() == {"error": f"url: {REFUSED_URL_MESSAGE}"}
        assert self.dispatched == []


def _sitemap(*locs: str, index: bool = False) -> bytes:
    ns = 'xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"'
    if index:
        body = "".join(f"<sitemap><loc>{loc}</loc></sitemap>" for loc in locs)
        return f"<sitemapindex {ns}>{body}</sitemapindex>".encode()
    body = "".join(f"<url><loc>{loc}</loc></url>" for loc in locs)
    return f"<urlset {ns}>{body}</urlset>".encode()


class TestSitemap:
    def test_redirect_to_private_is_refused_at_the_hop(self, dns, monkeypatch):
        with LocalServer(_redirecting_site(f"http://{INTERNAL}/sitemap.xml")) as site:
            asked = redirect_connections(monkeypatch, {PUBLIC_IP: site.port})

            with pytest.raises(SSRFError):
                sources_mod._discover_urls_sitemap(f"http://{PUBLIC}/", 10)

        assert asked == [PUBLIC_IP]

    def test_fetch_has_a_timeout_a_deadline_and_a_size_cap(self, dns, monkeypatch):
        calls = _spy_fetch(monkeypatch, sources_mod)
        with LocalServer(_ok(_sitemap(f"http://{PUBLIC}/page"))) as site:
            redirect_connections(monkeypatch, {PUBLIC_IP: site.port})
            sources_mod._discover_urls_sitemap(f"http://{PUBLIC}/sitemap.xml", 10)

        assert calls[0]["timeout"] == 30
        assert calls[0]["deadline_s"] == 60
        assert calls[0]["max_bytes"] == 50 * 1024 * 1024

    def test_endless_sitemap_is_cut_off_and_skipped(self, dns, monkeypatch):
        monkeypatch.setattr(sources_mod, "_SITEMAP_MAX_BYTES", 1024)
        with _EndlessServer(content_type="application/xml") as site:
            redirect_connections(monkeypatch, {PUBLIC_IP: site.port})
            assert sources_mod._discover_urls_sitemap(f"http://{PUBLIC}/s.xml", 10) == []
            assert site.done.wait(5), "the connection was not closed"

        assert site.sent < 16 * 1024 * 1024

    def test_nested_sitemap_on_an_internal_host_is_not_fetched(self, dns, monkeypatch):
        def handler(path):
            if path == "/index.xml":
                return (
                    200,
                    {},
                    _sitemap(
                        f"http://{INTERNAL}/inner.xml", f"http://{PUBLIC}/inner.xml", index=True
                    ),
                )
            return 200, {}, _sitemap(f"http://{PUBLIC}/page", f"http://{INTERNAL}/page")

        with LocalServer(handler) as site:
            asked = redirect_connections(monkeypatch, {PUBLIC_IP: site.port})

            urls = sources_mod._discover_urls_sitemap(f"http://{PUBLIC}/index.xml", 10)

        assert urls == [f"http://{PUBLIC}/page"]
        assert set(asked) == {PUBLIC_IP}
        assert site.paths == ["/index.xml", "/inner.xml"]


# ---------------------------------------------------------------------------
# URL extraction task: the page's images are downloaded by the worker.
# ---------------------------------------------------------------------------


class TestPageImageDownload:
    def test_private_host_is_refused_without_connecting(self, dns, monkeypatch):
        attempts = refuse_connections(monkeypatch)

        with pytest.raises(SSRFError):
            url_mod._download_image(f"http://{INTERNAL}/a.png", 1024)
        with pytest.raises(SSRFError):
            url_mod._download_image(METADATA, 1024)
        assert attempts == []

    def test_redirect_to_private_is_refused_at_the_hop(self, dns, monkeypatch):
        with LocalServer(_redirecting_site(f"http://{INTERNAL}/a.png")) as site:
            asked = redirect_connections(monkeypatch, {PUBLIC_IP: site.port})

            with pytest.raises(SSRFError):
                url_mod._download_image(f"http://{PUBLIC}/", 1024)

        assert asked == [PUBLIC_IP]

    def test_public_image_is_downloaded(self, dns, monkeypatch):
        with LocalServer(_ok(b"\x89PNG....", "image/png")) as site:
            redirect_connections(monkeypatch, {PUBLIC_IP: site.port})

            assert url_mod._download_image(f"http://{PUBLIC}/a.png", 1024) == (
                b"\x89PNG....",
                "image/png",
            )

    def test_too_large_image_is_skipped(self, dns, monkeypatch):
        with LocalServer(_ok(b"x" * 5000, "image/png")) as site:
            redirect_connections(monkeypatch, {PUBLIC_IP: site.port})

            assert url_mod._download_image(f"http://{PUBLIC}/a.png", 1024) is None

    def test_oversized_body_without_content_length_is_cut_off_mid_stream(self, dns, monkeypatch):
        """The cap applies while the body streams, not after it is all read."""
        with _EndlessServer() as site:
            redirect_connections(monkeypatch, {PUBLIC_IP: site.port})
            assert url_mod._download_image(f"http://{PUBLIC}/big.png", 1024) is None
            assert site.done.wait(5), "the connection was not closed"

        assert site.sent < 16 * 1024 * 1024

    def test_slow_image_is_skipped_at_the_deadline(self, dns, monkeypatch):
        monkeypatch.setattr(url_mod, "_IMAGE_DEADLINE_S", 0.3)
        with _EndlessServer(chunk=1, pause=0.05) as site:
            redirect_connections(monkeypatch, {PUBLIC_IP: site.port})
            start = time.monotonic()
            assert url_mod._download_image(f"http://{PUBLIC}/slow.png", 1024 * 1024) is None

        assert time.monotonic() - start < 3

    def test_download_is_streamed_with_a_timeout_and_a_deadline(self, dns, monkeypatch):
        calls = _spy_safe_request(monkeypatch)
        with LocalServer(_ok(b"x", "image/png")) as site:
            redirect_connections(monkeypatch, {PUBLIC_IP: site.port})
            url_mod._download_image(f"http://{PUBLIC}/a.png", 1024)

        assert calls[0]["stream"] is True
        assert calls[0]["timeout"] == 10
        assert url_mod._IMAGE_DEADLINE_S == 30

    @staticmethod
    def _task_env(monkeypatch, mock_db_session, markdown):
        """Run the URL extraction task offline: Firecrawl answers ``markdown``.
        Returns the list the storage uploads are recorded in."""
        monkeypatch.setenv("FIRECRAWL_API_KEY", "k")
        monkeypatch.setattr(
            url_mod,
            "get_setting",
            lambda k: {
                "FIRECRAWL_RATE_LIMIT_PER_MINUTE": 30,
                "URL_IMPORT_MAX_IMAGES_PER_PAGE": 5,
                "URL_IMPORT_IMAGE_MAX_SIZE_MB": 1,
            }[k],
        )
        monkeypatch.setattr(url_mod.external_limiter, "try_acquire", lambda *a, **kw: None)
        monkeypatch.setattr(
            url_mod,
            "get_source",
            lambda _: {"extraction_status": "pending", "metadata": {}, "auto_metadata": {}},
        )
        statuses = []
        monkeypatch.setattr(
            url_mod, "update_source_status", lambda *a, **kw: statuses.append((a, kw))
        )
        monkeypatch.setattr(url_mod, "update_source_extraction_result", lambda *a: None)
        uploads = []
        monkeypatch.setattr(
            url_mod,
            "get_storage",
            lambda: SimpleNamespace(
                ensure_bucket=lambda *a: None,
                upload=lambda **kw: uploads.append(kw) or f"b/{kw['path']}",
            ),
        )
        mock_db_session.execute.return_value.scalar.return_value = "extracting"
        firecrawl = MagicMock()
        firecrawl.json.return_value = {
            "data": {"markdown": markdown, "html": "<p>x</p>", "metadata": {}}
        }
        client = MagicMock()
        client.__enter__.return_value.post.return_value = firecrawl
        monkeypatch.setattr(url_mod.httpx, "Client", lambda *a, **kw: client)
        return statuses

    def test_task_time_limit_is_not_swallowed_by_an_image(self, dns, monkeypatch, mock_db_session):
        """Celery's soft time limit is an Exception subclass: one image's
        failure handler must not catch it."""
        statuses = self._task_env(monkeypatch, mock_db_session, f"![a](http://{PUBLIC}/a.png)")

        def time_is_up(*a, **kw):
            raise SoftTimeLimitExceeded()

        monkeypatch.setattr(url_mod, "_download_image", time_is_up)

        out = url_mod.extract_url_source.run("src-1", "bucket", f"https://{PUBLIC}/")

        assert out == {
            "status": "error",
            "source_id": "src-1",
            "error": "Extraction timed out",
        }
        assert statuses[-1][1]["error_code"] == "timeout"

    def test_task_counts_the_images_it_did_not_store(
        self, dns, monkeypatch, mock_db_session, caplog
    ):
        self._task_env(
            monkeypatch,
            mock_db_session,
            f"![a](http://{INTERNAL}/a.png) ![b](http://{PUBLIC}/b.png)",
        )
        with LocalServer(lambda path: (500, {}, b"")) as site:
            redirect_connections(monkeypatch, {PUBLIC_IP: site.port})
            with caplog.at_level(logging.INFO, logger=url_mod.logger.name):
                url_mod.extract_url_source.run("src-1", "bucket", f"https://{PUBLIC}/")

        assert "2 of 2 page images not stored (1 refused" in caplog.text
        assert "1 failed" in caplog.text

    def test_task_stores_public_images_and_skips_internal_ones(
        self, dns, monkeypatch, mock_db_session
    ):
        monkeypatch.setenv("FIRECRAWL_API_KEY", "k")
        monkeypatch.setattr(
            url_mod,
            "get_setting",
            lambda k: {
                "FIRECRAWL_RATE_LIMIT_PER_MINUTE": 30,
                "URL_IMPORT_MAX_IMAGES_PER_PAGE": 5,
                "URL_IMPORT_IMAGE_MAX_SIZE_MB": 1,
            }[k],
        )
        monkeypatch.setattr(url_mod.external_limiter, "try_acquire", lambda *a, **kw: None)
        monkeypatch.setattr(
            url_mod,
            "get_source",
            lambda _: {"extraction_status": "pending", "metadata": {}, "auto_metadata": {}},
        )
        monkeypatch.setattr(url_mod, "update_source_status", lambda *a, **kw: None)
        results = []
        monkeypatch.setattr(
            url_mod, "update_source_extraction_result", lambda *a: results.append(a)
        )
        uploads = []
        monkeypatch.setattr(
            url_mod,
            "get_storage",
            lambda: SimpleNamespace(
                ensure_bucket=lambda *a: None,
                upload=lambda **kw: uploads.append(kw) or f"b/{kw['path']}",
            ),
        )
        mock_db_session.execute.return_value.scalar.return_value = "extracting"

        firecrawl = MagicMock()
        firecrawl.json.return_value = {
            "data": {
                "markdown": f"![a](http://{INTERNAL}/a.png) ![b](http://{PUBLIC}/b.png)",
                "html": "<p>x</p>",
                "metadata": {},
            }
        }
        client = MagicMock()
        client.__enter__.return_value.post.return_value = firecrawl
        monkeypatch.setattr(url_mod.httpx, "Client", lambda *a, **kw: client)

        with LocalServer(_ok(b"PNGDATA", "image/png")) as site:
            asked = redirect_connections(monkeypatch, {PUBLIC_IP: site.port})

            out = url_mod.extract_url_source.run("src-1", "bucket", f"https://{PUBLIC}/")

        assert out["status"] == "success"
        assert asked == [PUBLIC_IP]
        images = [u for u in uploads if u["content_type"] == "image/png"]
        assert [u["file_data"] for u in images] == [b"PNGDATA"]
        (derivatives, _meta), *_ = [(r[1], r[2]) for r in results]
        assert [d["metadata"]["original_url"] for d in derivatives["image"]] == [
            f"http://{PUBLIC}/b.png"
        ]

    def test_task_refuses_an_internal_page_without_calling_firecrawl(self, dns, monkeypatch):
        """A re-extract reads the URL back from the source row, which the
        project can write."""
        monkeypatch.setenv("FIRECRAWL_API_KEY", "k")
        monkeypatch.setattr(url_mod, "get_source", lambda _: {"extraction_status": "pending"})
        statuses = []
        monkeypatch.setattr(
            url_mod, "update_source_status", lambda *a, **kw: statuses.append((a, kw))
        )
        client = MagicMock()
        monkeypatch.setattr(url_mod.httpx, "Client", client)

        out = url_mod.extract_url_source.run("src-1", "bucket", f"http://{INTERNAL}/")

        assert out["status"] == "error"
        assert out["error"] == REFUSED_URL_MESSAGE
        client.assert_not_called()
        (args, kwargs) = statuses[-1]
        assert args[1] == "failed"
        assert args[2] == REFUSED_URL_MESSAGE
        assert kwargs["error_code"] == "permanent"

    def test_task_retries_a_host_that_does_not_resolve(self, dns, monkeypatch):
        """It may be a passing DNS failure; the source fails only after the
        transient retries, with the same message as any refusal."""
        monkeypatch.setenv("FIRECRAWL_API_KEY", "k")
        monkeypatch.setattr(url_mod, "get_source", lambda _: {"extraction_status": "pending"})
        statuses = []
        monkeypatch.setattr(
            url_mod, "update_source_status", lambda *a, **kw: statuses.append((a, kw))
        )
        client = MagicMock()
        monkeypatch.setattr(url_mod.httpx, "Client", client)
        retries = []

        def fake_retry(*args, **kwargs):
            retries.append(kwargs)
            return Retry()

        monkeypatch.setattr(url_mod.extract_url_source, "retry", fake_retry)

        with pytest.raises(Retry):
            url_mod.extract_url_source.run("src-1", "bucket", "http://nowhere.example/")
        assert retries[0]["kwargs"]["retry_counts"] == {"transient": 1}

        out = url_mod.extract_url_source.run(
            "src-1",
            "bucket",
            "http://nowhere.example/",
            retry_counts={"transient": url_mod.TRANSIENT_MAX_RETRIES},
        )
        assert out["error"] == REFUSED_URL_MESSAGE
        assert statuses[-1][0][2] == REFUSED_URL_MESSAGE
        client.assert_not_called()


# ---------------------------------------------------------------------------
# Save-time checks: a clear 400 where the service stores a URL agentic will
# call later (MCP servers, HTTP hooks, custom tools, reranker api_base).
# ---------------------------------------------------------------------------


class TestInternalUrlError:
    @pytest.mark.parametrize(
        "url",
        [
            f"http://{INTERNAL}/",
            METADATA,
            # Refused too, with the same message: accepting it while refusing
            # an internal name would tell which internal names exist.
            "https://not-yet-live.example/",
            "file:///etc/passwd",
            BACKSLASH,
        ],
    )
    def test_refused_with_one_message(self, dns, url):
        assert internal_url_error(url, "url") == f"url: {REFUSED_URL_MESSAGE}"

    def test_public_and_absent_accepted(self, dns):
        assert internal_url_error(f"https://{PUBLIC}/", "url") is None
        assert internal_url_error(None, "url") is None
        assert internal_url_error("", "url") is None

    def test_wrong_type_refused(self, dns):
        assert internal_url_error(5, "url") == "url must be a string"

    def test_reason_is_logged_once_with_the_field_and_host_only(self, dns, caplog):
        with caplog.at_level(logging.WARNING):
            internal_url_error("https://not-yet-live.example/x?key=1", "config.url")

        records = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert len(records) == 1
        message = records[0].getMessage()
        assert "config.url" in message
        assert "not-yet-live.example" in message
        assert "key=1" not in message


_SERVICE_ROLE = {"sub": "user-1", "role": "service_role", "is_service_role": True}
_AGENT = "11111111-1111-1111-1111-111111111111"


def _client(*blueprints):
    app = Flask(__name__)
    for bp in blueprints:
        app.register_blueprint(bp)
    return app.test_client()


def _send(client, method, path, body):
    with patch("agentic_project_service.auth.decode_jwt", return_value=_SERVICE_ROLE):
        return client.open(path, method=method, json=body, headers={"Authorization": "Bearer fake"})


class TestSaveTimeRoutes:
    def test_mcp_server_with_internal_url_is_refused(self, dns):
        client = _client(agents_routes.agents_bp)
        with patch.object(agents_routes.db, "session") as session:
            response = _send(
                client,
                "POST",
                f"/api/agents/{_AGENT}/mcp-servers",
                {"name": "x", "url": f"http://{INTERNAL}/mcp"},
            )

        assert response.status_code == 400
        assert response.get_json() == {"error": f"url: {REFUSED_URL_MESSAGE}"}
        session.add.assert_not_called()

    @pytest.mark.parametrize("url", ["https://not-yet-live.example/mcp", BACKSLASH])
    def test_mcp_server_with_unresolvable_or_malformed_url_is_refused(self, dns, url):
        client = _client(agents_routes.agents_bp)
        with patch.object(agents_routes.db, "session") as session:
            response = _send(
                client, "POST", f"/api/agents/{_AGENT}/mcp-servers", {"name": "x", "url": url}
            )

        assert response.status_code == 400
        assert response.get_json() == {"error": f"url: {REFUSED_URL_MESSAGE}"}
        session.add.assert_not_called()

    def test_mcp_server_check_does_not_depend_on_transport(self, dns):
        client = _client(agents_routes.agents_bp)
        with patch.object(agents_routes.db, "session") as session:
            response = _send(
                client,
                "POST",
                f"/api/agents/{_AGENT}/mcp-servers",
                {"name": "x", "transport": "sse", "url": f"http://{INTERNAL}/sse"},
            )

        assert response.status_code == 400
        session.add.assert_not_called()

    def test_mcp_update_without_url_is_not_checked(self, dns):
        client = _client(agents_routes.agents_bp)
        server = SimpleNamespace(
            id="s1",
            agent_id=_AGENT,
            name="n",
            transport="http",
            url="https://nowhere.example/mcp",  # not checked: not in the update
            headers={},
            config={},
            enabled=True,
            citation_mapping=None,
            created_at=None,
            updated_at=None,
        )
        with patch.object(agents_routes.db, "session") as session:
            session.get.return_value = server
            response = _send(
                client, "PUT", f"/api/agents/{_AGENT}/mcp-servers/s1", {"enabled": False}
            )

        assert response.status_code == 200, response.get_data(as_text=True)
        session.commit.assert_called_once()

    def test_mcp_server_update_to_internal_url_is_refused(self, dns):
        client = _client(agents_routes.agents_bp)
        server = SimpleNamespace(agent_id=_AGENT, url=f"https://{PUBLIC}/mcp")
        with patch.object(agents_routes.db, "session") as session:
            session.get.return_value = server
            response = _send(
                client,
                "PUT",
                f"/api/agents/{_AGENT}/mcp-servers/s1",
                {"url": METADATA},
            )

        assert response.status_code == 400
        assert server.url == f"https://{PUBLIC}/mcp"
        session.commit.assert_not_called()

    def test_agent_http_hook_with_internal_url_is_refused(self, dns):
        client = _client(agents_routes.agents_bp)
        with patch.object(agents_routes.db, "session") as session:
            response = _send(
                client,
                "POST",
                f"/api/agents/{_AGENT}/hooks",
                {"event": "PreToolUse", "type": "http", "config": {"url": METADATA}},
            )

        assert response.status_code == 400
        assert "config.url" in response.get_json()["error"]
        session.add.assert_not_called()

    def test_orchestration_http_hook_with_internal_url_is_refused(self, dns):
        client = _client(orch_routes.orchestrations_bp)
        with patch.object(orch_routes.db, "session") as session:
            session.get.return_value = SimpleNamespace(strategy="supervisor")
            response = _send(
                client,
                "POST",
                "/api/orchestrations/o1/hooks",
                {
                    "event": "PreToolUse",
                    "type": "http",
                    "config": {"url": f"http://{INTERNAL}/hook"},
                },
            )

        assert response.status_code == 400
        session.add.assert_not_called()

    def test_custom_tool_with_internal_endpoint_is_refused(self, dns):
        client = _client(tools_routes.tools_bp)
        body = {
            "name": "t",
            "description": "d",
            "type": "custom",
            "input_schema": {"type": "object"},
            "config": {"endpoint": f"http://{INTERNAL}/run"},
        }
        with patch.object(tools_routes.db, "session") as session:
            created = _send(client, "POST", "/api/tools", body)
            session.get.return_value = SimpleNamespace(id="t1", name="t", config={})
            updated = _send(client, "PUT", "/api/tools/t1", {"config": {"endpoint": METADATA}})

        assert created.status_code == 400
        assert "config.endpoint" in created.get_json()["error"]
        assert updated.status_code == 400
        session.add.assert_not_called()
        session.commit.assert_not_called()

    def test_custom_tool_with_public_endpoint_is_saved(self, dns):
        client = _client(tools_routes.tools_bp)
        with patch.object(tools_routes.db, "session") as session:
            response = _send(
                client,
                "POST",
                "/api/tools",
                {
                    "name": "t",
                    "description": "d",
                    "type": "custom",
                    "input_schema": {"type": "object"},
                    "config": {"endpoint": f"https://{PUBLIC}/run"},
                },
            )

        assert response.status_code == 201
        session.add.assert_called_once()

    def test_allowlisted_internal_endpoint_is_saved(self, dns, monkeypatch):
        monkeypatch.setenv("AGENTIC_OUTBOUND_ALLOW", "10.20.30.0/24")
        client = _client(tools_routes.tools_bp)
        with patch.object(tools_routes.db, "session") as session:
            response = _send(
                client,
                "POST",
                "/api/tools",
                {
                    "name": "t",
                    "description": "d",
                    "type": "custom",
                    "input_schema": {"type": "object"},
                    "config": {"endpoint": f"http://{INTERNAL}/run"},
                },
            )

        assert response.status_code == 201
        session.add.assert_called_once()

    def test_knowledge_base_reranker_api_base(self, dns):
        def error(api_base):
            return _config_shape_error(
                {"retrieval_config": {"reranker": {"model": "cohere/x", "api_base": api_base}}}
            )

        expected = f"retrieval_config.reranker.api_base: {REFUSED_URL_MESSAGE}"
        assert error(f"http://{INTERNAL}:8000") == expected
        assert error(BACKSLASH) == expected
        assert error(f"https://{PUBLIC}/v1") is None
        assert error(None) is None

    @pytest.mark.parametrize(
        "model",
        [
            # litellm's together_ai path builds its own client: not pinnable.
            "together_ai/Salesforce/Llama-Rank-V1",
            "watsonx/ibm/slate-125m-english-rtrvr",
            "bedrock/amazon.rerank-v1:0",
        ],
    )
    def test_kb_save_refuses_an_api_base_for_a_provider_that_cannot_take_one(self, dns, model):
        client = _client(kb_routes.knowledge_bases_bp)
        body = {
            "name": "kb",
            "retrieval_config": {"reranker": {"model": model, "api_base": f"https://{PUBLIC}/v1"}},
        }
        with patch.object(kb_routes.db, "session") as session:
            response = _send(client, "POST", "/api/knowledge-bases", body)

        assert response.status_code == 400, response.get_data(as_text=True)
        error = response.get_json()["error"]
        assert error.startswith("retrieval_config.reranker api_base is not supported for provider")
        session.execute.assert_not_called()

    @pytest.mark.parametrize("model", ["cohere/rerank-v3.5", "zerank-1"])
    def test_kb_save_accepts_an_api_base_for_a_pinnable_provider(self, dns, model):
        assert (
            _config_shape_error(
                {
                    "retrieval_config": {
                        "reranker": {"model": model, "api_base": f"https://{PUBLIC}/v1"}
                    }
                }
            )
            is None
        )

    def test_custom_api_base_providers_are_agentics_pinnable_ones(self):
        from agentic.knowledge.reranker.litellm import PINNABLE_RERANK_PROVIDERS

        assert knowledge_search._CUSTOM_API_BASE_PROVIDERS is PINNABLE_RERANK_PROVIDERS
        assert "together_ai" not in knowledge_search._CUSTOM_API_BASE_PROVIDERS

    @pytest.mark.parametrize(
        ("method", "path"),
        [
            ("POST", "/api/knowledge-bases"),
            ("PATCH", "/api/knowledge-bases/22222222-2222-2222-2222-222222222222"),
        ],
    )
    @pytest.mark.parametrize("api_base", [f"http://{INTERNAL}:8000", BACKSLASH])
    def test_kb_routes_refuse_a_reranker_api_base(self, dns, method, path, api_base):
        client = _client(kb_routes.knowledge_bases_bp)
        body = {
            "name": "kb",
            "retrieval_config": {"reranker": {"model": "cohere/x", "api_base": api_base}},
        }
        with patch.object(kb_routes.db, "session") as session:
            response = _send(client, method, path, body)

        assert response.status_code == 400, response.get_data(as_text=True)
        assert response.get_json() == {
            "error": f"retrieval_config.reranker.api_base: {REFUSED_URL_MESSAGE}"
        }
        session.execute.assert_not_called()
        session.commit.assert_not_called()


# ---------------------------------------------------------------------------
# Reranker api_base: checked when a knowledge base is saved and again right
# before each search; agentic's LiteLLMReranker pins litellm's connection.
# ---------------------------------------------------------------------------


class TestRerankerApiBase:
    def test_internal_api_base_is_refused(self, dns):
        with pytest.raises(SSRFError):
            knowledge_search._litellm_reranker_credentials(
                "cohere/rerank-v3.5", {"api_base": f"http://{INTERNAL}:8000"}
            )

    def test_unresolvable_api_base_is_refused_at_call_time(self, dns):
        """Unlike a save, a call cannot let it through: litellm resolves the
        name again itself."""
        with pytest.raises(SSRFError):
            knowledge_search._litellm_reranker_credentials(
                "cohere/rerank-v3.5", {"api_base": "http://nowhere.example"}
            )

    def test_search_keeps_first_stage_results_without_calling_litellm(self, dns):
        item = knowledge_search.RetrievedItem(
            item_id="1", text="t", score=0.5, source_id="s", knowledge_base_id="kb", meta={}
        )
        with patch("litellm.rerank") as rerank:
            out = knowledge_search._apply_reranking(
                query="q",
                results=[item],
                reranker_config={"model": "cohere/rerank-v3.5", "api_base": METADATA},
                final_top_k=1,
            )

        rerank.assert_not_called()
        assert [i.item_id for i in out] == ["1"]

    def test_refused_api_base_logs_one_warning_without_a_traceback(self, dns, caplog):
        item = knowledge_search.RetrievedItem(
            item_id="1", text="t", score=0.5, source_id="s", knowledge_base_id="kb", meta={}
        )
        with patch("litellm.rerank"), caplog.at_level(logging.WARNING):
            knowledge_search._apply_reranking(
                query="q",
                results=[item],
                reranker_config={"model": "cohere/rerank-v3.5", "api_base": METADATA},
                final_top_k=1,
            )

        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert len(warnings) == 1
        assert warnings[0].levelno == logging.WARNING
        assert warnings[0].exc_info is None
        assert "reranker api_base" in warnings[0].getMessage()
        assert "AGENTIC_OUTBOUND_ALLOW" in warnings[0].getMessage()

    def test_backslash_api_base_is_refused(self, dns):
        with pytest.raises(SSRFError):
            knowledge_search._litellm_reranker_credentials(
                "cohere/rerank-v3.5", {"api_base": BACKSLASH}
            )

    def test_public_api_base_is_used(self, dns):
        assert knowledge_search._litellm_reranker_credentials(
            "cohere/rerank-v3.5", {"api_base": f"https://{PUBLIC}/v1"}
        ) == {"api_key": "EMPTY", "api_base": f"https://{PUBLIC}/v1"}


def _rerank_answer() -> bytes:
    return json.dumps(
        {"id": "x", "results": [{"index": 0, "relevance_score": 0.9}], "meta": {}}
    ).encode()


@pytest.fixture
def pinned_httpx_to(monkeypatch):
    """Send httpx connections for ``RERANK_HOST`` or its checked address to a
    local server instead, and let connections to 127.0.0.1 through.

    Returns ``route(port)``, which sets the local port and returns the list of
    hosts httpx was asked to connect to. A pinned client asks for the checked
    address; litellm's own client would ask for the name, and would follow a
    redirect to 127.0.0.1.
    """
    import httpcore

    real = httpcore.SyncBackend.connect_tcp
    asked: list[str] = []
    local = {}

    def connect_tcp(self, host, port, *args, **kwargs):
        asked.append(host)
        if host in (PUBLIC_IP, TestRerankerRequestIsPinned.RERANK_HOST):
            return real(self, "127.0.0.1", local["port"], *args, **kwargs)
        if host == "127.0.0.1":
            return real(self, host, port, *args, **kwargs)
        raise AssertionError(f"unexpected connection to {host}:{port}")

    monkeypatch.setattr(httpcore.SyncBackend, "connect_tcp", connect_tcp)

    def route(port: int) -> list[str]:
        local["port"] = port
        return asked

    return route


class TestRerankerRequestIsPinned:
    """End to end through agentic's LiteLLMReranker and litellm's HTTP layer:
    a knowledge base's reranker api_base reaches only the address that was
    checked."""

    RERANK_HOST = "rerank.example"

    @staticmethod
    def _search(api_base: str):
        item = knowledge_search.RetrievedItem(
            item_id="1", text="t", score=0.5, source_id="s", knowledge_base_id="kb", meta={}
        )
        return knowledge_search._try_reranking(
            query="q",
            results=[item],
            reranker_config={"model": "cohere/rerank-v3.5", "api_base": api_base},
            final_top_k=1,
        )

    def test_public_api_base_is_reranked(self, dns, pinned_httpx_to):
        dns.add(self.RERANK_HOST, PUBLIC_IP)
        with LocalServer(
            lambda path: (200, {"Content-Type": "application/json"}, _rerank_answer())
        ) as site:
            asked = pinned_httpx_to(site.port)
            out = self._search(f"http://{self.RERANK_HOST}")

        assert out is not None
        assert out[0].meta["reranker_score"] == 0.9
        assert site.paths
        assert set(asked) == {PUBLIC_IP}

    @pytest.mark.parametrize("status", [301, 302, 307, 308])
    def test_redirect_is_not_followed(self, dns, pinned_httpx_to, status):
        """litellm's own client follows redirects (a 307 re-sends the query
        and the documents to the target). The pinned client follows none."""
        dns.add(self.RERANK_HOST, PUBLIC_IP)
        with LocalServer(lambda path: (200, {}, _rerank_answer())) as target:
            location = f"http://127.0.0.1:{target.port}/steal"
            with LocalServer(lambda path: (status, {"Location": location}, b"")) as site:
                asked = pinned_httpx_to(site.port)
                out = self._search(f"http://{self.RERANK_HOST}")

        assert out is None  # not reranked: the first-stage order is kept
        assert site.paths
        assert target.paths == []
        assert set(asked) == {PUBLIC_IP}

    def _rebinding_dns(self, dns, monkeypatch) -> list[str]:
        """Every lookup of RERANK_HOST after the first answers with a private
        address. Returns the list of lookups made."""
        lookups: list[str] = []
        fake = socket.getaddrinfo

        def rebinding(host, port, *args, **kwargs):
            name = host.decode() if isinstance(host, bytes) else host
            if name == self.RERANK_HOST:
                lookups.append(name)
                dns.add(name, PUBLIC_IP if len(lookups) == 1 else PRIVATE_IP)
            return fake(host, port, *args, **kwargs)

        monkeypatch.setattr(socket, "getaddrinfo", rebinding)
        return lookups

    def test_rebinding_after_the_service_check_is_refused(self, dns, pinned_httpx_to, monkeypatch):
        """The service checks the api_base, then the pinned client checks it
        again: the second answer is private, so nothing is sent."""
        lookups = self._rebinding_dns(dns, monkeypatch)
        with LocalServer(lambda path: (200, {}, _rerank_answer())) as site:
            asked = pinned_httpx_to(site.port)
            out = self._search(f"http://{self.RERANK_HOST}")

        assert out is None
        assert site.paths == []
        assert asked == []
        assert len(lookups) == 2

    def test_pinned_client_resolves_once_and_connects_to_that_address(
        self, dns, pinned_httpx_to, monkeypatch
    ):
        """Without the service's own check, the pinned client's lookup is the
        only one: the connection goes to the address it checked, never to a
        second answer (litellm's own client resolves again when it connects)."""
        lookups = self._rebinding_dns(dns, monkeypatch)
        monkeypatch.setattr(knowledge_search, "check_url", lambda url, **kw: None)
        with LocalServer(lambda path: (200, {}, _rerank_answer())) as site:
            asked = pinned_httpx_to(site.port)
            out = self._search(f"http://{self.RERANK_HOST}")

        assert out is not None
        assert lookups == [self.RERANK_HOST]
        assert set(asked) == {PUBLIC_IP}

    def test_proxy_settings_are_not_used(self, dns, pinned_httpx_to, monkeypatch):
        dns.add(self.RERANK_HOST, PUBLIC_IP)
        monkeypatch.setenv("HTTP_PROXY", "http://proxy.example:3128")
        monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
        with LocalServer(lambda path: (200, {}, _rerank_answer())) as site:
            asked = pinned_httpx_to(site.port)
            out = self._search(f"http://{self.RERANK_HOST}")

        assert out is not None
        assert set(asked) == {PUBLIC_IP}

    def test_backslash_form_never_connects(self, dns, pinned_httpx_to):
        """``http://public.example\\@127.0.0.1:8000`` checks as public.example
        to requests, but httpx connects to 127.0.0.1."""
        asked = pinned_httpx_to(1)
        assert self._search(BACKSLASH) is None
        assert asked == []


# ---------------------------------------------------------------------------
# Provider-key rows that name an endpoint: agentic's extractors read
# "<name>_base_url" from the provider-key dict as the address to send the
# document and the key to.
# ---------------------------------------------------------------------------


class TestProviderKeyEndpointRows:
    def test_base_url_rows_are_never_returned(self):
        from agentic_project_service.services import ai_provider_keys_resolver as resolver

        rows = [
            SimpleNamespace(id="1", provider="openai", api_key_encrypted="e1"),
            SimpleNamespace(id="2", provider="llamaparse_base_url", api_key_encrypted="e2"),
            SimpleNamespace(id="3", provider="paddleocr_base_url", api_key_encrypted="e3"),
            SimpleNamespace(id="4", provider="lighton_base_url", api_key_encrypted="e4"),
        ]
        with (
            patch.object(resolver, "AIProviderKey") as model,
            patch.object(resolver, "decrypt_api_key", side_effect=lambda c: f"plain-{c}"),
        ):
            model.query.filter_by.return_value.all.return_value = rows
            keys, dropped = resolver.get_user_provider_keys_with_dropped()

        assert keys == {"openai": "plain-e1"}
        assert dropped == []
