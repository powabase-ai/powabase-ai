"""A storage answer that may pass does not silently degrade an index.

Indexing reads a source's text derivative and its per-page texts from
Storage. Storage can refuse a request for a moment (429 when its database
has no connection free, 502/503/504 behind a proxy). Before this:

- one refused page download made ``get_page_texts_from_derivative`` return
  None, so the source was indexed by the markdown pipeline, without page
  ranges, and marked ``indexed`` all the same;
- a refused text download made ``get_text_derivative_content`` return None,
  so the source failed with "No text derivative found for source".

Now ``SupabaseStorage.download`` retries such an answer a few times, and a
download that still fails raises ``StorageError`` out of both loaders, which
the indexing task re-queues within its attempts bound. A derivative that is
not there (404) is handled as before.
"""

import httpx
import pytest

from agentic_project_service.services import storage as storage_mod
from agentic_project_service.services.storage import StorageError, SupabaseStorage
from agentic_project_service.tasks import indexing


# --- SupabaseStorage.download -------------------------------------------------


def _response(status: int, body: bytes = b"") -> httpx.Response:
    return httpx.Response(status, content=body, request=httpx.Request("GET", "http://s/x"))


@pytest.fixture
def real_storage(monkeypatch):
    monkeypatch.delenv("STORAGE_URL", raising=False)
    return SupabaseStorage(url="http://kong:8000", service_key="k")


@pytest.fixture
def no_sleep(monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr(storage_mod.time, "sleep", slept.append)
    return slept


def _answers(monkeypatch, *answers):
    """httpx.request returns (or raises) each of *answers* in turn."""
    calls: list[str] = []
    seq = list(answers)

    def fake_request(method, url, **kwargs):
        calls.append(method)
        nxt = seq.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    monkeypatch.setattr(storage_mod.httpx, "request", fake_request)
    return calls


@pytest.mark.parametrize("status", [429, 502, 503, 504])
def test_a_passing_refusal_is_retried(real_storage, monkeypatch, no_sleep, status):
    calls = _answers(monkeypatch, _response(status), _response(200, b"page"))
    assert real_storage.download("b", "p.txt") == b"page"
    assert len(calls) == 2
    assert no_sleep == [storage_mod.DOWNLOAD_RETRY_DELAYS[0]]


def test_a_transport_error_is_retried(real_storage, monkeypatch, no_sleep):
    calls = _answers(monkeypatch, httpx.ConnectError("refused"), _response(200, b"page"))
    assert real_storage.download("b", "p.txt") == b"page"
    assert len(calls) == 2


def test_it_gives_up_after_the_last_delay(real_storage, monkeypatch, no_sleep):
    tries = len(storage_mod.DOWNLOAD_RETRY_DELAYS) + 1
    calls = _answers(monkeypatch, *[_response(429)] * tries)
    with pytest.raises(StorageError) as err:
        real_storage.download("b", "p.txt")
    assert err.value.status_code == 429
    assert len(calls) == tries
    assert no_sleep == list(storage_mod.DOWNLOAD_RETRY_DELAYS)


@pytest.mark.parametrize("status", [404, 400, 403])
def test_other_answers_are_not_retried(real_storage, monkeypatch, no_sleep, status):
    calls = _answers(monkeypatch, _response(status))
    with pytest.raises(StorageError):
        real_storage.download("b", "p.txt")
    assert len(calls) == 1
    assert no_sleep == []


def test_the_delays_grow_and_stay_bounded():
    delays = storage_mod.DOWNLOAD_RETRY_DELAYS
    assert list(delays) == sorted(delays)
    assert sum(delays) <= 30


# --- the indexing loaders -----------------------------------------------------


class _FakeStorage:
    """download(bucket, path) / download_from_path(path) from a dict; a value
    that is an exception is raised."""

    def __init__(self, objects: dict):
        self.objects = objects

    def download(self, bucket, path):
        value = self.objects[f"{bucket}/{path}"]
        if isinstance(value, Exception):
            raise value
        return value

    def download_from_path(self, storage_path):
        bucket, path = storage_path.split("/", 1)
        return self.download(bucket, path)


def _source(pages: int, *, markdown: bool = True) -> dict:
    derivatives = {
        "page_text": [
            {"page": p, "storage_path": f"d/s/page_{p}.txt"} for p in range(1, pages + 1)
        ]
    }
    if markdown:
        derivatives["markdown"] = [{"storage_path": "d/s/full.md"}]
    return {"derivatives": derivatives}


def _pages(pages: int, **override) -> dict:
    objects = {f"d/s/page_{p}.txt": f"text {p}".encode() for p in range(1, pages + 1)}
    objects.update(override)
    return objects


def test_page_texts_load_in_page_order():
    store = _FakeStorage(_pages(3))
    assert indexing.get_page_texts_from_derivative(_source(3), storage=store) == [
        "text 1",
        "text 2",
        "text 3",
    ]


@pytest.mark.parametrize("status", [429, 503, None])
def test_a_refused_page_raises_instead_of_dropping_the_page_ranges(status):
    store = _FakeStorage(_pages(5, **{"d/s/page_4.txt": StorageError("busy", status)}))
    with pytest.raises(StorageError):
        indexing.get_page_texts_from_derivative(_source(5), storage=store)


def test_a_missing_page_still_means_no_page_texts():
    store = _FakeStorage(_pages(5, **{"d/s/page_4.txt": StorageError("gone", 404)}))
    assert indexing.get_page_texts_from_derivative(_source(5), storage=store) is None


@pytest.mark.parametrize("status", [429, 503, None])
def test_a_refused_text_derivative_raises_instead_of_reading_as_absent(status):
    store = _FakeStorage({"d/s/full.md": StorageError("busy", status)})
    with pytest.raises(StorageError):
        indexing.get_text_derivative_content(store, _source(0))


def test_a_missing_text_derivative_still_reads_as_absent():
    store = _FakeStorage({"d/s/full.md": StorageError("gone", 404)})
    assert indexing.get_text_derivative_content(store, _source(0)) is None


def test_the_text_derivative_loads():
    store = _FakeStorage({"d/s/full.md": b"# Title\nbody"})
    assert indexing.get_text_derivative_content(store, _source(0)) == "# Title\nbody"
