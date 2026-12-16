"""A storage answer that may pass does not silently degrade an index.

Indexing reads a source's text derivative and its per-page texts from
Storage. Storage can refuse a request for a moment (429 when its database
has no connection free, 502/503/504 behind a proxy). Before this:

- one refused page download made ``get_page_texts_from_derivative`` return
  None, so the source was indexed by the markdown pipeline, without page
  ranges, and marked ``indexed`` all the same;
- a refused text download made ``get_text_derivative_content`` return None,
  so the source failed with "No text derivative found for source".

Now:

- ``SupabaseStorage.download`` retries such an answer, with jitter, when the
  caller passes ``retry_delays``. The indexing loaders do; interactive
  callers keep a single try.
- A download that still fails for a reason that may pass raises
  ``StorageError`` out of both loaders, and the indexing task re-queues it
  after a pause that grows with the attempts.
- A download refused for good (403, an invalid path, ...) raises
  ``DerivativeUnreadableError``, which fails the source at once with its own
  message.
- A derivative that is not there (404, also as storage-api's 400 with
  ``statusCode: "404"``) is handled as before.
"""

import logging

import httpx
import pytest

from agentic_project_service.services import storage as storage_mod
from agentic_project_service.services.storage import StorageError, SupabaseStorage
from agentic_project_service.tasks import indexing

DELAYS = storage_mod.DOWNLOAD_RETRY_DELAYS
TRIES = len(DELAYS) + 1

# --- SupabaseStorage.download -------------------------------------------------


def _response(status: int, body: bytes = b"") -> httpx.Response:
    return httpx.Response(status, content=body, request=httpx.Request("GET", "http://s/x"))


@pytest.fixture
def real_storage(monkeypatch):
    monkeypatch.delenv("STORAGE_URL", raising=False)
    return SupabaseStorage(url="http://kong:8000", service_key="k")


@pytest.fixture
def no_sleep(monkeypatch):
    """Records each sleep; the jitter draws its upper bound, so the recorded
    sleeps are the delays the caller passed."""
    slept: list[float] = []
    monkeypatch.setattr(storage_mod.time, "sleep", slept.append)
    monkeypatch.setattr(storage_mod.random, "uniform", lambda low, high: high)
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


def test_without_retry_delays_a_refusal_is_final(real_storage, monkeypatch, no_sleep):
    """Interactive callers (routes, chat context, tools) keep one try."""
    calls = _answers(monkeypatch, _response(429))
    with pytest.raises(StorageError) as err:
        real_storage.download("b", "p.txt")
    assert err.value.status_code == 429
    assert len(calls) == 1
    assert no_sleep == []


def test_without_retry_delays_a_transport_error_is_final(real_storage, monkeypatch, no_sleep):
    calls = _answers(monkeypatch, httpx.ConnectError("refused"))
    with pytest.raises(StorageError):
        real_storage.download("b", "p.txt")
    assert len(calls) == 1
    assert no_sleep == []


@pytest.mark.parametrize("status", [429, 502, 503, 504])
def test_a_passing_refusal_is_retried(real_storage, monkeypatch, no_sleep, status):
    calls = _answers(monkeypatch, _response(status), _response(200, b"page"))
    assert real_storage.download("b", "p.txt", retry_delays=DELAYS) == b"page"
    assert len(calls) == 2
    assert no_sleep == [DELAYS[0]]


def test_a_refusal_reported_in_the_body_is_retried(real_storage, monkeypatch, no_sleep):
    """storage-api can answer 400 with the real status in the body."""
    calls = _answers(
        monkeypatch, _response(400, b'{"statusCode":"429"}'), _response(200, b"page")
    )
    assert real_storage.download("b", "p.txt", retry_delays=DELAYS) == b"page"
    assert len(calls) == 2


@pytest.mark.parametrize(
    "error",
    [
        httpx.ConnectError("refused"),
        httpx.ReadTimeout("slow"),
        httpx.RemoteProtocolError("cut off"),
    ],
)
def test_a_transport_error_that_may_pass_is_retried(real_storage, monkeypatch, no_sleep, error):
    calls = _answers(monkeypatch, error, _response(200, b"page"))
    assert real_storage.download("b", "p.txt", retry_delays=DELAYS) == b"page"
    assert len(calls) == 2


@pytest.mark.parametrize(
    "error",
    [httpx.UnsupportedProtocol("ftp"), httpx.TooManyRedirects("loop")],
)
def test_a_permanent_transport_error_is_not_retried(real_storage, monkeypatch, no_sleep, error):
    calls = _answers(monkeypatch, error)
    with pytest.raises(StorageError):
        real_storage.download("b", "p.txt", retry_delays=DELAYS)
    assert len(calls) == 1
    assert no_sleep == []


def test_it_gives_up_after_the_last_delay(real_storage, monkeypatch, no_sleep):
    calls = _answers(monkeypatch, *[_response(429)] * TRIES)
    with pytest.raises(StorageError) as err:
        real_storage.download("b", "p.txt", retry_delays=DELAYS)
    assert err.value.status_code == 429
    assert "b/p.txt" in str(err.value)
    assert len(calls) == TRIES
    assert no_sleep == list(DELAYS)


def test_it_gives_up_after_transport_errors(real_storage, monkeypatch, no_sleep):
    calls = _answers(monkeypatch, *[httpx.ConnectError("refused")] * TRIES)
    with pytest.raises(StorageError) as err:
        real_storage.download("b", "p.txt", retry_delays=DELAYS)
    assert err.value.status_code is None
    assert isinstance(err.value.__cause__, httpx.ConnectError)
    assert "b/p.txt" in str(err.value)
    assert len(calls) == TRIES
    assert no_sleep == list(DELAYS)


@pytest.mark.parametrize("status", [404, 400, 403, 500])
def test_other_answers_are_not_retried(real_storage, monkeypatch, no_sleep, status):
    calls = _answers(monkeypatch, _response(status))
    with pytest.raises(StorageError) as err:
        real_storage.download("b", "p.txt", retry_delays=DELAYS)
    assert "b/p.txt" in str(err.value)
    assert len(calls) == 1
    assert no_sleep == []


def test_the_pauses_are_jittered(real_storage, monkeypatch):
    """Downloads refused together must not all come back together."""
    drawn: list[tuple[float, float]] = []

    def uniform(low, high):
        drawn.append((low, high))
        return high / 2

    slept: list[float] = []
    monkeypatch.setattr(storage_mod.random, "uniform", uniform)
    monkeypatch.setattr(storage_mod.time, "sleep", slept.append)
    _answers(monkeypatch, *[_response(503)] * TRIES)
    with pytest.raises(StorageError):
        real_storage.download("b", "p.txt", retry_delays=DELAYS)
    assert drawn == [(0, d) for d in DELAYS]
    assert slept == [d / 2 for d in DELAYS]


def test_each_retry_logs_a_warning_naming_the_file_and_attempt(
    real_storage, monkeypatch, no_sleep, caplog
):
    _answers(monkeypatch, httpx.ConnectError("refused"), _response(200, b"page"))
    with caplog.at_level(logging.WARNING, logger=storage_mod.logger.name):
        real_storage.download("b", "p.txt", retry_delays=DELAYS)
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "b/p.txt" in warnings[0].getMessage()
    assert f"attempt 1/{TRIES}" in warnings[0].getMessage()
    # A blip that passes is not an error.
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_giving_up_logs_an_error_naming_the_file(real_storage, monkeypatch, no_sleep, caplog):
    _answers(monkeypatch, *[_response(429)] * TRIES)
    with caplog.at_level(logging.WARNING, logger=storage_mod.logger.name):
        with pytest.raises(StorageError):
            real_storage.download("b", "p.txt", retry_delays=DELAYS)
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert "b/p.txt" in errors[0].getMessage()
    assert str(TRIES) in errors[0].getMessage()


def test_download_from_path_passes_the_retry_delays(real_storage, monkeypatch, no_sleep):
    calls = _answers(monkeypatch, _response(503), _response(200, b"md"))
    assert real_storage.download_from_path("b/full.md", retry_delays=DELAYS) == b"md"
    assert len(calls) == 2


def test_the_delays_grow_and_stay_bounded():
    assert list(DELAYS) == sorted(DELAYS)
    assert sum(DELAYS) <= 30


# --- the indexing loaders -----------------------------------------------------


class _FakeStorage:
    """download(bucket, path) / download_from_path(path) from a dict; a value
    that is an exception is raised. Records the retry_delays each call got."""

    def __init__(self, objects: dict):
        self.objects = objects
        self.asked: list[tuple[str, tuple]] = []

    def download(self, bucket, path, *, retry_delays=()):
        key = f"{bucket}/{path}"
        self.asked.append((key, tuple(retry_delays)))
        value = self.objects[key]
        if isinstance(value, Exception):
            raise value
        return value

    def download_from_path(self, storage_path, *, retry_delays=()):
        bucket, path = storage_path.split("/", 1)
        return self.download(bucket, path, retry_delays=retry_delays)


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


def _no_answer(cause: Exception | None = None) -> StorageError:
    """A StorageError with no status, caused by *cause* (a transport error)
    or by nothing (a request never sent, such as an invalid path)."""
    err = StorageError("no answer")
    err.__cause__ = cause
    return err


# Storage may serve these later: the loaders raise StorageError (re-queue).
TEMPORARY = {
    "429": lambda: StorageError("busy", 429),
    "503": lambda: StorageError("busy", 503),
    "400 saying 429": lambda: StorageError("busy", 400, reported_status=429),
    "no answer": lambda: _no_answer(httpx.ConnectError("refused")),
}
# Storage will not serve these: the loaders fail the source at once.
PERMANENT = {
    "403": lambda: StorageError("denied", 403),
    "400 InvalidKey": lambda: StorageError("bad key", 400),
    "500": lambda: StorageError("broken", 500),
    "invalid path": lambda: _no_answer(None),
    "unsupported protocol": lambda: _no_answer(httpx.UnsupportedProtocol("ftp")),
}
# Not there: as before, no page texts / no text derivative.
MISSING = {
    "404": lambda: StorageError("gone", 404),
    "400 saying 404": lambda: StorageError("gone", 400, reported_status=404),
}


def test_page_texts_load_in_page_order_with_retries():
    store = _FakeStorage(_pages(3))
    assert indexing.get_page_texts_from_derivative(_source(3), storage=store) == [
        "text 1",
        "text 2",
        "text 3",
    ]
    assert {delays for _, delays in store.asked} == {DELAYS}


@pytest.mark.parametrize("make", TEMPORARY.values(), ids=TEMPORARY.keys())
def test_a_refused_page_raises_instead_of_dropping_the_page_ranges(make):
    store = _FakeStorage(_pages(5, **{"d/s/page_4.txt": make()}))
    with pytest.raises(StorageError):
        indexing.get_page_texts_from_derivative(_source(5), storage=store)


@pytest.mark.parametrize("make", PERMANENT.values(), ids=PERMANENT.keys())
def test_a_page_refused_for_good_fails_the_source(make):
    store = _FakeStorage(_pages(5, **{"d/s/page_4.txt": make()}))
    with pytest.raises(indexing.DerivativeUnreadableError):
        indexing.get_page_texts_from_derivative(_source(5), storage=store)


@pytest.mark.parametrize("make", MISSING.values(), ids=MISSING.keys())
def test_a_missing_page_still_means_no_page_texts(make):
    store = _FakeStorage(_pages(5, **{"d/s/page_4.txt": make()}))
    assert indexing.get_page_texts_from_derivative(_source(5), storage=store) is None


@pytest.mark.parametrize(
    "page_2, page_4, outcome",
    [
        ("missing", "temporary", None),
        ("temporary", "missing", None),
        ("permanent", "temporary", "unreadable"),
        ("temporary", "permanent", "unreadable"),
        ("missing", "permanent", "unreadable"),
        ("permanent", "missing", "unreadable"),
    ],
)
def test_the_outcome_does_not_depend_on_page_order(page_2, page_4, outcome):
    """Refused for good beats missing, which beats refused for now: a page
    that will never load decides the outcome, and a missing page gives a
    page-less index whatever the other pages answer."""
    kinds = {
        "temporary": TEMPORARY["429"],
        "permanent": PERMANENT["403"],
        "missing": MISSING["404"],
    }
    store = _FakeStorage(
        _pages(5, **{"d/s/page_2.txt": kinds[page_2](), "d/s/page_4.txt": kinds[page_4]()})
    )
    if outcome is None:
        assert indexing.get_page_texts_from_derivative(_source(5), storage=store) is None
    else:
        with pytest.raises(indexing.DerivativeUnreadableError):
            indexing.get_page_texts_from_derivative(_source(5), storage=store)


def test_the_text_derivative_loads_with_retries():
    store = _FakeStorage({"d/s/full.md": b"# Title\nbody"})
    assert indexing.get_text_derivative_content(store, _source(0)) == "# Title\nbody"
    assert store.asked == [("d/s/full.md", DELAYS)]


@pytest.mark.parametrize("make", TEMPORARY.values(), ids=TEMPORARY.keys())
def test_a_refused_text_derivative_raises_instead_of_reading_as_absent(make):
    store = _FakeStorage({"d/s/full.md": make()})
    with pytest.raises(StorageError):
        indexing.get_text_derivative_content(store, _source(0))


@pytest.mark.parametrize("make", PERMANENT.values(), ids=PERMANENT.keys())
def test_a_text_derivative_refused_for_good_fails_the_source(make):
    store = _FakeStorage({"d/s/full.md": make()})
    with pytest.raises(indexing.DerivativeUnreadableError):
        indexing.get_text_derivative_content(store, _source(0))


@pytest.mark.parametrize("make", MISSING.values(), ids=MISSING.keys())
def test_a_missing_text_derivative_still_reads_as_absent(make):
    store = _FakeStorage({"d/s/full.md": make()})
    assert indexing.get_text_derivative_content(store, _source(0)) is None


# --- index_source, with the real loaders -------------------------------------


@pytest.fixture
def run_index(monkeypatch, mock_db_session, recording_billing):
    """Run index_source with the real loaders over a _FakeStorage, recording
    whether it re-queued, failed or marked the source indexed."""
    from tests.unit.test_tasks_billing import _stub_index_source

    real_text = indexing.get_text_derivative_content
    real_pages = indexing.get_page_texts_from_derivative
    outcome: dict = {"requeued": [], "failed": [], "indexed": []}

    def run(strategy: str, store: _FakeStorage, source: dict):
        _stub_index_source(
            monkeypatch,
            indexing,
            mock_db_session,
            strategy=strategy,
            stats={"total_tokens": 1000, "artifact_count": 1},
        )
        monkeypatch.setattr(indexing, "get_text_derivative_content", real_text)
        monkeypatch.setattr(indexing, "get_page_texts_from_derivative", real_pages)
        monkeypatch.setattr(indexing, "get_storage", lambda: store)
        monkeypatch.setattr(
            indexing,
            "get_source",
            lambda _s: {
                "id": "src-1",
                "name": "x.pdf",
                "file_type": "application/pdf",
                "storage_path": "sources/x.pdf",
                "extraction_status": "extracted",
                "metadata": {},
                "auto_metadata": {},
                **source,
            },
        )
        monkeypatch.setattr(
            indexing, "_handle_storage_error", lambda **kw: outcome["requeued"].append(kw)
        )
        monkeypatch.setattr(
            indexing,
            "_fenced_mark_failed",
            lambda _id, _task, message: outcome["failed"].append(message) or 1,
        )
        monkeypatch.setattr(
            indexing,
            "_fenced_mark_indexed",
            lambda _id, _task, stats: outcome["indexed"].append(stats) or 1,
        )
        indexing.index_source.run("kb-1", "src-1", indexed_source_id=None)
        return outcome

    return run


def test_a_refused_page_requeues_the_source_after_a_pause(run_index):
    store = _FakeStorage(
        {"d/s/full.md": b"body", **_pages(5, **{"d/s/page_4.txt": StorageError("busy", 429)})}
    )
    outcome = run_index("chunk_embed", store, _source(5))
    assert len(outcome["requeued"]) == 1
    requeue = outcome["requeued"][0]
    assert requeue["countdown_per_attempt"] == indexing.STORAGE_REQUEUE_COUNTDOWN_S
    assert "429" in requeue["cause"]
    assert outcome["failed"] == []
    assert outcome["indexed"] == []


def test_a_text_derivative_refused_for_good_fails_the_source_at_once(run_index):
    store = _FakeStorage({"d/s/full.md": StorageError("denied", 403), **_pages(2)})
    outcome = run_index("chunk_embed", store, _source(2))
    assert outcome["requeued"] == []
    assert len(outcome["failed"]) == 1
    assert "403" in outcome["failed"][0]
    assert "d/s/full.md" in outcome["failed"][0]
    assert outcome["indexed"] == []


@pytest.mark.parametrize("strategy", ["full_document", "doc2json"])
def test_strategies_without_page_ranges_do_not_load_page_texts(run_index, strategy):
    store = _FakeStorage(
        {"d/s/full.md": b"body", **_pages(3, **{"d/s/page_2.txt": StorageError("busy", 429)})}
    )
    outcome = run_index(strategy, store, _source(3))
    assert [key for key, _ in store.asked] == ["d/s/full.md"]
    assert outcome["requeued"] == []


@pytest.mark.parametrize("strategy", ["chunk_embed", "page_index", "graph_index"])
def test_strategies_with_page_ranges_load_page_texts(run_index, strategy):
    store = _FakeStorage({"d/s/full.md": b"body", **_pages(3)})
    run_index(strategy, store, _source(3))
    assert {key for key, _ in store.asked} >= {f"d/s/page_{p}.txt" for p in (1, 2, 3)}


# --- _handle_storage_error ----------------------------------------------------


@pytest.mark.parametrize("attempts", [1, 2])
def test_the_requeue_pause_grows_with_the_attempts(monkeypatch, mock_db_session, attempts):
    from types import SimpleNamespace

    mock_db_session.execute.return_value.fetchone.return_value = SimpleNamespace(
        attempts=attempts
    )
    mock_db_session.execute.return_value.rowcount = 1
    queued: list[dict] = []
    monkeypatch.setattr(indexing.index_source, "apply_async", lambda **kw: queued.append(kw))
    monkeypatch.setattr(
        indexing.index_source, "delay", lambda *a, **kw: pytest.fail("re-queued without a pause")
    )
    indexing._handle_storage_error(
        knowledge_base_id="kb-1",
        source_id="src-1",
        indexed_source_id="ix-1",
        task_id="t-1",
        provider_keys=None,
        countdown_per_attempt=60,
    )
    assert len(queued) == 1
    assert queued[0]["countdown"] == 60 * attempts
