"""Database-backed tests for page classification (``context_mode: "auto"``).

The unit tests (tests/unit/test_page_visuals.py) cover the rule, the model
call and the merge. These cover the SQL around them: the per-source claim,
writing the flags onto the current image records, the per-KB status and
backfill, the routes, and the PATCH that switches a KB to auto.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import text

from agentic_project_service.db import db
from agentic_project_service.services import page_visuals as pv
from agentic_project_service.tasks import page_visuals as task_mod

LONG_TEXT = "The parties agree on the following terms and conditions. " * 10
PICTURE = '![img-0.jpeg]\n**{"image_type": "image", "description": "A photograph."}**'


@pytest.fixture(autouse=True)
def _app_context(app):
    with app.app_context():
        yield


def _images(sid, pages, **extra):
    return [
        {
            "page": p,
            "format": "png",
            "storage_path": f"b/{sid}/derivatives/image/image_page{p}.png",
            **extra,
        }
        for p in pages
    ]


def _page_texts(sid, pages):
    return [
        {
            "page": p,
            "format": "plain",
            "storage_path": f"b/{sid}/derivatives/page_text/page_{p}.txt",
        }
        for p in pages
    ]


def _add_source(derivatives=None, auto_metadata=None):
    sid = str(uuid.uuid4())
    db.session.execute(
        text("""
            INSERT INTO "ai".sources (id, name, file_type, storage_path, extraction_status,
                                      derivatives, auto_metadata)
            VALUES (:id, 'file.pdf', 'application/pdf', :path, 'completed',
                    CAST(:d AS jsonb), CAST(:a AS jsonb))
        """),
        {
            "id": sid,
            "path": f"b/{sid}/original/file.pdf",
            "d": json.dumps(
                derivatives
                if derivatives is not None
                else {"image": _images(sid, [1, 2]), "page_text": _page_texts(sid, [1, 2])}
            ),
            "a": json.dumps(auto_metadata or {}),
        },
    )
    db.session.commit()
    return sid


def _add_kb(retrieval_config=None):
    kb = str(uuid.uuid4())
    db.session.execute(
        text("""
            INSERT INTO "ai".knowledge_bases (id, name, indexing_config, retrieval_config)
            VALUES (:id, :name, CAST(:i AS jsonb), CAST(:r AS jsonb))
        """),
        {
            "id": kb,
            "name": f"kb-{kb[:8]}",
            "i": json.dumps({"strategy": "chunk_embed"}),
            "r": json.dumps(retrieval_config or {"method": "vector_search"}),
        },
    )
    db.session.commit()
    return kb


def _attach(kb, sid, status="indexed"):
    db.session.execute(
        text("""
            INSERT INTO "ai".indexed_sources (knowledge_base_id, source_id, index_status)
            VALUES (:kb, :sid, :st)
        """),
        {"kb": kb, "sid": sid, "st": status},
    )
    db.session.commit()


def _source(sid):
    return db.session.execute(
        text('SELECT derivatives, auto_metadata FROM "ai".sources WHERE id = :id'), {"id": sid}
    ).one()


class FakeStorage:
    def download_from_path(self, path):
        if "/page_text/" in path:
            return (LONG_TEXT if path.endswith("page_1.txt") else PICTURE).encode()
        return b"png:" + path.encode()


@pytest.fixture
def classify(monkeypatch):
    """Run classification with a fake storage and a fake model."""
    asked: list[dict] = []

    def ask(image, fmt, page_text, *, model, reasoning_effort):
        asked.append({"model": model, "effort": reasoning_effort})
        return pv.PageVisual(False, "text", "model")

    monkeypatch.setattr(task_mod, "get_storage", lambda: FakeStorage())
    monkeypatch.setattr(task_mod, "classify_with_model", ask)
    return asked


class TestRunClassification:
    def test_flags_are_stored_on_the_image_records(self, client, classify):
        sid = _add_source()

        result = task_mod.run_classification(sid)

        derivatives, auto_metadata = _source(sid)
        assert [
            (r["page"], r["visual"], r["visual_category"], r["visual_by"])
            for r in derivatives["image"]
        ] == [(1, False, "text", "model"), (2, True, "picture", "rule")]
        assert derivatives["page_text"] == _page_texts(sid, [1, 2])
        assert auto_metadata["page_visuals"]["status"] == "done"
        assert auto_metadata["page_visuals"]["by_rule"] == 1
        assert result["status"] == "success" and result["by_model"] == 1
        assert len(classify) == 1

    def test_the_kb_config_chooses_the_model(self, client, classify):
        sid = _add_source()
        kb = _add_kb(
            {
                "context_mode": "auto",
                "page_visuals": {"model": "kb-model", "reasoning_effort": "none"},
            }
        )

        task_mod.run_classification(sid, knowledge_base_id=kb)

        assert classify == [{"model": "kb-model", "effort": "none"}]

    def test_a_source_claimed_by_a_live_run_is_skipped(self, client, classify):
        live = {
            "page_visuals": {
                "status": "running",
                "run_id": "other",
                "started_at": datetime.now(UTC).isoformat(),
            }
        }
        sid = _add_source(auto_metadata=live)

        assert task_mod.run_classification(sid)["status"] == "skipped"
        assert classify == []

    def test_a_stale_claim_is_taken_over(self, client, classify):
        old = (datetime.now(UTC) - timedelta(hours=3)).isoformat()
        sid = _add_source(
            auto_metadata={
                "page_visuals": {"status": "running", "run_id": "dead", "started_at": old}
            }
        )

        assert task_mod.run_classification(sid)["status"] == "success"

    def test_a_reextraction_during_the_run_drops_its_results(self, client, classify, monkeypatch):
        """A re-extraction writes the same image paths again, so the paths
        cannot tell the records apart: the claim records the extraction it
        read, extraction clears the claim, and the stale run stores nothing."""
        from agentic_project_service.tasks.extraction import update_source_extraction_result

        sid = _add_source(auto_metadata={"extracted_at": "2026-01-01T00:00:00"})
        new_derivatives = {"image": _images(sid, [1, 2]), "page_text": _page_texts(sid, [1, 2])}
        real = task_mod.classify_pages

        def reextract_then_classify(*args, **kwargs):
            update_source_extraction_result(
                sid, new_derivatives, {"extracted_at": "2026-02-02T00:00:00"}
            )
            return real(*args, **kwargs)

        monkeypatch.setattr(task_mod, "classify_pages", reextract_then_classify)

        assert task_mod.run_classification(sid)["status"] == "stale"

        derivatives, auto_metadata = _source(sid)
        assert derivatives == new_derivatives  # no flag from the old text
        assert "page_visuals" not in auto_metadata

        # The new extraction is classified by the next run.
        monkeypatch.setattr(task_mod, "classify_pages", real)
        assert task_mod.run_classification(sid)["status"] == "success"
        assert all("visual" in r for r in _source(sid)[0]["image"])

    def test_a_claim_from_another_extraction_is_taken_over(self, client, classify):
        live = {
            "extracted_at": "2026-02-02T00:00:00",
            "page_visuals": {
                "status": "running",
                "run_id": "old",
                "extracted_at": "2026-01-01T00:00:00",
                "heartbeat_at": datetime.now(UTC).isoformat(),
            },
        }
        sid = _add_source(auto_metadata=live)

        assert task_mod.run_classification(sid)["status"] == "success"

    @pytest.mark.parametrize(
        "config",
        [
            {"context_mode": "auto"},
            # With both set, no project setting is read before the commit: the
            # settings cache is cold when the run reads its concurrency.
            {
                "context_mode": "auto",
                "page_visuals": {"model": "gpt-5.4-mini", "reasoning_effort": "low"},
            },
        ],
    )
    def test_no_transaction_is_open_while_pages_are_classified(
        self, client, classify, monkeypatch, config
    ):
        sid = _add_source()
        kb = _add_kb(config)
        real = task_mod.classify_pages
        seen = []

        def check(*args, **kwargs):
            seen.append(db.session().in_transaction())
            return real(*args, **kwargs)

        monkeypatch.setattr(task_mod, "classify_pages", check)

        task_mod.run_classification(sid, knowledge_base_id=kb)

        assert seen == [False]

    def test_results_are_stored_batch_by_batch_with_a_heartbeat(
        self, client, classify, monkeypatch
    ):
        sid = _add_source()
        monkeypatch.setattr(task_mod, "BATCH_PAGES", 1)
        beats = []
        real_store = task_mod.store_batch

        def store(source_id, run_id, results):
            ok = real_store(source_id, run_id, results)
            beats.append(_source(source_id)[1]["page_visuals"]["heartbeat_at"])
            return ok

        monkeypatch.setattr(task_mod, "store_batch", store)

        task_mod.run_classification(sid)

        assert len(beats) == 2 and beats[0] <= beats[1]
        assert all("visual" in r for r in _source(sid)[0]["image"])

    def test_a_batch_with_no_result_does_not_rewrite_the_records(self, client, monkeypatch):
        sid = _add_source()
        monkeypatch.setattr(task_mod, "get_storage", lambda: FakeStorage())
        monkeypatch.setattr(task_mod, "classify_with_model", lambda *a, **k: None)
        merges = []
        real_merge = task_mod.merge_page_visuals
        monkeypatch.setattr(
            task_mod, "merge_page_visuals", lambda d, r: merges.append(len(r)) or real_merge(d, r)
        )
        monkeypatch.setattr(task_mod, "BATCH_PAGES", 1)

        task_mod.run_classification(sid)

        # Page 1 (asked) fails; page 2 (a picture) is classified by rule.
        assert merges == [1]

    def test_consecutive_failures_stop_the_run_and_are_reported(self, client, monkeypatch):
        kb = _add_kb({"context_mode": "auto"})
        n = 8
        sid = _add_source(
            {"image": _images("s", range(1, n + 1)), "page_text": _page_texts("s", range(1, n + 1))}
        )
        _attach(kb, sid)

        class TextStorage(FakeStorage):
            def download_from_path(self, path):
                return LONG_TEXT.encode() if "/page_text/" in path else b"png"

        calls = []
        monkeypatch.setattr(task_mod, "get_storage", lambda: TextStorage())
        monkeypatch.setattr(
            task_mod, "classify_with_model", lambda *a, **k: calls.append(1) and None
        )
        monkeypatch.setattr(task_mod, "BATCH_PAGES", 2)

        result = task_mod.run_classification(sid, knowledge_base_id=kb)

        assert result["aborted"] is True and len(calls) <= pv.MAX_CONSECUTIVE_FAILURES + 1
        status = task_mod.kb_page_visuals_status(kb)
        assert status["failed_sources"] == 1
        assert status["unclassified"] == n
        assert f"{pv.MAX_CONSECUTIVE_FAILURES} pages in a row" in status["last_error"]

    def test_the_abort_message_counts_the_streak_not_every_failure(self, client, monkeypatch):
        n = 8
        sid = _add_source(
            {"image": _images("s", range(1, n + 1)), "page_text": _page_texts("s", range(1, n + 1))}
        )

        class Storage(FakeStorage):
            def download_from_path(self, path):
                if "/page_text/" in path:
                    # Page 2 is a picture page (classified by rule): it breaks
                    # the first failure's streak.
                    return (PICTURE if path.endswith("page_2.txt") else LONG_TEXT).encode()
                return b"png"

        monkeypatch.setattr(task_mod, "get_storage", lambda: Storage())
        monkeypatch.setattr(task_mod, "classify_with_model", lambda *a, **k: None)
        monkeypatch.setattr(task_mod, "BATCH_PAGES", 1)

        result = task_mod.run_classification(sid)

        assert result["aborted"] is True and result["failed"] == 6
        error = _source(sid)[1]["page_visuals"]["error"]
        assert error == f"the classifier failed {pv.MAX_CONSECUTIVE_FAILURES} pages in a row"

    def test_a_claim_without_an_extraction_time_still_blocks_a_second_run(self, client, classify):
        """A source with no extracted_at: the claim's JSON null and the
        source's missing key are the same extraction."""
        live = {
            "page_visuals": {
                "status": "running",
                "run_id": "other",
                "extracted_at": None,
                "heartbeat_at": datetime.now(UTC).isoformat(),
            }
        }
        sid = _add_source(auto_metadata=live)

        assert task_mod.run_classification(sid)["status"] == "skipped"

    def test_a_slow_batch_keeps_its_claim_alive(self, client, monkeypatch):
        sid = _add_source()
        beats = []
        monkeypatch.setattr(task_mod, "get_storage", lambda: FakeStorage())
        monkeypatch.setattr(task_mod, "HEARTBEAT_SECONDS", 0.05)
        real_beat = task_mod.beat_claim
        monkeypatch.setattr(task_mod, "beat_claim", lambda s, r: beats.append(1) or real_beat(s, r))

        def slow(*a, **k):
            import time

            time.sleep(0.3)
            return pv.PageVisual(False, "text", "model")

        monkeypatch.setattr(task_mod, "classify_with_model", slow)

        task_mod.run_classification(sid)

        assert beats  # heartbeats while the batch was still running

    def test_a_failure_releases_the_claim(self, client, monkeypatch):
        sid = _add_source()

        def boom():
            raise RuntimeError("storage down")

        monkeypatch.setattr(task_mod, "get_storage", boom)

        assert task_mod.run_classification(sid)["status"] == "error"
        _, auto_metadata = _source(sid)
        assert auto_metadata["page_visuals"]["status"] == "failed"
        assert "visual" not in _source(sid)[0]["image"][0]

    def test_extraction_metadata_is_kept(self, client, classify):
        sid = _add_source(auto_metadata={"extraction_method": "ocr", "page_count": 2})

        task_mod.run_classification(sid)

        _, auto_metadata = _source(sid)
        assert auto_metadata["extraction_method"] == "ocr"
        assert auto_metadata["page_count"] == 2


class TestKbBackfill:
    def test_only_indexed_sources_with_unclassified_pages_are_queued(self, client, monkeypatch):
        kb = _add_kb()
        todo = _add_source()
        done_sid = str(uuid.uuid4())
        done = _add_source({"image": _images(done_sid, [1], visual=False)})
        no_images = _add_source({"page_text": []})
        pending = _add_source()
        for sid in (todo, done, no_images):
            _attach(kb, sid)
        _attach(kb, pending, status="indexing")
        queued = []
        monkeypatch.setattr(
            task_mod.classify_source_page_visuals,
            "delay",
            lambda sid, knowledge_base_id=None, force=False: queued.append((sid, force)),
        )

        assert task_mod.dispatch_kb_page_visuals(kb) == 1
        assert queued == [(todo, False)]

        queued.clear()
        assert task_mod.dispatch_kb_page_visuals(kb, force=True) == 2
        assert sorted(queued) == sorted([(todo, True), (done, True)])

    def test_status_counts_the_kbs_pages(self, client):
        kb = _add_kb()
        a = str(uuid.uuid4())
        _attach(
            kb,
            _add_source(
                {
                    "image": [
                        *_images(a, [1], visual=True),
                        *_images(a, [2], visual=False),
                        *_images(a, [3]),
                    ]
                }
            ),
        )
        _attach(
            kb,
            _add_source(
                auto_metadata={
                    "page_visuals": {
                        "status": "running",
                        "started_at": datetime.now(UTC).isoformat(),
                    }
                }
            ),
        )

        assert task_mod.kb_page_visuals_status(kb) == {
            "sources": 2,
            "pages": 5,
            "visual": 1,
            "text": 1,
            "unclassified": 3,
            "running": 1,
            "failed_pages": 0,
            "failed_sources": 0,
            "last_error": None,
        }


class TestRoutes:
    def test_get_reports_the_status(self, client, mock_auth, auth_headers):
        kb = _add_kb(
            {
                "method": "vector_search",
                "context_mode": "auto",
                "page_visuals": {"model": "gpt-5-mini", "reasoning_effort": "low"},
            }
        )
        _attach(kb, _add_source())

        resp = client.get(f"/api/knowledge-bases/{kb}/page-visuals", headers=auth_headers)

        assert resp.status_code == 200
        assert resp.get_json() == {
            "knowledge_base_id": kb,
            "context_mode": "auto",
            "classifier": {"model": "gpt-5-mini", "reasoning_effort": "low"},
            "sources": 1,
            "pages": 2,
            "visual": 0,
            "text": 0,
            "unclassified": 2,
            "running": 0,
            "failed_pages": 0,
            "failed_sources": 0,
            "last_error": None,
        }

    def test_post_queues_the_backfill(self, client, mock_auth, auth_headers, monkeypatch):
        kb = _add_kb()
        _attach(kb, _add_source())
        calls = []
        monkeypatch.setattr(
            "agentic_project_service.routes.knowledge_bases.dispatch_kb_page_visuals",
            lambda kb_id, force=False: calls.append((kb_id, force)) or 1,
        )

        resp = client.post(
            f"/api/knowledge-bases/{kb}/page-visuals", headers=auth_headers, json={"force": True}
        )

        assert resp.status_code == 202
        assert resp.get_json()["queued_sources"] == 1
        assert calls == [(kb, True)]

    def test_post_refuses_a_bad_force(self, client, mock_auth, auth_headers):
        kb = _add_kb()
        resp = client.post(
            f"/api/knowledge-bases/{kb}/page-visuals", headers=auth_headers, json={"force": "yes"}
        )
        assert resp.status_code == 400

    @pytest.mark.parametrize("method", ["get", "post"])
    def test_an_unknown_kb_is_404(self, client, mock_auth, auth_headers, method):
        resp = getattr(client, method)(
            f"/api/knowledge-bases/{uuid.uuid4()}/page-visuals", headers=auth_headers
        )
        assert resp.status_code == 404
        assert resp.get_json() == {"error": "Knowledge base not found"}


class TestSwitchToAuto:
    def _patch(self, client, auth_headers, kb, config):
        return client.patch(
            f"/api/knowledge-bases/{kb}", headers=auth_headers, json={"retrieval_config": config}
        )

    def test_switching_to_auto_queues_the_kbs_sources(
        self, client, mock_auth, auth_headers, monkeypatch
    ):
        kb = _add_kb({"method": "vector_search", "context_mode": "image"})
        calls = []
        monkeypatch.setattr(
            "agentic_project_service.routes.knowledge_bases.dispatch_kb_page_visuals",
            lambda kb_id, force=False: calls.append(kb_id) or 0,
        )

        resp = self._patch(
            client, auth_headers, kb, {"method": "vector_search", "context_mode": "auto"}
        )
        assert resp.status_code == 200
        assert calls == [kb]

        # Already auto: an edit of another key queues nothing.
        self._patch(
            client,
            auth_headers,
            kb,
            {"method": "vector_search", "context_mode": "auto", "top_k": 7},
        )
        assert calls == [kb]

    def test_a_failed_dispatch_does_not_fail_the_patch(
        self, client, mock_auth, auth_headers, monkeypatch
    ):
        kb = _add_kb()

        def boom(kb_id, force=False):
            raise RuntimeError("broker down")

        monkeypatch.setattr(
            "agentic_project_service.routes.knowledge_bases.dispatch_kb_page_visuals", boom
        )

        resp = self._patch(
            client, auth_headers, kb, {"method": "vector_search", "context_mode": "auto"}
        )
        assert resp.status_code == 200
        assert resp.get_json()["retrieval_config"]["context_mode"] == "auto"

    def test_an_unknown_mode_is_refused(self, client, mock_auth, auth_headers):
        kb = _add_kb()
        resp = self._patch(
            client, auth_headers, kb, {"method": "vector_search", "context_mode": "smart"}
        )
        assert resp.status_code == 400
