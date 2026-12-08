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
            return (LONG_TEXT if path.endswith("page_1.txt") else "").encode()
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
        ] == [(1, False, "text", "model"), (2, True, "little_text", "rule")]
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

    def test_records_replaced_meanwhile_keep_no_stale_flag(self, client, classify, monkeypatch):
        sid = _add_source()
        real = task_mod.classify_pages

        def classify_then_reextract(*args, **kwargs):
            out = real(*args, **kwargs)
            # A re-extraction replaces the records while the pages are classified.
            db.session.execute(
                text('UPDATE "ai".sources SET derivatives = CAST(:d AS jsonb) WHERE id = :id'),
                {
                    "id": sid,
                    "d": json.dumps(
                        {"image": [{"page": 1, "format": "png", "storage_path": "b/new/p1.png"}]}
                    ),
                },
            )
            db.session.commit()
            return out

        monkeypatch.setattr(task_mod, "classify_pages", classify_then_reextract)

        assert task_mod.run_classification(sid)["status"] == "success"

        derivatives, _ = _source(sid)
        assert derivatives == {
            "image": [{"page": 1, "format": "png", "storage_path": "b/new/p1.png"}]
        }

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
        }


class TestRoutes:
    def test_get_reports_the_status(self, client, mock_auth, auth_headers):
        kb = _add_kb()
        _attach(kb, _add_source())

        resp = client.get(f"/api/knowledge-bases/{kb}/page-visuals", headers=auth_headers)

        assert resp.status_code == 200
        assert resp.get_json() == {
            "knowledge_base_id": kb,
            "sources": 1,
            "pages": 2,
            "visual": 0,
            "text": 0,
            "unclassified": 2,
            "running": 0,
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
