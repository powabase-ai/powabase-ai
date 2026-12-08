"""Page classification for ``context_mode: "auto"`` knowledge bases.

``classify_source_page_visuals`` classifies the page images of one source
(``services/page_visuals.py``) and stores the flags on its image records. It
is dispatched for each source an auto knowledge base indexes, for every
indexed source of a knowledge base switched to auto, and on request
(``POST /api/knowledge-bases/<id>/page-visuals``) to backfill sources
indexed before. It never fails indexing: it runs after it, on its own, and a
page it cannot classify keeps no flag (shown as its image).

One run per source at a time: a run claims the source under
``auto_metadata.page_visuals`` (``status: "running"``); a claim older than
``CLAIM_STALE_AFTER`` is taken over (a worker that died). The flags are
written under a row lock, merged by image storage path, so a run never
overwrites a newer extraction's records.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import UTC, datetime, timedelta
from functools import partial

from sqlalchemy import text

from ..celery import celery_app
from ..db import AI_SCHEMA, db
from ..services import billing_port as billing
from ..services.llm_call import cached_byok_resolver
from ..services.page_visuals import (
    classifier_options,
    classify_pages,
    classify_with_model,
    count_page_visuals,
    merge_page_visuals,
)
from ..services.settings_registry import get_setting
from ..services.storage import get_storage

logger = logging.getLogger(__name__)

AUTO_CONTEXT_MODE = "auto"
# A running claim older than this belongs to a worker that died.
CLAIM_STALE_AFTER = timedelta(hours=2)


def _now() -> datetime:
    return datetime.now(UTC)


def claim_source(source_id: str, run_id: str) -> dict | None:
    """Claim a source for classification; its derivatives, or None when
    another live run holds it (or the source does not exist)."""
    state = {"status": "running", "run_id": run_id, "started_at": _now().isoformat()}
    row = db.session.execute(
        text(f"""
            UPDATE "{AI_SCHEMA}".sources
            SET auto_metadata = jsonb_set(
                COALESCE(auto_metadata, '{{}}'::jsonb), '{{page_visuals}}',
                CAST(:state AS jsonb))
            WHERE id = :id
              AND NOT (
                COALESCE(auto_metadata #>> '{{page_visuals,status}}', '') = 'running'
                AND (auto_metadata #>> '{{page_visuals,started_at}}')::timestamptz > :stale
              )
            RETURNING derivatives
        """),
        {"id": source_id, "state": json.dumps(state), "stale": _now() - CLAIM_STALE_AFTER},
    ).fetchone()
    db.session.commit()
    return (row[0] or {}) if row is not None else None


def store_results(source_id: str, run_id: str, results: dict, stats: dict) -> None:
    """Write the flags onto the source's current image records and release
    the claim (if this run still holds it), in one transaction."""
    row = db.session.execute(
        text(f'SELECT derivatives FROM "{AI_SCHEMA}".sources WHERE id = :id FOR UPDATE'),
        {"id": source_id},
    ).fetchone()
    if row is None:
        db.session.rollback()
        return
    merged = merge_page_visuals(row[0] or {}, results)
    state = {"status": "done", "run_id": run_id, "finished_at": _now().isoformat(), **stats}
    db.session.execute(
        text(f"""
            UPDATE "{AI_SCHEMA}".sources
            SET derivatives = CAST(:derivatives AS jsonb),
                auto_metadata = CASE
                    WHEN COALESCE(auto_metadata #>> '{{page_visuals,run_id}}', '') = :run_id
                    THEN jsonb_set(COALESCE(auto_metadata, '{{}}'::jsonb), '{{page_visuals}}',
                                   CAST(:state AS jsonb))
                    ELSE auto_metadata
                END
            WHERE id = :id
        """),
        {
            "id": source_id,
            "derivatives": json.dumps(merged),
            "state": json.dumps(state),
            "run_id": run_id,
        },
    )
    db.session.commit()


def release_claim(source_id: str, run_id: str, error: str) -> None:
    """Mark this run's claim failed (the pages stay unclassified)."""
    state = {
        "status": "failed",
        "run_id": run_id,
        "finished_at": _now().isoformat(),
        "error": error[:200],
    }
    db.session.execute(
        text(f"""
            UPDATE "{AI_SCHEMA}".sources
            SET auto_metadata = jsonb_set(auto_metadata, '{{page_visuals}}', CAST(:state AS jsonb))
            WHERE id = :id AND auto_metadata #>> '{{page_visuals,run_id}}' = :run_id
        """),
        {"id": source_id, "state": json.dumps(state), "run_id": run_id},
    )
    db.session.commit()


def _kb_retrieval_config(knowledge_base_id: str | None) -> dict:
    if not knowledge_base_id:
        return {}
    row = db.session.execute(
        text(f'SELECT retrieval_config FROM "{AI_SCHEMA}".knowledge_bases WHERE id = :id'),
        {"id": knowledge_base_id},
    ).fetchone()
    config = row[0] if row is not None else None
    return config if isinstance(config, dict) else {}


def run_classification(
    source_id: str, *, knowledge_base_id: str | None = None, force: bool = False
) -> dict:
    """Classify one source's pages now (the task's body)."""
    run_id = str(uuid.uuid4())
    derivatives = claim_source(source_id, run_id)
    if derivatives is None:
        return {"status": "skipped", "reason": "running elsewhere or no source"}
    try:
        model, effort = classifier_options(_kb_retrieval_config(knowledge_base_id))
        ask = partial(classify_with_model, model=model, reasoning_effort=effort)
        with cached_byok_resolver():
            results, stats = classify_pages(
                derivatives,
                get_storage(),
                ask,
                concurrency=get_setting("PAGE_VISUAL_CONCURRENCY"),
                force=force,
            )
        store_results(source_id, run_id, results, stats)
    except Exception as e:
        db.session.rollback()
        logger.exception("Page classification of source %s failed", source_id)
        try:
            release_claim(source_id, run_id, type(e).__name__)
        except Exception:
            db.session.rollback()
            logger.warning("Could not release the page classification claim of %s", source_id)
        return {"status": "error", "error": type(e).__name__}
    logger.info("Page classification of source %s (%s): %s", source_id, model, json.dumps(stats))
    return {"status": "success", "source_id": source_id, "model": model, **stats}


@celery_app.task(bind=True, ignore_result=True, max_retries=0)
@billing.task_context
def classify_source_page_visuals(
    self, source_id: str, knowledge_base_id: str | None = None, force: bool = False
):
    """Classify a source's page images for auto context mode. Never raises."""
    try:
        return run_classification(source_id, knowledge_base_id=knowledge_base_id, force=force)
    except Exception:
        logger.exception("Page classification task for %s failed", source_id)
        return {"status": "error"}


def _kb_sources(knowledge_base_id: str) -> list[tuple[str, dict, dict]]:
    rows = db.session.execute(
        text(f"""
            SELECT s.id, s.derivatives, s.auto_metadata
            FROM "{AI_SCHEMA}".indexed_sources i
            JOIN "{AI_SCHEMA}".sources s ON s.id = i.source_id
            WHERE i.knowledge_base_id = :kb_id AND i.index_status = 'indexed'
            ORDER BY i.created_at
        """),
        {"kb_id": knowledge_base_id},
    ).fetchall()
    return [(str(r[0]), r[1] or {}, r[2] or {}) for r in rows]


def _running(auto_metadata: dict) -> bool:
    state = (auto_metadata or {}).get("page_visuals") or {}
    if state.get("status") != "running":
        return False
    try:
        started = datetime.fromisoformat(state.get("started_at"))
    except (TypeError, ValueError):
        return False
    return started > _now() - CLAIM_STALE_AFTER


def dispatch_kb_page_visuals(knowledge_base_id: str, *, force: bool = False) -> int:
    """Queue classification for the KB's indexed sources that need it: those
    with an unclassified page image (every one with page images when
    ``force``), not running already. Returns how many were queued."""
    queued = 0
    for source_id, derivatives, auto_metadata in _kb_sources(knowledge_base_id):
        counts = count_page_visuals(derivatives)
        if not counts["pages"] or _running(auto_metadata):
            continue
        if not force and not counts["unclassified"]:
            continue
        classify_source_page_visuals.delay(
            source_id, knowledge_base_id=knowledge_base_id, force=force
        )
        queued += 1
    return queued


def kb_page_visuals_status(knowledge_base_id: str) -> dict:
    """How the pages of the KB's indexed sources are classified."""
    totals = {"sources": 0, "pages": 0, "visual": 0, "text": 0, "unclassified": 0, "running": 0}
    for _source_id, derivatives, auto_metadata in _kb_sources(knowledge_base_id):
        totals["sources"] += 1
        for key, value in count_page_visuals(derivatives).items():
            totals[key] += value
        totals["running"] += int(_running(auto_metadata))
    return totals
