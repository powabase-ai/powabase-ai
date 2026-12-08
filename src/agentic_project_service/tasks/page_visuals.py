"""Page classification for ``context_mode: "auto"`` knowledge bases.

``classify_source_page_visuals`` classifies the page images of one source
(``services/page_visuals.py``) and stores the flags on its image records. It
is dispatched for each source an auto knowledge base indexes, for every
indexed source of a knowledge base switched to auto, and on request
(``POST /api/knowledge-bases/<id>/page-visuals``) to backfill sources
indexed before. It never fails indexing: it runs after it, on its own, and a
page it cannot classify keeps no flag (shown as its image).

One run per source at a time: a run claims the source under
``auto_metadata.page_visuals`` (``status: "running"``), recording the
extraction it read (``auto_metadata.extracted_at``). Results are stored
``BATCH_PAGES`` pages at a time, each store under a row lock and only while
the run still holds the claim for the same extraction; every store is also
the claim's heartbeat. A claim whose heartbeat is older than
``CLAIM_STALE_AFTER`` (a worker that died), or that was taken for another
extraction, is taken over. A re-extraction drops the claim
(``tasks/extraction.py``), so a run still classifying the old pages stores
nothing more: page image paths are reused across extractions, so the paths
alone cannot tell old records from new ones.

No transaction is held while pages are classified: a run can take long.

The task runs on the default queue, like indexing and enrichment (the
service has no separate queues). A source indexed into an auto knowledge
base queues one task behind its own indexing. A backfill (``POST
.../page-visuals``) or a switch to auto queues one task for every source of
the knowledge base at once, ahead of uploads that come after it; each task
holds a worker for one source's pages, and a provider that keeps failing
stops a source's run after a few pages (``MAX_CONSECUTIVE_FAILURES``).

A source shared by several auto knowledge bases is classified once, with the
classifier of the knowledge base that queued it first. A source that was
being indexed when its knowledge base switched to auto is classified by the
next backfill (``POST .../page-visuals``).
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
# Pages classified between two stores.
BATCH_PAGES = 25
# The claim's heartbeat while a batch runs, well inside CLAIM_STALE_AFTER: a
# batch of slow pages (concurrency 1, a slow provider) can outlast the window.
HEARTBEAT_SECONDS = 60.0
# A running claim whose heartbeat is older than this belongs to a worker that
# died. Well above one batch: MAX_CONSECUTIVE_FAILURES bounds a batch against
# a hanging provider.
CLAIM_STALE_AFTER = timedelta(minutes=30)


def _now() -> datetime:
    return datetime.now(UTC)


def claim_source(source_id: str, run_id: str) -> dict | None:
    """Claim a source for classification; its derivatives, or None when
    another live run holds it for the current extraction (or the source does
    not exist)."""
    now = _now().isoformat()
    state = {"status": "running", "run_id": run_id, "started_at": now, "heartbeat_at": now}
    row = db.session.execute(
        text(f"""
            UPDATE "{AI_SCHEMA}".sources
            SET auto_metadata = jsonb_set(
                COALESCE(auto_metadata, '{{}}'::jsonb), '{{page_visuals}}',
                CAST(:state AS jsonb)
                || jsonb_build_object('extracted_at', auto_metadata -> 'extracted_at'))
            WHERE id = :id
              AND NOT (
                COALESCE(auto_metadata #>> '{{page_visuals,status}}', '') = 'running'
                AND COALESCE(auto_metadata #>> '{{page_visuals,heartbeat_at}}',
                             auto_metadata #>> '{{page_visuals,started_at}}')::timestamptz
                    > :stale
                -- A source without extracted_at: the claim holds JSON null.
                AND COALESCE(auto_metadata #> '{{page_visuals,extracted_at}}', 'null'::jsonb)
                    = COALESCE(auto_metadata -> 'extracted_at', 'null'::jsonb)
              )
            RETURNING derivatives
        """),
        {"id": source_id, "state": json.dumps(state), "stale": _now() - CLAIM_STALE_AFTER},
    ).fetchone()
    db.session.commit()
    return (row[0] or {}) if row is not None else None


def _locked_if_ours(source_id: str, run_id: str) -> tuple[dict, dict] | None:
    """The source's derivatives and auto_metadata, row-locked, while this run
    still holds the claim for the source's current extraction; else None
    (and nothing locked)."""
    row = db.session.execute(
        text(
            f'SELECT derivatives, auto_metadata FROM "{AI_SCHEMA}".sources '
            "WHERE id = :id FOR UPDATE"
        ),
        {"id": source_id},
    ).fetchone()
    if row is None:
        db.session.rollback()
        return None
    derivatives, auto_metadata = row[0] or {}, row[1] or {}
    claim = auto_metadata.get("page_visuals") or {}
    if claim.get("run_id") != run_id or claim.get("extracted_at") != auto_metadata.get(
        "extracted_at"
    ):
        db.session.rollback()
        return None
    return derivatives, auto_metadata


def store_batch(source_id: str, run_id: str, results: dict) -> bool:
    """Write a batch's flags onto the source's image records and beat the
    claim's heartbeat, in one transaction. False (nothing written) when the
    run no longer holds the claim for the source's current extraction."""
    held = _locked_if_ours(source_id, run_id)
    if held is None:
        logger.info("Page classification of source %s is stale; its results are dropped", source_id)
        return False
    derivatives, _ = held
    params = {"id": source_id, "now": json.dumps(_now().isoformat())}
    set_derivatives = ""
    if results:
        set_derivatives = "derivatives = CAST(:derivatives AS jsonb),"
        params["derivatives"] = json.dumps(merge_page_visuals(derivatives, results))
    db.session.execute(
        text(f"""
            UPDATE "{AI_SCHEMA}".sources
            SET {set_derivatives}
                auto_metadata = jsonb_set(auto_metadata, '{{page_visuals,heartbeat_at}}',
                                          CAST(:now AS jsonb))
            WHERE id = :id
        """),
        params,
    )
    db.session.commit()
    return True


def beat_claim(source_id: str, run_id: str) -> bool:
    """Refresh the claim's heartbeat while a batch runs; False when the run
    no longer holds it (the batch's store will then drop its results)."""
    if _locked_if_ours(source_id, run_id) is None:
        return False
    db.session.execute(
        text(f"""
            UPDATE "{AI_SCHEMA}".sources
            SET auto_metadata = jsonb_set(auto_metadata, '{{page_visuals,heartbeat_at}}',
                                          CAST(:now AS jsonb))
            WHERE id = :id
        """),
        {"id": source_id, "now": json.dumps(_now().isoformat())},
    )
    db.session.commit()
    return True


def finish_claim(source_id: str, run_id: str, state: dict) -> None:
    """Record how the run ended (if it still holds the claim)."""
    held = _locked_if_ours(source_id, run_id)
    if held is None:
        return
    _, auto_metadata = held
    claim = auto_metadata.get("page_visuals") or {}
    final = {
        **state,
        "run_id": run_id,
        "extracted_at": claim.get("extracted_at"),
        "finished_at": _now().isoformat(),
    }
    db.session.execute(
        text(f"""
            UPDATE "{AI_SCHEMA}".sources
            SET auto_metadata = jsonb_set(auto_metadata, '{{page_visuals}}', CAST(:state AS jsonb))
            WHERE id = :id
        """),
        {"id": source_id, "state": json.dumps(final)},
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
        # Read before the commit below: a settings read opens a transaction.
        concurrency = get_setting("PAGE_VISUAL_CONCURRENCY")
        with cached_byok_resolver():
            # Nothing stays open while pages are classified (minutes or more):
            # the reads above began a transaction; end it and hand the
            # connection back. Each batch store opens its own.
            db.session.commit()
            db.session.close()
            _results, stats = classify_pages(
                derivatives,
                get_storage(),
                ask,
                concurrency=concurrency,
                force=force,
                batch_size=BATCH_PAGES,
                on_batch=lambda batch: store_batch(source_id, run_id, batch),
                on_tick=lambda: beat_claim(source_id, run_id),
                tick_seconds=HEARTBEAT_SECONDS,
            )
    except Exception as e:
        db.session.rollback()
        logger.exception("Page classification of source %s failed", source_id)
        try:
            finish_claim(source_id, run_id, {"status": "failed", "error": type(e).__name__})
        except Exception:
            db.session.rollback()
            logger.warning("Could not release the page classification claim of %s", source_id)
        return {"status": "error", "error": type(e).__name__}
    if stats["stopped"]:
        return {"status": "stale", "source_id": source_id, **stats}
    state = {"status": "done", "model": model, **stats}
    if stats["aborted"]:
        state["error"] = f"the classifier failed {stats['failed_in_a_row']} pages in a row"
    finish_claim(source_id, run_id, state)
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
        beat = datetime.fromisoformat(state.get("heartbeat_at") or state.get("started_at"))
    except (TypeError, ValueError):
        return False
    return beat > _now() - CLAIM_STALE_AFTER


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
    """How the pages of the KB's indexed sources are classified.

    ``failed_pages``: pages the last run of each source could not classify;
    ``failed_sources``: sources whose last run failed or was stopped by
    consecutive failures; ``last_error``: the latest such error.
    """
    totals = {
        "sources": 0,
        "pages": 0,
        "visual": 0,
        "text": 0,
        "unclassified": 0,
        "running": 0,
        "failed_pages": 0,
        "failed_sources": 0,
    }
    last_error, last_at = None, ""
    for _source_id, derivatives, auto_metadata in _kb_sources(knowledge_base_id):
        totals["sources"] += 1
        for key, value in count_page_visuals(derivatives).items():
            totals[key] += value
        totals["running"] += int(_running(auto_metadata))
        state = (auto_metadata or {}).get("page_visuals") or {}
        if state.get("status") in ("done", "failed"):
            totals["failed_pages"] += int(state.get("failed") or 0)
            if state.get("error"):
                totals["failed_sources"] += 1
                if (state.get("finished_at") or "") >= last_at:
                    last_error, last_at = state["error"], state.get("finished_at") or ""
    return {**totals, "last_error": last_error}
