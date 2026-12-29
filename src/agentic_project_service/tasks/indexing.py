"""Source indexing Celery task.

Takes extracted source content and indexes it into a knowledge base
by chunking, embedding, and storing in pgvector.
"""

import asyncio
import json
import logging
import os
import random
import re
import traceback

from ..celery import celery_app
from celery.exceptions import Reject, Retry, SoftTimeLimitExceeded
from sqlalchemy import text

from agentic.llm.cost_accumulator import init_accumulator, install
from agentic.outbound import check_model_identifier

from ..db import db, AI_SCHEMA, commit_scoped_write
from ..services import billing_port as billing
from ..services.llm_call import (
    cached_byok_resolver,
    with_llm_key,
)
from ..services.run_context import run_scope
from ..services.knowledge_store import PgVectorKnowledgeStore
from ..services.doc2json_store import Doc2JSONStore
from ..services.full_document_store import FullDocumentStore
from ..services.graph_index_store import GraphIndexStore
from ..services import pg_bm25_index, pg_vector_index
from ..services.bm25_build_outcome import record_bm25_build_outcome
from ..services.page_index_store import PageIndexStore
from ..services.storage import (
    DOWNLOAD_RETRY_DELAYS,
    StorageError,
    SupabaseStorage,
    get_storage,
    is_transient_storage_error,
)
from ..services.settings_registry import get_setting
from ..services.sparse_retrieval import (
    SparseIndexStore,
    STRATEGY_TO_BM25_ITEM_TABLE as _STRATEGY_TO_ITEM_TABLE,
)

logger = logging.getLogger(__name__)


def _check_model_names(*models: object) -> None:
    """Refuse a model name from a knowledge base's ``indexing_config`` that is
    a URL: litellm calls such a name (e.g. ``huggingface/http://...``) as the
    endpoint. Raises ``UnsafeModelIdentifierError`` (a ``ValueError``)."""
    for model in models:
        check_model_identifier(model)


# The bound on how many times a single indexed_source may be executed once
# claimed. ``indexed_sources.attempts`` is incremented by the atomic claim, so
# every execution -- a fresh dispatch, a reconciler re-dispatch after a worker
# death, or the storage-error re-dispatch below -- consumes exactly one unit of
# the same budget. Celery's own ``max_retries`` plays no part in it: a second
# counter running alongside this one would multiply the ceiling instead of
# sharing it. The one other count is PRECLAIM_CONFLICT_MAX_RETRIES, for a task
# that failed BEFORE its claim and so executed nothing and spent no attempt.
MAX_ATTEMPTS = int(os.getenv("INDEXING_MAX_ATTEMPTS", "3"))

# How long a source waits before it is re-queued after a lock conflict or a
# partition move race. Re-queued at once, an attempt would meet the same
# conflict and spend the attempts bound in a tight loop. 10 s outlasts a failed
# move's own give-up and check cleanup (up to about 2 s for its locks plus 5 s
# of cleanup tries), yet stays short of the 30 s the BM25 index build waits
# before its first retry.
MOVE_CONFLICT_REQUEUE_COUNTDOWN_SECONDS = 10

# How long a source waits, per attempt already spent, before it is re-queued
# after a storage error: 60 s, then 120 s. Storage refusing downloads usually
# means its database has no connection free, which lasts as long as the load
# that caused it; re-queued at once, the attempts bound would be spent within
# the same overload.
STORAGE_REQUEUE_COUNTDOWN_S = 60

# Strategies whose indexes carry page ranges, and so read the per-page texts.
# full_document and doc2json do not: a refused page must not re-queue them.
_STRATEGIES_WITHOUT_PAGE_TEXTS = frozenset({"full_document", "doc2json"})

# How many times index_source runs again, MOVE_CONFLICT_REQUEUE_COUNTDOWN_SECONDS
# apart, when a transient database error (pg_bm25_index.is_transient_db_error:
# a deadlock or lock timeout -- another transaction holding ai.sources or
# ai.knowledge_bases; a knowledge base being deleted drops foreign keys, which
# locks the tables they reference -- a cancelled statement, a lost connection)
# stops it BEFORE it claims its row. Nothing was claimed, so the attempts bound is
# untouched; this is the separate bound for that case (Celery's retry count, which
# only this path uses). About two minutes, then the row is failed.
PRECLAIM_CONFLICT_MAX_RETRIES = int(os.getenv("INDEXING_PRECLAIM_CONFLICT_RETRIES") or "12")

# The give-up write leaves a row alone if it was dispatched again within this many
# seconds: a re-index (which resets the row to 'pending' with no status predicate)
# or a storage-error re-dispatch sent a fresh task that this chain must not
# pre-empt. Every dispatch site and the claim set last_dispatched_at; this chain's
# own dispatch is at least PRECLAIM_CONFLICT_MAX_RETRIES countdowns old by the time
# it gives up, so one countdown of margin.
PRECLAIM_GIVE_UP_FENCE_SECONDS = max(
    0, (PRECLAIM_CONFLICT_MAX_RETRIES - 1) * MOVE_CONFLICT_REQUEUE_COUNTDOWN_SECONDS
)

# Indexing strategy -> billing action, per the credits catalog seeded in
# migration 0006_credit_ledger. ``full_document`` is not in the catalog as a
# distinct action; it bills as ``indexing_chunkembed`` (the closest match —
# it produces summary + embedding, the same compute family as chunk_embed).
_INDEXING_STRATEGY_TO_ACTION: dict[str, str] = {
    "chunk_embed": "indexing_chunkembed",
    "page_index": "indexing_pageindex",
    "graph_index": "indexing_graphindex",
    "doc2json": "indexing_doc2json",
    "full_document": "indexing_chunkembed",
}


def _resolve_indexing_action(strategy: str) -> str:
    """Map an indexing strategy to its billing action; falls back to chunkembed."""
    return _INDEXING_STRATEGY_TO_ACTION.get(strategy, "indexing_chunkembed")


def _quantity_from_stats(stats: dict) -> int:
    """Convert indexing stats into a 1k-token quantity for billing.

    Prefers explicit token counts from the strategy when available, falling
    back to total_chars / 4 (a stable rough conversion that mirrors
    OpenAI's tokenizer heuristic). Returns at least 1 so a successful index
    never bills 0.
    """
    # Explicit token counts win when the strategy reported them.
    for key in ("total_tokens", "input_tokens", "full_text_tokens"):
        v = stats.get(key)
        if isinstance(v, int) and v > 0:
            tokens = v
            break
    else:
        chars = stats.get("total_chars") or 0
        tokens = max(1, int(chars) // 4)
    return max(1, (tokens + 999) // 1000)


def _get_kb_retrieval_method(kb_id: str) -> str | None:
    """Read retrieval_config.method for a KB; returns None if KB not found."""
    row = db.session.execute(
        text(
            f"SELECT retrieval_config->>'method' "
            f'FROM "{AI_SCHEMA}".knowledge_bases WHERE id = :id'
        ),
        {"id": kb_id},
    ).fetchone()
    return row[0] if row else None


def _get_kb_indexing_strategy(kb_id: str) -> str:
    """indexing_config.strategy for a KB, defaulting to chunk_embed as search does."""
    row = db.session.execute(
        text(
            f"SELECT COALESCE(indexing_config->>'strategy', 'chunk_embed') "
            f'FROM "{AI_SCHEMA}".knowledge_bases WHERE id = :id'
        ),
        {"id": kb_id},
    ).fetchone()
    return row[0] if row else "chunk_embed"


def _kb_served_by_pg_search(kb_id: str) -> bool:
    """Is this KB's keyword leg answered by its own pg_search index, not the file index?

    Per knowledge base, not per item table: a KB that predates the extension
    keeps its rows in DEFAULT and is searched through its bm25s file index
    until its own index is ready, so that file index has to stay current.

    False when that cannot be determined: skipping the file-index append on a
    guess could leave a KB with no keyword index at all.
    """
    try:
        strategy = _get_kb_indexing_strategy(kb_id)
        return pg_bm25_index.pg_search_serves_kb(db.session, kb_id, strategy)
    except Exception:
        logger.warning(
            "Could not tell whether pg_search serves KB %s; keeping the bm25s file index "
            "up to date",
            kb_id,
            exc_info=True,
        )
        return False


def _should_build_bm25_now(kb_id: str) -> bool:
    """Decide whether `sparse_store.add_and_save(...)` should run for this KB.

    Returns False when:
      - the KB's retrieval method does not use BM25 (vector_search, None, unknown), OR
      - the project-level BM25_AUTO_INDEXING setting is disabled, OR
      - this KB's own pg_search index is ready and serves its keyword leg, or
        the KB has its own partition (search then falls back to the tsvector
        path, never the file index), so nothing reads the file index and
        appending every source to it is wasted tokenising.
    """
    method = _get_kb_retrieval_method(kb_id)
    if method not in ("hybrid", "full_text"):
        return False
    if not get_setting("BM25_AUTO_INDEXING"):
        return False
    if _kb_served_by_pg_search(kb_id) or _kb_file_index_retired(kb_id):
        return False
    return True


def _kb_file_index_retired(kb_id: str) -> bool:
    """Does this KB have its own partition, so search never reads its file index?

    Search falls back to the tsvector path, not the file index, while such a
    KB's own index is not usable (``BasePgVectorStore._file_index_retired``).
    False when that cannot be determined.
    """
    try:
        strategy = _get_kb_indexing_strategy(kb_id)
        if pg_bm25_index.keyword_index_backend(db.session, strategy) != "pg_search":
            return False
        item_table = pg_bm25_index.pg_bm25_item_table(strategy)
        return item_table is not None and pg_bm25_index.partition_exists(
            db.session, kb_id, item_table
        )
    except Exception as exc:
        logger.warning(
            "Could not tell whether KB %s has its own partition (%s); keeping its bm25s file "
            "index up to date",
            kb_id,
            pg_bm25_index.first_error_line(exc),
        )
        return False


def _fetch_kb_for_bm25_build(kb_id: str) -> dict:
    """Read KB id + indexing_config for the build task."""
    row = db.session.execute(
        text(f'SELECT id::text, indexing_config FROM "{AI_SCHEMA}".knowledge_bases WHERE id = :id'),
        {"id": kb_id},
    ).fetchone()
    if row is None:
        raise ValueError(f"KB not found: {kb_id}")
    return {"id": row[0], "indexing_config": row[1] or {}}


def _iter_items_for_kb_bm25(kb_id: str, item_table: str, batch_size: int = 10_000):
    """Yield batches of {id, text} for the right item_table for this KB.

    The item table's own ``knowledge_base_id`` predicate is what prunes the scan
    to the KB's partition; the join alone would read every partition.
    """
    if item_table == "chunks":
        sql = text(
            f"SELECT c.id::text, c.text "
            f'FROM "{AI_SCHEMA}".chunks c '
            f'JOIN "{AI_SCHEMA}".indexed_sources i ON i.id = c.indexed_source_id '
            f"WHERE c.knowledge_base_id = :kb AND i.knowledge_base_id = :kb "
            f"ORDER BY c.id"
        )
    elif item_table == "full_documents":
        sql = text(
            f"SELECT d.id::text, d.summary "
            f'FROM "{AI_SCHEMA}".full_documents d '
            f'JOIN "{AI_SCHEMA}".indexed_sources i ON i.id = d.indexed_source_id '
            f"WHERE d.knowledge_base_id = :kb AND i.knowledge_base_id = :kb "
            f"ORDER BY d.id"
        )
    elif item_table == "graph_index_nodes":
        sql = text(
            f"SELECT n.id::text, COALESCE(n.title, '') || ' ' || COALESCE(n.text, '') "
            f'FROM "{AI_SCHEMA}".graph_index_nodes n '
            f'JOIN "{AI_SCHEMA}".indexed_sources i ON i.id = n.indexed_source_id '
            f"WHERE n.knowledge_base_id = :kb AND i.knowledge_base_id = :kb "
            f"ORDER BY n.id"
        )
    else:
        raise ValueError(f"Unsupported item_table for BM25 rebuild: {item_table}")

    result = db.session.execute(sql, {"kb": kb_id})
    batch: list[dict] = []
    for row in result:
        batch.append({"id": row[0], "text": row[1] or ""})
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


# Register the LiteLLM cost-tracking callback exactly once per worker process.
# Subsequent init_accumulator() calls scope an accumulator to each task's thread.
install()


def get_source(source_id: str) -> dict | None:
    """Get a source record from the database."""
    result = db.session.execute(
        text(f"""
            SELECT id, name, file_type, storage_path, extraction_status,
                   derivatives, metadata, auto_metadata
            FROM "{AI_SCHEMA}".sources
            WHERE id = :id
        """),
        {"id": source_id},
    )

    row = result.fetchone()
    if not row:
        return None

    return {
        "id": str(row[0]),
        "name": row[1],
        "file_type": row[2],
        "storage_path": row[3],
        "extraction_status": row[4],
        "derivatives": row[5] or {},
        "metadata": row[6] or {},
        "auto_metadata": row[7] or {},
    }


def get_knowledge_base(kb_id: str) -> dict | None:
    """Get a knowledge base record."""
    result = db.session.execute(
        text(f"""
            SELECT id, name, description, indexing_config, retrieval_config
            FROM "{AI_SCHEMA}".knowledge_bases
            WHERE id = :id
        """),
        {"id": kb_id},
    )

    row = result.fetchone()
    if not row:
        return None

    return {
        "id": str(row[0]),
        "name": row[1],
        "description": row[2],
        "indexing_config": row[3] or {},
        "retrieval_config": row[4] or {},
    }


def _mark_indexed_source_failed(indexed_source_id: str, error_message: str) -> None:
    """Mark an indexed_source as failed with a descriptive error message."""
    try:
        db.session.execute(
            text(f"""
                UPDATE "{AI_SCHEMA}".indexed_sources
                SET index_status = 'failed', error_message = :error_message
                WHERE id = :id
            """),
            {"id": indexed_source_id, "error_message": error_message},
        )
        db.session.commit()
    except Exception:
        logger.warning(
            "Failed to mark indexed_source %s as failed", indexed_source_id, exc_info=True
        )
        db.session.rollback()


def update_indexed_source_status(
    indexed_source_id: str,
    status: str,
    error_message: str | None = None,
    celery_task_id: str | None = None,
) -> None:
    """Update indexed source status."""
    db.session.execute(
        text(f"""
            UPDATE "{AI_SCHEMA}".indexed_sources
            SET index_status = :status,
                error_message = :error_message,
                celery_task_id = :celery_task_id
            WHERE id = :id
        """),
        {
            "id": indexed_source_id,
            "status": status,
            "error_message": error_message,
            "celery_task_id": celery_task_id,
        },
    )
    db.session.commit()


def _claim_indexed_source(indexed_source_id: str, task_id: str) -> int | None:
    """Atomically claim a pending indexed_source for execution.

    Compare-and-swap: only a row currently in 'pending' can be claimed, so at
    most one concurrent task wins; the rest see 0 rows. On success the row flips
    to 'indexing', records this task as owner, increments attempts, and
    refreshes last_dispatched_at (the reconciler's staleness buffer).

    Returns the new attempts count if claimed, or None if the row was not
    'pending' (already claimed by a sibling, or already terminal).
    """
    row = db.session.execute(
        text(f"""
            UPDATE "{AI_SCHEMA}".indexed_sources
            SET index_status = 'indexing',
                celery_task_id = :task_id,
                attempts = attempts + 1,
                last_dispatched_at = NOW()
            WHERE id = :id AND index_status = 'pending'
            RETURNING attempts
        """),
        {"id": indexed_source_id, "task_id": task_id},
    ).fetchone()
    db.session.commit()
    return row.attempts if row else None


def _get_indexed_source_snapshot(indexed_source_id: str) -> dict | None:
    """Fetch the current indexing_config_snapshot for an indexed source."""
    result = db.session.execute(
        text(f"""
            SELECT indexing_config_snapshot
            FROM "{AI_SCHEMA}".indexed_sources
            WHERE id = :id
        """),
        {"id": indexed_source_id},
    )
    row = result.fetchone()
    return row[0] if row else None


def update_indexed_source_config_snapshot(
    indexed_source_id: str,
    indexing_config: dict,
) -> None:
    """Update indexing_config_snapshot to the config used for this run (e.g. on reindex)."""
    db.session.execute(
        text(f"""
            UPDATE "{AI_SCHEMA}".indexed_sources
            SET indexing_config_snapshot = CAST(:config AS jsonb)
            WHERE id = :id
        """),
        {
            "id": indexed_source_id,
            "config": json.dumps(indexing_config),
        },
    )
    db.session.commit()


def update_indexed_source_result(
    indexed_source_id: str,
    stats: dict,
) -> None:
    """Update indexed source with indexing results."""
    db.session.execute(
        text(f"""
            UPDATE "{AI_SCHEMA}".indexed_sources
            SET index_status = 'indexed',
                indexed_at = NOW(),
                stats = CAST(:stats AS jsonb),
                error_message = NULL
            WHERE id = :id
        """),
        {
            "id": indexed_source_id,
            "stats": json.dumps(stats),
        },
    )
    db.session.commit()


def _fenced_mark_indexed(indexed_source_id: str, task_id: str, stats: dict) -> int:
    """Write the terminal 'indexed' result ONLY if this task still owns the row.

    Does NOT commit — the caller commits the whole fenced transaction (chunk
    inserts + this write) so a superseded task's chunks roll back with its
    status write. Returns the number of rows matched (1 = owner, 0 = superseded).
    """
    result = db.session.execute(
        text(f"""
            UPDATE "{AI_SCHEMA}".indexed_sources
            SET index_status = 'indexed',
                indexed_at = NOW(),
                stats = CAST(:stats AS jsonb),
                error_message = NULL
            WHERE id = :id AND celery_task_id = :task_id
        """),
        {"id": indexed_source_id, "task_id": task_id, "stats": json.dumps(stats)},
    )
    return result.rowcount


def _fenced_mark_failed(indexed_source_id: str, task_id: str, message: str) -> int:
    """Write a terminal 'failed' ONLY if this task still owns the row.

    Mirrors _fenced_mark_indexed. Without the ownership predicate a superseded
    task's failure write would both overwrite the owner's result AND stamp
    itself as celery_task_id -- after which the owner's _fenced_mark_indexed
    matches 0 rows and rolls back work that had already succeeded.

    CALLER CONTRACT: only call this when the claim SUCCEEDED. A task that raises
    before claiming never owned the row and must not write to it -- see the
    ``claimed`` guard in index_source's handlers.

    Commits. Returns rows matched (1 = owner, 0 = superseded/no-op).
    """
    result = db.session.execute(
        text(f"""
            UPDATE "{AI_SCHEMA}".indexed_sources
            SET index_status = 'failed', error_message = :msg
            WHERE id = :id AND celery_task_id = :task_id
        """),
        {"id": indexed_source_id, "task_id": task_id, "msg": message},
    )
    db.session.commit()
    return result.rowcount


def _log_unclaimed_failure(indexed_source_id: str) -> None:
    """Record that a task failed BEFORE it claimed the row, and wrote nothing.

    ``claimed`` is set True immediately after a successful
    _claim_indexed_source. A raise before that means this task never owned the
    row -- writing a fenced 'failed' would match 0 rows silently, and writing an
    UNFENCED one would steal a row another task may legitimately own now. So
    neither: leave the row alone and say so.

    The row therefore stays as it was -- typically 'pending', which the orphan
    reconciler does not sweep (it only looks at 'indexing'). A manual re-index
    recovers it. A transient database error before the claim does not come here:
    index_source runs again for it, then fails the row (_retry_unclaimed). Call
    from inside the except block so exc_info has a traceback.
    """
    logger.warning(
        "index_source: raised before claiming %s; leaving row untouched "
        "(a manual re-index recovers it)",
        indexed_source_id,
        exc_info=True,
    )


def _fail_unclaimed_pending(indexed_source_id: str, message: str) -> int:
    """Fail a row this task never claimed: only while it is still 'pending' and was
    not dispatched again within PRECLAIM_GIVE_UP_FENCE_SECONDS.

    For a source whose task kept failing before its claim: left 'pending' it would
    wait forever (the watchdog sweeps only 'indexing' rows). No task owns a
    'pending' row, so the fence is on status and dispatch time instead of
    ownership, like the watchdog's terminal write: a row claimed meanwhile
    ('indexing') or finished is left as it is, and so is one a re-index or a
    storage-error re-dispatch sent a fresh task for recently (it reset
    last_dispatched_at). Not a full guarantee: a re-dispatch older than the
    window whose task is still queued behind a backlog is failed with the rest
    (tests/test_index_source_retry.py).

    Commits. Returns rows matched (1 = failed, 0 = moved on or dispatched again).
    """
    result = db.session.execute(
        text(f"""
            UPDATE "{AI_SCHEMA}".indexed_sources
            SET index_status = 'failed', error_message = :msg
            WHERE id = :id
              AND index_status = 'pending'
              AND (last_dispatched_at IS NULL
                   OR last_dispatched_at < NOW() - make_interval(secs => :fence))
        """),
        {"id": indexed_source_id, "msg": message, "fence": PRECLAIM_GIVE_UP_FENCE_SECONDS},
    )
    db.session.commit()
    return result.rowcount


def _sqlstate_of(exc: BaseException) -> str | None:
    """The SQLSTATE of a SQLAlchemy-wrapped or bare driver error, if any."""
    return getattr(getattr(exc, "orig", exc), "sqlstate", None)


def _retry_unclaimed(
    task, exc: BaseException, *, knowledge_base_id: str, source_id: str, indexed_source_id
) -> dict:
    """A transient database error stopped index_source before its claim: run the
    task again (Celery's retry re-sends this same message: no row is written, no
    attempt is spent) up to PRECLAIM_CONFLICT_MAX_RETRIES times, then give up.

    ``Retry`` propagates (that is how Celery reschedules). If the retry cannot be
    published, Celery raises ``Reject`` and, with acks_late, drops the message: the
    row would then have no task behind it, so that also gives up.
    """
    db.session.rollback()  # the failed statement may have aborted the transaction
    sqlstate = _sqlstate_of(exc)
    retries = task.request.retries or 0
    if retries < PRECLAIM_CONFLICT_MAX_RETRIES:
        logger.warning(
            "index_source: row %s (source %s, KB %s) hit a transient database error "
            "before its claim (SQLSTATE %s); running again in %d s (%d of %d): %s",
            indexed_source_id,
            source_id,
            knowledge_base_id,
            sqlstate,
            MOVE_CONFLICT_REQUEUE_COUNTDOWN_SECONDS,
            retries + 1,
            PRECLAIM_CONFLICT_MAX_RETRIES,
            pg_bm25_index.first_error_line(exc),
        )
        try:
            raise task.retry(
                exc=exc,
                countdown=MOVE_CONFLICT_REQUEUE_COUNTDOWN_SECONDS,
                max_retries=PRECLAIM_CONFLICT_MAX_RETRIES,
            )
        except Reject:
            logger.exception(
                "index_source: the retry of row %s (source %s, KB %s) could not be queued; "
                "giving up on it now",
                indexed_source_id,
                source_id,
                knowledge_base_id,
            )
            cause = "its retry could not be queued"
    else:
        cause = f"it kept hitting a transient database error ({retries + 1} tries)"
    return _give_up_unclaimed(
        knowledge_base_id=knowledge_base_id,
        source_id=source_id,
        indexed_source_id=indexed_source_id,
        cause=cause,
        sqlstate=sqlstate,
        tries=retries + 1,
    )


def _give_up_unclaimed(
    *,
    knowledge_base_id: str,
    source_id: str,
    indexed_source_id,
    cause: str,
    sqlstate: str | None,
    tries: int,
) -> dict:
    """Fail the unclaimed row (fenced, see _fail_unclaimed_pending) and say so.
    Never raises: this runs under the same contention that got it here, and an
    exception escaping would end the task FAILURE with the row still 'pending'."""
    message = (
        f"Indexing could not start: {cause}"
        + (f" (SQLSTATE {sqlstate})" if sqlstate else "")
        + ". Retry indexing this source."
    )
    out = {
        "status": "error",
        "source_id": source_id,
        "knowledge_base_id": knowledge_base_id,
        "error": message,
    }
    if not indexed_source_id:
        # Every caller passes it today; without it there is no row to fail.
        logger.error(
            "index_source: source %s in KB %s could not start (%s) and has no "
            "indexed_source id to fail",
            source_id,
            knowledge_base_id,
            cause,
        )
        return out
    try:
        failed = _fail_unclaimed_pending(indexed_source_id, message)
    except Exception:
        db.session.rollback()
        logger.exception(
            "index_source: could not mark row %s (source %s, KB %s) failed after it could "
            "not start (%s); it stays 'pending' and needs a manual re-index",
            indexed_source_id,
            source_id,
            knowledge_base_id,
            cause,
        )
        return out
    if failed:
        logger.error(
            "index_source: gave up on row %s (source %s, KB %s) after %d tries: %s "
            "(SQLSTATE %s); marked failed",
            indexed_source_id,
            source_id,
            knowledge_base_id,
            tries,
            cause,
            sqlstate,
        )
    else:
        logger.info(
            "index_source: row %s (source %s, KB %s) is no longer pending, or was "
            "dispatched again meanwhile; left as is",
            indexed_source_id,
            source_id,
            knowledge_base_id,
        )
    return out


def _handle_storage_error(
    *,
    knowledge_base_id: str,
    source_id: str,
    indexed_source_id: str,
    task_id: str,
    provider_keys: dict[str, str] | None,
    idempotency_action: str | None = None,
    idempotency_parts: list | None = None,
    cause: str = "persistent storage error",
    countdown: float | None = None,
    countdown_per_attempt: float | None = None,
) -> None:
    """Transient-error recovery (StorageError, or a write that raced a
    partition move), folded into the single attempts bound.

    Under the bound: reset to 'pending' and re-dispatch (the re-dispatch
    re-claims, incrementing attempts), after ``countdown`` seconds when given,
    or ``countdown_per_attempt`` times the attempts already spent.
    At/over the bound: mark 'failed'. No Celery self.retry -- that would run a
    second, uncomposed counter.
    """
    db.session.rollback()  # discard partial indexing data
    row = db.session.execute(
        text(f'SELECT attempts FROM "{AI_SCHEMA}".indexed_sources WHERE id = :id'),
        {"id": indexed_source_id},
    ).fetchone()
    attempts = row.attempts if row else MAX_ATTEMPTS
    if countdown_per_attempt is not None:
        countdown = countdown_per_attempt * attempts

    if attempts < MAX_ATTEMPTS:
        result = db.session.execute(
            text(f"""UPDATE "{AI_SCHEMA}".indexed_sources
                     SET index_status = 'pending', celery_task_id = NULL,
                         error_message = NULL
                     WHERE id = :id AND celery_task_id = :task_id"""),
            {"id": indexed_source_id, "task_id": task_id},
        )
        db.session.commit()
        # Only re-dispatch if we still owned the row (fence). A superseded task
        # matched 0 rows and must NOT spawn a spurious duplicate.
        if result.rowcount:
            requeue_kwargs = {
                "indexed_source_id": indexed_source_id,
                "provider_keys": provider_keys,
                "idempotency_action": idempotency_action,
                "idempotency_parts": idempotency_parts,
            }
            if countdown is None:
                index_source.delay(knowledge_base_id, source_id, **requeue_kwargs)
            else:
                index_source.apply_async(
                    args=[knowledge_base_id, source_id],
                    kwargs=requeue_kwargs,
                    countdown=countdown,
                )
    else:
        # Cause is known here (a persistent storage error), so name it -- unlike
        # the reconciler path where the cause is not observable. FENCED: a
        # superseded task must not write this row's terminal state.
        _fenced_mark_failed(
            indexed_source_id,
            task_id,
            f"Indexing failed after {attempts} attempts ({cause}).",
        )


class DerivativeUnreadableError(Exception):
    """Storage will not serve a derivative that is there (a policy denial, an
    invalid key or path, a server error): asking again cannot help, so the
    source fails at once with this message."""


def _derivative_missing(err: StorageError) -> bool:
    """Whether Storage said the derivative is not there."""
    return err.reported_status == 404 or err.status_code == 404


def _raise_unless_missing(err: StorageError, what: str) -> None:
    """Return if Storage said *what* is not there. Otherwise raise: *err*
    itself when Storage may serve it later (the indexing task re-queues a
    StorageError), or DerivativeUnreadableError when it will not."""
    if _derivative_missing(err):
        return
    if is_transient_storage_error(err):
        raise err
    status = err.reported_status if err.reported_status is not None else "no status"
    raise DerivativeUnreadableError(f"Storage refused {what} ({status}): {err}") from err


def get_page_texts_from_derivative(
    source: dict,
    storage: SupabaseStorage | None = None,
) -> list[str] | None:
    """Load per-page texts from page_text derivatives.

    Returns:
        List of per-page text strings (sorted by page number), or None when
        there are none to use: ``storage`` is None, the source has no
        page_text derivatives, one has no or a malformed ``storage_path``,
        Storage says one is not there, or another error (such as a page that
        is not UTF-8) occurs. The source is then indexed without page ranges.

    Raises:
        DerivativeUnreadableError: Storage will not serve a page that is
            there (see ``_raise_unless_missing``).
        StorageError: Storage refused a page for a reason that may pass,
            after ``download``'s retries. The indexing task re-queues it.

    Every page is downloaded before deciding, so the outcome does not depend
    on page order: a page refused for good fails the source; otherwise a
    missing page gives None; otherwise a refusal that may pass raises.
    """
    derivatives = source.get("derivatives", {})
    pt_derivs = derivatives.get("page_text", [])
    if not pt_derivs or not storage:
        return None

    pt_derivs = sorted(pt_derivs, key=lambda d: d.get("page", 0))

    # Validate all paths upfront before downloading
    paths: list[tuple[str, str]] = []
    for deriv in pt_derivs:
        sp = deriv.get("storage_path")
        if not sp:
            logger.warning(
                "Missing storage_path for page_text derivative (page=%s)",
                deriv.get("page", "?"),
            )
            return None
        parts = sp.split("/", 1)
        if len(parts) != 2:
            logger.warning(
                "Malformed storage_path '%s' (page=%s)",
                sp,
                deriv.get("page", "?"),
            )
            return None
        paths.append((parts[0], parts[1]))

    # Download in parallel
    def _download(bucket_and_path: tuple[str, str]) -> str | StorageError:
        try:
            raw = storage.download(
                bucket_and_path[0], bucket_and_path[1], retry_delays=DOWNLOAD_RETRY_DELAYS
            )
        except StorageError as e:
            return e
        return raw.decode("utf-8")

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=min(len(paths), 10)) as pool:
        try:
            results = list(pool.map(_download, paths))
        except Exception as e:
            logger.warning("Failed to download page texts in parallel: %s", e)
            return None

    errors = [
        (f"{bucket}/{path}", r)
        for (bucket, path), r in zip(paths, results)
        if isinstance(r, StorageError)
    ]
    if errors:
        # A page left out would index the source without page ranges while it
        # still reads "indexed", so only a page that is not there may do that.
        refused_for_good = [
            (p, e)
            for p, e in errors
            if not _derivative_missing(e) and not is_transient_storage_error(e)
        ]
        missing = [(p, e) for p, e in errors if _derivative_missing(e)]
        where, err = (refused_for_good or missing or errors)[0]
        _raise_unless_missing(err, f"the page_text derivative {where}")
        logger.warning("A page_text derivative is missing: %s", err)
        return None
    page_texts = results

    return page_texts if page_texts else None


def get_page_images_from_derivative(
    source: dict,
    storage: SupabaseStorage | None = None,
) -> list[dict] | None:
    """Fetch and base64-encode page images from source derivatives.

    Returns:
        List of dicts with keys: content (base64), format, page
        Returns None if no image derivatives or download fails.
    """
    import base64
    from concurrent.futures import ThreadPoolExecutor

    derivatives = source.get("derivatives", {})
    img_derivs = derivatives.get("image", [])
    if not img_derivs or not storage:
        return None

    # Sort by page number
    img_derivs = sorted(img_derivs, key=lambda d: d.get("page", 0))

    # Validate all paths upfront
    paths_info: list[tuple[str, int, str]] = []
    for deriv in img_derivs:
        sp = deriv.get("storage_path")
        page = deriv.get("page", 0)
        if not sp:
            logger.warning("Missing storage_path for image derivative (page=%s)", page)
            continue
        # Determine format from path
        fmt = "png"
        if sp.lower().endswith(".jpg") or sp.lower().endswith(".jpeg"):
            fmt = "jpeg"
        paths_info.append((sp, page, fmt))

    if not paths_info:
        return None

    def _download_and_encode(info: tuple[str, int, str]) -> dict | None:
        sp, page, fmt = info
        try:
            raw = storage.download_from_path(sp)
            b64 = base64.b64encode(raw).decode("ascii")
            return {"content": b64, "format": fmt, "page": page}
        except Exception as e:
            logger.warning("Failed to download image %s: %s", sp, e)
            return None

    with ThreadPoolExecutor(max_workers=min(len(paths_info), 10)) as pool:
        results = list(pool.map(_download_and_encode, paths_info))

    # Filter out failed downloads
    images = [r for r in results if r is not None]
    return images if images else None


def get_text_derivative_content(storage: SupabaseStorage, source: dict) -> str | None:
    """Get the text content from source derivatives.

    None when no derivative is there, or one could not be decoded. A
    derivative Storage refused raises instead of reading as absent (see
    ``_raise_unless_missing``): StorageError, which the indexing task
    re-queues, when the refusal may pass (after ``download``'s retries);
    DerivativeUnreadableError, which fails the source, when it will not.
    The next derivative type is tried only when this one is not there.
    """
    derivatives = source.get("derivatives", {})

    for deriv_type in ["markdown", "text", "html"]:
        if deriv_type in derivatives:
            deriv_list = derivatives[deriv_type]
            if deriv_list and len(deriv_list) > 0:
                deriv = deriv_list[0]
                storage_path = deriv.get("storage_path")
                if storage_path:
                    try:
                        content_bytes = storage.download_from_path(
                            storage_path, retry_delays=DOWNLOAD_RETRY_DELAYS
                        )
                        return content_bytes.decode("utf-8")
                    except StorageError as e:
                        # Refused, not absent: reading it as absent would fail
                        # the source with "No text derivative found", or for
                        # doc2json with use_images index it from images alone.
                        _raise_unless_missing(e, f"the {deriv_type} derivative {storage_path}")
                        logger.warning(f"Failed to download {deriv_type} derivative: {e}")
                    except Exception as e:
                        logger.warning(f"Failed to download {deriv_type} derivative: {e}")

    return None


def compute_page_boundaries(page_texts: list[str], separator: str = "\n") -> list[int]:
    """Compute cumulative character boundaries for each page.

    Returns list of length len(page_texts)+1 where boundaries[i] is the
    start char offset of page i, and boundaries[-1] is the total length.
    """
    boundaries = [0]
    for i, pt in enumerate(page_texts):
        next_offset = boundaries[-1] + len(pt)
        if i < len(page_texts) - 1:
            next_offset += len(separator)
        boundaries.append(next_offset)
    return boundaries


def map_chunk_to_pages(start_char: int, end_char: int, boundaries: list[int]) -> list[int]:
    """Return 1-indexed page numbers that a chunk spans."""
    pages = []
    for i in range(len(boundaries) - 1):
        page_start = boundaries[i]
        page_end = boundaries[i + 1]
        if start_char < page_end and end_char > page_start:
            pages.append(i + 1)
    return pages


async def run_indexing(
    kb_id: str,
    indexed_source_id: str,
    source_id: str,
    content: str,
    indexing_config: dict,
    page_texts: list[str] | None = None,
    extraction_method: str | None = None,
    provider_keys: dict[str, str] | None = None,  # unused after #437
    side_out: dict | None = None,
) -> dict:
    """Run the actual indexing process asynchronously.

    ``side_out`` is an optional caller-owned dict that collects the inputs the
    caller needs for its POST-COMMIT side effects: the embedding dimension, the
    new chunk ids, and the chunk texts for the sparse index. It is a second
    channel on purpose -- none of it may ride in the returned ``stats``, which
    is persisted verbatim into a jsonb column and read by clients. The chunk
    texts alone are the whole document, so merging the two would write a second
    copy of every source into the database.

    It is left empty when there is nothing to do (no chunks), so a caller that
    always passes a fresh dict gets "no side effects" by default rather than by
    remembering to handle an early return.
    """
    import time

    from agentic.knowledge.chunking import MarkdownHeaderChunking
    from agentic.knowledge.embedder import LiteLLMEmbedder
    from agentic.knowledge.indexing import ChunkAndEmbedAlgorithm
    from agentic.knowledge.model_config import (
        CHUNK_EMBED_DEFAULT_CHUNK_SIZE,
        CHUNK_EMBED_DEFAULT_OVERLAP,
        CHUNK_EMBED_EMBEDDING_MODEL,
    )
    from agentic.knowledge.models import IndexingConfig

    chunk_size = indexing_config.get("chunk_size", CHUNK_EMBED_DEFAULT_CHUNK_SIZE)
    chunk_overlap = indexing_config.get("overlap", CHUNK_EMBED_DEFAULT_OVERLAP)
    embedding_model = indexing_config.get("embedding_model", CHUNK_EMBED_EMBEDDING_MODEL)
    _check_model_names(embedding_model)

    logger.info(
        f"Indexing with chunk_size={chunk_size}, overlap={chunk_overlap}, model={embedding_model}"
    )
    _run_indexing_t0 = time.monotonic()

    chunker = MarkdownHeaderChunking(
        chunk_size=chunk_size,
        overlap=chunk_overlap,
    )
    # chunk_embed is platform-billed (indexing_chunkembed); use env key, not BYOK
    embedder = LiteLLMEmbedder(model=embedding_model)

    algorithm = ChunkAndEmbedAlgorithm(
        chunker=chunker,
        embedder=embedder,
    )

    config = IndexingConfig(
        strategy="chunk_embed",
        chunk_size=chunk_size,
        overlap=chunk_overlap,
    )

    _t_aindex = time.monotonic()
    result = await algorithm.aindex(
        content=content,
        config=config,
        source_id=source_id,
    )
    _aindex_secs = time.monotonic() - _t_aindex

    logger.info(f"Generated {len(result.chunks)} chunks")

    if not result.chunks:
        return {"artifact_count": 0, "total_chars": len(content)}

    chunk_dicts = []
    total_tokens = 0

    # Compute page boundaries for chunk-to-page mapping
    page_boundaries = None
    if page_texts:
        # Separator must match what the extractor used to join pages
        sep = (
            "\n\n"
            if extraction_method
            in (
                "pdfplumber",
                "mistral_ocr",
                "paddleocr_vl",
                "lighton_ocr",
                "opendataloader",
                "txt-native",
                "markdown-native",
            )
            else "\n"
        )
        page_boundaries = compute_page_boundaries(page_texts, separator=sep)

    for chunk in result.chunks:
        meta = dict(chunk.metadata) if hasattr(chunk, "metadata") and chunk.metadata else {}

        # Map chunk to source pages if boundaries are available
        if page_boundaries and chunk.start_char is not None and chunk.end_char is not None:
            meta["pages"] = map_chunk_to_pages(chunk.start_char, chunk.end_char, page_boundaries)

        chunk_dict = {
            "text": chunk.text,
            "embedding": chunk.embedding,
            "source_id": source_id,
            "chunk_index": chunk.index,
            "start_char": chunk.start_char,
            "end_char": chunk.end_char,
            "tokens": getattr(chunk, "tokens", None),
            "meta": meta,
        }
        chunk_dicts.append(chunk_dict)
        tokens = getattr(chunk, "tokens", None)
        if tokens:
            total_tokens += tokens

    store = PgVectorKnowledgeStore(
        db_session=db.session,
        knowledge_base_id=kb_id,
    )

    _t_store = time.monotonic()
    stored_count, chunk_ids = await store.store_chunks(
        indexed_source_id, chunk_dicts, embedding_model=embedding_model
    )
    _store_secs = time.monotonic() - _t_store

    _run_indexing_total = time.monotonic() - _run_indexing_t0
    logger.info(
        "run_indexing_timing aindex=%.2f store_chunks=%.2f total=%.2f chunks=%d",
        _aindex_secs,
        _store_secs,
        _run_indexing_total,
        len(chunk_ids),
    )

    # No index creation here: the chunk/embedding inserts above are still
    # uncommitted, and CREATE INDEX takes a ShareLock that conflicts with the
    # RowExclusiveLock those INSERTs hold in the same transaction.
    embedding_dim = len(result.chunks[0].embedding) if result.chunks[0].embedding else 0

    stats = {
        "artifact_count": stored_count,
        "total_chars": len(content),
        "total_tokens": total_tokens,
        "embedding_dim": embedding_dim,
        "embedding_model": embedding_model,
    }

    # Second channel: the caller runs these AFTER it commits, so the sparse
    # index can never end up holding ids for chunks that got rolled back.
    if side_out is not None:
        side_out["embedding_dim"] = embedding_dim
        side_out["chunk_ids"] = chunk_ids
        side_out["bm25_documents"] = [c["text"] for c in chunk_dicts]

    return stats


async def run_page_index_indexing(
    kb_id: str,
    indexed_source_id: str,
    source_id: str,
    content: str,
    indexing_config: dict,
    source_name: str | None = None,
    page_texts: list[str] | None = None,
) -> dict:
    """Run PageIndex tree-building indexing process.

    Takes markdown content and builds a hierarchical tree structure
    using LLM-powered analysis, then stores the ToC in page_index_toc
    and individual sections in page_index_nodes.
    """
    with run_scope(f"indexed_source:{indexed_source_id}"), cached_byok_resolver():
        return await _do_run_page_index_indexing(
            kb_id,
            indexed_source_id,
            source_id,
            content,
            indexing_config,
            source_name,
            page_texts,
        )


async def _do_run_page_index_indexing(
    kb_id,
    indexed_source_id,
    source_id,
    content,
    indexing_config,
    source_name,
    page_texts,
):
    """Original ``run_page_index_indexing`` body, separated so the
    ``run_scope`` contextmanager in the public wrapper resets the
    contextvar after this function returns — and the body keeps its
    original indentation (no re-indent of ~100 lines)."""
    from agentic.knowledge.indexing import PageIndexAlgorithm
    from agentic.knowledge.model_config import (
        PAGEINDEX_INDEXING_MODEL,
        PAGEINDEX_MIN_TOKEN_THRESHOLD,
        PAGEINDEX_SUMMARY_TOKEN_THRESHOLD,
    )
    from agentic.knowledge.models import IndexingConfig

    model = indexing_config.get("model", PAGEINDEX_INDEXING_MODEL)
    _check_model_names(model)
    if_add_node_summary = indexing_config.get("if_add_node_summary", "yes")

    logger.info(
        f"PageIndex indexing with model={model}, "
        f"summary={if_add_node_summary}, source={source_name}"
    )

    extra = {
        "source_name": source_name,
        "model": model,
        "if_add_node_summary": if_add_node_summary,
        "if_thinning": indexing_config.get("if_thinning", False),
        "min_token_threshold": indexing_config.get(
            "min_token_threshold", PAGEINDEX_MIN_TOKEN_THRESHOLD
        ),
        "summary_token_threshold": indexing_config.get(
            "summary_token_threshold", PAGEINDEX_SUMMARY_TOKEN_THRESHOLD
        ),
    }
    # Forward the tree-building reasoning effort to PageIndexAlgorithm, which
    # threads it through to _llm_completion (see _pageindex_lib/utils.py).
    if "reasoning_effort" in indexing_config:
        extra["reasoning_effort"] = indexing_config["reasoning_effort"]
    llm_max_concurrent = indexing_config.get("llm_max_concurrent")
    if llm_max_concurrent is not None:
        extra["llm_max_concurrent"] = llm_max_concurrent
    if page_texts is not None:
        extra["page_texts"] = page_texts

    config = IndexingConfig(
        strategy="page_index",
        extra=extra,
    )

    algorithm = PageIndexAlgorithm()
    result = await algorithm.aindex(
        content=content,
        config=config,
        source_id=source_id,
    )

    node_count = result.stats.get("node_count", 0)
    section_count = result.stats.get("section_count", 0)
    logger.info(f"PageIndex generated tree with {node_count} nodes, {section_count} sections")

    # Store ToC (lightweight metadata-only tree)
    store = PageIndexStore(
        db_session=db.session,
        knowledge_base_id=kb_id,
    )

    toc_id = store.store_toc(
        indexed_source_id=indexed_source_id,
        source_id=source_id,
        structure=result.toc_structure,
        doc_name=result.doc_name,
        doc_description=result.doc_description,
    )

    # Store individual section rows
    from dataclasses import asdict

    section_dicts = [asdict(s) for s in result.sections]

    stored_sections = store.store_nodes(
        toc_id=toc_id,
        indexed_source_id=indexed_source_id,
        source_id=source_id,
        nodes=section_dicts,
    )

    db.session.commit()

    stats = {
        "artifact_count": 1,  # One ToC per source
        "toc_count": 1,
        "section_count": stored_sections,
        "node_count": node_count,
        "total_chars": len(content),
        "model": model,
        "strategy": "page_index",
    }

    return stats


async def run_full_document_indexing(
    kb_id: str,
    indexed_source_id: str,
    source_id: str,
    content: str,
    indexing_config: dict,
    provider_keys: dict[str, str] | None = None,  # unused after #437
) -> dict:
    """Generate an LLM summary, embed it, and store the full document.

    At search time, retrieval operates on the summary + summary_embedding
    but the entire full_text is returned to the caller.
    """
    import litellm
    from agentic.knowledge.chunking.token_utils import build_token_char_map, count_tokens
    from agentic.knowledge.embedder import LiteLLMEmbedder
    from agentic.knowledge.model_config import (
        FULLDOC_EMBEDDING_MODEL,
        FULLDOC_SUMMARY_INPUT_CHARS,
        FULLDOC_SUMMARY_MAX_TOKENS,
        FULLDOC_SUMMARY_MODEL,
    )
    from agentic.llm.routing import maybe_route_through_responses, reasoning_call_kwargs

    summary_model = indexing_config.get("summary_model", FULLDOC_SUMMARY_MODEL)
    embedding_model = indexing_config.get("embedding_model", FULLDOC_EMBEDDING_MODEL)
    _check_model_names(summary_model, embedding_model)
    reasoning_effort = indexing_config.get("reasoning_effort")

    logger.info(
        f"Full-document indexing: summary_model={summary_model}, "
        f"embedding_model={embedding_model}, content_len={len(content)}"
    )

    # 1. Truncate content to first ~32K tokens for summarisation input
    max_input_tokens = 32_000
    try:
        char_map = build_token_char_map(content)
        if len(char_map) - 1 > max_input_tokens:
            truncated_content = content[: char_map[max_input_tokens]]
        else:
            truncated_content = content
    except Exception as e:
        logger.warning(f"Token-based truncation failed, falling back to char limit: {e}")
        truncated_content = content[:FULLDOC_SUMMARY_INPUT_CHARS]

    # 2. Generate summary via LLM
    system_prompt = (
        "You are a document summarizer. Produce a comprehensive summary of the "
        "following document. The summary should capture all key topics, entities, "
        "facts, and relationships so that it can be used for semantic search. "
        "Be thorough but concise."
    )
    # Route OpenAI reasoning models through the Responses bridge and pack the
    # effort per the verified per-provider shape (see agentic.llm.routing).
    routed_summary_model = maybe_route_through_responses(summary_model, reasoning_effort)
    reasoning_kwargs = reasoning_call_kwargs(reasoning_effort, routed_summary_model)
    with (
        run_scope(f"indexed_source:{indexed_source_id}"),
        with_llm_key(summary_model) as api_key,
    ):
        response = await litellm.acompletion(
            model=routed_summary_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": truncated_content},
            ],
            max_tokens=FULLDOC_SUMMARY_MAX_TOKENS,
            api_key=api_key,
            drop_params=True,
            **reasoning_kwargs,
        )
    raw_content = response.choices[0].message.content
    if not raw_content or not raw_content.strip():
        raise ValueError(
            f"LLM returned empty summary for source {source_id} "
            f"(model={summary_model}, input_len={len(truncated_content)} chars)"
        )
    summary = raw_content.strip()
    summary_tokens = count_tokens(summary)
    logger.info(f"Generated summary: {summary_tokens} tokens, {len(summary)} chars")

    # 3. Embed the summary
    # full_document_index is platform-billed (indexing_full); use env key, not BYOK
    embedder = LiteLLMEmbedder(model=embedding_model)
    summary_embedding = await embedder.aembed(summary)
    logger.info(f"Embedded summary: dim={len(summary_embedding)}, model={embedding_model}")

    # 4. Count full-text tokens
    full_text_tokens = count_tokens(content)
    logger.info(f"Full text: {full_text_tokens} tokens, {len(content)} chars")

    # 5. Store in full_documents table (text uploaded to storage, path stored in DB)
    store = FullDocumentStore(
        db_session=db.session,
        knowledge_base_id=kb_id,
        storage=get_storage(),
    )
    doc_id = store.store_full_document(
        indexed_source_id=indexed_source_id,
        source_id=source_id,
        summary=summary,
        summary_embedding=summary_embedding,
        full_text=content,
        summary_model=summary_model,
        embedding_model=embedding_model,
        summary_tokens=summary_tokens,
        full_text_tokens=full_text_tokens,
    )

    # Build/update BM25s sparse index for full_documents (search on summary)
    from ..services.sparse_retrieval import SparseIndexStore

    if _should_build_bm25_now(kb_id):
        sparse_store = SparseIndexStore(knowledge_base_id=kb_id)
        sparse_store.add_and_save(
            documents=[summary],
            item_ids=[doc_id],
            item_table="full_documents",
        )
        logger.info("Updated BM25s sparse index: 1 full_document added")
    else:
        logger.info("Skipped BM25 update (KB does not require BM25 or auto-indexing is off)")

    # Ensure hnsw index exists for this embedding dimension
    if summary_embedding:
        from ..services.base_vector_store import ensure_embedding_index

        ensure_embedding_index(db.session, AI_SCHEMA, len(summary_embedding))

    stats = {
        "artifact_count": 1,
        "total_chars": len(content),
        "summary_chars": len(summary),
        "summary_tokens": summary_tokens,
        "full_text_tokens": full_text_tokens,
        "embedding_dim": len(summary_embedding),
        "summary_model": summary_model,
        "embedding_model": embedding_model,
        "strategy": "full_document",
    }

    return stats


async def run_graph_index_indexing(
    kb_id: str,
    indexed_source_id: str,
    source_id: str,
    content: str,
    indexing_config: dict,
    source_name: str | None = None,
    page_texts: list[str] | None = None,
    source: dict | None = None,
    provider_keys: dict[str, str] | None = None,  # unused after #437
) -> dict:
    """Run GraphIndex three-stage indexing process.

    Stage 1: Build ToC using PageIndexAlgorithm (reuse page_index pipeline)
    Stage 2: Enrich nodes with cross-section references via LLM
    Stage 3: Compute embeddings on node summaries + metadata
    """
    with run_scope(f"indexed_source:{indexed_source_id}"), cached_byok_resolver():
        return await _do_run_graph_index_indexing(
            kb_id,
            indexed_source_id,
            source_id,
            content,
            indexing_config,
            source_name,
            page_texts,
            source,
            provider_keys,
        )


async def _do_run_graph_index_indexing(
    kb_id,
    indexed_source_id,
    source_id,
    content,
    indexing_config,
    source_name,
    page_texts,
    source,
    provider_keys,
):
    """Inner body of ``run_graph_index_indexing``. Split so the outer
    wrapper can hold the ``run_scope`` contextmanager open across
    all inner LLM calls (stage 2 graph enrichment fires LLM calls via
    ``graph_enricher.enrich_referenced_nodes``)."""
    from agentic.knowledge.embedder import LiteLLMEmbedder
    from agentic.knowledge.indexing import PageIndexAlgorithm
    from agentic.knowledge.model_config import (
        GRAPHINDEX_EMBEDDING_MODEL,
        GRAPHINDEX_ENRICHMENT_MODEL,
        GRAPHINDEX_INDEXING_MODEL,
        PAGEINDEX_MIN_TOKEN_THRESHOLD,
        PAGEINDEX_SUMMARY_TOKEN_THRESHOLD,
    )
    from agentic.knowledge.models import IndexingConfig

    from ..services.graph_enricher import enrich_referenced_nodes

    model = indexing_config.get("model", GRAPHINDEX_INDEXING_MODEL)
    enrichment_model = indexing_config.get("enrichment_model", GRAPHINDEX_ENRICHMENT_MODEL)
    embedding_model = indexing_config.get("embedding_model", GRAPHINDEX_EMBEDDING_MODEL)
    _check_model_names(model, enrichment_model, embedding_model)
    if_add_node_summary = indexing_config.get("if_add_node_summary", "yes")

    logger.info(
        f"GraphIndex indexing with model={model}, enrichment={enrichment_model}, "
        f"embedding={embedding_model}, source={source_name}"
    )

    # ===== Stage 1: ToC building (reuse PageIndexAlgorithm) =====
    extra = {
        "source_name": source_name,
        "model": model,
        "if_add_node_summary": if_add_node_summary,
        "if_thinning": indexing_config.get("if_thinning", False),
        "min_token_threshold": indexing_config.get(
            "min_token_threshold", PAGEINDEX_MIN_TOKEN_THRESHOLD
        ),
        "summary_token_threshold": indexing_config.get(
            "summary_token_threshold", PAGEINDEX_SUMMARY_TOKEN_THRESHOLD
        ),
    }
    if "reasoning_effort" in indexing_config:
        extra["reasoning_effort"] = indexing_config["reasoning_effort"]
    llm_max_concurrent = indexing_config.get("llm_max_concurrent")
    if llm_max_concurrent is not None:
        extra["llm_max_concurrent"] = llm_max_concurrent
    if page_texts is not None:
        extra["page_texts"] = page_texts

    config = IndexingConfig(
        strategy="page_index",
        extra=extra,
    )

    algorithm = PageIndexAlgorithm()
    result = await algorithm.aindex(
        content=content,
        config=config,
        source_id=source_id,
    )

    node_count = result.stats.get("node_count", 0)
    section_count = result.stats.get("section_count", 0)
    logger.info(f"GraphIndex Stage 1: tree with {node_count} nodes, {section_count} sections")

    # Store ToC + nodes (no embeddings yet)
    store = GraphIndexStore(
        db_session=db.session,
        knowledge_base_id=kb_id,
    )

    toc_id = store.store_toc(
        indexed_source_id=indexed_source_id,
        source_id=source_id,
        structure=result.toc_structure,
        doc_name=result.doc_name,
        doc_description=result.doc_description,
    )

    # Build section dicts with toc_id in meta
    from dataclasses import asdict

    section_dicts = []
    for s in result.sections:
        sd = asdict(s)
        meta = sd.get("meta", {}) or {}
        meta["toc_id"] = toc_id
        meta["node_id"] = sd["node_id"]
        sd["meta"] = meta
        section_dicts.append(sd)

    stored_sections, node_row_ids = store.store_nodes(
        toc_id=toc_id,
        indexed_source_id=indexed_source_id,
        source_id=source_id,
        nodes=section_dicts,
        embedding_model=embedding_model,
    )

    # Build/update BM25s sparse index for graph_index_nodes (search on title + text)
    from ..services.sparse_retrieval import SparseIndexStore

    if _should_build_bm25_now(kb_id):
        sparse_store = SparseIndexStore(knowledge_base_id=kb_id)
        node_texts = [f"{s.get('title', '')} {s.get('text', '')}" for s in section_dicts]
        sparse_store.add_and_save(
            documents=node_texts,
            item_ids=node_row_ids,
            item_table="graph_index_nodes",
        )
        logger.info(f"Updated BM25s sparse index: {len(node_row_ids)} graph_index_nodes added")
    else:
        logger.info("Skipped BM25 update (KB does not require BM25 or auto-indexing is off)")

    logger.info(
        "GraphIndex Stage 1 complete: stored %d nodes for toc %s",
        stored_sections,
        toc_id,
    )

    # ===== Stage 2: Referenced nodes enrichment =====
    logger.info(
        "GraphIndex Stage 2: enriching references for toc %s (%d nodes)",
        toc_id,
        stored_sections,
    )
    ref_results, enrichment_errors = await enrich_referenced_nodes(
        db_session=db.session,
        knowledge_base_id=kb_id,
        toc_id=toc_id,
        model=enrichment_model,
        api_key=None,
        reasoning_effort=indexing_config.get("enrichment_reasoning_effort"),
    )

    ref_count = sum(len(v) for v in ref_results.values())
    logger.info(
        "GraphIndex Stage 2 complete: %d total references found for toc %s",
        ref_count,
        toc_id,
    )

    # ===== Stage 3: Embedding computation =====
    # Re-fetch nodes to get updated meta (with referenced_nodes)
    all_nodes = store.get_all_nodes_for_toc(toc_id)

    # Build a node_id -> title lookup for reference title resolution
    node_title_map = {n["node_id"]: n.get("title", "") for n in all_nodes}

    embedder = LiteLLMEmbedder(model=embedding_model)

    # Build embedding input texts
    embed_inputs = []
    node_ids_ordered = []
    for node in all_nodes:
        meta = node.get("meta") or {}
        title = node.get("title", "")
        summary = meta.get("summary", "")
        referenced = meta.get("referenced_nodes", [])

        parts = []
        if title:
            parts.append(title)
        if summary:
            parts.append(summary)
        if referenced:
            ref_titles = [node_title_map.get(r, r) for r in referenced]
            parts.append(f"References: {', '.join(ref_titles)}")

        embed_text = "\n".join(parts) if parts else (node.get("text") or "")[:500]
        embed_inputs.append(embed_text)
        node_ids_ordered.append(node["node_id"])

    logger.info(
        "GraphIndex Stage 3: embedding %d nodes for toc %s (model=%s)",
        len(embed_inputs),
        toc_id,
        embedding_model,
    )

    # Batch embed
    embeddings = await embedder.aembed_batch(embed_inputs)

    if len(embeddings) != len(node_ids_ordered):
        raise ValueError(
            f"Embedding count mismatch: got {len(embeddings)} embeddings "
            f"for {len(node_ids_ordered)} nodes"
        )

    # Store embeddings
    for nid, emb in zip(node_ids_ordered, embeddings):
        store.update_node_embedding(toc_id, nid, emb, embedding_model=embedding_model)

    # Ensure hnsw index exists for this embedding dimension
    if embeddings:
        from ..services.base_vector_store import ensure_embedding_index

        ensure_embedding_index(db.session, AI_SCHEMA, len(embeddings[0]))

    # Single commit after all three stages succeed
    db.session.commit()

    logger.info(
        "GraphIndex Stage 3 complete: embedded %d nodes (dim=%d) for toc %s",
        len(embeddings),
        len(embeddings[0]) if embeddings else 0,
        toc_id,
    )

    stats = {
        "artifact_count": 1,
        "toc_count": 1,
        "section_count": stored_sections,
        "node_count": node_count,
        "total_chars": len(content),
        "model": model,
        "enrichment_model": enrichment_model,
        "embedding_model": embedding_model,
        "embedding_dim": len(embeddings[0]) if embeddings else 0,
        "reference_count": ref_count,
        "strategy": "graph_index",
    }

    return stats


async def run_doc2json_indexing(
    kb_id: str,
    indexed_source_id: str,
    source_id: str,
    content: str,
    indexing_config: dict,
    page_images: list[dict] | None = None,
) -> dict:
    """Run Doc2JSON sliding window extraction and indexing.

    Scans document with overlapping windows, extracting structured JSON
    according to a user-defined schema. Generates summaries at each step
    and produces a combined summary for retrieval.

    Supports two modes:
    - Text mode (default): Process extracted text with token-based windows
    - Image mode (use_images=True): Process page images with page-based windows
    """
    from agentic.knowledge.indexing import Doc2JSONAlgorithm
    from agentic.knowledge.model_config import (
        DOC2JSON_DEFAULT_PAGES_PER_WINDOW,
        DOC2JSON_DEFAULT_WINDOW_OVERLAP,
        DOC2JSON_DEFAULT_WINDOW_SIZE,
        DOC2JSON_EMBEDDING_MODEL,
        DOC2JSON_EXTRACTION_MODEL,
        DOC2JSON_USE_IMAGES,
    )
    from agentic.knowledge.models import IndexingConfig

    extraction_model = indexing_config.get("extraction_model", DOC2JSON_EXTRACTION_MODEL)
    embedding_model = indexing_config.get("embedding_model", DOC2JSON_EMBEDDING_MODEL)
    _check_model_names(extraction_model, embedding_model)
    window_size = indexing_config.get("window_size", DOC2JSON_DEFAULT_WINDOW_SIZE)
    window_overlap = indexing_config.get("window_overlap", DOC2JSON_DEFAULT_WINDOW_OVERLAP)
    json_schema = indexing_config.get("json_schema", {})
    use_images = indexing_config.get("use_images", DOC2JSON_USE_IMAGES)
    pages_per_window = indexing_config.get("pages_per_window", DOC2JSON_DEFAULT_PAGES_PER_WINDOW)

    if use_images and page_images:
        logger.info(
            f"Doc2JSON indexing (IMAGE MODE): model={extraction_model}, "
            f"embedding={embedding_model}, pages_per_window={pages_per_window}, "
            f"total_pages={len(page_images)}"
        )
    else:
        logger.info(
            f"Doc2JSON indexing (TEXT MODE): model={extraction_model}, "
            f"embedding={embedding_model}, window_size={window_size}, "
            f"window_overlap={window_overlap}, content_len={len(content)}"
        )

    if not json_schema:
        raise ValueError("doc2json strategy requires a json_schema in indexing_config")

    # Build config extra - include page_images if using image mode
    extra = {
        "extraction_model": extraction_model,
        "embedding_model": embedding_model,
        "json_schema": json_schema,
        "use_images": use_images,
    }
    if "reasoning_effort" in indexing_config:
        extra["reasoning_effort"] = indexing_config["reasoning_effort"]

    if use_images and page_images:
        extra["page_images"] = page_images
        extra["pages_per_window"] = pages_per_window
    else:
        extra["window_size"] = window_size
        extra["window_overlap"] = window_overlap

    config = IndexingConfig(
        strategy="doc2json",
        extra=extra,
    )

    algorithm = Doc2JSONAlgorithm()
    result = await algorithm.aindex(
        content=content,
        config=config,
        source_id=source_id,
    )

    logger.info(
        f"Doc2JSON extraction complete: {result.stats.get('window_count', 0)} windows, "
        f"{result.stats.get('input_tokens', 0)} input tokens"
    )

    # Store in doc2json_documents table
    store = Doc2JSONStore(
        db_session=db.session,
        knowledge_base_id=kb_id,
    )

    doc_id = store.store_doc2json_document(
        indexed_source_id=indexed_source_id,
        source_id=source_id,
        summary=result.combined_summary,
        summary_embedding=result.combined_summary_embedding,
        extracted_json=result.extracted_json,
        json_schema=result.json_schema,
        window_summaries=result.window_summaries,
        extraction_model=extraction_model,
        embedding_model=embedding_model,
        summary_tokens=result.stats.get("summary_tokens"),
        input_tokens=result.stats.get("input_tokens"),
        window_size=window_size,
        window_overlap=window_overlap,
        window_count=result.stats.get("window_count"),
    )

    # Ensure hnsw index exists for this embedding dimension
    if result.combined_summary_embedding:
        from ..services.base_vector_store import ensure_embedding_index

        ensure_embedding_index(db.session, AI_SCHEMA, len(result.combined_summary_embedding))

    stats = {
        "artifact_count": 1,
        "total_chars": len(content) if content else 0,
        "summary_chars": len(result.combined_summary),
        "summary_tokens": result.stats.get("summary_tokens", 0),
        "input_tokens": result.stats.get("input_tokens", 0),
        "window_count": result.stats.get("window_count", 0),
        "embedding_dim": len(result.combined_summary_embedding)
        if result.combined_summary_embedding
        else 0,
        "extraction_model": extraction_model,
        "embedding_model": embedding_model,
        "strategy": "doc2json",
        "doc_id": doc_id,
    }

    return stats


# Does an item table hold rows of this indexed source? graph_index rows are
# deleted through their ToC (the nodes cascade), so a ToC row counts too.
_SOURCE_ROWS_EXIST_SQL = {
    "chunks": (
        'SELECT EXISTS (SELECT 1 FROM "{schema}".chunks '
        "WHERE knowledge_base_id = :kb_id AND indexed_source_id = :is_id)"
    ),
    "full_documents": (
        'SELECT EXISTS (SELECT 1 FROM "{schema}".full_documents '
        "WHERE knowledge_base_id = :kb_id AND indexed_source_id = :is_id)"
    ),
    "graph_index_nodes": (
        'SELECT EXISTS (SELECT 1 FROM "{schema}".graph_index_nodes '
        "WHERE knowledge_base_id = :kb_id AND indexed_source_id = :is_id) "
        'OR EXISTS (SELECT 1 FROM "{schema}".graph_index_toc WHERE indexed_source_id = :is_id)'
    ),
}


def _clear_source_item_rows(session, knowledge_base_id, indexed_source_id, deleters) -> dict:
    """Delete one indexed source's rows from each item table, each in a transaction of its own.

    ``deleters`` maps an item table to the call that deletes the source's rows
    from it. Returns the ids deleted, per table, for the sparse index cleanup.

    Each table takes turns with a partition move on that table alone: its
    transaction takes only that table's move gate
    (``pg_bm25_index.hold_move_gate_shared``), before reading the ids it is
    about to delete, and commits before the next table's. And it takes the gate
    only when the table holds rows of the source, which a probe in a
    transaction of its own finds out first (a "no rows" answer is asked twice;
    see below): a move queued for a gate makes every
    later request for that gate wait behind it -- up to
    ``pg_bm25_index.MOVE_GATE_WAIT_SECONDS`` while a graph_index run keeps
    graph_index_nodes' gate -- and a chunk source has nothing there to wait
    for. The probe is one short read that commits at once, so it holds nothing
    into a move's lock tries.
    """
    removed: dict[str, list[str]] = {}
    for item_table, delete in deleters.items():
        params = {"kb_id": knowledge_base_id, "is_id": indexed_source_id}
        probe = _SOURCE_ROWS_EXIST_SQL[item_table].format(schema=AI_SCHEMA)
        has_rows = session.execute(text(probe), params).scalar()
        session.commit()
        if not has_rows:
            # Asked again, in a transaction of its own, before believing "no
            # rows". A probe planned while a move of this knowledge base held
            # DEFAULT for its ATTACH read the table's old layout (DEFAULT
            # only), waited for the move's commit, and then found the rows
            # gone from DEFAULT: the delete was skipped and the re-index
            # duplicated them. The first probe returns only after any such
            # move committed, and a knowledge base's partition of a table is
            # attached only once, so this one plans against the layout the
            # rows are in.
            has_rows = session.execute(text(probe), params).scalar()
            session.commit()
        if not has_rows:
            removed[item_table] = []
            continue
        pg_bm25_index.hold_move_gate_shared(session, item_table)
        removed[item_table] = [
            str(row[0])
            for row in session.execute(
                text(
                    f'SELECT id FROM "{AI_SCHEMA}".{item_table} '
                    "WHERE knowledge_base_id = :kb_id AND indexed_source_id = :is_id"
                ),
                params,
            ).fetchall()
        ]
        delete()
        session.commit()
    return removed


def _dispatch_page_visuals(kb: dict | None, knowledge_base_id: str, source_id: str) -> None:
    """Queue page classification for a source an auto-mode KB just indexed.

    Only for ``retrieval_config.context_mode == "auto"``: other modes never
    read the flags, and classification costs a model call per page. Pages
    already classified (the source is shared with another auto KB) are
    skipped by the task. Never raises: indexing has already succeeded.
    """
    retrieval_config = (kb or {}).get("retrieval_config")
    if not isinstance(retrieval_config, dict) or retrieval_config.get("context_mode") != "auto":
        return
    try:
        from .page_visuals import classify_source_page_visuals

        classify_source_page_visuals.delay(source_id, knowledge_base_id=knowledge_base_id)
    except Exception:
        logger.warning(
            "Failed to queue page classification of source %s for KB %s",
            source_id,
            knowledge_base_id,
            exc_info=True,
        )


def _run_index_body(
    *,
    knowledge_base_id: str,
    source_id: str,
    indexed_source_id: str,
    task_id: str,
    provider_keys: dict[str, str] | None,
    idempotency_action: str | None = None,
    idempotency_parts: list | None = None,
) -> dict:
    """Run an indexing pass for a row this task has already claimed.

    Split out of ``index_source`` at the post-claim boundary so the whole
    "clear old artifacts -> load content -> index -> commit" span is callable
    on its own. The caller must have won the claim first: this body always
    performs the artifact writes, and it is the ownership fence at the end --
    not the claim -- that decides whether they become durable.

    Raises whatever the indexing strategies raise; ``index_source`` owns the
    rollback-and-mark-failed handling.
    """
    import time as _time

    _body_t0 = _time.monotonic()

    kb = get_knowledge_base(knowledge_base_id)
    indexing_config = kb["indexing_config"]
    source = get_source(source_id)
    strategy = indexing_config.get("strategy", "chunk_embed")
    strategy_changed = False
    # Sparse-index ids superseded by this run. Collected before the deletes
    # below, applied only after the fenced commit -- see the side-effect block.
    chunk_ids_to_remove: list[str] = []
    fd_ids_to_remove: list[str] = []
    gi_ids_to_remove: list[str] = []
    # Side-effect inputs from the strategy run, kept out of `stats`.
    side: dict = {}

    if indexed_source_id:
        # Read old snapshot BEFORE overwriting to detect strategy changes
        old_snapshot = _get_indexed_source_snapshot(indexed_source_id)
        old_strategy = (old_snapshot or {}).get("strategy", "chunk_embed")
        strategy_changed = old_strategy != strategy

        update_indexed_source_config_snapshot(indexed_source_id, indexing_config)

        # Clean up all embeddings for this indexed source FIRST
        # (prevents search queries from finding embeddings with missing content)
        #
        # None of these deletes rides the fenced transaction below: each
        # commits on its own. So the destructive half of a re-index is durable
        # well before the fence decides anything -- only the INSERT side is
        # fenced. A task that then loses the fence rolls back what it wrote but
        # not what it deleted. Deliberate residual: losing the fence means a
        # sibling re-claimed the row and is re-indexing the same source, so the
        # artifacts are on their way back.
        db.session.execute(
            text(f"""
                DELETE FROM "{AI_SCHEMA}".embeddings
                WHERE indexed_source_id = :indexed_source_id
            """),
            {"indexed_source_id": indexed_source_id},
        )
        db.session.commit()

        # Delete artifacts from ALL strategy tables unconditionally, one item
        # table per transaction (see ``_clear_source_item_rows``), collecting
        # the ids for the sparse index cleanup after the fenced commit.
        store = PgVectorKnowledgeStore(
            db_session=db.session,
            knowledge_base_id=knowledge_base_id,
        )
        fd_store = FullDocumentStore(
            db_session=db.session,
            knowledge_base_id=knowledge_base_id,
            storage=get_storage(),
        )
        gi_store = GraphIndexStore(
            db_session=db.session,
            knowledge_base_id=knowledge_base_id,
        )
        removed_ids = _clear_source_item_rows(
            db.session,
            knowledge_base_id,
            indexed_source_id,
            {
                "chunks": lambda: asyncio.run(store.delete_chunks(indexed_source_id)),
                "full_documents": lambda: fd_store.delete_by_indexed_source(indexed_source_id),
                "graph_index_nodes": lambda: gi_store.delete_by_indexed_source(indexed_source_id),
            },
        )
        chunk_ids_to_remove = removed_ids["chunks"]
        fd_ids_to_remove = removed_ids["full_documents"]
        gi_ids_to_remove = removed_ids["graph_index_nodes"]

        pi_store = PageIndexStore(
            db_session=db.session,
            knowledge_base_id=knowledge_base_id,
        )
        pi_store.delete_by_indexed_source(indexed_source_id)

        d2j_store = Doc2JSONStore(
            db_session=db.session,
            knowledge_base_id=knowledge_base_id,
        )
        d2j_store.delete_by_indexed_source(indexed_source_id)
        # The matching sparse-index removals are deliberately NOT done here:
        # they would mutate a shared on-disk index before this run has proved
        # it owns the row, so a superseded task would strip the live index and
        # then roll its own DB writes back. They run after the fenced commit.

        logger.info(
            "Cleared all artifact tables for re-indexing (old_strategy=%s, new_strategy=%s)",
            old_strategy,
            strategy,
        )

    storage = get_storage()
    content = get_text_derivative_content(storage, source)

    use_images = strategy == "doc2json" and indexing_config.get("use_images", False)

    if not content:
        if use_images:
            logger.info(
                "No text derivative found — proceeding in image-only mode "
                "for doc2json strategy (source_id=%s)",
                source_id,
            )
            content = ""
        else:
            error_msg = "No text derivative found for source"
            logger.error(error_msg)
            # FENCED: this body only runs post-claim, but the row can still have
            # been re-claimed by a sibling since. An unfenced write here would
            # both bury that sibling's result and (via
            # update_indexed_source_status's celery_task_id column) hand
            # ownership to whatever value this task passed.
            _fenced_mark_failed(indexed_source_id, task_id, error_msg)
            return {"status": "error", "error": error_msg}

    if content:
        logger.info(f"Loaded text content: {len(content)} chars")

    # Extract page_texts from derivative metadata (available for PDF sources)
    page_texts = (
        None
        if strategy in _STRATEGIES_WITHOUT_PAGE_TEXTS
        else get_page_texts_from_derivative(source, storage=storage)
    )

    # Set the cost accumulator on this thread's context BEFORE the
    # strategy dispatch so each asyncio.run() snapshot below inherits
    # the same accumulator object.
    acc = init_accumulator()

    if strategy == "page_index":
        stats = asyncio.run(
            run_page_index_indexing(
                kb_id=knowledge_base_id,
                indexed_source_id=indexed_source_id,
                source_id=source_id,
                content=content,
                indexing_config=indexing_config,
                source_name=source["name"],
                page_texts=page_texts,
            )
        )
    elif strategy == "full_document":
        stats = asyncio.run(
            run_full_document_indexing(
                kb_id=knowledge_base_id,
                indexed_source_id=indexed_source_id,
                source_id=source_id,
                content=content,
                indexing_config=indexing_config,
                provider_keys=provider_keys,
            )
        )
    elif strategy == "graph_index":
        stats = asyncio.run(
            run_graph_index_indexing(
                kb_id=knowledge_base_id,
                indexed_source_id=indexed_source_id,
                source_id=source_id,
                content=content,
                indexing_config=indexing_config,
                source_name=source["name"],
                page_texts=page_texts,
                source=source,
                provider_keys=provider_keys,
            )
        )
    elif strategy == "doc2json":
        # Fetch page images if use_images mode is enabled
        page_images = None
        use_images = indexing_config.get("use_images", False)
        if use_images:
            page_images = get_page_images_from_derivative(source, storage=storage)
            if not page_images:
                logger.warning(
                    "use_images=True but no page images found for source %s, "
                    "falling back to text mode",
                    source_id,
                )

        stats = asyncio.run(
            run_doc2json_indexing(
                kb_id=knowledge_base_id,
                indexed_source_id=indexed_source_id,
                source_id=source_id,
                content=content,
                indexing_config=indexing_config,
                page_images=page_images,
            )
        )
    else:  # chunk_embed (default)
        auto_meta = source.get("auto_metadata", {})
        extraction_method = auto_meta.get("extraction_method")
        # For -via-pdf wrappers (txt, docx), use the underlying PDF
        # extraction method so the separator matches what was used to
        # join pages during extraction.
        if extraction_method and extraction_method.endswith("-via-pdf"):
            extraction_method = auto_meta.get("pdf_extraction_method", extraction_method)
        stats = asyncio.run(
            run_indexing(
                kb_id=knowledge_base_id,
                indexed_source_id=indexed_source_id,
                source_id=source_id,
                content=content,
                indexing_config=indexing_config,
                page_texts=page_texts,
                extraction_method=extraction_method,
                provider_keys=provider_keys,
                side_out=side,
            )
        )

    # Fenced commit: chunk/embedding inserts (uncommitted inside run_indexing)
    # + this status write are one transaction. If we lost ownership (a
    # spurious reconciler reset let a sibling re-claim), match 0 rows, roll
    # the whole transaction back, and exit WITHOUT any side effects.
    stats["llm_costs"] = acc.to_dict()
    matched = _fenced_mark_indexed(indexed_source_id, task_id, stats)
    if matched == 0:
        db.session.rollback()
        logger.info(
            "index_source: %s superseded before commit; this task's still-uncommitted "
            "writes were rolled back and no post-commit side effect ran -- the "
            "sparse-index removals, the chunk_embed sparse append, billing and "
            "enrichment are all gated on the fenced commit. The rollback covers "
            "chunk_embed only: page_index/graph_index/full_document/doc2json commit "
            "their artifact rows inside their own run functions, ahead of the fence, "
            "and graph_index/full_document write their sparse entries there too",
            indexed_source_id,
        )
        return {"status": "skipped", "reason": "superseded", "indexed_source_id": indexed_source_id}
    db.session.commit()

    # --- side effects: owner only, and only once a result is durably committed.
    # The status row is ALREADY committed as 'indexed', so an exception escaping
    # here would reach index_source's `except Exception` and relabel a
    # durably-correct row as 'failed'. Log and carry on instead, the way the
    # auto-enrichment block below already does.
    try:
        from ..services.base_vector_store import ensure_embedding_index
        from ..services.sparse_retrieval import SparseIndexStore

        # (1) hnsw index for this embedding dimension. It cannot live in the
        #     insert path: CREATE INDEX takes a ShareLock that conflicts with
        #     the RowExclusiveLock the uncommitted INSERTs hold.
        embedding_dim = side.get("embedding_dim")
        if embedding_dim:
            ensure_embedding_index(db.session, AI_SCHEMA, embedding_dim)
            db.session.commit()

        # (2) sparse index: the removals deferred out of the clear-and-reindex
        #     branch above, then the incremental append for the chunks this run
        #     just committed. Removals go first so the superseded ids are gone
        #     before the new ones land. Both now happen only for the owner and
        #     only after the commit, so no sparse entry can point at a chunk
        #     that was rolled back.
        # (3) this KB's own partial HNSW index, if the rows it just committed
        #     took it over the threshold (or the ones it removed took it under).
        #     Dispatched rather than built here for the same reason as (1) the
        #     other way round: CREATE INDEX CONCURRENTLY cannot run in a
        #     transaction at all, and it takes tens of seconds on a large
        #     knowledge base.
        #
        #     Deliberately NOT gated on this run having produced embeddings: a
        #     re-index to a strategy that stores none deletes every embedding
        #     this knowledge base had, which is precisely when its index has to
        #     be dropped. The dispatch decides for itself with a row count
        #     bounded at the threshold, so the cost of asking is the same
        #     either way.
        dispatch_per_kb_vector_index(knowledge_base_id)

        if _should_build_bm25_now(knowledge_base_id):
            sparse_store = SparseIndexStore(knowledge_base_id=knowledge_base_id)
            if chunk_ids_to_remove:
                sparse_store.remove_and_save(chunk_ids_to_remove, item_table="chunks")
            if fd_ids_to_remove:
                sparse_store.remove_and_save(fd_ids_to_remove, item_table="full_documents")
            if gi_ids_to_remove:
                sparse_store.remove_and_save(gi_ids_to_remove, item_table="graph_index_nodes")
            if side.get("bm25_documents"):
                sparse_store.add_and_save(
                    documents=side["bm25_documents"],
                    item_ids=side["chunk_ids"],
                    item_table="chunks",
                )
    except Exception:
        # Roll back so a failed ensure_embedding_index does not leave the
        # session unusable for the rest of the task. Hygiene only: nothing
        # below this point touches the session before its own try.
        db.session.rollback()
        logger.error(
            "index_source: post-commit side effect failed for %s; the indexed result "
            "stands (the sparse index may be stale until the next reindex)",
            indexed_source_id,
            exc_info=True,
        )

    # Bill the indexing action with the actual 1k-token quantity. The
    # billing-configured check now lives in the adapter (no-op when
    # unconfigured), so this is unconditional. The BILLED action is the
    # strategy-resolved indexing_<strategy>; the KEY action is whatever the
    # caller threaded (== billed action for single-index, literal "indexing"
    # for reindex/batch/watchdog — the split), reproducing the pre-port key.
    indexing_action = _resolve_indexing_action(strategy)
    actual_quantity = _quantity_from_stats(stats)
    # billing.charge never raises; ChargeOutcome reports outcome. A
    # post-success 402 is bounded over-serve.
    billing.charge(
        action=indexing_action,
        idempotency_action=idempotency_action,
        idempotency_parts=tuple(idempotency_parts or ()),
        ref_type="indexing",
        ref_id=str(indexed_source_id),
        quantity=actual_quantity,
        metadata={"strategy": strategy, "source_id": source_id},
    )

    # Auto-enrich if KB has an enrichment config
    try:
        from .enrichment import enrich_knowledge_base as _enrich_kb

        _enrich_config = db.session.execute(
            text(
                f'SELECT id FROM "{AI_SCHEMA}".enrichment_configs '
                f"WHERE knowledge_base_id = :kb_id AND status != 'enriching'"
            ),
            {"kb_id": knowledge_base_id},
        ).fetchone()
        if _enrich_config:
            # Full enrichment when strategy changed — TRUNCATEs stale metadata rows.
            # Incremental otherwise — only enriches newly created items.
            use_incremental = not strategy_changed
            # No idempotency key threaded: enrichment's per-batch charging is
            # gated by the billing port's ctx (per_batch_callback enabled by
            # default, ctx-gated when billing is off) — the old
            # child_enrich_idem sentinel was only a proxy for "billing
            # active", which the adapter now checks directly.
            _enrich_kb.delay(
                knowledge_base_id,
                incremental=use_incremental,
            )
            logger.info(
                "Triggered %s enrichment for KB %s",
                "incremental" if use_incremental else "full",
                knowledge_base_id,
            )
    except Exception:
        logger.warning(
            "Failed to trigger auto-enrichment for KB %s",
            knowledge_base_id,
            exc_info=True,
        )

    # An auto-mode KB shows a page as its image only when the page needs it:
    # classify this source's pages, on their own task (it never fails this
    # indexing; an unclassified page is shown as its image meanwhile).
    _dispatch_page_visuals(kb, knowledge_base_id, source_id)

    if strategy == "page_index":
        artifact_desc = (
            f"{stats.get('node_count', 0)} nodes, {stats.get('section_count', 0)} sections"
        )
    elif strategy == "graph_index":
        artifact_desc = (
            f"{stats.get('node_count', 0)} nodes, {stats.get('section_count', 0)} sections"
        )
    elif strategy == "full_document":
        artifact_desc = f"1 full document ({stats.get('summary_tokens', 0)} summary tokens)"
    elif strategy == "doc2json":
        artifact_desc = f"1 doc2json ({stats.get('window_count', 0)} windows, {stats.get('summary_tokens', 0)} summary tokens)"
    else:
        artifact_desc = f"{stats['artifact_count']} chunks"
    _body_total = _time.monotonic() - _body_t0
    logger.info(
        "index_source_timing task_id=%s total=%.2f strategy=%s",
        task_id,
        _body_total,
        strategy,
    )
    logger.info(f"Indexing complete for source {source_id}: {artifact_desc} created")

    return {
        "status": "success",
        "indexed_source_id": indexed_source_id,
        "source_id": source_id,
        "knowledge_base_id": knowledge_base_id,
        "stats": stats,
    }


# No max_retries/default_retry_delay: once it has claimed its row this task never
# calls self.retry; that budget is MAX_ATTEMPTS, spent through the claim's attempts
# counter. The one self.retry is for a transient database error BEFORE the claim,
# bounded by PRECLAIM_CONFLICT_MAX_RETRIES, where no attempt was spent.
@celery_app.task(bind=True)
@billing.task_context
def index_source(
    self,
    knowledge_base_id: str,
    source_id: str,
    indexed_source_id: str | None = None,
    provider_keys: dict[str, str] | None = None,
    billing_idempotency_key: str | None = None,
    billing_org_id: str | None = None,
    billing_project_id: str | None = None,
    idempotency_action: str | None = None,
    idempotency_parts: list | None = None,
):
    """
    Index a source into a knowledge base.

    Args:
        knowledge_base_id: The knowledge base UUID
        source_id: The source UUID
        indexed_source_id: Optional existing indexed_source ID (for re-indexing)
        provider_keys: Optional dict of provider→api_key for LLM/embedding calls
        billing_idempotency_key, billing_org_id, billing_project_id: VESTIGIAL —
            retained for deploy-compat only. Billing now flows through the
            billing port, which derives identity (org/project) from the adapter
            and builds the idempotency key from the threaded inputs below. An
            in-flight task enqueued before the port migration still carries
            these; keeping them avoids a TypeError on a cross-deploy retry.
        idempotency_action, idempotency_parts: caller-supplied inputs for the
            indexing charge's idempotency KEY. The two caller families use
            DIFFERENT schemes and index_source cannot recompute the key from
            its own args, so they are threaded here (org is added by the
            adapter): the single-index route keys on (indexing_action,
            indexed_source_id); the reindex fan-out / batch / watchdog paths key
            on the literal "indexing" namespace (+ indexed_source_id [+
            source_id]). The BILLED action is always the strategy-resolved
            indexing_<strategy>; only the KEY action may differ (the split).
            NEVER derived from self.request.id (which changes per retry →
            double-charge).

    Returns:
        Dict with indexing results or error info
    """
    task_id = self.request.id
    logger.info(
        f"Starting indexing task {task_id} for source {source_id} into KB {knowledge_base_id}"
    )
    # Did THIS task win the claim? Gates every terminal write in the handlers
    # below: a raise from before the claim means we never owned the row.
    claimed = False

    try:
        kb = get_knowledge_base(knowledge_base_id)
        if not kb:
            error_msg = f"Knowledge base {knowledge_base_id} not found — it may have been deleted from ai.knowledge_bases. Verify it exists before re-indexing."
            # After a pre-claim retry the KB being gone is the expected end of the
            # delete that caused it, not an error worth paging on.
            (logger.info if self.request.retries else logger.error)(error_msg)
            if indexed_source_id:
                _mark_indexed_source_failed(indexed_source_id, error_msg)
            return {"status": "error", "error": error_msg}

        source = get_source(source_id)
        if not source:
            error_msg = f"Source {source_id} not found — it may have been deleted from ai.sources. Remove it from the knowledge base and re-add it."
            logger.error(error_msg)
            if indexed_source_id:
                _mark_indexed_source_failed(indexed_source_id, error_msg)
            return {"status": "error", "error": error_msg}

        if source["extraction_status"] != "extracted":
            error_msg = (
                f"Source must be extracted first. Current status: {source['extraction_status']}"
            )
            logger.error(
                f"Source {source_id} not extracted yet (status: {source['extraction_status']})"
            )
            if indexed_source_id:
                _mark_indexed_source_failed(indexed_source_id, error_msg)
            return {
                "status": "error",
                "error": error_msg,
            }

        # Early exit if already cancelled (handles race where cancel arrives before task starts)
        if indexed_source_id:
            current_status = db.session.execute(
                text(f'SELECT index_status FROM "{AI_SCHEMA}".indexed_sources WHERE id = :id'),
                {"id": indexed_source_id},
            ).scalar()
            if current_status == "cancelled":
                logger.info(f"Indexed source {indexed_source_id} already cancelled, skipping")
                return {"status": "cancelled", "source_id": source_id}

        if indexed_source_id is None:
            # Get or create indexed_source record
            result = db.session.execute(
                text(f"""
                    SELECT id FROM "{AI_SCHEMA}".indexed_sources
                    WHERE knowledge_base_id = :kb_id AND source_id = :source_id
                """),
                {"kb_id": knowledge_base_id, "source_id": source_id},
            )
            row = result.fetchone()
            if row:
                indexed_source_id = str(row[0])
            else:
                logger.error("indexed_source_id not provided and record not found")
                return {"status": "error", "error": "indexed_source record not found"}

        claimed_attempts = _claim_indexed_source(indexed_source_id, task_id)
        if claimed_attempts is None:
            # A sibling already claimed this row, or it's terminal. This is a
            # redundant duplicate (redelivery / reconciler re-dispatch); exit before
            # any destructive or externally-visible work so a task storm is a
            # no-op, not data loss or an OOM.
            logger.info(
                "index_source: %s not claimable (superseded or terminal); skipping",
                indexed_source_id,
            )
            return {
                "status": "skipped",
                "reason": "not_claimable",
                "indexed_source_id": indexed_source_id,
            }
        claimed = True

        return _run_index_body(
            knowledge_base_id=knowledge_base_id,
            source_id=source_id,
            indexed_source_id=indexed_source_id,
            task_id=task_id,
            provider_keys=provider_keys,
            idempotency_action=idempotency_action,
            idempotency_parts=idempotency_parts,
        )

    except SoftTimeLimitExceeded:
        logger.warning(
            f"Indexing cancelled/timed out for source {source_id} in knowledge base {knowledge_base_id}"
        )
        db.session.rollback()
        if indexed_source_id:
            # Check if cancelled by user (cancel endpoint sets status before revoking)
            current = db.session.execute(
                text(f'SELECT index_status FROM "{AI_SCHEMA}".indexed_sources WHERE id = :id'),
                {"id": indexed_source_id},
            ).scalar()
            if current == "cancelled":
                return {"status": "cancelled", "source_id": source_id}
            if claimed:
                _fenced_mark_failed(indexed_source_id, task_id, "Indexing timed out")
            else:
                _log_unclaimed_failure(indexed_source_id)
        return {
            "status": "error",
            "source_id": source_id,
            "knowledge_base_id": knowledge_base_id,
            "error": "Indexing timed out",
        }

    except StorageError as e:
        # No `claimed` guard and no `if indexed_source_id`: every storage call
        # lives inside _run_index_body, which only runs post-claim with a
        # resolved id. The checks above it are pure DB reads. Both writes inside
        # the handler are fenced anyway, so a pre-claim raise would be a no-op.
        logger.error("Storage error during indexing of %s", source_id, exc_info=True)
        status = e.reported_status if e.reported_status is not None else "no answer"
        _handle_storage_error(
            knowledge_base_id=knowledge_base_id,
            source_id=source_id,
            indexed_source_id=indexed_source_id,
            task_id=task_id,
            provider_keys=provider_keys,
            idempotency_action=idempotency_action,
            idempotency_parts=idempotency_parts,
            cause=f"storage error {status}",
            countdown_per_attempt=STORAGE_REQUEUE_COUNTDOWN_S,
        )
        return {"status": "retrying_or_failed", "source_id": source_id}

    except DerivativeUnreadableError as e:
        # Same post-claim reasoning as above. Asking Storage again cannot
        # help, so fail now with the reason rather than spend the attempts.
        logger.error("Indexing of %s cannot read a derivative: %s", source_id, e)
        db.session.rollback()
        _fenced_mark_failed(indexed_source_id, task_id, str(e))
        return {
            "status": "error",
            "source_id": source_id,
            "knowledge_base_id": knowledge_base_id,
            "error": str(e),
        }

    except Exception as exc:
        if (
            claimed
            and indexed_source_id
            and (pg_bm25_index.is_partition_move_race(exc) or pg_bm25_index.is_lock_conflict(exc))
        ):
            # This KB's rows were being moved into its own partition while this
            # run wrote them (SQLSTATE 23514 from the partition constraint or
            # the move's temporary check), or this run lost a deadlock or lock
            # timeout (40P01, 55P03) to another transaction -- a move holding
            # the item table, typically. Nothing is wrong with the source:
            # re-queue it within the attempts bound instead of failing it.
            sqlstate = getattr(getattr(exc, "orig", None), "sqlstate", None)
            logger.warning(
                "Indexing of source %s in KB %s hit %s (SQLSTATE %s); retried in %d s while "
                "attempts remain: %s",
                source_id,
                knowledge_base_id,
                {"23514": "a partition move race", "40P01": "a deadlock"}.get(
                    sqlstate, "a lock conflict"
                ),
                sqlstate,
                MOVE_CONFLICT_REQUEUE_COUNTDOWN_SECONDS,
                pg_bm25_index.first_error_line(exc),
            )
            if pg_bm25_index.is_partition_move_race(exc):
                # A move check left on DEFAULT by a move that could not drop
                # it would refuse every retry too. Roll back first: this
                # session's failed write still holds a lock on DEFAULT.
                db.session.rollback()
                pg_bm25_index.clear_move_check_after_refusal(db.engine, exc)
            _handle_storage_error(
                knowledge_base_id=knowledge_base_id,
                source_id=source_id,
                indexed_source_id=indexed_source_id,
                task_id=task_id,
                provider_keys=provider_keys,
                idempotency_action=idempotency_action,
                idempotency_parts=idempotency_parts,
                cause="writes kept racing a partition move or losing a lock conflict",
                countdown=MOVE_CONFLICT_REQUEUE_COUNTDOWN_SECONDS,
            )
            return {"status": "retrying_or_failed", "source_id": source_id}
        if not claimed and pg_bm25_index.is_transient_db_error(exc):
            # Stopped before the claim by contention (a knowledge base being
            # deleted, typically), a cancelled statement or a lost connection:
            # nothing about the source. Run again rather than strand the row in
            # 'pending', which nothing else picks up.
            return _retry_unclaimed(
                self,
                exc,
                knowledge_base_id=knowledge_base_id,
                source_id=source_id,
                indexed_source_id=indexed_source_id,
            )
        logger.error(f"Indexing failed for source {source_id}", exc_info=True)
        db.session.rollback()  # Discard partial indexing data
        if indexed_source_id:
            if claimed:
                _fenced_mark_failed(indexed_source_id, task_id, traceback.format_exc())
            else:
                _log_unclaimed_failure(indexed_source_id)

        return {
            "status": "error",
            "source_id": source_id,
            "knowledge_base_id": knowledge_base_id,
            "error": traceback.format_exc(),
        }


@celery_app.task(bind=True, max_retries=3, default_retry_delay=60)
@billing.no_billing_context
def reindex_knowledge_base(
    self,
    knowledge_base_id: str,
    provider_keys: dict[str, str] | None = None,
    billing_org_id: str | None = None,
    billing_project_id: str | None = None,
):
    """
    Re-index all sources in a knowledge base.

    Args:
        knowledge_base_id: The knowledge base UUID
        provider_keys: Optional dict of provider→api_key to forward to sub-tasks
        billing_org_id, billing_project_id: VESTIGIAL — retained for deploy-compat
            only. Each child ``index_source`` now receives the key inputs
            (``idempotency_action`` / ``idempotency_parts``) directly; identity
            comes from the billing adapter, so these are no longer used.

    Returns:
        Dict with summary of indexing results
    """
    task_id = self.request.id
    logger.info(f"Starting full re-index task {task_id} for KB {knowledge_base_id}")

    try:
        result = db.session.execute(
            text(f"""
                SELECT id, source_id
                FROM "{AI_SCHEMA}".indexed_sources
                WHERE knowledge_base_id = :kb_id
            """),
            {"kb_id": knowledge_base_id},
        )

        indexed_sources = [(str(row[0]), str(row[1])) for row in result]

        if not indexed_sources:
            logger.info(f"No sources to re-index for KB {knowledge_base_id}")
            return {"status": "success", "reindexed": 0}

        logger.info(f"Re-indexing {len(indexed_sources)} sources")

        for idx_source_id, source_id in indexed_sources:
            # Key each child on the literal "indexing" namespace + the
            # (idx_source_id, source_id) pair — deterministic per indexed_source
            # so retries of THIS child share the same key (idempotent), while a
            # fresh reindex run bills again. The adapter adds org_id; the child
            # BILLS the strategy-resolved indexing_<strategy> (the split).
            index_source.delay(
                knowledge_base_id=knowledge_base_id,
                source_id=source_id,
                indexed_source_id=idx_source_id,
                provider_keys=provider_keys,
                idempotency_action="indexing",
                idempotency_parts=[idx_source_id, source_id],
            )

        return {
            "status": "success",
            "queued": len(indexed_sources),
            "knowledge_base_id": knowledge_base_id,
        }

    except Exception:
        logger.error(f"Re-index failed for KB {knowledge_base_id}", exc_info=True)
        return {
            "status": "error",
            "knowledge_base_id": knowledge_base_id,
            "error": traceback.format_exc(),
        }


def _restore_indexed_status(
    knowledge_base_id: str, indexed_source_id: str | None, task_id: str
) -> None:
    """Restore 'indexed' on the rows THIS reenrich marked, and only those.

    Fenced on ``celery_task_id``. Scoping on ``index_status = 'indexing'``
    alone is not enough: that also matches rows a concurrent index_source task
    legitimately owns, and restoring those would declare a run finished that is
    still in flight -- or, on the KB-wide path, declare a source indexed that
    was only ever queued.

    The mark writes this task's id, so the fence is exact both ways: rows we did
    not mark are left alone, and a row since taken over by someone else no
    longer matches.
    """
    sql = f"""
        UPDATE "{AI_SCHEMA}".indexed_sources
        SET index_status = 'indexed', celery_task_id = NULL
        WHERE knowledge_base_id = :kb_id
          AND index_status = 'indexing'
          AND celery_task_id = :tid
    """ + (" AND id = :id" if indexed_source_id else "")
    params = {"kb_id": knowledge_base_id, "tid": task_id}
    if indexed_source_id:
        params["id"] = indexed_source_id
    # Through the helper: every caller is an early-exit path inside the task's
    # own error handling, where a raise here would replace the real failure
    # with this one.
    commit_scoped_write(sql, params, what="reenrich early-exit restore")


@celery_app.task(bind=True, max_retries=2, default_retry_delay=120)
@billing.task_context
def reenrich_graph_references(
    self,
    knowledge_base_id: str,
    retry_failed: bool = False,
    indexed_source_id: str | None = None,
    provider_keys: dict[str, str] | None = None,
    billing_idempotency_key: str | None = None,
    billing_org_id: str | None = None,
    billing_project_id: str | None = None,
):
    """Re-run graph reference enrichment (Stage 2) and re-embed (Stage 3) for a graph_index KB.

    This is a lighter-weight alternative to full reindex when only enrichment
    partially failed. Skips Stage 1 (ToC building) entirely.

    Args:
        knowledge_base_id: The knowledge base UUID.
        retry_failed: When True, only re-enrich nodes with enrichment_error set.
        indexed_source_id: When set, only process nodes belonging to this source.
        provider_keys: Unused after #437 (kept for backward compatibility).
        billing_idempotency_key, billing_org_id, billing_project_id: VESTIGIAL —
            retained for deploy-compat only. Per-batch graph charging now flows
            through the billing port (``billing.per_batch_callback``), which is
            enabled by default and ctx-gated by the adapter; these params are no
            longer read.
    """
    task_id = self.request.id
    logger.info(
        "Starting graph re-enrichment task %s for KB %s (retry_failed=%s)",
        task_id,
        knowledge_base_id,
        retry_failed,
    )

    try:
        kb = get_knowledge_base(knowledge_base_id)
        if not kb:
            _restore_indexed_status(knowledge_base_id, indexed_source_id, self.request.id)
            return {"status": "error", "error": "Knowledge base not found"}

        indexing_config = kb["indexing_config"]
        strategy = indexing_config.get("strategy", "chunk_embed")
        if strategy != "graph_index":
            _restore_indexed_status(knowledge_base_id, indexed_source_id, self.request.id)
            return {
                "status": "error",
                "error": f"Re-enrichment is only supported for graph_index strategy, got '{strategy}'",
            }

        from agentic.knowledge.embedder import LiteLLMEmbedder
        from agentic.knowledge.model_config import (
            GRAPHINDEX_EMBEDDING_MODEL,
            GRAPHINDEX_ENRICHMENT_MODEL,
        )

        from ..services.base_vector_store import ensure_embedding_index
        from ..services.graph_enricher import enrich_referenced_nodes

        enrichment_model = indexing_config.get("enrichment_model", GRAPHINDEX_ENRICHMENT_MODEL)
        embedding_model = indexing_config.get("embedding_model", GRAPHINDEX_EMBEDDING_MODEL)
        _check_model_names(enrichment_model, embedding_model)

        store = GraphIndexStore(
            db_session=db.session,
            knowledge_base_id=knowledge_base_id,
        )

        tocs = store.get_tocs()
        if not tocs:
            _restore_indexed_status(knowledge_base_id, indexed_source_id, self.request.id)
            return {
                "status": "success",
                "toc_count": 0,
                "reference_count": 0,
                "nodes_embedded": 0,
                "errors": [],
            }

        graph_batch_cb = billing.per_batch_callback(
            config_id=str(indexed_source_id) if indexed_source_id else knowledge_base_id,
            action="indexing_graphindex",
        )

        # C1 (#445): collapse per-ToC asyncio.run calls into ONE event loop.
        # The old pattern (2 asyncio.run per ToC) created a new event loop per
        # iteration, which churns LiteLLM's global LoggingWorker queue — the
        # inferred OOM vector for healthy-balance large runs.
        async def _run_all_tocs() -> tuple[int, int, list[str]]:
            refs_total, embedded_total, errs = 0, 0, []

            # C2 (#445): propagate 402-abort across ToCs. When graph_batch_cb
            # returns "abort" (per-batch 402), enrich_referenced_nodes breaks its
            # own internal batch loop but returns normally — _run_all_tocs would
            # otherwise continue into Stage 3 re-embed for the current ToC and
            # then proceed through all remaining ToCs, each issuing another 402.
            # Wrap graph_batch_cb in a closure that records the abort decision so
            # we can break after Stage 2 completes for the triggering ToC.
            aborted = {"flag": False}
            _on_batch = None
            if graph_batch_cb is not None:

                def _on_batch(batch_ok, batch_item_ids):
                    decision = graph_batch_cb(batch_ok, batch_item_ids)
                    if decision == "abort":
                        aborted["flag"] = True
                    return decision

            for toc in tocs:
                toc_id = toc["id"]

                # === Stage 2: Reference enrichment ===
                ref_results, enrichment_errors = await enrich_referenced_nodes(
                    db_session=db.session,
                    knowledge_base_id=knowledge_base_id,
                    toc_id=toc_id,
                    model=enrichment_model,
                    retry_failed=retry_failed,
                    indexed_source_id=indexed_source_id,
                    api_key=None,
                    reasoning_effort=indexing_config.get("enrichment_reasoning_effort"),
                    on_batch_complete=_on_batch,
                )
                refs_total += sum(len(v) for v in ref_results.values())
                errs.extend(enrichment_errors)

                # If billing returned 402, stop the job: skip Stage 3 for this
                # ToC and do not process any remaining ToCs. Already-committed
                # enrichment results for this ToC remain committed.
                if aborted["flag"]:
                    logger.warning(
                        "Graph re-enrichment aborted (billing 402) — stopping after toc %s; "
                        "skipping re-embed and remaining ToCs for kb=%s",
                        toc_id,
                        knowledge_base_id,
                    )
                    break

                # === Stage 3: Re-embed nodes (changed references affect embedding text) ===
                all_nodes = store.get_all_nodes_for_toc(toc_id)
                if indexed_source_id:
                    all_nodes = [
                        n for n in all_nodes if str(n.get("indexed_source_id")) == indexed_source_id
                    ]
                if not all_nodes:
                    continue

                node_title_map = {n["node_id"]: n.get("title", "") for n in all_nodes}
                embedder = LiteLLMEmbedder(model=embedding_model)

                embed_inputs = []
                node_ids_ordered = []
                for node in all_nodes:
                    meta = node.get("meta") or {}
                    title = node.get("title", "")
                    summary = meta.get("summary", "")
                    referenced = meta.get("referenced_nodes", [])

                    parts = []
                    if title:
                        parts.append(title)
                    if summary:
                        parts.append(summary)
                    if referenced:
                        ref_titles = [node_title_map.get(r, r) for r in referenced]
                        parts.append(f"References: {', '.join(ref_titles)}")

                    embed_text = "\n".join(parts) if parts else (node.get("text") or "")[:500]
                    embed_inputs.append(embed_text)
                    node_ids_ordered.append(node["node_id"])

                embeddings = await embedder.aembed_batch(embed_inputs)

                if len(embeddings) != len(node_ids_ordered):
                    raise ValueError(
                        f"Embedding count mismatch: got {len(embeddings)} embeddings "
                        f"for {len(node_ids_ordered)} nodes"
                    )

                for nid, emb in zip(node_ids_ordered, embeddings):
                    store.update_node_embedding(toc_id, nid, emb, embedding_model=embedding_model)

                if embeddings:
                    ensure_embedding_index(db.session, AI_SCHEMA, len(embeddings[0]))

                embedded_total += len(embeddings)

            return refs_total, embedded_total, errs

        total_refs, total_embedded, all_errors = asyncio.run(_run_all_tocs())

        # C4 (#445): read-only probe of LiteLLM's global LoggingWorker queue —
        # the inferred OOM vector. Converts "inferred" -> "observable" at ~0 risk.
        # Fully guarded: a renamed/missing internal must never fail the task.
        try:
            from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

            _q = getattr(GLOBAL_LOGGING_WORKER, "_queue", None)
            _max = getattr(GLOBAL_LOGGING_WORKER, "max_queue_size", 0)
            if _q is not None and _max and _q.qsize() > 0.5 * _max:
                logger.warning(
                    "LITELLM_LOGGING_WORKER_QUEUE_HIGH qsize=%d maxsize=%d kb=%s — "
                    "candidate #445 OOM vector; if this fires on a healthy-balance run, "
                    "escalate to the D2 LoggingWorker patch.",
                    _q.qsize(),
                    _max,
                    knowledge_base_id,
                    extra={"alert": "litellm_logging_worker_queue_high"},
                )
        except Exception:
            pass

        db.session.commit()

        # Update config snapshot and restore status to "indexed" -- on the rows
        # THIS reenrich marked, and only those.
        #
        # Selecting every row in the KB was the write that turned an over-broad
        # mark into silent corruption: a source merely queued, or one a live
        # index_source task was still working on, got stamped 'indexed' here
        # regardless of whether it had ever been indexed.
        #
        # ONE fenced UPDATE, not a fenced SELECT feeding unfenced writes. The
        # first version of this fix read the owned ids and then drove
        # update_indexed_source_*() per row -- and those helpers are unfenced
        # and commit. The predicate was therefore evaluated once, at SELECT
        # time, and the writes landed unconditionally afterwards: anything that
        # took the row in between got its status and config overwritten by us.
        # A fence that is only consulted before the write is not a fence.
        #
        # Doing it as a single statement makes the predicate and the write
        # atomic, and collapses N commits into one.
        restored = commit_scoped_write(
            f"""
                UPDATE "{AI_SCHEMA}".indexed_sources
                SET index_status = 'indexed',
                    indexing_config_snapshot = CAST(:cfg AS jsonb),
                    error_message = NULL,
                    celery_task_id = NULL
                WHERE knowledge_base_id = :kb_id
                  AND index_status = 'indexing'
                  AND celery_task_id = :tid
            """
            + (" AND id = :id" if indexed_source_id else ""),
            (
                {
                    "kb_id": knowledge_base_id,
                    "tid": self.request.id,
                    "cfg": json.dumps(indexing_config),
                    "id": indexed_source_id,
                }
                if indexed_source_id
                else {
                    "kb_id": knowledge_base_id,
                    "tid": self.request.id,
                    "cfg": json.dumps(indexing_config),
                }
            ),
            what="reenrich completion restore",
        )
        logger.info(
            "Graph re-enrichment restored 'indexed' on %d row(s) it owned for KB %s",
            restored,
            knowledge_base_id,
        )

        logger.info(
            "Graph re-enrichment complete for KB %s: %d tocs, %d refs, %d embedded, %d errors",
            knowledge_base_id,
            len(tocs),
            total_refs,
            total_embedded,
            len(all_errors),
        )

        return {
            "status": "success",
            "knowledge_base_id": knowledge_base_id,
            "toc_count": len(tocs),
            "reference_count": total_refs,
            "nodes_embedded": total_embedded,
            "errors": all_errors,
        }

    except StorageError as e:
        logger.warning(
            "Storage error during re-enrichment for KB %s, retrying",
            knowledge_base_id,
            exc_info=True,
        )
        db.session.rollback()
        raise self.retry(exc=e) from e

    except Exception:
        logger.error(
            "Graph re-enrichment failed for KB %s",
            knowledge_base_id,
            exc_info=True,
        )
        db.session.rollback()
        # Restore status so sources don't stay stuck at "indexing"
        try:
            _restore_indexed_status(knowledge_base_id, indexed_source_id, self.request.id)
        except Exception:
            logger.warning(
                "Failed to restore index_status after re-enrichment error for KB %s",
                knowledge_base_id,
                exc_info=True,
            )
        return {
            "status": "error",
            "knowledge_base_id": knowledge_base_id,
            "error": traceback.format_exc(),
        }


# No max_retries/default_retry_delay: this task never calls self.retry, so
# they only suggested a retry policy that does not exist.
@celery_app.task(bind=True)
@billing.no_billing_context
def build_bm25_for_kb(self, kb_id: str) -> dict:
    """One-shot BM25 rebuild for a KB.

    Walks the appropriate item table for the KB's strategy, accumulates
    documents in-memory, and atomically replaces the on-disk BM25 index
    via SparseIndexStore.rebuild_from_scratch.

    Note: all documents are accumulated in-memory before the rebuild
    call. At current corpus sizes (~200k items per KB) this is
    acceptable; for million-item KBs a streaming rebuild path will
    be needed (tracked separately).
    """
    kb = _fetch_kb_for_bm25_build(kb_id)
    # Deliberately the same default as search_knowledge_base: a config with no
    # "strategy" key is searched as chunk_embed, so it is built as one.
    strategy = kb["indexing_config"].get("strategy", "chunk_embed")
    item_table = _STRATEGY_TO_ITEM_TABLE.get(strategy)
    if item_table is None:
        raise ValueError(
            f"Strategy '{strategy}' for KB {kb_id} does not support BM25 rebuild "
            f"(supported: {sorted(_STRATEGY_TO_ITEM_TABLE)})"
        )

    documents: list[str] = []
    item_ids: list[str] = []
    for batch in _iter_items_for_kb_bm25(kb_id, item_table, batch_size=10_000):
        for item in batch:
            documents.append(item["text"])
            item_ids.append(item["id"])

    sparse_store = SparseIndexStore(knowledge_base_id=kb_id)
    sparse_store.rebuild_from_scratch(
        documents=documents,
        item_ids=item_ids,
        item_table=item_table,
    )
    logger.info(
        "build_bm25_for_kb done: kb=%s item_table=%s item_count=%d",
        kb_id,
        item_table,
        len(item_ids),
    )
    return {"item_table": item_table, "item_count": len(item_ids)}


# Retry budget for the pg_search index tasks. Their retryable failures are
# contention -- another move holding the item table's build lock, a
# lock_timeout, a deadlock -- and interruptions: a cancelled statement, a lost
# connection, a failed concurrent bm25 build. A few spaced-out attempts cover a
# burst of builds (a rollout dispatches one per KB) without retrying for ever.
PG_BM25_TASK_MAX_RETRIES = 6


def _pg_bm25_retry_countdown(retries: int) -> int:
    """30 s, 60 s, 120 s ... capped at 10 min, each stretched by up to 25 %.

    The jitter spreads the retries of builds that lost to the same move, so
    they do not all wake at once.
    """
    base = min(30 * (2**retries), 600)
    return int(base * random.uniform(1.0, 1.25))


def _outcome_bind():
    """The engine outcomes are recorded through, or None outside an app."""
    try:
        return db.engine
    except Exception:
        return None


# The recorded reason for an automatic build that found rows to move.
ROW_MOVE_NOT_ALLOWED_REASON = (
    "not built yet: the knowledge base has rows in the item table's shared DEFAULT "
    "partition, and moving them into its own partition blocks writes to the whole table "
    "for the length of the move, so only an operator starts it: POST /build-bm25. Until "
    "then keyword search keeps the path it uses now"
)

# What each skip reason ``ensure_bm25_index`` returns means, for the record.
_SKIP_REASON_TEXT = {
    "extension_absent": "the pg_search extension is not installed in this database",
    "kb_not_found": "the knowledge base no longer exists",
    "retrieval_method": "the knowledge base's retrieval method runs no keyword search",
    "strategy": "the knowledge base's indexing strategy keeps no keyword text",
    "table_not_partitioned": (
        "the item table is not partitioned by knowledge base yet; the service's database "
        "migrations have not reached it"
    ),
    "default_partition_absent": (
        "the item table has no DEFAULT partition to move this knowledge base's rows from, "
        "which the service's migrations create; the database schema is not what this "
        "service expects"
    ),
}


def skip_reason_text(reason: str | None) -> str:
    """The recorded reason for a build ``ensure_bm25_index`` skipped, in words."""
    return f"not built: {_SKIP_REASON_TEXT.get(reason or '', 'skipped by the service')}"


# What each step a move or build reports was doing, for a failure's reason.
MOVE_STEP_DESCRIPTIONS = {
    "prepare": "preparing the knowledge base's partition",
    "move gate": "waiting for indexing on the item table to pause",
    "pre-flight check of DEFAULT": "checking that the item table could be locked",
    "parent lock": "holding writes to the item table off",
    "referenced tables": (
        "locking the tables the partition's foreign keys reference "
        "(knowledge_bases, sources, indexed_sources)"
    ),
    "check on DEFAULT": "fencing the knowledge base's rows in the shared DEFAULT partition",
    "fence": "fencing the knowledge base's rows in the shared DEFAULT partition",
    "DEFAULT lock": "locking the shared DEFAULT partition",
    "copy": "copying the rows into the partition",
    "delete from DEFAULT": "deleting the moved rows from the shared DEFAULT partition",
    "validate the check on DEFAULT": (
        "checking that no row of the knowledge base was left in the shared DEFAULT partition"
    ),
    "validate": "checking that the shared DEFAULT partition holds no row of the knowledge base",
    "key, unique indexes and foreign keys": "adding the partition's key and foreign keys",
    "indexes, keys and attach": "adding the partition's indexes and keys and attaching it",
    "attach": "attaching the partition",
    "mirror settings": "copying the table's grants and row-level security to the partition",
    "commit": "committing the move",
    "detach": "detaching the partition",
}


def _sqlstate_name(sqlstate: str) -> str:
    try:
        import psycopg.errors

        name = psycopg.errors.lookup(sqlstate).__name__
    except Exception:
        return "database error"
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def _bm25_failure_reason(exc: BaseException) -> str:
    """A short, client-safe reason for a failed move or build: no SQL, no query text.

    Says what was being done in words (``MOVE_STEP_DESCRIPTIONS``), never an
    internal step name or a bare SQLSTATE, and keeps the instructions of an
    error written for a person (``PartitionMoveRefused``).
    """
    step = getattr(exc, "bm25_move_step", None)
    at = f" while {MOVE_STEP_DESCRIPTIONS.get(step, 'moving or building')}" if step else ""
    log = "; the worker log has the details"
    if isinstance(exc, pg_bm25_index.PartitionBuildInProgress):
        return "another partition build on the item table is in progress; retried automatically"
    if isinstance(exc, pg_bm25_index.Bm25IndexBuildFailed):
        return (
            "the concurrent bm25 index build failed inside pg_search, likely the bug fixed by "
            "paradedb/paradedb#6211 (check the Postgres image); the next attempt rebuilds it"
        )
    if isinstance(exc, pg_bm25_index.PartitionMoveRefused):
        return f"stopped{at}: {pg_bm25_index.first_error_line(exc)}"
    sqlstate = getattr(getattr(exc, "orig", exc), "sqlstate", None)
    if pg_bm25_index.is_lock_conflict(exc):
        holders = [h for h in getattr(exc, "bm25_lock_holders", None) or [] if h.get("granted")]
        kind = "a deadlock" if sqlstate == "40P01" else "gave up waiting for a lock"
        head = f"lost {kind}{at}" if sqlstate == "40P01" else f"{kind}{at}"
        # Graph indexing holds graph_index_nodes' move gate for a whole run.
        why = (
            "; a graph_index source is indexing into this table, and the move retries after it"
            if step == "move gate" and getattr(exc, "bm25_item_table", None) == "graph_index_nodes"
            else ""
        )
        if holders:
            oldest = max(holders, key=lambda h: h.get("xact_seconds") or 0)
            return (
                f"{head}, held by another transaction "
                f"(pid {oldest.get('pid')}, open {oldest.get('xact_seconds')} s){why}"
            )
        return f"{head}{why}"
    if sqlstate == "57014":
        return f"cancelled by a statement timeout{at}; retried automatically"
    if pg_bm25_index.is_connect_failure(exc):
        return f"could not connect to the database{at}; retried automatically"
    if getattr(exc, "connection_invalidated", False) or (sqlstate or "").startswith(("08", "57P")):
        return f"lost the database connection{at}; retried automatically"
    if sqlstate:
        return f"failed{at} with a database error ({_sqlstate_name(sqlstate)}, SQLSTATE {sqlstate}){log}"
    return f"failed{at} with an unexpected error ({type(exc).__name__}){log}"


def dispatch_partition_completion_at_start(engine) -> list[str]:
    """Start-up: dispatch an ensure for every knowledge base whose partition has work left.

    A worker killed after a move committed -- during a secondary index build or
    before its foreign keys were validated -- leaves a partition that serves
    keyword search but deletes a source's rows slowly, and nothing else comes
    back to it. The ensure is idempotent and moves no rows (the partition
    exists). Returns the knowledge base ids dispatched. Never raises.

    It runs at every start that runs the migrations, so a partition still
    being completed by a running ensure is dispatched again (the second run
    finds the index lock held and records ``building`` meanwhile). A future
    migration that adds a plain index to the DEFAULT partitions makes every
    partition pending at once: each start then dispatches one ensure per
    knowledge base, and those build the new index concurrently across workers.
    Add such an index to the attached partitions in the migration instead.
    """
    try:
        pending = pg_bm25_index.partitions_needing_completion(engine)
    except Exception:
        logger.warning("Could not look for unfinished BM25 partitions at start-up", exc_info=True)
        return []
    dispatched: list[str] = []
    for kb_id, _item_table in pending:
        if kb_id in dispatched:
            continue
        try:
            ensure_pg_bm25_index.delay(kb_id)
        except Exception:
            logger.warning(
                "Could not dispatch the completion of KB %s's partition at start-up",
                kb_id,
                exc_info=True,
            )
            continue
        dispatched.append(kb_id)
    if dispatched:
        logger.info("Dispatched the completion of unfinished BM25 partitions: %s", dispatched)
    return dispatched


def _retire_file_index(kb_id: str, item_table: str) -> None:
    """Delete a KB's bm25s file index once its own pg_search index is ready.

    Safe: with the partition in place search never reads the file (it falls
    back to the tsvector path) and indexing no longer maintains it, so all it
    holds is a copy of the keyword index frozen at the move. Best effort.
    """
    try:
        SparseIndexStore(knowledge_base_id=kb_id).delete_index(item_table=item_table)
    except Exception as exc:
        logger.warning(
            "Could not delete the retired bm25s file index of KB %s on %s: %s",
            kb_id,
            item_table,
            exc,
        )


@celery_app.task(bind=True, max_retries=PG_BM25_TASK_MAX_RETRIES)
@billing.no_billing_context
def ensure_pg_bm25_index(self, kb_id: str, allow_row_move: bool = False) -> dict:
    """Give this KB its own partition and pg_search BM25 index.

    Dispatched for a new knowledge base when it is created, from a PATCH only
    when that cannot move rows (the KB's partition already exists, or DEFAULT
    holds none of its rows), at start-up for a partition whose post-move work
    never finished, and by the operator's ``POST /build-bm25`` -- the only
    caller that passes ``allow_row_move=True``. Without it, a KB found with
    rows in DEFAULT is not moved -- not even when they are its own sources,
    indexed while this run waited or retried -- and the run records
    ``needs_build`` with a reason that points at ``POST /build-bm25``. With it,
    the first run for a KB with rows in DEFAULT moves them into a partition of
    its own, in one transaction: writes to the whole item table (every KB on
    it) wait for the move, and indexing on the table waits while the move
    queues for its gate -- see ``pg_bm25_index.create_partition`` for measured
    numbers -- while readers of DEFAULT wait a fraction of a second for each of
    its ACCESS EXCLUSIVE steps. A KB with no rows in DEFAULT is attached
    without holding writers. Later runs are cheap and idempotent. Returns the
    service's own outcome dict.

    Each run records its progress in ``ai.bm25_index_builds``: ``queued`` when
    it starts, then ``moving``, ``building`` and ``completing`` as the service
    reaches them, and ``ready``, ``retrying`` (with the reason), ``failed``,
    ``needs_build`` (only an operator may move the rows) or ``unavailable``
    (the server cannot build a bm25 index safely; see
    ``pg_bm25_index.concurrent_build_safety``). Retries, with jittered backoff
    up to ``PG_BM25_TASK_MAX_RETRIES``, on the failures
    ``is_transient_db_error`` accepts and while another build holds the item
    table; any other error, or the last retry, fails the run at ERROR.
    """
    attempt = self.request.retries + 1
    bind = _outcome_bind()
    resolved: dict = {}

    def record(status: str, reason: str | None = None) -> None:
        # Resolved again until it is known: a run that starts while the server
        # is unreachable must still record how it ends once it is back.
        if bind is None:
            return
        if resolved.get("item_table") is None:
            resolved["item_table"] = pg_bm25_index.keyword_item_table(bind, kb_id)
        if resolved["item_table"] is not None:
            record_bm25_build_outcome(bind, kb_id, resolved["item_table"], status, reason, attempt)

    def retry_or_give_up(reason: str, exc: BaseException | None):
        if self.request.retries >= self.max_retries:
            record("failed", reason)
            logger.error(
                "Giving up on the BM25 index build for KB %s after %d attempts: %s. Sessions "
                "holding or awaiting locks on the item table: %s. POST /build-bm25 to try again",
                kb_id,
                attempt,
                reason,
                getattr(exc, "bm25_lock_holders", None) or [],
            )
            return None
        countdown = _pg_bm25_retry_countdown(self.request.retries)
        record("retrying", reason)
        # throw=False: schedule the retry and hand back the exception, so the
        # log line follows the decision and precedes the raise.
        retry = self.retry(exc=exc, countdown=countdown, throw=False)
        logger.info(
            "Retrying the BM25 index build for KB %s in %d s (attempt %d of %d): %s",
            kb_id,
            countdown,
            attempt + 1,
            self.max_retries + 1,
            reason,
        )
        return retry

    record("queued")
    try:
        outcome = pg_bm25_index.ensure_bm25_index(
            kb_id, on_progress=record, allow_row_move=allow_row_move
        )
    except Exception as exc:
        reason = _bm25_failure_reason(exc)
        if pg_bm25_index.is_transient_db_error(exc):
            retry = retry_or_give_up(reason, exc)
            if retry is not None:
                raise retry from exc
            raise
        record("failed", reason)
        logger.error("The BM25 index build for KB %s failed: %s", kb_id, reason, exc_info=exc)
        raise
    status, skip_reason = outcome.get("status"), outcome.get("reason")
    if skip_reason == "partition_build_in_progress":
        retry = retry_or_give_up("another partition build on the item table is in progress", None)
        if retry is not None:
            raise retry
        return outcome
    if status == "ready" and outcome.get("item_table"):
        _retire_file_index(kb_id, outcome["item_table"])
    if status in ("ready", "building"):
        record(status)
    elif status == "unavailable":
        # Not an alarm and not retried: the server cannot build the index
        # safely, and nothing about that changes until an operator acts.
        record("unavailable", pg_bm25_index.CONCURRENT_BUILD_UNSAFE_REASON)
    elif skip_reason == "row_move_not_allowed":
        # Deliberate, not a failure: moving rows is an operator's decision.
        record("needs_build", ROW_MOVE_NOT_ALLOWED_REASON)
        logger.info(
            "Not building the BM25 index of KB %s: its rows are in the item table's DEFAULT "
            "partition, and this build was dispatched automatically. POST /build-bm25 to move them",
            kb_id,
        )
    elif status == "skipped":
        record("failed", skip_reason_text(skip_reason))
    return outcome


@celery_app.task(bind=True, max_retries=PG_BM25_TASK_MAX_RETRIES)
@billing.no_billing_context
def drop_pg_bm25_index(self, kb_id: str, drop_partitions: bool = True) -> dict:
    """Drop this KB's BM25 indexes, and by default its partitions.

    KB delete relies on the default: a relation named after a knowledge base
    that no longer exists has nothing to hold, and any row still in one is
    returned to the DEFAULT partition first. A KB leaving hybrid/full_text
    passes ``drop_partitions=False``: it keeps its partition, only the index
    (which Postgres would otherwise keep maintaining) goes.

    Retries on contention, so a partition is not orphaned by a busy table; the
    last retry gives up at ERROR.
    """
    try:
        return pg_bm25_index.drop_bm25_index(kb_id, drop_partitions=drop_partitions)
    except Exception as exc:
        if not (
            isinstance(exc, pg_bm25_index.PartitionBuildInProgress)
            or pg_bm25_index.is_transient_db_error(exc)
        ):
            raise
        reason = _bm25_failure_reason(exc)
        if self.request.retries >= self.max_retries:
            logger.error(
                "Giving up on dropping the BM25 index%s of KB %s after %d attempts: %s. "
                "Sessions holding or awaiting locks on the item table: %s",
                " and partitions" if drop_partitions else "",
                kb_id,
                self.request.retries + 1,
                reason,
                getattr(exc, "bm25_lock_holders", None) or [],
            )
            raise
        countdown = _pg_bm25_retry_countdown(self.request.retries)
        retry = self.retry(exc=exc, countdown=countdown, throw=False)
        logger.info("Retrying the BM25 index drop for KB %s in %d s: %s", kb_id, countdown, reason)
        raise retry from exc


# ---------------------------------------------------------------------------
# Per-knowledge-base vector indexes
# ---------------------------------------------------------------------------


def _per_kb_vector_index_action(kb_id: str) -> str | None:
    """ "build", "drop" or None for this KB, read through the request session.

    Cheap by construction -- one catalog lookup and one row count bounded at
    the build threshold -- because it runs once per source that finishes
    indexing. Never raises: a knowledge base whose state cannot be read keeps
    the index it has, and the start-up sweep comes back to it.
    """
    try:
        action = pg_vector_index.index_action(db.session.connection(), kb_id)
        db.session.rollback()
        return action
    except Exception as exc:
        db.session.rollback()
        logger.warning(
            "Could not tell whether KB %s needs a vector index of its own (%s); it keeps "
            "whatever it has until the next source or start-up",
            kb_id,
            pg_vector_index.first_error_line(exc),
        )
        return None


def dispatch_per_kb_vector_index(kb_id: str) -> bool:
    """Ask a worker to reconcile this KB's own vector index, if anything has changed.

    Called after a source finishes indexing, which is the only moment a
    knowledge base's embedding count moves far enough to cross a threshold. The
    row count is checked here rather than in the task so a project whose
    knowledge bases are all small dispatches nothing at all. Never fatal:
    indexing has already committed, and the start-up sweep is the backstop.
    """
    action = _per_kb_vector_index_action(kb_id)
    if action is None:
        return False
    try:
        ensure_per_kb_vector_index.delay(kb_id)
    except Exception:
        logger.warning(
            "Failed to dispatch the per-knowledge-base vector index %s for KB %s; its "
            "searches keep the project-wide index until this is retried",
            action,
            kb_id,
            exc_info=True,
        )
        return False
    return True


def dispatch_per_kb_vector_indexes_at_start(engine) -> list[str]:
    """Start-up: dispatch a reconcile for every KB whose own vector index is out of step.

    The counterpart of ``dispatch_partition_completion_at_start``, at the same
    point in start-up and with the same contract: idempotent, bounded, and it
    never raises. It is what gives an existing large knowledge base an index --
    nothing else looks at a knowledge base that is not being indexed right now
    -- and what clears an INVALID index left by a build the worker did not
    survive. Returns the knowledge base ids dispatched.
    """
    try:
        pending = pg_vector_index.kbs_needing_a_per_kb_index(engine)
    except Exception:
        logger.warning(
            "Could not look for knowledge bases needing their own vector index at start-up",
            exc_info=True,
        )
        return []
    dispatched: list[str] = []
    for kb_id in pending:
        try:
            ensure_per_kb_vector_index.delay(kb_id)
        except Exception:
            logger.warning(
                "Could not dispatch the vector index reconcile of KB %s at start-up",
                kb_id,
                exc_info=True,
            )
            continue
        dispatched.append(kb_id)
    if dispatched:
        logger.info(
            "Dispatched per-knowledge-base vector index reconciles at start-up: %s", dispatched
        )
    return dispatched


# How long a per-knowledge-base index task waits between looks at a table that
# another build or drop owns (``pg_vector_index.outcome_waits_for_the_table``), and
# how many such looks it takes before giving up.
#
# A fixed countdown rather than ``_pg_bm25_retry_countdown``'s backoff, because
# what is being waited for is not contention that clears in seconds but a build
# that measured 25 s, 63 min and 9.6 h on one production project's three
# knowledge bases. Ten minutes is a poll, not a spin, and the task holds no worker
# slot and no connection between looks. A look is not free, though: it is a whole
# reconcile survey -- a settings read, the knowledge base's index catalog, its
# candidate dimensions and a bounded row count per dimension -- before the one
# advisory lock try and ``pg_locks`` read that refuse it. That is why there is one
# waiter per knowledge base and not one per dispatch (``_claim_waiter``).
#
# Not charged to ``PG_BM25_TASK_MAX_RETRIES``. That budget is seven attempts over
# about half an hour, and a knowledge base queued behind the 9.6-hour build would
# spend it in the first half hour and be dropped until the next indexed source or
# start-up. The waits are counted separately (the task's ``table_waits``) and
# bounded on their own: 288 looks is 48 hours, five times the longest build
# measured and room for a queue of several large ones -- the boot sweep dispatches
# up to ``MAX_SWEEP_DISPATCH`` at once, and they build one at a time. Past it the
# task gives up at ERROR and fails (``PerKbVectorIndexTableWaitExhausted``), and
# the next indexed source or start-up dispatches it again. A wait is spent only
# while ``build_alive`` is true -- a holder that is demonstrably *running*
# (``pg_vector_index._holder_kind``); a table held by a session idle in a
# transaction, by one this role cannot see, or by nobody that can be found falls
# back to the counted, backed-off retry, so neither a leaked lock nor a forgotten
# ``LOCK TABLE`` can keep a task polling for two days.
PER_KB_TABLE_WAIT_COUNTDOWN_S = 600
PER_KB_TABLE_MAX_WAITS = 288

# A build still running after this long is logged at WARNING rather than INFO on
# every look: twelve hours is past the longest build measured, so it is either a
# very large knowledge base or a build stuck in a wait -- an open transaction, or
# a snapshot like a long ``pg_dump`` -- that an operator should look at.
PER_KB_TABLE_WAIT_WARN_AFTER_S = 12 * 3600

# How long the one-waiter marker lives without being renewed: two looks. The
# waiter renews it on every look; a waiter that died stops renewing it, and after
# this the next dispatch for the knowledge base becomes the waiter instead.
PER_KB_TABLE_WAITER_TTL_S = 2 * PER_KB_TABLE_WAIT_COUNTDOWN_S

# Short, because the marker is an optimisation: a Redis that does not answer
# costs the de-duplication, never the reconcile.
_WAITER_REDIS_TIMEOUT_S = 2.0

_waiter_client = None


def _waiter_redis():
    """The broker's Redis, which is where the one-waiter marker lives."""
    global _waiter_client
    if _waiter_client is None:
        import redis

        _waiter_client = redis.from_url(
            os.getenv("CELERY_BROKER_URL", "redis://redis:6379/0"),
            socket_timeout=_WAITER_REDIS_TIMEOUT_S,
            socket_connect_timeout=_WAITER_REDIS_TIMEOUT_S,
        )
    return _waiter_client


def _waiter_key(kb_id: str) -> str:
    """The marker's key, from the canonical id: one knowledge base, one key, however spelt."""
    canonical = pg_vector_index._validated_kb_id(kb_id)
    return f"per_kb_vector_index:table_waiter:{os.getenv('PROJECT_REF', 'default')}:{canonical}"


def _waiter_pending_key(kb_id: str) -> str:
    """Set by a dispatch the waiter superseded: "run once more when you are done"."""
    return _waiter_key(kb_id) + ":pending"


def _mark_pending(kb_id: str) -> None:
    try:
        _waiter_redis().set(_waiter_pending_key(kb_id), "1", ex=PER_KB_TABLE_WAITER_TTL_S)
    except Exception:
        logger.debug("Could not mark KB %s's reconcile as pending", kb_id, exc_info=True)


def _clear_pending(kb_id: str) -> None:
    try:
        _waiter_redis().delete(_waiter_pending_key(kb_id))
    except Exception:
        logger.debug("Could not clear KB %s's pending reconcile", kb_id, exc_info=True)


def _decoded(value) -> str | None:
    if value is None:
        return None
    return value.decode() if isinstance(value, bytes) else str(value)


def _current_waiter(kb_id: str) -> str | None:
    """The task id waiting for the table on this knowledge base's behalf, if any.

    One waiter per knowledge base, because every source that finishes indexing
    dispatches a reconcile: during a nine-hour build of another knowledge base's
    index, a catalogue import into this one would otherwise turn every one of those
    dispatches into its own ten-minute poller for up to 48 hours, each running the
    whole survey. The marker makes every dispatch after the first a couple of Redis
    round trips that end ``superseded``.

    A superseded dispatch also leaves ``_waiter_pending_key`` behind, and the waiter
    that gives the marker back re-dispatches the reconcile once if it finds it
    (``_release_waiter``). That closes the window a look-based waiter otherwise has:
    a dispatch sent for something that arrived after the waiter's last survey --
    during the final look, say -- used to be dropped with nothing coming back for it.
    What it does not close is a waiter that dies: the marker then stays until it
    expires, at most ``PER_KB_TABLE_WAITER_TTL_S`` after its last renewal, every
    dispatch until then is superseded, and nobody re-runs them -- the next indexed
    source or start-up does.
    """
    try:
        return _decoded(_waiter_redis().get(_waiter_key(kb_id)))
    except Exception as exc:
        logger.warning(
            "Could not read the vector index waiter of KB %s (%s); reconciling without "
            "the one-waiter check",
            kb_id,
            pg_vector_index.first_error_line(exc),
        )
        return None


def _claim_waiter(kb_id: str, task_id: str) -> str:
    """Become this knowledge base's waiter, or learn who is. Renews the owner's claim.

    Answers the waiter's task id: ``task_id`` when this task is (or already was)
    the waiter. A Redis that does not answer makes every task its own waiter, which
    is where this started.
    """
    key = _waiter_key(kb_id)
    try:
        client = _waiter_redis()
        if client.set(key, task_id, nx=True, ex=PER_KB_TABLE_WAITER_TTL_S):
            return task_id
        current = _decoded(client.get(key))
        if current == task_id:
            client.expire(key, PER_KB_TABLE_WAITER_TTL_S)
            return task_id
        if current is None and client.set(key, task_id, nx=True, ex=PER_KB_TABLE_WAITER_TTL_S):
            return task_id
        return current or task_id
    except Exception as exc:
        logger.warning(
            "Could not claim the vector index waiter of KB %s (%s); waiting without the "
            "one-waiter marker",
            kb_id,
            pg_vector_index.first_error_line(exc),
        )
        return task_id


def _release_waiter(kb_id: str, task_id: str) -> None:
    """Give the marker back, if it is still this task's, and re-run what it superseded.

    Compare-and-delete under ``WATCH``, so a marker that expired and was claimed by
    another task in between is left to that task. The pending flag is read and
    cleared in the same transaction, and a set one dispatches the reconcile once,
    however many dispatches were superseded -- the one it dispatches surveys afresh.
    Never raises.
    """
    try:
        key = _waiter_key(kb_id)
        pending_key = _waiter_pending_key(kb_id)
        pending = None
        with _waiter_redis().pipeline() as pipe:
            pipe.watch(key)
            if _decoded(pipe.get(key)) != task_id:
                pipe.unwatch()
                return
            pipe.multi()
            pipe.delete(key)
            pipe.get(pending_key)
            pipe.delete(pending_key)
            pending = pipe.execute()[1]
    except Exception:
        logger.debug("Could not release the vector index waiter of KB %s", kb_id, exc_info=True)
        return
    if pending is None:
        return
    try:
        ensure_per_kb_vector_index.delay(kb_id)
        logger.info(
            "Re-dispatched KB %s's vector index reconcile: dispatches arrived while this "
            "task was waiting for the embeddings table on its behalf",
            kb_id,
        )
    except Exception as exc:
        logger.warning(
            "Could not re-dispatch KB %s's vector index reconcile for the dispatches it "
            "superseded (%s); the next indexed source or start-up picks it up",
            kb_id,
            pg_vector_index.first_error_line(exc),
        )


def _counted_retries(task, table_waits: int) -> int:
    """Celery's retry counter, less the table waits it also counts.

    Every ``self.retry`` advances ``request.retries`` -- the waits included -- so
    the counted budget is what is left once they are taken out.
    """
    return max(0, task.request.retries - max(0, table_waits))


def _reschedule(task, kb_id: str, what: str, *, orphans: bool = False, **retry_kwargs):
    """``task.retry(..., throw=False)``, and an ERROR naming the KB when even that fails.

    ``throw=False`` does not make it safe: a publish the broker refuses comes back
    as ``Reject`` whatever ``throw`` says, and every log line that says a retry was
    scheduled is written after this returns. So a refused retry used to leave
    nothing behind at all -- and for a deleted knowledge base's drop, which nothing
    else ever dispatches again, an orphaned index nobody was told about.
    """
    try:
        return task.retry(throw=False, **retry_kwargs)
    except Retry:
        raise
    except Exception as exc:
        # Celery hands a refused publish back as ``Reject(<the broker's error>, False)``,
        # whose text is that tuple; the cause is what an operator needs to read.
        cause = (
            exc.reason if isinstance(exc, Reject) and isinstance(exc.reason, BaseException) else exc
        )
        orphaned = ""
        if orphans:
            orphaned = (
                ". Its index(es) are orphaned — named after a knowledge base that no "
                "longer exists — and have to be dropped by hand: "
                + (", ".join(_orphaned_vector_index_names(kb_id)) or "(names unavailable)")
            )
        logger.error(
            "Could not reschedule the vector index %s for KB %s: the retry itself failed "
            "(%s); nothing will come back to it until it is dispatched again%s",
            what,
            kb_id,
            pg_vector_index.first_error_line(cause),
            orphaned,
        )
        raise


def _wait_for_the_table(task, kb_id: str, table_waits: int, holders, what: str, *, orphans=False):
    """Reschedule a task for when the table is free, uncounted.

    Raises ``PerKbVectorIndexTableWaitExhausted`` after an ERROR past the bound, so
    the task ends in failure rather than a SUCCESS carrying a give-up.

    ``max_retries`` is passed because Celery refuses a retry once
    ``request.retries + 1`` exceeds it, and the waits advance that counter: the
    ceiling moves by exactly the waits the counted budget does not charge. The
    count rides in the task's ``table_waits`` keyword, which is the one piece of a
    retry Celery carries across re-deliveries unchanged.
    """
    holder_text = pg_vector_index.describe_table_holders(holders)
    if table_waits >= PER_KB_TABLE_MAX_WAITS:
        orphaned = ""
        if orphans:
            orphaned = (
                " Its index(es) are orphaned — named after a knowledge base that no longer "
                "exists — and have to be dropped by hand once the table is free: "
                + (", ".join(_orphaned_vector_index_names(kb_id)) or "(names unavailable)")
            )
        else:
            orphaned = (
                " Nothing was issued; the next indexed source or start-up dispatches this again."
            )
        logger.error(
            "Giving up waiting to %s for KB %s after %d looks %d s apart, each of which "
            "found another build or drop owning the embeddings table (at the last one: %s).%s",
            what,
            kb_id,
            table_waits,
            PER_KB_TABLE_WAIT_COUNTDOWN_S,
            holder_text,
            orphaned,
        )
        raise pg_vector_index.PerKbVectorIndexTableWaitExhausted(
            f"gave up waiting to {what} for KB {kb_id} after {table_waits} looks"
        )
    kwargs = {**(task.request.kwargs or {}), "table_waits": table_waits + 1}
    retry = _reschedule(
        task,
        kb_id,
        what,
        orphans=orphans,
        kwargs=kwargs,
        countdown=PER_KB_TABLE_WAIT_COUNTDOWN_S,
        max_retries=task.max_retries + table_waits + 1,
    )
    oldest = max(
        (h.get("running_s") or 0 for h in holders if h.get("kind") == "running"), default=0
    )
    logger.log(
        logging.WARNING if oldest >= PER_KB_TABLE_WAIT_WARN_AFTER_S else logging.INFO,
        "Waiting to %s for KB %s: another build or drop owns the embeddings table (%s). "
        "Looking again in %d s (wait %d of %d, not counted against the retry budget)",
        what,
        kb_id,
        holder_text,
        PER_KB_TABLE_WAIT_COUNTDOWN_S,
        table_waits + 1,
        PER_KB_TABLE_MAX_WAITS,
    )
    return retry


# The skip lists an ensure outcome can carry alongside a status that outranks
# them, kept on the task's summary line (``ensure_per_kb_vector_index``).
_SUMMARISED_SKIPS = (
    "build_repeatedly_failed",
    "dims_above_hnsw_limit",
    "definition_rebuilds_not_settling",
    "index_count",
)


def _vector_index_log_fields(fields: dict) -> str:
    """Render ``key=value`` pairs for one of the log lines below.

    Sorted so the fields are in the same order on every line, lists joined, and
    a value containing a space quoted -- otherwise a failure reason would run
    into the next field and nothing downstream could split the line.
    """
    rendered = []
    for key in sorted(fields):
        value = fields[key]
        if isinstance(value, (list, tuple, set)):
            value = ",".join(str(v) for v in sorted(value)) or "none"
        value = str(value)
        rendered.append(f' {key}="{value}"' if " " in value else f" {key}={value}")
    return "".join(rendered)


def _vector_index_dims(*name_lists) -> str:
    """The dimensions an ensure touched, read out of the index names it reports.

    The names are ``hnsw_kb_<hex>_<dims>``, so this is the one place the run's
    dimensions can be recovered without the service handing them over.
    """
    dims = set()
    for names in name_lists:
        for name in names or ():
            tail = str(name).rpartition("_")[2]
            if tail.isdigit():
                dims.add(int(tail))
    return ",".join(str(d) for d in sorted(dims)) or "none"


@celery_app.task(bind=True, max_retries=PG_BM25_TASK_MAX_RETRIES)
@billing.no_billing_context
def ensure_per_kb_vector_index(self, kb_id: str, table_waits: int = 0) -> dict:
    """Build, repair or drop this knowledge base's own partial HNSW index.

    Idempotent, and a no-op for a knowledge base that is between the two
    thresholds or already has a valid index. Dispatched after a source finishes
    indexing (only when a bounded row count says something has changed) and at
    start-up for the knowledge bases the sweep finds out of step.

    Retries with the same jittered backoff as the BM25 index tasks on a
    transient database failure -- a lost connection, a cancelled statement, a
    lock conflict. Anything else fails the run at ERROR; nothing is left
    half-built, because a failed ``CREATE INDEX CONCURRENTLY`` leaves only an
    INVALID index, which the next run drops and rebuilds.

    It also reschedules itself, without an exception, for the one outcome that
    nothing else comes back to: an INVALID index left in place because a build of
    it was still running (``outcome_needs_another_attempt``). Finding this
    index's build lock held by another caller is **not** that case and does not
    retry -- that caller is doing this index's work.

    And it waits, on a clock of its own, when another knowledge base's build or
    drop owns the table (``outcome_waits_for_the_table``): every
    ``PER_KB_TABLE_WAIT_COUNTDOWN_S``, up to ``PER_KB_TABLE_MAX_WAITS`` times, and
    without charging the counted budget while that build is demonstrably alive.
    ``table_waits`` is how many such waits came before this run; the counted
    attempts are Celery's ``request.retries`` less those (``_counted_retries``).
    One task waits per knowledge base (``_current_waiter``), on either path: a
    dispatch that finds another task waiting ends ``superseded`` before surveying
    anything, and the waiter re-dispatches the reconcile once when it is done. A
    dispatch superseded by a waiter that then dies is the one that is lost: the
    marker blocks new ones for at most ``PER_KB_TABLE_WAITER_TTL_S`` after the
    waiter's last look, and the next indexed source or start-up re-runs it.

    Every run leaves two kinds of ``per_kb_vector_index`` line: one per state the
    service enters, as it enters it, and one summary with the outcome and how
    long it took. The first is why the service's ``on_progress`` hook is passed
    at all -- a build that the worker does not survive is otherwise invisible,
    and answering "does this knowledge base have an index, and if not why"
    otherwise means deriving the index name by hand and reading the catalog.
    There is deliberately no builds table and no status field on the knowledge
    base yet; these lines are the whole of it.
    """
    task_id = self.request.id
    if task_id:
        waiter = _current_waiter(kb_id)
        if waiter and waiter != task_id:
            # Pending first, then look again: a waiter that gave the marker back
            # between the two reads found no pending flag, so nobody would re-run
            # this dispatch -- in that case it runs itself.
            _mark_pending(kb_id)
            waiter = _current_waiter(kb_id)
            if waiter and waiter != task_id:
                logger.info(
                    "per_kb_vector_index kb=%s outcome=superseded waiter=%s: another task "
                    "is already waiting for the embeddings table on this knowledge base's "
                    "behalf, and re-dispatches this once it is done",
                    kb_id,
                    waiter,
                )
                return {"status": "superseded", "waiter": waiter, "built": [], "dropped": []}
            _clear_pending(kb_id)
    waiting = {"kept": False}
    try:
        return _ensure_per_kb_vector_index(self, kb_id, table_waits, waiting)
    finally:
        # The marker goes with the wait: anything but a rescheduled table_busy -- a
        # result, any other retry, a give-up, a failure -- gives it back, so the next
        # dispatch for this knowledge base surveys instead of being superseded by a
        # task that is no longer waiting; and whatever was superseded meanwhile is
        # re-dispatched once (``_release_waiter``).
        if task_id and not waiting["kept"]:
            _release_waiter(kb_id, task_id)


def _ensure_per_kb_vector_index(self, kb_id: str, table_waits: int, waiting: dict) -> dict:
    """The body of ``ensure_per_kb_vector_index``, inside its one-waiter marker."""
    import time

    started = time.monotonic()
    counted = _counted_retries(self, table_waits)
    attempt = counted + 1
    events: list[str] = []
    progress_fields: dict = {}

    def record(status: str, **fields) -> None:
        """The service's ``on_progress`` hook.

        Logged as it happens rather than accumulated, so a build killed
        mid-flight still leaves the evidence that it was attempted. Takes
        keyword details so the service can hand over what only it knows (the
        dimensions and row count of the build it is starting) without this
        having to change again.
        """
        events.append(status)
        progress_fields.update(fields)
        logger.info(
            "per_kb_vector_index kb=%s attempt=%d event=%s%s",
            kb_id,
            attempt,
            status,
            _vector_index_log_fields(fields),
        )

    def summarise(outcome: str, **fields) -> None:
        logger.info(
            "per_kb_vector_index kb=%s attempt=%d outcome=%s duration_ms=%d events=%s%s",
            kb_id,
            attempt,
            outcome,
            (time.monotonic() - started) * 1000,
            ",".join(events) or "none",
            _vector_index_log_fields({**progress_fields, **fields}),
        )

    try:
        outcome = pg_vector_index.ensure_per_kb_vector_index(kb_id, on_progress=record)
    except Exception as exc:
        summarise("failed", reason=pg_vector_index.first_error_line(exc))
        if not pg_vector_index.is_transient_db_error(exc):
            logger.error(
                "The per-knowledge-base vector index build for KB %s failed", kb_id, exc_info=exc
            )
            raise
        reason = pg_vector_index.first_error_line(exc)
        if counted >= self.max_retries:
            logger.error(
                "Giving up on the vector index build for KB %s after %d attempts: %s",
                kb_id,
                attempt,
                reason,
            )
            raise
        countdown = _pg_bm25_retry_countdown(counted)
        retry = _reschedule(
            self,
            kb_id,
            "build",
            exc=exc,
            countdown=countdown,
            max_retries=self.max_retries + table_waits,
        )
        logger.info(
            "Retrying the vector index build for KB %s in %d s (attempt %d of %d): %s",
            kb_id,
            countdown,
            attempt + 1,
            self.max_retries + 1,
            reason,
        )
        raise retry from exc

    built = outcome.get("built") or []
    dropped = outcome.get("dropped") or []
    repaired = outcome.get("repaired_invalid_indexes") or []
    # An index whose stored definition no longer matches what this version emits is
    # either rebuilt or deliberately kept, and the kept case is the one an operator
    # has to find later: a knowledge base searching an index built from an older
    # definition, correctly but at whatever recall that definition gives. It had
    # only a WARNING, which is not something you can count.
    rebuilt_stale = outcome.get("rebuilt_stale_definitions") or []
    stale_kept = outcome.get("stale_definitions_kept") or []
    summarise(
        outcome.get("status", "unknown"),
        dims=_vector_index_dims(built, dropped, repaired),
        built=built,
        dropped=dropped,
        repaired=repaired,
        **({"rebuilt_stale": rebuilt_stale} if rebuilt_stale else {}),
        **({"stale_kept": stale_kept} if stale_kept else {}),
        **({"reason": outcome["reason"]} if outcome.get("reason") else {}),
        **({"table_waits": table_waits} if table_waits else {}),
        # A ``table_busy`` outcome overwrites the status and reason a skip set,
        # and the skip is still true -- so its list is kept on the summary line.
        **{key: outcome[key] for key in _SUMMARISED_SKIPS if outcome.get(key)},
    )

    # Another knowledge base's build or drop owns the table, and this reconcile
    # issued nothing (``pg_vector_index._TableGate``). Checked first: it can wait
    # for hours where the reschedule below is counted and backed off, and the next
    # run redoes everything below anyway.
    if pg_vector_index.outcome_waits_for_the_table(outcome):
        index = outcome.get("index") or "(index unnamed)"
        holders = outcome.get("table_holders") or []
        # One waiter per knowledge base whichever way it waits: the counted path too,
        # or N dispatches during a stalled holder became N×7 counted surveys.
        task_id = self.request.id
        if task_id:
            waiter = _claim_waiter(kb_id, task_id)
            if waiter != task_id:
                # Another task became the waiter while this one surveyed.
                _mark_pending(kb_id)
                logger.info(
                    "per_kb_vector_index kb=%s outcome=superseded waiter=%s: another task "
                    "is already waiting for the embeddings table on this knowledge base's "
                    "behalf",
                    kb_id,
                    waiter,
                )
                return {**outcome, "status": "superseded", "waiter": waiter}
        if outcome.get("build_alive"):
            retry = _wait_for_the_table(
                self, kb_id, table_waits, holders, f"reconcile vector index {index}"
            )
            waiting["kept"] = True
            raise retry
        # Refused, and nothing demonstrably running: a session idle in a transaction
        # holding the table, holders this role cannot see, unreadable evidence, or a
        # gate held by nobody that can be found. None of them is worth the long
        # uncounted wait, so the ordinary counted, backed-off retry -- at WARNING
        # when there is someone or something to name.
        holder_text = pg_vector_index.describe_table_holders(holders, outcome.get("evidence_error"))
        noteworthy = bool(holders or outcome.get("evidence_error"))
        if counted >= self.max_retries:
            logger.error(
                "Giving up on KB %s's vector index reconcile after %d attempts: the "
                "embeddings table was held against index builds each time with no build "
                "demonstrably running (%s). Nothing was issued for %s; the next indexed "
                "source or start-up dispatches this again",
                kb_id,
                attempt,
                holder_text,
                index,
            )
            raise pg_vector_index.PerKbVectorIndexTableWaitExhausted(
                f"gave up on KB {kb_id}'s vector index reconcile after {attempt} attempts"
            )
        countdown = _pg_bm25_retry_countdown(counted)
        retry = _reschedule(
            self,
            kb_id,
            "reconcile",
            countdown=countdown,
            max_retries=self.max_retries + table_waits,
        )
        logger.log(
            logging.WARNING if noteworthy else logging.INFO,
            "Rescheduling KB %s's vector index reconcile in %d s (attempt %d of %d): the "
            "embeddings table is held against index builds and nothing is demonstrably "
            "running a build (%s)",
            kb_id,
            countdown,
            attempt + 1,
            self.max_retries + 1,
            holder_text,
        )
        # The counted countdown is at most 750 s, inside the marker's TTL, so the
        # marker outlives the gap and this task stays the one that comes back.
        waiting["kept"] = True
        raise retry

    # An INVALID index the ensure had to leave alone, because a build of it was
    # still running, is the one outcome nothing comes back to: the index answers
    # no query and is maintained on every write, and the running build is a
    # backend from a worker that may already be dead. So this is the caller that
    # has to come back -- ordinary lock contention deliberately does not, because
    # whoever holds the lock is doing the work right now.
    if pg_vector_index.outcome_needs_another_attempt(outcome):
        if counted >= self.max_retries:
            logger.error(
                "Giving up on repairing KB %s's INVALID vector index after %d attempts: a "
                "build of it was still running each time. It answers no query and is "
                "maintained on every write to the embeddings table until the next indexing "
                "run or start-up reconciles it: %s",
                kb_id,
                attempt,
                outcome.get("index") or outcome.get("indexes") or "(index unnamed)",
            )
            return outcome
        countdown = _pg_bm25_retry_countdown(counted)
        retry = _reschedule(
            self,
            kb_id,
            "repair",
            countdown=countdown,
            max_retries=self.max_retries + table_waits,
        )
        logger.info(
            "Rescheduling KB %s's vector index reconcile in %d s (attempt %d of %d): %s",
            kb_id,
            countdown,
            attempt + 1,
            self.max_retries + 1,
            outcome.get("reason") or "another attempt is needed",
        )
        raise retry

    return outcome


def _orphaned_vector_index_names(kb_id: str) -> list[str]:
    """This KB's surviving partial HNSW index names, for a give-up log line. Never raises."""
    try:
        with db.engine.connect() as conn:
            names = [
                f"{pg_vector_index.AI_SCHEMA}.{pg_vector_index.per_kb_index_name(kb_id, dims)}"
                for dims in sorted(pg_vector_index.existing_per_kb_indexes(conn, kb_id))
            ]
            conn.rollback()
            return names
    except Exception:
        logger.debug("Could not list KB %s's vector indexes for the log", kb_id, exc_info=True)
        return []


@celery_app.task(bind=True, max_retries=PG_BM25_TASK_MAX_RETRIES)
@billing.no_billing_context
def drop_per_kb_vector_index(self, kb_id: str, table_waits: int = 0) -> dict:
    """Drop every partial HNSW index a deleted knowledge base owned.

    KB delete dispatches this: the row is gone, so nothing will reconcile the
    index again, and Postgres would keep maintaining an index named after a
    knowledge base that no longer exists on every write to ai.embeddings.
    Retries on contention so an index is not orphaned by a build that happened
    to be running -- and waits, uncounted, while another knowledge base's build owns
    the table, on the same clock as ``ensure_per_kb_vector_index``: nothing else
    ever comes back to a deleted knowledge base, so it matters more here than there
    that seven counted attempts are not spent in the first half hour of a nine-hour
    build.

    **Nothing re-dispatches this.** A give-up, a broker that refuses the retry, or
    a message a worker cannot run (one carrying ``table_waits``, delivered to a
    worker from before that keyword existed during a rolling deploy) leaves the
    index orphaned for good. Every such path logs the names at ERROR where it can;
    the operator's check for the ones it could not is any ``hnsw_kb_<hex>_<dims>``
    index on ``ai.embeddings`` whose ``<hex>`` is no ``ai.knowledge_bases`` id --
    drop those by hand, once no build is running on the table.
    """
    counted = _counted_retries(self, table_waits)
    try:
        return pg_vector_index.drop_per_kb_vector_indexes(kb_id)
    except Exception as exc:
        if not (
            isinstance(exc, pg_vector_index.PerKbVectorIndexBuildInProgress)
            or pg_vector_index.is_transient_db_error(exc)
        ):
            raise
        if isinstance(exc, pg_vector_index.PerKbVectorIndexTableBusy) and exc.build_alive:
            retry = _wait_for_the_table(
                self,
                kb_id,
                table_waits,
                exc.holders,
                "drop the deleted knowledge base's index",
                orphans=True,
            )
            raise retry from exc
        # For a refused gate the exception's own text names who holds the table (or
        # that nobody could be found), so the lines below say what happened.
        reason = pg_vector_index.first_error_line(exc)
        if counted >= self.max_retries:
            # Nothing comes back to this: the knowledge base row is already gone,
            # so neither the indexing dispatch nor the start-up sweep will ever
            # see it again. Name the indexes so an operator can drop them by
            # hand, the way the route's dispatch-failure warning does.
            logger.error(
                "Giving up on dropping the vector index(es) of KB %s after %d attempts: %s. "
                "They are now orphaned — named after a knowledge base that no longer exists, "
                "and maintained on every write to the embeddings table — and have to be "
                "dropped by hand: %s",
                kb_id,
                counted + 1,
                reason,
                ", ".join(_orphaned_vector_index_names(kb_id)) or "(names unavailable)",
            )
            raise
        countdown = _pg_bm25_retry_countdown(counted)
        retry = _reschedule(
            self,
            kb_id,
            "drop",
            orphans=True,
            exc=exc,
            countdown=countdown,
            max_retries=self.max_retries + table_waits,
        )
        logger.info(
            "Retrying the vector index drop for KB %s in %d s: %s", kb_id, countdown, reason
        )
        raise retry from exc
