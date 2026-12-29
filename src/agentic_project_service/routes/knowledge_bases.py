"""Knowledge base management routes for the project service."""

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from agentic.outbound import UnsafeModelIdentifierError, check_model_identifier
from flask import Blueprint, jsonify, make_response, request
from sqlalchemy import text

from ..auth import require_service_role
from ..celery import celery_app
from ..db import db, AI_SCHEMA
from ..services.ai_provider_keys_resolver import get_all_user_provider_keys
from ..services.base_vector_store import (
    KeywordSearchTimeout,
    get_retrieval_degradations,
    reset_retrieval_degradations,
)
from ..services import pg_bm25_index
from ..services.bm25_build_outcome import read_bm25_build_outcome
from ..services.pg_bm25_index import (
    keyword_index_backend,
    pg_bm25_item_table,
    pg_bm25_status,
    pg_search_installed,
)
from ..services.knowledge_search import CONTEXT_MODES, reranker_api_base_provider_error
from ..services.page_visuals import classifier_options, page_visuals_config_error
from ..services.outbound_urls import internal_url_error
from ..services.settings_registry import get_setting
from ..services.sparse_retrieval import (
    SparseIndexStore,
    STRATEGY_TO_BM25_ITEM_TABLE as _STRATEGY_TO_ITEM_TABLE,
)
from ..services import billing_port as billing
from ..strategies import get_strategy
from ..strategies.graph_defaults import (
    GRAPH_MAX_CHILDREN_CEILING,
    GRAPH_MAX_REFERENCED_CEILING,
)
from ..tasks.indexing import (
    build_bm25_for_kb,
    dispatch_per_kb_vector_index,
    drop_per_kb_vector_index,
    drop_pg_bm25_index,
    ensure_pg_bm25_index,
    index_source,
    reindex_knowledge_base,
    reenrich_graph_references,
    skip_reason_text,
)
from ..tasks.page_visuals import dispatch_kb_page_visuals, kb_page_visuals_status

logger = logging.getLogger(__name__)


# The graph_expansion knobs, and what each will accept from a caller.
_GRAPH_EXPANSION_CEILINGS: dict[str, int] = {
    "max_referenced_nodes": GRAPH_MAX_REFERENCED_CEILING,
    "max_children_per_parent": GRAPH_MAX_CHILDREN_CEILING,
}
_GRAPH_EXPANSION_SWITCHES: tuple[str, ...] = ("include_children", "include_doc_toc")


def _model_name_error(config: Any, path: str, depth: int = 0) -> str | None:
    """The first model name in ``config`` that is a URL, as a 400 message.

    Every key named ``model`` or ending in ``_model`` counts, at any depth
    (``reranker.model``, ``page_visuals.classifier.model``, ...).
    """
    if depth > 8:
        return None
    items: Any
    if isinstance(config, dict):
        items = config.items()
    elif isinstance(config, list):
        items = ((str(i), v) for i, v in enumerate(config))
    else:
        return None
    for key, value in items:
        where = f"{path}.{key}"
        if isinstance(value, str) and (key == "model" or str(key).endswith("_model")):
            try:
                check_model_identifier(value)
            except UnsafeModelIdentifierError:
                return f"{where} must be a model name, not a URL"
        elif isinstance(value, dict | list):
            nested = _model_name_error(value, where, depth + 1)
            if nested:
                return nested
    return None


def _config_shape_error(data: Any) -> str | None:
    """Reject a config payload the read path could only guess at.

    Both columns are JSONB with no schema, so whatever lands here is what
    every later read has to survive. The read path copes with a non-object
    either way — ``retrieval_config`` degrades to the defaults with a warning
    and a recorded per-KB error, ``indexing_config`` raises rather than guess
    a strategy — but coping is not the same as accepting: a value no read can
    use should not be stored in the first place.

    ``graph_expansion`` is checked against the same bounds the search path
    clamps to. Clamping is the right behaviour for a row already written, but
    accepting 1000000 over the API, echoing it back to Studio, and then
    applying 100 makes the ceiling a suggestion. Unknown keys inside the
    block are left alone — the read path warns about those, and rejecting
    them here would break a newer Studio against an older service mid-deploy.
    ``citation_granularity``, when set, must be ``"item"`` or ``"page"``
    (null means absent: the default, ``"item"``). ``context_mode``, when set,
    must be ``"text"``, ``"image"`` or ``"auto"`` (null means absent: the
    default, ``"text"``); any other value would be read as text.
    ``reranker.api_base``, when set, must be a URL the service may call (see
    services/outbound_urls). No model name in either config (any key named
    ``model`` or ending in ``_model``, e.g. ``indexing_config.embedding_model``)
    may be a URL: litellm calls such a name as the endpoint.
    Unknown keys elsewhere in ``retrieval_config`` are not checked by anyone.
    """
    if not isinstance(data, dict):
        return "request body must be an object"

    for field in ("indexing_config", "retrieval_config"):
        if field in data and not isinstance(data[field], dict):
            return f"{field} must be an object"

    for field in ("indexing_config", "retrieval_config"):
        model_error = _model_name_error(data.get(field), field)
        if model_error:
            return model_error

    retrieval_config = data.get("retrieval_config")
    if not isinstance(retrieval_config, dict):
        return None

    # Opt-in page citations (one citation unit per PDF page shown); "item",
    # the default when absent, cites each retrieved hit as one unit.
    granularity = retrieval_config.get("citation_granularity")
    if granularity is not None and granularity not in ("item", "page"):
        return 'retrieval_config.citation_granularity must be "item" or "page"'

    # How hits reach the model: text, page images, or "auto" (a page as its
    # image only when classification flagged it, see services/page_visuals).
    context_mode = retrieval_config.get("context_mode")
    if context_mode is not None and (
        not isinstance(context_mode, str) or context_mode not in CONTEXT_MODES
    ):
        return 'retrieval_config.context_mode must be "text", "image" or "auto"'

    page_visuals_error = page_visuals_config_error(retrieval_config)
    if page_visuals_error:
        return page_visuals_error

    # A reranker api_base is an address the service sends the query and the
    # retrieved text to. The search checks it again before every call; this is
    # the clear 400.
    reranker = retrieval_config.get("reranker")
    if isinstance(reranker, dict):
        api_base_error = internal_url_error(
            reranker.get("api_base"), "retrieval_config.reranker.api_base"
        )
        if api_base_error:
            return api_base_error
        provider_error = reranker_api_base_provider_error(
            reranker.get("model"), reranker.get("api_base")
        )
        if provider_error:
            return f"retrieval_config.{provider_error}"

    if "graph_expansion" not in retrieval_config:
        return None

    expansion = retrieval_config["graph_expansion"]
    if not isinstance(expansion, dict):
        return "retrieval_config.graph_expansion must be an object"

    for key, ceiling in _GRAPH_EXPANSION_CEILINGS.items():
        if key not in expansion:
            continue
        value = expansion[key]
        # bool is an int in Python. The read path already rejects one and
        # falls back to the default, so this changes nothing at read time —
        # it refuses the value rather than silently substituting another.
        if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= ceiling:
            return (
                f"retrieval_config.graph_expansion.{key} must be an integer between 0 and {ceiling}"
            )

    for key in _GRAPH_EXPANSION_SWITCHES:
        if key in expansion and not isinstance(expansion[key], bool):
            return f"retrieval_config.graph_expansion.{key} must be a boolean"

    return None


# Conservative pre-charge estimate for an indexing op at queue time. The
# worker charges the actual 1k-token quantity once known. 200 units
# covers a typical mid-sized document (~200k tokens × catalog top price 5).
_INDEXING_ESTIMATED_QUANTITY: int = 200
# Per the catalog, the most expensive indexing action is indexing_graphindex
# at 5 credits/1k-tokens. Use it as the pre-charge upper bound so the check
# rejects the queue when the user's free-tier balance can't cover even the
# cheapest strategy.
_INDEXING_MAX_UNIT_CREDITS: int = 5


def _maybe_indexing_billing_kwargs(*, action: str, ref_id: str) -> dict[str, object]:
    """Build the billing key inputs threaded to an ``index_source`` task.

    Identity (org/project) and the idempotency key itself are no longer computed
    here — the billing port's adapter derives org from context and builds the
    key from ``(action, ref_id)``. The single-index route passes the resolved
    ``indexing_<strategy>`` as ``action`` (key action == billed action); the
    batch-reindex routes pass the literal ``"indexing"`` (key action != billed
    action — the split). Threaded unconditionally; the adapter no-ops the charge
    when billing is unconfigured."""
    return {
        "idempotency_action": action,
        "idempotency_parts": [ref_id],
    }


# Maps ai.enrichment_configs.status (DB CHECK: idle/enriching/completed/
# completed_with_errors/failed) to the API enrichment_status enum the
# frontend renders (none/enriching/enriched/failed).
#
# 'completed_with_errors' maps to 'enriched' because partial-success is
# still a completed enrichment; the UI surfaces the partial count via
# enrichment_progress.{enriched_count,total_count}.
_ENRICHMENT_STATUS_MAP = {
    None: "none",
    "idle": "none",
    "enriching": "enriching",
    "completed": "enriched",
    "completed_with_errors": "enriched",
    "failed": "failed",
}


def _count_graph_nodes_for_kb(kb_id: str, indexed_source_id: str | None) -> int:
    """Node count for a graph_index KB. Raises on lookup failure (fail-closed)."""
    from ..services.graph_index_store import GraphIndexStore

    store = GraphIndexStore(db_session=db.session, knowledge_base_id=kb_id)
    return store.count_nodes(indexed_source_id=indexed_source_id)


def _graph_check_balance(kb_id: str, indexed_source_id: str | None) -> None:
    """Size-aware pre-op balance check for graph enrichment/re-enrichment.

    Estimates node_count × _INDEXING_MAX_UNIT_CREDITS. Fails closed (503) on
    lookup error so a DB hiccup can't transiently restore the flat 1000 leak.
    Routed through the billing port — the no-op adapter makes this inert in
    OSS/unit-test/local-dev builds; the cloud adapter enforces the cap.
    """
    try:
        node_count = _count_graph_nodes_for_kb(kb_id, indexed_source_id)
    except Exception as exc:
        logger.error("graph node count lookup failed for kb=%s; failing closed: %s", kb_id, exc)
        from werkzeug.exceptions import ServiceUnavailable

        raise ServiceUnavailable(
            "Balance check failed (graph node count lookup error). Retry shortly."
        )
    estimated_cost = max(
        _INDEXING_ESTIMATED_QUANTITY * _INDEXING_MAX_UNIT_CREDITS,  # floor = old constant
        node_count * _INDEXING_MAX_UNIT_CREDITS,
    )
    billing.check_balance(estimated_cost=estimated_cost)


knowledge_bases_bp = Blueprint("knowledge_bases", __name__, url_prefix="/api/knowledge-bases")


def _require_uuid(value: str, label: str = "id", status_code: int = 404):
    """Return an error response tuple if `value` is not a valid UUID; else None."""
    try:
        uuid.UUID(value)
        return None
    except ValueError:
        return jsonify({"error": f"Invalid {label}"}), status_code


def _compute_drift(kb_id: str, current_config: dict) -> str:
    """Returns 'none' | 'enrichment_only' | 'full'.

    Compares each indexed_source's stored indexing_config_snapshot against
    the KB's current indexing_config. Excludes pending/indexing rows because
    their snapshot is set when they finish, not when they start.
    """
    current_json = json.dumps(current_config or {})

    has_drift = db.session.execute(
        text(f"""
            SELECT EXISTS (
                SELECT 1 FROM "{AI_SCHEMA}".indexed_sources
                WHERE knowledge_base_id = :kb_id
                  AND index_status NOT IN ('pending', 'indexing')
                  AND indexing_config_snapshot IS NOT NULL
                  AND indexing_config_snapshot != CAST(:current AS jsonb)
            )
        """),
        {"kb_id": kb_id, "current": current_json},
    ).scalar()
    if not has_drift:
        return "none"

    strategy = (current_config or {}).get("strategy", "chunk_embed")
    if strategy != "graph_index":
        return "full"

    # graph_index strategy: enrichment_model + embedding_model are reversible
    # via the lighter-weight reenrichment flow. If those are the *only* fields
    # that differ, the UI should offer reenrich instead of full reindex.
    rest = {
        k: v
        for k, v in (current_config or {}).items()
        if k not in ("enrichment_model", "embedding_model")
    }
    rest_json = json.dumps(rest)

    has_full_drift = db.session.execute(
        text(f"""
            SELECT EXISTS (
                SELECT 1 FROM "{AI_SCHEMA}".indexed_sources
                WHERE knowledge_base_id = :kb_id
                  AND index_status NOT IN ('pending', 'indexing')
                  AND indexing_config_snapshot IS NOT NULL
                  AND (indexing_config_snapshot - 'enrichment_model' - 'embedding_model')
                      != CAST(:rest AS jsonb)
            )
        """),
        {"kb_id": kb_id, "rest": rest_json},
    ).scalar()

    return "full" if has_full_drift else "enrichment_only"


def _fetch_kb_or_404(kb_id: str) -> dict | tuple:
    """Fetch a knowledge base row by id and return it as a dict.

    Returns a (response, 404) tuple if not found — callers should check
    ``isinstance(result, tuple)`` and return early.
    """
    row = db.session.execute(
        text(f"""
            SELECT id, name, description, indexing_config, retrieval_config,
                   created_at, updated_at
            FROM "{AI_SCHEMA}".knowledge_bases
            WHERE id = :id
        """),
        {"id": kb_id},
    ).fetchone()
    if not row:
        return jsonify({"error": "Knowledge base not found"}), 404
    return {
        "id": str(row[0]),
        "name": row[1],
        "description": row[2],
        "indexing_config": row[3],
        "retrieval_config": row[4],
        "created_at": row[5].isoformat() if row[5] else None,
        "updated_at": row[6].isoformat() if row[6] else None,
    }


def _read_existing_retrieval_config(kb_id: str) -> dict:
    """Read the current retrieval_config from the DB; returns {} if KB missing.

    Coerced rather than returned raw: the caller reads ``.get("method")`` off
    it before this endpoint validates the *incoming* config, so a KB whose
    stored value is the wrong shape would 500 on the very request meant to
    repair it — leaving no way to fix it through the API at all.
    """
    row = db.session.execute(
        text(f'SELECT retrieval_config FROM "{AI_SCHEMA}".knowledge_bases WHERE id = :id'),
        {"id": kb_id},
    ).fetchone()
    if row is None:
        return {}
    if not isinstance(row[0], dict):
        # Distinguished from a missing KB and from a NULL config, because
        # this is the one an operator has to know about: the request is
        # about to overwrite a stored value nothing could read.
        if row[0] is not None:
            logger.warning(
                "retrieval_config on kb=%s is %s, not an object — "
                "treating the previous method as unset",
                kb_id,
                type(row[0]).__name__,
            )
        return {}
    return row[0]


def _count_items_for_kb_bm25(kb_id: str, item_table: str) -> int:
    """COUNT(*) of items in the right table for this KB, used for stale detection.

    Filters on the item table's own ``knowledge_base_id`` as well as through
    ``indexed_sources``: that column is the partition key, so the count scans
    only the KB's partition (or DEFAULT), not every KB's.
    """
    aliases = {"chunks": "c", "full_documents": "d", "graph_index_nodes": "n"}
    alias = aliases.get(item_table)
    if alias is None:
        return 0
    sql = (
        f'SELECT COUNT(*) FROM "{AI_SCHEMA}".{item_table} {alias} '
        f'JOIN "{AI_SCHEMA}".indexed_sources i ON i.id = {alias}.indexed_source_id '
        f"WHERE {alias}.knowledge_base_id = :kb AND i.knowledge_base_id = :kb"
    )
    row = db.session.execute(text(sql), {"kb": kb_id}).fetchone()
    return int(row[0]) if row else 0


_KEYWORD_RETRIEVAL_METHODS = ("hybrid", "full_text")


def _pg_search_available() -> bool:
    """Is the pg_search extension installed in this project's database?

    Cached inside the service; never raises, so a caller can branch on it
    without a guard of its own.
    """
    try:
        return pg_search_installed(db.session)
    except Exception:
        logger.debug("Could not determine pg_search availability", exc_info=True)
        return False


def _keyword_index_backend(strategy: str | None) -> str | None:
    """Which keyword index serves a KB with this indexing strategy.

    ``"pg_search"``, ``"bm25s"`` or ``None`` (no BM25 item table), decided by
    ``pg_bm25_index.keyword_index_backend`` -- the same rule the per-source
    indexing gate uses, so a route and a worker cannot pick different indexes.
    A missing strategy means ``chunk_embed``. Every route that starts an index
    build branches on this one answer, and never starts both builds.
    """
    return keyword_index_backend(db.session, strategy)


def _read_kb_strategy(kb_id: str) -> str | None:
    """The KB's stored ``indexing_config.strategy``, or None."""
    row = db.session.execute(
        text(
            f"SELECT indexing_config->>'strategy' FROM \"{AI_SCHEMA}\".knowledge_bases "
            "WHERE id = :id"
        ),
        {"id": kb_id},
    ).fetchone()
    return row[0] if row else None


def _pg_bm25_inputs_changed(old_config: dict, new_config: dict) -> bool:
    """Does this retrieval_config edit change the KB's pg_search index?

    Two edits do: turning on a keyword retrieval method, and changing
    ts_language (the tokenizer is baked into the index, so that one is a drop
    and recreate). Everything else leaves the index correct as it stands.
    """
    if new_config.get("method") not in _KEYWORD_RETRIEVAL_METHODS:
        return False
    if old_config.get("method") not in _KEYWORD_RETRIEVAL_METHODS:
        return True
    return old_config.get("ts_language") != new_config.get("ts_language")


def _dispatch_ensure_pg_bm25_index(kb_id: str) -> None:
    """Ask a worker to reconcile this KB's pg_search partition and index.

    Never fatal, and always off the request path, and it never moves rows: it
    is dispatched without ``allow_row_move``. It attaches the partition of a
    KB with no rows in the item table's DEFAULT partition -- without holding
    writers off (see ``pg_bm25_index.create_partition``) -- and builds or
    rebuilds the bm25 index on a partition that exists.

    Two callers dispatch it: KB creation, before the KB has any rows (which is
    what keeps the move free for every KB created from here on), and a PATCH
    that ``_pg_ensure_cannot_move_rows`` clears; the operator's
    ``POST /build-bm25`` dispatches the task itself, allowing a move. A PATCH on
    a KB with rows in DEFAULT dispatches nothing and points at ``/build-bm25``
    instead.

    The task itself decides whether there is anything to do at all: no
    extension, a strategy with no keyword table, an item table that is not
    partitioned, a partition and index that already match, a server that
    cannot build the index safely (``unavailable``). A KB whose rows reach
    DEFAULT before the run attaches its partition (its first sources indexed
    while the run waits or retries, or rows committed after a PATCH's probe)
    is recorded ``needs_build`` with a reason pointing at ``POST /build-bm25``.
    """
    try:
        ensure_pg_bm25_index.delay(kb_id)
    except Exception:
        logger.warning(
            "Failed to dispatch the pg_search BM25 index build for KB %s; "
            "keyword search keeps its existing path until it is retried",
            kb_id,
            exc_info=True,
        )


def _pg_ensure_cannot_move_rows(kb_id: str, strategy: str | None) -> bool:
    """May a PATCH dispatch the pg_search ensure for this KB?

    Yes only when the ensure cannot start a table-wide move: the KB's
    partition on the strategy's item table already exists (the ensure only
    builds or rebuilds the index on it), or the KB has no rows in that table's
    DEFAULT partition (there is nothing to move; an empty KB gets its partition
    without blocking writers). A KB with rows in DEFAULT -- or one the catalog
    cannot answer for -- is left to the operator's ``POST /build-bm25``.
    Never raises; "can't tell" is False.

    The DEFAULT probe takes ACCESS SHARE on DEFAULT until the transaction it
    ran in ends, and a move waits for that lock. So the transaction ends here,
    before anything is dispatched and before the response is built: the
    PATCH's own UPDATE is already committed, and all that is left to end is
    these reads.
    """
    item_table = pg_bm25_item_table(strategy or "chunk_embed")
    if item_table is None:
        return False
    try:
        if pg_bm25_index.partition_exists(db.session, kb_id, item_table):
            return True
        return pg_bm25_index.kb_has_rows_in_default(db.session, kb_id, item_table) is False
    except Exception:
        logger.warning(
            "Could not tell whether KB %s has its own %s partition or rows in DEFAULT; "
            "not dispatching the pg_search index build from this update",
            kb_id,
            item_table,
            exc_info=True,
        )
        return False
    finally:
        _end_read_transaction()


def _end_read_transaction() -> None:
    """End the request session's transaction, releasing its relation locks.

    Only for a point where the session holds nothing but reads. Never raises.
    """
    try:
        db.session.rollback()
    except Exception:
        logger.debug("Could not end the read transaction", exc_info=True)


def _build_bm25_required_note(kb_id: str, strategy: str | None) -> str:
    """The PATCH response note for a KB whose index this update did not build."""
    item_table = pg_bm25_item_table(strategy or "chunk_embed") or "item"
    return (
        "This knowledge base's keyword index was not built by this update: its "
        f"{item_table} rows are still in the table's shared DEFAULT partition, and "
        "moving them into their own partition blocks writes to the whole "
        f"{AI_SCHEMA}.{item_table} table -- every knowledge base on it -- for the "
        "duration of the move. Build it when that is acceptable with "
        f"POST /api/knowledge-bases/{kb_id}/build-bm25. Until then keyword search "
        "uses the knowledge base's bm25s file index if it has one, and otherwise the "
        "bounded full-text fallback, which can time out on a large knowledge base."
    )


def _dispatch_drop_pg_bm25_index(kb_id: str) -> None:
    """Drop this KB's pg_search index after it stops using a keyword method.

    Postgres would otherwise keep maintaining an index nothing reads, and
    ``bm25_status`` is omitted for a non-keyword method, so it would be
    invisible. The partitions stay: moving the rows back is real work, and a
    KB that switches back needs them again.
    """
    try:
        drop_pg_bm25_index.delay(kb_id, drop_partitions=False)
    except Exception:
        logger.warning(
            "Failed to dispatch the pg_search BM25 index drop for KB %s; the index "
            "stays in place (unused) until the KB is deleted or switched back",
            kb_id,
            exc_info=True,
        )


# Recorded outcomes that describe a move/build still to finish, or one that
# gave up. A recorded "ready" is not in here: once the index serves, its own
# state is reported, and a "ready" without a ready index is history (the index
# was dropped or is being rebuilt since).
_UNFINISHED_BM25_BUILD_STATUSES = frozenset(
    {
        "queued",
        "moving",
        "building",
        "completing",
        "retrying",
        "failed",
        "needs_build",
        "unavailable",
    }
)


def _unfinished_bm25_build_outcome(kb_id: str, item_table: str | None) -> dict | None:
    """The KB's recorded move/build outcome on ``item_table``, if unfinished.

    None when there is no such record, when the latest record is for another
    item table (the KB's strategy changed since), or when it cannot be read.
    Never raises.
    """
    if item_table is None:
        return None
    try:
        outcome = read_bm25_build_outcome(db.session, kb_id)
    except Exception:
        logger.debug("Could not read the bm25 build outcome for KB %s", kb_id, exc_info=True)
        return None
    if not outcome or outcome.get("item_table") != item_table:
        return None
    if outcome.get("status") not in _UNFINISHED_BM25_BUILD_STATUSES:
        return None
    if outcome.get("reason") in _STALE_BM25_SKIP_REASONS:
        return None
    return outcome


# A build the worker skipped records ``failed`` with ``not built: <why>``. These
# reasons are preconditions the caller has already found to hold -- it only
# reads the outcome when pg_search serves a keyword method on a partitioned
# item table -- so such a record predates the fix (the extension was created
# since, the table partitioned, the method or strategy changed) and says
# nothing about the build still to run.
_STALE_BM25_SKIP_REASONS = frozenset(
    skip_reason_text(reason)
    for reason in (
        "extension_absent",
        "table_not_partitioned",
        "retrieval_method",
        "strategy",
        "kb_not_found",
    )
)


# A recorded status that waits for something -- a worker to pick the run up, a
# retry's countdown, or a step in progress -- older than this is reported
# ``stale``. The longest legitimate step -- a move of millions of rows, then its
# bm25 index and the partition's plain indexes (about 60-90 s per million rows,
# the GIN index most of it) -- takes minutes, and a retry waits at most 12.5 min;
# each run records its progress as it goes.
BM25_BUILD_OUTCOME_STALE_SECONDS = 3600
_WAITING_BM25_BUILD_STATUSES = frozenset({"queued", "retrying", "moving", "building", "completing"})

# The reason reported for a ready index whose partition is not finished yet.
_COMPLETING_REASON = (
    "keyword search is served by this knowledge base's own index, but its partition's "
    "foreign keys or secondary indexes are not all in place yet, so deleting a source's "
    "rows scans the whole partition meanwhile. The build that moved it completes them; "
    "if that run stopped, the next POST /build-bm25 or a restart of the project service "
    "does"
)


def _stale_or_recorded_status(outcome: dict) -> tuple[str, str | None]:
    """The recorded status and reason, or ``stale`` for a waiting one long silent."""
    status, reason = outcome["status"], outcome.get("reason")
    updated_at = outcome.get("updated_at")
    if status not in _WAITING_BM25_BUILD_STATUSES or not isinstance(updated_at, datetime):
        return status, reason
    if updated_at.tzinfo is None:
        updated_at = updated_at.replace(tzinfo=timezone.utc)
    age = (datetime.now(timezone.utc) - updated_at).total_seconds()
    if age < BM25_BUILD_OUTCOME_STALE_SECONDS:
        return status, reason
    return "stale", (
        f"recorded {status!r} {int(age // 60)} min ago and not updated since: the run that "
        "recorded it most likely stopped. POST /build-bm25 to run it again"
    )


def _compute_bm25_status(kb) -> str | None:
    """The ``bm25_status`` field of the KB detail response, or None to omit it.

    See ``_bm25_status_detail`` for the values.
    """
    return _bm25_status_detail(kb)[0]


def _bm25_status_detail(kb, recorded: dict | None = None) -> tuple[str | None, str | None]:
    """``(bm25_status, bm25_status_reason)`` for the KB detail response.

    When the status comes from a recorded outcome and ``recorded`` is a dict,
    the record's ``updated_at`` is put in it, for ``bm25_status_updated_at``.

    A None status means "omit the field"; a None reason means "omit the
    reason". Values of ``bm25_status``:
      - ``"absent"``: no index exists yet -- neither a pg_search index nor,
        for a KB that predates the extension, a bm25s file index;
      - ``"building"``: the pg_search index exists but cannot answer a query
        yet (a concurrent build still running, or one that did not finish),
        or the recorded move/build is building it;
      - ``"stale"``: the bm25s file index is older than the KB's items
        (file index only);
      - ``"ready"``: the index serves keyword queries;
      - ``"completing"`` (pg_search): the index serves keyword queries, but
        the partition's foreign keys or plain indexes are still being built
        after its move (or that work stopped part-way), so source-scoped
        deletes are slow until it ends; the next ensure, and a restart, finish
        it;
      - ``"needs_build"`` (pg_search): an automatic build found the KB's rows
        in the item table's shared DEFAULT partition and left the table-wide
        move to an operator (``POST /build-bm25``); not an error;
      - ``"queued"``, ``"moving"``, ``"retrying"``, ``"failed"``: pg_search
        only, the recorded outcome of the move/build that gives the KB its
        own index (``ai.bm25_index_builds``) -- dispatched, moving its rows
        out of DEFAULT, waiting to retry, or given up. These come with
        ``bm25_status_reason`` when the worker recorded one;
      - ``"unavailable"`` (pg_search): the server cannot show that a bm25
        index can be built there without the pg_search bug fixed by
        paradedb/paradedb#6211, so none was built or moved; the reason names
        the marker and the setting that enable it;
      - ``"stale"`` (pg_search): a recorded ``queued``, ``retrying``,
        ``moving``, ``building`` or ``completing`` that has not been updated
        for ``BM25_BUILD_OUTCOME_STALE_SECONDS`` -- the run that recorded it
        most likely stopped (a worker killed mid-move, a lost task, or a run
        that found another holding the index's lock). The reason says so.

    The index reported is the one the keyword leg actually uses (see
    ``_keyword_index_backend``): the pg_search index when that is the
    backend and the KB has a ready one; otherwise, on a pg_search item table,
    the recorded outcome of the move/build that has not finished (or gave
    up), so an operator can see it; and failing both, the bm25s file index --
    including a KB that predates the extension and has not been given its own
    index yet (``POST /build-bm25`` does that).

    The status is None (caller should omit the field) when:
      - the KB's retrieval method does not use BM25, OR
      - there is no pg_search index or recorded outcome to report on AND
        BM25_AUTO_INDEXING is on (platform manages the file index; user has
        nothing to act on).
    """
    if isinstance(kb, dict):
        retrieval_config = kb.get("retrieval_config") or {}
        indexing_config = kb.get("indexing_config") or {}
        kb_id = kb["id"]
    else:
        retrieval_config = kb.retrieval_config or {}
        indexing_config = kb.indexing_config or {}
        kb_id = kb.id

    method = retrieval_config.get("method")
    if method not in _KEYWORD_RETRIEVAL_METHODS:
        return None, None

    strategy = indexing_config.get("strategy")
    item_table = _STRATEGY_TO_ITEM_TABLE.get(strategy)
    if _keyword_index_backend(strategy) == "pg_search":
        pg_state = pg_bm25_status(kb_id, strategy)
        pg_item_table = pg_bm25_item_table(strategy or "chunk_embed")
        if pg_state == "ready":
            # A ready index hides neither unfinished work on its partition nor
            # a rebuild (a ts_language change) the server cannot run safely.
            pending = pg_bm25_index.partition_completion_pending(db.session, kb_id, pg_item_table)
            outcome = _unfinished_bm25_build_outcome(kb_id, pg_item_table)
            if outcome is not None and (pending or outcome.get("status") == "unavailable"):
                if recorded is not None:
                    recorded["updated_at"] = outcome.get("updated_at")
                return _stale_or_recorded_status(outcome)
            if pending:
                return "completing", _COMPLETING_REASON
        else:
            outcome = _unfinished_bm25_build_outcome(kb_id, pg_item_table)
            if outcome is not None:
                if recorded is not None:
                    recorded["updated_at"] = outcome.get("updated_at")
                return _stale_or_recorded_status(outcome)
        if pg_state is not None and pg_state != "absent":
            return pg_state, None
        if pg_state == "absent":
            # No pg_search index of its own yet. A KB from before the extension
            # still has its bm25s file index, and its keyword leg reads that
            # until POST /build-bm25 gives it its own index: report that index,
            # as before. With no file index either, it is plainly absent.
            file_table = _STRATEGY_TO_ITEM_TABLE.get(strategy or "chunk_embed")
            if file_table is None or not SparseIndexStore(knowledge_base_id=kb_id).index_exists(
                file_table
            ):
                return "absent", None

    if get_setting("BM25_AUTO_INDEXING"):
        return None, None

    if item_table is None:
        return None, None

    store = SparseIndexStore(knowledge_base_id=kb_id)
    if not store.index_exists(item_table):
        return "absent", None
    metadata = store.read_metadata(item_table)
    if metadata is None:
        return "stale", None
    current = _count_items_for_kb_bm25(kb_id, item_table)
    return ("ready" if metadata.get("item_count") == current else "stale"), None


@knowledge_bases_bp.route("", methods=["GET"])
@require_service_role
def list_knowledge_bases():
    """List knowledge bases with pagination, search, sort, and aggregates."""
    from ..services.list_params import parse_list_params, escape_like, ListParamsError

    try:
        limit, offset, q, sort, order = parse_list_params(
            request,
            sort_allowed={"created_at", "name", "updated_at"},
        )
    except ListParamsError as e:
        return jsonify({"error": str(e)}), e.status

    where_clause = ""
    params: dict = {"limit": limit, "offset": offset}
    if q:
        where_clause = "WHERE kb.name ILIKE :q_like"
        params["q_like"] = f"%{escape_like(q)}%"

    # Build ORDER BY safely from the validated `sort` (allow-listed above).
    order_by = f"kb.{sort} {order.upper()}, kb.id ASC"

    # Total count (filtered)
    count_sql = f"""
        SELECT COUNT(*) FROM "{AI_SCHEMA}".knowledge_bases kb
        {where_clause}
    """
    total = db.session.execute(text(count_sql), params).scalar()

    rows_sql = f"""
        SELECT
          kb.id, kb.name, kb.description,
          kb.indexing_config, kb.retrieval_config,
          kb.created_at, kb.updated_at,
          COALESCE(SUM(CASE WHEN ix.index_status = 'pending'   THEN 1 ELSE 0 END), 0) AS pending,
          COALESCE(SUM(CASE WHEN ix.index_status = 'indexing'  THEN 1 ELSE 0 END), 0) AS indexing,
          COALESCE(SUM(CASE WHEN ix.index_status = 'indexed'   THEN 1 ELSE 0 END), 0) AS indexed,
          COALESCE(SUM(CASE WHEN ix.index_status = 'failed'    THEN 1 ELSE 0 END), 0) AS failed,
          COALESCE(SUM(CASE WHEN ix.index_status = 'cancelled' THEN 1 ELSE 0 END), 0) AS cancelled,
          COUNT(ix.id) AS total_sources,
          (SELECT COUNT(*) FROM "{AI_SCHEMA}".chunks WHERE knowledge_base_id = kb.id) AS chunk_count,
          ec.status AS enrichment_status,
          ec.enriched_count, ec.total_count
        FROM "{AI_SCHEMA}".knowledge_bases kb
        LEFT JOIN "{AI_SCHEMA}".indexed_sources ix ON ix.knowledge_base_id = kb.id
        LEFT JOIN "{AI_SCHEMA}".enrichment_configs ec ON ec.knowledge_base_id = kb.id
        {where_clause}
        GROUP BY kb.id, ec.status, ec.enriched_count, ec.total_count
        ORDER BY {order_by}
        LIMIT :limit OFFSET :offset
    """
    rows = db.session.execute(text(rows_sql), params)

    knowledge_bases = []
    for row in rows:
        enrichment_status = _ENRICHMENT_STATUS_MAP.get(row.enrichment_status, "none")
        if enrichment_status == "none":
            enrichment_progress = None
        else:
            enrichment_progress = {
                "enriched_count": row.enriched_count or 0,
                "total_count": row.total_count or 0,
            }
        knowledge_bases.append(
            {
                "id": str(row.id),
                "name": row.name,
                "description": row.description,
                "indexing_config": row.indexing_config,
                "retrieval_config": row.retrieval_config,
                "created_at": row.created_at.isoformat() if row.created_at else None,
                "updated_at": row.updated_at.isoformat() if row.updated_at else None,
                "source_counts": {
                    "pending": int(row.pending),
                    "indexing": int(row.indexing),
                    "indexed": int(row.indexed),
                    "failed": int(row.failed),
                    "cancelled": int(row.cancelled),
                    "total": int(row.total_sources),
                },
                "chunk_count": int(row.chunk_count),
                "enrichment_status": enrichment_status,
                "enrichment_progress": enrichment_progress,
            }
        )

    return jsonify(
        {
            "knowledge_bases": knowledge_bases,
            "total": total,
            "limit": limit,
            "offset": offset,
        }
    )


@knowledge_bases_bp.route("", methods=["POST"])
@require_service_role
def create_knowledge_base():
    """Create a new knowledge base."""
    data = request.get_json()
    # Before the name check, not after: that check reads `.get("name")`, so a
    # truthy non-dict body dies there rather than reaching the shape guard.
    # An absent body skips it and keeps its own "Name is required" answer.
    if data is not None:
        shape_error = _config_shape_error(data)
        if shape_error:
            return jsonify({"error": shape_error}), 400

    if not data or not data.get("name"):
        return jsonify({"error": "Name is required"}), 400

    kb_id = str(uuid.uuid4())

    # Determine strategy and use registry defaults
    user_indexing_config = data.get("indexing_config", {})
    strategy_name = user_indexing_config.get("strategy", "chunk_embed")

    try:
        strategy_def = get_strategy(strategy_name)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    indexing_config = {**strategy_def["default_indexing_config"], **user_indexing_config}
    retrieval_config = data.get("retrieval_config", strategy_def["default_retrieval_config"])

    db.session.execute(
        text(f"""
            INSERT INTO "{AI_SCHEMA}".knowledge_bases (
                id, name, description, indexing_config, retrieval_config
            ) VALUES (
                :id, :name, :description, CAST(:indexing_config AS jsonb), CAST(:retrieval_config AS jsonb)
            )
        """),
        {
            "id": kb_id,
            "name": data["name"],
            "description": data.get("description"),
            "indexing_config": json.dumps(indexing_config),
            "retrieval_config": json.dumps(retrieval_config),
        },
    )
    db.session.commit()

    # A new KB has no items, so only the pg_search path has work to do now:
    # giving the KB its partition while it is empty is what keeps the later
    # move free. The bm25s file index grows per source as items arrive.
    if (
        isinstance(retrieval_config, dict)
        and retrieval_config.get("method") in _KEYWORD_RETRIEVAL_METHODS
        and _keyword_index_backend(strategy_name) == "pg_search"
    ):
        _dispatch_ensure_pg_bm25_index(kb_id)

    return jsonify(
        {
            "id": kb_id,
            "name": data["name"],
            "description": data.get("description"),
            "indexing_config": indexing_config,
            "retrieval_config": retrieval_config,
        }
    ), 201


@knowledge_bases_bp.route("/<kb_id>", methods=["GET"])
@require_service_role
def get_knowledge_base(kb_id: str):
    """Get a specific knowledge base.

    Returns metadata plus aggregated `source_counts` and a `drift` indicator.
    Per-source rows are served by the paginated /<kb_id>/sources route.
    """
    err = _require_uuid(kb_id, "knowledge base id")
    if err:
        return err

    kb = _fetch_kb_or_404(kb_id)
    if isinstance(kb, tuple):
        return kb

    # Aggregate counts in a single SQL — much smaller than the old bulk join.
    counts_rows = db.session.execute(
        text(f"""
            SELECT index_status, COUNT(*)
            FROM "{AI_SCHEMA}".indexed_sources
            WHERE knowledge_base_id = :kb_id
            GROUP BY index_status
        """),
        {"kb_id": kb_id},
    )
    source_counts = {
        "indexed": 0,
        "failed": 0,
        "pending": 0,
        "indexing": 0,
        "cancelled": 0,
        "total": 0,
    }
    for status, cnt in counts_rows:
        if status in source_counts:
            source_counts[status] = cnt
        source_counts["total"] += cnt

    drift = _compute_drift(kb_id, kb["indexing_config"] or {})

    response_body = {
        "id": kb["id"],
        "name": kb["name"],
        "description": kb["description"],
        "indexing_config": kb["indexing_config"],
        "retrieval_config": kb["retrieval_config"],
        "created_at": kb["created_at"],
        "updated_at": kb["updated_at"],
        "source_counts": source_counts,
        "drift": drift,
    }

    recorded: dict = {}
    bm25_status, bm25_status_reason = _bm25_status_detail(kb, recorded)
    if bm25_status is not None:
        response_body["bm25_status"] = bm25_status
        if bm25_status_reason is not None:
            response_body["bm25_status_reason"] = bm25_status_reason
        if recorded.get("updated_at") is not None:
            response_body["bm25_status_updated_at"] = recorded["updated_at"].isoformat()

    return jsonify(response_body)


@knowledge_bases_bp.route("/<kb_id>", methods=["PATCH"])
@require_service_role
def update_knowledge_base(kb_id: str):
    """Update a knowledge base."""
    err = _require_uuid(kb_id, "knowledge base id")
    if err:
        return err
    data = request.get_json()
    if not data:
        return jsonify({"error": "No data provided"}), 400

    shape_error = _config_shape_error(data)
    if shape_error:
        return jsonify({"error": shape_error}), 400

    # Set when this update needs a pg_search index build it must not start.
    bm25_note: str | None = None
    # Capture the old config BEFORE the UPDATE so we can detect transitions.
    old_method = None
    old_retrieval_config: dict = {}
    if "retrieval_config" in data:
        old_retrieval_config = _read_existing_retrieval_config(kb_id)
        old_method = old_retrieval_config.get("method")
    # A strategy change moves the KB's keyword text to another item table.
    strategy_changed = False
    new_strategy = None
    if "indexing_config" in data:
        new_strategy = (data.get("indexing_config") or {}).get("strategy") or "chunk_embed"
        strategy_changed = (_read_kb_strategy(kb_id) or "chunk_embed") != new_strategy

    updates = []
    params = {"id": kb_id}

    if "name" in data:
        updates.append("name = :name")
        params["name"] = data["name"]
    if "description" in data:
        updates.append("description = :description")
        params["description"] = data["description"]
    if "indexing_config" in data:
        updates.append("indexing_config = CAST(:indexing_config AS jsonb)")
        params["indexing_config"] = json.dumps(data["indexing_config"])
    if "retrieval_config" in data:
        updates.append("retrieval_config = CAST(:retrieval_config AS jsonb)")
        params["retrieval_config"] = json.dumps(data["retrieval_config"])

    if not updates:
        return jsonify({"error": "No valid fields to update"}), 400

    updates.append("updated_at = NOW()")

    db.session.execute(
        text(f"""
            UPDATE "{AI_SCHEMA}".knowledge_bases
            SET {", ".join(updates)}
            WHERE id = :id
        """),
        params,
    )
    db.session.commit()

    if "retrieval_config" in data:
        new_retrieval_config = data.get("retrieval_config") or {}
        if not isinstance(new_retrieval_config, dict):
            new_retrieval_config = {}
        new_method = new_retrieval_config.get("method")
        was_keyword = old_method in _KEYWORD_RETRIEVAL_METHODS
        is_keyword = new_method in _KEYWORD_RETRIEVAL_METHODS

        if is_keyword:
            # Exactly one index build, for the index the keyword leg will read.
            strategy = new_strategy or _read_kb_strategy(kb_id)
            backend = _keyword_index_backend(strategy)
            if backend == "pg_search":
                if strategy_changed or _pg_bm25_inputs_changed(
                    old_retrieval_config, new_retrieval_config
                ):
                    bm25_note = _dispatch_pg_ensure_from_patch(
                        kb_id, strategy, strategy_changed=strategy_changed
                    )
            else:
                if backend == "bm25s" and not was_keyword and get_setting("BM25_AUTO_INDEXING"):
                    try:
                        build_bm25_for_kb.delay(kb_id)
                    except Exception:
                        logger.warning(
                            "Failed to auto-dispatch build_bm25 for KB %s; "
                            "bm25_status will remain absent until manually triggered",
                            kb_id,
                            exc_info=True,
                        )
                if strategy_changed and _pg_search_available():
                    _dispatch_drop_pg_bm25_index(kb_id)
        elif was_keyword and _pg_search_available():
            _dispatch_drop_pg_bm25_index(kb_id)
    elif strategy_changed:
        # Strategy only: the KB's keyword method is unchanged, but its keyword
        # text now lives in another item table. The ensure builds the index
        # there and drops this KB's index on the table it left; a strategy with
        # no pg_search index to build just loses the old one.
        method = _read_existing_retrieval_config(kb_id).get("method")
        if method in _KEYWORD_RETRIEVAL_METHODS and _pg_search_available():
            if _keyword_index_backend(new_strategy) == "pg_search":
                bm25_note = _dispatch_pg_ensure_from_patch(
                    kb_id, new_strategy, strategy_changed=True
                )
            else:
                _dispatch_drop_pg_bm25_index(kb_id)

    if "retrieval_config" in data:
        _dispatch_page_visuals_on_switch(kb_id, old_retrieval_config, data["retrieval_config"])

    response = get_knowledge_base(kb_id)
    if bm25_note is None:
        return response
    response = make_response(response)
    body = response.get_json(silent=True)
    if response.status_code != 200 or not isinstance(body, dict):
        return response
    body["bm25_note"] = bm25_note
    return jsonify(body), 200


def _dispatch_pg_ensure_from_patch(
    kb_id: str, strategy: str | None, *, strategy_changed: bool
) -> str | None:
    """Dispatch the ensure for a PATCH, unless it would start a table-wide move.

    Returns None when dispatched, else the response note pointing at
    ``POST /build-bm25``. A strategy change that cannot build the new index
    still drops the KB's index on the table it left, which nothing reads any
    more (the ensure would otherwise have done that).
    """
    if _pg_ensure_cannot_move_rows(kb_id, strategy):
        _dispatch_ensure_pg_bm25_index(kb_id)
        return None
    if strategy_changed:
        _dispatch_drop_pg_bm25_index(kb_id)
    return _build_bm25_required_note(kb_id, strategy)


@knowledge_bases_bp.route("/<kb_id>/sources", methods=["GET"])
@require_service_role
def list_indexed_sources(kb_id: str):
    """Paginated, filterable, sortable list of indexed_sources for a KB.

    Query params:
      q          - case-insensitive substring match on source name (optional)
      status     - exact match on index_status (optional)
      sort       - 'name' | 'created_at' (optional). Omitted = failed-first then created_at desc.
      order      - 'asc' | 'desc' (default 'desc'). Ignored when sort is omitted.
      limit      - int, default 50, capped at 200
      offset     - int, default 0
    """
    from ..services.list_params import escape_like

    err = _require_uuid(kb_id, "knowledge base id")
    if err:
        return err

    kb_exists = db.session.execute(
        text(f"""SELECT 1 FROM "{AI_SCHEMA}".knowledge_bases WHERE id = :id"""),
        {"id": kb_id},
    ).fetchone()
    if not kb_exists:
        return jsonify({"error": "Knowledge base not found"}), 404

    q = (request.args.get("q") or "").strip()
    status = request.args.get("status")
    sort = request.args.get("sort")
    order = (request.args.get("order") or "desc").lower()
    if order not in ("asc", "desc"):
        order = "desc"

    try:
        limit = min(max(int(request.args.get("limit", 50)), 1), 200)
        offset = max(int(request.args.get("offset", 0)), 0)
    except ValueError:
        return jsonify({"error": "limit/offset must be integers"}), 400

    where = ["idx.knowledge_base_id = :kb_id"]
    params: dict = {"kb_id": kb_id, "limit": limit, "offset": offset}

    if status:
        where.append("idx.index_status = :status")
        params["status"] = status
    if q:
        where.append("s.name ILIKE :q")
        params["q"] = f"%{escape_like(q)}%"

    where_sql = " AND ".join(where)

    if sort == "name":
        order_sql = f"s.name {order.upper()}, s.id ASC"
    elif sort == "created_at":
        order_sql = f"s.created_at {order.upper()}, s.id ASC"
    else:
        # Default: failed-first, newest first. Tie-break on s.id for stable pagination.
        order_sql = "(idx.index_status = 'failed') DESC, s.created_at DESC, s.id ASC"

    total = (
        db.session.execute(
            text(f"""
            SELECT COUNT(*)
            FROM "{AI_SCHEMA}".indexed_sources idx
            JOIN "{AI_SCHEMA}".sources s ON idx.source_id = s.id
            WHERE {where_sql}
        """),
            params,
        ).scalar()
        or 0
    )

    rows = db.session.execute(
        text(f"""
            SELECT idx.id, idx.source_id, idx.index_status, idx.indexed_at,
                   idx.stats, idx.error_message,
                   s.name as source_name, s.file_type, s.created_at as source_created_at
            FROM "{AI_SCHEMA}".indexed_sources idx
            JOIN "{AI_SCHEMA}".sources s ON idx.source_id = s.id
            WHERE {where_sql}
            ORDER BY {order_sql}
            LIMIT :limit OFFSET :offset
        """),
        params,
    )

    items = []
    for r in rows:
        items.append(
            {
                "id": str(r[0]),
                "source_id": str(r[1]),
                "index_status": r[2],
                "indexed_at": r[3].isoformat() if r[3] else None,
                "stats": r[4] or {},
                "error_message": r[5],
                "source_name": r[6],
                "file_type": r[7],
                "source_created_at": r[8].isoformat() if r[8] else None,
            }
        )

    return jsonify(
        {
            "items": items,
            "total": total,
            "limit": limit,
            "offset": offset,
        }
    )


@knowledge_bases_bp.route("/<kb_id>", methods=["DELETE"])
@require_service_role
def delete_knowledge_base(kb_id: str):
    """Delete a knowledge base and all its chunks."""
    err = _require_uuid(kb_id, "knowledge base id")
    if err:
        return err
    # Drop dynamic metadata table if enrichment was configured
    from ..services.metadata_enricher import MetadataEnricher

    try:
        config_row = db.session.execute(
            text(
                f'SELECT metadata_table_name FROM "{AI_SCHEMA}".enrichment_configs '
                f"WHERE knowledge_base_id = :kb_id"
            ),
            {"kb_id": kb_id},
        ).fetchone()
        if config_row and config_row[0]:
            MetadataEnricher(db.session, kb_id).drop_metadata_table(config_row[0])
    except Exception:
        logger.warning(
            "Failed to clean up enrichment during KB deletion",
            exc_info=True,
        )

    # Check for agent dependencies before deleting
    agent_deps_result = db.session.execute(
        text(f"""
            SELECT name FROM "{AI_SCHEMA}".agents
            WHERE settings::text LIKE :kb_pattern
        """),
        {"kb_pattern": f"%{kb_id}%"},
    )
    agent_dep_names = [row[0] for row in agent_deps_result]

    db.session.execute(
        text(f'DELETE FROM "{AI_SCHEMA}".knowledge_bases WHERE id = :id'),
        {"id": kb_id},
    )
    db.session.commit()

    # The KB row is gone, so nothing else will ever reconcile its BM25 index
    # or its partitions: drop both (the task's default for a deleted KB).
    try:
        drop_pg_bm25_index.delay(kb_id)
    except Exception:
        logger.warning(
            "Failed to dispatch the pg_search BM25 index drop for deleted KB %s; "
            "the index is now orphaned and has to be dropped by hand",
            kb_id,
            exc_info=True,
        )

    # Same for this KB's own partial HNSW index on ai.embeddings: its rows are
    # gone with the CASCADE, but the index is not, and Postgres would go on
    # evaluating its predicate on every write to the table.
    try:
        drop_per_kb_vector_index.delay(kb_id)
    except Exception:
        logger.warning(
            "Failed to dispatch the per-knowledge-base vector index drop for deleted KB %s; "
            "the index is now orphaned and has to be dropped by hand",
            kb_id,
            exc_info=True,
        )

    response = {"message": "Knowledge base deleted"}
    if agent_dep_names:
        response["warning"] = (
            f"This KB was referenced by {len(agent_dep_names)} agent(s): {', '.join(agent_dep_names)}. Those agents may fail to retrieve context."
        )
    return jsonify(response)


def index_source_into_kb(kb_id: str, source_id: str) -> dict:
    """Validate, insert, and dispatch indexing for a single source.

    Returns a dict with the result.  On validation errors the dict contains
    an ``error`` key.  Callers are responsible for translating to HTTP or
    tool-result format as appropriate.

    This is the **single code-path** for adding a source to a KB — used by
    both the REST route and the copilot tool handler.
    """
    # Check if source exists and is extracted
    src_row = db.session.execute(
        text(f"""
            SELECT id, name, extraction_status FROM "{AI_SCHEMA}".sources WHERE id = :id
        """),
        {"id": source_id},
    ).fetchone()
    if not src_row:
        return {"error": "Source not found", "status_code": 404}
    if src_row[2] != "extracted":
        return {
            "error": f"Source must be extracted first (status: {src_row[2]})",
            "status_code": 400,
        }

    # Get KB indexing config
    kb_row = db.session.execute(
        text(f"""
            SELECT indexing_config FROM "{AI_SCHEMA}".knowledge_bases WHERE id = :id
        """),
        {"id": kb_id},
    ).fetchone()
    if not kb_row:
        return {"error": "Knowledge base not found", "status_code": 404}

    indexing_config = kb_row[0] or {}

    # Create or update indexed_source record
    new_id = str(uuid.uuid4())
    result = db.session.execute(
        text(f"""
            INSERT INTO "{AI_SCHEMA}".indexed_sources (
                id, knowledge_base_id, source_id, index_status, indexing_config_snapshot
            ) VALUES (
                :id, :kb_id, :source_id, 'pending', CAST(:config AS jsonb)
            )
            ON CONFLICT (knowledge_base_id, source_id)
            DO UPDATE SET
                index_status = 'pending',
                indexing_config_snapshot = CAST(:config AS jsonb),
                error_message = NULL,
                attempts = 0,
                celery_task_id = NULL,
                last_dispatched_at = NOW()
            RETURNING id
        """),
        {
            "id": new_id,
            "kb_id": kb_id,
            "source_id": source_id,
            "config": json.dumps(indexing_config),
        },
    )
    indexed_source_id = str(result.fetchone()[0])
    db.session.commit()

    # Pre-charge balance check. Maps strategy -> action just to derive the
    # right idempotency key — pre-charge uses the catalog max so the check
    # is strategy-agnostic and rejects on insufficient balance regardless
    # of which indexing path will run.
    strategy = (indexing_config or {}).get("strategy", "chunk_embed")
    from ..tasks.indexing import _resolve_indexing_action  # local: avoid circular at import

    indexing_action = _resolve_indexing_action(strategy)
    if strategy == "graph_index":
        _graph_check_balance(kb_id, indexed_source_id=indexed_source_id)
    else:
        billing.check_balance(
            estimated_cost=_INDEXING_ESTIMATED_QUANTITY * _INDEXING_MAX_UNIT_CREDITS
        )
    billing_kwargs = _maybe_indexing_billing_kwargs(
        action=indexing_action, ref_id=indexed_source_id
    )

    # Trigger indexing
    try:
        task = index_source.delay(
            kb_id,
            source_id,
            indexed_source_id,
            provider_keys=get_all_user_provider_keys(),
            **billing_kwargs,
        )
    except Exception:
        logger.error(
            "Failed to dispatch indexing task for source %s into KB %s",
            source_id,
            kb_id,
            exc_info=True,
        )
        db.session.execute(
            text(f"""
                UPDATE "{AI_SCHEMA}".indexed_sources
                SET index_status = 'failed',
                    error_message = 'Failed to dispatch indexing task (worker may be unavailable). Try reindexing.'
                WHERE id = :id
            """),
            {"id": indexed_source_id},
        )
        db.session.commit()
        return {"error": "Failed to dispatch indexing task", "status_code": 503}

    return {
        "id": indexed_source_id,
        "knowledge_base_id": kb_id,
        "source_id": source_id,
        "source_name": src_row[1],
        "index_status": "pending",
        "task_id": task.id,
    }


@knowledge_bases_bp.route("/<kb_id>/sources", methods=["POST"])
@require_service_role
def add_source_to_kb(kb_id: str):
    """Add a source to a knowledge base for indexing."""
    err = _require_uuid(kb_id, "knowledge base id")
    if err:
        return err
    data = request.get_json()
    if not data or not data.get("source_id"):
        return jsonify({"error": "source_id is required"}), 400

    result = index_source_into_kb(kb_id, data["source_id"])

    if "error" in result:
        return jsonify({"error": result["error"]}), result.get("status_code", 400)

    return jsonify(result), 201


@knowledge_bases_bp.route("/<kb_id>/sources/<indexed_source_id>/cancel", methods=["POST"])
@require_service_role
def cancel_indexing(kb_id: str, indexed_source_id: str):
    """Cancel an in-progress indexing task."""
    err = _require_uuid(kb_id, "knowledge base id") or _require_uuid(
        indexed_source_id, "indexed source id"
    )
    if err:
        return err
    result = db.session.execute(
        text(f"""
            SELECT index_status, celery_task_id
            FROM "{AI_SCHEMA}".indexed_sources
            WHERE id = :id AND knowledge_base_id = :kb_id
        """),
        {"id": indexed_source_id, "kb_id": kb_id},
    )
    row = result.fetchone()
    if not row:
        return jsonify({"error": "Indexed source not found"}), 404

    status, celery_task_id = row
    if status not in ("pending", "indexing"):
        return jsonify({"error": f"Cannot cancel indexing with status '{status}'"}), 409

    if celery_task_id:
        try:
            celery_app.control.revoke(celery_task_id, terminate=True)
        except Exception as exc:
            logger.warning("Failed to revoke Celery task %s: %s", celery_task_id, exc)

    db.session.execute(
        text(f"""
            UPDATE "{AI_SCHEMA}".indexed_sources
            SET index_status = 'cancelled',
                error_message = 'Cancelled by user'
            WHERE id = :id
        """),
        {"id": indexed_source_id},
    )
    db.session.commit()

    return jsonify({"message": "Indexing cancelled"})


@knowledge_bases_bp.route("/<kb_id>/sources/<indexed_source_id>", methods=["DELETE"])
@require_service_role
def remove_source_from_kb(kb_id: str, indexed_source_id: str):
    """Remove a source from a knowledge base.

    Deletes the indexed_sources row, which cascades through the seven child
    tables defined in ai_schema.sql (chunks, page_index_nodes, full_documents,
    doc2json_documents, graph_index_nodes, embeddings, page_index_toc). The
    underlying ai.sources row is NOT touched — the source remains available
    to add to other KBs.

    If the indexed_source is mid-flight (status in {pending, indexing}) and
    has a celery_task_id, revokes the task before deleting. Failure to
    revoke logs a warning but does not block the delete (mirrors the
    cancel_indexing route's posture).
    """
    err = _require_uuid(kb_id, "knowledge base id", status_code=400) or _require_uuid(
        indexed_source_id, "indexed source id", status_code=400
    )
    if err:
        return err

    row = db.session.execute(
        text(f"""
            SELECT index_status, celery_task_id
            FROM "{AI_SCHEMA}".indexed_sources
            WHERE id = :id AND knowledge_base_id = :kb_id
        """),
        {"id": indexed_source_id, "kb_id": kb_id},
    ).fetchone()
    if not row:
        return jsonify({"error": "Indexed source not found"}), 404

    status, celery_task_id = row
    if status in ("pending", "indexing") and celery_task_id:
        try:
            celery_app.control.revoke(celery_task_id, terminate=True)
        except Exception as exc:
            logger.warning("Failed to revoke Celery task %s: %s", celery_task_id, exc)

    db.session.execute(
        text(f'DELETE FROM "{AI_SCHEMA}".indexed_sources WHERE id = :id'),
        {"id": indexed_source_id},
    )
    db.session.commit()

    # The CASCADE took this source's embeddings with it, and nothing else will
    # notice: the indexing path only runs when a source is added. So a knowledge
    # base can fall below the drop threshold here and keep a partial HNSW index
    # it no longer qualifies for -- answering nothing useful, maintained on every
    # write to the embeddings table -- until some pod wins the start-up lock,
    # which on a stable deployment can be weeks. Dispatched after the commit, so
    # the row count it reads is the one that is now true, and never fatal: the
    # dispatch decides with a bounded count and swallows a broker failure.
    try:
        dispatch_per_kb_vector_index(kb_id)
    except Exception:
        logger.warning(
            "Failed to dispatch the per-knowledge-base vector index reconcile for KB %s "
            "after removing a source; it keeps whatever index it has until the next "
            "indexing run or start-up",
            kb_id,
            exc_info=True,
        )

    return jsonify(
        {
            "message": "Source removed from knowledge base",
            "deleted_indexed_source_id": indexed_source_id,
            "kb_id": kb_id,
        }
    )


@knowledge_bases_bp.route("/<kb_id>/reindex", methods=["POST"])
@require_service_role
def reindex_kb(kb_id: str):
    """Re-index sources in a knowledge base.

    Body (optional):
      - indexed_source_ids: list[str] — only reindex these rows
      - failed_only: bool — reindex every row currently in 'failed' status
    No body / empty body = reindex ALL rows in the KB (legacy behavior).
    """
    err = _require_uuid(kb_id, "knowledge base id")
    if err:
        return err

    data = request.get_json(silent=True) or {}
    indexed_source_ids = data.get("indexed_source_ids") or []
    failed_only = bool(data.get("failed_only"))

    # Validate any explicit IDs first so we don't kick off a partial job.
    for isid in indexed_source_ids:
        if isinstance(isid, str):
            uid_err = _require_uuid(isid, "indexed_source_id")
            if uid_err:
                return uid_err

    if indexed_source_ids:
        # Selective: reset only the requested rows.
        rows = db.session.execute(
            text(f"""
                SELECT id, source_id FROM "{AI_SCHEMA}".indexed_sources
                WHERE knowledge_base_id = :kb_id
                  AND id = ANY(:ids)
            """),
            {"kb_id": kb_id, "ids": indexed_source_ids},
        ).fetchall()
        target_ids = [str(r[0]) for r in rows]
        if not target_ids:
            return jsonify({"error": "No matching indexed_sources for the supplied ids"}), 404

        # Pre-charge balance check covering N sources before resetting state.
        billing.check_balance(
            estimated_cost=len(rows) * _INDEXING_ESTIMATED_QUANTITY * _INDEXING_MAX_UNIT_CREDITS
        )

        db.session.execute(
            text(f"""
                UPDATE "{AI_SCHEMA}".indexed_sources
                SET index_status = 'pending',
                    error_message = NULL,
                    attempts = 0,
                    celery_task_id = NULL,
                    last_dispatched_at = NOW()
                WHERE id = ANY(:ids)
            """),
            {"ids": target_ids},
        )
        db.session.commit()

        provider_keys = get_all_user_provider_keys()
        task_ids: list[str] = []
        for row in rows:
            t = index_source.delay(
                kb_id,
                str(row[1]),
                indexed_source_id=str(row[0]),
                provider_keys=provider_keys,
                **_maybe_indexing_billing_kwargs(action="indexing", ref_id=str(row[0])),
            )
            task_ids.append(t.id)
        return jsonify(
            {
                "status": "started",
                "task_ids": task_ids,
                "knowledge_base_id": kb_id,
                "count": len(task_ids),
                "scope": "selected",
            }
        )

    if failed_only:
        # Reset only the failed rows, then enqueue per-source.
        rows = db.session.execute(
            text(f"""
                SELECT id, source_id FROM "{AI_SCHEMA}".indexed_sources
                WHERE knowledge_base_id = :kb_id
                  AND index_status = 'failed'
            """),
            {"kb_id": kb_id},
        ).fetchall()
        target_ids = [str(r[0]) for r in rows]
        if not target_ids:
            return jsonify(
                {
                    "status": "noop",
                    "knowledge_base_id": kb_id,
                    "count": 0,
                    "scope": "failed_only",
                    "message": "No failed indexed_sources to retry.",
                }
            )

        # Pre-charge balance check covering N sources.
        billing.check_balance(
            estimated_cost=len(rows) * _INDEXING_ESTIMATED_QUANTITY * _INDEXING_MAX_UNIT_CREDITS
        )

        db.session.execute(
            text(f"""
                UPDATE "{AI_SCHEMA}".indexed_sources
                SET index_status = 'pending',
                    error_message = NULL,
                    attempts = 0,
                    celery_task_id = NULL,
                    last_dispatched_at = NOW()
                WHERE id = ANY(:ids)
            """),
            {"ids": target_ids},
        )
        db.session.commit()

        provider_keys = get_all_user_provider_keys()
        task_ids = []
        for row in rows:
            t = index_source.delay(
                kb_id,
                str(row[1]),
                indexed_source_id=str(row[0]),
                provider_keys=provider_keys,
                **_maybe_indexing_billing_kwargs(action="indexing", ref_id=str(row[0])),
            )
            task_ids.append(t.id)
        return jsonify(
            {
                "status": "started",
                "task_ids": task_ids,
                "knowledge_base_id": kb_id,
                "count": len(task_ids),
                "scope": "failed_only",
            }
        )

    # Default: reindex everything (legacy behavior).
    # Pre-charge balance check covers ALL sources in the KB; the per-source
    # the charge happens inside each index_source child task.
    source_count = (
        db.session.execute(
            text(
                f'SELECT COUNT(*) FROM "{AI_SCHEMA}".indexed_sources '
                f"WHERE knowledge_base_id = :kb_id"
            ),
            {"kb_id": kb_id},
        ).scalar()
        or 0
    )
    if source_count > 0:
        billing.check_balance(
            estimated_cost=source_count * _INDEXING_ESTIMATED_QUANTITY * _INDEXING_MAX_UNIT_CREDITS
        )

    db.session.execute(
        text(f"""
            UPDATE "{AI_SCHEMA}".indexed_sources
            SET index_status = 'pending',
                error_message = NULL,
                attempts = 0,
                celery_task_id = NULL,
                last_dispatched_at = NOW()
            WHERE knowledge_base_id = :kb_id
        """),
        {"kb_id": kb_id},
    )
    db.session.commit()

    # reindex_knowledge_base itself doesn't charge — it fans out to per-source
    # index_source tasks which each charge, threading their own key inputs
    # (literal "indexing" + idx_source_id/source_id). Identity comes from the
    # billing adapter, so no billing args are forwarded here.
    task = reindex_knowledge_base.delay(
        kb_id,
        provider_keys=get_all_user_provider_keys(),
    )

    return jsonify(
        {
            "status": "started",
            "task_id": task.id,
            "knowledge_base_id": kb_id,
            "scope": "all",
        }
    )


def _mark_reenriching(kb_id: str, indexed_source_id: str | None, task_id: str) -> None:
    """Mark reenrich target(s) 'indexing', stamped with this task's id and a
    fresh last_dispatched_at.

    The fresh timestamp is what defers the reconciler: its orphan predicate
    only selects rows whose last_dispatched_at is older than the staleness
    window (see ORPHAN_QUERY), so a just-marked row is out of scope until that
    window expires. The stamped id does NOT help there -- the reconciler builds
    its alive set from index_source tasks only, so a reenrich id never matches
    it and that clause stays true throughout. The id is what makes
    _unmark_reenriching reversible against our own mark and nothing else.

    A reenrichment still running when the window expires is therefore back in
    scope, and can be hijacked into a full re-index.

    SCOPED TO 'indexed' ROWS, and that predicate is load-bearing twice over.
    Reenrichment runs over already-indexed sources, so it is the correct scope
    semantically -- but without it this UPDATE takes ownership of rows it has no
    business touching, and the claim/fence machinery turns that into silent
    data loss:

      - a 'pending' row (queued, not yet claimed) flipped to 'indexing' can no
        longer be claimed -- _claim_indexed_source requires 'pending' -- so
        index_source exits 'skipped' WITHOUT re-dispatching, and the completion
        then stamps the row 'indexed'. Never indexed, reads green.
      - an 'indexing' row owned by a LIVE task has its celery_task_id
        overwritten, so that task's ownership fence matches nothing and its
        inserts roll back. Its DELETEs already committed (the ToC store commits
        unconditionally), so the source is left stripped -- and again stamped
        'indexed' by the completion.

    The second case also invalidates the reasoning that makes the unfenced
    deletes acceptable elsewhere: that argument assumes losing the fence means a
    CLAIMER took the row and is re-indexing it. This writer is not a claimer.
    """
    sql = f"""
        UPDATE "{AI_SCHEMA}".indexed_sources
        SET index_status = 'indexing', error_message = NULL,
            celery_task_id = :tid, last_dispatched_at = NOW()
        WHERE knowledge_base_id = :kb_id AND index_status = 'indexed'
    """ + (" AND id = :id" if indexed_source_id else "")
    params = {"kb_id": kb_id, "tid": task_id}
    if indexed_source_id:
        params["id"] = indexed_source_id
    db.session.execute(text(sql), params)
    db.session.commit()


def _unmark_reenriching(kb_id: str, indexed_source_id: str | None, task_id: str) -> None:
    """Undo _mark_reenriching after a dispatch that never reached the broker.

    Fenced on the id we stamped AND on the row still being 'indexing', so it
    reverses only our own mark and yields to anything that has since moved the
    row on. The id alone does not deliver that second half: a row that still
    carries our id but has been written terminal by someone else would be
    flipped back to 'indexed' by an id-only predicate -- which is precisely
    what this docstring promised and did not do."""
    sql = f"""
        UPDATE "{AI_SCHEMA}".indexed_sources
        SET index_status = 'indexed', celery_task_id = NULL
        WHERE knowledge_base_id = :kb_id
          AND celery_task_id = :tid
          AND index_status = 'indexing'
    """ + (" AND id = :id" if indexed_source_id else "")
    params = {"kb_id": kb_id, "tid": task_id}
    if indexed_source_id:
        params["id"] = indexed_source_id
    db.session.execute(text(sql), params)
    db.session.commit()


def _dispatch_page_visuals_on_switch(kb_id: str, old_config: Any, new_config: Any) -> None:
    """A KB switched to ``context_mode: "auto"``: classify the pages of the
    sources it already holds (new ones are classified as they are indexed).
    Never fails the PATCH: a KB whose pages are not classified shows them as
    images, as before, and ``POST .../page-visuals`` queues them again."""
    old_mode = old_config.get("context_mode") if isinstance(old_config, dict) else None
    new_mode = new_config.get("context_mode") if isinstance(new_config, dict) else None
    if new_mode != "auto" or old_mode == "auto":
        return
    try:
        queued = dispatch_kb_page_visuals(kb_id)
        logger.info("KB %s switched to auto context mode: %d source(s) queued", kb_id, queued)
    except Exception:
        db.session.rollback()
        logger.warning("Failed to queue page classification for KB %s", kb_id, exc_info=True)


@knowledge_bases_bp.route("/<kb_id>/page-visuals", methods=["GET"])
@require_service_role
def get_page_visuals(kb_id: str):
    """How the pages of a KB's indexed sources are classified for auto mode.

    ``visual``: pages shown as their image in ``context_mode: "auto"``;
    ``text``: pages shown as text; ``unclassified``: not classified yet (or
    classification failed), shown as their image; ``running``: sources being
    classified now; ``failed_pages`` / ``failed_sources`` / ``last_error``:
    what the last runs could not classify. ``classifier`` is the model and
    reasoning effort this KB's pages are classified with.
    """
    err = _require_uuid(kb_id, "knowledge base id")
    if err:
        return err
    row = db.session.execute(
        text(f'SELECT retrieval_config FROM "{AI_SCHEMA}".knowledge_bases WHERE id = :id'),
        {"id": kb_id},
    ).fetchone()
    if row is None:
        return jsonify({"error": "Knowledge base not found"}), 404
    config = row[0] if isinstance(row[0], dict) else {}
    model, effort = classifier_options(config)
    return jsonify(
        {
            "knowledge_base_id": kb_id,
            "context_mode": config.get("context_mode", "text"),
            "classifier": {"model": model, "reasoning_effort": effort},
            **kb_page_visuals_status(kb_id),
        }
    )


@knowledge_bases_bp.route("/<kb_id>/page-visuals", methods=["POST"])
@require_service_role
def run_page_visuals(kb_id: str):
    """Classify the pages of a KB's indexed sources for ``context_mode: "auto"``.

    Queues one task per source with an unclassified page image (every source
    with page images when ``{"force": true}``, which classifies every page
    again). The KB's ``retrieval_config.page_visuals`` (model,
    reasoning_effort) applies, else the project settings. Any context mode:
    a KB may be classified before it is switched to auto.
    """
    err = _require_uuid(kb_id, "knowledge base id")
    if err:
        return err
    if not _kb_exists(kb_id):
        return jsonify({"error": "Knowledge base not found"}), 404
    data = request.get_json(silent=True) or {}
    force = data.get("force", False)
    if not isinstance(force, bool):
        return jsonify({"error": "force must be a boolean"}), 400
    try:
        queued = dispatch_kb_page_visuals(kb_id, force=force)
    except Exception:
        db.session.rollback()
        logger.exception("Failed to queue page classification for KB %s", kb_id)
        return jsonify({"error": "Failed to queue page classification"}), 500
    return jsonify({"status": "queued", "knowledge_base_id": kb_id, "queued_sources": queued}), 202


def _kb_exists(kb_id: str) -> bool:
    return (
        db.session.execute(
            text(f'SELECT 1 FROM "{AI_SCHEMA}".knowledge_bases WHERE id = :id'), {"id": kb_id}
        ).fetchone()
        is not None
    )


@knowledge_bases_bp.route("/<kb_id>/graph-enrichment/run", methods=["POST"])
@require_service_role
def run_graph_reenrichment(kb_id: str):
    """Re-run graph reference enrichment (Stages 2+3) without full reindex."""
    err = _require_uuid(kb_id, "knowledge base id")
    if err:
        return err
    # Validate KB exists and uses graph_index strategy
    result = db.session.execute(
        text(f"""
            SELECT indexing_config FROM "{AI_SCHEMA}".knowledge_bases WHERE id = :id
        """),
        {"id": kb_id},
    )
    row = result.fetchone()
    if not row:
        return jsonify({"error": "Knowledge base not found"}), 404

    indexing_config = row[0] or {}
    strategy = indexing_config.get("strategy", "chunk_embed")
    if strategy != "graph_index":
        return jsonify(
            {
                "error": f"Graph re-enrichment is only supported for graph_index strategy, got '{strategy}'"
            }
        ), 400

    data = request.get_json(silent=True) or {}
    retry_failed = bool(data.get("retry_failed", False))
    indexed_source_id = data.get("indexed_source_id")

    # Pre-charge balance check. Scale with KB node count (fail-closed on lookup error).
    _graph_check_balance(kb_id, indexed_source_id=indexed_source_id)
    # reenrich has no main charge — its per-batch graph charging is enabled by
    # default in the billing port (ctx-gated by the adapter), so no billing key
    # inputs are threaded here.

    # Mark before dispatch, under an id minted here.
    #
    # Reenrichment runs over ALREADY-indexed sources, so a row marked without
    # touching its dispatch bookkeeping (the original order did exactly that)
    # kept the completed index run's celery_task_id AND its long-past
    # last_dispatched_at -- satisfying every clause of the reconciler's orphan
    # predicate immediately, which hijacked it into a full index_source
    # re-index. The fresh last_dispatched_at is what stops that; see
    # _mark_reenriching for what the stamped id does and does not buy.
    #
    # Mint the id here rather than reading it back off .delay(): taking it from
    # the dispatch forces mark-AFTER-dispatch, and the task can finish first.
    # Its fast exits restore 'indexed' with a NULL celery_task_id, and a mark
    # landing after that puts the row back to 'indexing' behind an already-dead
    # task id with a fresh last_dispatched_at -- the orphan shape again, two
    # minutes later. Marking first and dispatching under that id has no such
    # window.
    tid = str(uuid.uuid4())
    _mark_reenriching(kb_id, indexed_source_id, tid)

    try:
        reenrich_graph_references.apply_async(
            args=[kb_id],
            kwargs={
                "retry_failed": retry_failed,
                "indexed_source_id": indexed_source_id,
            },
            task_id=tid,
        )
    except Exception:
        # The mark is committed and nothing was queued to clear it, so undo it.
        logger.exception("Failed to dispatch re-enrichment task for KB %s", kb_id)
        _unmark_reenriching(kb_id, indexed_source_id, tid)
        return jsonify({"error": "Failed to start re-enrichment task"}), 500

    return jsonify(
        {
            "status": "started",
            "task_id": tid,
            "knowledge_base_id": kb_id,
            "retry_failed": retry_failed,
        }
    )


@knowledge_bases_bp.route("/<kb_id>/graph-enrichment/errors", methods=["GET"])
@require_service_role
def get_graph_enrichment_errors(kb_id: str):
    """Get per-source enrichment error counts for a graph_index KB."""
    err = _require_uuid(kb_id, "knowledge base id")
    if err:
        return err
    result = db.session.execute(
        text(f"""
            SELECT indexing_config FROM "{AI_SCHEMA}".knowledge_bases WHERE id = :id
        """),
        {"id": kb_id},
    )
    row = result.fetchone()
    if not row:
        return jsonify({"error": "Knowledge base not found"}), 404

    indexing_config = row[0] or {}
    if indexing_config.get("strategy", "chunk_embed") != "graph_index":
        return jsonify({"error": "Enrichment errors only apply to graph_index strategy"}), 400

    from ..services.graph_index_store import GraphIndexStore

    store = GraphIndexStore(db_session=db.session, knowledge_base_id=kb_id)
    counts = store.get_enrichment_error_counts()
    return jsonify(counts)


@knowledge_bases_bp.route("/<kb_id>/items", methods=["POST"])
@require_service_role
def get_items_by_sources(kb_id: str):
    """Fetch all indexed content items for specific source document(s)."""
    err = _require_uuid(kb_id, "knowledge base id")
    if err:
        return err
    data = request.get_json()
    if not data or not data.get("source_ids"):
        return jsonify({"error": "source_ids is required and must be a non-empty list"}), 400

    source_ids = data["source_ids"]
    if not isinstance(source_ids, list) or not all(isinstance(s, str) for s in source_ids):
        return jsonify({"error": "source_ids must be a list of UUID strings"}), 400

    try:
        limit = max(0, min(int(data.get("limit", 1000)), 10000))
        offset = max(0, int(data.get("offset", 0)))
    except (TypeError, ValueError):
        return jsonify({"error": "limit and offset must be integers"}), 400

    # Look up KB and determine strategy
    kb_row = db.session.execute(
        text(f'SELECT indexing_config FROM "{AI_SCHEMA}".knowledge_bases WHERE id = :id'),
        {"id": kb_id},
    ).fetchone()
    if not kb_row:
        return jsonify({"error": "Knowledge base not found"}), 404

    strategy = (kb_row[0] or {}).get("strategy", "chunk_embed")

    # Strategy-specific table, extra columns, and ordering
    strategy_configs = {
        "chunk_embed": {
            "table": "chunks",
            "text_col": "text",
            "extras": ["chunk_index", "start_char", "end_char", "tokens"],
            "order": "source_id, chunk_index",
        },
        "page_index": {
            "table": "page_index_nodes",
            "text_col": "text",
            "extras": ["node_id", "title", "depth", "parent_node_id"],
            "order": "source_id, depth, node_id",
        },
        "graph_index": {
            "table": "graph_index_nodes",
            "text_col": "text",
            "extras": ["node_id", "title", "depth", "parent_node_id"],
            "order": "source_id, depth, node_id",
        },
        "full_document": {
            "table": "full_documents",
            "text_col": "summary",
            "extras": ["full_text_path"],
            "order": "source_id, created_at",
        },
        "doc2json": {
            "table": "doc2json_documents",
            "text_col": "summary",
            "extras": ["extracted_json"],
            "order": "source_id, created_at",
        },
    }

    config = strategy_configs.get(strategy)
    if not config:
        return jsonify({"error": f"Unsupported strategy: {strategy}"}), 400

    table = config["table"]
    text_col = config["text_col"]
    extras = config["extras"]
    extra_cols = ", ".join(extras)

    source_ids_param = "{" + ",".join(source_ids) + "}"
    where = "knowledge_base_id = :kb_id AND source_id = ANY(CAST(:source_ids AS uuid[]))"
    params = {"kb_id": kb_id, "source_ids": source_ids_param, "limit": limit, "offset": offset}

    try:
        # Count query
        count_row = db.session.execute(
            text(f'SELECT COUNT(*) FROM "{AI_SCHEMA}".{table} WHERE {where}'),
            params,
        ).fetchone()
        total = count_row[0]

        # Main query
        rows = db.session.execute(
            text(
                f"SELECT id, source_id, {text_col}, meta, {extra_cols} "
                f'FROM "{AI_SCHEMA}".{table} '
                f"WHERE {where} "
                f"ORDER BY {config['order']} "
                f"LIMIT :limit OFFSET :offset"
            ),
            params,
        ).fetchall()
    except Exception as e:
        logger.error("Failed to fetch items for KB %s: %s", kb_id, e)
        return jsonify({"error": str(e)}), 500

    items = []
    for row in rows:
        item = {
            "id": str(row[0]),
            "source_id": str(row[1]),
            "text": row[2],
            "meta": row[3],
        }
        for i, col_name in enumerate(extras):
            val = row[4 + i]
            if col_name == "extracted_json":
                item[col_name] = val
            elif isinstance(val, uuid.UUID):
                item[col_name] = str(val)
            else:
                item[col_name] = val
        items.append(item)

    return jsonify(
        {
            "items": items,
            "total": total,
            "strategy": strategy,
            "source_ids": source_ids,
        }
    )


def _kb_config_as_dict(raw: Any) -> dict | None:
    """A KB config column as a dict, or None when its shape cannot be trusted.

    Legacy rows can hold a JSON string where an object belongs, so a string is
    parsed rather than discarded: throwing its contents away would read a
    doc2json KB as chunk_embed and advise it to build an index it cannot have.
    """
    if raw is None:
        return {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return None
    return raw if isinstance(raw, dict) else None


# Recorded statuses of a BM25 build that will make keyword search fast once it ends.
_BM25_BUILD_UNDER_WAY_STATUSES = frozenset({"queued", "moving", "building", "retrying"})


def _bm25_build_under_way(kb_id: str) -> str | None:
    """The KB's ``bm25_status`` when a build of its index is under way, else None. Never raises."""
    try:
        kb = _fetch_kb_or_404(kb_id)
        if isinstance(kb, tuple):
            return None
        status, _ = _bm25_status_detail(kb)
    except Exception:
        logger.debug("Could not read the bm25 status of KB %s", kb_id, exc_info=True)
        return None
    return status if status in _BM25_BUILD_UNDER_WAY_STATUSES else None


def _keyword_timeout_message(kb_id: str) -> str:
    """The keyword-timeout 503's error: a build under way, or what to do about none."""
    under_way = _bm25_build_under_way(kb_id)
    if under_way is not None:
        return (
            "Keyword search timed out: this knowledge base's BM25 index is being built "
            f"(bm25_status {under_way}), and until it is ready keyword search falls back to "
            "a scan that exceeded its time budget. Retry once the knowledge base's "
            "bm25_status is ready, or query with vector_search meanwhile."
        )
    return (
        "Keyword search timed out: this knowledge base has no BM25 index that can answer "
        "it, so the query fell back to a scan that exceeded its time budget. "
        f"{_keyword_timeout_remedy(kb_id)} Retrying the same search does not start a "
        "build, so it will time out again."
    )


def _keyword_timeout_remedy(kb_id: str) -> str:
    """Name a remedy this KB's caller can actually carry out.

    POST /build-bm25 only helps a KB whose strategy has an item table AND whose
    STORED retrieval method is hybrid or full_text. It refuses an unmapped
    strategy with a 400, and a stored method that does not use BM25 with a 400,
    so a per-request retrieval_method override cannot reach it either. The one
    unmapped strategy that can produce this 503 is doc2json, which sits on the
    tsvector fallback permanently (page_index is rejected for full_text and
    hybrid by validate_retriever before any query runs).

    Runs inside the route's ``except KeywordSearchTimeout`` handler, where
    nothing else would catch a raise, so every read of the KB row is guarded
    and any doubt falls back to the generic two-remedy wording. A strategy name
    or method is only ever interpolated when it is a real string.
    """
    generic = (
        f"Build the index with POST /api/knowledge-bases/{kb_id}/build-bm25, or "
        "switch this knowledge base's retrieval method to vector_search."
    )
    try:
        kb = _fetch_kb_or_404(kb_id)
        if isinstance(kb, tuple):  # 404 response tuple
            return generic
        indexing_config = _kb_config_as_dict(kb.get("indexing_config"))
        if indexing_config is None:
            return generic
        # Same default as search_knowledge_base and build_bm25_for_kb: a config
        # with no "strategy" key is searched, and built, as chunk_embed.
        strategy = indexing_config.get("strategy", "chunk_embed")
        if not isinstance(strategy, str):
            return generic
        stored_method = (_kb_config_as_dict(kb.get("retrieval_config")) or {}).get("method")
        auto_indexing = bool(get_setting("BM25_AUTO_INDEXING"))
    except Exception as exc:
        logger.warning(
            "Could not read KB %s to tailor the keyword-timeout remedy: %s",
            kb_id,
            exc,
            exc_info=True,
        )
        return generic

    if strategy not in _STRATEGY_TO_ITEM_TABLE:
        return (
            f"This knowledge base's indexing strategy ({strategy}) has no BM25 "
            "index, so keyword search always uses the SQL fallback; a build "
            "cannot change that. Switch this knowledge base's retrieval method "
            "to vector_search."
        )

    if stored_method not in ("hybrid", "full_text"):
        if auto_indexing and _keyword_index_backend(strategy) != "pg_search":
            # On the bm25s file index, the PATCH that moves the stored method
            # onto hybrid/full_text dispatches build_bm25_for_kb itself; a
            # second request would start a concurrent rebuild of the same index
            # files. On pg_search it does not for a knowledge base whose rows
            # are in the shared DEFAULT partition (the move is an operator's
            # step), so that case names POST /build-bm25 below.
            return (
                "Set this knowledge base's stored retrieval method to hybrid or "
                "full_text; with automatic BM25 indexing on, that change builds "
                "the index automatically. A per-request retrieval_method does not. "
                "Or query with vector_search instead."
            )
        return (
            "Set this knowledge base's stored retrieval method to hybrid or "
            f"full_text, then build the index with POST /api/knowledge-bases/{kb_id}"
            "/build-bm25 — a per-request retrieval_method is not enough for that "
            "endpoint. Or query with vector_search instead."
        )

    return generic


@knowledge_bases_bp.route("/<kb_id>/search", methods=["POST"])
@require_service_role
def search_knowledge_base_route(kb_id: str):
    """Search the knowledge base."""
    err = _require_uuid(kb_id, "knowledge base id")
    if err:
        return err
    from ..services.knowledge_search import search_knowledge_base as do_search

    data = request.get_json()
    if not data or not data.get("query"):
        return jsonify({"error": "query is required"}), 400

    query = data["query"]
    top_k = data.get("top_k", 5)
    method = data.get("retrieval_method")
    similarity_threshold = data.get("similarity_threshold", 0.0)
    filter_metadata = data.get("filter_metadata")
    source_ids = data.get("source_ids")
    if source_ids is not None:
        if not isinstance(source_ids, list):
            return jsonify({"error": "source_ids must be a list of UUID strings"}), 400

    # flask.g is app-context-scoped, so without this a request served under a
    # long-lived outer app context would inherit the previous one's record.
    reset_retrieval_degradations()

    try:
        results = do_search(
            db_session=db.session,
            knowledge_base_id=kb_id,
            query=query,
            top_k=top_k,
            retrieval_method=method,
            similarity_threshold=similarity_threshold,
            filter_metadata=filter_metadata,
            source_ids=source_ids,
        )

        response_body = {
            "results": [
                {
                    "chunk_id": r.item_id,
                    "text": r.text,
                    "score": r.score,
                    "source_id": r.source_id,
                    "meta": r.meta,
                }
                for r in results
            ],
            "query": query,
            "retrieval_method": method or "auto",
            "total_results": len(results),
        }

        # A hybrid search whose keyword leg timed out still ran as hybrid and
        # still returns its vector results, so retrieval_method is unchanged;
        # this is the only signal that the answer is built from less than the
        # method implies. Omitted entirely when nothing was dropped.
        degraded = get_retrieval_degradations()
        if degraded:
            response_body["degraded"] = degraded

        return jsonify(response_body)

    except KeywordSearchTimeout as e:
        return jsonify(
            {
                "error": _keyword_timeout_message(kb_id),
                "code": "keyword_search_timeout",
                "timeout_ms": e.timeout_ms,
            }
        ), 503
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        logger.error(f"Search failed: {e}")
        return jsonify({"error": str(e)}), 500


@knowledge_bases_bp.route("/<kb_id>/build-bm25", methods=["POST"])
@require_service_role
def build_bm25_endpoint(kb_id: str):
    """Dispatch a one-shot BM25 rebuild for this KB.

    Manual operator path. It builds the index the KB's keyword leg actually
    reads (``_keyword_index_backend``): with pg_search installed and the item
    table partitioned, it reconciles the KB's ``USING bm25`` index (moving its
    rows into its own partition first if needed, and rebuilding an index whose
    tokenizer no longer matches); otherwise it re-tokenizes the entire item
    table for the KB's strategy and writes a fresh bm25s file index, replacing
    whatever was there.

    Two things the operator must know before calling it (both are repeated in
    the 202 body's ``note``):

    - For a KB whose rows are still in the item table's shared DEFAULT
      partition, the move into its own partition runs in one transaction that
      blocks writes to that whole item table -- every knowledge base on it --
      for its duration: about 5.5 s per million rows moved (4.2-8.8 s measured
      on the production schema), about 0.4-0.8 s for a 40 000-row knowledge
      base. Before that, while the move waits for indexing transactions in
      flight on the table (up to 30 s), indexing that starts on the table waits
      too: 6-9 s measured under steady indexing, also for a KB with no rows
      in DEFAULT, which otherwise blocks no writes. After the move commits,
      the moved KB has no keyword index until its bm25 index is built, 8-11 s
      per million rows: meanwhile hybrid search answers from vectors only and
      full_text search returns the keyword-timeout 503. Its secondary indexes
      follow, another 60-90 s per million rows, during which deleting a
      source's rows is slow (``bm25_status`` ``completing``). See
      ``pg_bm25_index.create_partition`` for the measurements.
    - The pg_search extension is created when the project service starts. After
      swapping in a Postgres image that provides it, restart the project
      service first; until then this builds the bm25s file index instead.
    - On Postgres 15 and 16 the image's pg_search must contain
      paradedb/paradedb#6211. The index is built concurrently while the item
      table takes writes, and without that fix the build fails or crashes the
      Postgres server (stock 0.25.9 does both). Nothing pg_search reports tells
      the two apart, so this refuses with 409 unless the server shows the fix
      (``pg_bm25_index.concurrent_build_safety``: the image sets
      ``powabase.pg_search_cic_safe = on``, Postgres 17+, pg_search 0.26.0+) or
      the ``BM25_PG_SEARCH_CONCURRENT_BUILD_SAFE`` setting vouches for it.

    Returns 202 + the Celery task id. Caller can poll ``bm25_status`` (and
    ``bm25_status_reason``) on the KB to observe completion.
    """
    err = _require_uuid(kb_id, "knowledge base id")
    if err:
        return err

    kb = _fetch_kb_or_404(kb_id)
    if isinstance(kb, tuple):  # _fetch_kb_or_404 returns a response tuple on 404
        return kb

    # Legacy rows can hold a config column as a JSON string, and the
    # keyword-timeout 503 points exactly those KBs here, so read it the same
    # way the remedy did rather than 500 on a str.
    retrieval_config = _kb_config_as_dict(kb.get("retrieval_config"))
    if retrieval_config is None:
        return jsonify(
            {
                "error": (
                    "This knowledge base's retrieval_config is not a JSON object; "
                    "save it again before building a BM25 index."
                )
            }
        ), 400
    method = retrieval_config.get("method")
    if method not in ("hybrid", "full_text"):
        return jsonify(
            {
                "error": (
                    f"KB retrieval method '{method}' does not use BM25; "
                    "this endpoint is only valid for hybrid or full_text KBs."
                )
            }
        ), 400

    # Refuse up front what build_bm25_for_kb would refuse after a 202: a
    # strategy with no BM25 item table. Same map and same chunk_embed default
    # as the task, so the two cannot disagree.
    # indexing_config is refused rather than parsed when it is not an object:
    # the build task reads it as one, and search already rejects a string
    # indexing_config, so a 202 here would only move the crash into the task.
    indexing_config = kb.get("indexing_config")
    if indexing_config is not None and not isinstance(indexing_config, dict):
        return jsonify(
            {
                "error": (
                    "This knowledge base's indexing_config is not a JSON object; "
                    "save it again before building a BM25 index."
                )
            }
        ), 400
    strategy = (indexing_config or {}).get("strategy", "chunk_embed")
    if strategy not in _STRATEGY_TO_ITEM_TABLE:
        return jsonify(
            {
                "error": (
                    f"Indexing strategy '{strategy}' has no BM25 index to build; "
                    "keyword search on this knowledge base always uses the SQL "
                    "fallback. Use vector_search instead."
                )
            }
        ), 400

    on_pg_search = _keyword_index_backend(strategy) == "pg_search"
    if on_pg_search and pg_bm25_index.concurrent_build_known_unsafe(db.session):
        return jsonify(
            {"error": _CONCURRENT_BUILD_UNSAFE_ERROR, "code": "pg_search_concurrent_build_unsafe"}
        ), 409
    try:
        if on_pg_search:
            # The operator's request is what may move the KB's rows.
            t = ensure_pg_bm25_index.delay(kb_id, allow_row_move=True)
        else:
            t = build_bm25_for_kb.delay(kb_id)
    except Exception:
        logger.exception("Failed to dispatch build-bm25 task for KB %s", kb_id)
        return jsonify({"error": "Failed to start BM25 build task"}), 503
    return jsonify(
        {
            "task_id": t.id,
            "knowledge_base_id": kb_id,
            "note": _build_bm25_note(_STRATEGY_TO_ITEM_TABLE[strategy]),
        }
    ), 202


_CONCURRENT_BUILD_UNSAFE_ERROR = (
    "No BM25 index was built: nothing shows that this database's pg_search contains "
    "the fix for building a bm25 index while the table takes writes "
    "(paradedb/paradedb#6211), and without it that build fails or crashes the database "
    "server on Postgres 15 and 16. Nothing was moved, and keyword search keeps the path "
    "it uses now. To enable it, run a Postgres image that sets "
    f"{pg_bm25_index.PG_SEARCH_CIC_SAFE_MARKER} = on in postgresql.conf, Postgres 17 or "
    "later, or pg_search 0.26.0 or later -- or, if your pg_search build contains the "
    f"fix, turn on the {pg_bm25_index.CONCURRENT_BUILD_SAFE_SETTING} setting -- then "
    "call this endpoint again."
)


def _build_bm25_note(item_table: str) -> str:
    """The operator obligations ``POST /build-bm25`` repeats in its 202 body."""
    return (
        "On a Postgres server with pg_search, the first build for a knowledge base "
        "whose rows are still in the shared DEFAULT partition moves them into its own "
        f"partition, which blocks writes to the whole {AI_SCHEMA}.{item_table} table "
        "(every knowledge base on it) for the duration of the move: about 5.5 s per "
        "million rows moved, about 0.4-0.8 s for a 40,000-row knowledge base, and no "
        "write block for a knowledge base with no rows in DEFAULT. Before it, while the "
        "move waits for indexing already running on the table (up to 30 s), indexing that "
        "starts on the table waits too. After the move, the knowledge base has no keyword "
        "index for 8-11 s per million rows while its bm25 index builds: hybrid search "
        "answers from vectors only and full_text search returns 503 until it is ready. Its "
        "secondary indexes then take another 60-90 s per million rows, during which "
        "deleting a source's rows is slow (bm25_status completing). pg_search is enabled "
        "when the project service starts: "
        "after swapping in a Postgres image that provides it, restart the project "
        "service before building, or this builds the bm25s file index instead. "
        "Poll bm25_status on the knowledge base for progress."
    )


# =============================================================================
# KB Inspector — content-viewer endpoints (C2.1)
#
# The Studio KB detail page's "inspect indexed source" modal used to read
# these tables directly via useProjectSupabaseClient().client (a PostgREST
# proxy onto the `ai` schema). C2.2 removes `ai` from PGRST_DB_SCHEMAS, so
# every such read moves here first. Response field names match the raw
# columns the old `.select('*')` / explicit-column calls actually returned
# (verified against what the page renders, not the possibly-stale
# ChunksListResponse/PageIndexNodeItem/etc. TS interfaces in ai-api.ts —
# some of those declare fields like `summary`/`content`/`level`/`parent_id`
# that no `.tsx` in the page actually reads).
# =============================================================================


def _require_indexed_source_in_kb(kb_id: str, indexed_source_id: str):
    """Error response tuple if `indexed_source_id` doesn't belong to `kb_id`; else None."""
    err = _require_uuid(indexed_source_id, "indexed source id")
    if err:
        return err
    row = db.session.execute(
        text(f"""
            SELECT 1 FROM "{AI_SCHEMA}".indexed_sources
            WHERE id = :id AND knowledge_base_id = :kb_id
        """),
        {"id": indexed_source_id, "kb_id": kb_id},
    ).fetchone()
    if not row:
        return jsonify({"error": "Indexed source not found in this knowledge base"}), 404
    return None


@knowledge_bases_bp.route("/<kb_id>/available-sources", methods=["GET"])
@require_service_role
def list_available_sources(kb_id: str):
    """Extracted sources NOT yet indexed into this KB — the "Add source" modal.

    Wraps ai.list_sources_excluding_kb(...) (migration 0023), which pushes
    the NOT EXISTS dedup + search filter into Postgres instead of shipping
    the whole ai.sources table to the browser for client-side filtering.
    """
    err = _require_uuid(kb_id, "knowledge base id")
    if err:
        return err

    q = (request.args.get("q") or "").strip() or None
    try:
        limit = min(max(int(request.args.get("limit", 50)), 1), 200)
        offset = max(int(request.args.get("offset", 0)), 0)
    except ValueError:
        return jsonify({"error": "limit/offset must be integers"}), 400

    rows = db.session.execute(
        text(f"""
            SELECT id, name, file_type, storage_path, extraction_status,
                   derivatives, metadata, total_count
            FROM "{AI_SCHEMA}".list_sources_excluding_kb(:kb_id, :q, :limit, :offset)
        """),
        {"kb_id": kb_id, "q": q, "limit": limit, "offset": offset},
    ).fetchall()

    sources = [
        {
            "id": str(r.id),
            "name": r.name,
            "file_type": r.file_type,
            "storage_path": r.storage_path,
            "extraction_status": r.extraction_status,
            "derivatives": r.derivatives,
            "metadata": r.metadata,
        }
        for r in rows
    ]
    # COUNT(*) OVER () only appears on rows that exist — zero matches means
    # zero rows back, not a single row with total_count=0. See migration 0023.
    total = rows[0].total_count if rows else 0
    return jsonify({"sources": sources, "total": total, "limit": limit, "offset": offset})


@knowledge_bases_bp.route("/<kb_id>/indexed-sources/<indexed_source_id>/chunks", methods=["GET"])
@require_service_role
def list_chunks_for_indexed_source(kb_id: str, indexed_source_id: str):
    """Paginated chunk_embed chunks for one indexed source (inspector modal)."""
    err = _require_uuid(kb_id, "knowledge base id")
    if err:
        return err
    err = _require_indexed_source_in_kb(kb_id, indexed_source_id)
    if err:
        return err

    try:
        limit = min(max(int(request.args.get("limit", 10)), 1), 200)
        offset = max(int(request.args.get("offset", 0)), 0)
    except ValueError:
        return jsonify({"error": "limit/offset must be integers"}), 400

    params = {"isid": indexed_source_id, "kb_id": kb_id}
    total = (
        db.session.execute(
            text(f"""
                SELECT COUNT(*) FROM "{AI_SCHEMA}".chunks
                WHERE indexed_source_id = :isid AND knowledge_base_id = :kb_id
            """),
            params,
        ).scalar()
        or 0
    )

    rows = db.session.execute(
        text(f"""
            SELECT id, indexed_source_id, text, chunk_index, start_char, end_char,
                   tokens, meta
            FROM "{AI_SCHEMA}".chunks
            WHERE indexed_source_id = :isid AND knowledge_base_id = :kb_id
            ORDER BY chunk_index ASC NULLS LAST, id ASC
            LIMIT :limit OFFSET :offset
        """),
        {**params, "limit": limit, "offset": offset},
    ).fetchall()

    chunks = [
        {
            "id": str(r.id),
            "indexed_source_id": str(r.indexed_source_id) if r.indexed_source_id else None,
            "text": r.text,
            "chunk_index": r.chunk_index,
            "start_char": r.start_char,
            "end_char": r.end_char,
            "tokens": r.tokens,
            "meta": r.meta,
        }
        for r in rows
    ]
    return jsonify({"chunks": chunks, "total": total, "limit": limit, "offset": offset})


def _fetch_index_nodes(table: str, indexed_source_id: str, kb_id: str) -> list[dict]:
    """Shared row-fetch for page_index_nodes / graph_index_nodes.

    `table` is always one of those two Python-literal constants passed by
    the route handlers below — never user input — so the f-string
    interpolation is not an injection surface.

    The knowledge base is named so the read prunes to its partition of
    graph_index_nodes; by indexed source alone it opens every KB's partition.
    """
    rows = db.session.execute(
        text(f"""
            SELECT id, toc_id, indexed_source_id, knowledge_base_id, source_id,
                   node_id, title, depth, parent_node_id, text, line_num, meta,
                   created_at
            FROM "{AI_SCHEMA}".{table}
            WHERE indexed_source_id = :isid AND knowledge_base_id = :kb_id
            ORDER BY id ASC
        """),
        {"isid": indexed_source_id, "kb_id": kb_id},
    ).fetchall()
    return [
        {
            "id": str(r.id),
            "toc_id": str(r.toc_id),
            "indexed_source_id": str(r.indexed_source_id) if r.indexed_source_id else None,
            "knowledge_base_id": str(r.knowledge_base_id),
            "source_id": str(r.source_id),
            "node_id": r.node_id,
            "title": r.title,
            "depth": r.depth,
            "parent_node_id": r.parent_node_id,
            "text": r.text,
            "line_num": r.line_num,
            "meta": r.meta,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


def _fetch_index_toc(table: str, indexed_source_id: str, kb_id: str) -> dict | None:
    """Shared row-fetch for page_index_toc / graph_index_toc. See _fetch_index_nodes
    docstring re: `table` not being an injection surface."""
    row = db.session.execute(
        text(f"""
            SELECT structure, doc_name, doc_description
            FROM "{AI_SCHEMA}".{table}
            WHERE indexed_source_id = :isid AND knowledge_base_id = :kb_id
        """),
        {"isid": indexed_source_id, "kb_id": kb_id},
    ).fetchone()
    if not row:
        return None
    return {
        "structure": row.structure,
        "doc_name": row.doc_name,
        "doc_description": row.doc_description,
    }


@knowledge_bases_bp.route(
    "/<kb_id>/indexed-sources/<indexed_source_id>/page-index-nodes", methods=["GET"]
)
@require_service_role
def list_page_index_nodes(kb_id: str, indexed_source_id: str):
    """All page_index nodes for one indexed source (inspector modal)."""
    err = _require_uuid(kb_id, "knowledge base id")
    if err:
        return err
    err = _require_indexed_source_in_kb(kb_id, indexed_source_id)
    if err:
        return err
    return jsonify({"nodes": _fetch_index_nodes("page_index_nodes", indexed_source_id, kb_id)})


@knowledge_bases_bp.route(
    "/<kb_id>/indexed-sources/<indexed_source_id>/page-index-toc", methods=["GET"]
)
@require_service_role
def get_page_index_toc(kb_id: str, indexed_source_id: str):
    """The page_index table-of-contents row for one indexed source, or null."""
    err = _require_uuid(kb_id, "knowledge base id")
    if err:
        return err
    err = _require_indexed_source_in_kb(kb_id, indexed_source_id)
    if err:
        return err
    return jsonify({"toc": _fetch_index_toc("page_index_toc", indexed_source_id, kb_id)})


@knowledge_bases_bp.route(
    "/<kb_id>/indexed-sources/<indexed_source_id>/graph-index-nodes", methods=["GET"]
)
@require_service_role
def list_graph_index_nodes(kb_id: str, indexed_source_id: str):
    """All graph_index nodes for one indexed source (inspector modal)."""
    err = _require_uuid(kb_id, "knowledge base id")
    if err:
        return err
    err = _require_indexed_source_in_kb(kb_id, indexed_source_id)
    if err:
        return err
    return jsonify({"nodes": _fetch_index_nodes("graph_index_nodes", indexed_source_id, kb_id)})


@knowledge_bases_bp.route(
    "/<kb_id>/indexed-sources/<indexed_source_id>/graph-index-toc", methods=["GET"]
)
@require_service_role
def get_graph_index_toc(kb_id: str, indexed_source_id: str):
    """The graph_index table-of-contents row for one indexed source, or null."""
    err = _require_uuid(kb_id, "knowledge base id")
    if err:
        return err
    err = _require_indexed_source_in_kb(kb_id, indexed_source_id)
    if err:
        return err
    return jsonify({"toc": _fetch_index_toc("graph_index_toc", indexed_source_id, kb_id)})


@knowledge_bases_bp.route(
    "/<kb_id>/indexed-sources/<indexed_source_id>/full-document", methods=["GET"]
)
@require_service_role
def get_full_document(kb_id: str, indexed_source_id: str):
    """The full_document summary row for one indexed source, or null."""
    err = _require_uuid(kb_id, "knowledge base id")
    if err:
        return err
    err = _require_indexed_source_in_kb(kb_id, indexed_source_id)
    if err:
        return err

    row = db.session.execute(
        text(f"""
            SELECT id, source_id, summary, summary_model, summary_tokens,
                   full_text_tokens, meta
            FROM "{AI_SCHEMA}".full_documents
            WHERE indexed_source_id = :isid AND knowledge_base_id = :kb_id
        """),
        {"isid": indexed_source_id, "kb_id": kb_id},
    ).fetchone()
    if not row:
        return jsonify({"document": None})
    return jsonify(
        {
            "document": {
                "id": str(row.id),
                "source_id": str(row.source_id),
                "summary": row.summary,
                "summary_model": row.summary_model,
                "summary_tokens": row.summary_tokens,
                "full_text_tokens": row.full_text_tokens,
                "meta": row.meta,
            }
        }
    )


@knowledge_bases_bp.route(
    "/<kb_id>/indexed-sources/<indexed_source_id>/doc2json-document", methods=["GET"]
)
@require_service_role
def get_doc2json_document(kb_id: str, indexed_source_id: str):
    """The doc2json extraction row for one indexed source (or null), plus the
    linked source's `derivatives` (the modal needs image/text derivative
    counts to decide image-mode vs text-mode rendering — previously a
    second PostgREST round trip from the browser)."""
    err = _require_uuid(kb_id, "knowledge base id")
    if err:
        return err
    err = _require_indexed_source_in_kb(kb_id, indexed_source_id)
    if err:
        return err

    row = db.session.execute(
        text(f"""
            SELECT id, source_id, summary, extracted_json, json_schema,
                   window_summaries, extraction_model, summary_tokens,
                   input_tokens, window_size, window_overlap, window_count, meta
            FROM "{AI_SCHEMA}".doc2json_documents
            WHERE indexed_source_id = :isid
        """),
        {"isid": indexed_source_id},
    ).fetchone()
    if not row:
        return jsonify({"document": None, "source_derivatives": None})

    source_row = db.session.execute(
        text(f"""SELECT derivatives FROM "{AI_SCHEMA}".sources WHERE id = :sid"""),
        {"sid": row.source_id},
    ).fetchone()

    return jsonify(
        {
            "document": {
                "id": str(row.id),
                "source_id": str(row.source_id),
                "summary": row.summary,
                "extracted_json": row.extracted_json,
                "json_schema": row.json_schema,
                "window_summaries": row.window_summaries,
                "extraction_model": row.extraction_model,
                "summary_tokens": row.summary_tokens,
                "input_tokens": row.input_tokens,
                "window_size": row.window_size,
                "window_overlap": row.window_overlap,
                "window_count": row.window_count,
                "meta": row.meta,
            },
            "source_derivatives": source_row.derivatives if source_row else None,
        }
    )
