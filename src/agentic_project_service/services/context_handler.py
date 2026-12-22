"""
Context Handler Service.

Encapsulates retrieval coordination across knowledge bases.
Replaces the inline retrieval logic previously duplicated in routes/agents.py.
"""

import base64
import copy
import json
import logging
import uuid
import contextvars
import dataclasses
import functools
from collections.abc import Callable, Collection, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session

from ..db import AI_SCHEMA
from .settings_registry import get_setting
from .run_provider_keys import redact, reraise_caller_key_rejection
from ..models.tenant import ContextHandlerStatus
from .knowledge_search import (
    CITATION_GRANULARITIES,
    CONTEXT_MODES,
    IMAGE_CONTEXT_MODES,
    PageCitations,
    _coerce_kb_config,
    _is_structural_item,
    _is_structural_meta,
    _pages_for_item,
    search_knowledge_base,
    search_knowledge_base_async,
    format_items_as_context,
)
from .base_vector_store import MAX_TOP_K
from .knowledge_store import RetrievedItem
from .storage import get_storage
from ..strategies import get_default_retrieval_method

logger = logging.getLogger(__name__)


# The largest row limit these paths will pass to a search. The vector store
# refuses anything above MAX_TOP_K, because it interpolates the limit into the
# SQL, and hybrid search asks each leg for twice the caller's limit before that
# check -- so half of the store's ceiling is the largest value that is safe
# whatever retrieval method a knowledge base is configured for.
SAFE_RETRIEVAL_TOP_K = MAX_TOP_K // 2


def _bounded_row_count(kb_id: str, value: Any, field: str, fallback: int | None) -> int | None:
    """A stored row count these paths can actually use, or ``fallback``.

    ``top_k`` and the reranker's ``candidate_count`` come from a knowledge
    base's stored configuration, are range-checked nowhere on the way in, and are
    invisible to whoever makes the request that reads them. The store refuses a
    limit above its own ceiling, and every caller here turns that into an empty
    result list plus one warning naming a parameter the requester never sent --
    so a knowledge base could be configured into answering nothing at all, with
    no way to tell that from "no matching chunks".

    Clamped rather than rejected, and always logged: a slightly smaller candidate
    pool is a far better answer than none, and the log is the only place the
    misconfiguration can surface. (The REST search route keeps raising its 400;
    there the value really did come from the caller.)
    """
    try:
        count = int(value)
    except (TypeError, ValueError, OverflowError):
        # OverflowError is not hypothetical: JSON has no infinity, but Flask's
        # parser accepts a bare ``Infinity`` and ``int(float('inf'))`` raises
        # here rather than in the two the obvious guard would list.
        logger.warning(
            "Knowledge base %s has a stored %s of %r, which is not a row count; "
            "using %r instead. Fix the knowledge base's retrieval configuration",
            kb_id,
            field,
            value,
            fallback,
        )
        return fallback
    if count < 1:
        # The clamp above bounds the top only, so zero used to pass straight
        # through: a knowledge base configured to retrieve nothing, answering
        # nothing, indistinguishable from one with no matching content. A
        # negative value is already loud (the store refuses it), which is what
        # made this the quiet half of the same mistake.
        logger.warning(
            "Knowledge base %s has a stored %s of %d, which would retrieve nothing at "
            "all; using %r instead. Fix the knowledge base's retrieval configuration",
            kb_id,
            field,
            count,
            fallback,
        )
        return fallback
    if count <= SAFE_RETRIEVAL_TOP_K:
        return count
    logger.warning(
        "Knowledge base %s has a stored %s of %d, above the %d rows a search can ask "
        "for; retrieving %d instead. Left as stored, this knowledge base would return "
        "no results at all. Fix the knowledge base's retrieval configuration",
        kb_id,
        field,
        count,
        SAFE_RETRIEVAL_TOP_K,
        SAFE_RETRIEVAL_TOP_K,
    )
    return SAFE_RETRIEVAL_TOP_K


def _resolve_top_k(kb_id: str, kb_config: dict[str, Any], kb_retrieval_configs: dict) -> int | None:
    """The row limit to search this knowledge base with: request, stored, default."""
    default = get_setting("KB_DEFAULT_TOP_K")
    top_k = kb_config.get("top_k") or kb_retrieval_configs.get(kb_id, {}).get("top_k", default)
    return _bounded_row_count(kb_id, top_k, "top_k", default)


def _bounded_retrieval_config(kb_id: str, kb_retrieval_configs: dict) -> dict | None:
    """This knowledge base's stored retrieval config, if its candidate pool needs bounding.

    ``None`` means "nothing to correct": the search then reads the row itself,
    exactly as before. The reranker's ``candidate_count`` is what the store is
    handed instead of ``top_k`` whenever a reranker is configured, so it is the
    one stored number that can silence a knowledge base on its own. An unusable
    value has its key dropped rather than replaced, so the search applies its own
    documented default.
    """
    stored = kb_retrieval_configs.get(kb_id)
    if not isinstance(stored, dict):
        return None
    reranker = stored.get("reranker")
    if not isinstance(reranker, dict) or reranker.get("candidate_count") is None:
        return None
    bounded = _bounded_row_count(kb_id, reranker["candidate_count"], "candidate_count", None)
    if bounded == reranker["candidate_count"]:
        return None
    corrected = {k: v for k, v in reranker.items() if k != "candidate_count"}
    if bounded is not None:
        corrected["candidate_count"] = bounded
    return {**stored, "reranker": corrected}


def _log_retrieval_error(kb_id: str, exc: Exception) -> None:
    """One line per knowledge base that answered nothing, at the right level.

    A ``ValueError`` out of a search is a contract failure, not a bad day: the
    parameters came from this knowledge base's stored configuration, and it will
    answer nothing until that is changed. Everything else keeps the warning it
    had.
    """
    if isinstance(exc, ValueError):
        logger.error(
            "KB retrieval returned nothing for %s because a search parameter was refused: "
            "%s. The parameters come from this knowledge base's stored configuration, not "
            "from the request -- check its retrieval configuration",
            kb_id,
            exc,
        )
    else:
        logger.warning(f"KB retrieval error for {kb_id}: {exc}")


def make_lightweight_retrieved_context(
    retrieved_context: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Replace full_document text with truncated preview + storage path pointer.

    Keeps DB rows small while preserving enough text for UI previews.
    """
    lightweight = []
    for item in retrieved_context:
        if not isinstance(item, dict):
            lightweight.append(item)
            continue
        full_text_path = (item.get("meta") or {}).get("full_text_path")
        if item.get("_type") == "full_document" and full_text_path:
            item_copy = {**item}
            original_text = item_copy.get("text", "")
            drop_limit = get_setting("DROPPED_ITEM_TEXT_LIMIT")
            if len(original_text) > drop_limit:
                item_copy["text"] = original_text[:drop_limit] + "\n\n[... full text in storage]"
            item_copy["full_text_path"] = full_text_path
            lightweight.append(item_copy)
        else:
            lightweight.append(item)
    # Strip base64 content and stale signed URLs from image arrays — images are
    # already in Supabase Storage and will be re-resolved to base64 on read.
    for i, item in enumerate(lightweight):
        if isinstance(item, dict) and item.get("images"):
            item_copy = {**item}
            item_copy["images"] = [
                {k: v for k, v in img.items() if k not in ("content", "url")}
                for img in item["images"]
            ]
            lightweight[i] = item_copy
    return lightweight


def _resolve_full_text_refs(
    retrieved_context: list[dict[str, Any]] | None,
) -> list[dict[str, Any]] | None:
    """Resolve full_text_path pointers back to full document text."""
    if not retrieved_context:
        return retrieved_context
    storage = None  # lazy-init: only fetch storage when needed
    resolved = []
    for item in retrieved_context:
        if isinstance(item, dict) and item.get("full_text_path"):
            if storage is None:
                storage = get_storage()
            item_copy = {**item}
            try:
                text_bytes = storage.download_from_path(item_copy["full_text_path"])
                item_copy["text"] = text_bytes.decode("utf-8")
            except Exception:
                logger.warning(
                    "Failed to resolve full_text_path %s",
                    item_copy["full_text_path"],
                )
            item_copy.pop("full_text_path", None)
            resolved.append(item_copy)
        else:
            resolved.append(item)
    return resolved


def _resolve_image_refs(
    retrieved_context: list[dict[str, Any]] | None,
) -> list[dict[str, Any]] | None:
    """Resolve image storage_path refs to inline base64 content."""
    if not retrieved_context:
        return retrieved_context
    storage = None  # lazy-init
    result = []
    for item in retrieved_context:
        if not isinstance(item, dict) or not item.get("images"):
            result.append(item)
            continue
        needs_resolution = any(
            "storage_path" in img and "content" not in img for img in item["images"]
        )
        if not needs_resolution:
            result.append(item)
            continue
        if storage is None:
            storage = get_storage()
        item_copy = {**item}
        resolved_images = []
        for img in item_copy["images"]:
            img_copy = {**img}
            if "storage_path" in img_copy and "content" not in img_copy:
                try:
                    image_bytes = storage.download_from_path(img_copy["storage_path"])
                    img_copy["content"] = base64.b64encode(image_bytes).decode("ascii")
                    img_copy.pop("url", None)  # clear stale signed URL
                    resolved_images.append(img_copy)
                except Exception:
                    logger.warning(
                        "Failed to resolve image ref %s",
                        img_copy.get("storage_path"),
                    )
                    resolved_images.append(img_copy)
            else:
                resolved_images.append(img_copy)
        item_copy["images"] = resolved_images
        result.append(item_copy)
    return result


def _resolve_page_images(
    db_session: Session,
    items: list[RetrievedItem],
    delivery_mode: str = "base64",
    visual_only_kbs: frozenset[str] = frozenset(),
) -> dict[str, list[dict]]:
    """
    Resolve page images for retrieved items from image derivatives.

    For each source referenced by the items, fetches its image derivatives
    from the DB and either generates signed URLs or downloads + base64-encodes.

    Args:
        db_session: SQLAlchemy session
        items: Retrieved items that need image resolution
        delivery_mode: "url" (signed URLs) or "base64" (inline data)
        visual_only_kbs: Knowledge bases in ``context_mode: "auto"``. Their
            items need only the pages whose image record is not flagged as
            a text page (``visual`` is not ``False``): a page flagged as
            carrying information its text misses, or not classified yet.

    Returns:
        Mapping of source_id -> [{"page": N, "content": url_or_base64}, ...]
    """
    if not items:
        return {}

    # Collect unique source_ids
    source_ids = list({item.source_id for item in items if item.source_id})
    if not source_ids:
        return {}

    # Compute the set of pages each source actually needs from its retrieved
    # items. Two cases per source:
    #   - All items expose page metadata (chunk_embed `meta.pages` or graph_index
    #     `meta.start_page`/`meta.end_page`): only fetch those pages.
    #   - At least one item lacks page metadata: conservatively fetch every
    #     image record for that source (preserves the previous behavior for
    #     unforeseen item shapes).
    #
    # Items of an auto knowledge base (``visual_only_kbs``) go in their own
    # set: they need only the pages not flagged as text pages, and an auto
    # item without pages (a whole document) needs none -- it is shown as text.
    needed_pages: dict[str, set[int]] = {}
    fetch_all_for: set[str] = set()
    visual_pages: dict[str, set[int]] = {}
    # Sources with an item that wants every kind of page (not auto).
    any_page_sources: set[str] = set()
    for item in items:
        sid = item.source_id
        if not sid:
            continue
        visual_only = item.knowledge_base_id in visual_only_kbs
        if not visual_only:
            any_page_sources.add(sid)
        if _is_structural_item(item):
            # Structural items (e.g. a graph_index document outline) have no
            # pages by construction. Counting them here would put their source
            # in fetch_all_for, which wins over needed_pages — discarding the
            # page filter for every other item from that same document.
            continue
        item_pages = _pages_for_item(item)
        if item_pages:
            (visual_pages if visual_only else needed_pages).setdefault(sid, set()).update(
                item_pages
            )
        elif not visual_only:
            fetch_all_for.add(sid)

    # Batch-fetch source derivatives
    placeholders = ", ".join(f":sid_{i}" for i in range(len(source_ids)))
    params = {f"sid_{i}": sid for i, sid in enumerate(source_ids)}
    rows = db_session.execute(
        text(f'SELECT id, derivatives FROM "{AI_SCHEMA}".sources WHERE id IN ({placeholders})'),
        params,
    ).fetchall()

    # Build source_id -> image derivative records, filtered to the pages each
    # source actually needs (unless we're falling back to "all" for that source).
    source_derivs: dict[str, list[dict]] = {}
    # (source_id, page) asked for by auto items only: if its image fails to
    # load it is listed without content, so the formatter can tell a flagged
    # page that failed from a text page.
    auto_only: set[tuple[str, int]] = set()
    for row in rows:
        sid = str(row[0])
        derivs = row[1] or {}
        image_records = derivs.get("image", [])
        if not image_records:
            continue
        if sid in fetch_all_for or (
            sid in any_page_sources and sid not in needed_pages and sid not in visual_pages
        ):
            # Fall back to fetching every image for this source.
            source_derivs[sid] = image_records
        else:
            wanted = needed_pages.get(sid, set())
            wanted_visual = visual_pages.get(sid, set())
            picked = []
            for rec in image_records:
                if rec.get("page") in wanted:
                    picked.append(rec)
                elif _shown_as_image(rec) and rec.get("page") in wanted_visual:
                    picked.append(rec)
                    auto_only.add((sid, rec.get("page")))
            if picked:
                source_derivs[sid] = picked

    if not source_derivs:
        return {}

    # Resolve content (URL or base64) for each image
    try:
        storage = get_storage()
    except Exception as e:
        logger.warning(f"Failed to initialize storage for image resolution: {e}")
        return {}

    result: dict[str, list[dict]] = {}
    for sid, image_records in source_derivs.items():
        resolved = []
        for img_rec in image_records:
            storage_path = img_rec.get("storage_path")
            page = img_rec.get("page")
            fmt = img_rec.get("format", "png")
            if not storage_path or not page:
                logger.debug(
                    "Skipping image derivative for source %s: missing %s",
                    sid,
                    "storage_path" if not storage_path else "page number",
                )
                continue

            try:
                if delivery_mode == "url":
                    # Generate publicly-reachable signed URL (1 hour expiry)
                    parts = storage_path.split("/", 1)
                    if len(parts) == 2:
                        signed_url = storage.create_signed_url(
                            bucket_id=parts[0],
                            path=parts[1],
                            expires_in=3600,
                            public=True,
                        )
                        resolved.append(
                            {
                                "page": page,
                                "content": signed_url,
                                "format": fmt,
                                "storage_path": storage_path,
                            }
                        )
                    else:
                        logger.warning(
                            "Invalid storage_path %r for source %s page %s: "
                            "expected 'bucket/path' format",
                            storage_path,
                            sid,
                            page,
                        )
                else:
                    # base64 mode (default)
                    image_bytes = storage.download_from_path(storage_path)
                    b64_data = base64.b64encode(image_bytes).decode("ascii")
                    resolved.append(
                        {
                            "page": page,
                            "content": b64_data,
                            "format": fmt,
                            "storage_path": storage_path,
                        }
                    )
            except Exception as e:
                logger.warning(f"Failed to resolve image for source {sid} page {page}: {e}")
                if (sid, page) in auto_only:
                    resolved.append(
                        {"page": page, "content": None, "format": fmt, "storage_path": storage_path}
                    )

        if resolved:
            result[sid] = resolved

    return result


_PAGE_TEXT_DOWNLOAD_WORKERS = 10
# A hit spanning more pages than this (a whole chapter, say) is not shown
# page by page in text: its pages' texts are not loaded, so it keeps its item
# label. Page images are not affected.
PAGE_TEXT_MAX_PAGES_PER_HIT = 20
# At most this many page texts are downloaded for one search; a hit whose
# pages are not all loaded keeps its item label.
PAGE_TEXT_MAX_PAGES_PER_SEARCH = 60


def _shown_as_image(image_record: dict) -> bool:
    """Auto mode: is this page shown as its image?

    Yes unless page classification flagged it as a text page (``visual`` is
    ``False``). A page not classified yet, or whose classification failed,
    is shown as its image: the safe side, as in image mode.
    """
    return image_record.get("visual") is not False


class PageTextLoader:
    """Each page's own text, from the sources' ``page_text`` derivatives.

    One loader serves one search. It reads a source's derivative records
    once, downloads only the pages asked for, caches them, and stops
    downloading after ``PAGE_TEXT_MAX_PAGES_PER_SEARCH`` pages. A page whose
    text is missing, fails to download or is over that cap is left out, and
    so are all pages of a request spanning more than
    ``PAGE_TEXT_MAX_PAGES_PER_HIT`` pages; a hit missing any page's text
    falls back to its item label.
    """

    def __init__(self, db_session: Session) -> None:
        self._db = db_session
        self._paths: dict[str, dict[int, str]] = {}
        self._texts: dict[tuple[str, int], str | None] = {}
        self._downloads = 0
        self._cap_logged = False
        self._over_limit_logged: set[str] = set()

    def prefetch(
        self,
        items: list[RetrievedItem],
        skip_pages: Mapping[str, Collection[int]] | None = None,
    ) -> dict[str, dict[int, str]]:
        """Load the pages of the items, in parallel (for text-mode hits).

        Items come in rank order; under the per-search cap the pages of better
        ranked hits are loaded first. Pages in ``skip_pages`` (source_id ->
        pages: an auto hit's pages shown as images) are not loaded.
        """
        wanted: list[tuple[str, int]] = []
        for item in items:
            if not item.source_id or _is_structural_item(item):
                continue
            pages = _pages_for_item(item)
            if pages and self._within_hit_limit(item.source_id, pages):
                skip = (skip_pages or {}).get(item.source_id, ())
                wanted.extend((item.source_id, p) for p in sorted(pages) if p not in skip)
        self._fetch(wanted)
        result: dict[str, dict[int, str]] = {}
        for sid, page in wanted:
            page_text = self._texts.get((sid, page))
            if page_text is not None:
                result.setdefault(sid, {})[page] = page_text
        return result

    def load(self, source_id: str | None, pages: list[int]) -> dict[int, str]:
        """Load these pages of one source now (a hit about to be shown as text)."""
        if not source_id or not pages or not self._within_hit_limit(source_id, pages):
            return {}
        self._fetch([(source_id, p) for p in pages])
        return {
            p: self._texts[(source_id, p)]
            for p in pages
            if self._texts.get((source_id, p)) is not None
        }

    def _within_hit_limit(self, source_id: str, pages) -> bool:
        if len(pages) <= PAGE_TEXT_MAX_PAGES_PER_HIT:
            return True
        if source_id in self._over_limit_logged:
            return False
        self._over_limit_logged.add(source_id)
        logger.info(
            "Page texts not loaded for source %s: a hit spans %d pages (limit %d); "
            "it is cited by item",
            source_id,
            len(pages),
            PAGE_TEXT_MAX_PAGES_PER_HIT,
        )
        return False

    def _load_paths(self, source_ids: list[str]) -> None:
        unknown = [sid for sid in source_ids if sid not in self._paths]
        if not unknown:
            return
        placeholders = ", ".join(f":sid_{i}" for i in range(len(unknown)))
        params = {f"sid_{i}": sid for i, sid in enumerate(unknown)}
        rows = self._db.execute(
            text(f'SELECT id, derivatives FROM "{AI_SCHEMA}".sources WHERE id IN ({placeholders})'),
            params,
        ).fetchall()
        for sid in unknown:
            self._paths[sid] = {}
        for row in rows:
            paths = self._paths.setdefault(str(row[0]), {})
            for rec in (row[1] or {}).get("page_text") or []:
                if isinstance(rec, dict) and rec.get("storage_path") and rec.get("page"):
                    paths[rec["page"]] = rec["storage_path"]

    def _fetch(self, needed: list[tuple[str, int]]) -> None:
        """Download the (source_id, page) pairs not loaded yet, in the given order."""
        if not needed:
            return
        self._load_paths(list(dict.fromkeys(sid for sid, _page in needed)))
        wanted: list[tuple[str, int, str]] = []
        queued: set[tuple[str, int]] = set()
        for sid, page in needed:
            path = self._paths.get(sid, {}).get(page)
            if path and (sid, page) not in self._texts and (sid, page) not in queued:
                queued.add((sid, page))
                wanted.append((sid, page, path))
        room = PAGE_TEXT_MAX_PAGES_PER_SEARCH - self._downloads
        if len(wanted) > room:
            if not self._cap_logged:
                logger.info(
                    "Page text downloads for this search reached the limit of %d pages; "
                    "hits missing a page text are cited by item",
                    PAGE_TEXT_MAX_PAGES_PER_SEARCH,
                )
                self._cap_logged = True
            wanted = wanted[: max(room, 0)]
        if not wanted:
            return
        try:
            storage = get_storage()
        except Exception as e:
            logger.warning("Failed to initialize storage for page texts: %s", e)
            return

        def _download(entry: tuple[str, int, str]) -> str | None:
            sid, page, path = entry
            try:
                return storage.download_from_path(path).decode("utf-8")
            except Exception as e:
                logger.warning("Failed to load page text for source %s page %s: %s", sid, page, e)
                return None

        self._downloads += len(wanted)
        workers = min(len(wanted), _PAGE_TEXT_DOWNLOAD_WORKERS)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            downloaded = list(pool.map(_download, wanted))
        for (sid, page, _path), page_text in zip(wanted, downloaded):
            self._texts[(sid, page)] = page_text


def _resolve_page_texts(
    db_session: Session,
    items: list[RetrievedItem],
) -> dict[str, dict[int, str]]:
    """Each page's own text, for the pages the items cover (see ``PageTextLoader``).

    Returns:
        Mapping of source_id -> {page: text}.
    """
    return PageTextLoader(db_session).prefetch(items)


_IMAGE_PROBE_LABELS = ("probe label one", "probe label two")


@functools.cache
def _installed_tool_results_keep_images_in_place() -> bool:
    try:
        from agentic.agent.agent import _build_tool_message
    except ImportError:
        return False
    return tool_results_keep_images_in_place(_build_tool_message)


def tool_results_keep_images_in_place(build_tool_message=None) -> bool:
    """Does the agent library keep each tool-result image tied to its text?

    A role-"tool" message must be a string, so the agent library splits a
    tool result of text and images into the text and a separate message of
    images. Page citations in image mode put a "[k] <name>, PDF page <n>"
    label directly before each image; that label still names its image after
    the split only if the library marks where each image was in the text and
    puts the same mark before the image. Without it, labels and images are
    paired only by order, which a page without an image breaks.

    This checks the behaviour itself, on the library's own message builder
    (``build_tool_message``; default: the installed library's, cached), not
    its version: a two-label, two-image result must come back with a
    distinct mark before each image that appears in the tool text after that
    image's label and before the next. Any error means no.
    """
    if build_tool_message is None:
        return _installed_tool_results_keep_images_in_place()
    first, second = _IMAGE_PROBE_LABELS
    result = [
        {"type": "text", "text": first},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
        {"type": "text", "text": second},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AQ=="}},
    ]
    try:
        tool_msg, images_msg = build_tool_message("probe", result, "knowledge_search")
        tool_text = tool_msg["content"]
        parts = images_msg["content"]
        marks = []
        for i, part in enumerate(parts):
            if isinstance(part, dict) and part.get("type") == "image_url":
                before = parts[i - 1] if i > 0 else None
                if not isinstance(before, dict) or before.get("type") != "text":
                    return False
                marks.append(before["text"].strip())
        if len(marks) != 2 or marks[0] == marks[1] or set(marks) & set(_IMAGE_PROBE_LABELS):
            return False
        at_first, at_second = tool_text.find(first), tool_text.find(second)
        mark_one, mark_two = tool_text.find(marks[0]), tool_text.find(marks[1])
        return -1 < at_first < mark_one < at_second < mark_two
    except Exception:
        return False


@functools.cache
def _log_image_page_fallback() -> None:
    """Logged once per process: the cause is the installed library, not the run."""
    logger.warning(
        "Image-mode knowledge bases are cited by item, not by page: the installed "
        "agent library does not keep tool-result images next to their labels"
    )


def _batch_fetch_source_metadata(
    db_session: Session,
    all_items: list[RetrievedItem],
    kb_display: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Batch-fetch source-level metadata for retrieved items.

    Returns a map of source_id -> {source_name, source_metadata, source_auto_metadata,
    doc_summary} used to populate document-level headers when formatting context.
    """
    source_ids = list({item.source_id for item in all_items if item.source_id})
    if not source_ids:
        return {}

    # Fetch source name + metadata
    placeholders = ", ".join(f":sid_{i}" for i in range(len(source_ids)))
    params = {f"sid_{i}": sid for i, sid in enumerate(source_ids)}
    rows = db_session.execute(
        text(
            f'SELECT id, name, metadata, auto_metadata FROM "{AI_SCHEMA}".sources '
            f"WHERE id IN ({placeholders})"
        ),
        params,
    ).fetchall()

    meta_map: dict[str, dict[str, Any]] = {}
    for row in rows:
        sid = str(row[0])
        meta_map[sid] = {
            "source_name": row[1] or "",
            "source_metadata": row[2] or {},
            "source_auto_metadata": row[3] or {},
            "doc_summary": None,
        }

    # For full_document KBs, also fetch summaries
    full_doc_kb_ids = [
        kb_id
        for kb_id, info in kb_display.items()
        if info.get("indexing_strategy") == "full_document"
    ]
    if full_doc_kb_ids and source_ids:
        kb_placeholders = ", ".join(f":fkb_{i}" for i in range(len(full_doc_kb_ids)))
        src_placeholders = ", ".join(f":fsid_{i}" for i in range(len(source_ids)))
        fd_params = {
            **{f"fkb_{i}": kid for i, kid in enumerate(full_doc_kb_ids)},
            **{f"fsid_{i}": sid for i, sid in enumerate(source_ids)},
        }
        fd_rows = db_session.execute(
            text(
                f'SELECT source_id, summary FROM "{AI_SCHEMA}".full_documents '
                f"WHERE source_id IN ({src_placeholders}) "
                f"AND knowledge_base_id IN ({kb_placeholders})"
            ),
            fd_params,
        ).fetchall()
        for row in fd_rows:
            sid = str(row[0])
            if sid in meta_map:
                meta_map[sid]["doc_summary"] = row[1]

    return meta_map


def _should_enrich_query(
    valid_kb_configs: list[dict[str, Any]],
    kb_retrieval_configs: dict[str, dict],
    kb_display: dict[str, dict[str, Any]],
) -> tuple[bool, str | None, str | None]:
    """Determine whether query enrichment should run for any KB.

    Returns (should_enrich, model, reasoning_effort) from the first KB with
    query enrichment enabled: its ``query_enrichment.model`` (None for the
    default) and ``query_enrichment.reasoning_effort`` (None to send none).

    Tree-search KBs are skipped (they use their own LLM-based selection).
    """
    for kb_config in valid_kb_configs:
        kb_id = kb_config.get("id")
        retrieval_method = kb_config.get("retrieval_method")
        db_ret_cfg = kb_retrieval_configs.get(kb_id, {})
        if not retrieval_method:
            retrieval_method = db_ret_cfg.get("method")

        # Resolve default from indexing strategy when no explicit method set
        if not retrieval_method:
            strategy = kb_display.get(kb_id, {}).get("indexing_strategy", "chunk_embed")
            try:
                retrieval_method = get_default_retrieval_method(strategy)
            except ValueError:
                continue

        # tree_search uses its own LLM selection — skip
        if retrieval_method == "tree_search":
            continue

        # Check if query enrichment is explicitly enabled
        qe_cfg = db_ret_cfg.get("query_enrichment")
        if isinstance(qe_cfg, dict) and qe_cfg.get("enabled"):
            effort = qe_cfg.get("reasoning_effort")
            return (
                True,
                qe_cfg.get("model") or None,
                effort if isinstance(effort, str) and effort else None,
            )

    return False, None, None


def _search_single_kb(
    engine,
    kb_config: dict[str, Any],
    query: str,
    kb_retrieval_configs: dict[str, dict],
    session_history: list[dict[str, Any]] | None,
    pre_enriched_query: str | None = None,
    pre_keyword_query: str | None = None,
) -> dict[str, Any]:
    """Search a single KB in a dedicated thread with its own DB session.

    Never raises — errors are captured in the return value so the caller
    can collect results from all threads without losing partial successes.
    """
    kb_id = kb_config.get("id")
    retrieval_method = kb_config.get("retrieval_method")
    thread_session = None
    try:
        thread_session = Session(bind=engine)
        results = search_knowledge_base(
            db_session=thread_session,
            knowledge_base_id=kb_id,
            query=query,
            top_k=_resolve_top_k(kb_id, kb_config, kb_retrieval_configs),
            retrieval_method=retrieval_method,
            similarity_threshold=kb_config.get("similarity_threshold", 0.0),
            filter_metadata=kb_config.get("filter_metadata"),
            retrieval_config=_bounded_retrieval_config(kb_id, kb_retrieval_configs),
            session_history=session_history,
            pre_enriched_query=pre_enriched_query,
            pre_keyword_query=pre_keyword_query,
            source_ids=kb_config.get("source_ids"),
        )
        # Determine the method actually used
        db_method = kb_retrieval_configs.get(kb_id, {}).get("method", "vector_search")
        if results:
            method = (results[0].meta or {}).get("retrieval_method", retrieval_method or db_method)
        else:
            method = retrieval_method or db_method
        return {
            "kb_id": kb_id,
            "results": results,
            "method": method,
            "error": None,
        }
    except Exception as e:
        _log_retrieval_error(kb_id, e)
        return {
            "kb_id": kb_id,
            "results": [],
            "method": None,
            "error": e,
        }
    finally:
        if thread_session is not None:
            thread_session.close()


def _load_kb_configs(
    rows: list[Any], include_chunking: bool
) -> tuple[dict[str, dict[str, Any]], dict[str, dict]]:
    """Turn ``(id, name, indexing_config, retrieval_config)`` rows into the
    display metadata and per-KB retrieval configs the retrieval paths use.

    Both configs are coerced here rather than at each read. They are
    unvalidated JSONB — the route rejects a non-object now, but rows written
    before that persist, and a JSON string is valid JSONB. The callers then
    ``.get()`` these at many sites, several of them (the enrichment hoist,
    the per-KB context mode) outside the per-KB ``try``, so a single bad row
    would fail the entire multi-KB retrieval instead of degrading one KB.

    Both retrieval paths read the same columns, so the loop lives here once:
    duplicating it is how the raw reads survived the write-side fix.
    """
    kb_display: dict[str, dict[str, Any]] = {}
    kb_retrieval_configs: dict[str, dict] = {}

    for row in rows:
        kb_id = str(row[0])
        cfg = _coerce_kb_config(row[2], "indexing_config", kb_id)
        display: dict[str, Any] = {
            "kb_name": row[1] or "",
            "indexing_strategy": cfg.get("strategy", "chunk_embed"),
        }
        if include_chunking:
            display["chunk_size"] = cfg.get("chunk_size")
            display["overlap"] = cfg.get("overlap")

        kb_display[kb_id] = display
        kb_retrieval_configs[kb_id] = _coerce_kb_config(row[3], "retrieval_config", kb_id)

    return kb_display, kb_retrieval_configs


# Config key carrying a run's per-request context_mode override. Reserved: set
# only by the runtime-KB tool build, never accepted from caller input.
RUNTIME_CONTEXT_MODE_KEY = "_runtime_context_mode"
# Same, for a runtime entry's citation_granularity.
RUNTIME_CITATION_GRANULARITY_KEY = "_runtime_citation_granularity"
_RESERVED_KB_KEYS = frozenset({RUNTIME_CONTEXT_MODE_KEY, RUNTIME_CITATION_GRANULARITY_KEY})


def strip_reserved_kb_keys(configs: Any) -> Any:
    """Return caller-supplied KB configs without internally reserved keys."""
    if not isinstance(configs, list):
        return configs
    return [
        {k: v for k, v in c.items() if k not in _RESERVED_KB_KEYS} if isinstance(c, dict) else c
        for c in configs
    ]


def _page_granularity_kbs(
    knowledge_base_configs: list[dict[str, Any]],
    kb_retrieval_configs: dict[str, dict],
) -> frozenset[str]:
    """Knowledge bases whose hits are cited by PDF page in this retrieval.

    A KB's stored ``retrieval_config.citation_granularity``, overridden by a
    runtime entry's (``RUNTIME_CITATION_GRANULARITY_KEY``). Anything but
    ``"page"`` means item granularity.
    """
    granularity: dict[str, Any] = {}
    for kb_config in knowledge_base_configs:
        kb_id = kb_config.get("id")
        if not kb_id:
            continue
        stored = (kb_retrieval_configs.get(kb_id) or {}).get("citation_granularity")
        if stored is not None and stored not in CITATION_GRANULARITIES:
            logger.warning("KB %s: unknown citation_granularity %r; citing by item", kb_id, stored)
        granularity[kb_id] = stored
        override = kb_config.get(RUNTIME_CITATION_GRANULARITY_KEY)
        if override in CITATION_GRANULARITIES:
            granularity[kb_id] = override
    return frozenset(kb_id for kb_id, value in granularity.items() if value == "page")


def execute_retrieval(
    db_session: Session,
    query: str,
    knowledge_base_configs: list[dict[str, Any]],
    max_context_tokens: int | None = None,
    session_history: list[dict[str, Any]] | None = None,
    register_items: Callable[[list[RetrievedItem]], list[int]] | None = None,
    register_page: Callable[[RetrievedItem, int, str | None], int] | None = None,
) -> dict[str, Any]:
    """
    Core retrieval orchestration over one or more knowledge bases.

    Searches each KB, merges results, formats context with token limiting,
    and builds rich metadata and error records.

    Args:
        db_session: SQLAlchemy session
        query: The search query text
        knowledge_base_configs: List of KB configs (each with 'id' and optional params)
        max_context_tokens: Maximum tokens for the formatted context
        session_history: Optional conversation history for query enrichment context
        register_items: Optional. Called once with every retrieved item, in
            score order; returns the run-wide citation key for each, which
            labels the formatted context and is recorded as ``citation_key``.
        register_page: Optional. With ``register_items``, turns on page
            citation granularity for the knowledge bases configured with
            ``citation_granularity: "page"``: their hits are not passed to
            ``register_items`` up front; instead each PDF page shown gets
            its key from ``register_page(item, page, page_text)``, recorded
            as ``page_citation_keys``. A page hit shown by its item label
            (no per-page text) gets its key from ``register_items([item])``
            when it is shown. Without both callbacks every knowledge base
            is cited by item.

    Returns:
        Dict with keys: formatted_context, retrieved_context, metadata, errors, status
    """
    if max_context_tokens is None:
        max_context_tokens = get_setting("KB_DEFAULT_MAX_CONTEXT_TOKENS")
    errors: list[dict[str, Any]] = []
    per_kb_results: dict[str, list[RetrievedItem]] = {}
    per_kb_methods: dict[str, str] = {}
    all_items: list[RetrievedItem] = []

    # Fetch KB display metadata (name, strategy, retrieval_config) for enriching items
    kb_ids = [c.get("id") for c in knowledge_base_configs if c.get("id")]
    kb_display: dict[str, dict[str, Any]] = {}
    kb_retrieval_configs: dict[str, dict] = {}
    if kb_ids:
        placeholders = ", ".join(f":kb_{i}" for i in range(len(kb_ids)))
        params = {f"kb_{i}": kid for i, kid in enumerate(kb_ids)}
        rows = db_session.execute(
            text(
                f'SELECT id, name, indexing_config, retrieval_config FROM "{AI_SCHEMA}".knowledge_bases WHERE id IN ({placeholders})'
            ),
            params,
        ).fetchall()
        kb_display, kb_retrieval_configs = _load_kb_configs(rows, include_chunking=True)

    # 1. Search each KB individually, capturing per-KB errors
    valid_kb_configs = [c for c in knowledge_base_configs if c.get("id")]
    if len(knowledge_base_configs) != len(valid_kb_configs):
        logger.warning(
            "Skipping %d KB config(s) without id",
            len(knowledge_base_configs) - len(valid_kb_configs),
        )

    # Hoist query enrichment: run once, reuse across all KBs
    query_enrichment: dict[str, Any] | None = None
    pre_enriched_query: str | None = None
    pre_keyword_query: str | None = None

    should_enrich, enrichment_model, enrichment_effort = _should_enrich_query(
        valid_kb_configs,
        kb_retrieval_configs,
        kb_display,
    )
    if should_enrich:
        from .query_enrichment import enrich_query

        from agentic.knowledge.model_config import QUERY_ENRICHMENT_DEFAULT_MODEL

        result = enrich_query(
            query=query,
            retrieval_method="hybrid",
            session_history=session_history,
            model=enrichment_model,
            reasoning_effort=enrichment_effort,
        )
        pre_enriched_query = result["enriched_query"]
        pre_keyword_query = result["keyword_query"]
        query_enrichment = {
            "original_query": query,
            "enriched_query": pre_enriched_query,
            "keyword_query": pre_keyword_query,
            "model": enrichment_model or QUERY_ENRICHMENT_DEFAULT_MODEL,
            "reasoning_effort": enrichment_effort,
            "method": "llm_enrichment",
        }
        if result.get("error"):
            query_enrichment["error"] = result["error"]
    else:
        # Extract tokens for debug display when using tokenization-based search
        # Check if any KB uses full_text or hybrid (which benefit from token display)
        uses_sparse_search = any(
            (
                kb_config.get("retrieval_method")
                or kb_retrieval_configs.get(kb_config.get("id"), {}).get("method")
                or "vector_search"
            )
            in ("full_text", "hybrid")
            for kb_config in valid_kb_configs
        )
        if uses_sparse_search:
            from .sparse_retrieval.query_context import QueryContextBuilder

            builder = QueryContextBuilder()
            extracted_tokens = builder.extract_context_terms(query, session_history)
            if extracted_tokens:
                query_enrichment = {
                    "original_query": query,
                    "extracted_tokens": extracted_tokens,
                    "token_count": len(extracted_tokens),
                    "method": "tokenization",
                }

    def _collect_outcome(outcome: dict[str, Any]) -> None:
        """Accumulate a single KB search outcome into shared result lists."""
        kb_id = outcome["kb_id"]
        if outcome["error"] is not None:
            # A run on its caller's keys fails on a rejected key (no fallback).
            reraise_caller_key_rejection(outcome["error"])
            errors.append(
                {
                    "type": "kb_retrieval_error",
                    "knowledge_base_id": kb_id,
                    # Stored in ai.context_handlers.errors: never a key.
                    "message": redact(str(outcome["error"])),
                    "error_type": type(outcome["error"]).__name__,
                    "timestamp": datetime.now(UTC).isoformat(),
                }
            )
            return
        per_kb_results[kb_id] = outcome["results"]
        per_kb_methods[kb_id] = outcome["method"]
        all_items.extend(outcome["results"])

    if len(valid_kb_configs) == 1:
        # Fast path: single KB — use the caller's session directly, no threading
        kb_config = valid_kb_configs[0]
        kb_id = kb_config["id"]
        retrieval_method = kb_config.get("retrieval_method")
        try:
            results = search_knowledge_base(
                db_session=db_session,
                knowledge_base_id=kb_id,
                query=query,
                top_k=_resolve_top_k(kb_id, kb_config, kb_retrieval_configs),
                retrieval_method=retrieval_method,
                similarity_threshold=kb_config.get("similarity_threshold", 0.0),
                filter_metadata=kb_config.get("filter_metadata"),
                retrieval_config=_bounded_retrieval_config(kb_id, kb_retrieval_configs),
                session_history=session_history,
                pre_enriched_query=pre_enriched_query,
                pre_keyword_query=pre_keyword_query,
                source_ids=kb_config.get("source_ids"),
            )
            db_method = kb_retrieval_configs.get(kb_id, {}).get("method", "vector_search")
            if results:
                method = (results[0].meta or {}).get(
                    "retrieval_method", retrieval_method or db_method
                )
            else:
                method = retrieval_method or db_method
            _collect_outcome(
                {
                    "kb_id": kb_id,
                    "results": results,
                    "method": method,
                    "error": None,
                }
            )
        except Exception as e:
            _log_retrieval_error(kb_id, e)
            _collect_outcome(
                {
                    "kb_id": kb_id,
                    "results": [],
                    "method": None,
                    "error": e,
                }
            )
    elif len(valid_kb_configs) > 1:
        # Parallel path: multiple KBs — each thread gets its own DB session
        engine = db_session.get_bind()
        max_workers = min(len(valid_kb_configs), get_setting("MAX_SEARCH_WORKERS"))

        # ThreadPoolExecutor.submit does NOT propagate contextvars to
        # workers (see agentic.agent.agent + services/run_context for
        # the full pattern + rationale). Capture a FRESH copy of the
        # parent context PER submission and submit ``ctx.run`` so each
        # _search_single_kb worker sees the bound billing run_id —
        # otherwise its inner search_knowledge_base call falls back to
        # uuid4 idempotency keys and multi-KB retries double-charge for
        # vector_search / metadata_enrichment / reranker_call. A single
        # shared parent_ctx would fail with "cannot enter context: ...
        # is already entered" because Context.run accepts only one entry.
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_kb = {
                executor.submit(
                    contextvars.copy_context().run,
                    _search_single_kb,
                    engine,
                    kb_config,
                    query,
                    kb_retrieval_configs,
                    session_history,
                    pre_enriched_query,
                    pre_keyword_query,
                ): kb_config
                for kb_config in valid_kb_configs
            }
            for future in as_completed(future_to_kb):
                outcome = future.result()
                _collect_outcome(outcome)

    # 2. Sort all items by score descending
    all_items.sort(key=lambda x: x.score, reverse=True)

    # 2a. Batch-fetch source metadata and inject into items
    source_meta_map = _batch_fetch_source_metadata(db_session, all_items, kb_display)
    for item in all_items:
        sm = source_meta_map.get(item.source_id, {})
        if item.meta is None:
            item.meta = {}
        item.meta.setdefault("source_name", sm.get("source_name", ""))
        item.meta.setdefault("doc_name", sm.get("source_name", ""))
        if sm.get("doc_summary"):
            item.meta.setdefault("doc_summary", sm["doc_summary"])

    # 2b. Determine per-KB context mode and resolve images if needed
    per_kb_context_mode: dict[str, str] = {}
    for kb_id in kb_ids:
        ret_cfg = kb_retrieval_configs.get(kb_id, {})
        per_kb_context_mode[kb_id] = ret_cfg.get("context_mode", "text")
    # A per-run override travels under RUNTIME_CONTEXT_MODE_KEY, which only the
    # runtime-KB validator and tool build set; the preload path and
    # POST /context-handlers strip it from caller input, so attached and
    # preload knowledge bases keep their stored mode.
    for kb_config in knowledge_base_configs:
        if kb_config.get(RUNTIME_CONTEXT_MODE_KEY) in CONTEXT_MODES:
            per_kb_context_mode[kb_config["id"]] = kb_config[RUNTIME_CONTEXT_MODE_KEY]

    logger.info(
        "Context mode per KB: %s",
        {kb_id: mode for kb_id, mode in per_kb_context_mode.items()},
    )

    any_image_mode = any(mode in IMAGE_CONTEXT_MODES for mode in per_kb_context_mode.values())
    logger.info("any_image_mode=%s", any_image_mode)
    # Auto-mode KBs: only their pages flagged as needing the image are images.
    auto_kbs = frozenset(kb for kb, mode in per_kb_context_mode.items() if mode == "auto")

    source_image_map: dict[str, list[dict]] = {}
    image_delivery = get_setting("DEFAULT_IMAGE_DELIVERY")
    if any_image_mode:
        # Only resolve for items from image- and auto-mode KBs
        image_items = [
            item
            for item in all_items
            if per_kb_context_mode.get(item.knowledge_base_id) in IMAGE_CONTEXT_MODES
        ]
        logger.info("Image mode active, resolving page images for %d items", len(image_items))
        # Use image_delivery from the first image- or auto-mode KB's config
        for kb_id, mode in per_kb_context_mode.items():
            if mode in IMAGE_CONTEXT_MODES:
                image_delivery = kb_retrieval_configs.get(kb_id, {}).get(
                    "image_delivery", get_setting("DEFAULT_IMAGE_DELIVERY")
                )
                break
        # Check if URL mode is viable (requires a public storage URL)
        if image_delivery == "url":
            try:
                _storage_check = get_storage()
                if not _storage_check.has_public_url():
                    logger.warning(
                        "image_delivery='url' requested but STORAGE_PUBLIC_URL is not set; "
                        "falling back to base64"
                    )
                    image_delivery = "base64"
            except Exception as e:
                logger.warning(f"URL delivery viability check failed, falling back to base64: {e}")
                image_delivery = "base64"
        # Passed only when there is one, so a resolver without the parameter
        # (an older stub) still serves image mode.
        visual_only = {"visual_only_kbs": auto_kbs} if auto_kbs else {}
        source_image_map = _resolve_page_images(
            db_session, image_items, delivery_mode=image_delivery, **visual_only
        )
        source_ids_needed = list({item.source_id for item in image_items if item.source_id})
        logger.info(
            "Resolved images for %d/%d sources, total image records: %d",
            len(source_image_map),
            len(source_ids_needed),
            sum(len(v) for v in source_image_map.values()),
        )

    # 3. Format context with token limiting. Hits cited by page are not
    # registered here: each page gets its key when it is shown.
    page_kbs: frozenset[str] = frozenset()
    if register_items is not None and register_page is not None:
        page_kbs = _page_granularity_kbs(knowledge_base_configs, kb_retrieval_configs)
    image_page_kbs = {kb for kb in page_kbs if per_kb_context_mode.get(kb) in IMAGE_CONTEXT_MODES}
    if image_page_kbs and not tool_results_keep_images_in_place():
        # Their labels would reach the model apart from their images.
        _log_image_page_fallback()
        page_kbs = page_kbs - image_page_kbs
    page_citations: PageCitations | None = None
    if page_kbs and any(item.knowledge_base_id in page_kbs for item in all_items):
        # Text-mode page hits show their page texts, so those are loaded up
        # front, in parallel; image-mode hits load a page's text only when it
        # is shown as text (a fallback). Auto-mode hits load the texts of
        # their pages that have no image to show, up front too.
        loader = PageTextLoader(db_session)
        text_page_items = [
            item
            for item in all_items
            if item.knowledge_base_id in page_kbs
            and per_kb_context_mode.get(item.knowledge_base_id) != "image"
        ]
        prefetch_options = {}
        if auto_kbs & page_kbs:
            prefetch_options["skip_pages"] = {
                sid: {img.get("page") for img in images if img.get("content")}
                for sid, images in source_image_map.items()
            }

        def _register_item_fallback(item: RetrievedItem) -> int:
            logger.debug("Page-cited hit %s shown by its item label", item.item_id)
            marked = dataclasses.replace(
                item, meta={**(item.meta or {}), "citation_granularity": "item_fallback"}
            )
            return register_items([marked])[0]

        page_citations = PageCitations(
            knowledge_base_ids=page_kbs,
            register_page=register_page,
            register_item=_register_item_fallback,
            page_texts=(
                loader.prefetch(text_page_items, **prefetch_options) if text_page_items else {}
            ),
            load_page_texts=loader.load,
        )
        item_positions = [
            i for i, item in enumerate(all_items) if item.knowledge_base_id not in page_kbs
        ]
        labels: list[int | None] | None = [None] * len(all_items)
        if item_positions:
            item_labels = register_items([all_items[i] for i in item_positions])
            for position, key in zip(item_positions, item_labels):
                labels[position] = key
    else:
        labels = register_items(all_items) if register_items is not None and all_items else None
    formatted_context, diagnostics = format_items_as_context(
        all_items,
        max_tokens=max_context_tokens,
        per_kb_context_mode=per_kb_context_mode if any_image_mode else None,
        source_image_map=source_image_map if any_image_mode else None,
        image_delivery=image_delivery,
        group_by_document=True,
        labels=labels,
        overflow_text_max_tokens=get_setting("KB_IMAGE_TEXT_FALLBACK_MAX_TOKENS"),
        page_citations=page_citations,
    )

    logger.info(
        "format_items_as_context returned type=%s (list=%s, len=%s)",
        type(formatted_context).__name__,
        isinstance(formatted_context, list),
        len(formatted_context) if isinstance(formatted_context, (str, list)) else "N/A",
    )

    # 4. Track which items were included vs dropped
    included_set = set(diagnostics.get("included_indices", []))
    items_dropped = diagnostics.get("items_dropped", 0)

    if items_dropped > 0:
        # Build both a flat list (backward-compat) and a per-KB breakdown
        # so callers can see which knowledge base each dropped item belongs to.
        dropped_item_ids = []
        dropped_items_by_kb: dict[str, dict] = {}
        for i in range(len(all_items)):
            if i not in included_set:
                item = all_items[i]
                dropped_item_ids.append(item.item_id)
                kb_id = item.knowledge_base_id or "unknown"
                if kb_id not in dropped_items_by_kb:
                    dropped_items_by_kb[kb_id] = {
                        "kb_name": kb_display.get(kb_id, {}).get("kb_name", ""),
                        "dropped_item_ids": [],
                    }
                dropped_items_by_kb[kb_id]["dropped_item_ids"].append(item.item_id)
        errors.append(
            {
                "type": "context_truncation",
                "items_dropped": items_dropped,
                "dropped_item_ids": dropped_item_ids,  # flat list (backward-compat)
                "dropped_items_by_kb": dropped_items_by_kb,  # keyed by kb_id with name + ids
                "reason": f"exceeded max_context_tokens ({max_context_tokens})",
                "token_limit": diagnostics.get("token_limit"),
                "estimated_tokens_at_drop": diagnostics.get("estimated_tokens_used"),
            }
        )

    # 5. Build retrieved_context (diagnostics + item dicts)
    def _get_retrieval_score(c):
        meta = c.meta or {}
        for key in ("vector_similarity_score", "hybrid_search_score", "bm25_score"):
            if key in meta:
                return meta[key]
        return c.score

    drop_text_limit = get_setting("DROPPED_ITEM_TEXT_LIMIT")
    retrieved_items_list = [
        {
            "_type": (
                "page_index_node"
                if (c.meta or {}).get("retrieval_method") == "tree_search"
                else (
                    "full_document"
                    if kb_display.get(c.knowledge_base_id, {}).get("indexing_strategy")
                    == "full_document"
                    else "text_embedding_chunk"
                )
            ),
            "id": c.item_id,
            "text": (
                c.text
                if idx in included_set
                else (
                    c.text[:drop_text_limit] + "\n\n[... truncated]"
                    if len(c.text) > drop_text_limit
                    else c.text
                )
            ),
            "score": c.score,
            "retrieval_score": _get_retrieval_score(c),
            "reranker_score": (c.meta or {}).get("reranker_score"),
            "source_id": c.source_id,
            "source_name": (c.meta or {}).get("source_name", ""),
            "knowledge_base_id": c.knowledge_base_id,
            "meta": c.meta or {},
            "included_in_context": idx in included_set,
            "kb_name": kb_display.get(c.knowledge_base_id, {}).get("kb_name", ""),
            "indexing_strategy": kb_display.get(c.knowledge_base_id, {}).get(
                "indexing_strategy", ""
            ),
            "chunk_size": kb_display.get(c.knowledge_base_id, {}).get("chunk_size"),
            "overlap": kb_display.get(c.knowledge_base_id, {}).get("overlap"),
            "retrieval_method": per_kb_methods.get(
                c.knowledge_base_id, (c.meta or {}).get("retrieval_method", "")
            ),
        }
        for idx, c in enumerate(all_items)
    ]

    # Attach matched page images to items for frontend debugging
    if source_image_map:
        for item_dict in retrieved_items_list:
            meta = item_dict.get("meta") or {}
            pages = meta.get("pages", [])
            source_id = item_dict.get("source_id")
            # Structural items (a graph_index outline) have no pages, so the
            # empty-pages branch below would attach every image of a source
            # that real hits already cover precisely.
            if source_id and source_id in source_image_map and not _is_structural_meta(meta):
                # A failed flagged page is listed without content (auto mode).
                source_images = [img for img in source_image_map[source_id] if img.get("content")]
                if pages:
                    matched = [img for img in source_images if img.get("page") in pages]
                else:
                    # Full-document items — attach all images
                    matched = sorted(source_images, key=lambda x: x.get("page", 0))
                if matched:
                    item_dict["images"] = matched

    # Transfer enrichment metadata from RetrievedItem.meta to retrieved_items_list
    for idx, item_dict in enumerate(retrieved_items_list):
        enrichment = (all_items[idx].meta or {}).get("enrichment")
        if enrichment:
            item_dict["enrichment_metadata"] = enrichment

    if labels is not None:
        for idx, item_dict in enumerate(retrieved_items_list):
            if labels[idx] is not None:
                item_dict["citation_key"] = labels[idx]
    if page_citations is not None:
        for entry in diagnostics.get("item_citation_keys", []):
            retrieved_items_list[entry["index"]]["citation_key"] = entry["key"]
        for entry in diagnostics.get("page_citations", []):
            keys = retrieved_items_list[entry["index"]].setdefault("page_citation_keys", [])
            pair = {"page": entry["page"], "key": entry["key"]}
            if pair not in keys:
                keys.append(pair)

    retrieved_context = [{"_type": "retrieval_diagnostics", **diagnostics}] + retrieved_items_list

    # 6. Build per-KB metadata
    total_tokens_retrieved = 0
    per_kb_meta: list[dict[str, Any]] = []
    for kb_id, kb_items in per_kb_results.items():
        kb_item_ids = [c.item_id for c in kb_items]
        kb_included = sum(
            1 for i, c in enumerate(all_items) if c.knowledge_base_id == kb_id and i in included_set
        )
        kb_dropped = len(kb_items) - kb_included
        estimated_tokens = sum(len(c.text) // 4 for c in kb_items)
        total_tokens_retrieved += estimated_tokens
        # Extract reranker info from first reranked item in this KB (if any)
        reranked_item = next(
            (c for c in kb_items if (c.meta or {}).get("reranker_score") is not None),
            None,
        )
        kb_meta = {
            "knowledge_base_id": kb_id,
            "items_retrieved": len(kb_items),
            "items_included": kb_included,
            "items_dropped": kb_dropped,
            "estimated_tokens": estimated_tokens,
            "item_ids": kb_item_ids,
            "retrieval_method": per_kb_methods.get(kb_id, "vector_search"),
        }
        if reranked_item:
            rr_cfg = (reranked_item.meta or {}).get("reranker_config", {})
            kb_meta["reranker"] = {
                "model": rr_cfg.get("model", ""),
                "config": rr_cfg,
            }
        per_kb_meta.append(kb_meta)

    metadata = {
        "total_tokens_retrieved": total_tokens_retrieved,
        "total_items_retrieved": len(all_items),
        "total_items_included": diagnostics.get("items_included", 0),
        "total_items_dropped": items_dropped,
        "token_limit": diagnostics.get("token_limit"),
        "estimated_tokens_used": diagnostics.get("estimated_tokens_used", 0),
        "per_kb": per_kb_meta,
    }

    if not all_items and errors and all(e["type"] == "kb_retrieval_error" for e in errors):
        status = ContextHandlerStatus.FAILED
    else:
        status = ContextHandlerStatus.COMPLETED

    return {
        "formatted_context": formatted_context,
        "retrieved_context": retrieved_context,
        "metadata": metadata,
        "errors": errors,
        "status": status.value,
        "query_enrichment": query_enrichment,
    }


async def execute_retrieval_async(
    db_session: Session,
    query: str,
    knowledge_base_configs: list[dict[str, Any]],
    max_context_tokens: int | None = None,
) -> dict[str, Any]:
    """Async variant of execute_retrieval for use inside a running event loop.

    Simplified single-KB path used by the workflow engine's async agent blocks.
    Uses search_knowledge_base_async() which awaits store methods directly
    instead of wrapping them with asyncio.run().
    """
    if max_context_tokens is None:
        max_context_tokens = get_setting("KB_DEFAULT_MAX_CONTEXT_TOKENS")
    errors: list[dict[str, Any]] = []
    all_items: list[RetrievedItem] = []
    per_kb_results: dict[str, list[RetrievedItem]] = {}
    per_kb_methods: dict[str, str] = {}

    valid_kb_configs = [c for c in knowledge_base_configs if c.get("id")]
    if not valid_kb_configs:
        return {
            "formatted_context": "",
            "retrieved_context": [],
            "metadata": {},
            "errors": [],
            "status": ContextHandlerStatus.COMPLETED.value,
            "query_enrichment": None,
        }

    # Fetch KB display metadata
    kb_ids = [c.get("id") for c in valid_kb_configs]
    kb_display: dict[str, dict[str, Any]] = {}
    kb_retrieval_configs: dict[str, dict] = {}
    if kb_ids:
        placeholders = ", ".join(f":kb_{i}" for i in range(len(kb_ids)))
        params = {f"kb_{i}": kid for i, kid in enumerate(kb_ids)}
        rows = db_session.execute(
            text(
                f'SELECT id, name, indexing_config, retrieval_config FROM "{AI_SCHEMA}".knowledge_bases WHERE id IN ({placeholders})'
            ),
            params,
        ).fetchall()
        kb_display, kb_retrieval_configs = _load_kb_configs(rows, include_chunking=False)

    # Search each KB
    for kb_config in valid_kb_configs:
        kb_id = kb_config["id"]
        retrieval_method = kb_config.get("retrieval_method")
        try:
            results = await search_knowledge_base_async(
                db_session=db_session,
                knowledge_base_id=kb_id,
                query=query,
                top_k=_resolve_top_k(kb_id, kb_config, kb_retrieval_configs),
                retrieval_method=retrieval_method,
                similarity_threshold=kb_config.get("similarity_threshold", 0.0),
                filter_metadata=kb_config.get("filter_metadata"),
                retrieval_config=_bounded_retrieval_config(kb_id, kb_retrieval_configs),
                source_ids=kb_config.get("source_ids"),
            )
            db_method = kb_retrieval_configs.get(kb_id, {}).get("method", "vector_search")
            if results:
                method = (results[0].meta or {}).get(
                    "retrieval_method", retrieval_method or db_method
                )
            else:
                method = retrieval_method or db_method
            per_kb_results[kb_id] = results
            per_kb_methods[kb_id] = method
            all_items.extend(results)
        except Exception as e:
            reraise_caller_key_rejection(e)
            _log_retrieval_error(kb_id, e)
            errors.append(
                {
                    "type": "kb_retrieval_error",
                    "knowledge_base_id": kb_id,
                    "message": redact(str(e)),
                    "error_type": type(e).__name__,
                    "timestamp": datetime.now(UTC).isoformat(),
                }
            )

    all_items.sort(key=lambda x: x.score, reverse=True)

    # Inject source metadata
    source_meta_map = _batch_fetch_source_metadata(db_session, all_items, kb_display)
    for item in all_items:
        sm = source_meta_map.get(item.source_id, {})
        if item.meta is None:
            item.meta = {}
        item.meta.setdefault("source_name", sm.get("source_name", ""))
        item.meta.setdefault("doc_name", sm.get("source_name", ""))

    # Format context
    formatted_context, diagnostics = format_items_as_context(
        all_items,
        max_tokens=max_context_tokens,
        group_by_document=True,
    )

    if not all_items and errors:
        status = ContextHandlerStatus.FAILED
    else:
        status = ContextHandlerStatus.COMPLETED

    return {
        "formatted_context": formatted_context,
        "retrieved_context": [],
        "metadata": {
            "total_items_retrieved": len(all_items),
            "total_items_included": diagnostics.get("items_included", 0),
            "total_items_dropped": diagnostics.get("items_dropped", 0),
        },
        "errors": errors,
        "status": status.value,
        "query_enrichment": None,
    }


def strip_tool_call_images(
    tool_calls: list[dict[str, Any]],
    events: list[dict[str, Any]],
    db_session: Session,
) -> list[dict[str, Any]]:
    """Replace base64 image_url blocks in tool_call results with image_ref placeholders.

    Uses context handler diagnostics (image_refs) to map each image block to its
    storage_path, following the same pattern as formatted_context persistence.
    """
    if not tool_calls:
        return tool_calls

    # Build tool_name → [context_handler_id, ...] from events (order of appearance)
    tool_handler_map: dict[str, list[str]] = {}
    for e in events:
        if e.get("type") == "context_handler_created":
            name = e.get("tool_name", "")
            tool_handler_map.setdefault(name, []).append(e["context_handler_id"])

    if not tool_handler_map:
        return tool_calls

    # Build tool_name → [image_refs, ...] by fetching each context handler's diagnostics
    tool_image_refs: dict[str, list[list[dict]]] = {}
    for tool_name, handler_ids in tool_handler_map.items():
        refs_list = []
        for hid in handler_ids:
            try:
                row = db_session.execute(
                    text(f"""
                        SELECT retrieved_context
                        FROM "{AI_SCHEMA}".context_handlers
                        WHERE id = :id
                    """),
                    {"id": hid},
                ).fetchone()
                if row and row[0]:
                    ctx = row[0] if isinstance(row[0], list) else json.loads(row[0])
                    diag = ctx[0] if ctx else {}
                    refs_list.append(diag.get("image_refs", []))
                else:
                    refs_list.append([])
            except Exception:
                logger.warning("Failed to fetch image_refs for handler %s", hid)
                refs_list.append([])
        tool_image_refs[tool_name] = refs_list

    # Deep-copy and strip base64 from tool_call results
    stripped = copy.deepcopy(tool_calls)
    # Track consumption index per tool_name
    tool_consume_idx: dict[str, int] = {}

    for tc in stripped:
        result = tc.get("result")
        if not isinstance(result, list):
            continue
        tool_name = tc.get("tool_name", "")
        if tool_name not in tool_image_refs:
            continue

        idx = tool_consume_idx.get(tool_name, 0)
        refs_for_call = tool_image_refs[tool_name]
        if idx >= len(refs_for_call):
            continue
        image_refs = refs_for_call[idx]
        tool_consume_idx[tool_name] = idx + 1

        if not image_refs:
            continue

        ref_by_index = {r["block_index"]: r for r in image_refs}

        # The tool result has a header block prepended by _make_search_handler,
        # so formatted_context block at index N is at result index N + 1.
        for i, block in enumerate(result):
            if not isinstance(block, dict):
                continue
            fc_index = i - 1  # offset for header block
            if fc_index in ref_by_index:
                ref = ref_by_index[fc_index]
                result[i] = {
                    "type": "image_ref",
                    "storage_path": ref["storage_path"],
                    "format": ref.get("format", "png"),
                }

    return stripped


def resolve_tool_call_image_refs(
    tool_calls: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Resolve image_ref blocks in tool_call results to image_url with data URLs.

    Downloads image bytes from Supabase Storage and encodes as base64 data URLs,
    matching the pattern in _parse_formatted_context. Signed URLs are not used
    because storage_url may be a Docker-internal address unreachable by browsers.
    """
    if not tool_calls:
        return tool_calls

    # Fast path: check if any resolution needed
    needs_resolution = False
    for tc in tool_calls:
        result = tc.get("result")
        if isinstance(result, list):
            for block in result:
                if isinstance(block, dict) and block.get("type") == "image_ref":
                    needs_resolution = True
                    break
        if needs_resolution:
            break

    if not needs_resolution:
        return tool_calls

    storage = get_storage()

    for tc in tool_calls:
        result = tc.get("result")
        if not isinstance(result, list):
            continue
        for i, block in enumerate(result):
            if not isinstance(block, dict) or block.get("type") != "image_ref":
                continue
            path = block.get("storage_path", "")
            fmt = block.get("format", "png")
            try:
                image_bytes = storage.download_from_path(path)
                b64 = base64.b64encode(image_bytes).decode("ascii")
                mime = "image/jpeg" if fmt in ("jpg", "jpeg") else f"image/{fmt}"
                result[i] = {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{b64}"},
                }
            except Exception:
                logger.warning("Failed to resolve tool_call image_ref: %s", path)
                result[i] = {
                    "type": "text",
                    "text": f"[Image unavailable: {path}]",
                }

    return tool_calls


def persist_context_handler(
    db_session: Session,
    query: str,
    knowledge_base_configs: list[dict[str, Any]],
    max_context_tokens: int,
    retrieval_result: dict[str, Any],
) -> str:
    """
    Persist a context handler record to the database.

    Args:
        db_session: SQLAlchemy session
        query: The original search query
        knowledge_base_configs: KB configs used
        max_context_tokens: Token limit used
        retrieval_result: Result dict from execute_retrieval()

    Returns:
        The handler's UUID string
    """
    handler_id = str(uuid.uuid4())
    now = datetime.now(UTC)

    # formatted_context can be str (text mode) or list[dict] (image mode)
    formatted_ctx = retrieval_result["formatted_context"]
    if isinstance(formatted_ctx, list):
        # Strip base64 image data for storage — keep only storage path references.
        # Images are already stored in Supabase Storage; re-resolved on retrieval.
        # Image ref metadata lives in retrieval diagnostics (not in the content
        # blocks themselves, which must stay OpenAI-schema-clean).
        retrieved_ctx = retrieval_result.get("retrieved_context", [])
        diag = retrieved_ctx[0] if retrieved_ctx else {}
        image_refs = diag.get("image_refs", [])
        ref_by_index = {r["block_index"]: r for r in image_refs}

        lightweight_ctx = []
        for idx, block in enumerate(formatted_ctx):
            if idx in ref_by_index:
                ref = ref_by_index[idx]
                lightweight_ctx.append(
                    {
                        "type": "image_ref",
                        "storage_path": ref["storage_path"],
                        "format": ref.get("format", "png"),
                    }
                )
            else:
                lightweight_ctx.append(block)
        formatted_ctx_for_db = json.dumps(lightweight_ctx)
    else:
        formatted_ctx_for_db = formatted_ctx

    db_session.execute(
        text(f"""
            INSERT INTO "{AI_SCHEMA}".context_handlers
            (id, query, status, knowledge_base_configs, max_context_tokens,
             retrieved_context, metadata, errors, formatted_context,
             created_at, completed_at)
            VALUES (:id, :query, :status, CAST(:knowledge_base_configs AS jsonb),
                    :max_context_tokens, CAST(:retrieved_context AS jsonb),
                    CAST(:metadata AS jsonb), CAST(:errors AS jsonb),
                    :formatted_context, :created_at, :completed_at)
        """),
        {
            "id": handler_id,
            "query": query,
            "status": retrieval_result["status"],
            "knowledge_base_configs": json.dumps(knowledge_base_configs),
            "max_context_tokens": max_context_tokens,
            "retrieved_context": json.dumps(
                make_lightweight_retrieved_context(retrieval_result["retrieved_context"])
            ),
            "metadata": json.dumps(retrieval_result["metadata"]),
            "errors": json.dumps(retrieval_result["errors"]),
            "formatted_context": formatted_ctx_for_db,
            "created_at": now,
            "completed_at": now,
        },
    )

    return handler_id


def _parse_formatted_context(raw: Any) -> Any:
    """Parse formatted_context back from DB: JSON arrays become list[dict].

    Resolves lightweight image_ref blocks (persisted without base64 data) back
    into image_url blocks with signed URLs from Supabase Storage.
    """
    if isinstance(raw, str) and raw.startswith("["):
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return raw
        # Re-resolve image_ref blocks to signed URLs
        if isinstance(parsed, list):
            needs_resolution = any(
                isinstance(b, dict) and b.get("type") == "image_ref" for b in parsed
            )
            if needs_resolution:
                try:
                    storage = get_storage()
                    for block in parsed:
                        if isinstance(block, dict) and block.get("type") == "image_ref":
                            path = block.get("storage_path", "")
                            fmt = block.get("format", "png")
                            try:
                                image_bytes = storage.download_from_path(path)
                                b64 = base64.b64encode(image_bytes).decode("ascii")
                                mime = "image/jpeg" if fmt in ("jpg", "jpeg") else f"image/{fmt}"
                                block["type"] = "image_url"
                                block["image_url"] = {"url": f"data:{mime};base64,{b64}"}
                                block.pop("storage_path", None)
                                block.pop("format", None)
                            except Exception:
                                logger.warning(
                                    "Failed to resolve image_ref block: %s",
                                    path,
                                )
                                block["type"] = "text"
                                block["text"] = f"[Image unavailable: {path}]"
                                block.pop("storage_path", None)
                                block.pop("format", None)
                except Exception as e:
                    logger.warning(
                        "Failed to resolve image_ref blocks: %s",
                        e,
                    )
                    for block in parsed:
                        if isinstance(block, dict) and block.get("type") == "image_ref":
                            path = block.get("storage_path", "")
                            block["type"] = "text"
                            block["text"] = f"[Image unavailable: {path}]"
                            block.pop("storage_path", None)
                            block.pop("format", None)
        return parsed
    return raw


def list_context_handlers(
    db_session: Session,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """List context handlers with pagination. Returns (handlers, total_count).

    Omits retrieved_context and formatted_context from the list view
    since these can be large (base64 images). Use get_context_handler()
    for full details.
    """
    result = db_session.execute(
        text(f"""
            SELECT id, query, status, knowledge_base_configs, max_context_tokens,
                   metadata, errors, created_at, completed_at
            FROM "{AI_SCHEMA}".context_handlers
            ORDER BY created_at DESC
            LIMIT :limit OFFSET :offset
        """),
        {"limit": limit, "offset": offset},
    )

    handlers = []
    for row in result:
        handlers.append(
            {
                "id": str(row[0]),
                "query": row[1],
                "status": row[2],
                "knowledge_base_configs": row[3] or [],
                "max_context_tokens": row[4],
                "metadata": row[5] or {},
                "errors": row[6] or [],
                "created_at": row[7].isoformat() if row[7] else None,
                "completed_at": row[8].isoformat() if row[8] else None,
            }
        )

    count_result = db_session.execute(text(f'SELECT COUNT(*) FROM "{AI_SCHEMA}".context_handlers'))
    total = count_result.scalar()

    return handlers, total


def get_context_handler(
    db_session: Session,
    handler_id: str,
    resolve_text: bool = True,
) -> dict[str, Any] | None:
    """
    Fetch a context handler by ID.

    Args:
        db_session: SQLAlchemy session
        handler_id: The context handler UUID
        resolve_text: If True, resolve full_text_path pointers back to full
            document text (for API responses). If False, return pointer-based
            format (for storing in agent_runs).

    Returns:
        Dict representation of the handler, or None if not found
    """
    result = db_session.execute(
        text(f"""
            SELECT id, query, status, knowledge_base_configs, max_context_tokens,
                   retrieved_context, metadata, errors, formatted_context,
                   created_at, completed_at
            FROM "{AI_SCHEMA}".context_handlers
            WHERE id = :id
        """),
        {"id": handler_id},
    )
    row = result.fetchone()
    if not row:
        return None

    retrieved_context = row[5]
    if resolve_text and retrieved_context:
        retrieved_context = _resolve_full_text_refs(retrieved_context)
        retrieved_context = _resolve_image_refs(retrieved_context)

    return {
        "id": str(row[0]),
        "query": row[1],
        "status": row[2],
        "knowledge_base_configs": row[3] or [],
        "max_context_tokens": row[4],
        "retrieved_context": retrieved_context,
        "metadata": row[6] or {},
        "errors": row[7] or [],
        "formatted_context": _parse_formatted_context(row[8]),
        "created_at": row[9].isoformat() if row[9] else None,
        "completed_at": row[10].isoformat() if row[10] else None,
    }


def create_and_execute(
    db_session: Session,
    query: str,
    knowledge_base_configs: list[dict[str, Any]],
    max_context_tokens: int | None = None,
    session_history: list[dict[str, Any]] | None = None,
    register_items: Callable[[list[RetrievedItem]], list[int]] | None = None,
    register_page: Callable[[RetrievedItem, int, str | None], int] | None = None,
) -> tuple[str, dict[str, Any]]:
    """
    Convenience function: execute retrieval then persist the result.

    Returns:
        Tuple of (handler_id, retrieval_result)
    """
    result = execute_retrieval(
        db_session=db_session,
        query=query,
        knowledge_base_configs=knowledge_base_configs,
        max_context_tokens=max_context_tokens,
        session_history=session_history,
        register_items=register_items,
        register_page=register_page,
    )

    handler_id = persist_context_handler(
        db_session=db_session,
        query=query,
        knowledge_base_configs=knowledge_base_configs,
        max_context_tokens=max_context_tokens,
        retrieval_result=result,
    )

    return handler_id, result
