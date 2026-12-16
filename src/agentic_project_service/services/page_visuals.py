"""Which pages of a source need their page image (``context_mode: "auto"``).

A knowledge base in auto mode shows a retrieved page as its page image only
when the page carries information its extracted text misses (a photo, a
medical image, a diagram, handwriting, a stamp, a table whose layout
matters, text the extraction lost), and as its text otherwise. Whether a page
needs its image is decided once per page and stored on the page's image
record in ``ai.sources.derivatives["image"]``:

``visual``
    ``True``: show the image; ``False``: show the text. Absent: not
    classified yet, or classification failed. Auto mode shows such a page as
    its image (the safe side, as in image mode).
``visual_category``
    Why: ``picture`` (by rule), one of ``CATEGORIES`` (by
    the model), or ``text`` when the page does not need its image.
``visual_by``
    ``rule`` or ``model``.

The rule runs first and needs no model call: a page whose extracted text
marks a picture (an OCR image placeholder) and holds little other text needs
its image. Every other page -- a page with almost no text too, which may be
blank or an unread scan -- is shown,
with its extracted text, to a vision model (``PAGE_VISUAL_MODEL``, or the
knowledge base's ``retrieval_config.page_visuals.model``), which answers yes
or no and a category. A failed call leaves the page unclassified; it never
raises into indexing.

A source's flags live with its image records, so a re-extraction, which
writes new records, drops them, and a source shared by several knowledge
bases is classified once.
"""

from __future__ import annotations

import base64
import contextvars
import json
import logging
import re
import threading
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Any

from agentic.llm.retired_models import resolve as resolve_retired_model

from .llm_call import with_llm_key
from .settings_registry import SETTINGS_REGISTRY, get_setting

logger = logging.getLogger(__name__)

# What the model may name as the reason a page needs its image.
CATEGORIES = (
    "photo",
    "medical_image",
    "diagram",
    "chart",
    "handwriting",
    "stamp_or_signature",
    "table_layout",
    "missing_text",
    "other",
)
# The category of a page that does not need its image.
TEXT_CATEGORY = "text"

# A page marked as a picture by the OCR needs its image, without a model
# call, when the rest of its text is shorter than this: a photo or figure
# page with a caption. With more text (a logo on a letter) the model decides.
PICTURE_PAGE_MAX_TEXT_CHARS = 200
# The extracted text sent to the model with the page image, at most.
MAX_TEXT_CHARS = 6000
# The model's reply is a short JSON object; the room is for reasoning models.
MAX_OUTPUT_TOKENS = 4000
CALL_TIMEOUT_SECONDS = 120
# Retries of one call (litellm), on top of the first attempt.
CALL_RETRIES = 1
# This many failed pages in a row stop a source's run (provider down, or a
# model that refuses images): each further page would cost a timeout.
MAX_CONSECUTIVE_FAILURES = 5

# OCR picture placeholders: Mistral OCR's "![img-0.jpeg]" (with its "(url)"
# when not annotated) followed by its annotation "**{"image_type": ...}**",
# any markdown image, and an HTML <img>.
_ANNOTATION_RE = re.compile(r"\*\*\{.*?\}\*\*", re.DOTALL)
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\](?:\([^)]*\))?")
_HTML_IMAGE_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)

SYSTEM_PROMPT = f"""\
You check one page of a document. You get the page image and the text that \
was extracted from it (by OCR or from the PDF's text layer). When this page \
is retrieved later, a reader gets only that text, unless you say the image \
is needed.

Decide whether the page image carries information a reader needs that the \
extracted text misses or gets wrong. Answer yes for:
- photos, medical images (X-ray, MRI, CT, ultrasound), drawings, sketches, \
diagrams, maps or charts;
- handwriting (notes, corrections, filled-in fields) the text does not capture;
- stamps, seals or signatures whose content or presence the text does not capture;
- tables or forms whose layout carries meaning the text loses (columns mixed \
up, ticked boxes, marked fields);
- text on the page that is missing from the extracted text or garbled in it.
Answer no when the extracted text already captures what matters: printed \
text, tables the text reproduces, logos, letterheads, decoration, page \
numbers, blank space.

Reply with JSON only, no other text:
{{"needs_image": true or false, "category": one of {json.dumps(list(CATEGORIES))} \
when true, "none" when false}}"""


@dataclass(frozen=True)
class PageVisual:
    """Whether a page needs its image, why, and who decided."""

    visual: bool
    category: str
    by: str  # "rule" or "model"


def _strip_pictures(text: str) -> tuple[str, int]:
    """The text without OCR picture placeholders, and how many there were."""
    pictures = len(_MD_IMAGE_RE.findall(text)) + len(_HTML_IMAGE_RE.findall(text))
    text = _ANNOTATION_RE.sub(" ", text)
    text = _MD_IMAGE_RE.sub(" ", text)
    text = _HTML_IMAGE_RE.sub(" ", text)
    return text, pictures


def classify_by_rule(page_text: str | None) -> PageVisual | None:
    """A page that needs its image by rule, or None to ask the model."""
    rest, pictures = _strip_pictures(page_text or "")
    rest_chars = len(re.sub(r"\s+", "", rest))
    if pictures and rest_chars < PICTURE_PAGE_MAX_TEXT_CHARS:
        return PageVisual(True, "picture", "rule")
    # A page with almost no text and no picture placeholder is a blank page or
    # a scan the OCR could not read: only the model can tell which, and a
    # blank page should not be sent as an image.
    return None


def _first_json_object(raw: str) -> dict | None:
    start = raw.find("{")
    while start != -1:
        depth = 0
        for end in range(start, len(raw)):
            if raw[end] == "{":
                depth += 1
            elif raw[end] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(raw[start : end + 1])
                    except ValueError:
                        break
                    return value if isinstance(value, dict) else None
        start = raw.find("{", start + 1)
    return None


def parse_reply(raw: str | None) -> PageVisual | None:
    """The model's answer, or None when it cannot be read."""
    parsed = _first_json_object(raw or "")
    if not parsed or "needs_image" not in parsed:
        return None
    needs = parsed["needs_image"]
    if isinstance(needs, str):
        needs = {"yes": True, "true": True, "no": False, "false": False}.get(needs.strip().lower())
    if not isinstance(needs, bool):
        return None
    if not needs:
        return PageVisual(False, TEXT_CATEGORY, "model")
    category = str(parsed.get("category") or "").strip().lower()
    return PageVisual(True, category if category in CATEGORIES else "other", "model")


def _image_mime(fmt: str | None) -> str:
    fmt = (fmt or "png").lower()
    return "image/jpeg" if fmt in ("jpg", "jpeg") else f"image/{fmt}"


def build_messages(image: bytes, fmt: str | None, page_text: str) -> list[dict]:
    """The classification request for one page."""
    text = page_text or ""
    if len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS] + "\n[... cut]"
    data_url = f"data:{_image_mime(fmt)};base64,{base64.b64encode(image).decode('ascii')}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"Extracted text of the page:\n<<<\n{text}\n>>>"},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        },
    ]


def classify_with_model(
    image: bytes,
    fmt: str | None,
    page_text: str,
    *,
    model: str,
    reasoning_effort: str | None,
) -> PageVisual | None:
    """Ask the vision model about one page; None when that fails. Never raises."""
    try:
        import litellm
        from agentic.llm.routing import maybe_route_through_responses, reasoning_call_kwargs

        routed = maybe_route_through_responses(model, reasoning_effort)
        extra: dict[str, Any] = reasoning_call_kwargs(reasoning_effort, routed)
        try:
            if litellm.supports_response_schema(model=routed):
                extra["response_format"] = {"type": "json_object"}
        except Exception:  # an unknown model: no structured output
            logger.debug("No response schema support known for %s", routed)
        with with_llm_key(model) as api_key:
            response = litellm.completion(
                model=routed,
                messages=build_messages(image, fmt, page_text),
                temperature=0,
                max_tokens=MAX_OUTPUT_TOKENS,
                drop_params=True,
                timeout=CALL_TIMEOUT_SECONDS,
                num_retries=CALL_RETRIES,
                metadata={"stage": "page_visuals"},
                api_key=api_key,
                **extra,
            )
        raw = response.choices[0].message.content or ""
    except Exception as e:
        logger.warning("Page classification call failed (%s): %s", model, type(e).__name__)
        logger.debug("Page classification error detail", exc_info=True)
        return None
    result = parse_reply(raw)
    if result is None:
        logger.warning("Page classification reply unreadable (%s, %d chars)", model, len(raw))
    return result


def classifier_options(retrieval_config: Mapping[str, Any] | None) -> tuple[str, str | None]:
    """The model and reasoning effort for a knowledge base's pages.

    ``retrieval_config.page_visuals.model`` / ``.reasoning_effort`` when the
    knowledge base sets them, else the project's ``PAGE_VISUAL_MODEL`` /
    ``PAGE_VISUAL_REASONING_EFFORT`` (an empty effort sends none).
    """
    own = (retrieval_config or {}).get("page_visuals") if retrieval_config else None
    own = own if isinstance(own, Mapping) else {}
    model = own.get("model") or get_setting("PAGE_VISUAL_MODEL")
    effort = own.get("reasoning_effort") or get_setting("PAGE_VISUAL_REASONING_EFFORT") or None
    return model, effort


def page_visuals_config_error(retrieval_config: Mapping[str, Any]) -> str | None:
    """Why a retrieval_config's ``page_visuals`` block is not usable, if it is not."""
    block = retrieval_config.get("page_visuals")
    if block is None:
        return None
    if not isinstance(block, Mapping):
        return "retrieval_config.page_visuals must be an object"
    for key in ("model", "reasoning_effort"):
        value = block.get(key)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            return f"retrieval_config.page_visuals.{key} must be a non-empty string"
    # The same choices as the project settings: a text-only model or a
    # mistyped effort would make every call fail, and the KB would quietly
    # show every page as an image. A model OpenAI has shut down is checked as
    # the model it now runs as, so a KB saved with one still saves.
    model = block.get("model")
    if (
        model is not None
        and resolve_retired_model(model) not in SETTINGS_REGISTRY["PAGE_VISUAL_MODEL"].choices
    ):
        return (
            "retrieval_config.page_visuals.model must be a vision model from "
            "PAGE_VISUAL_MODEL's choices"
        )
    efforts = [c for c in SETTINGS_REGISTRY["PAGE_VISUAL_REASONING_EFFORT"].choices if c]
    effort = block.get("reasoning_effort")
    if effort is not None and effort not in efforts:
        return "retrieval_config.page_visuals.reasoning_effort must be one of: " + ", ".join(
            efforts
        )
    return None


def _page_text_paths(derivatives: Mapping[str, Any]) -> dict[int, str]:
    paths: dict[int, str] = {}
    for rec in derivatives.get("page_text") or []:
        if isinstance(rec, dict) and rec.get("page") and rec.get("storage_path"):
            paths[rec["page"]] = rec["storage_path"]
    return paths


def classify_pages(
    derivatives: Mapping[str, Any],
    storage: Any,
    ask: Callable[[bytes, str | None, str], PageVisual | None],
    *,
    concurrency: int = 4,
    force: bool = False,
    batch_size: int | None = None,
    on_batch: Callable[[dict[str, PageVisual]], bool] | None = None,
    max_consecutive_failures: int = MAX_CONSECUTIVE_FAILURES,
    on_tick: Callable[[], object] | None = None,
    tick_seconds: float = 60.0,
) -> tuple[dict[str, PageVisual], dict[str, Any]]:
    """Classify a source's page images.

    ``ask(image_bytes, format, page_text)`` is the model call. Pages already
    classified are skipped unless ``force``. Returns the result per image
    ``storage_path`` (failed pages have none) and counts. Never raises for a
    page: a page whose text or image cannot be loaded, or whose model call
    fails, is counted as failed and left unclassified.

    Pages are classified ``batch_size`` at a time (default: all at once);
    ``on_batch(results)`` gets each batch's results as it finishes, and
    returning ``False`` stops the run (``stopped``). After
    ``max_consecutive_failures`` failed pages in a row the run stops too
    (``aborted``): the provider is down or the model refuses images, and
    every further page would cost a timeout. Pages not reached are counted
    as ``not_run`` and stay unclassified; ``failed_in_a_row`` is the longest
    run of consecutive failures.

    ``on_tick()`` is called on the caller's thread at least every
    ``tick_seconds`` while a batch is classified (the caller's heartbeat:
    a slow batch must not let its claim go stale).
    """
    records = [
        rec
        for rec in derivatives.get("image") or []
        if isinstance(rec, dict) and rec.get("storage_path") and rec.get("page")
    ]
    todo = [rec for rec in records if force or "visual" not in rec]
    text_paths = _page_text_paths(derivatives)
    lock = threading.Lock()
    streak = [0]
    longest = [0]
    abort = threading.Event()

    def one(rec: dict) -> PageVisual | None | object:
        if abort.is_set():
            return _NOT_RUN
        outcome = _classify_one(rec, text_paths, storage, ask)
        with lock:
            streak[0] = 0 if outcome is not None else streak[0] + 1
            longest[0] = max(longest[0], streak[0])
            if streak[0] >= max_consecutive_failures:
                abort.set()
        return outcome

    results: dict[str, PageVisual] = {}
    failed = not_run = 0
    stopped = False
    size = batch_size or max(len(todo), 1)
    workers = max(1, min(concurrency, len(todo)))
    for start in range(0, len(todo), size):
        batch = todo[start : start + size]
        if abort.is_set() or stopped:
            not_run += len(batch)
            continue
        # Each page runs in a copy of the caller's context: the model call
        # needs the task's billing context and its cached provider keys
        # (``cached_byok_resolver``), which a plain worker thread would not
        # see -- it would read the keys from the database, outside the app.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(contextvars.copy_context().run, one, rec) for rec in batch]
            pending = set(futures)
            while pending:
                _done, pending = wait(pending, timeout=tick_seconds)
                if pending and on_tick is not None:
                    on_tick()
            outcomes = [f.result() for f in futures]
        batch_results = {}
        for rec, outcome in zip(batch, outcomes):
            if outcome is _NOT_RUN:
                not_run += 1
            elif outcome is None:
                failed += 1
            else:
                batch_results[rec["storage_path"]] = outcome
        results.update(batch_results)
        if on_batch is not None and on_batch(batch_results) is False:
            stopped = True
    if abort.is_set():
        logger.warning(
            "Page classification stopped after %d failed pages in a row (%d pages not run)",
            max_consecutive_failures,
            not_run,
        )
    stats = {
        "pages": len(records),
        "classified": len(results),
        "by_rule": sum(1 for r in results.values() if r.by == "rule"),
        "by_model": sum(1 for r in results.values() if r.by == "model"),
        "failed": failed,
        "visual": sum(1 for r in results.values() if r.visual),
        "text": sum(1 for r in results.values() if not r.visual),
        "skipped": len(records) - len(todo),
        "not_run": not_run,
        "failed_in_a_row": longest[0],
        "aborted": abort.is_set(),
        "stopped": stopped,
    }
    return results, stats


_NOT_RUN = object()


def _classify_one(
    rec: dict,
    text_paths: Mapping[int, str],
    storage: Any,
    ask: Callable[[bytes, str | None, str], PageVisual | None],
) -> PageVisual | None:
    page = rec["page"]
    page_text = ""
    path = text_paths.get(page)
    if path:
        try:
            page_text = storage.download_from_path(path).decode("utf-8", "replace")
        except Exception as e:
            logger.warning("Page %s text not loaded for classification: %s", page, e)
            return None
    by_rule = classify_by_rule(page_text)
    if by_rule is not None:
        return by_rule
    try:
        image = storage.download_from_path(rec["storage_path"])
    except Exception as e:
        logger.warning("Page %s image not loaded for classification: %s", page, e)
        return None
    return ask(image, rec.get("format"), page_text)


def merge_page_visuals(
    derivatives: Mapping[str, Any], results: Mapping[str, PageVisual]
) -> dict[str, Any]:
    """``derivatives`` with each result written onto its image record.

    Matched by storage path, so a result for an image a re-extraction
    replaced meanwhile is dropped. The input is not changed.
    """
    merged = dict(derivatives)
    images = []
    for rec in derivatives.get("image") or []:
        result = results.get(rec.get("storage_path")) if isinstance(rec, dict) else None
        if result is not None:
            rec = {
                **rec,
                "visual": result.visual,
                "visual_category": result.category,
                "visual_by": result.by,
            }
        images.append(rec)
    if "image" in derivatives:
        merged["image"] = images
    return merged


def count_page_visuals(derivatives: Mapping[str, Any] | None) -> dict[str, int]:
    """How a source's pages are classified."""
    records = [r for r in (derivatives or {}).get("image") or [] if isinstance(r, dict)]
    return {
        "pages": len(records),
        "visual": sum(1 for r in records if r.get("visual") is True),
        "text": sum(1 for r in records if r.get("visual") is False),
        "unclassified": sum(1 for r in records if "visual" not in r),
    }
