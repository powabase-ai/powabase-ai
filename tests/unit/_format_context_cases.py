"""Inputs for the item-granularity snapshot of ``format_items_as_context``.

Each case is a set of keyword arguments for ``format_items_as_context``. The
expected outputs in ``format_context_item_mode_golden.json`` were recorded by
running these cases against the formatter as it was before page-granularity
citations existed, so the snapshot test proves the default output did not
change. This module imports nothing from the service, so the same cases can
be run against an older checkout to re-record the snapshot.
"""

from __future__ import annotations

from typing import Any

from agentic.knowledge.models import RetrievedItem

KB_IMG = "kb-img"
KB_TXT = "kb-txt"


def _item(
    item_id: str,
    source_id: str | None,
    *,
    kb: str = KB_TXT,
    score: float = 0.9,
    text: str | None = None,
    **meta: Any,
) -> RetrievedItem:
    return RetrievedItem(
        item_id=item_id,
        text=f"body of {item_id}" if text is None else text,
        score=score,
        source_id=source_id,
        knowledge_base_id=kb,
        meta=meta,
    )


def _images(source_id: str, pages: list[int], **extra: Any) -> list[dict]:
    return [{"page": p, "content": f"b64-{source_id}-{p}", "format": "png", **extra} for p in pages]


def _text_items() -> list[RetrievedItem]:
    return [
        _item(
            "c1",
            "src-a",
            score=0.95,
            pages=[3, 4],
            title="Delivery",
            doc_name="a.pdf",
            source_name="a.pdf",
            doc_summary="A supply contract.",
            enrichment={"party": "Seller"},
        ),
        _item("c2", "src-b", score=0.9, pages=[7], doc_name="b.pdf", source_name="b.pdf"),
        _item("c3", "src-a", score=0.8, pages=[4], title="Delivery", doc_name="a.pdf"),
        _item("c4", "src-a", score=0.7, pages=[9], doc_name="a.pdf"),
        _item("c5", None, score=0.6),
    ]


def _image_items() -> list[RetrievedItem]:
    return [
        _item(
            "n1",
            "src-a",
            kb=KB_IMG,
            score=0.95,
            pages=[264, 265, 266],
            title="Terms",
            doc_name="manual.pdf",
            source_name="manual.pdf",
        ),
        _item("n2", "src-a", kb=KB_IMG, score=0.9, start_page=265, end_page=266),
        _item("n3", "src-a", kb=KB_IMG, score=0.85, start_page=266, end_page=267),
        _item("n4", "src-b", kb=KB_IMG, score=0.8, pages=[1], doc_name="b.pdf"),
        _item("n5", "src-c", kb=KB_IMG, score=0.75, pages=[5], doc_name="c.pdf"),
        _item("t1", "src-t", kb=KB_TXT, score=0.7, pages=[2], doc_name="t.pdf"),
        _item("t2", "src-t", kb=KB_TXT, score=0.65, pages=[2], doc_name="t.pdf"),
        _item(
            "o1",
            "src-a",
            kb=KB_IMG,
            score=0.6,
            retrieval_method="graph_toc",
            text="1 Terms\n2 Delivery",
        ),
        _item("n6", "src-d", kb=KB_IMG, score=0.55, doc_name="d.pdf"),
        _item("n7", "src-a", kb=KB_IMG, score=0.5, pages=[300], text=""),
    ]


def _image_map(**extra: Any) -> dict[str, list[dict]]:
    return {
        "src-a": _images("src-a", [264, 265, 266, 267], **extra),
        "src-b": _images("src-b", [1], **extra),
        # src-c has no image for page 5: the hit falls back to its text.
        "src-c": _images("src-c", [6], **extra),
        "src-d": _images("src-d", [2, 1], **extra),
    }


def _image_kwargs(**overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "items": _image_items(),
        "max_tokens": 64000,
        "per_kb_context_mode": {KB_IMG: "image", KB_TXT: "text"},
        "source_image_map": _image_map(),
    }
    kwargs.update(overrides)
    return kwargs


def cases() -> dict[str, dict[str, Any]]:
    """name -> keyword arguments for ``format_items_as_context``."""
    return {
        "text_grouped": {"items": _text_items()},
        "text_grouped_labels": {"items": _text_items(), "labels": [11, 12, 13, 14, 15]},
        "text_grouped_budget": {"items": _text_items(), "max_tokens": 30},
        "text_grouped_partial": {"items": _text_items(), "max_tokens": 60},
        "text_grouped_citations": {
            "items": _text_items(),
            "max_tokens": 400,
            "citations_enabled": True,
        },
        "text_flat": {"items": _text_items(), "group_by_document": False},
        "text_flat_no_source_info": {
            "items": _text_items(),
            "group_by_document": False,
            "include_source_info": False,
        },
        "text_flat_budget": {"items": _text_items(), "group_by_document": False, "max_tokens": 20},
        "image_grouped": _image_kwargs(),
        "image_grouped_labels": _image_kwargs(labels=list(range(21, 31))),
        "image_grouped_url": _image_kwargs(image_delivery="url"),
        "image_grouped_jpg": _image_kwargs(source_image_map=_image_map(format="jpg")),
        "image_grouped_refs": _image_kwargs(source_image_map=_image_map(storage_path="b/p.png")),
        "image_grouped_overflow": _image_kwargs(max_tokens=2500),
        "image_grouped_overflow_capped": _image_kwargs(max_tokens=2500, overflow_text_max_tokens=8),
        "image_grouped_no_overflow": _image_kwargs(max_tokens=2500, overflow_text_max_tokens=0),
        "image_grouped_tiny": _image_kwargs(max_tokens=5),
        "image_grouped_partial": _image_kwargs(max_tokens=4200, overflow_text_max_tokens=0),
        "image_grouped_partial_overflow": _image_kwargs(
            max_tokens=4200, overflow_text_max_tokens=30
        ),
        "image_grouped_no_content": _image_kwargs(
            source_image_map={
                "src-a": [
                    {"page": 264, "content": "b64-a", "format": "png"},
                    {"page": 265, "content": "", "format": "png"},
                    {"page": 266, "format": "png"},
                ],
                "src-b": [{"page": 1, "format": "png"}],
            }
        ),
        "image_flat": _image_kwargs(group_by_document=False),
        "image_flat_no_source_info": _image_kwargs(
            group_by_document=False, include_source_info=False
        ),
        "image_flat_overflow": _image_kwargs(group_by_document=False, max_tokens=2500),
        "image_flat_no_content": _image_kwargs(
            group_by_document=False,
            source_image_map={"src-a": [{"page": 264, "format": "png"}]},
        ),
    }
