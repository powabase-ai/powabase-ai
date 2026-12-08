"""Page-granularity citations in ``format_items_as_context``.

A knowledge base whose retrieval config sets ``citation_granularity: "page"``
gets one citation unit per PDF page shown, instead of one per hit. Each page
reaches the model as a text block ``[k] <source name>, PDF page <n>``: in
image mode directly before that page's image, in text mode followed by that
page's own text (from the ``page_text`` derivatives). A hit's ``[k] [Section:
... | Pages: a-b]`` label is not emitted; the ``--- Document: "..." ---``
header stays.

Keys are registered only for pages actually shown, through the
``register_page`` callback; the same page shown again reuses its key. When a
hit has no per-page text to show, it falls back to the item-level label, with
a key registered (through ``register_item``) only if it is shown.
"""

from __future__ import annotations

from typing import Any

import pytest
from agentic.knowledge.models import RetrievedItem

from agentic_project_service.services.citation_registry import (
    CitationRegistry,
    kb_chunk_unit_from_item,
    kb_page_unit_from_item,
)
from agentic_project_service.services.knowledge_search import (
    PAGE_CITATION_NOTE,
    TOKENS_PER_IMAGE,
    PageCitations,
    format_items_as_context,
)

KB = "kb-pages"
KB_ITEM = "kb-items"
SRC = "src-a"
NAME = "manual.pdf"
LEFT_OUT = "(text only: page image left out to fit the context budget)"


def _hit(
    item_id: str,
    pages: list[int] | None = None,
    *,
    kb: str = KB,
    source_id: str = SRC,
    text: str | None = None,
    score: float = 0.9,
    **meta: Any,
) -> RetrievedItem:
    meta = {"title": "Terms", "doc_name": NAME, "source_name": NAME, **meta}
    if pages is not None:
        meta["pages"] = pages
    return RetrievedItem(
        item_id=item_id,
        text=f"body of {item_id}" if text is None else text,
        score=score,
        source_id=source_id,
        knowledge_base_id=kb,
        meta=meta,
    )


def _images(pages, source_id: str = SRC, **extra) -> list[dict]:
    return [{"page": p, "content": f"b64-{source_id}-{p}", "format": "png", **extra} for p in pages]


class Recorder:
    """A run's registry, recording what the formatter registered."""

    def __init__(self, registry: CitationRegistry | None = None) -> None:
        self.registry = registry if registry is not None else CitationRegistry()
        self.pages: list[tuple[str, int]] = []
        self.items: list[str] = []

    def register_page(self, item: RetrievedItem, page: int, page_text: str | None) -> int:
        self.pages.append((item.item_id, page))
        unit = kb_page_unit_from_item(
            item, page, page_text, tool_name="knowledge_search", call_id="c1"
        )
        return self.registry.register_page(unit)

    def register_item(self, item: RetrievedItem) -> int:
        self.items.append(item.item_id)
        return self.registry.register(
            kb_chunk_unit_from_item(item, tool_name="knowledge_search", call_id="c1")
        )

    def options(self, page_texts=None, kbs=(KB,)) -> PageCitations:
        return PageCitations(
            knowledge_base_ids=frozenset(kbs),
            register_page=self.register_page,
            register_item=self.register_item,
            page_texts=page_texts or {},
        )


def _image_run(items, image_map, rec: Recorder, page_texts=None, **kwargs):
    kwargs.setdefault("max_tokens", 64000)
    labels = kwargs.pop("labels", [None] * len(items))
    blocks, diag = format_items_as_context(
        items,
        per_kb_context_mode={KB: "image", KB_ITEM: "image"},
        source_image_map=image_map,
        labels=labels,
        page_citations=rec.options(page_texts),
        **kwargs,
    )
    assert isinstance(blocks, list)
    return blocks, diag


def _text_run(items, rec: Recorder, page_texts=None, **kwargs):
    labels = kwargs.pop("labels", [None] * len(items))
    context, diag = format_items_as_context(
        items, labels=labels, page_citations=rec.options(page_texts), **kwargs
    )
    return context, diag


def _texts(blocks) -> list[str]:
    return [b["text"] for b in blocks if b["type"] == "text"]


def _img(page: int, source_id: str = SRC) -> dict:
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,b64-{source_id}-{page}"},
    }


def _txt(text: str) -> dict:
    return {"type": "text", "text": text}


NOTE = _txt(PAGE_CITATION_NOTE)


class TestImageMode:
    def test_each_page_image_is_directly_preceded_by_its_own_key_and_page(self):
        rec = Recorder()
        blocks, _ = _image_run([_hit("n1", [264, 265, 266])], {SRC: _images([264, 265, 266])}, rec)

        assert blocks == [
            _txt(f'--- Document: "{NAME}" ---'),
            _txt(f"[1] {NAME}, PDF page 264"),
            _img(264),
            _txt(f"[2] {NAME}, PDF page 265"),
            _img(265),
            _txt(f"[3] {NAME}, PDF page 266"),
            _img(266),
            NOTE,
        ]

    def test_each_page_is_its_own_unit(self):
        rec = Recorder()
        _image_run([_hit("n1", [264, 265])], {SRC: _images([264, 265])}, rec)

        units = rec.registry.citation_map()
        assert [(u["meta"]["page"], u["meta"]["pages"]) for u in units.values()] == [
            (264, [264]),
            (265, [265]),
        ]
        assert all(u["meta"]["citation_granularity"] == "page" for u in units.values())
        assert rec.items == []

    def test_the_item_label_is_not_emitted(self):
        rec = Recorder()
        blocks, _ = _image_run([_hit("n1", [264, 265])], {SRC: _images([264, 265])}, rec)

        assert not any("Section:" in t or "Pages:" in t for t in _texts(blocks))

    def test_a_graph_range_hit_is_labelled_per_page(self):
        rec = Recorder()
        item = _hit("n1", None, start_page=7, end_page=8)
        blocks, _ = _image_run([item], {SRC: _images([7, 8])}, rec)

        assert _texts(blocks)[1:3] == [f"[1] {NAME}, PDF page 7", f"[2] {NAME}, PDF page 8"]

    def test_the_source_name_falls_back_to_the_document_name(self):
        rec = Recorder()
        item = _hit("n1", [3])
        item.meta["source_name"] = ""
        item.meta["doc_name"] = "fallback.pdf"
        blocks, _ = _image_run([item], {SRC: _images([3])}, rec)

        assert "[1] fallback.pdf, PDF page 3" in _texts(blocks)

    def test_url_delivery_is_labelled_the_same_way(self):
        rec = Recorder()
        blocks, _ = _image_run([_hit("n1", [2])], {SRC: _images([2])}, rec, image_delivery="url")

        assert blocks[1:3] == [
            _txt(f"[1] {NAME}, PDF page 2"),
            {"type": "image_url", "image_url": {"url": f"b64-{SRC}-2"}},
        ]

    def test_image_refs_point_at_the_image_blocks(self):
        rec = Recorder()
        blocks, diag = _image_run(
            [_hit("n1", [1, 2])], {SRC: _images([1, 2], storage_path="bucket/p.png")}, rec
        )

        refs = diag["image_refs"]
        assert len(refs) == 2
        assert all(blocks[r["block_index"]]["type"] == "image_url" for r in refs)

    def test_a_page_shown_again_in_the_same_call_reuses_its_key(self):
        rec = Recorder()
        items = [_hit("n1", [264, 265]), _hit("n2", [265], score=0.8)]
        blocks, diag = _image_run(items, {SRC: _images([264, 265])}, rec)

        assert blocks[-2:] == [_txt(f"[2] {NAME}, PDF page 265 (shown above)"), NOTE]
        assert sum(b["type"] == "image_url" for b in blocks) == 2
        assert len(rec.registry) == 2
        assert diag["items_included"] == 2

    def test_a_partly_shown_hit_adds_only_its_new_pages(self):
        rec = Recorder()
        items = [_hit("n1", [264, 265]), _hit("n2", [265, 266], score=0.8)]
        blocks, _ = _image_run(items, {SRC: _images([264, 265, 266])}, rec)

        assert blocks[5:8] == [_txt(f"[3] {NAME}, PDF page 266"), _img(266), NOTE]
        assert len(rec.registry) == 3

    def test_a_page_shown_in_an_earlier_call_of_the_run_keeps_its_key(self):
        registry = CitationRegistry()
        first = Recorder(registry)
        _image_run([_hit("n1", [10, 11])], {SRC: _images([10, 11])}, first)
        second = Recorder(registry)
        blocks, _ = _image_run([_hit("n9", [11, 12])], {SRC: _images([11, 12])}, second)

        # A new tool result shows the page again, under the key it already has.
        assert blocks[1:5] == [
            _txt(f"[2] {NAME}, PDF page 11"),
            _img(11),
            _txt(f"[3] {NAME}, PDF page 12"),
            _img(12),
        ]
        assert len(registry) == 3

    def test_pages_of_hits_left_out_get_no_key(self):
        rec = Recorder()
        items = [_hit("n1", [1]), _hit("n2", [2], score=0.8)]
        _, diag = _image_run(
            items,
            {SRC: _images([1, 2])},
            rec,
            max_tokens=TOKENS_PER_IMAGE + 30,
            overflow_text_max_tokens=0,
        )

        assert rec.pages == [("n1", 1)]
        assert rec.items == []
        assert len(rec.registry) == 1
        assert diag["items_dropped"] == 1

    def test_an_image_that_does_not_fit_falls_back_to_its_page_texts(self):
        rec = Recorder()
        texts = {SRC: {1: "text of page one", 2: "text of page two"}}
        blocks, diag = _image_run(
            [_hit("n1", [1, 2])], {SRC: _images([1, 2])}, rec, page_texts=texts, max_tokens=100
        )

        assert blocks == [
            _txt(f'--- Document: "{NAME}" ---'),
            _txt(f"[1] {NAME}, PDF page 1 {LEFT_OUT}\ntext of page one"),
            _txt(f"[2] {NAME}, PDF page 2 {LEFT_OUT}\ntext of page two"),
            NOTE,
        ]
        assert diag["items_included_as_text"] == 1
        assert rec.registry.citation_map()["1"]["text_excerpt"] == "text of page one"

    def test_without_page_texts_a_fallback_uses_the_item_label(self):
        rec = Recorder()
        blocks, _ = _image_run([_hit("n1", [1, 2])], {SRC: _images([1, 2])}, rec, max_tokens=100)

        assert blocks == [
            _txt(f'--- Document: "{NAME}" ---'),
            _txt(f"  [1] [Section: Terms | Pages: 1-2] {LEFT_OUT}\n  body of n1"),
        ]
        assert rec.items == ["n1"]
        assert rec.pages == []

    def test_a_hit_with_no_matching_image_shows_its_page_texts(self):
        rec = Recorder()
        blocks, _ = _image_run(
            [_hit("n1", [5])],
            {SRC: _images([6])},
            rec,
            page_texts={SRC: {5: "page five"}},
        )

        assert blocks == [
            _txt(f'--- Document: "{NAME}" ---'),
            _txt(f"[1] {NAME}, PDF page 5\npage five"),
            NOTE,
        ]

    def test_a_fallback_that_does_not_fit_either_registers_nothing(self):
        # Neither the page text nor the hit's own text fits the text budget.
        rec = Recorder()
        blocks, diag = _image_run(
            [_hit("n1", [1], text="z" * 4000)],
            {SRC: _images([1])},
            rec,
            page_texts={SRC: {1: "x" * 4000}},
            max_tokens=100,
            overflow_text_max_tokens=50,
        )

        assert len(rec.registry) == 0
        assert diag["items_dropped"] == 1
        assert PAGE_CITATION_NOTE not in _texts(blocks)

    def test_a_document_outline_keeps_the_item_label(self):
        rec = Recorder()
        outline = _hit("o1", None, retrieval_method="graph_toc", text="1 Terms")
        blocks, _ = _image_run([outline], {SRC: _images([1])}, rec)

        assert blocks == [
            _txt(f'--- Document: "{NAME}" ---'),
            _txt("  [1] [Document outline (section titles only)]\n  1 Terms"),
        ]
        assert rec.items == ["o1"]

    def test_item_granularity_hits_keep_their_labels_beside_page_hits(self):
        rec = Recorder()
        items = [
            _hit("n1", [1]),
            _hit("m1", [4], kb=KB_ITEM, source_id="src-m", score=0.8),
        ]
        blocks, _ = _image_run(
            items,
            {SRC: _images([1]), "src-m": _images([4], source_id="src-m")},
            rec,
            labels=[None, 42],
        )

        assert blocks == [
            _txt(f'--- Document: "{NAME}" ---'),
            _txt(f"[1] {NAME}, PDF page 1"),
            _img(1),
            _txt(f'--- Document: "{NAME}" ---'),
            _txt("  [42] [Section: Terms | Page: 4]"),
            _img(4, "src-m"),
            NOTE,
        ]

    def test_diagnostics_list_the_page_keys_of_each_hit(self):
        rec = Recorder()
        items = [_hit("n1", [1, 2]), _hit("o1", None, retrieval_method="graph_toc")]
        _, diag = _image_run(items, {SRC: _images([1, 2])}, rec)

        assert diag["page_citations"] == [
            {"index": 0, "page": 1, "key": 1},
            {"index": 0, "page": 2, "key": 2},
        ]
        assert diag["item_citation_keys"] == [{"index": 1, "key": 3}]

    def test_flat_output_is_refused(self):
        with pytest.raises(ValueError):
            _image_run([_hit("n1", [1])], {SRC: _images([1])}, Recorder(), group_by_document=False)


class TestTextMode:
    def test_each_page_is_emitted_with_its_key_and_its_own_text(self):
        rec = Recorder()
        texts = {SRC: {3: "page three text", 4: "page four text"}}
        context, _ = _text_run([_hit("c1", [3, 4])], rec, page_texts=texts)

        assert context == "\n\n".join(
            [
                f'--- Document: "{NAME}" ---',
                f"[1] {NAME}, PDF page 3\npage three text",
                f"[2] {NAME}, PDF page 4\npage four text",
                PAGE_CITATION_NOTE,
            ]
        )
        units = rec.registry.citation_map()
        assert units["2"]["meta"]["page"] == 4
        assert units["2"]["text_excerpt"] == "page four text"

    def test_without_page_texts_the_item_label_and_unit_are_kept(self):
        rec = Recorder()
        context, _ = _text_run([_hit("c1", [3, 4])], rec)

        assert context == "\n\n".join(
            [f'--- Document: "{NAME}" ---', "  [1] [Section: Terms | Pages: 3-4]\n  body of c1"]
        )
        assert rec.items == ["c1"]
        unit = rec.registry.citation_map()["1"]
        assert unit["meta"]["pages"] == [3, 4]
        assert "citation_granularity" not in unit["meta"]

    def test_a_hit_missing_one_page_text_uses_the_item_label(self):
        rec = Recorder()
        context, _ = _text_run([_hit("c1", [3, 4])], rec, page_texts={SRC: {3: "only three"}})

        assert "[1] [Section: Terms | Pages: 3-4]" in context
        assert rec.pages == []

    def test_a_hit_without_pages_uses_the_item_label(self):
        rec = Recorder()
        context, _ = _text_run([_hit("c1", None)], rec, page_texts={SRC: {1: "p1"}})

        assert "  [1] [Section: Terms]\n  body of c1" in context
        assert rec.pages == []

    def test_a_page_shown_again_reuses_its_key(self):
        rec = Recorder()
        texts = {SRC: {3: "page three"}}
        context, _ = _text_run([_hit("c1", [3]), _hit("c2", [3], score=0.8)], rec, page_texts=texts)

        assert context.endswith(f"[1] {NAME}, PDF page 3 (shown above)\n\n{PAGE_CITATION_NOTE}")
        assert len(rec.registry) == 1

    def test_hits_beyond_the_budget_get_no_key(self):
        rec = Recorder()
        texts = {SRC: {1: "short", 2: "y" * 4000}}
        context, diag = _text_run(
            [_hit("c1", [1]), _hit("c2", [2], score=0.8, text="z" * 4000)],
            rec,
            page_texts=texts,
            max_tokens=60,
        )

        assert rec.pages == [("c1", 1)]
        assert "y" * 10 not in context
        assert diag["items_dropped"] == 1

    def test_a_text_mode_page_hit_inside_image_output(self):
        rec = Recorder()
        items = [_hit("i1", [1], kb=KB_ITEM, source_id="src-m"), _hit("c1", [2], score=0.8)]
        blocks, _ = format_items_as_context(
            items,
            max_tokens=64000,
            per_kb_context_mode={KB_ITEM: "image", KB: "text"},
            source_image_map={"src-m": _images([1], source_id="src-m")},
            labels=[7, None],
            page_citations=rec.options({SRC: {2: "page two"}}),
        )

        assert blocks[-3:] == [
            _txt(f'--- Document: "{NAME}" ---'),
            _txt(f"[1] {NAME}, PDF page 2\npage two"),
            NOTE,
        ]

    def test_no_note_when_no_page_unit_was_shown(self):
        rec = Recorder()
        context, _ = _text_run([_hit("c1", [3])], rec)

        assert PAGE_CITATION_NOTE not in context


# Twelve pages of about 1000 tokens each: more than the budgets below.
BIG_PAGES = {SRC: {p: "w" * 4000 for p in range(1, 13)}}


class TestFallbacksWithinTheBudget:
    """Page texts can hold far more than the hit; when they do not fit, the
    hit's own (shorter) text under its item label is shown instead, rather
    than ending the context there."""

    def test_text_mode_falls_back_to_the_item_label(self):
        rec = Recorder()
        items = [_hit("big", list(range(1, 13))), _hit("small", [20], score=0.5, source_id="s2")]
        context, diag = _text_run(
            items, rec, page_texts={**BIG_PAGES, "s2": {20: "page twenty"}}, max_tokens=8000
        )

        assert "  [1] [Section: Terms | Pages: 1-12]\n  body of big" in context
        assert f"[2] {NAME}, PDF page 20\npage twenty" in context
        assert diag["items_included"] == 2
        assert rec.items == ["big"]
        assert rec.pages == [("small", 20)]

    def test_image_mode_overflow_falls_back_to_the_item_label(self):
        rec = Recorder()
        pages = list(range(1, 13))
        blocks, diag = _image_run(
            [_hit("big", pages)],
            {SRC: _images(pages)},
            rec,
            page_texts=BIG_PAGES,
            max_tokens=8000,
        )

        assert _txt(f"  [1] [Section: Terms | Pages: 1-12] {LEFT_OUT}\n  body of big") in blocks
        assert diag["items_included_as_text"] == 1
        assert rec.pages == []

    def test_no_image_text_mode_hit_falls_back_in_image_output(self):
        rec = Recorder()
        blocks, diag = format_items_as_context(
            [_hit("big", list(range(1, 13)))],
            max_tokens=8000,
            overflow_text_max_tokens=0,
            per_kb_context_mode={KB: "text", KB_ITEM: "image"},
            source_image_map={"other": _images([1], source_id="other")},
            labels=[None],
            page_citations=rec.options(BIG_PAGES),
        )

        assert _txt("  [1] [Section: Terms | Pages: 1-12]\n  body of big") in blocks
        assert diag["items_included"] == 1


class TestShownAboveOnlyPointsAtPageUnits:
    def test_a_page_seen_only_in_an_item_block_is_shown_as_a_page(self):
        rec = Recorder()
        # c1 lacks page 4's text, so it is shown by its item label.
        texts = {SRC: {3: "page three"}}
        context, _ = _text_run(
            [_hit("c1", [3, 4]), _hit("c2", [3], score=0.8)], rec, page_texts=texts
        )

        assert "  [1] [Section: Terms | Pages: 3-4]\n  body of c1" in context
        assert f"[2] {NAME}, PDF page 3\npage three" in context
        assert "(shown above)" not in context

    def test_an_item_block_of_a_page_range_does_not_hide_later_hits(self):
        rec = Recorder()
        section = _hit("sec", None, start_page=1, end_page=5)
        chunk = _hit("chunk", [3], score=0.8)
        context, _ = _text_run([section, chunk], rec)

        assert "  [2] [Section: Terms | Page: 3]\n  body of chunk" in context
        assert "already shown" not in context


class TestLazyPageTexts:
    def _run(self, items, images, loader, **kwargs):
        rec = Recorder()
        options = PageCitations(
            knowledge_base_ids=frozenset({KB}),
            register_page=rec.register_page,
            register_item=rec.register_item,
            load_page_texts=loader,
        )
        blocks, diag = format_items_as_context(
            items,
            per_kb_context_mode={KB: "image"},
            source_image_map=images,
            labels=[None] * len(items),
            page_citations=options,
            **{"max_tokens": 64000, **kwargs},
        )
        return blocks, diag, rec

    def test_no_page_text_is_loaded_when_the_images_are_shown(self):
        calls = []
        self._run([_hit("n1", [1, 2])], {SRC: _images([1, 2])}, lambda s, p: calls.append(p))

        assert calls == []

    def test_a_fallback_loads_only_its_own_pages(self):
        calls = []

        def loader(source_id, pages):
            calls.append(list(pages))
            return {p: f"text {p}" for p in pages}

        blocks, _, _ = self._run(
            [_hit("n1", [1, 2]), _hit("n2", [7], score=0.5)], {SRC: _images([1, 2])}, loader
        )

        assert calls == [[7]]
        assert _txt(f"[3] {NAME}, PDF page 7\ntext 7") in blocks

    def test_hits_after_the_budget_ran_out_load_nothing(self):
        calls = []

        def loader(source_id, pages):
            calls.append(list(pages))
            return {p: "x" * 4000 for p in pages}

        _, diag, _ = self._run(
            [
                _hit("n1", [1]),
                _hit("n2", [9], score=0.5, text="z" * 4000),
                _hit("n3", [10], score=0.4),
            ],
            {SRC: _images([1])},
            loader,
            max_tokens=TOKENS_PER_IMAGE + 30,
            overflow_text_max_tokens=0,
        )

        assert diag["items_dropped"] == 2
        # n2 is reached and does not fit, which ends the context: n3 loads nothing.
        assert calls == [[9]]


class TestFailedPageImage:
    def test_a_page_without_its_image_is_shown_by_its_text(self):
        loaded = []

        def loader(source_id, pages):
            loaded.append(list(pages))
            return {p: f"text {p}" for p in pages}

        rec = Recorder()
        options = PageCitations(
            knowledge_base_ids=frozenset({KB}),
            register_page=rec.register_page,
            register_item=rec.register_item,
            load_page_texts=loader,
        )
        blocks, diag = format_items_as_context(
            [_hit("n1", [1, 2, 3])],
            max_tokens=64000,
            per_kb_context_mode={KB: "image"},
            source_image_map={SRC: _images([1, 3])},
            labels=[None],
            page_citations=options,
        )

        assert blocks[1:6] == [
            _txt(f"[1] {NAME}, PDF page 1"),
            _img(1),
            _txt(f"[2] {NAME}, PDF page 3"),
            _img(3),
            _txt(f"[3] {NAME}, PDF page 2\ntext 2"),
        ]
        assert loaded == [[2]]
        assert diag["pages_without_image"] == [{"index": 0, "page": 2}]

    def test_without_its_text_the_page_is_reported_and_gets_no_key(self):
        rec = Recorder()
        blocks, diag = _image_run([_hit("n1", [1, 2])], {SRC: _images([1])}, rec)

        assert rec.pages == [("n1", 1)]
        assert diag["pages_without_image"] == [{"index": 0, "page": 2}]
        assert not any("PDF page 2" in t for t in _texts(blocks))

    def _options(self, rec, loaded):
        def loader(source_id, pages):
            loaded.append(list(pages))
            return {p: f"text {p}" for p in pages}

        return PageCitations(
            knowledge_base_ids=frozenset({KB}),
            register_page=rec.register_page,
            register_item=rec.register_item,
            load_page_texts=loader,
        )

    def test_a_missing_image_is_handled_when_the_other_pages_were_shown_above(self):
        rec, loaded = Recorder(), []
        blocks, diag = format_items_as_context(
            [_hit("n1", [1]), _hit("n2", [1, 2], score=0.8)],
            max_tokens=64000,
            per_kb_context_mode={KB: "image"},
            source_image_map={SRC: _images([1])},
            labels=[None, None],
            page_citations=self._options(rec, loaded),
        )

        assert _txt(f"[1] {NAME}, PDF page 1 (shown above)") in blocks
        assert _txt(f"[2] {NAME}, PDF page 2\ntext 2") in blocks
        assert loaded == [[2]]
        assert diag["pages_without_image"] == [{"index": 1, "page": 2}]

    def test_a_missing_image_is_in_the_text_fallback_when_the_images_do_not_fit(self):
        rec, loaded = Recorder(), []
        blocks, diag = format_items_as_context(
            [_hit("n1", [1, 2])],
            max_tokens=100,
            per_kb_context_mode={KB: "image"},
            source_image_map={SRC: _images([1])},
            labels=[None],
            page_citations=self._options(rec, loaded),
        )

        assert blocks[1:3] == [
            _txt(f"[1] {NAME}, PDF page 1 {LEFT_OUT}\ntext 1"),
            _txt(f"[2] {NAME}, PDF page 2 {LEFT_OUT}\ntext 2"),
        ]
        assert diag["pages_without_image"] == [{"index": 0, "page": 2}]


class TestBlankPages:
    def test_a_page_with_empty_text_is_still_its_own_unit(self):
        rec = Recorder()
        context, _ = _text_run([_hit("c1", [1, 2])], rec, page_texts={SRC: {1: "one", 2: ""}})

        assert f"[2] {NAME}, PDF page 2\n" in context
        assert rec.pages == [("c1", 1), ("c1", 2)]
