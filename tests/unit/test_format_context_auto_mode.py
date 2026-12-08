"""``context_mode: "auto"`` in ``format_items_as_context``.

An auto knowledge base shows a page as its image only when the page carries
something its extracted text misses (the page's ``visual`` flag, see
``services/page_visuals.py``); every other page reaches the model as text.
The caller resolves images for the flagged pages only, so in the formatter a
page of an auto hit with an image in ``source_image_map`` is shown as that
image, and a page without one is shown as text. Unlike image mode, a page
without an image is the normal case here, not a failure: it is not logged or
listed in ``pages_without_image``.
"""

from __future__ import annotations

import pytest

from agentic_project_service.services.knowledge_search import (
    PAGE_CITATION_NOTE,
    TOKENS_PER_IMAGE,
    PageCitations,
    format_items_as_context,
)

from .test_format_context_page_citations import (
    KB,
    LEFT_OUT,
    NAME,
    SRC,
    Recorder,
    _hit,
    _images,
    _img,
    _texts,
    _txt,
)

NOTE = _txt(PAGE_CITATION_NOTE)


def _loader(loaded=None):
    def load(source_id, pages):
        if loaded is not None:
            loaded.append(list(pages))
        return {p: f"text {p}" for p in pages}

    return load


def _auto_pages(items, image_map, rec, *, page_texts=None, loaded=None, **kwargs):
    kwargs.setdefault("max_tokens", 64000)
    options = PageCitations(
        knowledge_base_ids=frozenset({KB}),
        register_page=rec.register_page,
        register_item=rec.register_item,
        page_texts=page_texts or {},
        load_page_texts=_loader(loaded),
    )
    return format_items_as_context(
        items,
        per_kb_context_mode={KB: "auto"},
        source_image_map=image_map,
        labels=[None] * len(items),
        page_citations=options,
        **kwargs,
    )


class TestPageCitations:
    def test_a_flagged_page_is_an_image_and_the_others_are_text(self):
        rec, loaded = Recorder(), []
        blocks, _diag = _auto_pages(
            [_hit("n1", [1, 2, 3])], {SRC: _images([2])}, rec, loaded=loaded
        )

        assert blocks == [
            _txt(f'--- Document: "{NAME}" ---'),
            _txt(f"[1] {NAME}, PDF page 2"),
            _img(2),
            _txt(f"[2] {NAME}, PDF page 1\ntext 1"),
            _txt(f"[3] {NAME}, PDF page 3\ntext 3"),
            NOTE,
        ]
        assert loaded == [[1, 3]]
        assert rec.pages == [("n1", 2), ("n1", 1), ("n1", 3)]

    def test_text_pages_are_not_reported_as_missing_images(self, caplog):
        rec = Recorder()
        with caplog.at_level("WARNING"):
            _, diag = _auto_pages([_hit("n1", [1, 2])], {SRC: _images([2])}, rec)

        assert diag["pages_without_image"] == []
        assert "No page image" not in caplog.text

    def test_a_hit_with_no_flagged_page_is_shown_as_page_texts(self):
        rec = Recorder()
        blocks, _ = _auto_pages(
            [_hit("n1", [5]), _hit("n2", [7], score=0.5)], {SRC: _images([5])}, rec
        )

        assert _txt(f"[2] {NAME}, PDF page 7\ntext 7") in blocks
        assert sum(1 for b in blocks if b["type"] == "image_url") == 1

    def test_without_any_flagged_page_the_output_is_text_mode_output(self):
        rec_auto, rec_text = Recorder(), Recorder()
        items = [_hit("n1", [1, 2])]
        texts = {SRC: {1: "text 1", 2: "text 2"}}

        auto, _ = _auto_pages(items, {}, rec_auto, page_texts=texts)
        text, _ = format_items_as_context(
            items,
            max_tokens=64000,
            labels=[None],
            page_citations=rec_text.options(texts),
        )

        assert isinstance(auto, str)
        assert auto == text

    def test_an_image_that_does_not_fit_notes_only_the_image_pages(self):
        rec = Recorder()
        blocks, diag = _auto_pages(
            [_hit("n1", [1, 2])],
            {SRC: _images([1])},
            rec,
            max_tokens=TOKENS_PER_IMAGE // 2,
        )

        assert blocks[1:3] == [
            _txt(f"[1] {NAME}, PDF page 1 {LEFT_OUT}\ntext 1"),
            _txt(f"[2] {NAME}, PDF page 2\ntext 2"),
        ]
        assert diag["items_included_as_text"] == 1

    def test_an_image_page_shown_above_is_pointed_at_and_text_pages_follow(self):
        rec = Recorder()
        blocks, _ = _auto_pages(
            [_hit("n1", [1]), _hit("n2", [1, 2], score=0.8)], {SRC: _images([1])}, rec
        )

        assert _txt(f"[1] {NAME}, PDF page 1 (shown above)") in blocks
        assert _txt(f"[2] {NAME}, PDF page 2\ntext 2") in blocks
        assert sum(1 for b in blocks if b["type"] == "image_url") == 1


def _auto_items(items, image_map, **kwargs):
    kwargs.setdefault("max_tokens", 64000)
    return format_items_as_context(
        items,
        per_kb_context_mode={KB: "auto"},
        source_image_map=image_map,
        **kwargs,
    )


class TestItemCitations:
    def test_a_hit_whose_pages_are_all_flagged_is_shown_as_images_only(self):
        blocks, _ = _auto_items([_hit("c1", [1, 2])], {SRC: _images([1, 2])})

        assert [b["type"] for b in blocks] == ["text", "text", "image_url", "image_url"]
        assert "body of c1" not in str(blocks)

    def test_a_hit_with_a_text_page_shows_its_text_with_the_flagged_images(self):
        blocks, diag = _auto_items([_hit("c1", [1, 2])], {SRC: _images([2])})

        label = next(t for t in _texts(blocks) if t.lstrip().startswith("[1]"))
        assert label.endswith("\n  body of c1")
        assert blocks[blocks.index(_txt(label)) + 1] == _img(2)
        assert diag["items_included"] == 1

    def test_a_hit_with_no_flagged_page_is_text(self):
        blocks, _ = _auto_items([_hit("c1", [1]), _hit("c2", [3], score=0.5)], {SRC: _images([1])})

        assert any(t.endswith("\n  body of c2") for t in _texts(blocks))
        assert sum(1 for b in blocks if b["type"] == "image_url") == 1

    def test_a_shown_image_does_not_hide_the_text_of_a_text_page(self):
        blocks, _ = _auto_items(
            [_hit("c1", [1]), _hit("c2", [1, 2], score=0.5)], {SRC: _images([1])}
        )

        assert any(t.endswith("\n  body of c2") for t in _texts(blocks))
        assert not any("c2" in t and "already shown" in t for t in _texts(blocks))

    def test_the_text_counts_against_the_budget(self):
        long_text = "x" * 4000
        _, diag = _auto_items(
            [_hit("c1", [1, 2], text=long_text)],
            {SRC: _images([2])},
            max_tokens=TOKENS_PER_IMAGE + 50,
        )

        # The image fits the budget alone, not with the hit's 1000-token text:
        # the hit goes in as text instead.
        assert diag["items_included_as_text"] == 1

    @pytest.mark.parametrize("group_by_document", [True, False])
    def test_without_any_flagged_page_the_output_is_text(self, group_by_document):
        context, _ = _auto_items([_hit("c1", [1])], {}, group_by_document=group_by_document)

        assert isinstance(context, str) and "body of c1" in context

    def test_flat_output_shows_the_text_of_a_mixed_hit(self):
        blocks, _ = _auto_items([_hit("c1", [1, 2])], {SRC: _images([2])}, group_by_document=False)

        assert blocks[0]["text"].endswith("\nbody of c1")
        assert blocks[1] == _img(2)


def test_image_mode_is_unchanged_by_a_text_page():
    """Image mode still treats a page without an image as a failure."""
    rec = Recorder()
    options = PageCitations(
        knowledge_base_ids=frozenset({KB}),
        register_page=rec.register_page,
        register_item=rec.register_item,
        load_page_texts=_loader(),
    )
    _, diag = format_items_as_context(
        [_hit("n1", [1, 2])],
        max_tokens=64000,
        per_kb_context_mode={KB: "image"},
        source_image_map={SRC: _images([2])},
        labels=[None],
        page_citations=options,
    )

    assert diag["pages_without_image"] == [{"index": 0, "page": 1}]


# ------------------------------------------------- review fixes (#146 review)


def _no_texts(source_id, pages):
    return {}


class TestNothingIsDropped:
    def test_text_pages_without_page_texts_fall_back_to_the_hit_text(self, caplog):
        """I1: a mixed hit whose text pages' texts cannot be loaded."""
        rec = Recorder()
        options = PageCitations(
            knowledge_base_ids=frozenset({KB}),
            register_page=rec.register_page,
            register_item=rec.register_item,
            load_page_texts=_no_texts,
        )
        with caplog.at_level("WARNING"):
            blocks, _ = format_items_as_context(
                [_hit("n1", [1, 2, 3])],
                max_tokens=64000,
                per_kb_context_mode={KB: "auto"},
                source_image_map={SRC: _images([2])},
                labels=[None],
                page_citations=options,
            )

        assert _txt(f"[1] {NAME}, PDF page 2") in blocks
        assert any(t.endswith("\n  body of n1") for t in _texts(blocks))
        assert rec.items == ["n1"]
        assert "page texts" in caplog.text

    def test_a_pageless_hit_is_shown_as_text_with_page_citations(self):
        """I2: a hit without page metadata (a full document) keeps its text."""
        rec = Recorder()
        blocks, _ = _auto_pages([_hit("d1", None)], {SRC: _images([1, 2])}, rec)

        assert not any(b["type"] == "image_url" for b in blocks)
        assert any(t.endswith("\n  body of d1") for t in _texts(blocks))

    @pytest.mark.parametrize("group_by_document", [True, False])
    def test_a_pageless_hit_is_shown_as_text_with_item_citations(self, group_by_document):
        blocks, _ = _auto_items(
            [_hit("d1", None), _hit("c1", [1], score=0.5)],
            {SRC: _images([1])},
            group_by_document=group_by_document,
        )

        assert any("body of d1" in t for t in _texts(blocks))
        assert sum(1 for b in blocks if b["type"] == "image_url") == 1

    def test_a_flagged_page_whose_image_failed_is_reported(self):
        """The caller lists a flagged page whose download failed without content."""
        rec = Recorder()
        failed = [{"page": 2, "content": None, "format": "png"}]
        _, diag = _auto_pages([_hit("n1", [1, 2])], {SRC: [*_images([1]), *failed]}, rec)

        assert diag["pages_without_image"] == [{"index": 0, "page": 2}]
        assert rec.pages == [("n1", 1), ("n1", 2)]  # page 2 still shown, by its text

    def test_a_failed_flagged_image_is_not_budgeted_in_item_mode(self):
        failed = [{"page": 2, "content": None, "format": "png"}]
        blocks, _ = _auto_items([_hit("c1", [1, 2])], {SRC: [*_images([1]), *failed]})

        assert sum(1 for b in blocks if b["type"] == "image_url") == 1
        assert any(t.endswith("\n  body of c1") for t in _texts(blocks))


class TestDiagnostics:
    def test_an_auto_search_reports_auto(self):
        _, diag = _auto_items([_hit("c1", [1])], {SRC: _images([1])})
        assert diag["context_mode"] == "auto"

    def test_a_mixed_search_reports_image(self):
        _, diag = format_items_as_context(
            [_hit("c1", [1])],
            max_tokens=64000,
            per_kb_context_mode={KB: "auto", "other": "image"},
            source_image_map={SRC: _images([1])},
        )
        assert diag["context_mode"] == "image"
