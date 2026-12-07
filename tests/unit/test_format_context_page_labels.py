"""Every page image in the search context names its own PDF page number.

A multi-page hit reaches the model as one header -- ``[n] [Section: ... |
Pages: 264-266]`` -- followed by one image per page. Without a per-image
label, the only page number the model can see on an individual page is the
one printed on the page itself. In scanned documents the printed number often
differs from the PDF page index (front matter, unnumbered inserts, a stamp
that restarts per volume), so a model asked to cite "the page" reported the
printed number while the citation points at the PDF page.

Each image is therefore preceded, directly and in the same content list, by a
short text block ``PDF page <n>:``. The number is the image's 1-based PDF
page, the same numbering the header's ``Pages:`` range and the citation
registry (``meta.pages``) use. It costs a few tokens per page.

Text mode has no such label: a multi-page item's text is stored as one string
(page texts joined at index time, without per-page offsets in the chunk or
node metadata), so there is no page boundary to mark without fetching the
per-page text again. That path is pinned here as unchanged.
"""

from __future__ import annotations

import re

import pytest
from agentic.knowledge.models import RetrievedItem

from agentic_project_service.services.knowledge_search import (
    TOKENS_PER_IMAGE,
    format_items_as_context,
)

KB_ID = "kb-1"
SOURCE_ID = "src-A"
LABEL = re.compile(r"^PDF page (\d+):$")


def _section(pages: list[int], *, item_id: str = "node-1", graph_meta: bool = False):
    meta: dict = {"title": "Terms of delivery", "doc_name": "manual.pdf"}
    if graph_meta:
        # graph_index nodes carry a range rather than a list.
        meta.update(start_page=pages[0], end_page=pages[-1])
    else:
        meta["pages"] = pages
    return RetrievedItem(
        item_id=item_id,
        text=f"body of {item_id}",
        score=0.9,
        source_id=SOURCE_ID,
        knowledge_base_id=KB_ID,
        meta=meta,
    )


def _image_map(pages, **extra) -> dict[str, list[dict]]:
    return {
        SOURCE_ID: [{"page": p, "content": f"b64-{p}", "format": "png", **extra} for p in pages]
    }


def _format(items, pages, grouped=True, **kwargs):
    image_map = kwargs.pop("source_image_map", None) or _image_map(pages)
    blocks, diag = format_items_as_context(
        items,
        max_tokens=kwargs.pop("max_tokens", 64000),
        per_kb_context_mode={KB_ID: "image"},
        source_image_map=image_map,
        group_by_document=grouped,
        **kwargs,
    )
    assert isinstance(blocks, list), "image mode returns multimodal blocks"
    return blocks, diag


def _label_pages(blocks: list[dict]) -> list[int]:
    return [
        int(m.group(1)) for b in blocks if b["type"] == "text" and (m := LABEL.match(b["text"]))
    ]


def _image_page(block: dict) -> int:
    return int(block["image_url"]["url"].rsplit("-", 1)[1])


def _assert_each_image_directly_labelled(blocks: list[dict]) -> None:
    for i, block in enumerate(blocks):
        if block["type"] != "image_url":
            continue
        assert i > 0, "an image cannot open the context"
        before = blocks[i - 1]
        assert before["type"] == "text"
        match = LABEL.match(before["text"])
        assert match, f"block before image {i} is {before['text']!r}, not a page label"
        assert int(match.group(1)) == _image_page(block)


@pytest.mark.parametrize("grouped", [True, False], ids=["grouped", "flat"])
class TestMultiPageSection:
    def test_three_pages_get_three_labels_in_order(self, grouped):
        blocks, _ = _format([_section([264, 265, 266])], [264, 265, 266], grouped)

        assert _label_pages(blocks) == [264, 265, 266]

    def test_each_label_directly_precedes_its_image(self, grouped):
        blocks, _ = _format([_section([264, 265, 266])], [264, 265, 266], grouped)

        assert sum(b["type"] == "image_url" for b in blocks) == 3
        _assert_each_image_directly_labelled(blocks)

    def test_the_section_header_is_kept(self, grouped):
        blocks, _ = _format([_section([264, 265, 266])], [264, 265, 266], grouped)

        headers = [b["text"] for b in blocks if b["type"] == "text" and "[1]" in b["text"]]
        assert len(headers) == 1
        assert "Section: Terms of delivery" in headers[0]
        assert "Pages: 264-266" in headers[0]
        # Header first, then the labelled pages.
        first_image = next(i for i, b in enumerate(blocks) if b["type"] == "image_url")
        assert blocks.index({"type": "text", "text": headers[0]}) < first_image - 1

    def test_single_page_hit_gets_one_label(self, grouped):
        blocks, _ = _format([_section([12])], [12], grouped)

        assert _label_pages(blocks) == [12]
        _assert_each_image_directly_labelled(blocks)

    def test_numbering_matches_the_pages_range_and_the_registry(self, grouped):
        # The registry stores the item's meta, whose `pages` are 1-based PDF
        # pages; a caller-assigned citation key must not leak into the label.
        item = _section([7, 8, 9])
        blocks, _ = _format([item], [7, 8, 9], grouped, labels=[42])

        assert _label_pages(blocks) == item.meta["pages"]
        assert any(b["type"] == "text" and "[42]" in b["text"] for b in blocks)

    def test_graph_index_range_is_labelled_the_same_way(self, grouped):
        blocks, _ = _format([_section([30, 31], graph_meta=True)], [30, 31], grouped)

        assert _label_pages(blocks) == [30, 31]
        _assert_each_image_directly_labelled(blocks)

    def test_a_page_already_shown_is_not_labelled_again(self, grouped):
        items = [_section([4, 5], item_id="a"), _section([5, 6], item_id="b")]

        blocks, _ = _format(items, [4, 5, 6], grouped)

        assert _label_pages(blocks) == [4, 5, 6]
        _assert_each_image_directly_labelled(blocks)

    def test_an_image_with_no_content_gets_no_label(self, grouped):
        image_map = _image_map([1, 2, 3])
        image_map[SOURCE_ID][1]["content"] = ""

        blocks, _ = _format([_section([1, 2, 3])], [], grouped, source_image_map=image_map)

        assert _label_pages(blocks) == [1, 3]
        _assert_each_image_directly_labelled(blocks)

    def test_url_delivery_is_labelled_too(self, grouped):
        image_map = {
            SOURCE_ID: [
                {"page": p, "content": f"https://storage.test/page-{p}", "format": "png"}
                for p in (2, 3)
            ]
        }

        blocks, _ = _format(
            [_section([2, 3])], [], grouped, source_image_map=image_map, image_delivery="url"
        )

        assert _label_pages(blocks) == [2, 3]
        _assert_each_image_directly_labelled(blocks)

    def test_image_refs_still_point_at_image_blocks(self, grouped):
        image_map = _image_map([1, 2], storage_path="bucket/p.png")

        blocks, diag = _format([_section([1, 2])], [], grouped, source_image_map=image_map)

        refs = diag["image_refs"]
        assert len(refs) == 2
        for ref in refs:
            assert blocks[ref["block_index"]]["type"] == "image_url"

    def test_label_tokens_count_against_the_budget(self, grouped):
        labelled, diag = _format([_section([1, 2, 3])], [1, 2, 3], grouped)

        label_tokens = sum(
            len(b["text"]) // 4 for b in labelled if b["type"] == "text" and LABEL.match(b["text"])
        )
        others = sum(
            len(b["text"]) // 4
            for b in labelled
            if b["type"] == "text" and not LABEL.match(b["text"])
        )
        images = sum(b["type"] == "image_url" for b in labelled)

        assert label_tokens > 0
        assert diag["estimated_tokens_used"] == others + label_tokens + images * TOKENS_PER_IMAGE

    def test_only_images_with_content_count_against_the_budget(self, grouped):
        # An image with no content is not attached, so neither it nor a label
        # for it may be charged to the budget.
        image_map = _image_map([1, 2, 3])
        image_map[SOURCE_ID][1]["content"] = ""

        blocks, diag = _format([_section([1, 2, 3])], [], grouped, source_image_map=image_map)

        texts = sum(len(b["text"]) // 4 for b in blocks if b["type"] == "text")
        assert sum(b["type"] == "image_url" for b in blocks) == 2
        assert diag["estimated_tokens_used"] == texts + 2 * TOKENS_PER_IMAGE

    def test_an_item_whose_images_all_lack_content_falls_back_to_text(self, grouped):
        image_map = _image_map([1, 2])
        for img in image_map[SOURCE_ID]:
            img["content"] = ""

        blocks, diag = _format([_section([1, 2])], [], grouped, source_image_map=image_map)

        assert not any(b["type"] == "image_url" for b in blocks)
        assert _label_pages(blocks) == []
        assert any("body of node-1" in b["text"] for b in blocks if b["type"] == "text")
        assert diag["items_included"] == 1

    def test_fits_without_labels_but_not_with_them_falls_back_to_text(self, grouped):
        item = _section([1, 2, 3])
        _, roomy = _format([item], [1, 2, 3], grouped)
        label_tokens = 3 * (len("PDF page 1:") // 4)
        # One token short of the labelled cost, but room for it unlabelled.
        tight = roomy["estimated_tokens_used"] - 1
        assert roomy["estimated_tokens_used"] - label_tokens <= tight

        blocks, diag = _format([item], [1, 2, 3], grouped, max_tokens=tight)

        assert not any(b["type"] == "image_url" for b in blocks)
        assert _label_pages(blocks) == []
        assert not any("PDF page" in b["text"] for b in blocks if b["type"] == "text")
        assert any("body of node-1" in b["text"] for b in blocks if b["type"] == "text")
        assert diag["items_included_as_text"] == 1


class TestLabelsSurviveImageRefRoundTrip:
    """Persisted context swaps each image for an ``image_ref`` by block index
    and swaps it back on read; the labels must stay put, each directly before
    its image, both for a context handler and for a recorded tool result."""

    PAGES = (264, 265, 266)

    def _blocks(self):
        image_map = {
            SOURCE_ID: [
                {
                    "page": p,
                    "content": f"b64-{p}",
                    "format": "png",
                    "storage_path": f"bucket/page-{p}.png",
                }
                for p in self.PAGES
            ]
        }
        return _format([_section(list(self.PAGES))], [], True, source_image_map=image_map)

    @staticmethod
    def _assert_labelled(blocks, image_type, page_of):
        images = [i for i, b in enumerate(blocks) if b.get("type") == image_type]
        assert len(images) == 3
        for i, page in zip(images, TestLabelsSurviveImageRefRoundTrip.PAGES, strict=True):
            assert page_of(blocks[i]) == page
            assert blocks[i - 1] == {"type": "text", "text": f"PDF page {page}:"}
        assert _label_pages(blocks) == list(TestLabelsSurviveImageRefRoundTrip.PAGES)

    @staticmethod
    def _ref_page(block):
        return int(block["storage_path"].split("-")[1].split(".")[0])

    @staticmethod
    def _storage():
        from unittest.mock import MagicMock

        storage = MagicMock()
        storage.download_from_path.side_effect = lambda path: path.encode()
        return storage

    @staticmethod
    def _resolved_page(block):
        import base64

        payload = block["image_url"]["url"].split(",", 1)[1]
        path = base64.b64decode(payload).decode()
        return TestLabelsSurviveImageRefRoundTrip._ref_page({"storage_path": path})

    def test_context_handler_persist_and_read(self):
        import json
        from unittest.mock import MagicMock, patch

        from agentic_project_service.services import context_handler

        blocks, diag = self._blocks()
        db = MagicMock()
        context_handler.persist_context_handler(
            db,
            "delivery terms",
            [],
            64000,
            {
                "formatted_context": blocks,
                "retrieved_context": [{"_type": "retrieval_diagnostics", **diag}],
                "metadata": {},
                "errors": [],
                "status": "completed",
            },
        )

        stored = json.loads(db.execute.call_args.args[1]["formatted_context"])
        self._assert_labelled(stored, "image_ref", self._ref_page)

        with patch.object(context_handler, "get_storage", return_value=self._storage()):
            restored = context_handler._parse_formatted_context(json.dumps(stored))
        self._assert_labelled(restored, "image_url", self._resolved_page)

    def test_tool_call_result_strip_and_resolve(self):
        from unittest.mock import MagicMock, patch

        from agentic_project_service.services import context_handler

        blocks, diag = self._blocks()
        # The search tool prepends one framing block (see tool_registry).
        result = [{"type": "text", "text": "Retrieved context from knowledge base:"}, *blocks]
        db = MagicMock()
        db.execute.return_value.fetchone.return_value = (
            [{"_type": "retrieval_diagnostics", "image_refs": diag["image_refs"]}],
        )

        stripped = context_handler.strip_tool_call_images(
            [{"tool_name": "knowledge_search", "result": result}],
            [
                {
                    "type": "context_handler_created",
                    "tool_name": "knowledge_search",
                    "context_handler_id": "h1",
                }
            ],
            db,
        )

        self._assert_labelled(stripped[0]["result"], "image_ref", self._ref_page)
        assert not any(b.get("type") == "image_url" for b in stripped[0]["result"])

        with patch.object(context_handler, "get_storage", return_value=self._storage()):
            resolved = context_handler.resolve_tool_call_image_refs(stripped)
        self._assert_labelled(resolved[0]["result"], "image_url", self._resolved_page)


@pytest.mark.parametrize("grouped", [True, False], ids=["grouped", "flat"])
class TestTextIsUnlabelled:
    """Per-page text is not available on a retrieved item, so text output has
    no page markers; the header's Page/Pages range is the page information."""

    def test_text_mode_has_no_page_labels(self, grouped):
        item = _section([264, 265, 266])

        content, _ = format_items_as_context([item], group_by_document=grouped)

        assert isinstance(content, str)
        assert "PDF page" not in content
        assert "body of node-1" in content

    def test_image_mode_text_fallback_has_no_page_labels(self, grouped):
        # The KB is in image mode but the source has no page images: the item
        # falls back to its text.
        blocks, _ = format_items_as_context(
            [_section([264, 265, 266])],
            per_kb_context_mode={KB_ID: "image"},
            source_image_map={"other-source": [{"page": 1, "content": "x"}]},
            group_by_document=grouped,
        )

        assert isinstance(blocks, list)
        assert _label_pages(blocks) == []
        assert not any(b["type"] == "image_url" for b in blocks)
