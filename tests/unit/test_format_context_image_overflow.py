"""Image-mode context never drops a search hit silently.

Each page image costs ``TOKENS_PER_IMAGE`` against the context budget, so a
search that returns ten hits can only attach the images of the first few.
The hits past that point used to vanish from the context without a trace:
the model saw five results, never learned there were ten, and a relevant
passage ranked sixth was invisible to it.

A hit whose image does not fit is now included as its extracted text, under
the same provenance header (document, page). That text draws on a separate
budget so the context stays bounded; once that is spent too, the context
ends with a line saying how many further hits were left out.
"""

from __future__ import annotations

import pytest
from agentic.knowledge.models import RetrievedItem

from agentic_project_service.services.knowledge_search import (
    TOKENS_PER_IMAGE,
    format_items_as_context,
)

KB_ID = "kb-1"


def _hit(n: int, page: int = 1) -> RetrievedItem:
    return RetrievedItem(
        item_id=f"chunk-{n}",
        text=f"passage text of hit {n}",
        score=1.0 - n / 100,
        source_id=f"src-{n}",
        knowledge_base_id=KB_ID,
        meta={"pages": [page], "doc_name": f"report-{n}.pdf"},
    )


def _image_map(hits: list[RetrievedItem]) -> dict[str, list[dict]]:
    return {
        h.source_id: [
            {"page": p, "content": f"b64-{h.source_id}-{p}", "format": "png"}
            for p in h.meta["pages"]
        ]
        for h in hits
    }


def _format(hits, max_tokens=None, grouped=True, **kwargs):
    return format_items_as_context(
        hits,
        max_tokens=max_tokens,
        per_kb_context_mode={KB_ID: "image"},
        source_image_map=_image_map(hits),
        group_by_document=grouped,
        **kwargs,
    )


def _texts(blocks: list[dict]) -> list[str]:
    return [b["text"] for b in blocks if b["type"] == "text"]


def _images(blocks: list[dict]) -> list[str]:
    return [b["image_url"]["url"] for b in blocks if b["type"] == "image_url"]


# Room for two page images plus their headers, not a third.
TWO_IMAGES = 2 * TOKENS_PER_IMAGE + 100


class TestEverythingFits:
    def test_grouped_output_is_unchanged(self):
        hits = [_hit(1, page=3), _hit(2, page=7)]

        blocks, diag = _format(hits, max_tokens=64000)

        assert blocks == [
            {"type": "text", "text": '--- Document: "report-1.pdf" ---'},
            {"type": "text", "text": "  [1] [Page: 3]"},
            {"type": "text", "text": "PDF page 3:"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,b64-src-1-3"}},
            {"type": "text", "text": '--- Document: "report-2.pdf" ---'},
            {"type": "text", "text": "  [2] [Page: 7]"},
            {"type": "text", "text": "PDF page 7:"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,b64-src-2-7"}},
        ]
        assert diag["items_included"] == 2
        assert diag["items_dropped"] == 0

    def test_flat_output_is_unchanged(self):
        hits = [_hit(1, page=3), _hit(2, page=7)]

        blocks, diag = _format(hits, max_tokens=64000, grouped=False)

        assert blocks == [
            {"type": "text", "text": "[1] (Source: src-1) [Document: report-1.pdf | Page: 3]"},
            {"type": "text", "text": "PDF page 3:"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,b64-src-1-3"}},
            {"type": "text", "text": "[2] (Source: src-2) [Document: report-2.pdf | Page: 7]"},
            {"type": "text", "text": "PDF page 7:"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,b64-src-2-7"}},
        ]
        assert diag["items_dropped"] == 0


@pytest.mark.parametrize("grouped", [True, False], ids=["grouped", "flat"])
class TestOverBudgetHitsBecomeText:
    def test_every_hit_reaches_the_context(self, grouped):
        hits = [_hit(n) for n in range(1, 6)]

        blocks, diag = _format(hits, max_tokens=TWO_IMAGES, grouped=grouped)

        joined = "\n".join(_texts(blocks))
        for n in range(1, 6):
            assert f"[{n}]" in joined
        for n in range(3, 6):
            assert f"passage text of hit {n}" in joined
        assert diag["items_included"] == 5
        assert diag["items_dropped"] == 0
        assert diag["included_indices"] == [0, 1, 2, 3, 4]

    def test_only_the_hits_that_fit_carry_images(self, grouped):
        hits = [_hit(n) for n in range(1, 6)]

        blocks, _ = _format(hits, max_tokens=TWO_IMAGES, grouped=grouped)

        assert _images(blocks) == [
            "data:image/png;base64,b64-src-1-1",
            "data:image/png;base64,b64-src-2-1",
        ]

    def test_text_hits_keep_their_provenance(self, grouped):
        hits = [_hit(1), _hit(2), _hit(3, page=12)]

        blocks, _ = _format(hits, max_tokens=TWO_IMAGES, grouped=grouped)

        joined = "\n".join(_texts(blocks))
        third = joined[joined.index("[3]") :]
        assert "Page: 12" in third
        assert "passage text of hit 3" in third
        # The document is named before the hit (grouped: a document header).
        assert "report-3.pdf" in joined[: joined.index("passage text of hit 3")]

    def test_rank_order_is_preserved(self, grouped):
        hits = [_hit(n) for n in range(1, 6)]

        blocks, _ = _format(hits, max_tokens=TWO_IMAGES, grouped=grouped)

        joined = "\n".join(_texts(blocks))
        positions = [joined.index(f"[{n}]") for n in range(1, 6)]
        assert positions == sorted(positions)

    def test_no_omission_line_when_nothing_is_omitted(self, grouped):
        hits = [_hit(n) for n in range(1, 6)]

        blocks, _ = _format(hits, max_tokens=TWO_IMAGES, grouped=grouped)

        assert "omitted" not in _texts(blocks)[-1]


@pytest.mark.parametrize("grouped", [True, False], ids=["grouped", "flat"])
class TestTextBudgetExhausted:
    def test_context_ends_with_the_omitted_count(self, grouped):
        hits = [_hit(n) for n in range(1, 11)]
        hits[3].text = "x" * 400  # 100 tokens: fills the text budget below

        blocks, diag = _format(
            hits, max_tokens=TWO_IMAGES, grouped=grouped, overflow_text_max_tokens=120
        )

        last = blocks[-1]
        assert last["type"] == "text"
        assert "7 further search results were omitted" in last["text"]
        assert "refine" in last["text"].lower()
        assert diag["items_dropped"] == 7
        assert diag["included_indices"] == [0, 1, 2]
        # No document header is left dangling with nothing under it.
        assert not blocks[-2].get("text", "").startswith("--- Document")

    def test_singular_wording_for_one_omitted_hit(self, grouped):
        hits = [_hit(n) for n in range(1, 5)]
        hits[3].text = "x" * 4000

        blocks, diag = _format(
            hits, max_tokens=TWO_IMAGES, grouped=grouped, overflow_text_max_tokens=200
        )

        assert "1 further search result was omitted" in blocks[-1]["text"]
        assert diag["items_dropped"] == 1


def test_text_budget_defaults_to_a_bounded_value():
    """Without an explicit text budget the overflow is still bounded."""
    hits = [_hit(n) for n in range(1, 5)]
    hits[3].text = "y" * (4 * 3 * TWO_IMAGES)  # far beyond twice the image budget

    blocks, diag = _format(hits, max_tokens=TWO_IMAGES)

    assert "passage text of hit 3" in "\n".join(_texts(blocks))
    assert "y" * 100 not in "\n".join(_texts(blocks))
    assert diag["items_dropped"] == 1


@pytest.mark.parametrize("grouped", [True, False], ids=["grouped", "flat"])
class TestTextBudgetSetting:
    def test_zero_turns_the_text_fallback_off(self, grouped):
        hits = [_hit(n) for n in range(1, 6)]

        blocks, diag = _format(
            hits, max_tokens=TWO_IMAGES, grouped=grouped, overflow_text_max_tokens=0
        )

        joined = "\n".join(_texts(blocks))
        assert "passage text of hit" not in joined
        assert "3 further search results were omitted" in blocks[-1]["text"]
        assert diag["included_indices"] == [0, 1]
        assert diag["items_included_as_text"] == 0

    def test_the_text_budget_never_exceeds_the_image_budget(self, grouped):
        hits = [_hit(n) for n in range(1, 4)]
        hits[2].text = "z" * (4 * (TWO_IMAGES + 50))  # fits 10**6, not TWO_IMAGES

        blocks, diag = _format(
            hits, max_tokens=TWO_IMAGES, grouped=grouped, overflow_text_max_tokens=10**6
        )

        assert diag["overflow_text_token_limit"] == TWO_IMAGES
        assert diag["included_indices"] == [0, 1]
        assert "1 further search result was omitted" in blocks[-1]["text"]


@pytest.mark.parametrize("grouped", [True, False], ids=["grouped", "flat"])
@pytest.mark.parametrize("empty", ["", "   \n "], ids=["empty", "whitespace"])
class TestImageHitWithoutText:
    """A hit whose image does not fit and that has no extracted text has
    nothing to show as text, so it is counted as omitted instead."""

    def test_no_empty_text_block_and_the_hit_is_counted(self, grouped, empty):
        hits = [_hit(n) for n in range(1, 5)]
        hits[2].text = empty

        blocks, diag = _format(hits, max_tokens=TWO_IMAGES, grouped=grouped)

        texts = _texts(blocks)
        assert not any("[3]" in t for t in texts)
        assert "passage text of hit 4" in "\n".join(texts)
        assert "1 further search result was omitted" in texts[-1]
        assert diag["included_indices"] == [0, 1, 3]
        assert diag["items_dropped"] == 1

    def test_its_document_header_is_not_left_behind(self, grouped, empty):
        hits = [_hit(n) for n in range(1, 5)]
        hits[2].text = empty

        blocks, _ = _format(hits, max_tokens=TWO_IMAGES, grouped=grouped)

        assert "report-3.pdf" not in "\n".join(_texts(blocks))


def _text_hit(n: int, text: str | None = None) -> RetrievedItem:
    hit = _hit(n)
    hit.text = text or f"passage text of hit {n}"
    return hit


@pytest.mark.parametrize("grouped", [True, False], ids=["grouped", "flat"])
class TestTextModeOmissions:
    """The text-only path drops hits past the budget too; it now says so."""

    def test_dropped_hits_are_counted_at_the_end(self, grouped):
        hits = [_text_hit(1), _text_hit(2, "x" * 4000), _text_hit(3), _text_hit(4)]

        content, diag = format_items_as_context(hits, max_tokens=200, group_by_document=grouped)

        assert isinstance(content, str)
        assert "passage text of hit 1" in content
        last = content.split("\n\n")[-1]
        assert "3 further search results were omitted" in last
        assert "refine" in last.lower()
        assert diag["items_dropped"] == 3

    def test_no_line_when_everything_fits(self, grouped):
        hits = [_text_hit(n) for n in range(1, 4)]

        content, diag = format_items_as_context(hits, max_tokens=64000, group_by_document=grouped)

        assert "omitted" not in content
        assert diag["items_dropped"] == 0
