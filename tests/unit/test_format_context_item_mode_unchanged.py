"""Item-granularity output of ``format_items_as_context`` is unchanged.

``format_context_item_mode_golden.json`` holds the context and diagnostics
that the formatter produced for the cases in ``_format_context_cases`` before
page-granularity citations were added (recorded from that checkout, not from
this code). Item granularity is the default, so every case must match it
exactly: without the page options, and with page options that name no
knowledge base of the hits.

To re-record after an intended change to item-mode output, run the cases
against the new formatter and review the diff of the JSON file.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentic_project_service.services.knowledge_search import (
    PageCitations,
    format_items_as_context,
)
from tests.unit._format_context_cases import cases

GOLDEN = json.loads((Path(__file__).parent / "format_context_item_mode_golden.json").read_text())
CASES = cases()


def _unexpected(*_args, **_kwargs):
    raise AssertionError("no unit may be registered for an item-granularity hit here")


def test_every_case_has_a_recorded_output():
    assert set(CASES) == set(GOLDEN)


@pytest.mark.parametrize("name", sorted(CASES))
def test_default_output_matches_the_recording(name):
    context, diagnostics = format_items_as_context(**CASES[name])

    assert context == GOLDEN[name]["context"]
    assert diagnostics == GOLDEN[name]["diagnostics"]


@pytest.mark.parametrize("name", sorted(CASES))
def test_page_options_for_other_knowledge_bases_change_nothing(name):
    kwargs = dict(CASES[name])
    if kwargs.get("group_by_document") is False:
        pytest.skip("page granularity applies to grouped output only")
    context, diagnostics = format_items_as_context(
        **kwargs,
        page_citations=PageCitations(
            knowledge_base_ids=frozenset({"kb-not-in-results"}),
            register_page=_unexpected,
            register_item=_unexpected,
            page_texts={"src-a": {264: "page text"}},
        ),
    )

    assert context == GOLDEN[name]["context"]
    assert diagnostics == GOLDEN[name]["diagnostics"]
