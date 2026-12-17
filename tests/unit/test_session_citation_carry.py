"""Which citation units a run continuing a session carries, and which of an
earlier answer's markers its history keeps (no database: the rows are given)."""

from agentic_project_service.services.citation_registry import CitationUnit
from agentic_project_service.services.session import (
    CARRY_KEY_LIMIT,
    carry_cited_units,
    keep_marker,
)


def _row(key, title, kind="tool_call"):
    return {"key": str(key), "kind": kind, "title": title, "meta": {}, "cited": True}


def test_a_key_means_what_the_newest_run_citing_it_cited():
    session = carry_cited_units(
        ["run-b", "run-a"],
        {"run-a": [_row(1, "a1"), _row(2, "a2")], "run-b": [_row(1, "b1")]},
        max_key=10,
    )
    assert {k: u.title for k, u in session.units.items()} == {1: "b1", 2: "a2"}
    assert session.base == 10


def test_only_cited_rows_are_carried_and_markers_are_kept_by_them():
    # run-a cited [2] and [3]; run-b, which numbered from 1 for its
    # pre-fetched context, registered keys 1..10 but cited only [1].
    session = carry_cited_units(
        ["run-b", "run-a"],
        {"run-a": [_row(2, "a2"), _row(3, "a3")], "run-b": [_row(1, "b1")]},
        max_key=10,
    )
    keep = keep_marker(session)
    assert keep("run-a", 2) and keep("run-a", 3) and keep("run-b", 1)
    assert not keep("run-a", 1)  # a key run-a never cited
    assert not keep("run-b", 4)  # registered by run-b, never cited


def test_a_session_near_the_key_column_limit_numbers_from_one_again():
    session = carry_cited_units(["run-a"], {"run-a": [_row(1, "a1")]}, max_key=CARRY_KEY_LIMIT)
    assert session.units == {} and session.base == 0
    assert not keep_marker(session)("run-a", 1)


def test_a_row_no_unit_can_be_built_from_is_skipped():
    session = carry_cited_units(
        ["run-a"], {"run-a": [_row(1, "bad", kind="chunk"), _row(2, "a2")]}, max_key=2
    )
    assert list(session.units) == [2]
    assert isinstance(session.units[2], CitationUnit)
