"""An agent's knowledge search enriches the query at the knowledge base's
``query_enrichment.reasoning_effort``.

The search route passes ``retrieval_config.query_enrichment.reasoning_effort``
to ``enrich_query``; the agent path (``execute_retrieval``, which enriches once
for all of a run's knowledge bases) passed only the model. A reasoning model
sent no effort reasons at its provider's default, which for some open models
is about their maximum: seconds of extra latency before every search.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from agentic_project_service.services import context_handler as ch
from agentic_project_service.services import query_enrichment

KB = "3f2504e0-4f89-11d3-9a0c-0305e82c3301"
KB2 = "3f2504e0-4f89-11d3-9a0c-0305e82c3302"


def _decide(retrieval_configs: dict[str, dict]):
    configs = [{"id": kb, "retrieval_method": "hybrid"} for kb in retrieval_configs]
    return ch._should_enrich_query(configs, retrieval_configs, {})


class TestShouldEnrichQuery:
    def test_it_returns_the_knowledge_bases_effort_with_its_model(self):
        assert _decide(
            {KB: {"query_enrichment": {"enabled": True, "model": "m", "reasoning_effort": "low"}}}
        ) == (True, "m", "low")

    def test_no_effort_configured_is_none(self):
        assert _decide({KB: {"query_enrichment": {"enabled": True, "model": "m"}}}) == (
            True,
            "m",
            None,
        )

    def test_an_effort_without_a_model_is_kept(self):
        assert _decide(
            {KB: {"query_enrichment": {"enabled": True, "reasoning_effort": "low"}}}
        ) == (True, None, "low")

    def test_disabled_enrichment_runs_nothing(self):
        assert _decide({KB: {"query_enrichment": {"enabled": False}}}) == (False, None, None)

    def test_the_effort_comes_from_the_same_knowledge_base_as_the_model(self):
        """One enrichment call serves every knowledge base of the run: the model
        and the effort that go with it are taken from one config, never mixed."""
        assert _decide(
            {
                KB: {
                    "query_enrichment": {"enabled": True, "model": "a", "reasoning_effort": "low"}
                },
                KB2: {
                    "query_enrichment": {"enabled": True, "model": "b", "reasoning_effort": "high"}
                },
            }
        ) == (True, "a", "low")


@pytest.fixture
def enrich_calls(monkeypatch):
    calls: list[dict] = []

    def fake_enrich(**kwargs):
        calls.append(kwargs)
        return {"enriched_query": "eq", "keyword_query": "kq"}

    monkeypatch.setattr(query_enrichment, "enrich_query", fake_enrich)
    monkeypatch.setattr(ch, "get_setting", lambda key: {"KB_DEFAULT_TOP_K": 5}.get(key, 16000))
    monkeypatch.setattr(ch, "search_knowledge_base", lambda **kw: [])
    return calls


def _run(retrieval_config: dict):
    session = MagicMock()
    session.execute.return_value.fetchall.return_value = [(KB, KB, {}, retrieval_config)]
    session.execute.return_value.fetchone.return_value = None
    return ch.execute_retrieval(db_session=session, query="q", knowledge_base_configs=[{"id": KB}])


def test_the_agent_path_enriches_at_the_configured_effort(enrich_calls):
    _run(
        {
            "method": "hybrid",
            "query_enrichment": {"enabled": True, "model": "m", "reasoning_effort": "low"},
        }
    )
    assert len(enrich_calls) == 1
    assert enrich_calls[0]["model"] == "m"
    assert enrich_calls[0]["reasoning_effort"] == "low"


def test_the_agent_path_sends_no_effort_when_none_is_configured(enrich_calls):
    _run({"method": "hybrid", "query_enrichment": {"enabled": True, "model": "m"}})
    assert len(enrich_calls) == 1
    assert enrich_calls[0].get("reasoning_effort") is None


def test_the_run_trace_records_the_effort(enrich_calls):
    out = _run(
        {
            "method": "hybrid",
            "query_enrichment": {"enabled": True, "model": "m", "reasoning_effort": "low"},
        }
    )
    assert out["query_enrichment"]["reasoning_effort"] == "low"
    assert out["query_enrichment"]["model"] == "m"


def test_a_knowledge_base_with_enrichment_disabled_is_skipped():
    assert ch._should_enrich_query(
        [{"id": KB, "retrieval_method": "hybrid"}, {"id": KB2, "retrieval_method": "hybrid"}],
        {
            KB: {"query_enrichment": {"enabled": False, "model": "a", "reasoning_effort": "high"}},
            KB2: {"query_enrichment": {"enabled": True, "model": "b", "reasoning_effort": "low"}},
        },
        {},
    ) == (True, "b", "low")


def test_a_tree_search_knowledge_base_listed_first_is_skipped():
    assert ch._should_enrich_query(
        [{"id": KB, "retrieval_method": "tree_search"}, {"id": KB2, "retrieval_method": "hybrid"}],
        {
            KB: {"query_enrichment": {"enabled": True, "model": "a", "reasoning_effort": "high"}},
            KB2: {"query_enrichment": {"enabled": True, "model": "b", "reasoning_effort": "low"}},
        },
        {},
    ) == (True, "b", "low")


@pytest.mark.parametrize("effort", [1, True, ["low"]])
def test_an_effort_that_is_not_a_string_is_not_sent(effort):
    assert _decide(
        {KB: {"query_enrichment": {"enabled": True, "model": "m", "reasoning_effort": effort}}}
    ) == (True, "m", None)
