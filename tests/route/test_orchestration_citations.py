"""Citations in orchestration runs.

``Orchestration.run`` is patched with a fake that does what a sub-agent's
knowledge search does in a run that collects citations: it emits the
``tool_call`` event, then registers the units it shows under the run's
registry. The fake's answer is the supervisor's, with the markers it kept.
"""

from unittest.mock import patch

import pytest
from sqlalchemy import text

from agentic_project_service.db import db
from agentic_project_service.services.citation_registry import (
    CitationUnit,
    get_citation_registry,
    get_current_tool_call_id,
)
from agentic_project_service.services.citations import build_citation_instruction
from agentic_project_service.services.orchestration import (
    SUPERVISOR_CITATION_INSTRUCTION,
    build_orchestration,
)
from agentic_project_service.services.tool_caller import ToolCaller
from tests.route.test_orchestration_streaming import (
    _create_agent,
    _create_orchestration,
    _make_completed_output,
    _parse_sse_events,
)

UNIT_KEYS = {
    "key",
    "item_id",
    "source_id",
    "text_excerpt",
    "meta",
    "source_name",
    "kind",
    "tool_name",
    "call_id",
    "title",
    "url",
    "knowledge_base_id",
    "cited",
}


@pytest.fixture(autouse=True)
def _llm_ready(monkeypatch):
    # Only citation handling is under test, not whether an LLM key is configured.
    monkeypatch.setattr(
        "agentic_project_service.routes.orchestrations.check_model_available",
        lambda model: None,
    )
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "true")


@pytest.fixture
def orch_id(app):
    return _create_orchestration(app, "supervisor", agent_ids=[_create_agent(app, "Researcher")])


def _searching_run(seen: dict):
    def fake_run(input, context=None, **kwargs):
        registry = get_citation_registry()
        seen["registry"] = registry
        if registry is not None:
            context.emit_event(
                {
                    "type": "tool_call",
                    "step": 1,
                    "tool_name": "knowledge_search",
                    "arguments": {"query": "figures"},
                    "call_id": "call_search_1",
                }
            )
            seen["call_id"] = get_current_tool_call_id()
            registry.register_many(
                CitationUnit(
                    kind="kb_chunk",
                    tool_name="knowledge_search",
                    call_id=get_current_tool_call_id(),
                    title=f"report-{n}.txt",
                    source_name=f"report-{n}.txt",
                    text_excerpt=f"figure {n}",
                )
                for n in (1, 2, 3)
            )
        return _make_completed_output(
            context.execution_id, "Revenue grew [1]. Costs fell [3]. Invented [9]."
        )

    return fake_run


def _run(client, orch_id, auth_headers, body):
    seen: dict = {}
    with patch(
        "agentic.orchestration.orchestration.Orchestration.run",
        side_effect=_searching_run(seen),
    ):
        resp = client.post(
            f"/api/orchestrations/{orch_id}/run/stream",
            json={"message": "go", **body},
            headers=auth_headers,
            buffered=True,
        )
    assert resp.status_code == 200
    return _parse_sse_events(resp.get_data()), seen


def _complete(events):
    return next(e for e in events if e.get("event") == "complete")


class TestOrchestrationCitations:
    def test_units_are_announced_cited_stored_and_returned(
        self, client, app, mock_auth, auth_headers, orch_id
    ):
        events, seen = _run(client, orch_id, auth_headers, {"citations_enabled": True})

        assert seen["call_id"] == "call_search_1"
        registered = [e for e in events if e.get("event") == "citation_registered"]
        assert [e["key"] for e in registered] == [1, 2, 3]

        complete = _complete(events)
        assert complete["content"] == "Revenue grew [1]. Costs fell [3]. Invented ."
        assert [c["key"] for c in complete["citations"]] == ["1", "3"]

        resp = client.get(f"/api/orchestrations/runs/{complete['run_id']}", headers=auth_headers)
        assert resp.status_code == 200
        body = resp.get_json()
        assert body["content"] == complete["content"]
        units = body["citation_units"]
        assert [(u["key"], u["cited"]) for u in units] == [("1", True), ("2", False), ("3", True)]
        assert all(set(u) == UNIT_KEYS for u in units)
        assert (units[0]["call_id"], units[0]["title"]) == ("call_search_1", "report-1.txt")

    def test_a_run_without_citations_has_no_registry(
        self, client, app, mock_auth, auth_headers, orch_id
    ):
        events, seen = _run(client, orch_id, auth_headers, {})

        assert seen["registry"] is None
        complete = _complete(events)
        assert "citations" not in complete
        assert complete["content"] == "Revenue grew [1]. Costs fell [3]. Invented [9]."
        body = client.get(
            f"/api/orchestrations/runs/{complete['run_id']}", headers=auth_headers
        ).get_json()
        assert body["citation_units"] == []

    def test_citations_enabled_must_be_a_boolean(self, client, mock_auth, auth_headers, orch_id):
        resp = client.post(
            f"/api/orchestrations/{orch_id}/run/stream",
            json={"message": "go", "citations_enabled": "yes"},
            headers=auth_headers,
        )

        assert resp.status_code == 400
        assert resp.get_json() == {"error": "citations_enabled must be a boolean"}

    def test_deleting_the_run_deletes_its_units(
        self, client, app, mock_auth, auth_headers, orch_id
    ):
        events, _ = _run(client, orch_id, auth_headers, {"citations_enabled": True})
        run_id = _complete(events)["run_id"]

        with app.app_context():
            db.session.execute(
                text('DELETE FROM "ai".orchestration_runs WHERE run_id = :rid'), {"rid": run_id}
            )
            db.session.commit()
            left = db.session.execute(
                text(
                    'SELECT count(*) FROM "ai".message_citations '
                    "WHERE orchestration_run_id IS NOT NULL"
                )
            ).scalar()
        assert left == 0


class TestCitationInstructions:
    def test_sub_agents_cite_and_the_supervisor_keeps_markers(self, app, orch_id):
        with app.app_context():
            _, on = build_orchestration(orch_id, caller=ToolCaller.service(), citations_enabled=True)
            _, off = build_orchestration(orch_id, caller=ToolCaller.service())

        [agent_on] = [e.agent for e in on.entities if e.entity_type == "agent"]
        [agent_off] = [e.agent for e in off.entities if e.entity_type == "agent"]
        assert agent_on.system_prompt == "You are helpful.\n\n" + build_citation_instruction()
        assert agent_off.system_prompt == "You are helpful."
        assert on.orchestrator_config["additional_instructions"] == SUPERVISOR_CITATION_INSTRUCTION
        assert "additional_instructions" not in off.orchestrator_config
