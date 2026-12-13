"""Citations in orchestration runs.

Two kinds of test. In the first, ``Orchestration.run`` is patched with a fake
that does what a sub-agent's knowledge search does in a run that collects
citations: it emits the ``tool_call`` event, registers the units it shows
under the run's registry, and reports the sub-agent's answer. The fake's
answer is the supervisor's, with the markers it kept.

In the second (``TestRealEngines`` on), the real engines run with a scripted
model: each sub-agent calls its real ``knowledge_search`` tool, whose
retrieval is replaced by a fake that labels its chunks through the real
registry callback, so call ids, keys and the agent a unit names come from
the engine and the tool, not from the test.
"""

import re
import uuid
from unittest.mock import MagicMock, patch

import pytest
from agentic.execution.status import ExecutionStatus
from agentic.knowledge.models import RetrievedItem
from sqlalchemy import text

from agentic_project_service.db import db
from agentic_project_service.services.citation_registry import (
    CitationUnit,
    get_citation_registry,
    get_current_tool_call_id,
)
from agentic_project_service.services.citations import build_citation_instruction
from agentic_project_service.services.knowledge_search import format_items_as_context
from agentic_project_service.services.orchestration import (
    SUPERVISOR_CITATION_INSTRUCTION,
    build_orchestration,
)
from agentic_project_service.services.session import fetch_citations_for_runs
from agentic_project_service.services.tool_caller import ToolCaller
from tests.route._scripted_llm import offered_tools, stream, system_prompt
from tests.route.test_orchestration_answer import _named_agent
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
    "agent_id",
    "agent_name",
    "execution_id",
}
SUB_AGENT_ANSWER = "Revenue grew [1]. Costs fell [3]."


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


def _searching_run(seen: dict, answer="Revenue grew [1]. Costs fell [3]. Invented [9]."):
    def fake_run(input, context=None, **kwargs):
        seen["history"] = kwargs.get("history")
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
        # The engine reports each sub-agent's answer; the supervisor's
        # answer can only pass on the markers that one carried.
        kwargs["on_delegate_complete"](
            {
                "agent_name": "Researcher",
                "child_execution_id": f"delegate_{uuid.uuid4().hex[:12]}",
                "task": "figures",
                "content": SUB_AGENT_ANSWER,
                "status": ExecutionStatus.COMPLETED,
            }
        )
        return _make_completed_output(context.execution_id, answer)

    return fake_run


def _run(client, orch_id, auth_headers, body, **fake):
    seen: dict = {}
    with patch(
        "agentic.orchestration.orchestration.Orchestration.run",
        side_effect=_searching_run(seen, **fake),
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
        # The terminal chunk is the same cleaned answer.
        assert [e["content"] for e in events if e.get("event") == "chunk"] == [complete["content"]]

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


    def test_a_marker_no_sub_agent_wrote_is_not_a_citation(
        self, client, app, mock_auth, auth_headers, orch_id
    ):
        """Unit 2 exists, but no sub-agent's answer cited it: a [2] in the
        final answer was invented or renumbered by whoever wrote that answer,
        so it is removed instead of being attributed to unit 2."""
        events, _ = _run(
            client,
            orch_id,
            auth_headers,
            {"citations_enabled": True},
            answer="Revenue grew [1]. Costs fell [2].",
        )

        complete = _complete(events)
        assert complete["content"] == "Revenue grew [1]. Costs fell ."
        assert [c["key"] for c in complete["citations"]] == ["1"]
        units = client.get(
            f"/api/orchestrations/runs/{complete['run_id']}", headers=auth_headers
        ).get_json()["citation_units"]
        assert [(u["key"], u["cited"]) for u in units] == [("1", True), ("2", False), ("3", False)]

    def test_a_later_turn_replays_the_answer_without_its_markers(
        self, client, app, mock_auth, auth_headers, orch_id
    ):
        """Every run numbers its units from 1, so a marker replayed from an
        earlier turn would name a different unit of the next one."""
        events, _ = _run(client, orch_id, auth_headers, {"citations_enabled": True})
        session_id = next(e for e in events if e.get("event") == "start")["session_id"]

        _, seen = _run(
            client, orch_id, auth_headers, {"citations_enabled": True, "session_id": session_id}
        )

        assert seen["history"] == [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "Revenue grew. Costs fell. Invented ."},
        ]

    def test_session_messages_carry_each_answers_cited_units(
        self, client, app, mock_auth, auth_headers, orch_id
    ):
        events, _ = _run(client, orch_id, auth_headers, {"citations_enabled": True})
        session_id = next(e for e in events if e.get("event") == "start")["session_id"]
        _run(client, orch_id, auth_headers, {"session_id": session_id})  # no citations

        body = client.get(
            f"/api/orchestrations/{orch_id}/sessions/{session_id}/messages", headers=auth_headers
        ).get_json()

        first, second = [m for m in body["messages"] if m["role"] == "assistant"]
        assert first["content"] == "Revenue grew [1]. Costs fell [3]. Invented ."
        assert [(c["key"], c["title"]) for c in first["citations"]] == [
            ("1", "report-1.txt"),
            ("3", "report-3.txt"),
        ]
        assert all(set(c) == UNIT_KEYS for c in first["citations"])
        # The same units `complete` carried (a stored unit's source_name is
        # read from its source row, which this fake has none of).
        live = _complete(events)["citations"]
        assert [{**c, "source_name": ""} for c in live] == first["citations"]
        assert "citations" not in second

    def test_a_storage_failure_leaves_the_run_completed(
        self, client, app, mock_auth, auth_headers, orch_id, mocker
    ):
        mocker.patch(
            "agentic_project_service.routes.orchestrations.persist_orchestration_citations",
            side_effect=RuntimeError("the citations table is unavailable"),
        )

        events, _ = _run(client, orch_id, auth_headers, {"citations_enabled": True})

        complete = _complete(events)
        assert complete["status"] == "completed"
        assert [c["key"] for c in complete["citations"]] == ["1", "3"]
        assert not [e for e in events if e.get("event") == "error"]
        body = client.get(
            f"/api/orchestrations/runs/{complete['run_id']}", headers=auth_headers
        ).get_json()
        assert (body["status"], body["content"]) == ("completed", complete["content"])
        assert body["citation_units"] == []


class TestCitationOwnerColumn:
    """The owner column is interpolated into SQL, so only the two known
    columns are accepted, before anything is executed."""

    @pytest.mark.parametrize("column", ["id", "run_id; DROP TABLE x", "ORCHESTRATION_RUN_ID", ""])
    def test_an_unknown_owner_column_is_refused(self, column):
        session = MagicMock()

        with pytest.raises(ValueError, match="unknown citation owner column"):
            fetch_citations_for_runs(session, ["a-run"], owner_column=column)

        session.execute.assert_not_called()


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


# ---------------------------------------------------------------------------
# The real engines: scripted model, real agent loop, real knowledge_search tool
# ---------------------------------------------------------------------------

_NS = uuid.UUID("6f1c2d3e-0000-4000-8000-0000000000c1")
_SAID = re.compile(r"\w+ says so \[\d+\]\.")


def _content(message) -> str:
    content = message.get("content")
    if isinstance(content, list):
        return " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content or ""


def _citing_model(supervisor_calls: list | None = None):
    """A fake litellm.completion for the whole run.

    * A sub-agent ("You are <Name>.") searches for its own name, then answers
      "<Name> says so [n]." with the first label its search result carries,
      after any such statements its input already held.
    * The supervisor delegates to each agent in turn, then answers with the
      sub-agents' statements, markers kept.
    * The parallel strategy's merging agent does the same with its input.
    """

    def completion(**kwargs):
        messages = kwargs.get("messages") or []
        prompt = system_prompt(kwargs)
        results = [m for m in messages if m.get("role") == "tool"]
        delegations = sorted(t for t in offered_tools(kwargs) if t.startswith("delegate_to_"))
        if delegations:
            if supervisor_calls is not None:
                supervisor_calls.append(list(messages))
            if len(results) < len(delegations):
                return stream([], tool_call=(delegations[len(results)], {"task": "Tell me."}))
            said = [statement for m in results for statement in _SAID.findall(_content(m))]
            return stream(["Summary: " + " ".join(said)])
        users = " ".join(_content(m) for m in messages if m.get("role") == "user")
        if "You combine multiple analysis results" in prompt:
            return stream(["Merged: " + " ".join(sorted(_SAID.findall(users)))])
        name = re.search(r"You are (\w+)\.", prompt).group(1)
        if not results:
            return stream([], tool_call=("knowledge_search", {"query": name.lower()}))
        label = re.search(r"\[(\d+)\]", _content(results[-1])).group(1)
        return stream([" ".join([*_SAID.findall(users), f"{name} says so [{label}]."])])

    return completion


@pytest.fixture
def fake_retrieval(mocker):
    """Two chunks per query, labelled through the real registry callback."""

    def fake(db_session, query, knowledge_base_configs, register_items=None, **_):
        items = [
            RetrievedItem(
                item_id=str(uuid.uuid5(_NS, f"{query}-{n}")),
                text=f"{query} fact {n}",
                score=1.0 - n / 10,
                source_id=None,
                knowledge_base_id=knowledge_base_configs[0]["id"],
                meta={"source_name": f"{query}-{n}.txt"},
            )
            for n in (1, 2)
        ]
        labels = register_items(items) if register_items else None
        formatted, _ = format_items_as_context(items, group_by_document=False, labels=labels)
        handler_id = str(uuid.uuid4())
        db_session.execute(
            text(
                'INSERT INTO "ai".context_handlers (id, query, knowledge_base_configs) '
                "VALUES (:id, :q, '[]')"
            ),
            {"id": handler_id, "q": query},
        )
        return handler_id, {"formatted_context": formatted, "retrieved_context": [], "errors": []}

    mocker.patch(
        "agentic_project_service.services.tool_registry.create_and_execute", side_effect=fake
    )


@pytest.fixture
def two_agents(app, client, mock_auth, auth_headers, test_knowledge_base, fake_retrieval):
    """Alpha and Beta, each with the knowledge base attached: name -> agent id."""
    agents = {}
    for name in ("Alpha", "Beta"):
        agents[name] = _named_agent(app, name)
        resp = client.post(
            f"/api/agents/{agents[name]}/knowledge-bases",
            json={"knowledge_base_id": test_knowledge_base["id"]},
            headers=auth_headers,
        )
        assert resp.status_code == 201
    return agents


def _real_run(client, monkeypatch, orch_id, auth_headers, body=None, supervisor_calls=None):
    import litellm

    monkeypatch.setattr(litellm, "completion", _citing_model(supervisor_calls))
    resp = client.post(
        f"/api/orchestrations/{orch_id}/run/stream",
        json={"message": "What do they say?", "citations_enabled": True, **(body or {})},
        headers=auth_headers,
        buffered=True,
    )
    assert resp.status_code == 200
    events = _parse_sse_events(resp.get_data())
    complete = _complete(events)
    assert complete["status"] == "completed", complete
    run = client.get(
        f"/api/orchestrations/runs/{complete['run_id']}", headers=auth_headers
    ).get_json()
    return events, complete, run


def _assert_units_name_their_agents(events, complete, run, agents):
    """Four units, two per agent, under run-wide keys; each names the agent
    whose search showed it and that agent's execution, in the stream, in
    `complete` and in the stored run alike."""
    registered = [e for e in events if e.get("event") == "citation_registered"]
    assert sorted(e["key"] for e in registered) == [1, 2, 3, 4]
    # agent id -> the run_id of its stored (delegated) run in this run.
    child_run_of = {
        str(agent_id): child_run_id
        for agent_id, child_run_id in db.session.execute(
            text('SELECT agent_id, run_id FROM "ai".agent_runs WHERE run_id = ANY(:ids)'),
            {"ids": [cr["run_id"] for cr in run["child_runs"]]},
        )
    }
    assert set(child_run_of) == set(agents.values())

    by_agent: dict[str, list[int]] = {}
    for e in registered:
        assert e["agent_id"] == agents[e["agent_name"]]
        assert e["execution_id"] == child_run_of[e["agent_id"]]
        by_agent.setdefault(e["agent_name"], []).append(e["key"])
    # One search each: its two chunks get neighbouring keys, never shared.
    assert sorted(sorted(keys) for keys in by_agent.values()) == [[1, 2], [3, 4]]

    units = run["citation_units"]
    assert [u["key"] for u in units] == ["1", "2", "3", "4"]
    assert all(set(u) == UNIT_KEYS for u in units)
    for unit in units:
        announced = next(e for e in registered if e["key"] == int(unit["key"]))
        assert (unit["agent_id"], unit["agent_name"], unit["execution_id"]) == (
            announced["agent_id"],
            announced["agent_name"],
            announced["execution_id"],
        )
        # The id of the tool call the sub-agent's loop announced, read by the
        # tool through track_tool_call_id. Both sub-agents' calls have the
        # same id here; the execution tells them apart.
        assert unit["call_id"] == "call_knowledge_search"
        assert unit["title"].startswith(unit["agent_name"].lower())

    # The answer cites one unit of each agent, by the marker that agent wrote.
    cited = [u for u in units if u["cited"]]
    assert sorted(u["agent_name"] for u in cited) == ["Alpha", "Beta"]
    assert [c["key"] for c in complete["citations"]] == [u["key"] for u in cited]
    for unit in cited:
        assert f"{unit['agent_name']} says so [{unit['key']}]." in complete["content"]
    assert complete["content"] == run["content"]
    return units


class TestRealEngines:
    def test_supervisor(self, client, app, mock_auth, auth_headers, two_agents, monkeypatch):
        orch_id = _create_orchestration(app, "supervisor", list(two_agents.values()))

        events, complete, run = _real_run(client, monkeypatch, orch_id, auth_headers)

        units = _assert_units_name_their_agents(events, complete, run, two_agents)
        assert complete["content"] == "Summary: Alpha says so [1]. Beta says so [3]."
        # A unit's execution is the delegation it was shown in.
        started = {
            e["agent"]: e["child_execution_id"]
            for e in events
            if e.get("event") == "delegation_started"
        }
        assert {u["agent_name"]: u["execution_id"] for u in units} == started

    def test_sequential(self, client, app, mock_auth, auth_headers, two_agents, monkeypatch):
        orch_id = _create_orchestration(app, "sequential", list(two_agents.values()))

        events, complete, run = _real_run(client, monkeypatch, orch_id, auth_headers)

        _assert_units_name_their_agents(events, complete, run, two_agents)
        # Beta's answer carries Alpha's statement, marker included.
        assert complete["content"] == "Alpha says so [1]. Beta says so [3]."

    def test_parallel_sub_agents_share_one_registry(
        self, client, app, mock_auth, auth_headers, two_agents, monkeypatch
    ):
        """Both sub-agents search at once and register through one registry:
        no key is given twice, and the merged answer's markers resolve to the
        unit each agent cited, whichever agent registered first."""
        orch_id = _create_orchestration(app, "parallel", list(two_agents.values()))

        events, complete, run = _real_run(client, monkeypatch, orch_id, auth_headers)

        units = _assert_units_name_their_agents(events, complete, run, two_agents)
        first_key = {
            name: min(int(u["key"]) for u in units if u["agent_name"] == name)
            for name in two_agents
        }
        assert complete["content"] == (
            f"Merged: Alpha says so [{first_key['Alpha']}]. Beta says so [{first_key['Beta']}]."
        )

    def test_a_second_turn_and_the_session_messages(
        self, client, app, mock_auth, auth_headers, two_agents, monkeypatch
    ):
        orch_id = _create_orchestration(app, "supervisor", list(two_agents.values()))
        events, first, _ = _real_run(client, monkeypatch, orch_id, auth_headers)
        session_id = next(e for e in events if e.get("event") == "start")["session_id"]

        supervisor_calls: list = []
        _, second, run = _real_run(
            client,
            monkeypatch,
            orch_id,
            auth_headers,
            body={"session_id": session_id},
            supervisor_calls=supervisor_calls,
        )

        # The supervisor is shown the first answer without its markers ...
        replayed = [_content(m) for m in supervisor_calls[0] if m.get("role") == "assistant"]
        assert replayed == ["Summary: Alpha says so. Beta says so."]
        # ... and the second run numbers its own units from 1 again.
        assert [u["key"] for u in run["citation_units"]] == ["1", "2", "3", "4"]
        assert second["content"] == first["content"]

        messages = client.get(
            f"/api/orchestrations/{orch_id}/sessions/{session_id}/messages", headers=auth_headers
        ).get_json()["messages"]
        answers = [m for m in messages if m["role"] == "assistant"]
        assert [m["run_id"] for m in answers] == [first["run_id"], second["run_id"]]
        for message, complete in zip(answers, (first, second)):
            assert [c["key"] for c in message["citations"]] == ["1", "3"]
            for stored, live in zip(message["citations"], complete["citations"], strict=True):
                assert (stored["key"], stored["agent_name"], stored["execution_id"]) == (
                    live["key"],
                    live["agent_name"],
                    live["execution_id"],
                )
        # The two runs' units are different rows: each names its own executions.
        assert {c["execution_id"] for c in answers[0]["citations"]}.isdisjoint(
            c["execution_id"] for c in answers[1]["citations"]
        )
