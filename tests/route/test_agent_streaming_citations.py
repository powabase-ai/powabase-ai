"""Run-wide citation keys through /run/stream (ReAct branch).

``Agent.run`` is patched with a fake that calls the run's real tools:
* ``knowledge_search``: retrieval is replaced by a fake that uses the real
  registry callback and the real context formatter.
* MCP tools: the MCP client is replaced by canned results.
The fake emits the engine's ``tool_call`` events itself, the way the agent loop
does before running each tool.
"""

import json
import socket
import uuid

import pytest
from agentic.knowledge.models import RetrievedItem
from agentic.mcp.types import McpToolInfo
from sqlalchemy import text

from agentic_project_service.db import db
from agentic_project_service.services.knowledge_search import format_items_as_context
from tests.route.test_agent_streaming import _make_fake_agent_output, _parse_sse_events

_NS = uuid.UUID("6f1c2d3e-0000-4000-8000-000000000000")
SEARCH_RESULT = json.dumps(
    {
        "results": [
            {"name": "Item A", "link": "https://example.org/a"},
            {"name": "Item B", "link": "https://example.org/b"},
        ]
    }
)
MAPPING = {"search_items": {"items": "$.results[*]", "title": "name", "url": "link"}}


def _chunk_id(query: str, n: int) -> str:
    return str(uuid.uuid5(_NS, f"{query}-{n}"))


def _tool_call(context, tool_name: str, call_id: str, arguments: dict) -> None:
    context.emit_event(
        {
            "type": "tool_call",
            "step": 1,
            "tool_name": tool_name,
            "arguments": arguments,
            "call_id": call_id,
        }
    )


def _events(resp, name: str) -> list[dict]:
    return [e for e in _parse_sse_events(resp.get_data()) if e.get("event") == name]


def _rows(run_id: str) -> list[tuple]:
    return db.session.execute(
        text(
            "SELECT c.citation_key, c.cited, c.kind, c.knowledge_base_id::text "
            'FROM "ai".message_citations c JOIN "ai".agent_runs r ON r.id = c.run_id '
            "WHERE r.run_id = :rid ORDER BY c.citation_key"
        ),
        {"rid": run_id},
    ).all()


@pytest.fixture(autouse=True)
def _llm_ready(monkeypatch):
    # Only citation handling is under test, not whether an LLM key is configured.
    monkeypatch.setattr(
        "agentic_project_service.routes.agents.check_model_available", lambda model: None
    )
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    # Use output.content as the final answer so the fake's markers survive.
    monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")


@pytest.fixture
def kb_agent(client, mock_auth, auth_headers, test_agent, test_knowledge_base):
    resp = client.post(
        f"/api/agents/{test_agent['id']}/knowledge-bases",
        json={"knowledge_base_id": test_knowledge_base["id"]},
        headers=auth_headers,
    )
    assert resp.status_code == 201
    return {"agent_id": test_agent["id"], "kb_id": test_knowledge_base["id"]}


@pytest.fixture
def fake_retrieval(mocker):
    """Two chunks per query, labelled through the real registry callback."""

    def fake(
        db_session,
        query,
        knowledge_base_configs,
        max_context_tokens=None,
        session_history=None,
        register_items=None,
        register_page=None,
    ):
        kb_id = knowledge_base_configs[0]["id"]
        items = [
            RetrievedItem(
                item_id=_chunk_id(query, n),
                text=f"{query} fact {n}",
                score=1.0 - n / 10,
                source_id=None,
                knowledge_base_id=kb_id,
                meta={"source_name": f"{query}.txt"},
            )
            for n in (1, 2)
        ]
        labels = register_items(items) if register_items else None
        formatted, _ = format_items_as_context(items, group_by_document=False, labels=labels)
        handler_id = str(uuid.uuid5(_NS, f"handler-{query}"))
        db_session.execute(
            text(
                'INSERT INTO "ai".context_handlers (id, query, knowledge_base_configs) '
                "VALUES (:id, :q, '[]') ON CONFLICT (id) DO NOTHING"
            ),
            {"id": handler_id, "q": query},
        )
        return handler_id, {"formatted_context": formatted, "retrieved_context": [], "errors": []}

    mocker.patch(
        "agentic_project_service.services.tool_registry.create_and_execute", side_effect=fake
    )


@pytest.fixture
def fake_mcp(mocker):
    schema = {"type": "object", "properties": {"q": {"type": "string"}}}
    mocker.patch(
        "agentic.mcp.client.discover_mcp_tools",
        return_value=[
            McpToolInfo(
                name="search_items", description="Search.", input_schema=schema, read_only_hint=True
            ),
            McpToolInfo(
                name="lookup", description="Look up.", input_schema=schema, read_only_hint=True
            ),
        ],
    )
    results = {"search_items": SEARCH_RESULT, "lookup": "Plain answer text."}
    mocker.patch(
        "agentic.mcp.client.call_mcp_tool", side_effect=lambda **kw: results[kw["tool_name"]]
    )


@pytest.fixture(autouse=True)
def _mcp_host_resolves(monkeypatch):
    """mcp.example.com resolves to a public address, offline: saving an MCP
    server checks its URL, and a host that does not resolve is refused. Every
    other name (the test database's) resolves as usual."""
    real = socket.getaddrinfo

    def getaddrinfo(host, port, *args, **kwargs):
        if host in ("mcp.example.com", b"mcp.example.com"):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.215.14", port or 443))]
        return real(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


def _add_mcp_server(client, auth_headers, agent_id, mapping):
    resp = client.post(
        f"/api/agents/{agent_id}/mcp-servers",
        json={"name": "docs", "url": "https://mcp.example.com", "citation_mapping": mapping},
        headers=auth_headers,
    )
    assert resp.status_code == 201


def _stream(client, auth_headers, agent_id, **body):
    resp = client.post(
        f"/api/agents/{agent_id}/run/stream",
        json={"message": "question", **body},
        headers=auth_headers,
        buffered=True,
    )
    assert resp.status_code == 200
    return resp


def test_a_marker_on_the_second_search_resolves_to_the_second_search(
    client, kb_agent, fake_retrieval, auth_headers, mocker
):
    seen = {}

    def fake_run(messages, *, context=None, tools=None, **kwargs):
        search = tools["knowledge_search"]
        _tool_call(context, "knowledge_search", "call_a", {"query": "alpha"})
        seen["first"] = search.execute({"query": "alpha"}, context)
        _tool_call(context, "knowledge_search", "call_b", {"query": "beta"})
        seen["second"] = search.execute({"query": "beta"}, context)
        return _make_fake_agent_output(content="Beta holds [3]; nothing holds [99].")

    mocker.patch("agentic.agent.agent.Agent.run", side_effect=fake_run)
    resp = _stream(client, auth_headers, kb_agent["agent_id"], citations_enabled=True)

    assert "[1]" in seen["first"] and "[2]" in seen["first"]
    assert "[3]" in seen["second"] and "[4]" in seen["second"]
    assert "[1]" not in seen["second"]

    registered = _events(resp, "citation_registered")
    assert [e["key"] for e in registered] == [1, 2, 3, 4]
    assert {e["kind"] for e in registered} == {"kb_chunk"}
    assert registered[2]["title"] == "beta.txt"

    [complete] = _events(resp, "complete")
    assert complete["content"] == "Beta holds [3]; nothing holds ."
    [cite] = complete["citations"]
    assert (cite["key"], cite["item_id"], cite["kind"]) == ("3", _chunk_id("beta", 1), "kb_chunk")
    assert (cite["tool_name"], cite["call_id"], cite["cited"]) == (
        "knowledge_search",
        "call_b",
        True,
    )
    assert cite["knowledge_base_id"] == kb_agent["kb_id"]

    run_id = _events(resp, "start")[0]["run_id"]
    assert _rows(run_id) == [
        (1, False, "kb_chunk", kb_agent["kb_id"]),
        (2, False, "kb_chunk", kb_agent["kb_id"]),
        (3, True, "kb_chunk", kb_agent["kb_id"]),
        (4, False, "kb_chunk", kb_agent["kb_id"]),
    ]


def test_prefetched_context_keeps_its_labels_and_tools_continue_after_it(
    client, kb_agent, fake_retrieval, auth_headers, mocker
):
    seen = {}

    def fake_run(messages, *, context=None, tools=None, **kwargs):
        _tool_call(context, "knowledge_search", "call_a", {"query": "alpha"})
        seen["search"] = tools["knowledge_search"].execute({"query": "alpha"}, context)
        return _make_fake_agent_output(content="Seed [1], alpha [3].")

    mocker.patch("agentic.agent.agent.Agent.run", side_effect=fake_run)
    resp = _stream(
        client,
        auth_headers,
        kb_agent["agent_id"],
        citations_enabled=True,
        context_items=[{"text": "Seed fact."}],
    )

    assert "[2]" in seen["search"] and "[3]" in seen["search"]
    assert "[1]" not in seen["search"]
    [complete] = _events(resp, "complete")
    seed, chunk = complete["citations"]
    assert (seed["key"], seed["text_excerpt"], seed["tool_name"]) == ("1", "Seed fact.", None)
    assert (chunk["key"], chunk["item_id"]) == ("3", _chunk_id("alpha", 2))


def test_mapped_mcp_items_and_unmapped_calls_get_run_keys(
    client, mock_auth, test_agent, fake_mcp, auth_headers, mocker
):
    _add_mcp_server(client, auth_headers, test_agent["id"], MAPPING)
    seen = {}

    def fake_run(messages, *, context=None, tools=None, **kwargs):
        _tool_call(context, "mcp__docs__search_items", "call_s", {"q": "a"})
        seen["search"] = tools["mcp__docs__search_items"].execute({"q": "a"}, context)
        _tool_call(context, "mcp__docs__lookup", "call_l", {})
        seen["lookup"] = tools["mcp__docs__lookup"].execute({}, context)
        return _make_fake_agent_output(content="A is first [1]. Plain [3].")

    mocker.patch("agentic.agent.agent.Agent.run", side_effect=fake_run)
    resp = _stream(client, auth_headers, test_agent["id"], citations_enabled=True)

    assert [r["cite"] for r in json.loads(seen["search"])["results"]] == ["[1]", "[2]"]
    assert seen["lookup"] == "[3] Plain answer text."
    registered = _events(resp, "citation_registered")
    assert [(e["key"], e["kind"], e["title"], e["url"]) for e in registered] == [
        (1, "tool_item", "Item A", "https://example.org/a"),
        (2, "tool_item", "Item B", "https://example.org/b"),
        (3, "tool_call", "mcp__docs__lookup {}", None),
    ]
    [complete] = _events(resp, "complete")
    item, call = complete["citations"]
    assert (item["key"], item["call_id"], item["meta"]) == (
        "1",
        "call_s",
        {"name": "Item A", "link": "https://example.org/a"},
    )
    assert (call["key"], call["meta"]) == ("3", {"raw": "Plain answer text.", "arguments": {}})

    run_id = _events(resp, "start")[0]["run_id"]
    units = client.get(f"/api/agents/runs/{run_id}", headers=auth_headers).get_json()[
        "citation_units"
    ]
    assert [(u["key"], u["cited"]) for u in units] == [("1", True), ("2", False), ("3", True)]


def test_a_server_without_a_mapping_is_not_keyed_and_nothing_is_stripped(
    client, mock_auth, test_agent, fake_mcp, auth_headers, mocker
):
    _add_mcp_server(client, auth_headers, test_agent["id"], None)
    seen = {}

    def fake_run(messages, *, context=None, tools=None, **kwargs):
        _tool_call(context, "mcp__docs__lookup", "call_l", {})
        seen["lookup"] = tools["mcp__docs__lookup"].execute({}, context)
        return _make_fake_agent_output(content="Plain [1].")

    mocker.patch("agentic.agent.agent.Agent.run", side_effect=fake_run)
    resp = _stream(client, auth_headers, test_agent["id"], citations_enabled=True)

    assert seen["lookup"] == "Plain answer text."
    assert _events(resp, "citation_registered") == []
    [complete] = _events(resp, "complete")
    assert complete["content"] == "Plain [1]."
    assert "citations" not in complete
    assert _rows(_events(resp, "start")[0]["run_id"]) == []


def test_citations_off_leaves_mapped_results_alone(
    client, mock_auth, test_agent, fake_mcp, auth_headers, mocker
):
    _add_mcp_server(client, auth_headers, test_agent["id"], MAPPING)
    seen = {}

    def fake_run(messages, *, context=None, tools=None, **kwargs):
        _tool_call(context, "mcp__docs__search_items", "call_s", {"q": "a"})
        seen["search"] = tools["mcp__docs__search_items"].execute({"q": "a"}, context)
        return _make_fake_agent_output(content="A [1].")

    mocker.patch("agentic.agent.agent.Agent.run", side_effect=fake_run)
    resp = _stream(client, auth_headers, test_agent["id"])

    assert seen["search"] == SEARCH_RESULT
    assert _events(resp, "citation_registered") == []
    assert _rows(_events(resp, "start")[0]["run_id"]) == []


def test_a_citation_storage_failure_does_not_fail_a_completed_run(
    client, kb_agent, fake_retrieval, auth_headers, mocker
):
    def fake_run(messages, *, context=None, tools=None, **kwargs):
        _tool_call(context, "knowledge_search", "call_a", {"query": "alpha"})
        tools["knowledge_search"].execute({"query": "alpha"}, context)
        return _make_fake_agent_output(content="Alpha [1].")

    mocker.patch("agentic.agent.agent.Agent.run", side_effect=fake_run)
    mocker.patch(
        "agentic_project_service.routes.agents.persist_citations",
        side_effect=RuntimeError("storage down"),
    )
    resp = _stream(client, auth_headers, kb_agent["agent_id"], citations_enabled=True)

    assert _events(resp, "error") == []
    [complete] = _events(resp, "complete")
    assert complete["status"] == "completed"
    run_id = _events(resp, "start")[0]["run_id"]
    run = client.get(f"/api/agents/runs/{run_id}", headers=auth_headers).get_json()
    assert run["status"] == "completed"


_PAGE_SOURCE = str(uuid.uuid5(_NS, "page-source"))


@pytest.fixture
def page_kb_agent(client, mock_auth, auth_headers, test_agent):
    resp = client.post(
        "/api/knowledge-bases",
        json={
            "name": "Page KB",
            "retrieval_config": {"method": "vector_search", "citation_granularity": "page"},
        },
        headers=auth_headers,
    )
    assert resp.status_code == 201
    kb_id = resp.get_json()["id"]
    resp = client.post(
        f"/api/agents/{test_agent['id']}/knowledge-bases",
        json={"knowledge_base_id": kb_id},
        headers=auth_headers,
    )
    assert resp.status_code == 201
    return {"agent_id": test_agent["id"], "kb_id": kb_id}


@pytest.fixture
def fake_page_search(mocker):
    """Real retrieval over a canned hit on pages 3-4, with stored page texts."""
    texts = {3: "Delivery is due in May.", 4: "The price is fixed."}

    def search(**kwargs):
        return [
            RetrievedItem(
                item_id=_chunk_id("pages", 1),
                text="Delivery is due in May. The price is fixed.",
                score=0.9,
                source_id=_PAGE_SOURCE,
                knowledge_base_id=kwargs["knowledge_base_id"],
                meta={"pages": [3, 4], "source_name": "contract.pdf"},
            )
        ]

    class Loader:
        def __init__(self, db_session):
            pass

        def prefetch(self, items):
            return {_PAGE_SOURCE: dict(texts)}

        def load(self, source_id, pages):
            return {p: texts[p] for p in pages if p in texts}

    mocker.patch(
        "agentic_project_service.services.context_handler.search_knowledge_base",
        side_effect=search,
    )
    mocker.patch("agentic_project_service.services.context_handler.PageTextLoader", Loader)


def test_a_page_marker_resolves_to_that_one_page(
    client, page_kb_agent, fake_page_search, auth_headers, mocker
):
    seen = {}

    def fake_run(messages, *, context=None, tools=None, **kwargs):
        _tool_call(context, "knowledge_search", "call_p", {"query": "price"})
        seen["search"] = tools["knowledge_search"].execute({"query": "price"}, context)
        _tool_call(context, "knowledge_search", "call_q", {"query": "price again"})
        seen["again"] = tools["knowledge_search"].execute({"query": "price again"}, context)
        return _make_fake_agent_output(content="The price is fixed [2].")

    mocker.patch("agentic.agent.agent.Agent.run", side_effect=fake_run)
    resp = _stream(client, auth_headers, page_kb_agent["agent_id"], citations_enabled=True)

    assert "[1] contract.pdf, PDF page 3\nDelivery is due in May." in seen["search"]
    assert "[2] contract.pdf, PDF page 4\nThe price is fixed." in seen["search"]
    # The second search shows the same pages under the same keys.
    assert "[2] contract.pdf, PDF page 4" in seen["again"]

    registered = _events(resp, "citation_registered")
    assert [(e["key"], e["page"]) for e in registered] == [(1, 3), (2, 4)]

    [complete] = _events(resp, "complete")
    [cite] = complete["citations"]
    assert cite["key"] == "2"
    assert cite["meta"]["page"] == 4
    assert cite["meta"]["pages"] == [4]
    assert cite["meta"]["citation_granularity"] == "page"
    assert cite["text_excerpt"] == "The price is fixed."

    run_id = _events(resp, "start")[0]["run_id"]
    assert _rows(run_id) == [
        (1, False, "kb_chunk", page_kb_agent["kb_id"]),
        (2, True, "kb_chunk", page_kb_agent["kb_id"]),
    ]


def _assistant_texts(messages) -> list[str]:
    out = []
    for m in messages:
        role = m.get("role") if isinstance(m, dict) else getattr(m, "role", None)
        content = m.get("content") if isinstance(m, dict) else getattr(m, "content", None)
        if role == "assistant" and isinstance(content, str):
            out.append(content)
    return out


def test_a_run_continuing_a_session_keeps_the_sessions_keys(
    client, mock_auth, test_agent, fake_mcp, auth_headers, mocker
):
    """A follow-up run (a revision of a draft) sees the draft's markers, may
    keep them, and its own units are numbered after them."""
    _add_mcp_server(client, auth_headers, test_agent["id"], MAPPING)
    seen = {}

    def first_run(messages, *, context=None, tools=None, **kwargs):
        _tool_call(context, "mcp__docs__search_items", "call_s", {"q": "a"})
        tools["mcp__docs__search_items"].execute({"q": "a"}, context)
        _tool_call(context, "mcp__docs__lookup", "call_l", {})
        tools["mcp__docs__lookup"].execute({}, context)
        return _make_fake_agent_output(content="A is first [1]. Plain [3].")

    mocker.patch("agentic.agent.agent.Agent.run", side_effect=first_run)
    first = _stream(client, auth_headers, test_agent["id"], citations_enabled=True)
    session_id = _events(first, "start")[0]["session_id"]

    def revision(messages, *, context=None, tools=None, **kwargs):
        seen["history"] = _assistant_texts(messages)
        _tool_call(context, "mcp__docs__lookup", "call_l2", {})
        seen["lookup"] = tools["mcp__docs__lookup"].execute({}, context)
        return _make_fake_agent_output(content="A is first [1]. Plain [3]. Again [4]. Gone [9].")

    mocker.patch("agentic.agent.agent.Agent.run", side_effect=revision)
    second = _stream(
        client, auth_headers, test_agent["id"], citations_enabled=True, session_id=session_id
    )

    assert seen["history"] == ["A is first [1]. Plain [3]."]
    assert seen["lookup"] == "[4] Plain answer text."
    assert [e["key"] for e in _events(second, "citation_registered")] == [4]
    [complete] = _events(second, "complete")
    assert complete["content"] == "A is first [1]. Plain [3]. Again [4]. Gone ."
    assert [(c["key"], c["call_id"]) for c in complete["citations"]] == [
        ("1", "call_s"),
        ("3", "call_l"),
        ("4", "call_l2"),
    ]
    assert complete["citations"][0]["meta"] == {"name": "Item A", "link": "https://example.org/a"}
    # The carried units the revision did not cite are the first run's alone.
    run_id = _events(second, "start")[0]["run_id"]
    assert [(key, cited) for key, cited, _, _ in _rows(run_id)] == [
        (1, True),
        (3, True),
        (4, True),
    ]


def test_a_run_with_prefetched_context_numbers_from_one_as_before(
    client, kb_agent, fake_retrieval, auth_headers, mocker
):
    """Pre-fetched context is labelled [1]..[k] before the run starts, so such
    a run cannot continue the session's numbering: it restarts at 1, and the
    earlier markers, which would now be ambiguous, are stripped from history."""
    seen = {}

    def first_run(messages, *, context=None, tools=None, **kwargs):
        _tool_call(context, "knowledge_search", "call_a", {"query": "alpha"})
        tools["knowledge_search"].execute({"query": "alpha"}, context)
        return _make_fake_agent_output(content="Alpha [1].")

    mocker.patch("agentic.agent.agent.Agent.run", side_effect=first_run)
    first = _stream(client, auth_headers, kb_agent["agent_id"], citations_enabled=True)
    session_id = _events(first, "start")[0]["session_id"]

    def second_run(messages, *, context=None, tools=None, **kwargs):
        seen["history"] = _assistant_texts(messages)
        return _make_fake_agent_output(content="Seed [1].")

    mocker.patch("agentic.agent.agent.Agent.run", side_effect=second_run)
    second = _stream(
        client,
        auth_headers,
        kb_agent["agent_id"],
        citations_enabled=True,
        session_id=session_id,
        context_items=[{"text": "Seed fact."}],
    )

    assert seen["history"] == ["Alpha."]
    [complete] = _events(second, "complete")
    [seed] = complete["citations"]
    assert (seed["key"], seed["text_excerpt"]) == ("1", "Seed fact.")


def test_after_a_restarted_run_each_earlier_marker_keeps_only_its_own_key(
    client, kb_agent, fake_retrieval, auth_headers, mocker
):
    """Two earlier runs both numbered from 1 (one had pre-fetched context, as
    every run did before keys carried over). A key means what the NEWEST run
    holding it registered; an older run's marker on that key is stripped from
    history, its markers on other keys stay."""
    seen = {}

    def first_run(messages, *, context=None, tools=None, **kwargs):
        _tool_call(context, "knowledge_search", "call_a", {"query": "alpha"})
        tools["knowledge_search"].execute({"query": "alpha"}, context)
        return _make_fake_agent_output(content="Alpha [1] and [2].")

    mocker.patch("agentic.agent.agent.Agent.run", side_effect=first_run)
    first = _stream(client, auth_headers, kb_agent["agent_id"], citations_enabled=True)
    session_id = _events(first, "start")[0]["session_id"]

    mocker.patch(
        "agentic.agent.agent.Agent.run",
        side_effect=lambda *a, **k: _make_fake_agent_output(content="Seed [1]."),
    )
    _stream(
        client,
        auth_headers,
        kb_agent["agent_id"],
        citations_enabled=True,
        session_id=session_id,
        context_items=[{"text": "Seed fact."}],
    )

    def third_run(messages, *, context=None, tools=None, **kwargs):
        seen["history"] = _assistant_texts(messages)
        _tool_call(context, "knowledge_search", "call_c", {"query": "gamma"})
        seen["search"] = tools["knowledge_search"].execute({"query": "gamma"}, context)
        return _make_fake_agent_output(content="Seed [1], alpha [2], gamma [3].")

    mocker.patch("agentic.agent.agent.Agent.run", side_effect=third_run)
    third = _stream(
        client, auth_headers, kb_agent["agent_id"], citations_enabled=True, session_id=session_id
    )

    assert seen["history"] == ["Alpha and [2].", "Seed [1]."]
    assert "[3]" in seen["search"] and "[4]" in seen["search"]
    [complete] = _events(third, "complete")
    seed, alpha, gamma = complete["citations"]
    assert (seed["key"], seed["text_excerpt"]) == ("1", "Seed fact.")
    assert (alpha["key"], alpha["item_id"]) == ("2", _chunk_id("alpha", 2))
    assert (gamma["key"], gamma["item_id"]) == ("3", _chunk_id("gamma", 1))


def test_a_marker_two_runs_share_stays_in_both_answers(
    client, mock_auth, test_agent, fake_mcp, auth_headers, mocker
):
    """Once keys carry over, a revision that cites a draft's key stores the
    same unit under it: the third run's history keeps that marker in the
    draft and in the revision."""
    _add_mcp_server(client, auth_headers, test_agent["id"], MAPPING)
    seen = {}

    def draft(messages, *, context=None, tools=None, **kwargs):
        _tool_call(context, "mcp__docs__search_items", "call_s", {"q": "a"})
        tools["mcp__docs__search_items"].execute({"q": "a"}, context)
        return _make_fake_agent_output(content="A [1]. B [2].")

    def revision(messages, *, context=None, tools=None, **kwargs):
        _tool_call(context, "mcp__docs__lookup", "call_l", {})
        tools["mcp__docs__lookup"].execute({}, context)
        return _make_fake_agent_output(content="A [1]. Plain [3].")

    def follow_up(messages, *, context=None, tools=None, **kwargs):
        seen["history"] = _assistant_texts(messages)
        return _make_fake_agent_output(content="As said [1].")

    mocker.patch("agentic.agent.agent.Agent.run", side_effect=draft)
    session_id = _events(
        _stream(client, auth_headers, test_agent["id"], citations_enabled=True), "start"
    )[0]["session_id"]
    for fake in (revision, follow_up):
        mocker.patch("agentic.agent.agent.Agent.run", side_effect=fake)
        last = _stream(
            client, auth_headers, test_agent["id"], citations_enabled=True, session_id=session_id
        )

    assert seen["history"] == ["A [1]. B [2].", "A [1]. Plain [3]."]
    [complete] = _events(last, "complete")
    [cite] = complete["citations"]
    assert (cite["key"], cite["call_id"]) == ("1", "call_s")


def test_a_key_no_answer_cited_is_not_carried(
    client, mock_auth, test_agent, fake_mcp, auth_headers, mocker
):
    """Only cited units carry. A run with pre-fetched context that registers
    keys 1..4 and cites [1] takes key 1 alone: the draft's [2] and [3] stay
    in history, and a stray [4] (a seed nobody cited) is stripped."""
    _add_mcp_server(client, auth_headers, test_agent["id"], MAPPING)
    seen = {}

    def draft(messages, *, context=None, tools=None, **kwargs):
        _tool_call(context, "mcp__docs__search_items", "call_s", {"q": "a"})
        tools["mcp__docs__search_items"].execute({"q": "a"}, context)
        _tool_call(context, "mcp__docs__lookup", "call_l", {})
        tools["mcp__docs__lookup"].execute({}, context)
        return _make_fake_agent_output(content="B [2]. Plain [3].")

    mocker.patch("agentic.agent.agent.Agent.run", side_effect=draft)
    session_id = _events(
        _stream(client, auth_headers, test_agent["id"], citations_enabled=True), "start"
    )[0]["session_id"]

    mocker.patch(
        "agentic.agent.agent.Agent.run",
        side_effect=lambda *a, **k: _make_fake_agent_output(content="Seed [1]."),
    )
    _stream(
        client,
        auth_headers,
        test_agent["id"],
        citations_enabled=True,
        session_id=session_id,
        context_items=[{"text": f"Seed {n}."} for n in range(1, 5)],
    )

    def follow_up(messages, *, context=None, tools=None, **kwargs):
        seen["history"] = _assistant_texts(messages)
        _tool_call(context, "mcp__docs__lookup", "call_l2", {})
        seen["lookup"] = tools["mcp__docs__lookup"].execute({}, context)
        return _make_fake_agent_output(content="Seed [1]. B [2]. Plain [3]. Stray [4].")

    mocker.patch("agentic.agent.agent.Agent.run", side_effect=follow_up)
    last = _stream(
        client, auth_headers, test_agent["id"], citations_enabled=True, session_id=session_id
    )

    assert seen["history"] == ["B [2]. Plain [3].", "Seed [1]."]
    assert seen["lookup"] == "[5] Plain answer text."
    [complete] = _events(last, "complete")
    assert complete["content"] == "Seed [1]. B [2]. Plain [3]. Stray ."
    assert [(c["key"], c["call_id"]) for c in complete["citations"]] == [
        ("1", None),
        ("2", "call_s"),
        ("3", "call_l"),
    ]
    assert complete["citations"][0]["text_excerpt"] == "Seed 1."
    assert complete["citations"][1]["title"] == "Item B"


def test_a_run_with_a_context_override_numbers_from_one(
    client, mock_auth, test_agent, fake_mcp, auth_headers, mocker
):
    _add_mcp_server(client, auth_headers, test_agent["id"], MAPPING)
    seen = {}

    def draft(messages, *, context=None, tools=None, **kwargs):
        _tool_call(context, "mcp__docs__lookup", "call_l", {})
        tools["mcp__docs__lookup"].execute({}, context)
        return _make_fake_agent_output(content="Plain [1].")

    mocker.patch("agentic.agent.agent.Agent.run", side_effect=draft)
    session_id = _events(
        _stream(client, auth_headers, test_agent["id"], citations_enabled=True), "start"
    )[0]["session_id"]

    def overridden(messages, *, context=None, tools=None, **kwargs):
        seen["history"] = _assistant_texts(messages)
        _tool_call(context, "mcp__docs__lookup", "call_l2", {})
        seen["lookup"] = tools["mcp__docs__lookup"].execute({}, context)
        return _make_fake_agent_output(content="Again [1].")

    mocker.patch("agentic.agent.agent.Agent.run", side_effect=overridden)
    _stream(
        client,
        auth_headers,
        test_agent["id"],
        citations_enabled=True,
        session_id=session_id,
        context_override="[1] The caller's own labelled context.",
    )

    assert seen["history"] == ["Plain."]
    assert seen["lookup"] == "[1] Plain answer text."


def test_a_knowledge_base_prefetch_on_a_continuing_session_numbers_from_one(
    client, kb_agent, fake_retrieval, auth_headers, mocker
):
    seen = {}

    def draft(messages, *, context=None, tools=None, **kwargs):
        _tool_call(context, "knowledge_search", "call_a", {"query": "alpha"})
        tools["knowledge_search"].execute({"query": "alpha"}, context)
        return _make_fake_agent_output(content="Alpha [1].")

    mocker.patch("agentic.agent.agent.Agent.run", side_effect=draft)
    session_id = _events(
        _stream(client, auth_headers, kb_agent["agent_id"], citations_enabled=True), "start"
    )[0]["session_id"]

    def prefetch(db_session, query, knowledge_base_configs, **kwargs):
        handler_id = str(uuid.uuid5(_NS, "handler-prefetch"))
        db_session.execute(
            text(
                'INSERT INTO "ai".context_handlers (id, query, knowledge_base_configs) '
                "VALUES (:id, :q, '[]') ON CONFLICT (id) DO NOTHING"
            ),
            {"id": handler_id, "q": query},
        )
        item = {"id": _chunk_id("seed", 1), "text": "Seed fact.", "meta": {}}
        return handler_id, {
            "formatted_context": "[1] Seed fact.",
            "retrieved_context": [item],
            "errors": [],
        }

    mocker.patch("agentic_project_service.routes.agents.create_and_execute", side_effect=prefetch)

    def second(messages, *, context=None, tools=None, **kwargs):
        seen["history"] = _assistant_texts(messages)
        return _make_fake_agent_output(content="Seed [1].")

    mocker.patch("agentic.agent.agent.Agent.run", side_effect=second)
    resp = _stream(
        client,
        auth_headers,
        kb_agent["agent_id"],
        citations_enabled=True,
        session_id=session_id,
        knowledge_bases=[{"id": kb_agent["kb_id"]}],
    )

    assert seen["history"] == ["Alpha."]
    [complete] = _events(resp, "complete")
    [seed] = complete["citations"]
    assert (seed["key"], seed["text_excerpt"]) == ("1", "Seed fact.")


def test_a_cited_page_keeps_its_key_in_the_next_run(
    client, page_kb_agent, fake_page_search, auth_headers, mocker
):
    """The draft cited page 4 as [2]. Re-shown in the revision it keeps [2],
    unannounced, and is stored again only because the revision cites it; page
    3, shown but never cited, comes back under a new key."""
    seen = {}
    # A stored unit keeps its source only if the source exists.
    db.session.execute(
        text(
            'INSERT INTO "ai".sources (id, name, file_type, storage_path, extraction_status) '
            "VALUES (:id, 'contract.pdf', 'application/pdf', 'sources/contract.pdf', 'extracted') "
            "ON CONFLICT (id) DO NOTHING"
        ),
        {"id": _PAGE_SOURCE},
    )
    db.session.commit()

    def draft(messages, *, context=None, tools=None, **kwargs):
        _tool_call(context, "knowledge_search", "call_p", {"query": "price"})
        tools["knowledge_search"].execute({"query": "price"}, context)
        return _make_fake_agent_output(content="The price is fixed [2].")

    mocker.patch("agentic.agent.agent.Agent.run", side_effect=draft)
    session_id = _events(
        _stream(client, auth_headers, page_kb_agent["agent_id"], citations_enabled=True), "start"
    )[0]["session_id"]

    def revision(messages, *, context=None, tools=None, **kwargs):
        _tool_call(context, "knowledge_search", "call_q", {"query": "price again"})
        seen["search"] = tools["knowledge_search"].execute({"query": "price again"}, context)
        return _make_fake_agent_output(content="Still fixed [2].")

    mocker.patch("agentic.agent.agent.Agent.run", side_effect=revision)
    resp = _stream(
        client,
        auth_headers,
        page_kb_agent["agent_id"],
        citations_enabled=True,
        session_id=session_id,
    )

    assert "[3] contract.pdf, PDF page 3" in seen["search"]
    assert "[2] contract.pdf, PDF page 4" in seen["search"]
    assert [(e["key"], e["page"]) for e in _events(resp, "citation_registered")] == [(3, 3)]
    [complete] = _events(resp, "complete")
    assert [(c["key"], c["meta"]["page"]) for c in complete["citations"]] == [("2", 4)]
    run_id = _events(resp, "start")[0]["run_id"]
    assert [(key, cited) for key, cited, _, _ in _rows(run_id)] == [(2, True), (3, False)]
