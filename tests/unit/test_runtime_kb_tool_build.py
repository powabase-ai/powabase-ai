"""build_kb_tools_for_agent with per-request runtime KB configs."""

from unittest.mock import MagicMock

import pytest

from agentic_project_service.services import tool_registry
from agentic_project_service.services.context_handler import RUNTIME_CONTEXT_MODE_KEY


def _fake_kb(kb_id, name, retrieval_config=None, description=None):
    kb = MagicMock()
    kb.id = kb_id
    kb.name = name
    kb.retrieval_config = retrieval_config or {}
    kb.description = description
    return kb


def _fake_assignment(kb_id, config=None):
    a = MagicMock()
    a.knowledge_base_id = kb_id
    a.config = config or {}
    return a


class _Query:
    def __init__(self, rows):
        self._rows = rows

    def filter_by(self, **_):
        return self

    def filter(self, *_):
        return self

    def all(self):
        return self._rows


@pytest.fixture
def env(monkeypatch):
    """Patch DB models, settings, and the search handler; return a mutable env."""
    state = {"assignments": [], "kbs": []}

    class FakeAssignmentModel:
        query = None

    class FakeKBModel:
        query = None
        id = MagicMock()  # KnowledgeBase.id.in_(...) must not explode

    def install():
        FakeAssignmentModel.query = _Query(state["assignments"])
        FakeKBModel.query = _Query(state["kbs"])

    state["install"] = install
    monkeypatch.setattr(tool_registry, "AgentKnowledgeBase", FakeAssignmentModel)
    monkeypatch.setattr(tool_registry, "KnowledgeBase", FakeKBModel)
    monkeypatch.setattr(tool_registry, "_make_search_handler", lambda db: lambda **kw: "ctx")
    monkeypatch.setattr(
        tool_registry,
        "get_setting",
        lambda key: {"KB_DEFAULT_TOP_K": 10, "KB_DEFAULT_MAX_CONTEXT_TOKENS": 16000}[key],
    )
    return state


def test_runtime_only_builds_tool_without_assignments(env):
    env["kbs"] = [_fake_kb("kb-r", "Contracts")]
    env["install"]()
    tools = tool_registry.build_kb_tools_for_agent(
        "agent-1", MagicMock(), runtime_kb_configs=[{"id": "kb-r", "top_k": 4}]
    )
    tool = tools["knowledge_search"]
    assert len(tool.knowledge_base_configs) == 1
    cfg = tool.knowledge_base_configs[0]
    assert cfg["id"] == "kb-r" and cfg["top_k"] == 4 and cfg["runtime"] is True
    assert tool.include_kb_filter is False  # single KB → no name filter


def test_runtime_merges_with_attached(env):
    env["assignments"] = [_fake_assignment("kb-a", {"top_k": 7})]
    env["kbs"] = [_fake_kb("kb-a", "Docs"), _fake_kb("kb-r", "Contracts")]
    env["install"]()
    tools = tool_registry.build_kb_tools_for_agent(
        "agent-1", MagicMock(), runtime_kb_configs=[{"id": "kb-r"}]
    )
    tool = tools["knowledge_search"]
    ids = {c["id"] for c in tool.knowledge_base_configs}
    assert ids == {"kb-a", "kb-r"}
    assert tool.include_kb_filter is True  # two KBs → name filter appears
    attached = next(c for c in tool.knowledge_base_configs if c["id"] == "kb-a")
    assert "runtime" not in attached


def test_runtime_entry_overrides_attached_config_for_same_kb(env):
    env["assignments"] = [_fake_assignment("kb-a", {"top_k": 7})]
    env["kbs"] = [_fake_kb("kb-a", "Docs")]
    env["install"]()
    tools = tool_registry.build_kb_tools_for_agent(
        "agent-1",
        MagicMock(),
        runtime_kb_configs=[{"id": "kb-a", "top_k": 2, "source_ids": ["s9"]}],
    )
    cfg = tools["knowledge_search"].knowledge_base_configs[0]
    assert cfg["top_k"] == 2 and cfg["source_ids"] == ["s9"] and cfg["runtime"] is True
    assert len(tools["knowledge_search"].knowledge_base_configs) == 1


def test_runtime_resolution_falls_back_to_kb_retrieval_config(env):
    env["kbs"] = [_fake_kb("kb-r", "Contracts", retrieval_config={"top_k": 5, "method": "hybrid"})]
    env["install"]()
    tools = tool_registry.build_kb_tools_for_agent(
        "agent-1", MagicMock(), runtime_kb_configs=[{"id": "kb-r"}]
    )
    cfg = tools["knowledge_search"].knowledge_base_configs[0]
    assert cfg["top_k"] == 5 and cfg["retrieval_method"] == "hybrid"


def test_no_assignments_and_no_runtime_returns_empty(env):
    env["install"]()
    assert tool_registry.build_kb_tools_for_agent("agent-1", MagicMock()) == {}


def test_runtime_kb_missing_at_build_time_logs_warning_and_is_dropped(env, caplog):
    """TOCTOU: the KB was deleted between the route's validation query and
    tool-build time. The defensive ``if not kb: continue`` skip must not be
    silent — it must log which KB id was dropped from knowledge_search."""
    import logging

    env["kbs"] = []  # kb-ghost no longer exists by build time
    env["install"]()
    with caplog.at_level(logging.WARNING, logger=tool_registry.__name__):
        tools = tool_registry.build_kb_tools_for_agent(
            "agent-1", MagicMock(), runtime_kb_configs=[{"id": "kb-ghost"}]
        )
    assert tools == {}
    assert any("kb-ghost" in record.getMessage() for record in caplog.records)


def test_load_all_tools_threads_runtime_configs(monkeypatch):
    seen = {}

    def fake_build(agent_id, db_session, runtime_kb_configs=None):
        seen["runtime"] = runtime_kb_configs
        return {}

    monkeypatch.setattr(tool_registry, "build_kb_tools_for_agent", fake_build)
    monkeypatch.setattr(tool_registry, "build_mcp_tools_for_agent", lambda *a, **k: {})
    monkeypatch.setattr(tool_registry, "_get_flask_app", lambda: None)

    class _EmptyQuery:
        def filter_by(self, **_):
            return self

        def all(self):
            return []

    class FakeAgentTool:
        query = _EmptyQuery()

    monkeypatch.setattr(tool_registry, "AgentTool", FakeAgentTool)
    tool_registry.load_all_tools_for_agent(
        "agent-1", None, runtime_kb_configs=[{"id": "kb-r"}], caller=None
    )
    assert seen["runtime"] == [{"id": "kb-r"}]


def test_runtime_context_mode_reaches_the_tool_config_for_one_or_many_kbs(env):
    env["assignments"] = [_fake_assignment("kb-a")]
    env["kbs"] = [_fake_kb("kb-a", "Docs"), _fake_kb("kb-r", "Contracts")]
    env["install"]()
    entry = {"id": "kb-r", "context_mode": "text"}

    multi = tool_registry.build_kb_tools_for_agent(
        "agent-1", MagicMock(), runtime_kb_configs=[entry]
    )["knowledge_search"]
    by_id = {c["id"]: c for c in multi.knowledge_base_configs}
    assert by_id["kb-r"][RUNTIME_CONTEXT_MODE_KEY] == "text"
    assert RUNTIME_CONTEXT_MODE_KEY not in by_id["kb-a"]  # attached KBs are untouched

    env["assignments"] = []
    env["install"]()
    single = tool_registry.build_kb_tools_for_agent(
        "agent-1", MagicMock(), runtime_kb_configs=[entry]
    )["knowledge_search"]
    assert single.knowledge_base_configs[0][RUNTIME_CONTEXT_MODE_KEY] == "text"


def test_runtime_entry_without_context_mode_sets_none(env):
    env["kbs"] = [_fake_kb("kb-r", "Contracts", retrieval_config={"context_mode": "image"})]
    env["install"]()
    tool = tool_registry.build_kb_tools_for_agent(
        "agent-1", MagicMock(), runtime_kb_configs=[{"id": "kb-r"}]
    )["knowledge_search"]
    assert RUNTIME_CONTEXT_MODE_KEY not in tool.knowledge_base_configs[0]


def test_same_kb_attached_and_at_runtime_keeps_the_runtime_context_mode(env):
    """The runtime entry replaces the attachment, and its context_mode survives."""
    env["assignments"] = [_fake_assignment("kb-a", {"top_k": 7})]
    env["kbs"] = [_fake_kb("kb-a", "Docs", retrieval_config={"context_mode": "image"})]
    env["install"]()
    tool = tool_registry.build_kb_tools_for_agent(
        "agent-1", MagicMock(), runtime_kb_configs=[{"id": "kb-a", "context_mode": "text"}]
    )["knowledge_search"]
    assert len(tool.knowledge_base_configs) == 1
    cfg = tool.knowledge_base_configs[0]
    assert cfg[RUNTIME_CONTEXT_MODE_KEY] == "text"
    assert cfg["runtime"] is True
