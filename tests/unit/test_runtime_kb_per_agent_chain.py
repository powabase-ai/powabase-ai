"""One knowledge base, several agents, each with its own source filter: the
whole chain from the request body to each agent's search config.

``validate_runtime_knowledge_bases`` -> ``_runtime_kbs_for_agent`` ->
``build_kb_tools_for_agent``, with a database fake that answers each query
for the knowledge base it names, so a source is accepted only for the entry
whose knowledge base indexes it.
"""

from unittest.mock import MagicMock

import pytest

from agentic_project_service.routes._runtime_kb import validate_runtime_knowledge_bases
from agentic_project_service.services import tool_registry
from agentic_project_service.services.orchestration import _runtime_kbs_for_agent

KB = "33333333-3333-4333-8333-333333333333"
OTHER_KB = "44444444-4444-4444-8444-444444444444"
ALPHA = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
BETA = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
GAMMA = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
SRC_A = "11111111-1111-4111-8111-111111111111"
SRC_B = "22222222-2222-4222-8222-222222222222"
SRC_C = "55555555-5555-4555-8555-555555555555"


class _Db:
    """Answers the validator's two queries from ``indexed``: which knowledge
    bases exist, and which of the asked sources are indexed into the asked
    knowledge base."""

    def __init__(self, indexed: dict[str, set[str]]):
        self._indexed = indexed

    def execute(self, statement, params):
        sql = str(statement)
        if "indexed_sources" in sql:
            in_kb = self._indexed.get(params["kb_id"], set())
            return [(s,) for s in params["ids"] if s in in_kb]
        if "knowledge_bases" in sql:
            return [(kb,) for kb in params["ids"] if kb in self._indexed]
        raise AssertionError(f"unexpected query: {sql}")


def _validate(entries, indexed):
    return validate_runtime_knowledge_bases(
        {"runtime_knowledge_bases": entries},
        _Db(indexed),
        allowed_agent_ids={ALPHA, BETA, GAMMA},
    )


class _Query:
    def __init__(self, rows_for):
        self._rows_for = rows_for
        self._agent_id = None

    def filter_by(self, agent_id=None, **_):
        query = _Query(self._rows_for)
        query._agent_id = agent_id
        return query

    def filter(self, *_):
        return self

    def all(self):
        return self._rows_for(self._agent_id)


@pytest.fixture
def attached(monkeypatch):
    """Agent id -> knowledge base ids attached to it, read by the tool builder."""
    attachments: dict[str, list[str]] = {}

    def assignments(agent_id):
        rows = []
        for kb_id in attachments.get(agent_id, []):
            row = MagicMock()
            row.knowledge_base_id = kb_id
            row.config = {}
            rows.append(row)
        return rows

    def knowledge_bases(_agent_id):
        rows = []
        for kb_id, name in ((KB, "Reports"), (OTHER_KB, "Manuals")):
            row = MagicMock()
            row.id = kb_id
            row.name = name
            row.retrieval_config = {}
            row.description = None
            rows.append(row)
        return rows

    class FakeAssignmentModel:
        query = _Query(assignments)

    class FakeKBModel:
        query = _Query(knowledge_bases)
        id = MagicMock()  # KnowledgeBase.id.in_(...) is only passed to filter()

    monkeypatch.setattr(tool_registry, "AgentKnowledgeBase", FakeAssignmentModel)
    monkeypatch.setattr(tool_registry, "KnowledgeBase", FakeKBModel)
    monkeypatch.setattr(tool_registry, "_make_search_handler", lambda db: lambda **kw: "ctx")
    monkeypatch.setattr(
        tool_registry,
        "get_setting",
        lambda key: {"KB_DEFAULT_TOP_K": 10, "KB_DEFAULT_MAX_CONTEXT_TOKENS": 16000}[key],
    )
    return attachments


def _search_configs(agent_id, configs):
    """The knowledge base configs of the agent's ``knowledge_search`` tool."""
    tools = tool_registry.build_kb_tools_for_agent(
        agent_id, MagicMock(), runtime_kb_configs=_runtime_kbs_for_agent(configs, agent_id)
    )
    return {c["id"]: c for c in tools["knowledge_search"].knowledge_base_configs}


def test_each_agents_search_config_carries_its_own_source_filter(attached):
    configs, err = _validate(
        [
            {"id": KB, "agent_ids": [ALPHA], "source_ids": [SRC_A, SRC_B]},
            {"id": KB, "agent_ids": [BETA], "source_ids": [SRC_C]},
        ],
        {KB: {SRC_A, SRC_B, SRC_C}},
    )
    assert err is None

    alpha = _search_configs(ALPHA, configs)
    beta = _search_configs(BETA, configs)

    assert list(alpha) == [KB] and list(beta) == [KB]
    assert alpha[KB]["source_ids"] == [SRC_A, SRC_B]
    assert beta[KB]["source_ids"] == [SRC_C]
    assert "agent_ids" not in alpha[KB] and "agent_ids" not in beta[KB]


def test_an_attached_agent_no_entry_names_searches_the_whole_knowledge_base(attached):
    """Runtime entries add or override, they never restrict: gamma has the
    knowledge base attached and is named by no entry, so its search is not
    filtered, while alpha's and beta's are."""
    attached[GAMMA] = [KB]
    attached[ALPHA] = [KB]
    configs, err = _validate(
        [
            {"id": KB, "agent_ids": [ALPHA], "source_ids": [SRC_A, SRC_B]},
            {"id": KB, "agent_ids": [BETA], "source_ids": [SRC_C]},
        ],
        {KB: {SRC_A, SRC_B, SRC_C}},
    )
    assert err is None

    assert _runtime_kbs_for_agent(configs, GAMMA) is None
    gamma = _search_configs(GAMMA, configs)
    assert list(gamma) == [KB]
    assert "source_ids" not in gamma[KB]
    assert "runtime" not in gamma[KB]
    # Alpha also has it attached: its entry replaces the attachment's config.
    assert _search_configs(ALPHA, configs)[KB]["source_ids"] == [SRC_A, SRC_B]


def test_a_repeated_entrys_sources_are_checked_against_its_own_knowledge_base():
    """A source indexed somewhere else in the project is refused for the
    entry that names it, whichever of the repeated entries that is."""
    indexed = {KB: {SRC_A}, OTHER_KB: {SRC_C}}
    for entries in (
        [
            {"id": KB, "agent_ids": [ALPHA], "source_ids": [SRC_A]},
            {"id": KB, "agent_ids": [BETA], "source_ids": [SRC_C]},
        ],
        [
            {"id": KB, "agent_ids": [ALPHA], "source_ids": [SRC_C]},
            {"id": KB, "agent_ids": [BETA], "source_ids": [SRC_A]},
        ],
    ):
        configs, err = _validate(entries, indexed)
        assert configs == []
        assert err == f"source id(s) not in knowledge base {KB}: {SRC_C}"


def test_entries_for_different_knowledge_bases_are_each_checked_against_their_own():
    indexed = {KB: {SRC_A}, OTHER_KB: {SRC_C}}

    configs, err = _validate(
        [
            {"id": KB, "agent_ids": [ALPHA], "source_ids": [SRC_A]},
            {"id": OTHER_KB, "agent_ids": [ALPHA], "source_ids": [SRC_C]},
        ],
        indexed,
    )
    assert err is None and len(configs) == 2

    _, err = _validate(
        [
            {"id": KB, "agent_ids": [ALPHA], "source_ids": [SRC_A]},
            {"id": OTHER_KB, "agent_ids": [ALPHA], "source_ids": [SRC_A]},
        ],
        indexed,
    )
    assert err == f"source id(s) not in knowledge base {OTHER_KB}: {SRC_A}"
