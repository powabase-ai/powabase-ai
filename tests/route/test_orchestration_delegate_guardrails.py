"""A sub-agent keeps its guardrails when an orchestration runs it.

Run alone, an agent applies the input rules of its tools and its hooks
(routes/agents.py). An orchestration that runs the same agent must apply them
too, or a tool call the agent refuses alone goes through when a supervisor
delegates to it.

The real engine runs with a scripted model, as in test_orchestration_answer.
Alpha, the delegated agent, has one tool, ``lookup``, which records every call
that reaches it.
"""

import json
import uuid
from dataclasses import dataclass, field

import pytest
from agentic.agent.tools import ToolDefinition
from sqlalchemy import text

from agentic_project_service.db import db
from agentic_project_service.services.orchestration import build_orchestration
from agentic_project_service.services.tool_caller import ToolCaller
from tests.route._scripted_llm import offered_tools, stream
from tests.route.test_orchestration_answer import (
    DELEGATE_TEXT,
    FINAL_ANSWER,
    SUPERVISOR_PROSE,
    _answer,
    _everywhere,
    _run,
    _scripted_model,
)
from tests.route.test_orchestration_streaming import _create_agent, _create_orchestration

DENY_SECRETS = {"condition": "query CONTAINS secret", "action": "deny", "message": "No secrets."}
ALWAYS_BLOCK = {"condition": "text NOT CONTAINS never-there", "message": "Withheld."}


@dataclass
class _Lookup(ToolDefinition):
    calls: list = field(default_factory=list)

    def execute(self, arguments, context):
        self.calls.append(arguments)
        return "The figure is 42."


@pytest.fixture
def lookup(monkeypatch):
    """Alpha's one tool. The loader is replaced so the tool needs no table of
    its own; the rules and hooks under test are read from the real tables."""
    tool = _Lookup(
        name="lookup",
        description="Look a figure up.",
        input_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    )
    monkeypatch.setattr(
        "agentic_project_service.services.orchestration.load_all_tools_for_agent",
        lambda *args, **kwargs: {"lookup": tool},
    )
    return tool


@pytest.fixture
def alpha(app):
    agent_id = _create_agent(app, "Alpha")
    return {"agent_id": agent_id, "orch_id": _create_orchestration(app, "supervisor", [agent_id])}


def _tool_rules(app, agent_id, rules):
    with app.app_context():
        db.session.execute(
            text(
                """
                INSERT INTO "ai".agent_tools (id, agent_id, tool_type, tool_name, config_override)
                VALUES (:id, :agent, 'builtin', 'lookup', CAST(:c AS jsonb))
                """
            ),
            {"id": str(uuid.uuid4()), "agent": agent_id, "c": json.dumps({"rules": rules})},
        )
        db.session.commit()


def _hook(app, agent_id, event, hook_type, config, matcher=None, enabled=True):
    with app.app_context():
        db.session.execute(
            text(
                """
                INSERT INTO "ai".hooks (id, agent_id, event, type, config, matcher, enabled)
                VALUES (:id, :agent, :event, :type, CAST(:c AS jsonb), :matcher, :enabled)
                """
            ),
            {
                "id": str(uuid.uuid4()),
                "agent": agent_id,
                "event": event,
                "type": hook_type,
                "c": json.dumps(config),
                "matcher": matcher,
                "enabled": enabled,
            },
        )
        db.session.commit()


def _alpha_looks_up(query, shown):
    """The supervisor delegates once and then answers. Alpha calls ``lookup``
    once and then answers; ``shown`` collects the tool results its model was
    given."""
    calls = {"supervisor": 0, "alpha": 0}

    def completion(**kwargs):
        if "delegate_to_Alpha" in offered_tools(kwargs):
            calls["supervisor"] += 1
            if calls["supervisor"] == 1:
                return stream([], tool_call=("delegate_to_Alpha", {"task": "Find the figure."}))
            return stream([FINAL_ANSWER])
        calls["alpha"] += 1
        if calls["alpha"] == 1:
            return stream([], tool_call=("lookup", {"query": query}))
        shown.extend(
            str(m.get("content")) for m in kwargs.get("messages") or [] if m.get("role") == "tool"
        )
        return stream([DELEGATE_TEXT])

    return completion


class TestToolRules:
    def test_a_tool_rule_refuses_the_sub_agents_call(
        self, client, app, mock_auth, auth_headers, alpha, lookup, monkeypatch
    ):
        _tool_rules(app, alpha["agent_id"], [DENY_SECRETS])
        shown: list[str] = []

        events, stored = _run(
            client,
            app,
            alpha["orch_id"],
            auth_headers,
            monkeypatch,
            completion=_alpha_looks_up("the secret plans", shown),
        )

        assert lookup.calls == []
        assert len(shown) == 1 and "Blocked by rule — No secrets." in shown[0], shown
        assert _answer(events, stored) == _everywhere(FINAL_ANSWER)

    def test_a_call_the_rule_allows_still_runs(
        self, client, app, mock_auth, auth_headers, alpha, lookup, monkeypatch
    ):
        _tool_rules(app, alpha["agent_id"], [DENY_SECRETS])
        shown: list[str] = []

        _run(
            client,
            app,
            alpha["orch_id"],
            auth_headers,
            monkeypatch,
            completion=_alpha_looks_up("the public figure", shown),
        )

        assert lookup.calls == [{"query": "the public figure"}]
        assert shown == ["The figure is 42."]


class TestHooks:
    def test_a_rule_hook_refuses_the_sub_agents_call(
        self, client, app, mock_auth, auth_headers, alpha, lookup, monkeypatch
    ):
        _hook(app, alpha["agent_id"], "PreToolUse", "rule", DENY_SECRETS, matcher="lookup")
        shown: list[str] = []

        events, stored = _run(
            client,
            app,
            alpha["orch_id"],
            auth_headers,
            monkeypatch,
            completion=_alpha_looks_up("the secret plans", shown),
        )

        assert lookup.calls == []
        assert len(shown) == 1 and "Blocked by hook — No secrets." in shown[0], shown
        [result] = [e for e in events if e.get("event") == "hook_result"]
        assert (result["hook_event"], result["blocked"]) == ("PreToolUse", True)
        # The event says whose hook it was.
        assert (result["agent_name"], result["agent_id"]) == ("Alpha", alpha["agent_id"])
        assert _answer(events, stored) == _everywhere(FINAL_ANSWER)

    def test_a_disabled_hook_is_not_applied(
        self, client, app, mock_auth, auth_headers, alpha, lookup, monkeypatch
    ):
        _hook(
            app,
            alpha["agent_id"],
            "PreToolUse",
            "rule",
            DENY_SECRETS,
            matcher="lookup",
            enabled=False,
        )

        _run(
            client,
            app,
            alpha["orch_id"],
            auth_headers,
            monkeypatch,
            completion=_alpha_looks_up("the secret plans", []),
        )

        assert lookup.calls == [{"query": "the secret plans"}]

    def test_an_approval_hook_is_left_out(
        self, client, app, mock_auth, auth_headers, alpha, lookup, monkeypatch
    ):
        """Nobody can approve a tool call inside an orchestration run (there
        is no approve endpoint for it), so the hook would hold the call until
        its wait timed out. It is left out, as it is for an orchestration's
        own hooks: the call runs, and nothing asks for an approval."""
        _hook(app, alpha["agent_id"], "PreToolUse", "approval", {}, matcher="lookup")

        events, stored = _run(
            client,
            app,
            alpha["orch_id"],
            auth_headers,
            monkeypatch,
            completion=_alpha_looks_up("the public figure", []),
        )

        assert lookup.calls == [{"query": "the public figure"}]
        assert not [e for e in events if e.get("event") == "approval_requested"]
        assert _answer(events, stored) == _everywhere(FINAL_ANSWER)

    def test_a_sub_agents_preresponse_hook_edits_what_the_supervisor_reads(
        self, client, app, mock_auth, auth_headers, alpha, lookup, monkeypatch
    ):
        _hook(app, alpha["agent_id"], "PreResponse", "rule", ALWAYS_BLOCK)
        seen: list[list[dict]] = []

        events, stored = _run(
            client,
            app,
            alpha["orch_id"],
            auth_headers,
            monkeypatch,
            completion=_scripted_model(seen=seen),
        )

        read = [str(m.get("content")) for m in seen[-1] if m.get("role") == "tool"]
        assert len(read) == 1 and "[Response blocked: Withheld.]" in read[0], read
        assert DELEGATE_TEXT not in read[0]
        assert _answer(events, stored) == _everywhere(FINAL_ANSWER)

    def test_a_sub_agents_preresponse_hook_does_not_remove_the_supervisors_text(
        self, client, app, mock_auth, auth_headers, alpha, lookup, monkeypatch
    ):
        """The hook blocked Alpha's answer, not the run's. When the
        supervisor's final step then writes nothing, the run still keeps the
        supervisor's own last text."""
        _hook(app, alpha["agent_id"], "PreResponse", "rule", ALWAYS_BLOCK)

        events, stored = _run(
            client,
            app,
            alpha["orch_id"],
            auth_headers,
            monkeypatch,
            completion=_scripted_model(final=lambda: stream([])),
        )

        assert [e["blocked"] for e in events if e.get("event") == "hook_result"] == [True]
        assert _answer(events, stored) == _everywhere(SUPERVISOR_PROSE)


class TestEveryStrategy:
    @pytest.mark.parametrize("strategy", ["supervisor", "sequential", "parallel"])
    def test_the_rules_and_hooks_are_passed_to_the_agents_run(self, app, lookup, strategy):
        agent_id = _create_agent(app, "Alpha")
        orch_id = _create_orchestration(app, strategy, [agent_id])
        _tool_rules(app, agent_id, [DENY_SECRETS])
        _hook(app, agent_id, "PreToolUse", "rule", DENY_SECRETS, matcher="lookup")
        _hook(app, agent_id, "PreToolUse", "approval", {}, matcher="lookup")

        with app.app_context():
            _, orchestration = build_orchestration(orch_id, caller=ToolCaller.service())
        [entity] = orchestration.entities

        assert entity.run_options["tool_rules"] == {"lookup": [DENY_SECRETS]}
        assert [(h.event, h.type) for h in entity.run_options["hooks"]] == [("PreToolUse", "rule")]

    def test_an_agent_without_guardrails_gets_no_run_options(self, app, lookup):
        agent_id = _create_agent(app, "Alpha")
        orch_id = _create_orchestration(app, "supervisor", [agent_id])

        with app.app_context():
            _, orchestration = build_orchestration(orch_id, caller=ToolCaller.service())
        [entity] = orchestration.entities

        assert entity.run_options == {}
