"""What an orchestration run returns and stores as its answer.

The real engine runs: the supervisor agent, its delegate tool and the
delegated agent are agentic's own classes. Only the model is scripted, at
``litellm.completion``, as streams:

* the supervisor's first step writes prose and then calls the delegate;
* the delegate streams its own answer;
* the supervisor's second step writes the final answer.

The answer of the run is the supervisor's final answer. The delegate's text
is a tool result the supervisor read, and the prose before the delegation is
narration of a step that ended in a tool call; neither is the answer.
"""

import uuid

import pytest
from sqlalchemy import text

from agentic_project_service.db import db
from tests.route._scripted_llm import offered_tools, stream
from tests.route.test_orchestration_streaming import (
    _create_agent,
    _create_orchestration,
    _parse_sse_events,
)

SUPERVISOR_PROSE = "Let me ask the specialist. "
DELEGATE_TEXT = "The specialist's figure is 42."
FINAL_ANSWER = "The answer is 42."


def _scripted_model():
    """A fake litellm.completion: the supervisor is the call offered the
    delegate tool; any other call is the delegated agent's."""
    supervisor_calls = {"n": 0}

    def completion(**kwargs):
        if "delegate_to_Alpha" in offered_tools(kwargs):
            supervisor_calls["n"] += 1
            if supervisor_calls["n"] == 1:
                return stream(
                    [SUPERVISOR_PROSE],
                    tool_call=("delegate_to_Alpha", {"task": "What is the figure?"}),
                )
            return stream(["The answer ", "is 42."])
        return stream(["The specialist's ", "figure is 42."])

    return completion


@pytest.fixture
def alpha(app):
    agent_id = _create_agent(app, "Alpha")
    return {"agent_id": agent_id, "orch_id": _create_orchestration(app, "supervisor", [agent_id])}


def _run(client, app, orch_id, auth_headers, monkeypatch):
    import litellm

    monkeypatch.setattr(
        "agentic_project_service.routes.orchestrations.check_model_available",
        lambda model: None,
    )
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "true")
    monkeypatch.setattr(litellm, "completion", _scripted_model())
    marker = f"answer-{uuid.uuid4()}"

    resp = client.post(
        f"/api/orchestrations/{orch_id}/run/stream",
        json={"message": marker},
        headers=auth_headers,
        buffered=True,
    )
    assert resp.status_code == 200
    events = _parse_sse_events(resp.get_data())
    with app.app_context():
        stored = db.session.execute(
            text(
                'SELECT content FROM "ai".orchestration_runs WHERE input_messages::text LIKE :q'
            ),
            {"q": f"%{marker}%"},
        ).scalar_one()
    return events, stored


class TestOrchestrationAnswer:
    def test_answer_is_the_supervisors_final_answer(
        self, client, app, mock_auth, auth_headers, alpha, monkeypatch
    ):
        events, stored = _run(client, app, alpha["orch_id"], auth_headers, monkeypatch)

        complete = [e for e in events if e.get("event") == "complete"]
        assert len(complete) == 1, [e.get("event") for e in events]
        assert complete[0]["status"] == "completed", complete[0]
        chunks = [e["content"] for e in events if e.get("event") == "chunk"]
        observed = {
            "complete.content": complete[0]["content"],
            "terminal chunk": chunks[-1] if chunks else None,
            "stored content": stored,
        }
        leaks = {
            where: [
                name
                for name, part in (
                    ("supervisor prose before the delegation", SUPERVISOR_PROSE),
                    ("the delegate's streamed text", DELEGATE_TEXT),
                )
                if part.strip() in (value or "")
            ]
            for where, value in observed.items()
        }
        assert observed == {
            "complete.content": FINAL_ANSWER,
            "terminal chunk": FINAL_ANSWER,
            "stored content": FINAL_ANSWER,
        }, f"observed={observed!r} leaked={leaks!r}"
