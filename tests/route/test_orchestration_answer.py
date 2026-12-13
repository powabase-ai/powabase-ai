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

A run that ends without an answer (it failed, or the supervisor's final step
wrote nothing) keeps the last text the supervisor itself wrote instead of
storing and sending nothing. The sequential and parallel strategies run their
own real engines here too.
"""

import uuid

import pytest
from sqlalchemy import text

from agentic_project_service.db import db
from tests.route._scripted_llm import offered_tools, stream, system_prompt
from tests.route.test_orchestration_streaming import (
    _create_agent,
    _create_orchestration,
    _parse_sse_events,
)

SUPERVISOR_PROSE = "Let me ask the specialist. "
DELEGATE_TEXT = "The specialist's figure is 42."
FINAL_ANSWER = "The answer is 42."


def _scripted_model(final=None, delegate=None, first=None, seen=None):
    """A fake litellm.completion: the supervisor is the call offered the
    delegate tool; any other call is the delegated agent's. ``first``,
    ``delegate`` and ``final`` replace the supervisor's first step, the
    delegate's answer and the supervisor's second step; a callable is called
    for its stream (or to raise). ``seen`` collects the messages of every
    supervisor call."""
    supervisor_calls = {"n": 0}

    def play(part, default):
        part = default if part is None else part
        return part() if callable(part) else part

    def completion(**kwargs):
        if "delegate_to_Alpha" in offered_tools(kwargs):
            supervisor_calls["n"] += 1
            if seen is not None:
                seen.append(list(kwargs.get("messages") or []))
            if supervisor_calls["n"] == 1:
                return play(
                    first,
                    lambda: stream(
                        [SUPERVISOR_PROSE],
                        tool_call=("delegate_to_Alpha", {"task": "What is the figure?"}),
                    ),
                )
            return play(final, lambda: stream(["The answer ", "is 42."]))
        return play(delegate, lambda: stream(["The specialist's ", "figure is 42."]))

    return completion


def _named_agent(app, name):
    """An agent whose system prompt names it, so a scripted model can tell
    which agent a call belongs to."""
    agent_id = _create_agent(app, name)
    with app.app_context():
        db.session.execute(
            text('UPDATE "ai".agents SET system_prompt = :p WHERE id = :id'),
            {"p": f"You are {name}.", "id": agent_id},
        )
        db.session.commit()
    return agent_id


@pytest.fixture
def alpha(app):
    agent_id = _create_agent(app, "Alpha")
    return {"agent_id": agent_id, "orch_id": _create_orchestration(app, "supervisor", [agent_id])}


def _run(client, app, orch_id, auth_headers, monkeypatch, completion=None, session_id=None):
    """One streamed run: its SSE events and the stored run's (content, status)."""
    import litellm

    monkeypatch.setattr(
        "agentic_project_service.routes.orchestrations.check_model_available",
        lambda model: None,
    )
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "true")
    monkeypatch.setattr(litellm, "completion", completion or _scripted_model())
    marker = f"answer-{uuid.uuid4()}"
    body = {"message": marker}
    if session_id:
        body["session_id"] = session_id

    resp = client.post(
        f"/api/orchestrations/{orch_id}/run/stream",
        json=body,
        headers=auth_headers,
        buffered=True,
    )
    assert resp.status_code == 200
    events = _parse_sse_events(resp.get_data())
    with app.app_context():
        stored = db.session.execute(
            text(
                'SELECT content, status FROM "ai".orchestration_runs '
                "WHERE input_messages::text LIKE :q"
            ),
            {"q": f"%{marker}%"},
        ).one()
    return events, stored


def _answer(events, stored):
    """The three places a run's answer is read from, and the run's status."""
    complete = [e for e in events if e.get("event") == "complete"]
    assert len(complete) == 1, [e.get("event") for e in events]
    chunks = [e["content"] for e in events if e.get("event") == "chunk"]
    return {
        "complete.content": complete[0]["content"],
        "terminal chunk": chunks[-1] if chunks else None,
        "stored content": stored[0],
        "status": (complete[0]["status"], stored[1]),
    }


def _everywhere(content, status="completed"):
    return {
        "complete.content": content,
        "terminal chunk": content,
        "stored content": content,
        "status": (status, status),
    }


class TestOrchestrationAnswer:
    def test_answer_is_the_supervisors_final_answer(
        self, client, app, mock_auth, auth_headers, alpha, monkeypatch
    ):
        events, stored = _run(client, app, alpha["orch_id"], auth_headers, monkeypatch)

        observed = _answer(events, stored)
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
            if where != "status"
        }
        assert observed == _everywhere(FINAL_ANSWER), f"observed={observed!r} leaked={leaks!r}"

    def test_a_later_turn_replays_only_the_final_answer(
        self, client, app, mock_auth, auth_headers, alpha, monkeypatch
    ):
        """The stored answer is what the next turn's history holds: the prior
        turn's final answer, with no sub-agent text and no narration."""
        events, _ = _run(client, app, alpha["orch_id"], auth_headers, monkeypatch)
        session_id = next(e for e in events if e.get("event") == "start")["session_id"]

        seen: list[list[dict]] = []
        events, stored = _run(
            client,
            app,
            alpha["orch_id"],
            auth_headers,
            monkeypatch,
            completion=_scripted_model(seen=seen),
            session_id=session_id,
        )

        assert _answer(events, stored) == _everywhere(FINAL_ANSWER)
        replayed = [
            m["content"] for m in seen[0] if m.get("role") == "assistant" and m.get("content")
        ]
        assert replayed == [FINAL_ANSWER]
        everything = str(seen[0])
        assert SUPERVISOR_PROSE.strip() not in everything
        assert DELEGATE_TEXT not in everything


class TestRunWithoutAnAnswer:
    """A run that ends with no output content keeps the supervisor's own last
    text; it never falls back to a sub-agent's text, and never to "" while
    the supervisor wrote something."""

    def test_a_supervisor_that_fails_after_a_delegation_keeps_its_partial_answer(
        self, client, app, mock_auth, auth_headers, alpha, monkeypatch
    ):
        events, stored = _run(
            client,
            app,
            alpha["orch_id"],
            auth_headers,
            monkeypatch,
            completion=_scripted_model(final=lambda: stream(["The answer "], breaks=True)),
        )

        assert _answer(events, stored) == _everywhere("The answer ", status="failed")
        complete = next(e for e in events if e.get("event") == "complete")
        assert "stream broke" in complete["error"]

    def test_an_empty_final_step_keeps_the_supervisors_last_text(
        self, client, app, mock_auth, auth_headers, alpha, monkeypatch
    ):
        events, stored = _run(
            client,
            app,
            alpha["orch_id"],
            auth_headers,
            monkeypatch,
            completion=_scripted_model(final=lambda: stream([])),
        )

        assert _answer(events, stored) == _everywhere(SUPERVISOR_PROSE)

    def test_a_sub_agents_partial_text_is_never_the_answer(
        self, client, app, mock_auth, auth_headers, alpha, monkeypatch
    ):
        """The delegate's stream breaks, then the supervisor's next call
        fails outright: the supervisor wrote nothing, so there is no answer,
        though the delegate's partial text was streamed and preserved."""

        def model_down():
            raise RuntimeError("the model is down")

        events, stored = _run(
            client,
            app,
            alpha["orch_id"],
            auth_headers,
            monkeypatch,
            completion=_scripted_model(
                first=lambda: stream(
                    [], tool_call=("delegate_to_Alpha", {"task": "What is the figure?"})
                ),
                delegate=lambda: stream(["The specialist's "], breaks=True),
                final=model_down,
            ),
        )

        partials = [e["content"] for e in events if e.get("event") == "chunk"]
        assert "The specialist's " in partials, partials
        assert _answer(events, stored) == _everywhere("", status="failed")


class TestOtherStrategies:
    """The sequential and parallel strategies, with their real engines: the
    answer is the engine's output content (the last agent's answer, or the
    merged answer), not every agent's streamed text."""

    @staticmethod
    def _by_prompt(scripts):
        def completion(**kwargs):
            prompt = system_prompt(kwargs)
            for needle, script in scripts.items():
                if needle in prompt:
                    return script()
            raise AssertionError(f"unexpected model call: {prompt!r}")

        return completion

    def test_sequential_answer_is_the_last_agents(
        self, client, app, mock_auth, auth_headers, monkeypatch
    ):
        orch_id = _create_orchestration(
            app, "sequential", [_named_agent(app, "Alpha"), _named_agent(app, "Beta")]
        )
        events, stored = _run(
            client,
            app,
            orch_id,
            auth_headers,
            monkeypatch,
            completion=self._by_prompt(
                {
                    "You are Alpha.": lambda: stream(["Draft: ", "about 40."]),
                    "You are Beta.": lambda: stream(["Final: ", "42."]),
                }
            ),
        )

        assert _answer(events, stored) == _everywhere("Final: 42.")

    def test_sequential_failure_keeps_the_broken_steps_partial_text(
        self, client, app, mock_auth, auth_headers, monkeypatch
    ):
        orch_id = _create_orchestration(
            app, "sequential", [_named_agent(app, "Alpha"), _named_agent(app, "Beta")]
        )
        events, stored = _run(
            client,
            app,
            orch_id,
            auth_headers,
            monkeypatch,
            completion=self._by_prompt(
                {
                    "You are Alpha.": lambda: stream(["Draft: ", "about 40."]),
                    "You are Beta.": lambda: stream(["Final: "], breaks=True),
                }
            ),
        )

        assert _answer(events, stored) == _everywhere("Final: ", status="failed")

    def test_parallel_answer_is_the_merged_answer(
        self, client, app, mock_auth, auth_headers, monkeypatch
    ):
        orch_id = _create_orchestration(
            app, "parallel", [_named_agent(app, "Alpha"), _named_agent(app, "Beta")]
        )
        events, stored = _run(
            client,
            app,
            orch_id,
            auth_headers,
            monkeypatch,
            completion=self._by_prompt(
                {
                    "You are Alpha.": lambda: stream(["Alpha says ", "40."]),
                    "You are Beta.": lambda: stream(["Beta says ", "44."]),
                    "You combine multiple analysis results": lambda: stream(
                        ["Merged: ", "between 40 and 44."]
                    ),
                }
            ),
        )

        assert _answer(events, stored) == _everywhere("Merged: between 40 and 44.")


class TestStreamAttribution:
    def test_each_delta_names_the_agent_that_wrote_it(
        self, client, app, mock_auth, auth_headers, alpha, monkeypatch
    ):
        events, _ = _run(client, app, alpha["orch_id"], auth_headers, monkeypatch)

        run_id = next(e for e in events if e.get("event") == "start")["run_id"]
        started = next(e for e in events if e.get("event") == "delegation_started")
        assert (started["agent"], started["child_agent_id"]) == ("Alpha", alpha["agent_id"])
        # The supervisor emitted it: stamped as depth 0, with no agent of its own.
        assert started["depth"] == 0 and "agent_id" not in started
        deltas = [e for e in events if e.get("event") == "content_delta"]
        supervisor = [d for d in deltas if d["depth"] == 0]
        delegate = [d for d in deltas if d["depth"] == 1]
        assert len(supervisor) + len(delegate) == len(deltas)

        assert {d["execution_id"] for d in supervisor} == {run_id}
        assert all("agent_name" not in d and "agent_id" not in d for d in supervisor)
        assert "".join(d["delta"] for d in supervisor if d["step"] == 1) == SUPERVISOR_PROSE
        assert "".join(d["delta"] for d in supervisor if d["step"] == 2) == FINAL_ANSWER

        assert {(d["execution_id"], d["agent_name"], d["agent_id"]) for d in delegate} == {
            (started["child_execution_id"], "Alpha", alpha["agent_id"])
        }
        assert "".join(d["delta"] for d in delegate) == DELEGATE_TEXT
