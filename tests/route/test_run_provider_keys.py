"""Agent and orchestration runs on a caller's provider keys, end to end.

The real routes and the real agentic engine run against Postgres; only the
model is scripted, at ``litellm.completion``. The project has its own OpenAI
key stored and the platform has one in the env, so a call that fell back to
either would show it. Checked:

* every model call of the run carries the caller's key (the agent, the
  supervisor and its sub-agent);
* a rejected caller key fails the run and is never retried with another key;
* no row the run writes holds the key, and its error and the stream are
  redacted;
* the run rows record which providers were on the caller's keys, and the
  billing adapter and every charge are told the same.

The keys are obviously fake.
"""

import json
import uuid

import litellm
import pytest
from cryptography.fernet import Fernet
from sqlalchemy import text

from agentic_project_service.db import db
from agentic_project_service.models.tenant import AIProviderKey
from agentic_project_service.services.encryption import encrypt_api_key
from tests.route._scripted_llm import offered_tools, stream
from tests.route.test_agent_streaming import _create_agent_no_tools, _create_agent_with_tool
from tests.route.test_orchestration_streaming import (
    _create_agent,
    _create_orchestration,
    _parse_sse_events,
)

RUN_KEY = "sk-test-run-key-0000000000000000"
PROJECT_KEY = "sk-test-project-key-1111111111111"
ENV_KEY = "sk-test-env-key-22222222222222222"
OTHER_RUN_KEY = "sk-test-run-key-anthropic-000000"


@pytest.fixture
def project_key(app, monkeypatch):
    """The project's own OpenAI key, stored the way the settings route stores
    it, and the platform's OpenAI key in the env."""
    monkeypatch.setenv("API_KEY_ENCRYPTION_KEY", Fernet.generate_key().decode())
    monkeypatch.setenv("OPENAI_API_KEY", ENV_KEY)
    monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "true")
    with app.app_context():
        db.session.add(
            AIProviderKey(
                provider="openai", api_key_encrypted=encrypt_api_key(PROJECT_KEY), is_valid=True
            )
        )
        db.session.commit()


class _Model:
    """A scripted litellm.completion recording the key of every call."""

    def __init__(self, respond=None):
        self.keys: list[str | None] = []
        self.billing_providers: list[frozenset] = []
        self._respond = respond

    def __call__(self, **kwargs):
        from tests.support.billing import RecordingBillingAdapter

        self.keys.append(kwargs.get("api_key"))
        self.billing_providers.append(RecordingBillingAdapter.active_caller_key_providers())
        if self._respond is not None:
            return self._respond(kwargs)
        return stream(["The answer ", "is 42."])


def _rows_text(app, table: str, where: str, params: dict) -> str:
    with app.app_context():
        rows = db.session.execute(
            text(f'SELECT row_to_json(t)::text FROM "ai".{table} t WHERE {where}'), params
        ).fetchall()
    return "\n".join(r[0] for r in rows)


def _agent_run_row(app, marker: str):
    with app.app_context():
        return db.session.execute(
            text(
                'SELECT run_id, status, error, caller_key_providers, events::text FROM "ai".agent_runs '
                "WHERE input_messages::text LIKE :q"
            ),
            {"q": f"%{marker}%"},
        ).fetchone()


def _everything_the_run_stored(app) -> str:
    """Every row of every table a run writes, as text."""
    parts = []
    for table in (
        "agent_runs",
        "agent_sessions",
        "tool_call_events",
        "orchestration_runs",
        "orchestration_sessions",
        "context_handlers",
    ):
        with app.app_context():
            exists = db.session.execute(
                text(
                    "SELECT 1 FROM information_schema.tables "
                    "WHERE table_schema = 'ai' AND table_name = :t"
                ),
                {"t": table},
            ).first()
        if exists:
            parts.append(_rows_text(app, table, "true", {}))
    return "\n".join(parts)


def _stream_agent(client, agent_id, auth_headers, body):
    return client.post(
        f"/api/agents/{agent_id}/run/stream", json=body, headers=auth_headers, buffered=True
    )


@pytest.fixture
def react_agent_id(app):
    return _create_agent_with_tool(app, "KeyReAct")


@pytest.fixture
def plain_agent_id(app):
    return _create_agent_no_tools(app, "KeyPlain")


class TestAgentRunUsesTheCallersKey:
    @pytest.mark.parametrize("agent", ["react_agent_id", "plain_agent_id"])
    def test_every_model_call_carries_the_callers_key(
        self,
        request,
        client,
        app,
        mock_auth,
        auth_headers,
        project_key,
        recording_billing,
        monkeypatch,
        agent,
    ):
        agent_id = request.getfixturevalue(agent)
        model = _Model()
        monkeypatch.setattr(litellm, "completion", model)
        marker = f"run-key-{uuid.uuid4()}"

        resp = _stream_agent(
            client,
            agent_id,
            auth_headers,
            {"message": marker, "provider_keys": {"openai": RUN_KEY}},
        )

        assert resp.status_code == 200
        body = resp.get_data(as_text=True)
        assert RUN_KEY not in body
        assert model.keys and set(model.keys) == {RUN_KEY}
        # The billing adapter knew, during every call, that openai is on the
        # caller's key.
        assert set(model.billing_providers) == {frozenset({"openai"})}
        row = _agent_run_row(app, marker)
        assert row.status == "completed"
        assert row.caller_key_providers == ["openai"]
        assert RUN_KEY not in _everything_the_run_stored(app)
        [charge] = [c for c in recording_billing.charges if c["action"] == "agent_run"]
        assert charge["metadata"]["caller_key_providers"] == ["openai"]
        assert RUN_KEY not in json.dumps(recording_billing.charges, default=str)

        got = client.get(f"/api/agents/runs/{row.run_id}", headers=auth_headers).get_json()
        assert got["caller_key_providers"] == ["openai"]

    def test_without_keys_the_project_key_is_used_and_nothing_is_recorded(
        self, client, app, mock_auth, auth_headers, project_key, monkeypatch, react_agent_id
    ):
        model = _Model()
        monkeypatch.setattr(litellm, "completion", model)
        marker = f"no-run-key-{uuid.uuid4()}"

        resp = _stream_agent(client, react_agent_id, auth_headers, {"message": marker})

        assert resp.status_code == 200
        assert set(model.keys) == {PROJECT_KEY}
        assert _agent_run_row(app, marker).caller_key_providers is None

    def test_a_provider_the_caller_did_not_name_keeps_the_project_key(
        self, client, app, mock_auth, auth_headers, project_key, monkeypatch, react_agent_id
    ):
        model = _Model()
        monkeypatch.setattr(litellm, "completion", model)
        marker = f"other-provider-{uuid.uuid4()}"

        resp = _stream_agent(
            client,
            react_agent_id,
            auth_headers,
            {"message": marker, "provider_keys": {"anthropic": OTHER_RUN_KEY}},
        )

        assert resp.status_code == 200
        assert set(model.keys) == {PROJECT_KEY}
        assert _agent_run_row(app, marker).caller_key_providers == ["anthropic"]

    def test_the_non_streaming_run_uses_the_callers_key(
        self, client, app, mock_auth, auth_headers, project_key, monkeypatch, plain_agent_id
    ):
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
        from litellm.types.utils import Choices, Message, ModelResponse, Usage

        model = _Model(
            respond=lambda kwargs: ModelResponse(
                choices=[Choices(message=Message(content="42"), finish_reason="stop")],
                usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            )
        )
        monkeypatch.setattr(litellm, "completion", model)
        marker = f"non-stream-{uuid.uuid4()}"

        resp = client.post(
            f"/api/agents/{plain_agent_id}/run",
            json={"message": marker, "provider_keys": {"openai": RUN_KEY}},
            headers=auth_headers,
        )

        assert resp.status_code == 200, resp.get_data(as_text=True)
        assert resp.get_json()["status"] == "completed", resp.get_json()
        assert set(model.keys) == {RUN_KEY}
        assert _agent_run_row(app, marker).caller_key_providers == ["openai"]
        assert RUN_KEY not in resp.get_data(as_text=True)
        assert RUN_KEY not in _everything_the_run_stored(app)


class TestNoFallback:
    @pytest.mark.parametrize("agent", ["react_agent_id", "plain_agent_id"])
    def test_a_rejected_caller_key_fails_the_run_and_is_never_replaced(
        self, request, client, app, mock_auth, auth_headers, project_key, monkeypatch, agent, caplog
    ):
        agent_id = request.getfixturevalue(agent)

        def reject(kwargs):
            raise litellm.AuthenticationError(
                message=f"Incorrect API key provided: {kwargs.get('api_key')}",
                llm_provider="openai",
                model="gpt-4o-mini",
            )

        model = _Model(respond=reject)
        monkeypatch.setattr(litellm, "completion", model)
        marker = f"rejected-{uuid.uuid4()}"

        resp = _stream_agent(
            client,
            agent_id,
            auth_headers,
            {"message": marker, "provider_keys": {"openai": RUN_KEY}},
        )

        assert resp.status_code == 200
        body = resp.get_data(as_text=True)
        # Only the caller's key was ever tried: not the project's, not the env's.
        assert model.keys and set(model.keys) == {RUN_KEY}
        row = _agent_run_row(app, marker)
        assert row.status == "failed"
        assert row.error and RUN_KEY not in row.error
        assert "[REDACTED]" in row.error
        assert RUN_KEY not in body
        events = _parse_sse_events(resp.get_data())
        assert any(e.get("event") == "error" or e.get("status") == "failed" for e in events)
        assert RUN_KEY not in _everything_the_run_stored(app)
        # The provider's error is logged on the way, redacted.
        assert "Incorrect API key provided: [REDACTED]" in caplog.text
        assert RUN_KEY not in caplog.text


class TestRequestValidation:
    def test_an_end_user_may_not_send_keys(
        self, client, app, mock_user_auth, auth_headers, react_agent_id
    ):
        resp = _stream_agent(
            client,
            react_agent_id,
            auth_headers,
            {"message": "hi", "provider_keys": {"openai": RUN_KEY}},
        )
        assert resp.status_code == 403
        assert resp.get_json()["code"] == "provider_keys_forbidden"

    def test_a_malformed_map_is_refused_before_the_run(
        self, client, app, mock_auth, auth_headers, react_agent_id
    ):
        marker = f"malformed-{uuid.uuid4()}"
        resp = _stream_agent(
            client,
            react_agent_id,
            auth_headers,
            {"message": marker, "provider_keys": {"openai": "short"}},
        )
        assert resp.status_code == 400
        assert resp.get_json()["code"] == "invalid_provider_keys"
        assert _agent_run_row(app, marker) is None


class TestOrchestrationRunUsesTheCallersKey:
    def test_the_supervisor_and_its_sub_agent_carry_the_callers_key(
        self, client, app, mock_auth, auth_headers, project_key, recording_billing, monkeypatch
    ):
        agent_id = _create_agent(app, "Alpha")
        orch_id = _create_orchestration(app, "supervisor", [agent_id])
        calls = {"supervisor": [], "delegate": []}

        def completion(**kwargs):
            role = "supervisor" if "delegate_to_Alpha" in offered_tools(kwargs) else "delegate"
            calls[role].append(kwargs.get("api_key"))
            if role == "supervisor" and len(calls["supervisor"]) == 1:
                return stream(["Asking. "], tool_call=("delegate_to_Alpha", {"task": "figure?"}))
            return stream(["The answer is 42."])

        monkeypatch.setattr(litellm, "completion", completion)
        marker = f"orch-run-key-{uuid.uuid4()}"

        resp = client.post(
            f"/api/orchestrations/{orch_id}/run/stream",
            json={"message": marker, "provider_keys": {"openai": RUN_KEY}},
            headers=auth_headers,
            buffered=True,
        )

        assert resp.status_code == 200
        assert RUN_KEY not in resp.get_data(as_text=True)
        assert calls["supervisor"] and set(calls["supervisor"]) == {RUN_KEY}
        assert calls["delegate"] and set(calls["delegate"]) == {RUN_KEY}
        with app.app_context():
            orch_row = db.session.execute(
                text(
                    'SELECT id, run_id, status, caller_key_providers FROM "ai".orchestration_runs '
                    "WHERE input_messages::text LIKE :q"
                ),
                {"q": f"%{marker}%"},
            ).fetchone()
            children = db.session.execute(
                text(
                    'SELECT caller_key_providers FROM "ai".agent_runs '
                    "WHERE parent_orchestration_run_id = :id"
                ),
                {"id": orch_row.id},
            ).fetchall()
        assert orch_row.status == "completed"
        assert orch_row.caller_key_providers == ["openai"]
        assert children and all(c.caller_key_providers == ["openai"] for c in children)
        assert RUN_KEY not in _everything_the_run_stored(app)
        [charge] = [c for c in recording_billing.charges if c["action"] == "orchestration_run"]
        assert charge["metadata"]["caller_key_providers"] == ["openai"]

        got = client.get(
            f"/api/orchestrations/runs/{orch_row.run_id}", headers=auth_headers
        ).get_json()
        assert got["caller_key_providers"] == ["openai"]
