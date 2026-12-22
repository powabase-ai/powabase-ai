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


# ----------------------------------------------------------------------------
# More of the run: strategies, knowledge bases, disconnects, status codes,
# the migration.


@pytest.mark.parametrize("strategy", ["sequential", "parallel"])
def test_sequential_and_parallel_orchestrations_carry_the_callers_key(
    client, app, mock_auth, auth_headers, project_key, monkeypatch, strategy
):
    agent_ids = [_create_agent(app, "Alpha"), _create_agent(app, "Beta")]
    orch_id = _create_orchestration(app, strategy, agent_ids)
    model = _Model()
    monkeypatch.setattr(litellm, "completion", model)
    marker = f"orch-{strategy}-{uuid.uuid4()}"

    resp = client.post(
        f"/api/orchestrations/{orch_id}/run/stream",
        json={"message": marker, "provider_keys": {"openai": RUN_KEY}},
        headers=auth_headers,
        buffered=True,
    )

    assert resp.status_code == 200
    # Both agents, and for parallel the merging agent, which has no key of its own.
    assert len(model.keys) == (3 if strategy == "parallel" else 2)
    assert set(model.keys) == {RUN_KEY}
    assert RUN_KEY not in resp.get_data(as_text=True)
    assert RUN_KEY not in _everything_the_run_stored(app)


class _EmbeddingWire:
    """Answers litellm's embedding requests (at httpx) and records their key."""

    def __init__(self, status=200):
        self.keys: list[str | None] = []
        self.status = status

    def __enter__(self):
        from unittest.mock import patch

        import httpx

        def send(client, request, *args, **kwargs):
            if request.method == "GET":
                return httpx.Response(200, json={"data": []}, request=request)
            auth = request.headers.get("authorization", "")
            self.keys.append(auth[7:] if auth.lower().startswith("bearer ") else None)
            if self.status != 200:
                return httpx.Response(
                    self.status,
                    json={"error": {"message": f"Incorrect API key provided: {auth[7:]}"}},
                    request=request,
                )
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [{"object": "embedding", "index": 0, "embedding": [0.01] * 1536}],
                    "model": "text-embedding-3-small",
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                },
                request=request,
            )

        self._patch = patch.object(httpx.Client, "send", send)
        self._patch.start()
        return self

    def __exit__(self, *exc):
        self._patch.stop()


@pytest.fixture
def kb_with_a_chunk(app, test_knowledge_base, test_source):
    """A knowledge base with one chunk, so a search reaches the query embedding."""
    with app.app_context():
        db.session.execute(
            text(
                'INSERT INTO "ai".chunks (knowledge_base_id, source_id, text, chunk_index) '
                "VALUES (:kb, :src, 'the refund policy is 30 days', 0)"
            ),
            {"kb": test_knowledge_base["id"], "src": test_source["id"]},
        )
        db.session.commit()
    return test_knowledge_base


class TestRunWithAKnowledgeBase:
    def test_the_query_embedding_carries_the_callers_key(
        self,
        client,
        app,
        mock_auth,
        auth_headers,
        project_key,
        monkeypatch,
        plain_agent_id,
        kb_with_a_chunk,
    ):
        model = _Model()
        monkeypatch.setattr(litellm, "completion", model)
        marker = f"kb-{uuid.uuid4()}"
        with _EmbeddingWire() as embeddings:
            resp = _stream_agent(
                client,
                plain_agent_id,
                auth_headers,
                {
                    "message": marker,
                    "knowledge_bases": [{"id": kb_with_a_chunk["id"]}],
                    "provider_keys": {"openai": RUN_KEY},
                },
            )
        assert resp.status_code == 200
        assert embeddings.keys and set(embeddings.keys) == {RUN_KEY}
        assert set(model.keys) == {RUN_KEY}
        assert _agent_run_row(app, marker).status == "completed"
        assert RUN_KEY not in _everything_the_run_stored(app)

    def test_a_rejected_key_on_retrieval_fails_the_run(
        self,
        client,
        app,
        mock_auth,
        auth_headers,
        project_key,
        monkeypatch,
        plain_agent_id,
        kb_with_a_chunk,
    ):
        model = _Model()
        monkeypatch.setattr(litellm, "completion", model)
        marker = f"kb-rejected-{uuid.uuid4()}"
        with _EmbeddingWire(status=401) as embeddings:
            resp = _stream_agent(
                client,
                plain_agent_id,
                auth_headers,
                {
                    "message": marker,
                    "knowledge_bases": [{"id": kb_with_a_chunk["id"]}],
                    "provider_keys": {"openai": RUN_KEY},
                },
            )
        assert resp.status_code == 200
        assert embeddings.keys and set(embeddings.keys) == {RUN_KEY}
        # The agent did not answer without its documents.
        assert model.keys == []
        row = _agent_run_row(app, marker)
        assert row.status == "failed"
        assert RUN_KEY not in (row.error or "")
        assert RUN_KEY not in resp.get_data(as_text=True)
        assert RUN_KEY not in _everything_the_run_stored(app)


def _delta(content):
    from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

    return ModelResponseStream(choices=[StreamingChoices(delta=Delta(content=content))])


def _wait_for_status(app, marker, statuses, timeout=15.0):
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        row = _agent_run_row(app, marker)
        if row is not None and row.status in statuses:
            return row
        time.sleep(0.1)
    return _agent_run_row(app, marker)


class TestClientDisconnect:
    def _disconnect_mid_stream(self, client, agent_id, auth_headers, marker):
        """Read until the model's first content arrives, then go away."""
        resp = client.post(
            f"/api/agents/{agent_id}/run/stream",
            json={"message": marker, "provider_keys": {"openai": RUN_KEY}},
            headers=auth_headers,
            buffered=False,
        )
        assert resp.status_code == 200
        for chunk in resp.response:
            if b"first " in chunk:
                break
        resp.close()  # the client went away

    def test_the_run_finishes_on_the_callers_key_after_a_disconnect(
        self,
        client,
        app,
        mock_auth,
        auth_headers,
        project_key,
        recording_billing,
        monkeypatch,
        plain_agent_id,
    ):
        import threading

        release = threading.Event()

        def slow(kwargs):
            def chunks():
                yield _delta("first ")
                release.wait(5)
                yield from stream(["the answer is 42."])

            return chunks()

        model = _Model(respond=slow)
        monkeypatch.setattr(litellm, "completion", model)
        marker = f"disconnect-{uuid.uuid4()}"

        self._disconnect_mid_stream(client, plain_agent_id, auth_headers, marker)
        release.set()
        row = _wait_for_status(app, marker, {"completed", "failed"})

        assert row is not None and row.status == "completed", row
        with app.app_context():
            content = db.session.execute(
                text('SELECT content FROM "ai".agent_runs WHERE run_id = :r'), {"r": row.run_id}
            ).scalar()
        assert content == "first the answer is 42."
        assert set(model.keys) == {RUN_KEY}
        assert row.caller_key_providers == ["openai"]
        [charge] = [c for c in recording_billing.charges if c["action"] == "agent_run"]
        assert charge["metadata"]["caller_key_providers"] == ["openai"]

    def test_an_error_after_a_disconnect_is_stored_redacted(
        self, client, app, mock_auth, auth_headers, project_key, monkeypatch, plain_agent_id
    ):
        import threading

        release = threading.Event()

        def breaks(kwargs):
            key = kwargs.get("api_key")

            def chunks():
                yield _delta("first ")
                release.wait(5)
                raise RuntimeError(f"upstream refused {key}")

            return chunks()

        monkeypatch.setattr(litellm, "completion", _Model(respond=breaks))
        marker = f"disconnect-error-{uuid.uuid4()}"

        self._disconnect_mid_stream(client, plain_agent_id, auth_headers, marker)
        release.set()
        row = _wait_for_status(app, marker, {"completed", "failed"})

        assert row is not None and row.status == "failed", row
        assert "upstream refused [REDACTED]" in (row.error or "")
        assert RUN_KEY not in (row.error or "")
        assert RUN_KEY not in _everything_the_run_stored(app)


class TestStatusCodes:
    def test_an_orchestration_refuses_an_end_users_keys(
        self, client, app, mock_user_auth, auth_headers
    ):
        orch_id = _create_orchestration(app, "supervisor", [_create_agent(app, "Alpha")])
        resp = client.post(
            f"/api/orchestrations/{orch_id}/run/stream",
            json={"message": "hi", "provider_keys": {"openai": RUN_KEY}},
            headers=auth_headers,
        )
        assert resp.status_code == 403
        assert resp.get_json() == {
            "error": "provider_keys may only be set with the project's service role key",
            "code": "provider_keys_forbidden",
        }

    @pytest.mark.parametrize("route", ["agent_stream", "agent_run", "orchestration"])
    def test_a_billing_adapter_that_cannot_meter_caller_keys_answers_501(
        self, client, app, mock_auth, auth_headers, react_agent_id, route
    ):
        from agentic_project_service.services import billing_port

        class Charging:
            def charge(self, **_):
                return billing_port.ChargeOutcome(charged=True)

            def check_balance(self, **_):
                return None

        billing_port.set_billing_adapter(Charging())
        if route == "orchestration":
            orch_id = _create_orchestration(app, "supervisor", [_create_agent(app, "Alpha")])
            path = f"/api/orchestrations/{orch_id}/run/stream"
        else:
            path = f"/api/agents/{react_agent_id}/run" + (
                "/stream" if route == "agent_stream" else ""
            )
        marker = f"unsupported-{uuid.uuid4()}"
        resp = client.post(
            path,
            json={"message": marker, "provider_keys": {"openai": RUN_KEY}},
            headers=auth_headers,
        )
        assert resp.status_code == 501
        assert resp.get_json()["code"] == "provider_keys_unsupported"
        assert _agent_run_row(app, marker) is None

    @pytest.mark.parametrize("suffix", ["/execute", "/execute/stream"])
    def test_workflow_routes_refuse_keys(self, client, mock_auth, auth_headers, suffix):
        resp = client.post(
            f"/api/workflows/{uuid.uuid4()}{suffix}",
            json={"variables": {}, "provider_keys": {"openai": RUN_KEY}},
            headers=auth_headers,
        )
        assert resp.status_code == 400
        assert resp.get_json()["code"] == "provider_keys_not_supported_here"

    def test_the_webhook_route_refuses_keys_and_stores_nothing(self, client, app):
        resp = client.post(
            f"/api/webhooks/{uuid.uuid4()}",
            json={"provider_keys": {"openai": RUN_KEY}},
        )
        assert resp.status_code == 400
        assert resp.get_json()["code"] == "provider_keys_not_supported_here"
        assert RUN_KEY not in _rows_text(app, "workflow_executions", "true", {})


def test_migration_0037_downgrades_and_upgrades(app):
    from alembic.migration import MigrationContext
    from alembic.operations import Operations

    from tests.support.citation_schema import load_migration

    migration = load_migration("0037")

    def columns(conn):
        return {
            (r[0], r[1])
            for r in conn.execute(
                text(
                    "SELECT table_name, data_type FROM information_schema.columns "
                    "WHERE table_schema = 'ai' AND column_name = 'caller_key_providers'"
                )
            )
        }

    with app.app_context(), db.engine.begin() as conn:
        with Operations.context(MigrationContext.configure(conn)):
            migration.downgrade()
        assert columns(conn) == set()
        with Operations.context(MigrationContext.configure(conn)):
            migration.upgrade()
            migration.upgrade()  # idempotent
        assert columns(conn) == {("agent_runs", "jsonb"), ("orchestration_runs", "jsonb")}


def test_a_react_run_with_a_slow_reader_keeps_the_callers_key_for_its_second_call(
    client, app, mock_auth, auth_headers, project_key, monkeypatch, react_agent_id
):
    """The second model call starts only after the client has read the first
    chunk, read one chunk at a time (not buffered): it still carries the
    caller's key, and the reading thread holds no keys between chunks."""
    import threading

    from agentic.llm.provider_keys import current_provider_keys

    first_read = threading.Event()
    calls: list[str | None] = []

    def completion(**kwargs):
        calls.append(kwargs.get("api_key"))
        if len(calls) == 1:
            return stream(["Looking it up. "], tool_call=("web_search", {"query": "refunds"}))
        first_read.wait(10)
        return stream(["The answer is 42."])

    monkeypatch.setattr(litellm, "completion", completion)
    marker = f"slow-reader-{uuid.uuid4()}"
    resp = client.post(
        f"/api/agents/{react_agent_id}/run/stream",
        json={"message": marker, "provider_keys": {"openai": RUN_KEY}},
        headers=auth_headers,
        buffered=False,
    )
    assert resp.status_code == 200
    body, between = [], []
    for chunk in resp.response:
        body.append(chunk if isinstance(chunk, bytes) else chunk.encode())
        between.append(current_provider_keys())
        if b"Looking it up" in body[-1]:
            first_read.set()
    resp.close()

    assert first_read.is_set()
    assert len(calls) == 2 and set(calls) == {RUN_KEY}
    assert all(k is None for k in between)
    assert RUN_KEY not in b"".join(body).decode()
    row = _agent_run_row(app, marker)
    assert row.status == "completed", row
