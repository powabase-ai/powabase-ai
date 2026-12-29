"""Tool entities: tools the supervisor of an orchestration calls itself."""

import json
import socket
import uuid
from urllib.parse import urlsplit

import pytest
import responses
from sqlalchemy import text

from agentic_project_service.db import db
from agentic_project_service.services.orchestration import build_orchestration
from agentic_project_service.services.tool_caller import ToolCaller
from tests.route._scripted_llm import offered_tools, stream
from tests.route.test_orchestration_streaming import (
    _create_agent,
    _create_orchestration,
    _parse_sse_events,
)

ENDPOINT = "https://tools.example.test/orders/lookup"


@pytest.fixture(autouse=True)
def _llm_ready(monkeypatch):
    monkeypatch.setattr(
        "agentic_project_service.routes.orchestrations.check_model_available",
        lambda model: None,
    )
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "true")


def _endpoint_resolves_publicly(monkeypatch):
    """The test endpoint does not resolve, and a custom tool's request is
    checked against the addresses its host resolves to (the URL check is not
    under test here). Resolve it to a public address; ``responses`` answers the
    request, so nothing connects to it."""
    real_getaddrinfo = socket.getaddrinfo

    def getaddrinfo(host, port, *args, **kwargs):
        if host == urlsplit(ENDPOINT).hostname:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.215.14", port))]
        return real_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


def _create_tool(app, name="lookup_order"):
    tool_id = str(uuid.uuid4())
    with app.app_context():
        db.session.execute(
            text(
                """
                INSERT INTO "ai".tools (id, name, description, type, input_schema, config)
                VALUES (:id, :name, 'Look up an order by its number.', 'custom',
                        CAST(:schema AS jsonb), CAST(:config AS jsonb))
                """
            ),
            {
                "id": tool_id,
                "name": name,
                "schema": json.dumps(
                    {
                        "type": "object",
                        "properties": {"order": {"type": "string"}},
                        "required": ["order"],
                    }
                ),
                "config": json.dumps(
                    {"endpoint": ENDPOINT, "method": "POST", "headers": {"X-Key": "k1"}}
                ),
            },
        )
        db.session.commit()
    return tool_id


def _add(client, auth_headers, orch_id, entity_type, ref_id, **extra):
    return client.post(
        f"/api/orchestrations/{orch_id}/entities",
        json={"entity_type": entity_type, "entity_ref_id": ref_id, "position": 9, **extra},
        headers=auth_headers,
    )


def _insert_tool_entity(app, orch_id, tool_id, position=5):
    """A tool entity row written past the route's checks, as an older row or
    a direct insert is."""
    with app.app_context():
        db.session.execute(
            text(
                """
                INSERT INTO "ai".orchestration_entities
                    (id, orchestration_id, entity_type, entity_ref_id, position, config)
                VALUES (:id, :orch, 'tool', :tool, :pos, '{}')
                """
            ),
            {"id": str(uuid.uuid4()), "orch": orch_id, "tool": tool_id, "pos": position},
        )
        db.session.commit()


def _built_tools(app, orch_id):
    """The tool entities of the orchestration as built for a run."""
    with app.app_context():
        _, orchestration = build_orchestration(orch_id, caller=ToolCaller.service())
    return [e.tool for e in orchestration.entities if e.entity_type == "tool"]


class TestAddingToolEntities:
    def test_a_supervisor_takes_a_tool(self, client, app, mock_auth, auth_headers):
        orch_id = _create_orchestration(app, "supervisor", [_create_agent(app, "Alpha")])
        tool_id = _create_tool(app)

        resp = _add(client, auth_headers, orch_id, "tool", tool_id)

        assert resp.status_code == 201
        orch = client.get(f"/api/orchestrations/{orch_id}", headers=auth_headers).get_json()
        assert ("tool", tool_id) in {(e["entity_type"], e["entity_ref_id"]) for e in orch["entities"]}

    @pytest.mark.parametrize("strategy", ["sequential", "parallel"])
    def test_other_strategies_refuse_tools(self, client, app, mock_auth, auth_headers, strategy):
        orch_id = _create_orchestration(app, strategy, [_create_agent(app, "Alpha")])

        resp = _add(client, auth_headers, orch_id, "tool", _create_tool(app))

        assert resp.status_code == 400
        assert resp.get_json() == {
            "error": "tool entities are only supported for supervisor-strategy orchestrations"
        }

    @pytest.mark.parametrize("ref", ["not-a-uuid", "00000000-0000-4000-8000-000000000000"])
    def test_the_tool_must_exist(self, client, app, mock_auth, auth_headers, ref):
        orch_id = _create_orchestration(app, "supervisor", [_create_agent(app, "Alpha")])

        resp = _add(client, auth_headers, orch_id, "tool", ref)

        assert resp.status_code == 400
        assert resp.get_json() == {"error": "entity_ref_id must be the id of a tool"}

    def test_a_tool_cannot_take_a_delegation_name(self, client, app, mock_auth, auth_headers):
        orch_id = _create_orchestration(app, "supervisor", [_create_agent(app, "Alpha")])

        resp = _add(client, auth_headers, orch_id, "tool", _create_tool(app, "delegate_to_Alpha"))

        assert resp.status_code == 400
        assert resp.get_json() == {
            "error": "a supervisor tool's name must not start with 'delegate_to_'"
        }

    def test_two_tools_cannot_share_a_name(self, client, app, mock_auth, auth_headers):
        orch_id = _create_orchestration(app, "supervisor", [_create_agent(app, "Alpha")])
        first = _create_tool(app)
        assert _add(client, auth_headers, orch_id, "tool", first).status_code == 201

        for ref in (_create_tool(app), first):
            resp = _add(client, auth_headers, orch_id, "tool", ref)

            assert resp.status_code == 400
            assert resp.get_json() == {
                "error": "this orchestration already has a tool named 'lookup_order'"
            }

    def test_strategy_stays_supervisor_while_tools_are_attached(
        self, client, app, mock_auth, auth_headers
    ):
        orch_id = _create_orchestration(app, "supervisor", [_create_agent(app, "Alpha")])
        assert _add(client, auth_headers, orch_id, "tool", _create_tool(app)).status_code == 201

        resp = client.put(
            f"/api/orchestrations/{orch_id}", json={"strategy": "sequential"}, headers=auth_headers
        )

        assert resp.status_code == 400
        assert "cannot change strategy away from supervisor" in resp.get_json()["error"]
        # Resending the strategy it already has changes nothing and is accepted.
        resp = client.put(
            f"/api/orchestrations/{orch_id}",
            json={"strategy": "supervisor", "name": "renamed"},
            headers=auth_headers,
        )
        assert resp.status_code == 200

    @pytest.mark.parametrize("strategy", ["sequential", "parallel"])
    def test_a_put_resending_an_unchanged_strategy_is_accepted(
        self, client, app, mock_auth, auth_headers, strategy
    ):
        """An orchestration that is not a supervisor can hold a tool entity
        written before tool entities were checked. Putting the whole object
        back, e.g. to rename it, does not change its strategy."""
        orch_id = _create_orchestration(app, strategy, [_create_agent(app, "Alpha")])
        _insert_tool_entity(app, orch_id, _create_tool(app))

        resp = client.put(
            f"/api/orchestrations/{orch_id}",
            json={"strategy": strategy, "name": "renamed"},
            headers=auth_headers,
        )

        assert resp.status_code == 200
        assert resp.get_json()["name"] == "renamed"


class TestToolEntitiesAreCheckedWhenBuilt:
    """The route's checks are early feedback only: a tool can be renamed
    after it was attached, and rows can predate the checks or be inserted
    directly. What the supervisor is given is decided when the orchestration
    is built."""

    def test_a_tool_renamed_to_a_delegation_name_does_not_replace_the_delegation(
        self, client, app, mock_auth, auth_headers, monkeypatch
    ):
        import litellm

        orch_id = _create_orchestration(app, "supervisor", [_create_agent(app, "Alpha")])
        tool_id = _create_tool(app)
        assert _add(client, auth_headers, orch_id, "tool", tool_id).status_code == 201
        renamed = client.put(
            f"/api/tools/{tool_id}", json={"name": "delegate_to_Alpha"}, headers=auth_headers
        )
        assert renamed.status_code == 200

        assert _built_tools(app, orch_id) == []

        # And in a run, delegate_to_Alpha still delegates to the agent.
        def completion(**kwargs):
            if "delegate_to_Alpha" in offered_tools(kwargs):
                if not any(m.get("role") == "tool" for m in kwargs["messages"]):
                    return stream([], tool_call=("delegate_to_Alpha", {"task": "Look it up"}))
                return stream(["Done."])
            return stream(["Alpha's answer."])

        monkeypatch.setattr(litellm, "completion", completion)
        with responses.RequestsMock() as http:
            resp = client.post(
                f"/api/orchestrations/{orch_id}/run/stream",
                json={"message": "go"},
                headers=auth_headers,
                buffered=True,
            )
            assert len(http.calls) == 0
        events = _parse_sse_events(resp.get_data())
        assert [e["agent"] for e in events if e.get("event") == "delegation_started"] == ["Alpha"]
        assert next(e for e in events if e.get("event") == "complete")["content"] == "Done."

    def test_of_two_tools_with_one_name_the_first_is_kept(self, app, caplog):
        orch_id = _create_orchestration(app, "supervisor", [_create_agent(app, "Alpha")])
        first, second = _create_tool(app), _create_tool(app)
        with app.app_context():
            db.session.execute(
                text("""UPDATE "ai".tools SET description = 'The second one.' WHERE id = :id"""),
                {"id": second},
            )
            db.session.commit()
        _insert_tool_entity(app, orch_id, first, position=5)
        _insert_tool_entity(app, orch_id, second, position=6)

        with caplog.at_level("WARNING"):
            [tool] = _built_tools(app, orch_id)

        assert tool.name == "lookup_order"
        assert tool.description == "Look up an order by its number."
        assert "already has a tool named 'lookup_order'" in caplog.text

    def test_an_entity_whose_tool_was_deleted_is_skipped(
        self, client, app, mock_auth, auth_headers, monkeypatch
    ):
        import litellm

        orch_id = _create_orchestration(app, "supervisor", [_create_agent(app, "Alpha")])
        tool_id = _create_tool(app)
        assert _add(client, auth_headers, orch_id, "tool", tool_id).status_code == 201
        assert client.delete(f"/api/tools/{tool_id}", headers=auth_headers).status_code == 200

        assert _built_tools(app, orch_id) == []

        def completion(**kwargs):
            assert offered_tools(kwargs) == {"delegate_to_Alpha"}
            return stream(["No tool was needed."])

        monkeypatch.setattr(litellm, "completion", completion)
        resp = client.post(
            f"/api/orchestrations/{orch_id}/run/stream",
            json={"message": "go"},
            headers=auth_headers,
            buffered=True,
        )
        complete = next(
            e for e in _parse_sse_events(resp.get_data()) if e.get("event") == "complete"
        )
        assert (complete["status"], complete["content"]) == ("completed", "No tool was needed.")

        # The strategy cannot change until the entity is removed, and the
        # refusal says so, though its tool is gone.
        resp = client.put(
            f"/api/orchestrations/{orch_id}", json={"strategy": "parallel"}, headers=auth_headers
        )
        assert resp.status_code == 400
        assert "including any whose tool no longer exists" in resp.get_json()["error"]


class TestTheSupervisorCallsItsTools:
    def test_build_gives_the_supervisor_the_http_tool(self, app):
        orch_id = _create_orchestration(app, "supervisor", [_create_agent(app, "Alpha")])
        _insert_tool_entity(app, orch_id, _create_tool(app))

        [tool] = _built_tools(app, orch_id)

        assert tool.name == "lookup_order"
        assert tool.description == "Look up an order by its number."
        assert tool.endpoint == ENDPOINT
        assert tool.headers == {"X-Key": "k1"}

    def test_the_role_description_tells_the_supervisor_when_to_use_the_tool(
        self, client, app, mock_auth, auth_headers
    ):
        """A tool entity's role_description is added to the description the
        supervisor's model reads; the tool itself is unchanged."""
        orch_id = _create_orchestration(app, "supervisor", [_create_agent(app, "Alpha")])
        tool_id = _create_tool(app)
        resp = _add(
            client,
            auth_headers,
            orch_id,
            "tool",
            tool_id,
            role_description="Use it before delegating anything about an order.",
        )
        assert resp.status_code == 201

        [tool] = _built_tools(app, orch_id)

        assert tool.description == (
            "Look up an order by its number.\n\n"
            "Use it before delegating anything about an order."
        )
        assert tool.to_function_schema()["function"]["description"] == tool.description
        with app.app_context():
            stored = db.session.execute(
                text('SELECT description FROM "ai".tools WHERE id = :id'), {"id": tool_id}
            ).scalar_one()
        assert stored == "Look up an order by its number."

    @responses.activate
    def test_a_workflows_orchestration_block_gets_the_tool_too(self, app, monkeypatch):
        """The workflow orchestration block builds the orchestration with the
        same code, so its supervisor is offered and runs the tool as well."""
        import asyncio

        import litellm

        from agentic_project_service.routes._workflow_helpers import make_services

        orch_id = _create_orchestration(app, "supervisor", [_create_agent(app, "Alpha")])
        _insert_tool_entity(app, orch_id, _create_tool(app))
        responses.add(responses.POST, ENDPOINT, json={"status": "shipped"}, status=200)
        _endpoint_resolves_publicly(monkeypatch)
        calls = {"n": 0}

        def completion(**kwargs):
            assert {"delegate_to_Alpha", "lookup_order"} <= offered_tools(kwargs)
            calls["n"] += 1
            if calls["n"] == 1:
                return stream([], tool_call=("lookup_order", {"order": "A-17"}))
            return stream(["Order A-17 has shipped."])

        monkeypatch.setattr(litellm, "completion", completion)

        with app.app_context():
            result = asyncio.run(make_services()["run_orchestration"](orch_id, "Where is A-17?"))

        assert result["status"] == "completed"
        assert result["content"] == "Order A-17 has shipped."
        [sent] = responses.calls
        assert json.loads(sent.request.body) == {"order": "A-17"}

    @responses.activate
    def test_a_supervisor_tool_call_runs_the_tool(
        self, client, app, mock_auth, auth_headers, monkeypatch
    ):
        import litellm

        orch_id = _create_orchestration(app, "supervisor", [_create_agent(app, "Alpha")])
        assert _add(client, auth_headers, orch_id, "tool", _create_tool(app)).status_code == 201
        responses.add(responses.POST, ENDPOINT, json={"status": "shipped"}, status=200)
        _endpoint_resolves_publicly(monkeypatch)
        calls = {"n": 0}

        def completion(**kwargs):
            assert {"delegate_to_Alpha", "lookup_order"} <= offered_tools(kwargs)
            calls["n"] += 1
            if calls["n"] == 1:
                return stream([], tool_call=("lookup_order", {"order": "A-17"}))
            return stream(["Order A-17 has shipped."])

        monkeypatch.setattr(litellm, "completion", completion)

        resp = client.post(
            f"/api/orchestrations/{orch_id}/run/stream",
            json={"message": "Where is order A-17?"},
            headers=auth_headers,
            buffered=True,
        )

        assert resp.status_code == 200
        events = _parse_sse_events(resp.get_data())
        [call] = [e for e in events if e.get("event") == "tool_call"]
        assert (call["tool_name"], call["arguments"]) == ("lookup_order", {"order": "A-17"})
        [sent] = responses.calls
        assert json.loads(sent.request.body) == {"order": "A-17"}
        assert sent.request.headers["X-Key"] == "k1"
        complete = next(e for e in events if e.get("event") == "complete")
        assert complete["status"] == "completed"
        assert complete["content"] == "Order A-17 has shipped."
