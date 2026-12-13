"""Tool entities: tools the supervisor of an orchestration calls itself."""

import json
import uuid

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


def _add(client, auth_headers, orch_id, entity_type, ref_id):
    return client.post(
        f"/api/orchestrations/{orch_id}/entities",
        json={"entity_type": entity_type, "entity_ref_id": ref_id, "position": 9},
        headers=auth_headers,
    )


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

    def test_strategy_stays_supervisor_while_tools_are_attached(
        self, client, app, mock_auth, auth_headers
    ):
        orch_id = _create_orchestration(app, "supervisor", [_create_agent(app, "Alpha")])
        assert _add(client, auth_headers, orch_id, "tool", _create_tool(app)).status_code == 201

        resp = client.put(
            f"/api/orchestrations/{orch_id}", json={"strategy": "sequential"}, headers=auth_headers
        )

        assert resp.status_code == 400


class TestTheSupervisorCallsItsTools:
    def test_build_gives_the_supervisor_the_http_tool(self, app):
        orch_id = _create_orchestration(app, "supervisor", [_create_agent(app, "Alpha")])
        tool_id = _create_tool(app)
        with app.app_context():
            db.session.execute(
                text(
                    """
                    INSERT INTO "ai".orchestration_entities
                        (id, orchestration_id, entity_type, entity_ref_id, position, config)
                    VALUES (:id, :orch, 'tool', :tool, 5, '{}')
                    """
                ),
                {"id": str(uuid.uuid4()), "orch": orch_id, "tool": tool_id},
            )
            db.session.commit()
            _, orchestration = build_orchestration(orch_id, caller=ToolCaller.service())

        [tool_entity] = [e for e in orchestration.entities if e.entity_type == "tool"]
        assert tool_entity.tool.name == "lookup_order"
        assert tool_entity.tool.endpoint == ENDPOINT
        assert tool_entity.tool.headers == {"X-Key": "k1"}

    @responses.activate
    def test_a_supervisor_tool_call_runs_the_tool(
        self, client, app, mock_auth, auth_headers, monkeypatch
    ):
        import litellm

        orch_id = _create_orchestration(app, "supervisor", [_create_agent(app, "Alpha")])
        assert _add(client, auth_headers, orch_id, "tool", _create_tool(app)).status_code == 201
        responses.add(responses.POST, ENDPOINT, json={"status": "shipped"}, status=200)
        # The test endpoint does not resolve; the URL check is not under test.
        monkeypatch.setattr("agentic.agent.url_validation.validate_url", lambda url: None)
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
