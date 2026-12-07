"""The agent setting ``parallel_tool_calls``: checked when an agent is created
or updated, and handed to ``agentic.Agent`` only when the agent sets it.

Also: a streamed answer agentic withheld (``final_answer_withheld``) is not
persisted from the streamed buffer.
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from flask import Flask

from agentic_project_service.routes import agents as agents_route
from agentic_project_service.services.agent_settings import (
    agent_parallel_tool_calls_kwargs,
    agent_settings_error,
)
from tests.support.lyceum_registration import installed_agentic_has_lyceum

SRC = Path(__file__).resolve().parents[2] / "src" / "agentic_project_service"


# ---------------------------------------------------------------------------
# agent_settings_error / agent_parallel_tool_calls_kwargs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"parallel_tool_calls": True},
        {"parallel_tool_calls": False},
        {"parallel_tool_calls": None},
        {"reasoning_effort": "high", "max_steps": 6},
        None,
        "not-an-object",  # unchecked as before: only the keys with a fixed type are
    ],
)
def test_settings_that_can_be_stored(settings):
    assert agent_settings_error(settings) is None


@pytest.mark.parametrize("value", ["false", "true", 0, 1, [], {}])
def test_parallel_tool_calls_must_be_a_boolean(value):
    assert agent_settings_error({"parallel_tool_calls": value}) == (
        "settings.parallel_tool_calls must be true, false or null"
    )


@pytest.mark.parametrize(
    ("settings", "kwargs"),
    [
        ({"parallel_tool_calls": False}, {"parallel_tool_calls": False}),
        ({"parallel_tool_calls": True}, {"parallel_tool_calls": True}),
        ({"parallel_tool_calls": None}, {}),
        ({}, {}),
        (None, {}),
        ({"parallel_tool_calls": "false"}, {}),  # stored before the check: not sent
    ],
)
def test_the_argument_is_passed_only_when_set(settings, kwargs):
    assert agent_parallel_tool_calls_kwargs(settings) == kwargs


# ---------------------------------------------------------------------------
# Create and update
# ---------------------------------------------------------------------------


def _client():
    app = Flask(__name__)
    app.register_blueprint(agents_route.agents_bp)
    return app.test_client()


_SERVICE_ROLE = patch(
    "agentic_project_service.auth.decode_jwt",
    return_value={"role": "service_role", "is_service_role": True},
)
_HEADERS = {"Authorization": "Bearer fake.jwt.token"}


@pytest.mark.parametrize("value", ["false", 1, {"on": True}])
def test_create_refuses_a_non_boolean(value):
    with _SERVICE_ROLE, patch.object(agents_route, "db") as db, _client() as client:
        resp = client.post(
            "/api/agents",
            json={"name": "a", "settings": {"parallel_tool_calls": value}},
            headers=_HEADERS,
        )

    assert resp.status_code == 400
    assert resp.get_json() == {"error": "settings.parallel_tool_calls must be true, false or null"}
    db.session.execute.assert_not_called()


@pytest.mark.parametrize("value", [False, True, None])
def test_create_stores_a_boolean_or_null(value):
    with _SERVICE_ROLE, patch.object(agents_route, "db") as db, _client() as client:
        resp = client.post(
            "/api/agents",
            json={"name": "a", "settings": {"parallel_tool_calls": value}},
            headers=_HEADERS,
        )

    assert resp.status_code == 201
    assert resp.get_json()["settings"] == {"parallel_tool_calls": value}
    params = db.session.execute.call_args.args[1]
    assert json.loads(params["settings"]) == {"parallel_tool_calls": value}


def test_update_refuses_a_non_boolean():
    with _SERVICE_ROLE, patch.object(agents_route, "db") as db, _client() as client:
        resp = client.patch(
            "/api/agents/00000000-0000-0000-0000-000000000001",
            json={"settings": {"parallel_tool_calls": "no"}},
            headers=_HEADERS,
        )

    assert resp.status_code == 400
    assert "parallel_tool_calls" in resp.get_json()["error"]
    db.session.execute.assert_not_called()


def test_update_stores_a_boolean():
    with (
        _SERVICE_ROLE,
        patch.object(agents_route, "db") as db,
        patch.object(agents_route, "get_agent", return_value=("{}", 200)),
        _client() as client,
    ):
        resp = client.patch(
            "/api/agents/00000000-0000-0000-0000-000000000001",
            json={"settings": {"parallel_tool_calls": False, "max_steps": 6}},
            headers=_HEADERS,
        )

    assert resp.status_code == 200
    params = db.session.execute.call_args.args[1]
    assert json.loads(params["settings"]) == {"parallel_tool_calls": False, "max_steps": 6}


# ---------------------------------------------------------------------------
# Every Agent(...) the service builds from an agent's settings passes it
# ---------------------------------------------------------------------------


def _agent_calls(path: Path) -> list[ast.Call]:
    tree = ast.parse(path.read_text(), filename=str(path))
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "Agent"
    ]


def _spreads_parallel_tool_calls(call: ast.Call, settings_src: str) -> bool:
    for kw in call.keywords:
        if (
            kw.arg is None
            and isinstance(kw.value, ast.Call)
            and isinstance(kw.value.func, ast.Name)
            and kw.value.func.id == "agent_parallel_tool_calls_kwargs"
            and len(kw.value.args) == 1
            and ast.unparse(kw.value.args[0]) == settings_src
        ):
            return True
    return False


@pytest.mark.parametrize(
    ("relative", "count", "settings_src"),
    [
        ("routes/agents.py", 3, "agent_settings"),
        ("services/orchestration.py", 1, "agent_row.settings"),
    ],
)
def test_every_agent_built_from_settings_gets_parallel_tool_calls(relative, count, settings_src):
    calls = _agent_calls(SRC / relative)
    assert len(calls) == count
    missing = [c.lineno for c in calls if not _spreads_parallel_tool_calls(c, settings_src)]
    assert missing == []


def test_agentic_takes_the_argument_once_it_ships_lyceum():
    """agentic 0.10.0 (powabase-ai/agentic#57) adds Agent(parallel_tool_calls=).
    Before it, the service sends the argument only for an agent that sets it,
    so an agent without the setting runs as before on either release."""
    from agentic import Agent

    takes_it = "parallel_tool_calls" in inspect.signature(Agent.__init__).parameters
    assert takes_it == installed_agentic_has_lyceum()
    if takes_it:
        assert Agent(model="gpt-4o-mini", parallel_tool_calls=False).parallel_tool_calls is False
    assert agent_parallel_tool_calls_kwargs({}) == {}


# ---------------------------------------------------------------------------
# A withheld answer is not persisted from the streamed buffer
# ---------------------------------------------------------------------------


def test_final_answer_withheld_is_recognised():
    assert agents_route._final_answer_withheld(
        [{"type": "step_started"}, {"type": "final_answer_withheld", "step": 2}]
    )
    assert not agents_route._final_answer_withheld([{"type": "step_completed"}])
    assert not agents_route._final_answer_withheld([])
