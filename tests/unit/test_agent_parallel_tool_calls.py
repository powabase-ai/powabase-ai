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
    agent_model_error,
    agent_parallel_tool_calls_kwargs,
    agent_settings_error,
    parallel_tool_calls_model_error,
)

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


# These do not take parallel_tool_calls: the o-series as Azure serves it, and
# providers litellm refuses it for (UnsupportedParamsError, no request sent).
# OpenAI's own o-series ids now run as gpt-5.4 models, which take it
# (powabase-agentic's retired_models).
REFUSING_MODELS = [
    "azure/o3",
    "azure/o3-mini",
    "azure/o4-mini",
    "azure/o3-pro",
    "azure/responses/o3-mini",
    "ollama_chat/llama3",
]
TAKING_MODELS = [
    "gpt-5-mini",
    "gpt-5.2",
    "anthropic/claude-sonnet-4-5",
    "openrouter/moonshotai/kimi-k3",
    "lyceum/moonshotai/kimi-k3.1-pro",
    "berget/zai-org/GLM-5.3-Flash",
]


@pytest.mark.parametrize("model", REFUSING_MODELS)
@pytest.mark.parametrize("value", [True, False])
def test_the_setting_is_refused_for_a_model_that_does_not_take_it(model, value):
    error = agent_settings_error({"parallel_tool_calls": value}, model)
    assert error == (
        f"settings.parallel_tool_calls is not supported by the model {model}: "
        "its provider refuses the parameter. Set it to null, or choose another model."
    )


@pytest.mark.parametrize("model", TAKING_MODELS)
def test_the_setting_is_kept_for_a_model_that_takes_it(model):
    assert agent_settings_error({"parallel_tool_calls": False}, model) is None


@pytest.mark.parametrize("settings", [{}, {"parallel_tool_calls": None}, None])
def test_no_setting_is_fine_on_any_model(settings):
    assert agent_settings_error(settings, "azure/o3-mini") is None
    assert parallel_tool_calls_model_error(settings, "azure/o3-mini") is None


# litellm cannot resolve these, so whether they take the parameter is unknown:
# the error says the model is unknown instead of blaming its provider.
UNKNOWN_MODELS = ["not-a-model", "google/gemini-2.5-flash", "LYCEUM/z-ai/glm-5.3"]


@pytest.mark.parametrize("model", UNKNOWN_MODELS)
def test_the_setting_on_an_unknown_model_says_the_model_is_unknown(model):
    assert agent_settings_error({"parallel_tool_calls": False}, model) == (
        f"settings.parallel_tool_calls cannot be checked for the model {model}: "
        "the model is unknown. Set it to null, or choose another model."
    )


@pytest.mark.parametrize("model", [123, True, 1.5, ["gpt-5-mini"], {"id": "gpt-5-mini"}])
def test_a_model_that_is_not_a_string_does_not_take_it(model):
    from agentic.llm.routing import supports_parallel_tool_calls

    assert supports_parallel_tool_calls(model) is False


def test_an_unknown_model_prints_no_provider_banner(monkeypatch, capsys):
    """litellm prints a "Provider List" banner for a model it cannot resolve
    unless suppress_debug_info is set; checking a setting is not an error,
    and the flag is restored afterwards."""
    import litellm
    from agentic.llm.routing import supports_parallel_tool_calls

    monkeypatch.setattr(litellm, "suppress_debug_info", False)

    assert supports_parallel_tool_calls("not-a-model") is False
    assert agent_settings_error({"parallel_tool_calls": False}, "not-a-model") is not None

    out = capsys.readouterr()
    assert "Provider List" not in out.out + out.err
    assert litellm.suppress_debug_info is False


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ({}, None),
        ({"model": None}, None),
        ({"model": "gpt-5-mini"}, None),
        ({"model": ""}, None),
        ({"model": 123}, "model must be a string"),
        ({"model": True}, "model must be a string"),
        ({"model": ["gpt-5-mini"]}, "model must be a string"),
    ],
)
def test_agent_model_error(body, error):
    assert agent_model_error(body) == error


def test_the_type_is_checked_before_the_model():
    assert agent_settings_error({"parallel_tool_calls": "no"}, "azure/o3-mini") == (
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


def _patch(json_body, stored=("gpt-5-mini", {})):
    """PATCH with ``db`` replaced: the agent's stored (model, settings) row
    is ``stored`` (None: no such agent). Returns the response and the mock."""
    with (
        _SERVICE_ROLE,
        patch.object(agents_route, "db") as db,
        patch.object(agents_route, "get_agent", return_value=("{}", 200)),
        _client() as client,
    ):
        db.session.execute.return_value.fetchone.return_value = stored
        resp = client.patch(
            "/api/agents/00000000-0000-0000-0000-000000000001",
            json=json_body,
            headers=_HEADERS,
        )
    return resp, db


def _update_params(db) -> dict:
    updates = [
        c.args[1]
        for c in db.session.execute.call_args_list
        if str(c.args[0]).lstrip().startswith("UPDATE")
    ]
    assert len(updates) <= 1
    return updates[0] if updates else {}


def test_update_stores_a_boolean():
    resp, db = _patch({"settings": {"parallel_tool_calls": False, "max_steps": 6}})

    assert resp.status_code == 200
    assert json.loads(_update_params(db)["settings"]) == {
        "parallel_tool_calls": False,
        "max_steps": 6,
    }


@pytest.mark.parametrize("model", REFUSING_MODELS)
def test_create_refuses_the_setting_for_a_model_that_does_not_take_it(model):
    with _SERVICE_ROLE, patch.object(agents_route, "db") as db, _client() as client:
        resp = client.post(
            "/api/agents",
            json={"name": "a", "model": model, "settings": {"parallel_tool_calls": False}},
            headers=_HEADERS,
        )

    assert resp.status_code == 400
    assert resp.get_json()["error"].startswith(
        f"settings.parallel_tool_calls is not supported by the model {model}"
    )
    db.session.execute.assert_not_called()


def test_create_checks_the_default_model_when_none_is_given():
    with (
        _SERVICE_ROLE,
        patch.object(agents_route, "db") as db,
        patch.object(agents_route, "get_setting", return_value="azure/o3-mini"),
        _client() as client,
    ):
        resp = client.post(
            "/api/agents",
            json={"name": "a", "settings": {"parallel_tool_calls": True}},
            headers=_HEADERS,
        )

    assert resp.status_code == 400
    assert "azure/o3-mini" in resp.get_json()["error"]
    db.session.execute.assert_not_called()


def test_update_refuses_the_setting_for_the_stored_model():
    resp, db = _patch({"settings": {"parallel_tool_calls": False}}, stored=("azure/o3", {}))

    assert resp.status_code == 400
    assert "the model azure/o3:" in resp.get_json()["error"]
    assert _update_params(db) == {}


def test_update_refuses_a_new_model_that_does_not_take_the_stored_setting():
    """A PATCH that changes only the model is checked against the settings
    the agent keeps."""
    resp, db = _patch(
        {"model": "azure/o3-mini"}, stored=("gpt-5-mini", {"parallel_tool_calls": False})
    )

    assert resp.status_code == 400
    assert "the model azure/o3-mini:" in resp.get_json()["error"]
    assert _update_params(db) == {}


@pytest.mark.parametrize(
    "stored_settings", [{"parallel_tool_calls": False}, {}, {"parallel_tool_calls": None}]
)
def test_update_to_a_model_that_takes_it_or_without_the_setting_is_stored(stored_settings):
    resp, db = _patch({"model": "gpt-5-mini"}, stored=("gpt-4o", stored_settings))
    assert resp.status_code == 200
    assert _update_params(db)["model"] == "gpt-5-mini"

    resp, db = _patch({"model": "azure/o3-mini"}, stored=("gpt-4o", {"max_steps": 6}))
    assert resp.status_code == 200
    assert _update_params(db)["model"] == "azure/o3-mini"


def test_update_of_both_checks_the_pair_without_reading_the_row():
    resp, db = _patch(
        {"model": "azure/o4-mini", "settings": {"parallel_tool_calls": False}},
        stored=("gpt-5-mini", {}),
    )
    assert resp.status_code == 400
    db.session.execute.assert_not_called()

    resp, db = _patch(
        {"model": "gpt-5-mini", "settings": {"parallel_tool_calls": False}},
        stored=("azure/o3", {}),
    )
    assert resp.status_code == 200
    assert [c for c in db.session.execute.call_args_list if "SELECT" in str(c.args[0])] == []


@pytest.mark.parametrize("model", [123, True, {"id": "gpt-5-mini"}])
@pytest.mark.parametrize("settings", [None, {"parallel_tool_calls": False}])
def test_create_refuses_a_model_that_is_not_a_string(model, settings):
    body = {"name": "a", "model": model}
    if settings is not None:
        body["settings"] = settings
    with _SERVICE_ROLE, patch.object(agents_route, "db") as db, _client() as client:
        resp = client.post("/api/agents", json=body, headers=_HEADERS)

    assert resp.status_code == 400
    assert resp.get_json() == {"error": "model must be a string"}
    db.session.execute.assert_not_called()


@pytest.mark.parametrize("model", [123, True])
@pytest.mark.parametrize("stored_settings", [{"parallel_tool_calls": False}, {}])
def test_update_refuses_a_model_that_is_not_a_string(model, stored_settings):
    resp, db = _patch({"model": model}, stored=("gpt-5-mini", stored_settings))

    assert resp.status_code == 400
    assert resp.get_json() == {"error": "model must be a string"}
    db.session.execute.assert_not_called()


def test_update_reads_the_stored_row_under_a_lock():
    """The stored half is read FOR UPDATE, so two PATCHes changing the model
    and the setting cannot both pass against the old row (the race itself is
    run against Postgres in tests/route/test_agent_settings_routes.py)."""
    resp, db = _patch({"model": "gpt-5-mini"}, stored=("gpt-4o", {"parallel_tool_calls": False}))

    assert resp.status_code == 200
    selects = [str(c.args[0]) for c in db.session.execute.call_args_list]
    assert selects[0].rstrip().endswith("FOR UPDATE")


def test_a_refused_update_releases_the_lock():
    resp, db = _patch({"model": "azure/o3"}, stored=("gpt-5-mini", {"parallel_tool_calls": False}))

    assert resp.status_code == 400
    db.session.rollback.assert_called_once_with()
    db.session.commit.assert_not_called()


def test_update_of_an_agent_that_does_not_exist_is_not_found():
    resp, db = _patch({"model": "azure/o3-mini"}, stored=None)
    assert resp.status_code == 404
    assert _update_params(db) == {}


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

    assert "parallel_tool_calls" in inspect.signature(Agent.__init__).parameters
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
