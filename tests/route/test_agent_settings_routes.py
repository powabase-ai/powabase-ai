"""Saving an agent's ``parallel_tool_calls`` against a real database: the
setting is refused for a model that does not take it, on create and on a
PATCH, including one that changes only the model and is checked against the
stored settings."""

import uuid

from sqlalchemy import text

from agentic_project_service.db import db

REFUSED = (
    "settings.parallel_tool_calls is not supported by the model {model}: its "
    "provider refuses the parameter. Set it to null, or choose another model."
)


def _create(client, auth_headers, model, settings):
    return client.post(
        "/api/agents",
        json={"name": f"agent-{uuid.uuid4()}", "model": model, "settings": settings},
        headers=auth_headers,
    )


def _stored(app, agent_id):
    with app.app_context():
        return db.session.execute(
            text('SELECT model, settings FROM "ai".agents WHERE id = :id'),
            {"id": agent_id},
        ).fetchone()


class TestParallelToolCallsIsCheckedAgainstTheModel:
    def test_create_refuses_it_for_an_o_series_model(self, client, app, mock_auth, auth_headers):
        resp = _create(client, auth_headers, "o3-mini", {"parallel_tool_calls": False})

        assert resp.status_code == 400
        assert resp.get_json() == {"error": REFUSED.format(model="o3-mini")}
        with app.app_context():
            count = db.session.execute(
                text("""SELECT count(*) FROM "ai".agents WHERE model = 'o3-mini'""")
            ).scalar()
        assert count == 0

    def test_a_model_only_patch_is_checked_against_the_stored_setting(
        self, client, app, mock_auth, auth_headers
    ):
        created = _create(client, auth_headers, "gpt-5-mini", {"parallel_tool_calls": False})
        assert created.status_code == 201
        agent_id = created.get_json()["id"]

        resp = client.patch(f"/api/agents/{agent_id}", json={"model": "o3"}, headers=auth_headers)

        assert resp.status_code == 400
        assert resp.get_json() == {"error": REFUSED.format(model="o3")}
        model, settings = _stored(app, agent_id)
        assert model == "gpt-5-mini"
        assert settings == {"parallel_tool_calls": False}

    def test_a_settings_only_patch_is_checked_against_the_stored_model(
        self, client, app, mock_auth, auth_headers
    ):
        created = _create(client, auth_headers, "o4-mini", {})
        agent_id = created.get_json()["id"]

        resp = client.patch(
            f"/api/agents/{agent_id}",
            json={"settings": {"parallel_tool_calls": True}},
            headers=auth_headers,
        )

        assert resp.status_code == 400
        assert resp.get_json() == {"error": REFUSED.format(model="o4-mini")}
        assert _stored(app, agent_id)[1] == {}

    def test_a_model_that_takes_it_is_saved(self, client, app, mock_auth, auth_headers):
        created = _create(client, auth_headers, "o3-mini", {"max_steps": 6})
        agent_id = created.get_json()["id"]

        resp = client.patch(
            f"/api/agents/{agent_id}",
            json={"model": "gpt-5-mini", "settings": {"parallel_tool_calls": False}},
            headers=auth_headers,
        )
        assert resp.status_code == 200
        resp = client.patch(
            f"/api/agents/{agent_id}", json={"model": "gpt-4o"}, headers=auth_headers
        )

        assert resp.status_code == 200
        assert resp.get_json()["settings"] == {"parallel_tool_calls": False}
        assert _stored(app, agent_id) == ("gpt-4o", {"parallel_tool_calls": False})

    def test_a_patch_of_an_agent_that_does_not_exist_is_not_found(
        self, client, mock_auth, auth_headers
    ):
        resp = client.patch(
            f"/api/agents/{uuid.uuid4()}", json={"model": "o3"}, headers=auth_headers
        )
        assert resp.status_code == 404
