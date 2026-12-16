"""Saving an agent's ``parallel_tool_calls`` against a real database: the
setting is refused for a model that does not take it, on create and on a
PATCH, including one that changes only the model and is checked against the
stored settings, also when two PATCHes race. A model that is not a string is
refused."""

import threading
import time
import uuid

from sqlalchemy import text

from agentic_project_service.db import db

REFUSED = (
    "settings.parallel_tool_calls is not supported by the model {model}: its "
    "provider refuses the parameter. Set it to null, or choose another model."
)


UNKNOWN = (
    "settings.parallel_tool_calls cannot be checked for the model {model}: the "
    "model is unknown. Set it to null, or choose another model."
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
        resp = _create(client, auth_headers, "azure/o3-mini", {"parallel_tool_calls": False})

        assert resp.status_code == 400
        assert resp.get_json() == {"error": REFUSED.format(model="azure/o3-mini")}
        with app.app_context():
            count = db.session.execute(
                text("""SELECT count(*) FROM "ai".agents WHERE model = 'azure/o3-mini'""")
            ).scalar()
        assert count == 0

    def test_a_model_only_patch_is_checked_against_the_stored_setting(
        self, client, app, mock_auth, auth_headers
    ):
        created = _create(client, auth_headers, "gpt-5-mini", {"parallel_tool_calls": False})
        assert created.status_code == 201
        agent_id = created.get_json()["id"]

        resp = client.patch(
            f"/api/agents/{agent_id}", json={"model": "azure/o3"}, headers=auth_headers
        )

        assert resp.status_code == 400
        assert resp.get_json() == {"error": REFUSED.format(model="azure/o3")}
        model, settings = _stored(app, agent_id)
        assert model == "gpt-5-mini"
        assert settings == {"parallel_tool_calls": False}

    def test_a_settings_only_patch_is_checked_against_the_stored_model(
        self, client, app, mock_auth, auth_headers
    ):
        created = _create(client, auth_headers, "azure/o4-mini", {})
        agent_id = created.get_json()["id"]

        resp = client.patch(
            f"/api/agents/{agent_id}",
            json={"settings": {"parallel_tool_calls": True}},
            headers=auth_headers,
        )

        assert resp.status_code == 400
        assert resp.get_json() == {"error": REFUSED.format(model="azure/o4-mini")}
        assert _stored(app, agent_id)[1] == {}

    def test_a_model_that_takes_it_is_saved(self, client, app, mock_auth, auth_headers):
        created = _create(client, auth_headers, "azure/o3-mini", {"max_steps": 6})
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
            f"/api/agents/{uuid.uuid4()}", json={"model": "azure/o3"}, headers=auth_headers
        )
        assert resp.status_code == 404

    def test_an_unknown_model_is_named_as_unknown(self, client, mock_auth, auth_headers):
        resp = _create(client, auth_headers, "not-a-model", {"parallel_tool_calls": False})

        assert resp.status_code == 400
        assert resp.get_json() == {"error": UNKNOWN.format(model="not-a-model")}

    def test_two_racing_patches_cannot_both_pass(self, client, app, mock_auth, auth_headers):
        """One PATCH changes the model to azure/o3, the other sets
        parallel_tool_calls; each alone is fine against the row it read. The
        second waits for the first's row lock, so it reads azure/o3 and is refused
        instead of leaving azure/o3 with the setting."""
        created = _create(client, auth_headers, "gpt-5-mini", {})
        agent_id = created.get_json()["id"]

        with app.app_context():
            first = db.engine.connect()
        try:
            # The first PATCH, held open between its read and its commit.
            tx = first.begin()
            first.execute(
                text('SELECT model, settings FROM "ai".agents WHERE id = :id FOR UPDATE'),
                {"id": agent_id},
            )
            first.execute(
                text("""UPDATE "ai".agents SET model = 'azure/o3' WHERE id = :id"""),
                {"id": agent_id},
            )

            answer = {}

            def second_patch():
                with app.test_client() as other:
                    answer["resp"] = other.patch(
                        f"/api/agents/{agent_id}",
                        json={"settings": {"parallel_tool_calls": False}},
                        headers=auth_headers,
                    )

            second = threading.Thread(target=second_patch)
            second.start()
            time.sleep(1.0)
            # It waits on the row while the first is uncommitted.
            assert second.is_alive()
            tx.commit()
            second.join(timeout=30)
            assert not second.is_alive()
        finally:
            first.close()

        resp = answer["resp"]
        assert resp.status_code == 400
        assert resp.get_json() == {"error": REFUSED.format(model="azure/o3")}
        assert _stored(app, agent_id) == ("azure/o3", {})


class TestTheModelMustBeAString:
    def test_create_refuses_it_with_or_without_the_setting(
        self, client, app, mock_auth, auth_headers
    ):
        name = f"agent-{uuid.uuid4()}"
        for model in (123, True):
            for settings in ({"parallel_tool_calls": False}, {}):
                resp = client.post(
                    "/api/agents",
                    json={"name": name, "model": model, "settings": settings},
                    headers=auth_headers,
                )
                assert resp.status_code == 400
                assert resp.get_json() == {"error": "model must be a string"}
        with app.app_context():
            count = db.session.execute(
                text('SELECT count(*) FROM "ai".agents WHERE name = :name'), {"name": name}
            ).scalar()
        assert count == 0

    def test_patch_refuses_it_and_leaves_the_row(self, client, app, mock_auth, auth_headers):
        created = _create(client, auth_headers, "gpt-5-mini", {"parallel_tool_calls": False})
        agent_id = created.get_json()["id"]

        resp = client.patch(f"/api/agents/{agent_id}", json={"model": 123}, headers=auth_headers)

        assert resp.status_code == 400
        assert resp.get_json() == {"error": "model must be a string"}
        assert _stored(app, agent_id) == ("gpt-5-mini", {"parallel_tool_calls": False})
