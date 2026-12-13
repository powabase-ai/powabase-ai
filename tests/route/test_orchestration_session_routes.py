"""GET and DELETE /api/orchestrations/<orch_id>/sessions/<session_id>."""

import uuid

import pytest
from sqlalchemy import text

from agentic_project_service.db import db
from agentic_project_service.services.orchestration import get_or_create_orchestration_session
from tests.route.test_orchestration_streaming import _create_orchestration

HEADERS = {"Authorization": "Bearer fake-token"}


def _session(app, orch_id, user_id=None, metadata=None):
    session_id = f"orch_sess_{uuid.uuid4().hex[:12]}"
    with app.app_context():
        get_or_create_orchestration_session(
            orch_id, session_id=session_id, user_id=user_id, metadata=metadata
        )
        db.session.commit()
    return session_id


def _run_with_child(app, session_id):
    """One completed run in the session, with one delegated agent run."""
    with app.app_context():
        orch_run = db.session.execute(
            text(
                """
                INSERT INTO "ai".orchestration_runs
                    (session_id, run_id, orchestration_id, status, started_at, completed_at)
                SELECT id, :rid, orchestration_id, 'completed', now(), now()
                FROM "ai".orchestration_sessions WHERE session_id = :sid
                RETURNING id
                """
            ),
            {"rid": f"orch_run_{uuid.uuid4().hex[:12]}", "sid": session_id},
        ).scalar_one()
        child = f"delegate_{uuid.uuid4().hex[:12]}"
        db.session.execute(
            text(
                'INSERT INTO "ai".agent_runs (run_id, status, parent_orchestration_run_id) '
                "VALUES (:rid, 'completed', :parent)"
            ),
            {"rid": child, "parent": orch_run},
        )
        db.session.commit()
    return child


def _sessions_named(app, session_id):
    with app.app_context():
        return db.session.execute(
            text('SELECT count(*) FROM "ai".orchestration_sessions WHERE session_id = :s'),
            {"s": session_id},
        ).scalar()


def _agent_runs_named(app, run_id):
    with app.app_context():
        return db.session.execute(
            text('SELECT count(*) FROM "ai".agent_runs WHERE run_id = :r'), {"r": run_id}
        ).scalar()


def _as_user(mocker, user_id):
    mocker.patch(
        "agentic_project_service.auth.decode_jwt",
        return_value={"sub": user_id, "role": "authenticated"},
    )


def _url(orch_id, session_id):
    return f"/api/orchestrations/{orch_id}/sessions/{session_id}"


class TestGetOrchestrationSession:
    def test_service_role_reads_any_session(self, client, app, mock_auth, auth_headers):
        orch_id = _create_orchestration(app)
        owner = str(uuid.uuid4())
        session_id = _session(app, orch_id, owner, {"channel": "web"})
        _run_with_child(app, session_id)

        resp = client.get(_url(orch_id, session_id), headers=auth_headers)

        assert resp.status_code == 200
        body = resp.get_json()
        assert body["session_id"] == session_id
        assert body["orchestration_id"] == orch_id
        assert body["user_id"] == owner
        assert body["metadata"] == {"channel": "web"}
        assert body["run_count"] == 1
        assert body["last_activity_at"] is not None
        assert body["created_at"] is not None

    def test_owner_reads_own_session(self, client, app, mocker):
        orch_id = _create_orchestration(app)
        owner = str(uuid.uuid4())
        session_id = _session(app, orch_id, owner)
        _as_user(mocker, owner)

        resp = client.get(_url(orch_id, session_id), headers=HEADERS)

        assert resp.status_code == 200
        assert resp.get_json()["run_count"] == 0

    @pytest.mark.parametrize("owned_by_someone", [True, False])
    def test_end_user_cannot_read_another_or_an_ownerless_session(
        self, client, app, mocker, owned_by_someone
    ):
        orch_id = _create_orchestration(app)
        session_id = _session(app, orch_id, str(uuid.uuid4()) if owned_by_someone else None)
        _as_user(mocker, str(uuid.uuid4()))

        resp = client.get(_url(orch_id, session_id), headers=HEADERS)

        assert resp.status_code == 404
        assert resp.get_json() == {"error": "Session not found"}

    def test_session_of_another_orchestration_is_not_found(
        self, client, app, mock_auth, auth_headers
    ):
        session_id = _session(app, _create_orchestration(app))

        resp = client.get(_url(_create_orchestration(app), session_id), headers=auth_headers)

        assert resp.status_code == 404

    def test_unknown_session_is_not_found(self, client, app, mock_auth, auth_headers):
        resp = client.get(
            _url(_create_orchestration(app), "orch_sess_000000000000"), headers=auth_headers
        )

        assert resp.status_code == 404


class TestDeleteOrchestrationSession:
    def test_delete_removes_session_runs_and_delegated_runs(
        self, client, app, mock_auth, auth_headers
    ):
        orch_id = _create_orchestration(app)
        session_id = _session(app, orch_id, str(uuid.uuid4()))
        child = _run_with_child(app, session_id)
        kept = _session(app, orch_id)
        kept_child = _run_with_child(app, kept)

        resp = client.delete(_url(orch_id, session_id), headers=auth_headers)

        assert resp.status_code == 204
        assert resp.get_data() == b""
        assert _sessions_named(app, session_id) == 0
        assert _agent_runs_named(app, child) == 0
        # Another session of the same orchestration is untouched.
        assert _sessions_named(app, kept) == 1
        assert _agent_runs_named(app, kept_child) == 1
        assert client.get(_url(orch_id, session_id), headers=auth_headers).status_code == 404

    def test_owner_deletes_own_session(self, client, app, mocker):
        orch_id = _create_orchestration(app)
        owner = str(uuid.uuid4())
        session_id = _session(app, orch_id, owner)
        _as_user(mocker, owner)

        resp = client.delete(_url(orch_id, session_id), headers=HEADERS)

        assert resp.status_code == 204

    def test_end_user_cannot_delete_another_users_session(self, client, app, mocker):
        orch_id = _create_orchestration(app)
        session_id = _session(app, orch_id, str(uuid.uuid4()))
        _as_user(mocker, str(uuid.uuid4()))

        resp = client.delete(_url(orch_id, session_id), headers=HEADERS)

        assert resp.status_code == 404
        assert _sessions_named(app, session_id) == 1

    def test_malformed_session_id_is_refused(self, client, app, mock_auth, auth_headers):
        resp = client.delete(_url(_create_orchestration(app), "x" * 300), headers=auth_headers)

        assert resp.status_code == 400
