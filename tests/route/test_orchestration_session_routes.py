"""GET and DELETE /api/orchestrations/<orch_id>/sessions/<session_id>."""

import threading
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


def _run_uuid(app, session_id):
    """The id of the session's one orchestration run."""
    with app.app_context():
        return db.session.execute(
            text(
                """
                SELECT r.id FROM "ai".orchestration_runs r
                JOIN "ai".orchestration_sessions s ON s.id = r.session_id
                WHERE s.session_id = :sid
                """
            ),
            {"sid": session_id},
        ).scalar_one()


def _delete_orchestration(client, orch_id, auth_headers):
    assert client.delete(f"/api/orchestrations/{orch_id}", headers=auth_headers).status_code == 200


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

    def test_malformed_session_id_is_refused(self, client, app, mock_auth, auth_headers):
        resp = client.get(_url(_create_orchestration(app), "x" * 300), headers=auth_headers)

        assert resp.status_code == 400

    def test_last_activity_is_the_session_lists(self, client, app, mock_auth, auth_headers):
        """`last_activity_at` is computed as the session list computes it:
        from the run created last, not the latest time of any run."""
        orch_id = _create_orchestration(app)
        session_id = _session(app, orch_id)
        with app.app_context():
            for created, completed in (("2 hours", "1 minute"), ("1 hour", "30 minutes")):
                db.session.execute(
                    text(
                        f"""
                        INSERT INTO "ai".orchestration_runs
                            (session_id, run_id, orchestration_id, status,
                             created_at, started_at, completed_at)
                        SELECT id, :rid, orchestration_id, 'completed',
                               now() - interval '{created}', now() - interval '{created}',
                               now() - interval '{completed}'
                        FROM "ai".orchestration_sessions WHERE session_id = :sid
                        """
                    ),
                    {"rid": f"orch_run_{uuid.uuid4().hex[:12]}", "sid": session_id},
                )
            db.session.commit()

        one = client.get(_url(orch_id, session_id), headers=auth_headers).get_json()
        listed = client.get(
            f"/api/orchestrations/{orch_id}/sessions", headers=auth_headers
        ).get_json()["sessions"]

        assert one["run_count"] == listed[0]["run_count"] == 2
        assert one["last_activity_at"] == listed[0]["last_activity_at"]
        assert one["created_at"] == listed[0]["created_at"]
        assert one["metadata"] == listed[0]["metadata"]


class TestMalformedOrchestrationId:
    """A path segment that is not a uuid names no orchestration: the same 404
    as any other session the caller may not use, for an end user too."""

    @pytest.mark.parametrize("method", ["get", "delete"])
    def test_end_user_gets_the_same_not_found(self, client, app, mocker, method):
        owner = str(uuid.uuid4())
        session_id = _session(app, _create_orchestration(app), owner)
        _as_user(mocker, owner)

        resp = getattr(client, method)(_url("not-a-uuid", session_id), headers=HEADERS)

        assert resp.status_code == 404
        assert resp.get_json() == {"error": "Session not found"}
        assert _sessions_named(app, session_id) == 1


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

    @pytest.mark.parametrize("owned_by_someone", [True, False])
    def test_end_user_cannot_delete_another_or_an_ownerless_session(
        self, client, app, mocker, owned_by_someone
    ):
        orch_id = _create_orchestration(app)
        session_id = _session(app, orch_id, str(uuid.uuid4()) if owned_by_someone else None)
        child = _run_with_child(app, session_id)
        _as_user(mocker, str(uuid.uuid4()))

        resp = client.delete(_url(orch_id, session_id), headers=HEADERS)

        assert resp.status_code == 404
        assert resp.get_json() == {"error": "Session not found"}
        assert _sessions_named(app, session_id) == 1
        assert _agent_runs_named(app, child) == 1

    def test_session_of_another_orchestration_is_not_deleted(
        self, client, app, mock_auth, auth_headers
    ):
        session_id = _session(app, _create_orchestration(app))
        child = _run_with_child(app, session_id)

        resp = client.delete(_url(_create_orchestration(app), session_id), headers=auth_headers)

        assert resp.status_code == 404
        assert resp.get_json() == {"error": "Session not found"}
        assert _sessions_named(app, session_id) == 1
        assert _agent_runs_named(app, child) == 1

    @pytest.mark.timeout(60)
    def test_a_delegated_run_stored_during_the_delete_goes_with_it(
        self, client, app, mock_auth, auth_headers
    ):
        """A delegate's run is being stored (inserted, not yet committed)
        when the delete starts. The delete locks the session's runs first, so
        it waits for that insert and then removes its row; without the lock
        the row would be left behind with its link to the run set to NULL,
        where no route can find or delete it."""
        orch_id = _create_orchestration(app)
        session_id = _session(app, orch_id)
        _run_with_child(app, session_id)
        parent = _run_uuid(app, session_id)
        late = f"delegate_{uuid.uuid4().hex[:12]}"

        with app.app_context():
            other = db.engine.connect()
        storing = other.begin()
        other.execute(
            text(
                'INSERT INTO "ai".agent_runs (run_id, status, parent_orchestration_run_id) '
                "VALUES (:rid, 'completed', :parent)"
            ),
            {"rid": late, "parent": parent},
        )

        def finish_storing():
            storing.commit()
            other.close()

        timer = threading.Timer(1.0, finish_storing)
        timer.start()
        try:
            resp = client.delete(_url(orch_id, session_id), headers=auth_headers)
        finally:
            timer.join()

        assert resp.status_code == 204
        assert _sessions_named(app, session_id) == 0
        assert _agent_runs_named(app, late) == 0

    def test_malformed_session_id_is_refused(self, client, app, mock_auth, auth_headers):
        resp = client.delete(_url(_create_orchestration(app), "x" * 300), headers=auth_headers)

        assert resp.status_code == 400


class TestSessionOfADeletedOrchestration:
    """Deleting an orchestration keeps its sessions, with no orchestration to
    match a path against. The service role can still read and delete one,
    under any orchestration id; an end user cannot."""

    def test_service_role_reads_and_deletes_it(self, client, app, mock_auth, auth_headers):
        orch_id = _create_orchestration(app)
        session_id = _session(app, orch_id, str(uuid.uuid4()))
        child = _run_with_child(app, session_id)
        _delete_orchestration(client, orch_id, auth_headers)
        assert _sessions_named(app, session_id) == 1

        got = client.get(_url(orch_id, session_id), headers=auth_headers)

        assert got.status_code == 200
        assert got.get_json()["orchestration_id"] is None
        assert got.get_json()["run_count"] == 1

        resp = client.delete(_url(orch_id, session_id), headers=auth_headers)

        assert resp.status_code == 204
        assert _sessions_named(app, session_id) == 0
        assert _agent_runs_named(app, child) == 0

    @pytest.mark.parametrize("method", ["get", "delete"])
    def test_its_owner_cannot_use_it(self, client, app, mock_auth, auth_headers, mocker, method):
        orch_id = _create_orchestration(app)
        owner = str(uuid.uuid4())
        session_id = _session(app, orch_id, owner)
        _delete_orchestration(client, orch_id, auth_headers)
        _as_user(mocker, owner)

        resp = getattr(client, method)(_url(orch_id, session_id), headers=HEADERS)

        assert resp.status_code == 404
        assert resp.get_json() == {"error": "Session not found"}
        assert _sessions_named(app, session_id) == 1
