"""StorageError folds into the single attempts bound; no self.retry once claimed.

Also, against Postgres, the give-up write for a row whose task failed before
its claim (_retry_unclaimed / _fail_unclaimed_pending)."""
import uuid

import pytest
from sqlalchemy import text

from agentic_project_service.db import db


def _seed_indexing(app, kb_id, owner, attempts):
    src_id, is_id = str(uuid.uuid4()), str(uuid.uuid4())
    with app.app_context():
        db.session.execute(
            text("""INSERT INTO ai.sources (id, name, file_type, storage_path, extraction_status)
                    VALUES (:id, 's', 'application/pdf', 'sources/s.pdf', 'extracted')"""),
            {"id": src_id},
        )
        db.session.execute(
            text("""INSERT INTO ai.indexed_sources
                    (id, knowledge_base_id, source_id, index_status, celery_task_id, attempts)
                    VALUES (:id, :kb, :src, 'indexing', :owner, :att)"""),
            {"id": is_id, "kb": kb_id, "src": src_id, "owner": owner, "att": attempts},
        )
        db.session.commit()
    return src_id, is_id


def test_storage_error_under_bound_resets_to_pending_and_redispatches(
    app, test_knowledge_base, mocker
):
    from agentic_project_service.tasks import indexing

    src_id, is_id = _seed_indexing(app, test_knowledge_base["id"], "owner-B", attempts=1)
    redispatch = mocker.patch.object(indexing.index_source, "delay")

    with app.app_context():
        indexing._handle_storage_error(
            knowledge_base_id=test_knowledge_base["id"], source_id=src_id,
            indexed_source_id=is_id, task_id="owner-B", provider_keys={},
        )
        row = db.session.execute(
            text("SELECT index_status FROM ai.indexed_sources WHERE id = :id"),
            {"id": is_id},
        ).fetchone()

    assert row.index_status == "pending"   # attempts (1) < MAX (3): retry
    redispatch.assert_called_once()


def test_storage_error_at_bound_marks_failed(app, test_knowledge_base, mocker):
    from agentic_project_service.tasks import indexing

    src_id, is_id = _seed_indexing(
        app, test_knowledge_base["id"], "owner-B", attempts=indexing.MAX_ATTEMPTS
    )
    redispatch = mocker.patch.object(indexing.index_source, "delay")

    with app.app_context():
        indexing._handle_storage_error(
            knowledge_base_id=test_knowledge_base["id"], source_id=src_id,
            indexed_source_id=is_id, task_id="owner-B", provider_keys={},
        )
        row = db.session.execute(
            text("SELECT index_status FROM ai.indexed_sources WHERE id = :id"),
            {"id": is_id},
        ).fetchone()

    assert row.index_status == "failed"    # attempts == MAX: terminal
    redispatch.assert_not_called()


def test_storage_error_and_worker_death_share_one_bound(app, test_knowledge_base, mocker):
    """Interleaved StorageError + worker-death consume ONE counter, not two.

    Before this change Celery's own max_retries ran alongside the reconciler's
    re-dispatch, so a row could execute up to max_retries + MAX_ATTEMPTS times.
    With the single `attempts` bound, total executions stay <= MAX_ATTEMPTS
    however the earlier deaths were caused.
    """
    from agentic_project_service.tasks import indexing

    # attempts=1 already consumed by a simulated worker-death (OOM: the row was
    # claimed, the process died, the reconciler reset it to 'pending').
    src_id, is_id = _seed_indexing(app, test_knowledge_base["id"], "owner-B", attempts=1)
    redispatch = mocker.patch.object(indexing.index_source, "delay")

    # Now a *different* failure mode on the same row, MAX_ATTEMPTS-1 more times.
    with app.app_context():
        for _ in range(indexing.MAX_ATTEMPTS - 1):
            db.session.execute(
                text("""UPDATE ai.indexed_sources
                        SET attempts = attempts + 1, celery_task_id = 'owner-B'
                        WHERE id = :id"""),
                {"id": is_id},
            )
            db.session.commit()
            indexing._handle_storage_error(
                knowledge_base_id=test_knowledge_base["id"], source_id=src_id,
                indexed_source_id=is_id, task_id="owner-B", provider_keys={},
            )
        row = db.session.execute(
            text("SELECT index_status, attempts FROM ai.indexed_sources WHERE id = :id"),
            {"id": is_id},
        ).fetchone()

    assert row.index_status == "failed"          # terminal, not looping
    assert row.attempts <= indexing.MAX_ATTEMPTS  # ONE counter, not two
    # The final at-bound call must not re-dispatch; earlier under-bound ones may.
    assert redispatch.call_count < indexing.MAX_ATTEMPTS


def test_storage_error_retries_via_delay_not_celery_retry(app, test_knowledge_base, mocker):
    """The retry goes through .delay(), NOT self.retry — one counter, not two.

    The earlier version of this test asserted only ``retry.assert_not_called()``.
    That cannot fail from anything being broken: it passes just as well when
    _handle_storage_error does nothing at all, which is exactly what a mutation
    run showed (handler gutted -> its three siblings failed, this one passed).
    A negative assertion needs a positive beside it, or it is not evidence.

    So assert the whole disposition: the retry happened, and it happened
    through the path that shares the ``attempts`` budget. self.retry would be a
    second counter Celery increments independently, which is what allowed a row
    to execute max_retries + MAX_ATTEMPTS times before this change.
    """
    from agentic_project_service.tasks import indexing

    src_id, is_id = _seed_indexing(app, test_knowledge_base["id"], "owner-B", attempts=1)
    retry = mocker.patch.object(indexing.index_source, "retry")
    delay = mocker.patch.object(indexing.index_source, "delay")

    with app.app_context():
        indexing._handle_storage_error(
            knowledge_base_id=test_knowledge_base["id"], source_id=src_id,
            indexed_source_id=is_id, task_id="owner-B", provider_keys={},
        )
        row = db.session.execute(
            text("SELECT index_status FROM ai.indexed_sources WHERE id = :id"),
            {"id": is_id},
        ).fetchone()

    delay.assert_called_once()          # a retry DID happen ...
    retry.assert_not_called()           # ... and not through Celery's own counter
    assert row.index_status == "pending"  # ... leaving the row claimable again


def test_a_requeue_with_a_countdown_is_delayed_and_keeps_every_argument(
    app, test_knowledge_base, mocker
):
    """A lock conflict or a move race requeues after a short delay, so a
    conflict that clears in seconds does not spend every attempt at once."""
    from agentic_project_service.tasks import indexing

    src_id, is_id = _seed_indexing(app, test_knowledge_base["id"], "owner-B", attempts=1)
    delay = mocker.patch.object(indexing.index_source, "delay")
    apply_async = mocker.patch.object(indexing.index_source, "apply_async")

    with app.app_context():
        indexing._handle_storage_error(
            knowledge_base_id=test_knowledge_base["id"], source_id=src_id,
            indexed_source_id=is_id, task_id="owner-B", provider_keys={"openai": "k"},
            idempotency_action="indexing", idempotency_parts=["a"], countdown=10,
        )
        row = db.session.execute(
            text("SELECT index_status FROM ai.indexed_sources WHERE id = :id"),
            {"id": is_id},
        ).fetchone()

    delay.assert_not_called()
    apply_async.assert_called_once_with(
        args=[test_knowledge_base["id"], src_id],
        kwargs={
            "indexed_source_id": is_id,
            "provider_keys": {"openai": "k"},
            "idempotency_action": "indexing",
            "idempotency_parts": ["a"],
        },
        countdown=10,
    )
    assert row.index_status == "pending"


# ---------------------------------------------------------------------------
# A row whose task failed before its claim (_retry_unclaimed): the give-up
# write, against Postgres.
# ---------------------------------------------------------------------------


def _seed(app, kb_id, status, *, dispatched_ago_seconds=3600, attempts=0):
    src_id, is_id = str(uuid.uuid4()), str(uuid.uuid4())
    with app.app_context():
        db.session.execute(
            text("""INSERT INTO ai.sources (id, name, file_type, storage_path, extraction_status)
                    VALUES (:id, 's', 'application/pdf', 'sources/s.pdf', 'extracted')"""),
            {"id": src_id},
        )
        db.session.execute(
            text("""INSERT INTO ai.indexed_sources
                    (id, knowledge_base_id, source_id, index_status, attempts, last_dispatched_at)
                    VALUES (:id, :kb, :src, :st, :att,
                            NOW() - make_interval(secs => :ago))"""),
            {
                "id": is_id,
                "kb": kb_id,
                "src": src_id,
                "st": status,
                "att": attempts,
                "ago": dispatched_ago_seconds,
            },
        )
        db.session.commit()
    return src_id, is_id


def _row(app, is_id):
    """Read back through a fresh connection: proves the write committed."""
    with app.app_context(), db.engine.connect() as conn:
        return conn.execute(
            text(
                "SELECT index_status, error_message, attempts "
                "FROM ai.indexed_sources WHERE id = :id"
            ),
            {"id": is_id},
        ).fetchone()


def test_give_up_fails_a_pending_row(app, test_knowledge_base):
    from agentic_project_service.tasks import indexing

    _, is_id = _seed(app, test_knowledge_base["id"], "pending")
    with app.app_context():
        assert indexing._fail_unclaimed_pending(is_id, "could not start") == 1
    row = _row(app, is_id)
    assert (row.index_status, row.error_message) == ("failed", "could not start")


@pytest.mark.parametrize("status", ["indexing", "indexed", "cancelled", "failed"])
def test_give_up_leaves_a_row_that_moved_on(app, test_knowledge_base, status):
    """Claimed by a sibling, finished, cancelled or already failed: not this
    chain's to write."""
    from agentic_project_service.tasks import indexing

    _, is_id = _seed(app, test_knowledge_base["id"], status)
    with app.app_context():
        assert indexing._fail_unclaimed_pending(is_id, "could not start") == 0
    assert _row(app, is_id).index_status == status


def test_give_up_leaves_a_row_dispatched_again_recently(app, test_knowledge_base):
    """A re-index resets the row to 'pending' with no status predicate and sends a
    fresh task; the chain that gives up meanwhile must not fail it under that task."""
    from agentic_project_service.tasks import indexing

    _, is_id = _seed(app, test_knowledge_base["id"], "pending", dispatched_ago_seconds=5)
    with app.app_context():
        assert indexing._fail_unclaimed_pending(is_id, "could not start") == 0
    assert _row(app, is_id).index_status == "pending"


def test_the_task_rolls_back_then_fails_the_row_spending_no_attempt(
    app, test_knowledge_base, mocker
):
    """The full path: the claim's statement aborts the transaction and the claim
    raises a lock timeout on the last retry. The handler rolls back before its
    write (else the write would fail on the aborted transaction), fails the row,
    and leaves attempts at 0: nothing was claimed."""
    from sqlalchemy.exc import DBAPIError, OperationalError

    from agentic_project_service.tasks import indexing

    src_id, is_id = _seed(app, test_knowledge_base["id"], "pending")

    class _Orig(Exception):
        sqlstate = "55P03"

    def _claim(*_a):
        with pytest.raises(DBAPIError):
            db.session.execute(text("SELECT 1/0"))  # leaves the transaction aborted
        raise OperationalError("UPDATE ai.indexed_sources ...", {}, _Orig("lock timeout"))

    mocker.patch.object(indexing, "_claim_indexed_source", side_effect=_claim)
    retry = mocker.patch.object(indexing.index_source, "retry")

    with app.app_context():
        indexing.index_source.push_request(retries=indexing.PRECLAIM_CONFLICT_MAX_RETRIES)
        try:
            out = indexing.index_source.run(
                test_knowledge_base["id"], src_id, indexed_source_id=is_id
            )
        finally:
            indexing.index_source.pop_request()

    retry.assert_not_called()
    assert out["status"] == "error"
    row = _row(app, is_id)
    assert row.index_status == "failed"
    assert "SQLSTATE 55P03" in row.error_message
    assert row.attempts == 0
