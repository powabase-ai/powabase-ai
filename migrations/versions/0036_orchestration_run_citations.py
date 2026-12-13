"""Citation units of orchestration runs on ai.message_citations.

An orchestration run that collects citations registers every unit its
sub-agents' tools show under one run-wide key, as an agent run does, and
stores them in ai.message_citations. A row now belongs to exactly one run:
an agent run (``run_id``) or an orchestration run (``orchestration_run_id``).

* ``orchestration_run_id`` is nullable, ON DELETE CASCADE like ``run_id``.
* ``run_id`` becomes nullable; the CHECK keeps exactly one of the two set.
* ``agent_id``, ``agent_name`` and ``execution_id`` (nullable, no foreign
  key) say which sub-agent showed an orchestration run's unit, and in which
  of its executions. Agent runs leave them NULL.
* A unique index on (orchestration_run_id, citation_key) gives orchestration
  rows the ON CONFLICT target agent rows have in UNIQUE (run_id,
  citation_key). NULLs are distinct, so agent rows never collide in it.

Locking. migrations/env.py runs an upgrade in one transaction, and every
ALTER TABLE takes ACCESS EXCLUSIVE on ai.message_citations until that
transaction ends. The table holds every unit of every run and can be large,
so the transaction makes catalog changes only: the columns, DROP NOT NULL,
and both constraints added NOT VALID, which checks new rows at once and
scans nothing. What scans the table runs afterwards in autocommit blocks,
each statement its own transaction, as migrations 0019 and 0022 build their
indexes: the two VALIDATE CONSTRAINT take SHARE UPDATE EXCLUSIVE and the
index is built CONCURRENTLY, so reads and writes of the table go on while
they scan it. They wait without a lock_timeout: a statement waiting for one
of these locks holds back other schema changes and VACUUM, not queries.

Entering the first autocommit block commits the catalog changes; the
revision is stamped only after the last statement. A start-up that stops in
between runs the whole upgrade again, and every statement is idempotent
(the test bootstrap replays this file too, tests/support/citation_schema.py).
A CREATE INDEX CONCURRENTLY that fails leaves an INVALID index, which IF NOT
EXISTS would keep and ON CONFLICT cannot use, so an invalid one is dropped
before the index is built.

Revision ID: 0036
Revises: 0035
Create Date: 2026-12-14
"""

from alembic import op

revision = "0036"
down_revision = "0035"
branch_labels = None
depends_on = None

# Each ALTER takes a strong lock, and migrations run at start-up; see 0033
# for why the wait is bounded.
_LOCK_TIMEOUT = "SET LOCAL lock_timeout = '10s'"
_LOCK_TIMEOUT_DEFAULT = "SET LOCAL lock_timeout TO DEFAULT"

_INDEX = "uq_message_citations_orchestration_run_key"


def upgrade():
    # 1. Catalog changes only, in the migration's transaction.
    op.execute(_LOCK_TIMEOUT)
    op.execute(
        "ALTER TABLE ai.message_citations ADD COLUMN IF NOT EXISTS orchestration_run_id UUID"
    )
    for column in ("agent_id UUID", "agent_name TEXT", "execution_id TEXT"):
        op.execute(f"ALTER TABLE ai.message_citations ADD COLUMN IF NOT EXISTS {column}")
    op.execute(
        """
        DO $$ BEGIN
            ALTER TABLE ai.message_citations
                ADD CONSTRAINT message_citations_orchestration_run_id_fkey
                FOREIGN KEY (orchestration_run_id)
                REFERENCES ai.orchestration_runs(id) ON DELETE CASCADE NOT VALID;
        EXCEPTION WHEN duplicate_object THEN NULL;
        END $$
        """
    )
    op.execute(
        """
        DO $$ BEGIN
            ALTER TABLE ai.message_citations
                ADD CONSTRAINT message_citations_one_run
                CHECK (num_nonnulls(run_id, orchestration_run_id) = 1) NOT VALID;
        EXCEPTION WHEN duplicate_object THEN NULL;
        END $$
        """
    )
    op.execute("ALTER TABLE ai.message_citations ALTER COLUMN run_id DROP NOT NULL")
    op.execute(_LOCK_TIMEOUT_DEFAULT)

    # 2. The scans, each in its own transaction, under locks that let reads
    #    and writes of the table go on.
    with op.get_context().autocommit_block():
        op.execute(
            "ALTER TABLE ai.message_citations "
            "VALIDATE CONSTRAINT message_citations_orchestration_run_id_fkey"
        )
        op.execute(
            "ALTER TABLE ai.message_citations VALIDATE CONSTRAINT message_citations_one_run"
        )
        op.execute(
            f"""
            DO $$ BEGIN
                IF EXISTS (
                    SELECT 1 FROM pg_index i
                    JOIN pg_class c ON c.oid = i.indexrelid
                    JOIN pg_namespace n ON n.oid = c.relnamespace
                    WHERE n.nspname = 'ai' AND c.relname = '{_INDEX}' AND NOT i.indisvalid
                ) THEN
                    -- The one strong lock outside the transaction above.
                    PERFORM set_config('lock_timeout', '10s', true);
                    DROP INDEX ai.{_INDEX};
                END IF;
            END $$
            """
        )
        op.execute(
            f"CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS {_INDEX} "
            "ON ai.message_citations (orchestration_run_id, citation_key)"
        )


def downgrade():
    op.execute(_LOCK_TIMEOUT)
    # The previous readers know agent runs only; drop the rows they cannot own
    # before the column that names their run.
    op.execute("DELETE FROM ai.message_citations WHERE orchestration_run_id IS NOT NULL")
    op.execute(f"DROP INDEX IF EXISTS ai.{_INDEX}")
    op.execute(
        "ALTER TABLE ai.message_citations DROP CONSTRAINT IF EXISTS message_citations_one_run"
    )
    op.execute(
        "ALTER TABLE ai.message_citations "
        "DROP CONSTRAINT IF EXISTS message_citations_orchestration_run_id_fkey"
    )
    op.execute("ALTER TABLE ai.message_citations DROP COLUMN IF EXISTS orchestration_run_id")
    for column in ("agent_id", "agent_name", "execution_id"):
        op.execute(f"ALTER TABLE ai.message_citations DROP COLUMN IF EXISTS {column}")
    op.execute("ALTER TABLE ai.message_citations ALTER COLUMN run_id SET NOT NULL")
    op.execute(_LOCK_TIMEOUT_DEFAULT)
