"""Citation units of orchestration runs on ai.message_citations.

An orchestration run that collects citations registers every unit its
sub-agents' tools show under one run-wide key, as an agent run does, and
stores them in ai.message_citations. A row now belongs to exactly one run:
an agent run (``run_id``) or an orchestration run (``orchestration_run_id``).

* ``orchestration_run_id`` is nullable, ON DELETE CASCADE like ``run_id``.
* ``run_id`` becomes nullable; the CHECK keeps exactly one of the two set.
  Both constraints are added NOT VALID and then validated, so existing rows
  are checked without blocking writes while they are read.
* A unique index on (orchestration_run_id, citation_key) gives orchestration
  rows the ON CONFLICT target agent rows have in UNIQUE (run_id,
  citation_key). NULLs are distinct, so agent rows never collide in it.

Every statement is idempotent: the test bootstrap replays this file
(tests/support/citation_schema.py).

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


def upgrade():
    op.execute(_LOCK_TIMEOUT)
    op.execute(
        "ALTER TABLE ai.message_citations ADD COLUMN IF NOT EXISTS orchestration_run_id UUID"
    )
    op.execute("ALTER TABLE ai.message_citations ALTER COLUMN run_id DROP NOT NULL")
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
        "ALTER TABLE ai.message_citations "
        "VALIDATE CONSTRAINT message_citations_orchestration_run_id_fkey"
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
    op.execute("ALTER TABLE ai.message_citations VALIDATE CONSTRAINT message_citations_one_run")
    op.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_message_citations_orchestration_run_key "
        "ON ai.message_citations (orchestration_run_id, citation_key)"
    )
    op.execute(_LOCK_TIMEOUT_DEFAULT)


def downgrade():
    op.execute(_LOCK_TIMEOUT)
    # The previous readers know agent runs only; drop the rows they cannot own
    # before the column that names their run.
    op.execute("DELETE FROM ai.message_citations WHERE orchestration_run_id IS NOT NULL")
    op.execute("DROP INDEX IF EXISTS ai.uq_message_citations_orchestration_run_key")
    op.execute(
        "ALTER TABLE ai.message_citations DROP CONSTRAINT IF EXISTS message_citations_one_run"
    )
    op.execute(
        "ALTER TABLE ai.message_citations "
        "DROP CONSTRAINT IF EXISTS message_citations_orchestration_run_id_fkey"
    )
    op.execute("ALTER TABLE ai.message_citations DROP COLUMN IF EXISTS orchestration_run_id")
    op.execute("ALTER TABLE ai.message_citations ALTER COLUMN run_id SET NOT NULL")
    op.execute(_LOCK_TIMEOUT_DEFAULT)
