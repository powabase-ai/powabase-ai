"""Record which providers a run's caller supplied its own key for.

An agent or orchestration run may carry provider keys of its caller
(``provider_keys`` on the run request). The keys are never stored; the run row
records only the provider names, sorted, so an operator can tell a run made on
a caller's key from one made on the project's or the platform's key.

Nullable JSONB with no default and no backfill: NULL is a run with no caller
key, which every run written before this revision was.

Revision ID: 0037
Revises: 0036
Create Date: 2026-12-21
"""

from alembic import op

revision = "0037"
down_revision = "0036"
branch_labels = None
depends_on = None

_TABLES = ("ai.agent_runs", "ai.orchestration_runs")

# Each ALTER takes ACCESS EXCLUSIVE, and migrations run at start-up; bound the
# wait as 0033 does (a nullable column without a default rewrites nothing).
_LOCK_TIMEOUT = "SET LOCAL lock_timeout = '10s'"
_LOCK_TIMEOUT_DEFAULT = "SET LOCAL lock_timeout TO DEFAULT"


def upgrade():
    op.execute(_LOCK_TIMEOUT)
    for table in _TABLES:
        op.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS caller_key_providers JSONB")
    op.execute(_LOCK_TIMEOUT_DEFAULT)


def downgrade():
    op.execute(_LOCK_TIMEOUT)
    for table in _TABLES:
        op.execute(f"ALTER TABLE {table} DROP COLUMN IF EXISTS caller_key_providers")
    op.execute(_LOCK_TIMEOUT_DEFAULT)
