"""Drop FIRECRAWL_API_BASE rows from ai.project_settings.

The Firecrawl endpoint is now read from the operator's FIRECRAWL_API_BASE env
var (services/external_api.firecrawl_api_base), not from project settings: the
platform's FIRECRAWL_API_KEY is sent to that address, so it must not be
tenant-chosen. A leftover row would be dead state -- the registry no longer
knows the key and nothing reads it -- so drop it, as 0024 did for the keys.

Before deleting, log a warning for any row that is not the Firecrawl cloud
default: that project sent the platform key to its own address, and the
operator should check the address and consider rotating the key. The log
line is the only record left once the row is gone.

Defensive: DELETE is a no-op where no project overrode the endpoint. The
downgrade is a no-op: the registry entry is gone, so a restored row would be
unreachable anyway.

Revision ID: 0035
Revises: 0034
Create Date: 2026-12-04
"""

import logging

import sqlalchemy as sa
from alembic import op

revision = "0035"
down_revision = "0034"
branch_labels = None
depends_on = None

logger = logging.getLogger("alembic.runtime.migration")

KEY = "FIRECRAWL_API_BASE"
DEFAULT = "https://api.firecrawl.dev/v1"


def upgrade():
    rows = (
        op.get_bind()
        .execute(
            sa.text("SELECT value FROM ai.project_settings WHERE key = :key"),
            {"key": KEY},
        )
        .fetchall()
    )
    for (value,) in rows:
        if (value or "").strip().rstrip("/") not in ("", DEFAULT):
            logger.warning(
                "%s was overridden to %r; the platform Firecrawl key was sent there. "
                "Check that address and consider rotating the key.",
                KEY,
                value,
            )
    op.execute(sa.text("DELETE FROM ai.project_settings WHERE key = :key").bindparams(key=KEY))


def downgrade():
    # Intentional no-op: see the module docstring.
    pass
