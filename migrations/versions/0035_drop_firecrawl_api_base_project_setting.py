"""Drop FIRECRAWL_API_BASE rows from ai.project_settings.

The Firecrawl endpoint is now read from the operator's FIRECRAWL_API_BASE env
var (services/external_api.firecrawl_api_base), not from project settings: the
platform's FIRECRAWL_API_KEY is sent to that address, so it must not be
tenant-chosen. A leftover row would be dead state -- the registry no longer
knows the key and nothing reads it -- so drop it, as 0024 did for the keys.

Defensive: DELETE is a no-op where no project overrode the endpoint. The
downgrade is a no-op: the registry entry is gone, so a restored row would be
unreachable anyway.

Revision ID: 0035
Revises: 0034
Create Date: 2026-12-04
"""

from alembic import op

revision = "0035"
down_revision = "0034"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""
        DELETE FROM ai.project_settings
         WHERE key = 'FIRECRAWL_API_BASE';
    """)


def downgrade():
    # Intentional no-op: see the module docstring.
    pass
