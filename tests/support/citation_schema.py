"""Build ai.message_citations the way a deployed database has it.

The test bootstrap creates tables from the ORM, and message_citations has no
ORM model. Deployments get it from the base schema plus migrations 0009 and
0034 (and 0036 for orchestration runs), so this replays those migrations'
SQL. Every statement is idempotent (IF NOT EXISTS), so a reused test database
is upgraded in place.

A statement a migration runs in an ``autocommit_block()`` (CREATE INDEX
CONCURRENTLY cannot run inside a transaction) is replayed on an autocommit
connection, after the statements before it are committed, as Alembic does.
"""

import importlib.util
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from sqlalchemy import text

_VERSIONS = Path(__file__).resolve().parents[2] / "migrations" / "versions"


def load_migration(prefix: str):
    [path] = _VERSIONS.glob(f"{prefix}_*.py")
    spec = importlib.util.spec_from_file_location(f"mig_{prefix}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def captured_sql(step) -> list[tuple[str, bool]]:
    """The statements ``step`` (a migration's upgrade or downgrade) executes,
    in order, each with whether it runs in an ``autocommit_block()``."""
    captured: list[tuple[str, bool]] = []
    in_autocommit = [False]

    class _Context:
        @contextmanager
        def autocommit_block(self):
            in_autocommit[0] = True
            try:
                yield
            finally:
                in_autocommit[0] = False

    with (
        patch(
            "alembic.op.execute",
            side_effect=lambda sql, *a, **k: captured.append((str(sql), in_autocommit[0])),
        ),
        patch("alembic.op.get_context", return_value=_Context()),
    ):
        step()
    return captured


def ensure_citation_schema(session) -> None:
    for prefix in ("0009", "0034", "0036"):
        for statement, autocommit in captured_sql(load_migration(prefix).upgrade):
            if not autocommit:
                session.execute(text(statement))
                continue
            session.commit()
            with session.get_bind().connect() as connection:
                connection.execution_options(isolation_level="AUTOCOMMIT").execute(text(statement))
    session.commit()
