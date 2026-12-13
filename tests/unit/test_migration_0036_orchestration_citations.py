"""Migration 0036: citation units of orchestration runs on ai.message_citations.

Pins the SQL. The store tier applies it to a real database through the test
bootstrap (tests/support/citation_schema.py) and the citation route tests.
"""

import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.fixture
def migration_0036():
    versions = Path(__file__).resolve().parents[2] / "migrations" / "versions"
    [path] = versions.glob("0036_*.py")
    spec = importlib.util.spec_from_file_location("mig_0036", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _captured_sql(fn) -> str:
    captured: list[str] = []
    with patch("alembic.op.execute", side_effect=lambda sql, *a, **k: captured.append(str(sql))):
        fn()
    return "\n".join(captured)


def test_follows_0035(migration_0036):
    assert (migration_0036.revision, migration_0036.down_revision) == ("0036", "0035")


def test_upgrade_lets_a_unit_belong_to_an_orchestration_run(migration_0036):
    sql = _captured_sql(migration_0036.upgrade)
    assert "ADD COLUMN IF NOT EXISTS orchestration_run_id UUID" in sql
    assert "ALTER COLUMN run_id DROP NOT NULL" in sql
    assert "REFERENCES ai.orchestration_runs(id) ON DELETE CASCADE NOT VALID" in sql
    assert "CHECK (num_nonnulls(run_id, orchestration_run_id) = 1) NOT VALID" in sql
    assert "ON ai.message_citations (orchestration_run_id, citation_key)" in sql


@pytest.mark.parametrize("step", ["upgrade", "downgrade"])
def test_bounds_its_lock_wait(migration_0036, step):
    sql = _captured_sql(getattr(migration_0036, step)).splitlines()
    assert sql[0] == "SET LOCAL lock_timeout = '10s'"
    assert sql[-1] == "SET LOCAL lock_timeout TO DEFAULT"


def test_downgrade_drops_orchestration_units_first(migration_0036):
    sql = _captured_sql(migration_0036.downgrade)
    assert sql.index("DELETE FROM ai.message_citations WHERE orchestration_run_id IS NOT NULL") < (
        sql.index("DROP COLUMN IF EXISTS orchestration_run_id")
    )
    assert "ALTER COLUMN run_id SET NOT NULL" in sql
