"""Migration 0036: citation units of orchestration runs on ai.message_citations.

Pins the SQL and which statements run outside the migration's transaction.
The store tier applies it to a real database through the test bootstrap
(tests/support/citation_schema.py) and the citation route tests.
"""

import pytest

from tests.support.citation_schema import captured_sql, load_migration


@pytest.fixture
def migration_0036():
    return load_migration("0036")


def _sql(step) -> str:
    return "\n".join(statement for statement, _ in captured_sql(step))


def test_follows_0035(migration_0036):
    assert (migration_0036.revision, migration_0036.down_revision) == ("0036", "0035")


def test_upgrade_lets_a_unit_belong_to_an_orchestration_run(migration_0036):
    sql = _sql(migration_0036.upgrade)
    assert "ADD COLUMN IF NOT EXISTS orchestration_run_id UUID" in sql
    assert "ALTER COLUMN run_id DROP NOT NULL" in sql
    assert "REFERENCES ai.orchestration_runs(id) ON DELETE CASCADE NOT VALID" in sql
    assert "CHECK (num_nonnulls(run_id, orchestration_run_id) = 1) NOT VALID" in sql
    assert "ON ai.message_citations (orchestration_run_id, citation_key)" in sql


def test_upgrade_adds_the_columns_naming_the_sub_agent(migration_0036):
    sql = _sql(migration_0036.upgrade)
    for column in ("agent_id UUID", "agent_name TEXT", "execution_id TEXT"):
        assert f"ALTER TABLE ai.message_citations ADD COLUMN IF NOT EXISTS {column}" in sql


def test_only_catalog_changes_run_in_the_migrations_transaction(migration_0036):
    """ACCESS EXCLUSIVE is held to the end of the transaction, so nothing in
    it may scan the table: the validations and the index build run in
    autocommit blocks, after every ALTER that changes the catalog."""
    statements = captured_sql(migration_0036.upgrade)
    in_transaction = "\n".join(sql for sql, autocommit in statements if not autocommit)
    outside = [sql for sql, autocommit in statements if autocommit]

    assert "VALIDATE CONSTRAINT" not in in_transaction
    assert "CREATE" not in in_transaction.replace("ADD COLUMN", "")
    assert in_transaction.count("NOT VALID") == 2
    assert [("VALIDATE CONSTRAINT" in sql) for sql in outside] == [True, True, False, False]
    assert "NOT i.indisvalid" in outside[2] and "DROP INDEX" in outside[2]
    assert outside[3].startswith("CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS")
    # Autocommit statements come last: entering the block commits the rest.
    flags = [autocommit for _, autocommit in statements]
    assert flags == sorted(flags)


def test_the_check_is_in_place_before_run_id_may_be_null(migration_0036):
    sql = _sql(migration_0036.upgrade)
    assert sql.index("ADD CONSTRAINT message_citations_one_run") < sql.index(
        "ALTER COLUMN run_id DROP NOT NULL"
    )


def test_upgrade_bounds_the_lock_wait_of_its_transaction(migration_0036):
    statements = captured_sql(migration_0036.upgrade)
    in_transaction = [sql for sql, autocommit in statements if not autocommit]
    assert in_transaction[0] == "SET LOCAL lock_timeout = '10s'"
    assert in_transaction[-1] == "SET LOCAL lock_timeout TO DEFAULT"


def test_downgrade_bounds_its_lock_wait(migration_0036):
    statements = captured_sql(migration_0036.downgrade)
    assert not any(autocommit for _, autocommit in statements)
    assert statements[0][0] == "SET LOCAL lock_timeout = '10s'"
    assert statements[-1][0] == "SET LOCAL lock_timeout TO DEFAULT"


def test_downgrade_drops_orchestration_units_first(migration_0036):
    sql = _sql(migration_0036.downgrade)
    assert sql.index("DELETE FROM ai.message_citations WHERE orchestration_run_id IS NOT NULL") < (
        sql.index("DROP COLUMN IF EXISTS orchestration_run_id")
    )
    assert "ALTER COLUMN run_id SET NOT NULL" in sql
    for column in ("agent_id", "agent_name", "execution_id"):
        assert f"DROP COLUMN IF EXISTS {column}" in sql
