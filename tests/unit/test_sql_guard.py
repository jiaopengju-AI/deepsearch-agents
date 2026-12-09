import pytest

from app.tools.db.sql_guard import SQLGuardError, validate_readonly_sql


def test_select_gets_limit():
    result = validate_readonly_sql(
        "SELECT * FROM drugs",
        dialect="sqlite",
        allowed_tables=["drugs"],
        max_rows=50,
    )
    assert "LIMIT 50" in result.sql
    assert result.limit_applied is True
    assert result.tables == ("drugs",)


def test_existing_limit_is_kept():
    result = validate_readonly_sql(
        "SELECT * FROM drugs LIMIT 5",
        dialect="sqlite",
        allowed_tables=["drugs"],
        max_rows=50,
    )
    assert result.limit_applied is False


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE drugs",
        "UPDATE drugs SET brand_name='x'",
        "DELETE FROM drugs",
        "SELECT * FROM drugs; DROP TABLE drugs",
        "SELECT * FROM drugs INTO OUTFILE '/tmp/x'",
    ],
)
def test_dangerous_sql_blocked(sql):
    with pytest.raises(SQLGuardError):
        validate_readonly_sql(sql, dialect="sqlite", allowed_tables=["drugs"])


def test_table_allowlist():
    with pytest.raises(SQLGuardError):
        validate_readonly_sql(
            "SELECT * FROM secret",
            dialect="sqlite",
            allowed_tables=["drugs"],
        )


def test_cte_alias_not_treated_as_table():
    result = validate_readonly_sql(
        "WITH x AS (SELECT * FROM drugs) SELECT * FROM x",
        dialect="sqlite",
        allowed_tables=["drugs"],
        max_rows=10,
    )
    assert result.tables == ("drugs",)


def test_show_allowed():
    result = validate_readonly_sql(
        "SHOW TABLES",
        dialect="mysql",
        allowed_tables=None,
    )
    assert result.sql.upper().startswith("SHOW")
