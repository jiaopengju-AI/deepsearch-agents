"""
数据库后端抽象。

原项目只有 MySQL 一套工具，且直接拼 SQL。这里把“连接/查询”抽成后端：
- SQLiteBackend：本地零依赖，默认；
- MySQLBackend：保留原来的 MySQL 能力，作为可选后端；
- 两个后端都走同一套 SQLGuard 和返回结构。

这样 Agent 不需要知道底层是 SQLite 还是 MySQL，评测也可以在同一份
数据集上切换后端。
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Protocol

from app.config import get_settings
from app.tools.db.sql_guard import (
    SQLGuardError,
    validate_readonly_sql,
    validate_table_name,
)


@dataclass
class QueryResult:
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    sql: str = ""
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": self.columns,
            "rows": self.rows,
            "row_count": self.row_count,
            "truncated": self.truncated,
            "sql": self.sql,
            "note": self.note,
        }


class DBBackend(Protocol):
    dialect: str

    def list_tables(self) -> list[str]: ...

    def get_schema(self) -> dict[str, list[dict[str, Any]]]: ...

    def get_table_data(self, table_name: str, limit: int = 100) -> QueryResult: ...

    def execute(self, query: str, max_rows: int = 200) -> QueryResult: ...


def _json_safe(value: Any) -> Any:
    """把 date/datetime/Decimal/bytes 转成 JSON 可序列化类型。"""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


class SQLiteBackend:
    dialect = "sqlite"

    def __init__(self, db_path: str | Path, timeout_seconds: int = 10):
        self.db_path = Path(db_path)
        self.timeout_seconds = timeout_seconds
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"SQLite 数据库不存在：{self.db_path}。"
                "请先运行：uv run python scripts/init_local_db.py"
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=self.timeout_seconds)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        # 工具层只读；初始化脚本使用独立连接，不受影响
        conn.execute("PRAGMA query_only = ON")
        return conn

    def list_tables(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        return [row["name"] for row in rows]

    def get_schema(self) -> dict[str, list[dict[str, Any]]]:
        schema: dict[str, list[dict[str, Any]]] = {}
        with self._connect() as conn:
            for table in self.list_tables():
                rows = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
                schema[table] = [
                    {
                        "name": row["name"],
                        "type": row["type"],
                        "nullable": not bool(row["notnull"]),
                        "primary_key": bool(row["pk"]),
                    }
                    for row in rows
                ]
        return schema

    def _fetch(self, conn: sqlite3.Connection, sql: str, params: tuple = ()) -> QueryResult:
        deadline = time.monotonic() + self.timeout_seconds

        def _abort_if_timeout() -> int:
            return 1 if time.monotonic() > deadline else 0

        conn.set_progress_handler(_abort_if_timeout, 1000)
        try:
            cursor = conn.execute(sql, params)
            description = cursor.description
            if not description:
                return QueryResult(sql=sql, note="SQL 没有返回结果集")
            columns = [d[0] for d in description]
            rows = cursor.fetchall()
            return QueryResult(
                columns=columns,
                rows=[[_json_safe(v) for v in row] for row in rows],
                row_count=len(rows),
                sql=sql,
            )
        finally:
            conn.set_progress_handler(None, 0)

    def get_table_data(self, table_name: str, limit: int = 100) -> QueryResult:
        tables = self.list_tables()
        safe_table = validate_table_name(table_name, tables)
        limit = max(1, min(limit, 100))
        with self._connect() as conn:
            return self._fetch(
                conn,
                f'SELECT * FROM "{safe_table}" LIMIT ?',
                (limit,),
            )

    def execute(self, query: str, max_rows: int = 200) -> QueryResult:
        tables = self.list_tables()
        guard = validate_readonly_sql(
            query,
            dialect="sqlite",
            allowed_tables=tables,
            max_rows=max_rows,
        )
        with self._connect() as conn:
            result = self._fetch(conn, guard.sql)
        result.sql = guard.sql
        if result.row_count >= max_rows:
            result.truncated = True
            result.note = f"结果达到上限 {max_rows} 行，可能被截断"
        return result


class MySQLBackend:
    dialect = "mysql"

    def __init__(
        self,
        *,
        host: str,
        port: int,
        user: str,
        password: str,
        database: str,
        charset: str = "utf8mb4",
        collation: str = "utf8mb4_unicode_ci",
        sql_mode: str = "TRADITIONAL",
        timeout_seconds: int = 10,
    ):
        self.config = {
            "host": host,
            "port": port,
            "user": user,
            "password": password,
            "database": database,
            "charset": charset,
            "collation": collation,
            "autocommit": True,
            "sql_mode": sql_mode,
            "connection_timeout": timeout_seconds,
        }
        self.timeout_seconds = timeout_seconds

    def _connect(self):
        from mysql.connector import connect

        return connect(**self.config)

    def list_tables(self) -> list[str]:
        with self._connect() as conn:
            with conn.cursor() as cursor:
                cursor.execute("SHOW TABLES")
                return [row[0] for row in cursor.fetchall()]

    def get_schema(self) -> dict[str, list[dict[str, Any]]]:
        schema: dict[str, list[dict[str, Any]]] = {}
        with self._connect() as conn:
            with conn.cursor() as cursor:
                for table in self.list_tables():
                    cursor.execute(f"SHOW COLUMNS FROM `{table}`")
                    schema[table] = [
                        {
                            "name": row[0],
                            "type": row[1],
                            "nullable": row[2] == "YES",
                            "primary_key": row[3] == "PRI",
                        }
                        for row in cursor.fetchall()
                    ]
        return schema

    def _fetch(self, cursor, sql: str) -> QueryResult:
        # MySQL 5.7.8+ 支持 MAX_EXECUTION_TIME；失败则忽略
        try:
            cursor.execute(
                f"SET SESSION MAX_EXECUTION_TIME={self.timeout_seconds * 1000}"
            )
        except Exception:
            pass
        cursor.execute(sql)
        description = cursor.description
        if not description:
            return QueryResult(sql=sql, note="SQL 没有返回结果集")
        columns = [d[0] for d in description]
        rows = cursor.fetchall()
        return QueryResult(
            columns=columns,
            rows=[[_json_safe(v) for v in row] for row in rows],
            row_count=len(rows),
            sql=sql,
        )

    def get_table_data(self, table_name: str, limit: int = 100) -> QueryResult:
        tables = self.list_tables()
        safe_table = validate_table_name(table_name, tables)
        limit = max(1, min(limit, 100))
        with self._connect() as conn:
            with conn.cursor() as cursor:
                return self._fetch(cursor, f"SELECT * FROM `{safe_table}` LIMIT {limit}")

    def execute(self, query: str, max_rows: int = 200) -> QueryResult:
        tables = self.list_tables()
        guard = validate_readonly_sql(
            query,
            dialect="mysql",
            allowed_tables=tables,
            max_rows=max_rows,
        )
        with self._connect() as conn:
            with conn.cursor() as cursor:
                result = self._fetch(cursor, guard.sql)
        result.sql = guard.sql
        if result.row_count >= max_rows:
            result.truncated = True
            result.note = f"结果达到上限 {max_rows} 行，可能被截断"
        return result


@lru_cache(maxsize=1)
def get_backend() -> DBBackend:
    settings = get_settings()
    if settings.db_backend == "sqlite":
        return SQLiteBackend(
            settings.sqlite_path,
            timeout_seconds=settings.sql_timeout_seconds,
        )

    missing = [
        name
        for name, value in (
            ("MYSQL_USER", settings.mysql_user),
            ("MYSQL_PASSWORD", settings.mysql_password),
            ("MYSQL_DATABASE", settings.mysql_database),
        )
        if not value
    ]
    if missing:
        raise ValueError(f"MySQL 缺少配置：{', '.join(missing)}")

    return MySQLBackend(
        host=settings.mysql_host,
        port=settings.mysql_port,
        user=settings.mysql_user,
        password=settings.mysql_password,
        database=settings.mysql_database,
        charset=settings.mysql_charset,
        collation=settings.mysql_collation,
        sql_mode=settings.mysql_sql_mode,
        timeout_seconds=settings.sql_timeout_seconds,
    )
