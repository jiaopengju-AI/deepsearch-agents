"""数据库工具包（v2）：SQLite/MySQL 后端 + SQL 安全 + 结构化返回。"""

from app.tools.db.backend import DBBackend, MySQLBackend, QueryResult, SQLiteBackend, get_backend
from app.tools.db.db_tools import execute_sql_query, get_table_data, list_sql_tables
from app.tools.db.sql_guard import SQLGuardError, validate_readonly_sql

__all__ = [
    "DBBackend",
    "MySQLBackend",
    "SQLiteBackend",
    "QueryResult",
    "get_backend",
    "execute_sql_query",
    "get_table_data",
    "list_sql_tables",
    "SQLGuardError",
    "validate_readonly_sql",
]
