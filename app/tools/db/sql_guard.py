"""
SQL 安全校验层。

为什么需要它
------------
原项目 `app/tools/db_tools.py` 直接把模型生成的 SQL 交给 cursor 执行，
只在注释里写“生产环境应限制 SELECT/SHOW”。这在教学里可以接受，但作为
实习项目会被追问：
- 模型生成 DROP/UPDATE 怎么办？
- 表名拼接能不能注入？
- 一条 SQL 查全表会不会拖垮数据库？
- 怎么限制返回行数和执行时间？

本模块用 sqlglot 做 AST 级校验，而不是正则黑名单：
1. 只允许单条语句；
2. 只允许 SELECT / SHOW / EXPLAIN / PRAGMA / DESCRIBE；
3. 禁止 DML/DDL 和危险函数；
4. 校验 FROM/JOIN 中的表名是否在白名单；
5. 没有 LIMIT 的 SELECT 自动加 LIMIT。

它既服务于 SQLite，也服务于 MySQL；方言通过参数传入。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError


class SQLGuardError(ValueError):
    """SQL 被安全策略拒绝。"""


@dataclass(frozen=True)
class GuardResult:
    sql: str
    tables: tuple[str, ...]
    limit_applied: bool


# 明确禁止的 AST 节点。正则黑名单容易被注释/大小写绕过，AST 更稳。
_FORBIDDEN_NODES: tuple[type[exp.Expression], ...] = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.TruncateTable,
    exp.Merge,
    exp.Grant,
    exp.Revoke,
    exp.Command,  # Command 会在 _validate_command 中单独放行 SHOW/EXPLAIN
)

# 即使被解析成 Select，也要在原文里拒绝的危险写法
_DANGEROUS_PATTERNS = (
    r"\binto\s+outfile\b",
    r"\binto\s+dumpfile\b",
    r"\bload_file\s*\(",
    r"\bload\s+data\b",
    r"\bxp_cmdshell\b",
    r"\bpg_sleep\s*\(",
    r"\bbenchmark\s*\(",
    r"\bsleep\s*\(",
)

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _strip_comments(sql: str) -> str:
    """去掉 SQL 注释，避免 `--` / `/* */` 绕过关键词检查。

    这里用一个小状态机而不是简单正则，避免把字符串里的 `--` 误删。
    """
    out: list[str] = []
    i = 0
    in_single = False
    in_double = False
    in_backtick = False
    length = len(sql)

    while i < length:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < length else ""

        if in_single:
            out.append(ch)
            if ch == "'" and nxt == "'":
                out.append(nxt)
                i += 2
                continue
            if ch == "'":
                in_single = False
            i += 1
            continue

        if in_double:
            out.append(ch)
            if ch == '"':
                in_double = False
            i += 1
            continue

        if in_backtick:
            out.append(ch)
            if ch == "`":
                in_backtick = False
            i += 1
            continue

        if ch == "'":
            in_single = True
            out.append(ch)
            i += 1
            continue
        if ch == '"':
            in_double = True
            out.append(ch)
            i += 1
            continue
        if ch == "`":
            in_backtick = True
            out.append(ch)
            i += 1
            continue

        if ch == "-" and nxt == "-":
            # 行注释：跳到换行
            i += 2
            while i < length and sql[i] not in "\r\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            # 块注释：跳到 */
            i += 2
            while i + 1 < length and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i += 2
            continue

        out.append(ch)
        i += 1

    return "".join(out).strip()


def _validate_command(sql: str) -> None:
    """放行只读的 SHOW / EXPLAIN / PRAGMA / DESCRIBE。"""
    head = sql.lstrip().split(None, 1)[0].upper() if sql.strip() else ""
    if head not in {"SHOW", "EXPLAIN", "PRAGMA", "DESCRIBE", "DESC"}:
        raise SQLGuardError(f"只允许只读 SQL，拒绝执行：{head or '空语句'}")


def _iter_tables(statement: exp.Expression) -> Iterable[str]:
    """收集真实表名，排除 CTE 别名。"""
    cte_names = {c.alias_or_name for c in statement.find_all(exp.CTE)}
    for table in statement.find_all(exp.Table):
        name = table.name
        if name and name not in cte_names:
            yield name


def validate_readonly_sql(
    sql: str,
    *,
    dialect: str = "sqlite",
    allowed_tables: Iterable[str] | None = None,
    max_rows: int = 200,
) -> GuardResult:
    """校验并规范化一条只读 SQL。

    :param sql: 模型生成的 SQL
    :param dialect: sqlite / mysql
    :param allowed_tables: 允许访问的表；None 表示不校验表名
    :param max_rows: SELECT 没有 LIMIT 时自动追加的行数上限
    :return: GuardResult
    :raises SQLGuardError: 违反安全策略
    """
    cleaned = _strip_comments(sql)
    if not cleaned:
        raise SQLGuardError("SQL 为空")

    lowered = cleaned.lower()
    for pattern in _DANGEROUS_PATTERNS:
        if re.search(pattern, lowered):
            raise SQLGuardError("SQL 包含被禁止的危险函数/写法")

    try:
        statements = sqlglot.parse(cleaned, read=dialect)
    except ParseError as exc:
        raise SQLGuardError(f"SQL 解析失败：{exc}") from exc

    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        raise SQLGuardError(f"只允许执行单条 SQL，实际解析到 {len(statements)} 条")

    statement = statements[0]

    # SHOW / EXPLAIN 在不同方言下可能是 Command / Show / Describe / Pragma，
    # 这些都属于只读元数据查询，单独放行。
    if isinstance(statement, (exp.Show, exp.Describe, exp.Pragma)):
        return GuardResult(sql=cleaned, tables=(), limit_applied=False)

    if isinstance(statement, exp.Command):
        _validate_command(cleaned)
        return GuardResult(sql=cleaned, tables=(), limit_applied=False)

    if not isinstance(statement, exp.Select):
        raise SQLGuardError(f"只允许 SELECT/SHOW/EXPLAIN，实际为 {type(statement).__name__}")

    # 遍历 AST，拒绝任何写操作节点
    for node in statement.walk():
        if isinstance(node, _FORBIDDEN_NODES):
            raise SQLGuardError(f"SQL 包含被禁止的操作：{type(node).__name__}")

    tables = tuple(sorted(set(_iter_tables(statement))))
    if allowed_tables is not None:
        allowed = {t.lower() for t in allowed_tables}
        for table in tables:
            if not _IDENTIFIER_RE.match(table):
                raise SQLGuardError(f"非法表名：{table}")
            if table.lower() not in allowed:
                raise SQLGuardError(f"表 `{table}` 不在白名单中")

    limit_applied = False
    if statement.args.get("limit") is None:
        statement = statement.limit(max_rows)
        limit_applied = True

    return GuardResult(
        sql=statement.sql(dialect=dialect),
        tables=tables,
        limit_applied=limit_applied,
    )


def validate_table_name(table_name: str, allowed_tables: Iterable[str]) -> str:
    """校验单表名，供 get_table_data 这类固定查询使用。"""
    name = (table_name or "").strip()
    if not _IDENTIFIER_RE.match(name):
        raise SQLGuardError(f"非法表名：{table_name!r}")
    allowed = {t.lower() for t in allowed_tables}
    if name.lower() not in allowed:
        raise SQLGuardError(f"表 `{name}` 不在白名单中")
    return name
