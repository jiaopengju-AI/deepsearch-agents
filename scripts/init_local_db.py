"""
把 docker/mysql/mysql.sql 转成 SQLite 本地库。

为什么需要这个脚本
------------------
Windows 上 Docker 不一定能启动，本地 MySQL 也不一定已初始化。为了让项目
“零依赖跑起来”，我们用 SQLite 承载同一份教学业务数据（50 药品 / 150 库存 /
100 销售）。SQL 结构只做最小语法转换，不改变业务含义。

用法：
    uv run python scripts/init_local_db.py
    uv run python scripts/init_local_db.py --force
    uv run python scripts/init_local_db.py --backend mysql  # 只做检查，不导入
"""

from __future__ import annotations

import argparse
import re
import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SQL = PROJECT_ROOT / "docker" / "mysql" / "mysql.sql"
DEFAULT_OUT = PROJECT_ROOT / "data" / "local.db"


def mysql_to_sqlite(sql: str) -> str:
    """把教学用 MySQL DDL 转成 SQLite 可执行脚本。"""
    # 去掉整行注释；行内 `--` 注释 SQLite 也支持，保留
    lines = [line for line in sql.splitlines() if not line.lstrip().startswith("--")]
    text = "\n".join(lines)

    # 去掉只有 MySQL 需要的语句
    text = re.sub(r"(?is)SET\s+NAMES\s+[^;]+;", "", text)
    text = re.sub(r"(?is)CREATE\s+DATABASE.*?;", "", text)
    text = re.sub(r"(?is)USE\s+[^;]+;", "", text)

    # 类型与自增语法
    text = re.sub(
        r"\bINT\s+PRIMARY\s+KEY\s+AUTO_INCREMENT\b",
        "INTEGER PRIMARY KEY AUTOINCREMENT",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\bTIMESTAMP\s+DEFAULT\s+CURRENT_TIMESTAMP\s+ON\s+UPDATE\s+CURRENT_TIMESTAMP\b",
        "TIMESTAMP DEFAULT CURRENT_TIMESTAMP",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\bDECIMAL\s*\(\s*\d+\s*,\s*\d+\s*\)", "REAL", text, flags=re.IGNORECASE)
    text = re.sub(r"\bAUTO_INCREMENT\b", "AUTOINCREMENT", text, flags=re.IGNORECASE)

    # MySQL 表选项（如果有）
    text = re.sub(r"(?is)ENGINE\s*=\s*\w+[^;]*;", ";", text)

    return text.strip()


def init_sqlite(sql_path: Path, out_path: Path, force: bool) -> None:
    if out_path.exists() and not force:
        print(f"文件已存在：{out_path}")
        print("如需重建，请加 --force")
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    raw = sql_path.read_text(encoding="utf-8")
    converted = mysql_to_sqlite(raw)

    # 保留一份转换结果，方便学习者对比
    converted_path = out_path.with_suffix(".sqlite.sql")
    converted_path.write_text(converted, encoding="utf-8")

    conn = sqlite3.connect(str(out_path))
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(converted)
        conn.commit()

        print(f"已创建：{out_path}")
        print(f"转换脚本：{converted_path}")
        for table in ("drugs", "inventory", "sales_records"):
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            print(f"  {table:15s} {count:4d} 行")
    finally:
        conn.close()


def check_mysql() -> None:
    """可选：检查本地 MySQL 是否可连；不导入数据。"""
    sys.path.insert(0, str(PROJECT_ROOT))
    from app.config import get_settings
    from app.tools.db.backend import MySQLBackend

    s = get_settings()
    backend = MySQLBackend(
        host=s.mysql_host,
        port=s.mysql_port,
        user=s.mysql_user or "",
        password=s.mysql_password or "",
        database=s.mysql_database,
        charset=s.mysql_charset,
        collation=s.mysql_collation,
        sql_mode=s.mysql_sql_mode,
        timeout_seconds=s.sql_timeout_seconds,
    )
    print("MySQL 可用表：", backend.list_tables())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["sqlite", "mysql"], default="sqlite")
    parser.add_argument("--sql", type=Path, default=DEFAULT_SQL)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.backend == "mysql":
        check_mysql()
        return

    init_sqlite(args.sql, args.out, args.force)


if __name__ == "__main__":
    main()
