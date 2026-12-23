#!/usr/bin/env python3
"""Fill the SQLite stock catalog with Baostock's current industry labels."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

try:
    import baostock as bs
except ImportError as exc:  # pragma: no cover - depends on the local runtime
    raise SystemExit("缺少 baostock，请先安装：python3 -m pip install baostock") from exc


ROOT = Path(__file__).resolve().parent
DB = ROOT / "data" / "market.sqlite"


def main() -> int:
    if not DB.exists():
        raise SystemExit(f"database not found: {DB}")
    con = sqlite3.connect(DB, timeout=60)
    con.execute("PRAGMA busy_timeout=60000")
    try:
        symbols = {str(row[0]) for row in con.execute("SELECT symbol FROM stocks")}
        login = bs.login()
        if login.error_code != "0":
            raise SystemExit(f"baostock login failed: {login.error_msg}")
        try:
            result = bs.query_stock_industry()
            if result.error_code != "0":
                raise SystemExit(f"baostock industry query failed: {result.error_msg}")
            updates: list[tuple[str, str, str]] = []
            while result.next():
                row = result.get_row_data()
                if len(row) < 4 or "." not in row[1]:
                    continue
                symbol = row[1].split(".", 1)[1]
                industry = str(row[3] or "").strip()
                if symbol in symbols and industry:
                    # The source is a broad CSRC classification; keeping the
                    # same value in subindustry makes the requested filter
                    # useful without inventing finer labels.
                    updates.append((industry, industry, symbol))
        finally:
            bs.logout()
        con.executemany("UPDATE stocks SET industry=?, subindustry=? WHERE symbol=?", updates)
        meta = {
            "source": "baostock.query_stock_industry",
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "rows": len(updates),
            "classification": "证监会行业分类（同值作为子行业筛选）",
        }
        con.execute("INSERT OR REPLACE INTO meta(key,value) VALUES (?,?)", ("industry_update", json.dumps(meta, ensure_ascii=False)))
        con.commit()
        print(json.dumps({"updated": len(updates), "catalog": len(symbols), **meta}, ensure_ascii=False))
    finally:
        con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
