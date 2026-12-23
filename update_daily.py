#!/usr/bin/env python3
"""Append verified, individually dated post-close quotes; never overwrite history."""
from __future__ import annotations

import argparse
import json
import math
import re
import os
import sqlite3
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from public_tencent_snapshot import public_snapshot

ROOT = Path(__file__).resolve().parent
DB = ROOT / "data" / "market.sqlite"
CLI = os.environ.get("HITHINK_FINANCE", "hithink-finance")


def catalogue_rows(con, identities):
    """Validate evidence-bound identities; existing names/classifications stay intact."""
    known = dict(con.execute("SELECT symbol,exchange FROM stocks"))
    rows = {}
    prefixes = {"SSE": "sh", "SZSE": "sz", "BSE": "bj"}
    for item in identities:
        symbol, name, exchange = item.get("symbol"), item.get("name"), item.get("exchange")
        if (not isinstance(symbol, str) or not re.fullmatch(r"[0-9]{6}", symbol)
                or not isinstance(name, str) or not name.strip() or exchange not in prefixes
                or item.get("provider_code") != prefixes[exchange] + symbol):
            raise ValueError("unverified catalogue identity")
        row = (symbol, name.strip(), item.get("industry"), item.get("subindustry"), exchange)
        if symbol in rows and rows[symbol] != row:
            raise ValueError("conflicting catalogue identities")
        if symbol in known and known[symbol] != exchange:
            raise ValueError("catalogue exchange conflict")
        rows[symbol] = row
    return [row for symbol, row in sorted(rows.items()) if symbol not in known]


def load_codes(con: sqlite3.Connection) -> list[str]:
    rows = con.execute("SELECT symbol,exchange FROM stocks ORDER BY symbol").fetchall()
    suffix = {"SSE": ".SH", "SZSE": ".SZ", "BSE": ".BJ"}
    return [f"{symbol}{suffix.get(exchange, '')}" for symbol, exchange in rows if suffix.get(exchange)]


def remote_codes(timeout: int) -> list[str]:
    """Use the provider's current catalog so delisted/unknown local codes do
    not make an otherwise valid snapshot batch fail."""
    cmd = [CLI, "symbol", "list", "--exchange", "SH,SZ,BJ", "--asset-type", "a-share",
           "--limit", "10000", "--format", "json", "--no-color", "--source", "remote"]
    completed = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)
    if completed.returncode != 0:
        raise RuntimeError("hithink-finance symbol list failed")
    envelope = json.loads(completed.stdout)
    items = (envelope.get("data") or {}).get("item") or []
    codes = [str(item.get("thscode")) for item in items if item.get("thscode")]
    if not envelope.get("ok") or (envelope.get("meta") or {}).get("truncated") or not codes or len(codes) != len(set(codes)):
        raise RuntimeError("provider returned no current A-share symbols")
    return codes


def _ticker(value) -> str:
    raw = str(value or "")
    if not re.fullmatch(r"[0-9]{6}", raw):
        raise ValueError("invalid snapshot ticker")
    return raw


def main() -> int:
    parser = argparse.ArgumentParser(description="更新本地 A 股日线库")
    parser.add_argument("--db", default=str(DB)); parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", type=Path, help="保存本次实际原始报价和逐股核验结果")
    args = parser.parse_args()
    db = Path(args.db)
    if not db.exists(): raise SystemExit(f"database not found: {db}")
    con = sqlite3.connect(db, timeout=60)
    con.execute("PRAGMA busy_timeout=60000")
    try:
        known = dict(con.execute("SELECT symbol,exchange FROM stocks"))
        try:
            remote = remote_codes(args.timeout)
            codes = sorted(set(remote + load_codes(con)))
            catalog_source = "hithink-finance symbol list plus local history"
        except Exception as exc:
            codes = load_codes(con)
            catalog_source = "local stocks fallback"
            print(json.dumps({"catalogue_unavailable": type(exc).__name__, "scope": "local known codes"}))
        # Raw per-security dates plus an independent market clock, rather than
        # the wrapper timestamp of an undated snapshot, prove a closed day.
        envelope = public_snapshot(codes, args.timeout)
        date = (envelope.get("data") or {}).get("trading_date")
        meta, data = envelope.get("meta") or {}, envelope.get("data") or {}
        now = datetime.now(ZoneInfo("Asia/Shanghai"))
        capture = args.report or db.parent / "daily-updates" / (now.strftime("%Y%m%d-%H%M%S-%f") + ".json")
        if capture.suffix != ".json" or capture.resolve() == db.resolve():
            raise ValueError("capture report requires a separate .json path")
        capture.parent.mkdir(parents=True, exist_ok=True)
        capture.write_text(json.dumps({"requested_codes": codes, "catalog_source": catalog_source,
                                       "response": envelope}, ensure_ascii=False))
        if not envelope.get("ok") or meta.get("truncated") or meta.get("errors"):
            raise RuntimeError("snapshot capture incomplete; database and metadata unchanged")
        trade_day = datetime.strptime(date, "%Y-%m-%d").date()
        if trade_day > now.date() or trade_day.weekday() >= 5 or (trade_day == now.date() and now.hour < 15):
            raise RuntimeError("snapshot trading date is not already closed")
        items, timestamp = data.get("item") or [], data.get("timestamp")
        wanted = {_ticker(code.split(".")[0]) for code in codes}
        received = [_ticker(item.get("ticker")) for item in items]
        filtered = meta.get("filtered") or []
        excluded = {entry["code"][2:] for entry in filtered}
        if (len(received) != len(set(received)) or set(received) & excluded
                or set(received) | excluded != wanted or meta.get("invalid_codes")):
            raise RuntimeError("snapshot tickers incomplete or duplicated; database unchanged")
        new_stocks = catalogue_rows(con, meta.get("identities") or [])
        known.update((row[0], row[4]) for row in new_stocks)
        unknown = sorted(set(received) - known.keys())
        if unknown:
            raise RuntimeError(f"snapshot catalog missing {len(unknown)} symbols; verify identities before writing")
        suffix = {"SH": "SSE", "SZ": "SZSE", "BJ": "BSE"}
        if any(not re.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)", code)
               or known.get(code[:6]) not in (None, suffix[code[-2:]]) for code in codes):
            raise RuntimeError("snapshot request/catalogue exchange mismatch")
        rows, rejected = [], []
        for item in items:
            code = _ticker(item.get("ticker"))
            try:
                op, hi, lo, cl = [float(item[k]) for k in ("open_price", "high_price", "low_price", "last_price")]
                if (not all(math.isfinite(v) and v > 0 for v in (op, hi, lo, cl))
                        or hi < max(op, cl) or lo > min(op, cl) or hi < lo):
                    raise ValueError
            except (TypeError, ValueError, KeyError):
                rejected.append(code)
                continue
            try:
                volume = float(item.get("volume"))
                if not math.isfinite(volume) or volume < 0:
                    volume = None
            except (TypeError, ValueError):
                volume = None
            rows.append((code, date, op, hi, lo, cl, volume))
        # Serialize the key recheck and insertion. Repeated runs must never
        # replace previously stored historical prices, even on a conflict.
        if not args.dry_run:
            con.execute("BEGIN IMMEDIATE")
        existing = {code: con.execute("SELECT open,high,low,close FROM bars WHERE symbol=? AND date=?",
                                      (code, date)).fetchone() for code in wanted}
        valid_existing = set()
        for code, values in existing.items():
            if values is None:
                continue
            try:
                op, hi, lo, cl = map(float, values)
                if (all(math.isfinite(v) and v > 0 for v in (op, hi, lo, cl))
                        and hi >= max(op, cl) and lo <= min(op, cl) and hi >= lo):
                    valid_existing.add(code)
            except (TypeError, ValueError):
                pass
        missing, conflicts = [], []
        for row in rows:
            old = existing[row[0]]
            if old is None:
                missing.append(row)
            elif row[0] not in valid_existing or any(abs(a - float(b)) > 1e-6 for a, b in zip(row[2:6], old)):
                conflicts.append(row[0])
        accepted = {row[0] for row in rows} - set(conflicts)
        unresolved = sorted(wanted - valid_existing - accepted)
        capture_complete = not rejected and not conflicts and not filtered
        summary = {"date": date, "rows": len(accepted), "rejected": len(rejected),
                   "rejected_tickers": rejected, "filtered": filtered,
                   "conflicting_existing": sorted(conflicts), "known_unresolved": unresolved,
                   "capture_complete": capture_complete, "api_total": data.get("total"),
                   "timestamp": timestamp, "source": meta.get("provider", "Tencent dated public quote"),
                   "catalog_source": catalog_source, "universe_complete": catalog_source != "local stocks fallback",
                   "added_catalogue": len(new_stocks), "capture_report": str(capture.resolve())}
        if not args.dry_run:
            # Identity and bars commit together; NULL classifications never
            # replace an existing catalogue row.
            assert new_stocks == catalogue_rows(con, meta.get("identities") or [])
            con.executemany("INSERT INTO stocks(symbol,name,industry,subindustry,exchange) VALUES(?,?,?,?,?)", new_stocks)
            con.executemany("INSERT INTO bars(symbol,date,open,high,low,close,volume) VALUES (?,?,?,?,?,?,?)", missing)
            old_as_of = con.execute("SELECT value FROM meta WHERE key='as_of'").fetchone()
            if accepted and (not old_as_of or date >= old_as_of[0]):
                con.execute("INSERT OR REPLACE INTO meta(key,value) VALUES (?,?)", ("last_daily_update", json.dumps(summary, ensure_ascii=False)))
                con.execute("INSERT OR REPLACE INTO meta(key,value) VALUES (?,?)", ("as_of", date))
            con.commit()
        print(json.dumps({**summary, "requested": len(codes), "received": len(items),
                          "written": 0 if args.dry_run else len(missing), "eligible_new": len(missing),
                          "existing_rows_preserved": len(valid_existing), "catalog_source": catalog_source,
                          "dry_run": args.dry_run, "truncated": False,
                          "partial": not capture_complete}, ensure_ascii=False))
        return 0
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


if __name__ == "__main__": raise SystemExit(main())
