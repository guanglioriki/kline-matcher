#!/usr/bin/env python3
"""Backfill genuine cached raw OHLC; dry run unless --apply --backup is supplied."""
import argparse
import datetime as dt
import hashlib
import json
import math
import sqlite3
from pathlib import Path
from zoneinfo import ZoneInfo

import pyarrow.parquet as pq

TZ = ZoneInfo('Asia/Shanghai')
EXCHANGE = {'SH': 'SSE', 'SZ': 'SZSE', 'BJ': 'BSE'}
OVERLAP_DAYS = ['2020-01-02', '2025-01-02', '2026-01-05', '2026-07-08']


def stamp(day):
    return int(dt.datetime.combine(dt.date.fromisoformat(day), dt.time(), TZ).timestamp() * 1000)


def local_date(ms):
    return dt.datetime.fromtimestamp(ms / 1000, TZ).date().isoformat()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--db', default=Path(__file__).resolve().parent / 'data' / 'market.sqlite')
    ap.add_argument('--source', required=True, help='Local daily OHLC Parquet file')
    ap.add_argument('--start', default='2026-07-09')
    ap.add_argument('--end', default='2026-09-30')
    ap.add_argument('--apply', action='store_true')
    ap.add_argument('--backup', type=Path, help='Required new SQLite backup path for --apply')
    args = ap.parse_args()
    source, db = Path(args.source).resolve(), Path(args.db).resolve()
    assert stamp(args.start) <= stamp(args.end), 'invalid date interval'
    assert not args.apply or (args.backup and not args.backup.exists()), 'apply requires a new --backup path'
    con = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
    stocks = dict(con.execute('SELECT symbol,exchange FROM stocks'))

    # Verify price basis over four widely separated actual overlap days.
    old = {(r[0], r[1]): r[2:] for r in con.execute('SELECT symbol,date,open,high,low,close FROM bars WHERE date IN (?,?,?,?)', OVERLAP_DAYS)}
    overlap = pq.read_table(source, filters=[[('date_ms', '=', stamp(day))] for day in OVERLAP_DAYS]).to_pandas()
    compared = different = 0
    day_counts = {}
    for r in overlap.itertuples(index=False):
        key = (r.thscode.split('.')[0], local_date(r.date_ms))
        if key not in old:
            continue
        assert r.adjusted == 'none' and r.currency == 'CNY' and r.interval == '1d', 'overlap price contract mismatch'
        day_counts[key[1]] = day_counts.get(key[1], 0) + 1
        for x, y in zip(old[key], [r.open_price, r.high_price, r.low_price, r.close_price]):
            compared += 1
            different += abs(x - y) > 1e-6
    assert compared >= 40000 and len(day_counts) == 4 and different / compared <= .001, 'unverified price basis; no data will be imported'

    frame = pq.read_table(source, filters=[('date_ms', '>=', stamp(args.start)), ('date_ms', '<=', stamp(args.end))]).to_pandas()
    assert set(frame.adjusted) == {'none'} and set(frame.currency) == {'CNY'} and set(frame.interval) == {'1d'}, 'backfill must be genuine unadjusted CNY daily data'
    assert not frame.duplicated(['thscode', 'date_ms']).any(), 'duplicate source rows'
    old_keys = set(con.execute('SELECT symbol,date FROM bars WHERE date BETWEEN ? AND ?', (args.start, args.end)))
    rows, unknown, existing, invalid = [], {}, 0, 0
    for r in frame.itertuples(index=False):
        code, suffix = r.thscode.split('.')
        assert len(code) == 6 and code.isdigit() and suffix in EXCHANGE, 'invalid provider symbol'
        day = local_date(r.date_ms)
        values = (r.open_price, r.high_price, r.low_price, r.close_price, r.volume)
        op, hi, lo, cl, volume = values
        if not all(math.isfinite(x) for x in values) or min(values[:4]) <= 0 or hi < max(op, cl) or lo > min(op, cl) or hi < lo or volume < 0:
            invalid += 1
            continue
        if code not in stocks:
            unknown[code] = unknown.get(code, 0) + 1
            continue
        assert stocks[code] == EXCHANGE[suffix], f'exchange mismatch: {r.thscode}'
        if (code, day) in old_keys:
            existing += 1
            continue
        rows.append((code, day, *values))
    con.close()
    assert invalid == 0, 'invalid source OHLC; no import'
    with source.open('rb') as f:
        source_hash = hashlib.file_digest(f, 'sha256').hexdigest()
    report = {'dry_run': not args.apply, 'source': str(source), 'source_sha256': source_hash, 'adjustment': 'none', 'start': args.start, 'end': args.end, 'source_rows': len(frame), 'eligible_missing_rows': len(rows), 'eligible_symbols': len({r[0] for r in rows}), 'skipped_unknown_rows': sum(unknown.values()), 'skipped_unknown_codes': sorted(unknown), 'existing_rows_preserved': existing, 'invalid_rows': invalid, 'overlap_bars': compared // 4, 'overlap_ohlc_cells': compared, 'overlap_different_cells': different, 'overlap_dates': day_counts}
    if args.apply:
        con = sqlite3.connect(db, timeout=60)
        backup = sqlite3.connect(args.backup)
        con.backup(backup)
        backup.close()
        with con:
            con.execute('BEGIN IMMEDIATE')
            before = con.total_changes
            con.executemany('INSERT OR IGNORE INTO bars(symbol,date,open,high,low,close,volume) VALUES (?,?,?,?,?,?,?)', rows)
            report['inserted_rows'] = con.total_changes - before
            report['backup'] = str(args.backup.resolve())
            con.execute('INSERT OR REPLACE INTO meta(key,value) VALUES (?,?)', ('last_history_backfill', json.dumps(report, ensure_ascii=False)))
        con.close()
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
