#!/usr/bin/env python3
"""Replay saved Tencent literal raw day or audited Sina raw KLC rows; dry-run unless --apply --backup NEW is supplied."""
import argparse, collections, datetime as dt, hashlib, json, math, re, sqlite3
from pathlib import Path

FIELDS = ('open', 'high', 'low', 'close')
EXCHANGE = {'sh': 'SSE', 'sz': 'SZSE', 'bj': 'BSE'}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def rows_at(con, keys):
    return {key: con.execute('SELECT open,high,low,close,volume FROM bars WHERE symbol=? AND date=?', key).fetchone() for key in keys}

def raw_rows(record, source_root=Path('.')):
    """Return provider-preserving raw rows; never label decoded Sina as Tencent literal."""
    if record.get('adjust') != 'none' or record.get('raw') is not True:
        raise ValueError('raw/none source required')
    if record.get('provider') == 'Tencent':
        if record.get('actual_response_key') != 'day': raise ValueError('not verified Tencent literal day')
        return record.get('provider_code', ''), [(r[0], tuple(float(r[i]) for i in (1, 3, 4, 2)), r[5]) for r in record['literal_day_rows']]
    if record.get('provider') != 'Sina' or record.get('raw_decode_before_ffill_or_rounding') is not True:
        raise ValueError('unverified Sina raw decode contract')
    key = record.get('actual_response_key', '')
    match = re.fullmatch(r'KLC_K2_((sh|sz|bj)(\d{6}))', key)
    if not match or match[3] != record.get('symbol'): raise ValueError('Sina response key/code mismatch')
    path = Path(record['raw_response']); path = path if path.is_absolute() else source_root / path
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != record['raw_sha256']: raise ValueError('Sina raw JS hash mismatch')
    bindings = re.findall(rb'\bvar\s+(KLC_K2_[a-z]{2}\d{6})\s*=\s*"([^"\r\n]+)"\s*;', raw)
    if len(bindings) != 1 or bindings[0][0].decode('ascii') != key: raise ValueError('Sina actual JS binding mismatch')
    return match[1], [(r['date'], tuple(float(r[k]) for k in FIELDS), r.get('volume')) for r in record['bars']]


def plan(con, records, dates, source_root=Path(".")):
    evidence = {(r[0], r[1]): r[2:] for r in con.execute('SELECT symbol,date,open,high,low,close,volume FROM bars WHERE date IN (' + ','.join('?' for _ in dates) + ')', dates)}
    proposed, stocks_report, seen = [], [], set()
    for record in records:
        symbol = record.get('symbol'); detail = {'symbol': symbol, 'source_status': record.get('status')}; stocks_report.append(detail)
        stock = con.execute('SELECT exchange FROM stocks WHERE symbol=?', (symbol,)).fetchone()
        if stock is None:
            detail.update(status='unknown_catalog_symbol'); continue
        try:
            if symbol in seen: raise ValueError('duplicate stock record')
            seen.add(symbol)
            if record.get('status') in ('failed', 'no_verified_raw_day'):
                detail.update(status='source_unavailable'); continue
            provider_code, observed = raw_rows(record, source_root)
            detail['provider'] = record.get('provider')
            prefix = provider_code[:2]
            if provider_code != prefix + symbol or EXCHANGE.get(prefix) != stock[0] or record.get('exchange') != stock[0]: raise ValueError('exchange/code mismatch')
            literal = {}
            for source_day, values, raw_volume in observed:
                day = dt.date.fromisoformat(source_day).isoformat()
                if not all(math.isfinite(v) and v > 0 for v in values) or values[1] < max(values[0], values[3]) or values[2] > min(values[0], values[3]) or values[1] < values[2]: raise ValueError('invalid raw OHLC')
                try: volume = float(raw_volume); volume = volume if math.isfinite(volume) and volume >= 0 else None
                except (TypeError, ValueError): volume = None
                item = (*values, volume)
                if day in literal and literal[day] != item: raise ValueError('conflicting duplicate raw date')
                literal[day] = item
            normalized = {}
            for bar in record['bars']:
                day = dt.date.fromisoformat(bar['date']).isoformat(); item = tuple(float(bar[k]) for k in FIELDS)
                if day in normalized and normalized[day] != item: raise ValueError('conflicting normalized date')
                if day not in literal or item != literal[day][:4]: raise ValueError('normalized OHLC differs from literal raw row')
                normalized[day] = item
            if set(normalized) != set(literal): raise ValueError('normalized/literal date mismatch')
            old = rows_at(con, [(symbol, day) for day in literal]); overlap = {key[1]: val for key, val in old.items() if val is not None}
            evidence.update({key: val for key, val in old.items() if val is not None})
            if any(any(abs(a - b) > 1e-6 for a, b in zip(vals[:4], literal[day][:4])) for day, vals in overlap.items()): raise ValueError('overlap OHLC mismatch')
            neighbours = [day for day in overlap if day not in dates and min(abs((dt.date.fromisoformat(day) - dt.date.fromisoformat(d)).days) for d in dates) <= 31]
            missing = [day for day in dates if (symbol, day) not in evidence]
            available = [day for day in missing if day in literal]
            if not available:
                detail.update(status='target_not_returned' if missing else 'no_missing_target', target_not_returned=missing, suspension='not_inferred_from_missing_return'); continue
            if len(neighbours) < 2: raise ValueError('fewer than two real neighbouring non-target overlap dates')
            volume_ok = all(vals[4] is not None and literal[day][4] is not None and abs(vals[4] - literal[day][4]) <= 1e-6 for day, vals in overlap.items())
            proposed.extend((symbol, day, *literal[day][:4], literal[day][4] if volume_ok else None) for day in available)
            detail.update(status='eligible' if available else 'no_insertable_target', overlap_days=len(overlap), neighbouring_overlap_days=len(neighbours), insert_dates=available, target_not_returned=sorted(set(missing) - set(available)), suspension='not_inferred_from_missing_return', volume_storage='provider_raw; unit_not_independently_verified' if volume_ok else 'NULL; overlap_volume_not_verified')
        except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
            detail.update(status='rejected', reason=str(exc))
    # A second record for one stock invalidates that whole stock, including prior proposals.
    duplicate = {s for s, n in collections.Counter(r.get('symbol') for r in records).items() if n > 1}
    proposed = sorted(row for row in proposed if row[0] not in duplicate)
    for detail in stocks_report:
        if detail['symbol'] in duplicate: detail.update(status='rejected', reason='duplicate stock record')
    return proposed, evidence, stocks_report

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--db', type=Path, default=Path(__file__).resolve().parent / 'data' / 'market.sqlite')
    ap.add_argument('--source', type=Path, required=True); ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--dates', default='2026-10-08,2026-10-12'); ap.add_argument('--apply', action='store_true')
    ap.add_argument('--backup', type=Path); ap.add_argument('--report', type=Path)
    args = ap.parse_args(); dates = sorted({dt.date.fromisoformat(d).isoformat() for d in args.dates.split(',')}); source_hash = sha(args.source)
    manifest = json.loads(args.manifest.read_text()); assert source_hash == manifest['source_jsonl_sha256'], 'source JSONL hash mismatch'
    records = [json.loads(line) for line in args.source.read_text().splitlines() if line.strip()]
    assert len(records) == manifest['completed_stocks'] and len(records) <= manifest['sample_stocks'], 'manifest record count mismatch'
    provider = manifest.get('provider', 'Tencent')
    assert provider in ('Tencent', 'Sina') and all(r.get('provider') == provider for r in records), 'manifest/record provider mismatch'
    if manifest.get('provider') == 'Sina':
        assert manifest.get('adjust') == 'none' and manifest.get('raw') is True and manifest.get('source_contract') == 'Installed AKShare stock_zh_a_daily adjust-empty raw KLC input before merge/ffill/rounding/adjustment', 'Sina manifest source contract mismatch'
    else:
        assert manifest['request']['adjust'] == 'none' and manifest['request']['frequency'] == '1d' and manifest['request']['fallback'] is False, 'Tencent manifest source contract mismatch'
    assert not args.apply or (args.backup and not args.backup.exists() and args.backup.resolve() != args.db.resolve()), 'apply requires a NEW --backup path'
    dest = args.report or args.manifest.with_name('replay-applied.json' if args.apply else 'replay-dry-run.json')
    protected = {p.resolve() for p in (args.source, args.manifest, args.db, args.backup) if p is not None}
    assert dest.resolve() not in protected, 'report must not overwrite inputs or backup'
    con = sqlite3.connect(args.db if args.apply else f'file:{args.db.resolve()}?mode=ro', uri=not args.apply, timeout=60)
    assert not con.execute("SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='bars'").fetchall(), 'bars triggers are unsupported'
    meta = list(con.execute('SELECT key,value FROM meta ORDER BY key')); rows, evidence, stock_report = plan(con, records, dates, args.manifest.parent)
    counts = dict(con.execute('SELECT date,count(*) FROM bars WHERE date IN (' + ','.join('?' for _ in dates) + ') GROUP BY date', dates))
    report = {'dry_run': not args.apply, 'db': str(args.db.resolve()), 'source': str(args.source.resolve()), 'source_sha256': source_hash, 'manifest_sha256': sha(args.manifest), 'script_sha256': sha(Path(__file__)), 'source_status': manifest['status'], 'source_partial': manifest.get('partial', True), 'pending_symbols': manifest.get('not_completed_symbols', []), 'eligible_rows': len(rows), 'eligible_symbols': len({r[0] for r in rows}), 'dates': dates, 'stocks': stock_report, 'date_counts_before': counts, 'metadata_changed': False}
    report.update(status_counts=dict(collections.Counter(r['status'] for r in stock_report)), source_unresolved_stock_days=manifest.get('unresolved_stock_days'), target_not_returned_days=sum(len(r.get('target_not_returned', [])) for r in stock_report), provider_raw_volume_rows=sum(r[6] is not None for r in rows), null_volume_rows=sum(r[6] is None for r in rows))
    if args.apply:
        # New SQLite backup, then lock and revalidate all keys/overlap before any insertion.
        args.backup.open('xb').close()
        with sqlite3.connect(args.backup) as backup: con.backup(backup)
        with con:
            con.execute('BEGIN IMMEDIATE')
            assert sha(args.source) == source_hash and sha(args.manifest) == report['manifest_sha256'], 'source changed before write'
            assert (rows, evidence, stock_report) == plan(con, records, dates, args.manifest.parent), 'DB keys/overlap changed; rerun dry-run'
            assert list(con.execute('SELECT key,value FROM meta ORDER BY key')) == meta, 'metadata changed before write'
            before = con.total_changes
            con.executemany('INSERT INTO bars(symbol,date,open,high,low,close,volume) VALUES(?,?,?,?,?,?,?)', rows)
            assert con.total_changes - before == len(rows)
            assert rows_at(con, [(r[0], r[1]) for r in rows]) == {(r[0], r[1]): r[2:] for r in rows}, 'insert readback mismatch'
            assert rows_at(con, evidence) == evidence, 'pre-existing target/overlap row changed'
            assert list(con.execute('SELECT key,value FROM meta ORDER BY key')) == meta, 'metadata changed'
            after = dict(con.execute('SELECT date,count(*) FROM bars WHERE date IN (' + ','.join('?' for _ in dates) + ') GROUP BY date', dates))
            added = collections.Counter(r[1] for r in rows)
            assert all(after.get(d, 0) == counts.get(d, 0) + added[d] for d in dates), 'date count readback mismatch'
        con.close(); con = sqlite3.connect(f'file:{args.db.resolve()}?mode=ro', uri=True)
        assert rows_at(con, [(r[0], r[1]) for r in rows]) == {(r[0], r[1]): r[2:] for r in rows}
        assert rows_at(con, evidence) == evidence and list(con.execute('SELECT key,value FROM meta ORDER BY key')) == meta
        assert dict(con.execute('SELECT date,count(*) FROM bars WHERE date IN (' + ','.join('?' for _ in dates) + ') GROUP BY date', dates)) == after
        report.update(inserted_rows=len(rows), backup=str(args.backup.resolve()), date_counts_after=after, inserted=rows, new_and_original_target_overlap_readback=True)
    con.close()
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k not in ('stocks', 'inserted', 'pending_symbols')}, ensure_ascii=False))
    print('report:', dest)

if __name__ == '__main__':
    main()
