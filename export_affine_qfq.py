"""Export observed raw prices and declared corporate actions into affine QFQ.

No network and no changes to the source. Missing/nonfinite events stop export.
Execution requires duckdb in the selected Python runtime; calculation is stdlib.
"""
import argparse
from bisect import bisect_left
from collections import defaultdict
from datetime import date
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import sqlite3


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def affine_prices(rows, events):
    """Rows=(ISO date,O,H,L,C,volume); events=(ex_date,cash,bonus,rights,price).

    For every future action apply (p-cash+rights*price)/(1+bonus+rights).
    An event takes effect at its date's first observed bar. Its own bar uses
    the new share basis; only earlier bars receive that event's transform.
    """
    days = [row[0] for row in rows]
    if days != sorted(set(days)):
        raise ValueError('duplicate_or_unordered_actual_dates')
    effective = defaultdict(list)
    unapplied = []
    for event in events:
        ex, cash, bonus, rights, rights_price = event
        date.fromisoformat(ex)
        # Earlier actions affect no observed bar; do not reject a history for
        # an unneeded pre-window reverse split or infer earlier prices.
        if days and ex <= days[0]:
            continue
        values = (cash, bonus, rights, rights_price)
        if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in values):
            raise ValueError('missing_negative_or_nonfinite_corporate_action')
        index = bisect_left(days, ex)
        if index == len(days):
            unapplied.append(ex)
        else:
            effective[index].append(event)
    output = [None] * len(rows)
    scale, offset = 1., 0.
    for index in range(len(rows) - 1, -1, -1):
        row = rows[index]
        if len(row) != 6 or any(type(x) not in (int, float) or not math.isfinite(x) for x in row[1:]):
            raise ValueError('invalid_actual_bar')
        o, h, l, c = [scale * x + offset for x in row[1:5]]
        if not all(math.isfinite(x) for x in (o, h, l, c)):
            raise ValueError('nonfinite_adjusted_bar')
        output[index] = (row[0], o, h, l, c, row[5])
        for _, cash, bonus, rights, rights_price in sorted(effective[index], reverse=True):
            denominator = 1 + bonus + rights
            scale, offset = scale / denominator, offset + scale * (-cash + rights * rights_price) / denominator
    return output, unapplied


def export(source, symbols_path, output, as_of, legacy_industry=None):
    import duckdb
    source, output = Path(source).resolve(), Path(output).resolve()
    report_path = output.with_suffix('.report.json')
    inputs = {source, Path(symbols_path).resolve()}
    if legacy_industry:
        inputs.add(Path(legacy_industry).resolve())
    if output in inputs or report_path in inputs or output.exists() or report_path.exists():
        raise ValueError('refuse_to_overwrite_generation')
    before = source.stat()
    symbols_doc = json.loads(Path(symbols_path).read_text())
    meta = symbols_doc.get('meta', {})
    if symbols_doc.get('ok') is not True or meta.get('truncated') is not False or meta.get('source') != 'remote':
        raise ValueError('unverified_remote_directory')
    symbols = symbols_doc['data']['item']
    if (not isinstance(symbols, list) or not symbols or type(meta.get('count')) is not int
            or meta['count'] != len(symbols) or any(not isinstance(row, dict) for row in symbols)):
        raise ValueError('invalid_directory_count')
    for row in symbols:
        if (not re.fullmatch(r'\d{6}', str(row.get('ticker', '')))
                or row.get('exchange') not in ('SH', 'SZ', 'BJ')
                or row.get('thscode') != row['ticker'] + '.' + row['exchange']
                or not isinstance(row.get('name'), str) or not row['name'].strip()):
            raise ValueError('directory_security_identity_mismatch')
    if len({r['thscode'] for r in symbols}) != len(symbols) or len({r['ticker'] for r in symbols}) != len(symbols):
        raise ValueError('invalid_directory_count')
    industry = {}
    if legacy_industry:
        with sqlite3.connect('file:' + str(Path(legacy_industry).resolve()) + '?mode=ro', uri=True) as old:
            industry = {r[0]: r[1:] for r in old.execute('SELECT symbol,industry,subindustry FROM stocks')}
    raw = duckdb.connect(str(source), read_only=True)
    latest = str(raw.execute('SELECT max(date) FROM raw_kline_daily').fetchone()[0])
    if latest != as_of:
        raise ValueError('raw_source_not_current')
    all_codes = {r['thscode'] for r in symbols}
    actual_codes = {r[0] for r in raw.execute('SELECT DISTINCT thscode FROM raw_kline_daily').fetchall()}
    stale_extras = actual_codes - all_codes
    if stale_extras:
        fresh_extras = [code for code in stale_extras
                        if str(raw.execute('SELECT max(date) FROM raw_kline_daily WHERE thscode=?', [code]).fetchone()[0]) == as_of]
        if fresh_extras:
            raise ValueError('raw_security_not_in_remote_directory')
    event_map = defaultdict(list)
    for code, ex, cash, bonus, rights, price in raw.execute('SELECT thscode,ex_date,dividend_per_share,per_share_bonus,rights_ratio,rights_price FROM raw_adjustment_events ORDER BY thscode,ex_date').fetchall():
        date.fromisoformat(str(ex))
        if str(ex) <= as_of:
            event_map[code].append((str(ex), cash, bonus, rights, 0. if rights == 0 and price is None else price))
    output.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(output)
    count = nonpositive = 0
    unapplied = {}
    try:
        con.executescript('CREATE TABLE stocks(symbol TEXT PRIMARY KEY,name TEXT,industry TEXT,subindustry TEXT,exchange TEXT); CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL,PRIMARY KEY(symbol,date)); CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT);')
        for item in symbols:
            sector, sub = industry.get(item['ticker'], (None, None))
            con.execute('INSERT INTO stocks VALUES (?,?,?,?,?)', (item['ticker'], item['name'], sector, sub, item['exchange']))
        reader = raw.execute('SELECT thscode,date::VARCHAR,open,high,low,close,volume FROM raw_kline_daily ORDER BY thscode,date')
        def stream():
            while batch := reader.fetchmany(8192):
                yield from (row for row in batch if row[0] in all_codes)
        for code, values in itertools.groupby(stream(), key=lambda row: row[0]):
            rows = [tuple(row[1:]) for row in values]
            adjusted, pending = affine_prices(rows, event_map[code])
            con.executemany('INSERT INTO bars VALUES (?,?,?,?,?,?,?)', ((code[:6], *row) for row in adjusted))
            count += len(adjusted)
            nonpositive += sum(min(row[1:5]) <= 0 for row in adjusted)
            if pending:
                unapplied[code] = pending
        con.executemany('INSERT INTO meta VALUES (?,?)', [('as_of', as_of), ('adjustment', 'qfq_affine_corporate_actions'), ('source', 'hithink_full_dump'), ('source_sha256', sha(source))])
        con.commit()
        assert con.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        if con.execute('SELECT count(*) FROM bars b LEFT JOIN stocks s USING(symbol) WHERE s.symbol IS NULL').fetchone()[0]:
            raise ValueError('adjusted_bars_without_directory_identity')
        coverage = [dict(symbol=s,exchange=e,row_count=n,first_date=f,last_date=l,status='provider_no_history' if n == 0 else 'has_history') for s,e,n,f,l in con.execute('SELECT s.symbol,s.exchange,count(b.date),min(b.date),max(b.date) FROM stocks s LEFT JOIN bars b ON b.symbol=s.symbol GROUP BY s.symbol ORDER BY s.symbol')]
    finally:
        con.close()
        raw.close()
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('source_changed_during_export')
    report = dict(as_of=as_of,rows=count,catalogue_stocks=len(symbols),stocks_with_history=len(actual_codes & all_codes),provider_no_history_stocks=len(all_codes-actual_codes),nonpositive_adjusted_rows=nonpositive,nonpositive_policy='retain_actual_affine_values_exclude_nonpositive_windows',unapplied_events_after_last_actual_bar=unapplied,coverage=coverage,source=str(source),source_sha256=sha(source),symbols_sha256=sha(symbols_path),output=str(output),output_sha256=sha(output),source_unchanged=True,remote_forward_equivalence_not_yet_certified=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--symbols', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--as-of', required=True)
    parser.add_argument('--legacy-industry')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps({'mode':'plan','source':args.source,'output':args.output,'as_of':args.as_of,'network_requests':0}))
    else:
        result = export(args.source,args.symbols,args.output,args.as_of,args.legacy_industry)
        print(json.dumps({key:result[key] for key in ('rows','catalogue_stocks','stocks_with_history','provider_no_history_stocks','nonpositive_adjusted_rows','source_unchanged','output_sha256')}))
