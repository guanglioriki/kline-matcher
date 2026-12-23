#!/usr/bin/env python3
"""Local post-sync preparation. Plan by default; never fetch provider data.

New generations require locally saved current provider sync, directory, forward
samples covering cash/bonus/rights, and every empty-history response to verify.
"""
import argparse
import copy
from collections import Counter
from contextlib import closing
from datetime import date, datetime
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def reuse_export(directory, source_hash, symbols_hash, as_of):
    found = []
    for path in sorted(directory.glob('*.report.json')):
        report = read_json(path)
        if (report.get('source_sha256'), report.get('symbols_sha256'), report.get('as_of')) != (source_hash, symbols_hash, as_of):
            continue
        db = Path(report.get('output', ''))
        if (report.get('source_unchanged') is not True or not db.is_absolute()
                or db.resolve().parent != directory or not db.is_file() or sha(db) != report.get('output_sha256')):
            raise ValueError('matching_export_evidence_invalid:' + str(path))
        with closing(sqlite3.connect(db.as_uri() + '?mode=ro', uri=True)) as conn:
            meta = dict(conn.execute('SELECT key,value FROM meta'))
        if (meta.get('source_sha256') != source_hash or meta.get('as_of') != as_of
                or meta.get('adjustment') != 'qfq_affine_corporate_actions'):
            raise ValueError('matching_export_metadata_invalid')
        found.append((db, path, report))
    if len(found) > 1:
        raise ValueError('ambiguous_matching_exports')
    return found[0] if found else None


def make_ma(db, as_of, dataset_hash, valid_history_windows):
    """Use the exact existing job's 60-bar eligibility and strict MA inequality."""
    import numpy as np
    candidates = []
    fresh = 0
    with closing(sqlite3.connect(db.as_uri() + '?mode=ro', uri=True)) as conn:
        calendar = np.asarray([r[0] for r in conn.execute('SELECT DISTINCT date FROM bars WHERE date<=? ORDER BY date', (as_of,))], dtype='datetime64[D]')
        stocks = conn.execute('SELECT symbol,name,industry,subindustry,exchange FROM stocks ORDER BY symbol').fetchall()
        for symbol, name, industry, subindustry, exchange in stocks:
            rows = conn.execute('SELECT date,open,high,low,close,volume FROM bars WHERE symbol=? AND date<=? ORDER BY date DESC LIMIT 60', (symbol, as_of)).fetchall()[::-1]
            if len(rows) != 60 or rows[-1][0] != as_of:
                continue
            prices = np.asarray([r[1:5] for r in rows], dtype=float)
            valid, _ = valid_history_windows(prices, np.asarray([r[0] for r in rows], dtype='datetime64[D]'), 60, horizon=0, calendar=calendar, volumes=np.asarray([r[5] for r in rows], dtype=float))
            if not valid[0]:
                continue
            fresh += 1
            averages = [float(prices[-n:, 3].mean()) for n in (5, 10, 20, 60)]
            if not averages[0] > averages[1] > averages[2] > averages[3]:
                continue
            candidates.append(dict(symbol=symbol, name=name, industry=industry, subindustry=subindustry, exchange=exchange,
                MA5_10_20_60=averages, dates=[r[0] for r in rows], ohlc=prices.tolist(), financial_eligible=None,
                technology_main_business=None, source='actual_affine_qfq_from_hithink_full_dump'))
    return dict(as_of=as_of, price_adjustment='qfq_affine_corporate_actions', candidates=candidates,
        counts=dict(catalogue=len(stocks), fresh_eligible60=fresh, bullish=len(candidates)),
        financial_gate='pending_each_actual_fact', dataset_sha256=dataset_hash)


def empty_history_proofs(dataset, verifier):
    """A row-count zero is not a remote no-history proof."""
    for row in dataset.get('coverage', []):
        if row.get('row_count') != 0:
            continue
        verifier._proof(row.get('evidence'), {})
        expected = row['symbol'] + '.' + {'SSE': 'SH', 'SZSE': 'SZ', 'BSE': 'BJ'}.get(row['exchange'], row['exchange'])
        proved = False
        for evidence in row['evidence']:
            doc = read_json(evidence['path'])
            data, meta = doc.get('data', {}), doc.get('meta', {})
            proved |= (doc.get('ok') is True and doc.get('command') == 'market.history'
                and data.get('thscode') == expected and data.get('interval') == '1d'
                and data.get('adjust') == 'forward' and data.get('item') == []
                and meta.get('source') == 'remote' and meta.get('truncated') is False
                and type(meta.get('count')) is int and meta['count'] == 0)
        if not proved:
            raise ValueError('no_literal_empty_history_proof:' + expected)


def certify_local(args, source, symbols, db, report_path, report):
    """Certify actual locally saved literals, not an operator's verdict flag."""
    import duckdb
    sync_path = Path(args.sync_evidence or source.parent / 'sync.stdout.json').resolve()
    history = Path(args.remote_history_dir or source.parent / 'remote-history').resolve()
    sync = read_json(sync_path)
    release = sync.get('data', {}).get('release_id')
    # Release dates are publication days, including weekend republishes.
    release_day = release.split('/', 1)[0] if isinstance(release, str) else ''
    capture_day = datetime.fromtimestamp(sync_path.stat().st_mtime, ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d')
    if (sync.get('ok') is not True or sync.get('command') != 'data.sync'
            or sync.get('meta', {}).get('truncated') is not False
            or sync.get('data', {}).get('quality', {}).get('ok') is not True
            or sync.get('data', {}).get('decision') not in ('FULL', 'INCREMENTAL')
            or len(release_day) != 8 or not release_day.isdigit()
            or not args.as_of.replace('-', '') <= release_day <= capture_day):
        raise ValueError('current_sync_quality_not_verified')
    directory = read_json(symbols)
    items, meta = directory.get('data', {}).get('item'), directory.get('meta', {})
    if (directory.get('ok') is not True or meta.get('source') != 'remote' or meta.get('truncated') is not False
            or not isinstance(items, list) or not items or type(meta.get('count')) is not int or meta['count'] != len(items)):
        raise ValueError('current_remote_directory_not_verified')
    # Existing CLI responses do not include capture dates. Bind their immutable
    # local capture mtime (not a copied stale verdict) to this generation's day.
    def current_capture(path):
        # A post-close run commonly captures the prior market day's data on
        # the next calendar day; reject older copies but allow that boundary.
        if datetime.fromtimestamp(path.stat().st_mtime, ZoneInfo('Asia/Shanghai')).date() < date.fromisoformat(args.as_of):
            raise ValueError('literal_not_captured_for_generation:' + str(path))
    current_capture(symbols)
    current_capture(sync_path)
    proof = lambda path, label: dict(source=label, path=str(path), sha256=sha(path))
    records = {}
    for path in sorted(history.glob('*.json')):
        doc = read_json(path)
        if not isinstance(doc, dict):
            continue
        data, m = doc.get('data', {}), doc.get('meta', {})
        rows = data.get('item') if isinstance(data, dict) else None
        if (doc.get('ok') is not True or doc.get('command') != 'market.history' or m.get('source') != 'remote'
                or m.get('truncated') is not False or not isinstance(rows, list) or type(m.get('count')) is not int
                or m['count'] != len(rows) or data.get('interval') != '1d' or data.get('adjust') != 'forward'):
            continue
        current_capture(path)
        code = data.get('thscode')
        if code in records:
            raise ValueError('multiple_current_forward_literals:' + str(code))
        records[code] = (path, rows)
    raw = duckdb.connect(str(source), read_only=True)
    try:
        raw_meta = dict(raw.execute('SELECT * FROM _meta').fetchall())
        if (str(raw.execute('SELECT max(date) FROM raw_kline_daily').fetchone()[0]) != args.as_of
                or raw_meta.get('last_kline_release_id') != release or raw_meta.get('last_sync_mode') != sync['data']['decision']
                or not str(raw_meta.get('last_adjustment_release_id', '')).startswith(release_day + '/')):
            raise ValueError('source_sync_release_or_asof_mismatch')
        covered_kinds, checks, proofs = set(), [], [proof(sync_path, 'hithink_full_sync_result'), proof(report_path, 'verified_affine_export_report')]
        with closing(sqlite3.connect(db.as_uri() + '?mode=ro', uri=True)) as conn:
            for code, (path, rows) in records.items():
                if not rows:
                    continue
                days, max_error = [], 0.
                for row in rows:
                    ms = row.get('date_ms')
                    if type(ms) not in (int, float) or not math.isfinite(ms):
                        raise ValueError('invalid_remote_forward_date')
                    day = datetime.fromtimestamp(ms / 1000, ZoneInfo('Asia/Shanghai')).date().isoformat()
                    values = [row.get(k + '_price') for k in ('open', 'high', 'low', 'close')]
                    if day > args.as_of or any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
                        raise ValueError('invalid_remote_forward_price')
                    actual = conn.execute('SELECT open,high,low,close FROM bars WHERE symbol=? AND date=?', (code[:6], day)).fetchone()
                    if actual is None:
                        raise ValueError('remote_forward_date_absent_from_actual_source:' + code)
                    max_error = max(max_error, max(abs(a - b) for a, b in zip(actual, values)))
                    days.append(day)
                actual_last = conn.execute('SELECT max(date) FROM bars WHERE symbol=?', (code[:6],)).fetchone()[0]
                if days != sorted(set(days)) or days[-1] != actual_last or max_error > 1e-9:
                    raise ValueError('remote_forward_not_equivalent:' + code)
                events = raw.execute('SELECT ex_date,dividend_per_share,per_share_bonus,rights_ratio FROM raw_adjustment_events WHERE thscode=? AND ex_date>? AND ex_date<=?', (code, days[0], days[-1])).fetchall()
                kinds = {label for _, *values in events for label, value in zip(('cash', 'bonus', 'rights'), values) if value is not None and value > 0}
                covered_kinds |= kinds
                checks.append(dict(thscode=code, rows=len(rows), first_date=days[0], last_date=days[-1], event_kinds=sorted(kinds), max_abs_error=max_error))
                proofs.append(proof(path, 'hithink_remote_forward_all_point_equivalence'))
        if covered_kinds != {'cash', 'bonus', 'rights'}:
            raise ValueError('remote_forward_missing_cash_bonus_rights_representatives')
    finally:
        raw.close()
    coverage = copy.deepcopy(report['coverage'])
    for row in coverage:
        if row['row_count']:
            continue
        code = row['symbol'] + '.' + row['exchange']
        if code not in records or records[code][1] != []:
            raise ValueError('missing_current_remote_empty_history:' + code)
        row['evidence'] = [proof(records[code][0], 'hithink_remote_forward_empty_history')]
    return dict(price_basis='qfq', status='root_provider_verified', as_of=args.as_of,
        generation_id='hithink_' + args.as_of.replace('-', '') + '_affine_' + report['output_sha256'][:12],
        provider='hithink_remote_full_daily_dump', adjustment_source='actual affine cash/bonus/rights composition; current remote all-point equivalence <=1e-9',
        factor_source='dated original hithink corporate-action events, no default factor or missing OHLC fill',
        db_path=str(db), db_sha256=report['output_sha256'], catalogue_stocks=len(items),
        covered_stocks=report['stocks_with_history'], stocks_with_history=report['stocks_with_history'],
        provider_no_history_stocks=report['provider_no_history_stocks'], accounted_stocks=len(items), coverage_complete=True,
        directory_as_of=args.as_of, catalogue=[dict(symbol=r['ticker'], name=r['name'], exchange=r['exchange']) for r in items],
        coverage=coverage, catalogue_evidence=[proof(symbols, 'hithink_current_full_SH_SZ_BJ_directory')], evidence=proofs,
        nonpositive_adjusted_rows=report['nonpositive_adjusted_rows'], nonpositive_policy=report['nonpositive_policy'], remote_equivalence=checks)


def run(args):
    date.fromisoformat(args.as_of)
    source, symbols, output, finance, manifest, evidence = [Path(value).resolve() for value in
        (args.source, args.symbols, args.output_dir, args.finance_cache, args.manifest, args.dataset_evidence or args.manifest)]
    exporter_path, verifier_path = Path(args.exporter).resolve(), Path(args.verifier).resolve()
    protected = {source, symbols, finance, evidence, exporter_path, verifier_path}
    if manifest in {source, symbols, finance, exporter_path, verifier_path}:
        raise ValueError('manifest_collides_with_input')
    before = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in protected if p.exists()}
    source_hash, symbols_hash = sha(source), sha(symbols)
    sys.path.insert(0, str(Path(args.project_root).resolve()))
    exporter, verifier = load_module(exporter_path, 'prepare_affine_exporter'), load_module(verifier_path, 'prepare_screen_verifier')
    result = dict(mode='execute' if args.execute else 'plan', as_of=args.as_of, network_requests=0,
        source_sha256=source_hash, symbols_sha256=symbols_hash, exporter_sha256=sha(exporter_path), verifier_sha256=sha(verifier_path))
    existing = reuse_export(output, source_hash, symbols_hash, args.as_of)
    if existing is None and args.stage == 'manifest':
        raise ValueError('manifest_stage_requires_existing_matching_export')
    if existing is None and not args.execute:
        return dict(result, export='needed', ma='pending_export', manifest='blocked_until_matching_dataset_evidence', output_dir=str(output))
    if existing is None:
        db = output / 'affine-qfq.sqlite'
        report = exporter.export(source, symbols, db, args.as_of)
        existing = db, db.with_suffix('.report.json'), report
        result['export'] = 'created'
    else:
        result['export'] = 'reused_unchanged'
    db, report_path, report = existing
    db_hash = report['output_sha256']
    ma_path = output / 'ma-candidates.json'
    if manifest in (db, report_path, ma_path):
        raise ValueError('manifest_collides_with_generation')
    if ma_path.exists():
        ma = read_json(ma_path)
        if (ma.get('as_of'), ma.get('dataset_sha256'), ma.get('price_adjustment')) != (args.as_of, db_hash, 'qfq_affine_corporate_actions'):
            raise ValueError('refuse_to_overwrite_different_ma_generation')
        result['ma'] = 'reused_unchanged'
    else:
        if args.stage == 'manifest':
            raise ValueError('manifest_stage_requires_existing_matching_ma')
        ma = make_ma(db, args.as_of, db_hash, verifier.valid_history_windows)
        if args.execute:
            atomic_json(ma_path, ma)
        result['ma'] = 'created' if args.execute else 'would_create'
    result.update(db_path=str(db), db_sha256=db_hash, ma_path=str(ma_path), ma_counts=ma['counts'])
    if args.stage == 'ma':
        return dict(result, manifest='not_requested', nonpositive_adjusted_rows=report['nonpositive_adjusted_rows'],
            nonpositive_policy=report['nonpositive_policy'])
    # The collector's cache is a fact snapshot, never a financial eligibility flag.
    cache_bytes = None
    cache = {'financial_records': {}}
    cache_status, cache_reason = 'missing', 'no_financial_cache'
    ma_hash = sha(ma_path) if ma_path.exists() else None
    if finance.is_file():
        try:
            cache_bytes = finance.read_bytes()
            supplied = json.loads(cache_bytes)
            if not isinstance(supplied, dict) or supplied.get('kind') != 'verified_screening_inputs_v1' or not isinstance(supplied.get('financial_records'), dict):
                cache_status, cache_reason = 'invalid', 'unsupported_financial_cache'
            elif supplied.get('as_of') != args.as_of or supplied.get('universe_sha256') != ma_hash:
                cache_status, cache_reason = 'stale', 'asof_or_ma_universe_mismatch'
            else:
                cache, cache_status, cache_reason = supplied, 'available', None
        except (OSError, ValueError, UnicodeError):
            cache_status, cache_reason = 'invalid', 'unreadable_financial_cache'
    cache_hash = hashlib.sha256(cache_bytes).hexdigest() if cache_bytes is not None else None
    result.update(financial_cache_status=cache_status, financial_cache_reason=cache_reason)
    template = read_json(evidence) if evidence.is_file() else {}
    dataset = copy.deepcopy(template.get('dataset', template))
    if (dataset.get('db_path'), dataset.get('db_sha256'), dataset.get('as_of')) != (str(db), db_hash, args.as_of):
        dataset = certify_local(args, source, symbols, db, report_path, report)
        template = {}
        result['certification'] = 'current_literal_checks_passed'
        result['remote_equivalence'] = dataset['remote_equivalence']
    else:
        result['certification'] = 'reused_matching_verified_dataset'
    if not any(Path(p.get('path', '')).resolve() == report_path and p.get('sha256') == sha(report_path) for p in dataset.get('evidence', [])):
        raise ValueError('dataset_not_bound_to_export_report')
    if not any(Path(p.get('path', '')).resolve() == symbols and p.get('sha256') == symbols_hash for p in dataset.get('catalogue_evidence', [])):
        raise ValueError('dataset_not_bound_to_current_directory')
    empty_history_proofs(dataset, verifier)
    prepared = dict(kind='verified_screening_inputs_v1', as_of=args.as_of, dataset=dataset,
        financial_records=cache['financial_records'], assembled_at_epoch=int(time.time()),
        financial_collection=dict(status=cache_status, reason=cache_reason, source_cache=str(finance), source_cache_sha256=cache_hash,
            candidate_count=len(ma['candidates']), fact_rows=len(cache['financial_records']),
            financial_gate='optional;each_actual_fact_reverified;missing_remains_unknown', technology_proxy_eligible=False))
    # Read-only plan verifies the already existing trusted dataset, then the fresh
    # fact snapshot. Only execute uses a temporary manifest and atomic publication.
    if args.execute:
        manifest.parent.mkdir(parents=True, exist_ok=True)
        fd, temp = tempfile.mkstemp(prefix='.verified-screening-', suffix='.json', dir=manifest.parent)
        os.close(fd)
        try:
            atomic_json(temp, prepared)
            _, public, risk, counts = verifier.inspect_inputs(temp, args.as_of)
            for path, stamp in before.items():
                if path == finance:  # snapshot is immutable; collector may advance cache.
                    continue
                if (path.stat().st_size, path.stat().st_mtime_ns) != stamp:
                    raise ValueError('input_changed_during_preparation:' + str(path))
            os.replace(temp, manifest)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)
    else:
        if template.get('kind') != 'verified_screening_inputs_v1':
            return dict(result, manifest='needs_execute_to_validate_dataset_document', empty_history_literals_verified=True)
        _, public, _, _ = verifier.inspect_inputs(evidence, args.as_of)
        checked = {}
        suffix = {'SSE': 'SH', 'SZSE': 'SZ', 'BSE': 'BJ'}
        risk = {r['symbol']: verifier._risk(cache['financial_records'].get(r['symbol']), args.as_of, checked,
            r['symbol'] + '.' + suffix.get(r['exchange'], r['exchange'])) for r in dataset['catalogue']}
        for row in dataset['catalogue']:
            if 'ST' in row['name'].upper() or '退' in row['name']:
                risk[row['symbol']] = ('excluded', 'catalogue_name_indicates_st_or_delisting')
        states = Counter(state for state, _ in risk.values())
        counts = dict(catalogue_stocks=len(risk), records=len(cache['financial_records']), verified_clear=states['clear'], rejected=states['excluded'], unknown=states['unknown'])
    return dict(result, manifest='published_atomically' if args.execute else 'verified_would_publish',
        manifest_path=str(manifest), dataset=public, financial_coverage=counts, empty_history_literals_verified=True,
        financial_cache_status=cache_status, financial_cache_reason=cache_reason, finance_cache_snapshot_sha256=cache_hash)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'symbols', 'as-of', 'output-dir', 'finance-cache', 'manifest'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--dataset-evidence', help='Matching trusted dataset JSON or verified manifest; defaults to existing manifest')
    parser.add_argument('--sync-evidence', help='Current FULL/INCREMENTAL sync result; defaults to source directory/sync.stdout.json')
    parser.add_argument('--remote-history-dir', help='Current raw forward and empty-history responses; defaults to source directory/remote-history')
    parser.add_argument('--project-root', default=str(Path.cwd()))
    parser.add_argument('--stage', choices=('ma', 'manifest', 'all'), default='all', help='MA stage runs before external fact collection; manifest stage reuses completed local artifacts')
    parser.add_argument('--exporter', default=str(Path(__file__).resolve().with_name('export_affine_qfq.py')))
    parser.add_argument('--verifier', default=str(Path(__file__).resolve().with_name('screening_jobs.py')))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true')
    mode.add_argument('--plan', action='store_true', help='Read-only plan; this is the default')
    args = parser.parse_args()
    try:
        if args.execute:
            output = Path(args.output_dir).resolve()
            output.mkdir(parents=True, exist_ok=True)
            with (output / '.prepare-screening.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                result = run(args)
        else:
            result = run(args)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, sqlite3.Error) as exc:
        print(json.dumps(dict(status='blocked', error=str(exc), network_requests=0), ensure_ascii=False))
        raise SystemExit(2)


if __name__ == '__main__':
    main()
