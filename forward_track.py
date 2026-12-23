#!/usr/bin/env python3
"""Evaluate frozen rankings at the second close and the top pick's first net 6% touch within 20 sessions.

Rankings are written before any of their outcomes exist; outcomes are read only from later verified data.
"""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile

import numpy as np
from scipy.stats import rankdata

import screening_jobs as sj
from screen_rank import t1_blocked, up_limits

ROOT = Path(__file__).resolve().parent
BUCKETS = ((0, .01), (.01, .05), (.05, .2), (.2, .5), (.5, 1.))


def record(manifest_path, directory):
    """Freeze today's all-market ranking once (the same hook every real screening job uses)."""
    manifest_path = Path(manifest_path); directory = Path(directory)
    as_of = json.loads(manifest_path.read_text())['as_of']
    path = directory / f'{as_of}--{sj.COMPOSITE_INDEX_DEFINITION}.json'
    if path.exists():
        return None
    manifest, dataset, risk, _ = sj.inspect_inputs(manifest_path, as_of)
    with tempfile.TemporaryDirectory(prefix='forward-') as temp:
        sj.run_exact(manifest, dataset, risk, False, Path(temp), lambda update: None, require_bullish_ma=False, forward_directory=directory)
    return path


def evaluate(manifest_path, directory):
    """Keep the two observation windows separate. Never substitute another stock for a missing top pick."""
    manifest = json.loads(Path(manifest_path).read_text()); directory = Path(directory)
    with closing(sqlite3.connect('file:' + manifest['dataset']['db_path'] + '?mode=ro', uri=True)) as conn:
        calendar = [r[0] for r in conn.execute('SELECT DISTINCT date FROM bars WHERE date<=? ORDER BY date', (manifest['as_of'],))]
        days, pending, aucs = [], [], []
        goal = dict(pending=[], days=[], missing=0, blocked=0, n=0, hit=0)
        offsets = None
        buckets = {b: [0, 0] for b in BUCKETS}
        rates = {k: dict(up=0, n=0, missing=0, blocked=0, total=0.) for k in ('top1', 'top5', 'top10', 'ma_top5', 'all')}
        for path in sorted(directory.glob(f'20??-??-??--{sj.COMPOSITE_INDEX_DEFINITION}.json')):
            frozen = json.loads(path.read_text())
            if frozen['as_of'] > manifest['as_of'] or not (frozen['rows'] or frozen.get('other_symbols')):
                continue
            future = [d for d in calendar if d > frozen['as_of']][:sj.GOAL_DAYS]
            track = frozen['rows'] and frozen.get('goal_policy') == sj.GOAL_POLICY
            if track and len(future) < sj.GOAL_DAYS:
                goal['pending'].append(frozen['as_of'])
            later = future[:2]
            if len(later) < 2:
                pending.append(frozen['as_of'])
                continue
            # Keep all frozen positions until after slicing, so unknown returns never promote a lower rank.
            rows = sorted(frozen['rows'], key=sj._result_rank)
            # The market control includes non-qualifiers. They cannot enter any top-k or rank bucket.
            symbols = [r['symbol'] for r in rows] + frozen.get('other_symbols', [])
            if offsets is None:
                universe = [s for s, in conn.execute('SELECT DISTINCT symbol FROM bars')]
                locations = {s:i for i,s in enumerate(universe)}
                scales, offsets = sj.trade_basis(conn, manifest['dataset']['db_path'], universe, calendar)
            sessions = (frozen['as_of'], *later)
            # Bind all symbols at once to use the (symbol, date) index without one SQL variable per stock.
            bars = conn.execute('SELECT symbol,date,open,close FROM bars WHERE date IN (?,?,?) '
                                'AND symbol IN (SELECT value FROM json_each(?))', (*sessions, json.dumps(symbols)))
            prices = {(s, d): open_ if d == later[0] else close for s, d, open_, close in bars}
            panel = np.array([[prices.get((s, d)) for s in symbols] for d in sessions], dtype=float)
            panel[~np.isfinite(panel) | (panel <= 0)] = np.nan
            buy_column = calendar.index(later[0])
            shift = np.array([offsets[locations[s], buy_column] if s in locations else np.nan for s in symbols])
            base, buy, sell = panel - shift
            blocked = t1_blocked(buy, base, up_limits(symbols, [later[0]])[:, 0])
            if track and len(future) == sj.GOAL_DAYS:
                symbol = symbols[0]
                raw = conn.execute('SELECT date,open,high,low,close FROM bars WHERE symbol=? AND date BETWEEN ? AND ? '
                                   'AND volume>0 ORDER BY date', (symbol, future[0], future[-1])).fetchall()
                first = None
                if [row[0] for row in raw] == future and np.isfinite(base[0]):
                    s = locations[symbol]
                    span = slice(buy_column, buy_column + sj.GOAL_DAYS)
                    prices20 = np.asarray([row[1:] for row in raw], dtype=float)[None]
                    firsts, _, _ = sj.net_goal_paths(prices20, scales[s:s+1, span], offsets[s:s+1, span], blocked[:1])
                    first = int(firsts[0])
                    goal['n'] += 1
                    goal['blocked'] += int(blocked[0])
                    goal['hit'] += int(first > 0)
                else:
                    goal['missing'] += 1
                goal['days'].append(dict(as_of=frozen['as_of'], symbol=symbol, through=future[-1], first_day=first,
                                         blocked=bool(blocked[0]) if first is not None else None))
            pay = sell / buy - 1
            pay[~np.isfinite(base)] = np.nan
            pay[(np.abs(pay)<1e-12) | blocked] = 0.
            known = np.isfinite(pay)
            ma = np.flatnonzero([r['ma_bullish'] for r in rows])
            ranked = np.arange(len(rows))
            for key, idx in (('top1', ranked[:1]), ('top5', ranked[:5]), ('top10', ranked[:10]), ('ma_top5', ma[:5]), ('all', slice(None))):
                group = rates[key]
                ret = pay[idx][known[idx]]
                group['up'] += int((ret > 0).sum())
                group['n'] += len(ret)
                group['missing'] += len(pay[idx]) - len(ret)
                group['blocked'] += int(blocked[idx].sum())
                group['total'] += float(ret.sum())
            known = known[:len(rows)]
            y = pay[ranked][known] > 0
            top = np.array([r['top'] for r in rows])[known]
            for lo, hi in BUCKETS:
                m = ((top > lo) | (lo == 0)) & (top <= hi)
                buckets[(lo, hi)][0] += int(y[m].sum()); buckets[(lo, hi)][1] += int(m.sum())
            n1 = int(y.sum())
            if 0 < n1 < len(y):
                s = np.array([r['composite_index'] for r in rows])[known]
                rk = rankdata(s); aucs.append(float((rk[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))))
            days.append(dict(as_of=frozen['as_of'], buy_session=later[0], sell_session=later[1], known=len(y), up_rate=float(y.mean()) if len(y) else None,
                             top1=symbols[0] if rows else None, top1_up=bool(pay[0] > 0) if rows and known[0] else None,
                             top1_return_pct=100 * float(pay[0]) if rows and known[0] else None))
    for group in rates.values():
        total = group.pop('total')
        group['rate'] = group['up'] / group['n'] if group['n'] else None
        group['mean_return_pct'] = 100 * total / group['n'] if group['n'] else None
    hits = [d['first_day'] for d in goal['days'] if d['first_day']]
    goal['mean_days'] = sum(hits) / len(hits) if hits else None
    summary = dict(method=sj.COMPOSITE_INDEX_DEFINITION, as_of=manifest['as_of'], pending=pending, evaluated_days=len(days), days=days, goal20=goal,
                   mean_auc=float(np.mean(aucs)) if aucs else None, rates=rates,
                   buckets=[dict(top_from=lo, top_to=hi, up=v[0], n=v[1], rate=v[0] / v[1] if v[1] else None) for (lo, hi), v in buckets.items()],
                   note='Ranks are frozen. Missing outcomes are excluded without replacement. Blocked entries count as zero. Few days are noisy.')
    sj._write(directory / 'summary.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', default=ROOT / 'data/screening/verified-inputs.json', type=Path)
    parser.add_argument('--directory', default=ROOT / 'data/screening/forward', type=Path)
    args = parser.parse_args()
    written = record(args.manifest, args.directory)
    summary = evaluate(args.manifest, args.directory)
    print(json.dumps(dict(recorded=str(written) if written else None, evaluated_days=summary['evaluated_days'],
                          rates=summary['rates'], mean_auc=summary['mean_auc']), ensure_ascii=False))
