#!/usr/bin/env python3
"""Chronological replay of frozen five-session screening; current-vintage research only."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
import sys
import tempfile

import numpy as np
import screening_jobs as sj
from screen_patterns import valid_history_windows

DATES = ('2026-11-03', '2026-11-10', '2026-11-17')
TOP_K = (1, 5, 10)
ROOT = Path(__file__).resolve().parent
CODE = ('evaluate_five_day.py', 'screening_jobs.py', 'screen_patterns.py', 'matcher.py',
        'financial_collector.py', 'industry_membership.py', 'eastmoney_industry.py', 'screen_rank.py', 'screen_rank_model.json')
OPTIONS = dict(technology_only=False, exclude_financial_risk=False,
               require_bullish_ma=True, match_scope='market')
FIELDS = ('symbol', 'name', 'query_start_date', 'query_end_date', 'sample_count', 'five_day_positive_count',
          'five_day_mean_return_pct', 'composite_index', 'market_rank', 'market_size',
          'confidence', 'five_day_weighted_excess_pct', 'match_mean_score')
RANKINGS = ('composite', 'analog')


def signatures(manifest_path, db_path):
    return dict(manifest=sj._sha(manifest_path), database=sj._sha(db_path),
                code={name:sj._sha(ROOT/name) for name in CODE})


def future_label(conn, symbol, expected_dates):
    """Exactly the next five global market sessions; never substitute later stock bars."""
    unknown = dict(symbol=symbol, status='unknown', return_pct=None, win=None)
    if len(expected_dates) != 6:
        return dict(unknown, reason='insufficient_global_sessions')
    rows = conn.execute('SELECT date,open,high,low,close,volume FROM bars '
                        'WHERE symbol=? AND date>=? AND date<=? ORDER BY date',
                        (symbol, expected_dates[0], expected_dates[-1])).fetchall()
    if [row[0] for row in rows] != list(expected_dates):
        return dict(unknown, reason='missing_expected_session')
    try:
        prices=np.asarray([row[1:5] for row in rows], dtype=float)
        volumes=np.asarray([row[5] for row in rows], dtype=float)
        dates=np.asarray(expected_dates, dtype='datetime64[D]')
        valid,_=valid_history_windows(prices,dates,1,horizon=5,calendar=dates,volumes=volumes)
        if not valid[0]:return dict(unknown, reason='invalid_ohlcv')
        entry,final=float(prices[0,3]),float(prices[-1,3]);value=(final/entry-1)*100
        if not math.isfinite(value):return dict(unknown, reason='invalid_return')
    except (ValueError, TypeError, IndexError, OverflowError):
        return dict(unknown, reason='invalid_ohlcv')
    return dict(symbol=symbol,status='known',entry_date=expected_dates[0],
                end_date=expected_dates[-1],entry_close=entry,final_close=final,
                return_pct=value,win=final>entry)


def summarise(symbols, labels):
    """Missing outcomes stay in selected/coverage, excluded only from observed statistics."""
    observed=[labels[symbol] for symbol in symbols if labels[symbol]['status']=='known']
    n=len(observed);wins=sum(row['win'] for row in observed)
    return dict(symbols=list(symbols),selected=len(symbols),known=n,missing=len(symbols)-n,
                coverage=n/len(symbols) if symbols else None,wins=wins,
                frequency=wins/n if n else None,
                mean_return_pct=sum(row['return_pct'] for row in observed)/n if n else None)


def retrospective_replay(manifest, dataset, risk, asof):
    # Override is local to this explicitly labelled replay, never publish a historical manifest.
    replay=dict(manifest,as_of=asof)
    last=-1
    def progress(update):
        nonlocal last
        count=update.get('progress',{}).get('processed_history_stocks',0)//1000
        if count>last:
            print(json.dumps(dict(stage='scan',as_of=asof,processed_thousands=count)),flush=True)
            last=count
    with tempfile.TemporaryDirectory(prefix='five-day-retrospective-') as directory:
        result=sj.run_exact(replay,dataset,risk,directory=directory,update=progress,**OPTIONS)
    if result['status']!='completed' or not result['complete']:raise ValueError('replay_incomplete')
    rows=[{key:row.get(key) for key in FIELDS} for row in result['results']]
    composite=[row['symbol'] for row in rows if row['market_rank'] is not None]
    analog=[row['symbol'] for row in sorted(rows,key=lambda row:(row['five_day_weighted_excess_pct'] is None,
        -(row['five_day_weighted_excess_pct'] or 0.),row['symbol']))]
    return dict(as_of=asof,composite=composite,analog=analog,
                ma_pool=sorted(row['symbol'] for row in rows),rows=rows,
                progress=result['progress'],selection_summary=result['selection_summary'])


def run(manifest_path, output):
    manifest_path=Path(manifest_path).resolve();output=Path(output).resolve()
    current=json.loads(manifest_path.read_text())['as_of']
    manifest,dataset,risk,_=sj.inspect_inputs(manifest_path,current)  # Verify current authority once.
    if any(day>=current for day in DATES):raise ValueError('replay_dates_not_before_vintage')
    if sj.SAMPLE_POLICY.get('followup_bars')!=5:
        raise ValueError('requires_five_day_policy')
    db_path=Path(manifest['dataset']['db_path']);frozen=signatures(manifest_path,db_path)
    output.mkdir(parents=True,exist_ok=False)
    design=dict(kind='current_vintage_chronological_five_day_replay_v2',
        frozen_at=datetime.now(timezone.utc).isoformat(),vintage_as_of=current,
        database_path=str(db_path),generation_id=dataset['generation_id'],signatures=frozen,
        dates=DATES,top_k=TOP_K,options=OPTIONS,sample_policy=sj.SAMPLE_POLICY,
        composite_index_definition=sj.COMPOSITE_INDEX_DEFINITION,
        comparison='frozen market-percentile composite vs similarity-weighted analog excess return, same candidates',
        baseline='entire ungated MA-qualified cohort; no artificial baseline top-k',
        outcome='fifth global market-session close above entry; no missing-session replacement',
        limitations=['Current qfq vintage and current catalogue; not historical point-in-time certification.',
                    'Current catalogue/name eligibility can have survivor bias; no transaction costs or tradability model.',
                    'Dates were fixed before replay; this is a retrospective check, not untouched prospective evidence.',
                    'Unknown future observations reduce coverage; observed-only rates can have missingness bias.'],
        runtime=dict(python=sys.version,numpy=np.__version__))
    sj._write(output/'design.json',design)
    periods=[]
    for asof in DATES:
        periods.append(retrospective_replay(manifest,dataset,risk,asof))
        sj._write(output/'rankings.json',dict(complete=len(periods)==len(DATES),periods=periods))
        print(json.dumps(dict(stage='rankings_persisted',as_of=asof,candidates=len(periods[-1]['ma_pool']))),flush=True)
    if signatures(manifest_path,db_path)!=frozen:raise ValueError('frozen_source_or_code_changed')
    rankings_sha=sj._sha(output/'rankings.json')
    # No target future rows are opened before ALL date rankings are persisted above.
    evaluations=[]
    with closing(sqlite3.connect(db_path.resolve().as_uri()+'?mode=ro',uri=True)) as conn:
        calendar=[row[0] for row in conn.execute('SELECT DISTINCT date FROM bars ORDER BY date')]
        for period in periods:
            asof=period['as_of'];sessions=[day for day in calendar if day>asof][:5]
            labels={symbol:future_label(conn,symbol,[asof,*sessions]) for symbol in period['ma_pool']}
            top={name:{str(k):summarise(period[name][:k],labels) for k in TOP_K}
                 for name in RANKINGS}
            evaluations.append(dict(as_of=asof,future_sessions=sessions,top_k=top,
                ma_pool=summarise(period['ma_pool'],labels),labels=labels))
    if signatures(manifest_path,db_path)!=frozen:raise ValueError('frozen_source_or_code_changed')
    result=dict(kind=design['kind'],rankings_sha256=rankings_sha,periods=evaluations,
                interpretation='Descriptive observed results only; no parameter tuning or forward-return guarantee.')
    sj._write(output/'evaluation.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',default=ROOT/'data/screening/verified-inputs.json',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run(args.manifest,args.output)
