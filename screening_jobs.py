"""Persistent one-worker exact market screening. Trusted inputs are local only.

The root/provider writes the fixed verified-input manifest. HTTP callers choose
optional filters, never prices, risk verdicts or data paths.
"""
from collections import Counter
from datetime import date, datetime, timedelta, timezone
import copy
import hashlib
import json
import math
from pathlib import Path
import queue
import re
import sqlite3
import threading
import time
import uuid

import numpy as np
from matcher import _followup_extremes, _followup_outcome
from screen_patterns import valid_history_windows
from screen_rank import (DEFAULT_SIMILARITY, GAIN_FLOOR, GOAL_DAYS, GOAL_POLICY, INDEX_POINTS, METHOD, SIMILARITY_LEVELS,
                         candle_fit, early_close_counts, gain_floor_counts, goal_index, goal_summary, holding_period, load_model, nearest_by_stock,
                         net_goal_paths, ohlc_windows, similarity_score, t1_blocked, t1_payoff, up_limits)
from financial_collector import current_industry
from industry_membership import inspect_industries

POLICY = 'conservative_revenue_profit_assets_audit_nonst_v1'
REPORT_AGE_LIMIT_DAYS = 240
SAMPLE_POLICY = dict(selection_method='exact_knn_per_stock_best_v12', minimum_matches=20, maximum_matches=20, query_length=60,
                     minimum_score=DEFAULT_SIMILARITY, index_points=INDEX_POINTS, gain_floor=GAIN_FLOOR,
                     query_window='latest_60_market_sessions_through_as_of',
                     followup_bars=5, goal=GOAL_POLICY, source_stock_excluded=True,
                     history_cutoff='entire_match_and_20_followup_before_query_start',
                     overlap_rule='per_stock_single_best;cross_stock_calendar_overlap_allowed',
                     industry_classification='eastmoney_industry_classification_v1',
                     outcome='t1_buy_next_open_sell_second_close_rise', case_report='t1_with_holding_days_2_to_5',
                     matching='ohlc60_contour_then_daily_candles', ranking='day2_then_day3_early_close6')
TECH = frozenset({'electronics', 'semiconductor', 'computer', 'communications', 'software'})
OHLC = ('open', 'high', 'low', 'close')
COMPOSITE_INDEX_DEFINITION = METHOD
RESULT_RANK_POLICY = 'ranking_day_asc;composite_index_desc;mean_fit_desc;rise_count_desc;symbol_asc'
INDUSTRY_INPUTS = Path(__file__).resolve().parent/'data/screening/industry-memberships.json'
INDUSTRY_SOURCE = 'eastmoney_industry_membership'
INDUSTRY_SYSTEM = '东方财富行业分类'


def _now():
    return datetime.now(timezone.utc).isoformat()


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def _write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False))
    temporary.replace(path)


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _proof(proofs, checked):
    if not isinstance(proofs, list) or not proofs:
        raise ValueError('literal source evidence is missing')
    for proof in proofs:
        if not isinstance(proof, dict) or not isinstance(proof.get('source'), str) or not proof['source'].strip():
            raise ValueError('literal source is missing')
        path, digest = proof.get('path'), proof.get('sha256')
        if not isinstance(path, str) or not Path(path).is_absolute() or not re.fullmatch('[0-9a-f]{64}', str(digest)):
            raise ValueError('literal path/hash is invalid')
        if checked.get(path) != digest:
            if not Path(path).is_file() or _sha(path) != digest:
                raise ValueError('literal evidence is unavailable or changed')
            checked[path] = digest


def _latest_disclosed_annual(row,as_of,checked,expected_thscode=None):
    """Latest actual annual period in the bound provider report directory."""
    directory=row.get('latest_directory')
    code=expected_thscode or row.get('thscode')
    if (not isinstance(directory,dict) or not isinstance(code,str) or not code
            or directory.get('thscode')!=code or directory.get('as_of')!=as_of
            or row.get('latest_directory_as_of')!=as_of):
        raise ValueError('latest_annual_directory_not_bound')
    _proof(row.get('latest_directory_evidence'),checked)
    periods,disclosures=directory.get('report_periods'),directory.get('report_dates')
    if (not isinstance(periods,list) or not isinstance(disclosures,list)
            or len(periods)!=len(disclosures) or not periods):
        raise ValueError('latest_annual_directory_unavailable')
    end=date.fromisoformat(as_of);annual=[]
    for period,disclosure in zip(periods,disclosures):
        actual_period,actual_disclosure=date.fromisoformat(period),date.fromisoformat(disclosure)
        if actual_period.month==12 and actual_period.day==31 and actual_disclosure<actual_period:
            raise ValueError('annual_disclosure_precedes_report_period')
        if actual_period.month==12 and actual_period.day==31 and actual_period<=actual_disclosure<=end:
            annual.append(actual_period)
    if not annual:raise ValueError('latest_annual_directory_unavailable')
    return max(annual).isoformat()


def _known_bad_facts(row,as_of,checked,expected_thscode):
    """Partial evidence may reject, never clear. Each bad fact is bound itself."""
    if (not expected_thscode or row.get('thscode')!=expected_thscode
            or row.get('symbol')!=expected_thscode.split('.')[0]):return []
    facts=row.get('facts',{})
    if not isinstance(facts,dict):return []
    def fact(key,canonical,period):
        item=facts.get(key)
        if (not isinstance(item,dict) or item.get('thscode')!=expected_thscode or item.get('as_of')!=as_of
                or item.get('report_period')!=period or item.get('value')!=canonical):return None
        if type(canonical) is bool and type(item.get('value')) is not bool:return None
        if _number(canonical) and not _number(item.get('value')):return None
        _proof([item.get('evidence')],checked)
        return item
    bad=[]
    try:
        for key,canonical in (('ST','is_st'),('star_ST','is_star_st')):
            if row.get(canonical) is True and fact(key,True,as_of):bad.append('current_st_or_star_st')
        period=row.get('report_period');directory=row.get('latest_directory',{})
        if not isinstance(directory,dict):directory={}
        if (row.get('latest_directory_as_of')==as_of and row.get('latest_directory_report_period')==period
                and directory.get('thscode')==expected_thscode and directory.get('as_of')==as_of
                and directory.get('latest_report_period')==period and date(2026,6,30)<=date.fromisoformat(period)<=date.fromisoformat(as_of)
                and (date.fromisoformat(as_of)-date.fromisoformat(period)).days<=REPORT_AGE_LIMIT_DAYS):
            _proof(row.get('latest_directory_evidence'),checked)
            pairs=list(zip(directory.get('report_periods',[]),directory.get('report_dates',[])))
            if any(p==period and date.fromisoformat(period)<=date.fromisoformat(d)<=date.fromisoformat(as_of) for p,d in pairs):
                for key,canonical,reason in (('revenue_yoy_pct','revenue_yoy_pct','revenue_yoy_negative'),
                    ('net_profit','net_profit','net_profit_negative'),('deducted_net_profit','deducted_net_profit','deducted_net_profit_negative'),
                    ('net_assets','holder_equity_total','holder_equity_not_positive')):
                    value=row.get(canonical)
                    if _number(value) and (value<=0 if canonical=='holder_equity_total' else value<0):
                        item=fact(key,value,period)
                        if item and (canonical!='holder_equity_total' or str(item.get('definition','')).startswith('total_holder_equity_including_minority')):
                            bad.append(reason)
        nonstandard={'qualified','adverse','disclaimer','nonstandard_unqualified','保留意见','否定意见','无法表示意见','非标准无保留意见','带强调事项段的无保留意见'}
        audit=facts.get('audit',{})
        if not isinstance(audit,dict):audit={}
        annual=_latest_disclosed_annual(row,as_of,checked,expected_thscode)
        if (0<=(date.fromisoformat(as_of)-date.fromisoformat(period)).days<=REPORT_AGE_LIMIT_DAYS
                and row.get('audit_report_period')==annual and audit.get('value') in nonstandard
                and date.fromisoformat(annual)<=date.fromisoformat(row.get('audit_published_on'))<=date.fromisoformat(as_of)
                and fact('audit',audit['value'],annual)
                and fact('audit_disclosure',row['audit_published_on'],annual)):
            bad.append('nonstandard_annual_audit')
    except (ValueError,TypeError,KeyError,OSError,OverflowError):
        pass  # Incomplete/incorrect bindings cannot create a risk verdict.
    return list(dict.fromkeys(bad))


def _risk(row, as_of, checked, expected_thscode=None):
    if not isinstance(row, dict):
        return 'unknown', 'missing_financial_evidence'
    try:
        if row.get('verified_as_of') != as_of or row.get('policy') != POLICY:
            raise ValueError('stale_or_different_risk_policy')
        if expected_thscode and (row.get('thscode')!=expected_thscode or row.get('symbol')!=expected_thscode.split('.')[0]):
            raise ValueError('financial_symbol_or_exchange_mismatch')
        known_bad=_known_bad_facts(row,as_of,checked,expected_thscode)
        if known_bad:return 'excluded',','.join(known_bad)
        if isinstance(row.get('report_period'),str) and (date.fromisoformat(as_of)-date.fromisoformat(row['report_period'])).days>REPORT_AGE_LIMIT_DAYS:
            raise ValueError('financial_report_stale_over_240_days')
        for field in ('report_period','published_on','audit_published_on'):
            if not isinstance(row.get(field),str):raise ValueError('missing_'+field)
        period=date.fromisoformat(row['report_period'])
        published=date.fromisoformat(row['published_on'])
        if not date(2026,6,30) <= period <= published <= date.fromisoformat(as_of):
            raise ValueError('financial_period_or_actual_disclosure_invalid')
        if (row.get('period_status') != 'actual_same_period'
                or row.get('latest_directory_report_period') != row['report_period']
                or row.get('latest_directory_as_of') != as_of):
            raise ValueError('provider_latest_report_directory_not_bound')
        _proof(row.get('latest_directory_evidence'), checked)
        _proof(row.get('evidence'), checked)
        annual=_latest_disclosed_annual(row,as_of,checked,expected_thscode)
        if row.get('audit_report_period') != annual:
            raise ValueError('latest_annual_audit_period_missing')
        audit_date=date.fromisoformat(row['audit_published_on'])
        if not date.fromisoformat(annual) <= audit_date <= date.fromisoformat(as_of):
            raise ValueError('annual_audit_actual_disclosure_invalid')
        opinion=row.get('annual_audit_opinion')
        if not isinstance(opinion,str) or opinion not in {'standard_unqualified','qualified','adverse','disclaimer','nonstandard_unqualified'}:
            raise ValueError('annual_audit_opinion_unverified')
        values=[row.get(k) for k in ('revenue_yoy_pct','net_profit','deducted_net_profit','holder_equity_total')]
        if not all(_number(value) for value in values) or type(row.get('is_st')) is not bool or type(row.get('is_star_st')) is not bool:
            raise ValueError('missing_financial_or_st_fact')
        if row.get('st_as_of') != as_of:
            raise ValueError('st_status_not_current')
        if (values[0] < 0 or values[1] < 0 or values[2] < 0 or values[3] <= 0
                or row['is_st'] or row['is_star_st'] or opinion != 'standard_unqualified'):
            reasons=[code for failed,code in ((values[0]<0,'revenue_yoy_negative'),(values[1]<0,'net_profit_negative'),
                (values[2]<0,'deducted_net_profit_negative'),(values[3]<=0,'holder_equity_not_positive'),
                (row['is_st'] or row['is_star_st'],'current_st_or_star_st'),(opinion!='standard_unqualified','nonstandard_annual_audit')) if failed]
            return 'excluded', ','.join(reasons)
        return 'clear', None
    except (ValueError, TypeError, KeyError, OSError, OverflowError) as exc:
        return 'unknown', str(exc)


def _public_reasons(reason):
    messages={'missing_financial_evidence':'缺少当前财务及ST核验凭证','missing_published_on':'缺少当期实际披露日期',
        'missing_report_period':'缺少当期报告期','missing_audit_published_on':'缺少年报实际披露日期',
        'missing_financial_or_st_fact':'财务数值或当前ST/*ST字段仍待核实','revenue_yoy_negative':'营业收入同比下降',
        'net_profit_negative':'当期净利润为负','deducted_net_profit_negative':'当期扣非归母净利润为负',
        'holder_equity_not_positive':'总股东权益（含少数股东）不为正','current_st_or_star_st':'当前为ST或*ST',
        'nonstandard_annual_audit':'最近年度审计并非标准无保留意见','annual_audit_opinion_unverified':'最近年度审计意见未核实',
        'latest_annual_directory_not_bound':'最近已披露年度目录尚未与本股及核实日绑定','latest_annual_directory_unavailable':'报告目录中没有可核实的已披露年报期','financial_report_stale_over_240_days':'财务报告期距核实日超过240自然日，按保守数据新鲜度策略排除','latest_annual_audit_period_missing':'缺少最近已披露年度审计核验','catalogue_name_indicates_st_or_delisting':'当前目录名称含ST或退市标识',
        'provider_latest_report_directory_not_bound':'最新报告期尚未与供应商收入目录凭证绑定',
        'stale_or_different_risk_policy':'财务缓存日期或风险策略不一致','st_status_not_current':'ST状态不是本次核实日期'}
    return [dict(code=code,message=messages.get(code,code)) for code in str(reason).split(',')]


def inspect_inputs(path, expected_as_of):
    """Verify fixed local manifest against actual immutable SQLite coverage.

    The existence of a manifest/proof is not a remote provider authentication
    service: only the root/provider may populate this fixed server-owned path.
    """
    if not Path(path).is_file():
        raise ValueError('missing_verified_input_manifest')
    manifest = json.loads(Path(path).read_text())
    if manifest.get('kind') != 'verified_screening_inputs_v1':
        raise ValueError('unsupported_verified_input_manifest')
    as_of = manifest.get('as_of')
    date.fromisoformat(as_of)
    if not expected_as_of or as_of != expected_as_of:
        raise ValueError(f'最新行情为 {expected_as_of}，前复权资料截至 {as_of}，暂不使用旧的 60 日窗口')
    ds = manifest.get('dataset', {})
    if (ds.get('price_basis') != 'qfq' or ds.get('status') != 'root_provider_verified'
            or ds.get('as_of') != as_of or not ds.get('generation_id')
            or not all(isinstance(ds.get(k), str) and ds[k].strip() for k in ('provider','adjustment_source','factor_source'))):
        raise ValueError('qfq_generation_not_verified')
    checked = {}
    _proof(ds.get('evidence'), checked)
    _proof(ds.get('catalogue_evidence'), checked)
    if not isinstance(ds.get('directory_as_of'),str):
        raise ValueError('provider_directory_date_missing')
    date.fromisoformat(ds['directory_as_of'])
    db = Path(ds.get('db_path', ''))
    if not db.is_absolute() or not db.is_file() or not re.fullmatch('[0-9a-f]{64}', str(ds.get('db_sha256'))):
        raise ValueError('verified_qfq_database_missing')
    wal = Path(str(db)+'-wal')
    if wal.exists() and wal.stat().st_size:
        raise ValueError('qfq_database_is_not_immutable_checkpoint')
    if _sha(db) != ds['db_sha256']:
        raise ValueError('qfq_database_hash_changed')
    catalogue = ds.get('catalogue')
    coverage = ds.get('coverage')
    if (not isinstance(catalogue, list) or not catalogue or not isinstance(coverage,list)
            or any(not isinstance(r,dict) for r in catalogue+coverage)
            or len({r.get('symbol') for r in catalogue}) != len(catalogue)
            or len({r.get('symbol') for r in coverage}) != len(coverage)):
        raise ValueError('invalid_catalogue_or_coverage')
    expected = {r['symbol']: r for r in catalogue}
    cov = {r['symbol']: r for r in coverage}
    if (set(cov) != set(expected) or ds.get('catalogue_stocks') != len(expected)
            or ds.get('coverage_complete') is not True):
        raise ValueError('qfq_full_market_coverage_incomplete')
    conn = sqlite3.connect('file:'+str(db)+'?mode=ro', uri=True)
    try:
        actual = conn.execute('SELECT s.symbol,s.name,s.exchange,COUNT(b.date),MIN(b.date),MAX(b.date) FROM stocks s LEFT JOIN bars b ON b.symbol=s.symbol GROUP BY s.symbol ORDER BY s.symbol').fetchall()
        if {r[0] for r in actual} != set(expected):
            raise ValueError('qfq_catalogue_does_not_match_actual_database')
        no_history=0;with_history=0
        for symbol,name,exchange,count,first,last in actual:
            item=cov[symbol]
            if (expected[symbol].get('exchange') != exchange or item.get('exchange') != exchange
                    or type(item.get('row_count')) is not int or item.get('row_count') != count
                    or item.get('first_date') != first or item.get('last_date') != last):
                raise ValueError('qfq_actual_coverage_mismatch:'+str(symbol))
            if count==0:
                if item.get('status')!='provider_no_history' or first is not None or last is not None:
                    raise ValueError('unexplained_missing_qfq_history:'+str(symbol))
                _proof(item.get('evidence'),checked)
                no_history+=1
            else:
                if item.get('status')=='provider_no_history':raise ValueError('nohistory_status_contradicts_price_rows:'+str(symbol))
                if last > as_of:raise ValueError('future_qfq_history:'+str(symbol))
                with_history+=1
        if (ds.get('covered_stocks')!=with_history or ds.get('provider_no_history_stocks',0)!=no_history
                or ds.get('accounted_stocks',len(expected))!=with_history+no_history):
            raise ValueError('qfq_full_market_coverage_incomplete')
        if max((r[5] for r in actual if r[3]),default=None) != as_of:
            raise ValueError('qfq_database_as_of_is_stale')
    finally:
        conn.close()
    financial=manifest.get('financial_records')
    if not isinstance(financial,dict):financial={}
    suffix={'SSE':'SH','SZSE':'SZ','BSE':'BJ','SH':'SH','SZ':'SZ','BJ':'BJ'}
    if any(expected[symbol].get('exchange') not in suffix for symbol in expected):
        raise ValueError('unsupported_provider_exchange')
    risk={symbol:_risk(financial.get(symbol),as_of,checked,symbol+'.'+suffix[expected[symbol]['exchange']]) for symbol in expected}
    for symbol,name,exchange,count,first,last in actual:
        if 'ST' in name.upper() or '退' in name:risk[symbol]=('excluded','catalogue_name_indicates_st_or_delisting')
    counts=Counter(state for state,reason in risk.values())
    public={k:ds[k] for k in ('price_basis','generation_id','provider','as_of','catalogue_stocks','covered_stocks','coverage_complete','adjustment_source','factor_source')}
    public.update(accounted_stocks=len(expected),stocks_with_history=with_history,provider_no_history_stocks=no_history,directory_as_of=ds['directory_as_of'])
    return manifest, public, risk, dict(report_age_limit_days=REPORT_AGE_LIMIT_DAYS,catalogue_stocks=len(expected),records=sum(symbol in financial for symbol in expected),
                                     verified_clear=counts['clear'],rejected=counts['excluded'],unknown=counts['unknown'])


def _frequency(n, positive):
    if not n:
        return None,None
    z=1.959963984540054;p=positive/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den
    radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return p,[max(0.,center-radius),min(1.,center+radius)]


def _summarise_cases(matches):
    """Short-trade frequency of the displayed subset. Keep the five-day replay explicitly separate."""
    n=len(matches)
    positive=sum(m['t1']['return_pct']>0 for m in matches)
    frequency,interval=_frequency(n,positive)
    scores=np.array([m['score'] for m in matches])
    returns=np.array([m['followup_return_pct'] for m in matches])
    excess=returns-[m['five_day_market_median_pct'] for m in matches]
    days=Counter(m['match_end_date'] for m in matches)
    common,count=days.most_common(1)[0] if days else (None,0)
    return dict(sample_count=n,positive_count=positive,frequency=frequency,positive_rate=frequency,wilson_95_interval=interval,
                match_date_count=len(days),most_common_match_end=common,most_common_match_count=count,
                five_day_positive_count=int((returns>0).sum()),five_day_positive_days_total=sum(m['five_day_positive_days'] for m in matches),
                five_day_mean_return_pct=float(returns.mean()) if n else None,
                five_day_weighted_excess_pct=float(np.average(excess,weights=np.maximum(scores,1.))) if n else None,
                match_mean_score=float(scores.mean()) if n else None,match_min_score=float(scores.min()) if n else None,
                match_max_score=float(scores.max()) if n else None,
                sample_period=dict(start_date=min((m['match_start_date'] for m in matches),default=None),
                                   end_date=max((m['match_end_date'] for m in matches),default=None),
                                   last_followup_date=max((m['end_of_followup_date'] for m in matches),default=None)))


def _st_or_delisting(name):
    return 'ST' in name.upper() or '退' in name


def _recent_prices(bars, scale, offsets):
    """Unadjusted price context only. Never used in matching, eligibility or the index."""
    prices=np.round((bars[:,:4]-offsets[:,None])/scale[:,None],8)
    close=prices[:,3]
    def consecutive(mask):
        return next((n for n,yes in enumerate(mask[::-1]) if not yes),len(mask))
    return dict(close=float(close[-1]),below_one=consecutive(close<1),
                one_price_down=consecutive((prices[1:,1]==prices[1:,2]) & (np.diff(close)<0)))


def _result_rank(target):
    index=target.get('composite_index')
    if index is None:
        return (True,0.,0.,target['symbol'])
    day=target.get('ranking_day',2)
    rise=target['holding']['periods'][1]['positive_count']/20 if day==3 else target.get('analog_up_rate') or 0.
    return (False,day,-index,-(target.get('match_mean_fit') or 0.),-rise,target['symbol'])


# 2026 SZSE notice 481. The 2027 State Council holiday schedule is indicative
# only. Weekend make-up workdays are not exchange sessions.
_CLOSURES = {
    2026: ((101,103),(215,223),(404,406),(501,505),(619,621),(925,927),(1001,1007)),
    2027: ((101,103),(205,213),(403,405),(501,505),(609,609),(915,915),(1001,1007)),
}


def holding_schedule(as_of, horizon=5):
    """Dates only, never read any future target prices to plan an exit."""
    day=date.fromisoformat(as_of)
    sessions=[]
    while len(sessions)<horizon:
        day+=timedelta(days=1)
        if day.year not in _CLOSURES:
            break
        md=day.month*100+day.day
        if day.weekday()<5 and not any(a<=md<=b for a,b in _CLOSURES[day.year]):
            sessions.append(day.isoformat())
    return dict(sessions=sessions, estimated=any(s.startswith('2027-') for s in sessions))


def trade_basis(conn, db_path, symbols, calendar):
    """Invert the export's affine adjustment at entry. Later dividends must not inflate returns."""
    shape=len(symbols),len(calendar)
    scale,offset=np.ones(shape),np.zeros(shape)
    meta=dict(conn.execute('SELECT key,value FROM meta')) if conn.execute("SELECT 1 FROM sqlite_master WHERE name='meta'").fetchone() else {}
    if meta.get('adjustment')!='qfq_affine_corporate_actions':
        return scale,offset
    source=Path(db_path).with_name('market.duckdb')
    if not source.is_file() or _sha(source)!=meta.get('source_sha256'):
        raise ValueError('未能核对前复权对应的原始行情和除权记录')
    import duckdb
    with duckdb.connect(str(source),read_only=True) as raw:
        events=raw.execute('''SELECT thscode,ex_date,dividend_per_share,per_share_bonus,rights_ratio,rights_price
            FROM raw_adjustment_events JOIN
                (SELECT thscode,min(date) first_day,max(date) last_day FROM raw_kline_daily GROUP BY thscode)
            USING(thscode) WHERE ex_date>first_day AND ex_date<=last_day ORDER BY ex_date DESC''').fetchall()
    index={s:i for i,s in enumerate(symbols)}
    calendar=np.asarray(calendar,dtype='datetime64[D]')
    for code,day,cash,bonus,rights,price in events:
        i=index.get(code[:6])
        if i is None:continue
        end=np.searchsorted(calendar,np.datetime64(day))
        scale[i,:end]/=1+bonus+rights
        offset[i,:end]+=scale[i,:end]*((rights*price if rights else 0.)-cash)
    return scale,offset


def _materialize_matches(directory, as_of, matches):
    """Chart bars are read on demand from the job's own verified database."""
    try:
        db_path=json.loads((Path(directory)/'inputs.json').read_text())['dataset']['db_path']
    except (OSError,ValueError,KeyError) as exc:
        raise KeyError('screening inputs unavailable') from exc
    if not Path(db_path).is_file():
        raise KeyError('行情版本已轮换，请重新选股')
    conn=sqlite3.connect('file:'+db_path+'?mode=ro',uri=True)
    try:
        out=[]
        for match in matches:
            actual=conn.execute('SELECT date,open,high,low,close,volume FROM bars WHERE symbol=? AND date>=? AND date<=? ORDER BY date',
                                (match['symbol'],match['match_start_date'],as_of)).fetchall()
            bars=[dict(zip(('date',*OHLC,'volume'),r)) for r in actual]
            if (len(bars)<60+GOAL_DAYS or bars[59]['date']!=match['match_end_date']
                    or bars[59+GOAL_DAYS]['date']!=match['goal']['through']):
                raise KeyError('行情版本已变化，请重新选股')
            extremes=_followup_extremes(bars,59,horizon=SAMPLE_POLICY['followup_bars'])
            out.append(dict(match,bars=bars,followup_extremes=extremes,followup_max_gain_pct=extremes['max_gain']['pct'],
                            outcome=_followup_outcome(bars,59,horizon=SAMPLE_POLICY['followup_bars'])))
        return out
    finally:
        conn.close()


def _technology(row, symbol, exchange, as_of, checked):
    """Unknown evidence is distinct from a verified non-technology industry."""
    try:
        suffix={'SSE':'SH','SZSE':'SZ','BSE':'BJ','SH':'SH','SZ':'SZ','BJ':'BJ'}[exchange]
        if not isinstance(row,dict) or row.get('symbol')!=symbol or row.get('thscode')!=symbol+'.'+suffix:
            return 'unknown'
        tech=row.get('technology_main_business')
        if not isinstance(tech,dict) or type(tech.get('eligible')) is not bool:
            return 'unknown'
        if tech.get('classification_source') in {'eastmoney_primary_industry_f127','hithink_ths_industry_membership'}:
            # Industry membership is a dated observation, not a daily price
            # field. Reuse the latest verified snapshot for later market days;
            # never rewrite its observation date to make it look current.
            snapshot=tech.get('screening_price_as_of') or tech.get('verified_as_of')
            try:
                if (not isinstance(snapshot,str) or date.fromisoformat(snapshot)>date.fromisoformat(as_of)
                        or not current_industry(row,symbol+'.'+suffix,snapshot)):
                    return 'unknown'
            except (ValueError,TypeError):
                return 'unknown'
        elif tech.get('verified_as_of')!=as_of:
            return 'unknown'
        categories=tech.get('categories')
        if not isinstance(categories,list) or any(type(c) is not str or c not in TECH for c in categories):
            return 'unknown'
        if bool(categories)!=tech['eligible']:
            return 'unknown'
        _proof(tech.get('evidence'),checked)
        return 'verified_eligible' if tech['eligible'] else 'verified_nontech'
    except (ValueError,TypeError,KeyError,IndexError,OSError):
        return 'unknown'


def _industry_technology(industry_data, symbol, row, exchange, as_of, checked):
    membership=industry_data['mapping'].get(symbol)
    if membership:
        return 'verified_eligible' if membership['categories'] else 'verified_nontech'
    # A missing Eastmoney fact cannot borrow a THS/SW classification.
    if industry_data.get('source')==INDUSTRY_SOURCE:return 'unknown'
    return _technology(row,symbol,exchange,as_of,checked)


def run_exact(manifest, dataset, risk, technology_only, directory, update, exclude_financial_risk=False,
              *, require_bullish_ma=False, candidate_industry='', candidate_industries=None, match_scope='market', industry_path=None,
              forward_directory=None, minimum_similarity=DEFAULT_SIMILARITY):
    """Apply a hard per-window floor before looking at outcomes or ranking."""
    if not _number(minimum_similarity) or minimum_similarity not in SIMILARITY_LEVELS:
        raise ValueError('最低相似度不在允许范围')
    as_of=manifest['as_of'];directory=Path(directory);model=load_model()
    conn=sqlite3.connect('file:'+manifest['dataset']['db_path']+'?mode=ro',uri=True);conn.execute('BEGIN')
    spool=sqlite3.connect(directory/'cases.sqlite')
    spool.execute('CREATE TABLE cases (query_symbol TEXT,symbol TEXT,start_index INTEGER,end_index INTEGER,followup_index INTEGER,distance REAL,start_date TEXT,end_date TEXT,future_start_date TEXT,future_end_date TEXT,entry REAL,final REAL,last5_mean REAL,positive_days INTEGER,market_return REAL)')
    spool.execute('CREATE INDEX ranked_cases ON cases(query_symbol,distance,symbol,start_index)')
    try:
        stocks=conn.execute('SELECT symbol,name,industry,subindustry,exchange FROM stocks ORDER BY symbol').fetchall()
        names={r[0]:r[1] for r in stocks}
        calendar=np.asarray([r[0] for r in conn.execute('SELECT DISTINCT date FROM bars WHERE date<=? ORDER BY date',(as_of,))],dtype='datetime64[D]')
        if not len(calendar) or str(calendar[-1])!=as_of:
            raise ValueError('行情截止日不是已核验的交易日')
        recent=calendar[-60:]
        industry_data=inspect_industries(manifest,path=industry_path);memberships=industry_data['mapping']
        selected_industries=set(candidate_industries if candidate_industries else [candidate_industry] if candidate_industry else [])
        if selected_industries:technology_only=False;require_bullish_ma=False
        queries=[];rejected=[];checked={};technology_pending=[];market=[]
        selection=dict(catalogue_count=len(stocks),price_eligible=0,ma_eligible=0,qualified_base=0,financial_excluded=0,
                       technology_verified_eligible=0,technology_verified_nontech=0,technology_unknown=0,
                       selected=0,technology_unverified_eligible_for_selection=0,technology_coverage_complete=True)
        financial_records=manifest.get('financial_records')
        if not isinstance(financial_records,dict):financial_records={}
        update(dict(progress=dict(total_history_stocks=len(stocks),processed_history_stocks=0,
                                  history_comparable_stocks=0,total_queries=0,completed_queries=0,
                                  scored_windows=0,qualifying_raw_cases=0,phase='qualifying_targets')))
        for symbol,name,industry,subindustry,exchange in stocks:
            rows=conn.execute('SELECT date,open,high,low,close,volume FROM bars WHERE symbol=? AND date BETWEEN ? AND ? ORDER BY date',
                              (symbol,str(recent[0]),as_of)).fetchall()
            if len(rows)!=60:
                rejected.append(dict(symbol=symbol,reason='incomplete_latest_60_sessions'));continue
            try:
                prices=np.asarray([r[1:5] for r in rows],dtype=float);dates=np.asarray([r[0] for r in rows],dtype='datetime64[D]');volumes=np.asarray([r[5] for r in rows],dtype=float)
                valid,_=valid_history_windows(prices,dates,60,horizon=0,calendar=calendar,volumes=volumes)
                ma={f'ma{n}':float(prices[-n:,3].mean()) for n in (5,10,20,60)}
                if not valid[0] or not np.array_equal(dates,recent) or prices[:,1].max()<=prices[:,2].min():
                    raise ValueError('ma_or_actual_daily_query_not_eligible')
            except (ValueError,TypeError,IndexError):
                rejected.append(dict(symbol=symbol,reason='ma_or_actual_daily_query_not_eligible'));continue
            selection['price_eligible']+=1
            # The ranker compares each target with every valid stock of the same day.
            market.append((symbol,np.column_stack([prices,volumes])))
            bullish=ma['ma5']>ma['ma10']>ma['ma20']>ma['ma60']
            selection['ma_eligible']+=int(bullish)
            membership=memberships.get(symbol)
            if selected_industries and (not membership or membership['id'] not in selected_industries):
                rejected.append(dict(symbol=symbol,reason='outside_candidate_industry' if membership else 'candidate_industry_unverified'));continue
            if require_bullish_ma and not bullish:
                rejected.append(dict(symbol=symbol,reason='ma_or_actual_daily_query_not_eligible'));continue
            selection['qualified_base']+=1
            technology=_industry_technology(industry_data,symbol,financial_records.get(symbol),exchange,as_of,checked)
            selection['technology_'+technology]+=1
            if technology=='unknown':technology_pending.append(dict(symbol=symbol,name=name))
            state,reason=risk[symbol]
            if _st_or_delisting(name):
                state,reason='excluded','catalogue_name_indicates_st_or_delisting'
            if exclude_financial_risk and state!='clear':
                selection['financial_excluded']+=1
                rejected.append(dict(symbol=symbol,reason=reason,financial_status=state));continue
            if technology=='unknown':selection['technology_unverified_eligible_for_selection']+=1
            if technology_only and technology!='verified_eligible':
                rejected.append(dict(symbol=symbol,reason='technology_main_business_not_verified' if technology=='unknown' else 'verified_non_technology_industry'));continue
            if match_scope=='same_industry' and not membership:
                rejected.append(dict(symbol=symbol,reason='same_industry_membership_unverified'));continue
            queries.append(dict(symbol=symbol,name=name,industry=industry,subindustry=subindustry,prices=prices,ma=ma,query_start_date=str(dates[0]),query_end_date=str(dates[-1]),
                                query_bars=[dict(zip(('date',*OHLC,'volume'),r)) for r in rows]))
            if membership:
                queries[-1].update(industry_id=membership['id'],industry=membership['name'],subindustry=membership['name'],
                                   industry_observation=membership)
            tech=financial_records.get(symbol,{}).get('technology_main_business') or {}
            if not membership and industry_data.get('source')!=INDUSTRY_SOURCE and tech.get('classification_source') in {'eastmoney_primary_industry_f127','hithink_ths_industry_membership'}:
                queries[-1]['industry_observation']=dict(source=tech['classification_source'],industry=tech['actual_classification'],
                    observed_at=tech['classification_observed_at'],screening_price_as_of=tech['screening_price_as_of'],classification_date=None)
                if tech['classification_source']=='hithink_ths_industry_membership':
                    queries[-1]['industry_observation'].update(classification_system=tech['classification_system'],industry_index=tech['industry_index'])
        selection['selected']=len(queries)
        selection['technology_coverage_complete']=selection['technology_unknown']==0
        progress=dict(total_history_stocks=len(stocks),processed_history_stocks=0,history_comparable_stocks=0,
                      total_queries=len(queries),completed_queries=0,scored_windows=0,qualifying_raw_cases=0,
                      phase='exact_market_scan' if queries else 'qualification_complete')
        warnings=[]
        if technology_only and selection['technology_unverified_eligible_for_selection']:
            warnings.append(f"{selection['technology_unverified_eligible_for_selection']}只候选的科技行业资料未核实；仅处理已核实候选。")
        update(dict(progress=progress,rejected=rejected,selection_summary=selection,warnings=warnings,
                    industry_coverage=industry_data['coverage'],
                    technology_coverage_complete=selection['technology_coverage_complete'],
                    technology_pending_verification=technology_pending))
        if not queries:
            missing=technology_only and selection['technology_unverified_eligible_for_selection']>0
            reason=('technology_pending_verification' if missing else 'no_candidate_industry_targets' if selected_industries else
                    'no_verified_same_industry_targets' if match_scope=='same_industry' else 'no_ma_candidates' if require_bullish_ma and not selection['ma_eligible'] else
                    'no_verified_technology_candidates' if technology_only and not missing and not selection['financial_excluded'] else 'no_eligible_targets')
            # Completion covers qualification of the verified set, not unknown industries.
            return dict(status='completed',complete=True,results=[],
                        selection_summary=selection,progress=progress,warnings=warnings,
                        technology_coverage_complete=selection['technology_coverage_complete'],
                        technology_pending_verification=technology_pending,
                        history_search_period=dict(first_date=None,last_date=None),
                        empty_reason=reason,blocked_reasons=[])
        # Aligned OHLCV panel; every valid 60-bar window is described, every valid history window is labelled.
        market_index={symbol:k for k,(symbol,_) in enumerate(market)}
        row_of={symbol:k for k,(symbol,*_) in enumerate(stocks)}
        panel=np.ones((len(stocks),len(calendar),5));valid60=np.zeros((len(stocks),len(calendar)),bool)
        labelled=np.zeros((len(stocks),len(calendar)),bool);horizon=SAMPLE_POLICY['followup_bars']
        target_symbols={q['symbol'] for q in queries};history_first=None;history_last=None
        audit=dict(invalid_windows=0,date_gap_windows=0,missing_market_session_windows=0,invalid_volume_windows=0)
        last_report=0.
        def report(force=False):
            nonlocal last_report
            if force or time.monotonic()-last_report>=1:
                update(dict(progress=dict(progress),history_search_period=dict(first_date=history_first,last_date=history_last),audit=dict(audit)))
                last_report=time.monotonic()
        for k,(symbol,name,industry,subindustry,exchange) in enumerate(stocks):
            rows=conn.execute('SELECT date,open,high,low,close,volume FROM bars WHERE symbol=? AND date<=? ORDER BY date',(symbol,as_of)).fetchall()
            if rows:
                history_first=min(history_first or rows[0][0],rows[0][0]);history_last=max(history_last or rows[-1][0],rows[-1][0])
            if len(rows)>=60:
                try:
                    prices=np.asarray([r[1:5] for r in rows],dtype=float);dates=np.asarray([r[0] for r in rows],dtype='datetime64[D]');volumes=np.asarray([r[5] for r in rows],dtype=float)
                    columns=np.searchsorted(calendar,dates)
                    ok60,_=valid_history_windows(prices,dates,60,horizon=0,calendar=calendar,volumes=volumes)
                    indices=np.array([],dtype=int)
                    if len(rows)>=60+GOAL_DAYS:
                        valid,counts=valid_history_windows(prices,dates,60,horizon=GOAL_DAYS,calendar=calendar,volumes=volumes)
                        for key,source in (('invalid_windows','invalid'),('date_gap_windows','date_gap'),('missing_market_session_windows','missing_session'),('invalid_volume_windows','invalid_volume')):audit[key]+=counts[source]
                        valid &= dates[59+GOAL_DAYS:]<recent[0]
                        valid &= (np.lib.stride_tricks.sliding_window_view(prices[:,1],60)[:-GOAL_DAYS].max(1) >
                                  np.lib.stride_tricks.sliding_window_view(prices[:,2],60)[:-GOAL_DAYS].min(1))
                        indices=np.flatnonzero(valid)
                    panel[k,columns,:4]=prices;panel[k,columns,4]=volumes
                    valid60[k,columns[np.flatnonzero(ok60)+59]]=True
                    labelled[k,columns[indices+59]]=True
                    progress['history_comparable_stocks']+=int(bool(len(indices)) and bool(target_symbols-{symbol}))
                except (ValueError,TypeError):
                    pass
            progress['processed_history_stocks']+=1
            report()
        close=panel[:,:,3];hist_rows,hist_ends=np.nonzero(labelled)
        progress['phase']='descriptors';report(True)
        # Match on the 60 bars alone. Neither the next prices nor their returns enter the distances.
        embed_rows=lambda r,e:ohlc_windows(panel,r,e)
        reference=model['match']['similarity_reference']
        today=len(calendar)-1;market_rows=np.asarray([row_of[symbol] for symbol,_ in market])
        if not valid60[market_rows,today].all():raise ValueError('market cross-section and history windows disagree')
        # Every eligible stock is compared to every distinct historical stock, independent of outcome.
        progress['phase']='analog_matching';report(True)
        queries60=embed_rows(market_rows,np.full(len(market_rows),today))
        R,E,D=nearest_by_stock(queries60,market_rows,embed_rows,hist_rows,hist_ends,
                               k=int(model['match']['k']),counter=progress,on_block=report,candle_floor=minimum_similarity)
        if match_scope=='same_industry':
            for group in {q.get('industry_id') for q in queries}:
                selected=np.array([market_index[q['symbol']] for q in queries if q.get('industry_id')==group])
                allowed=np.asarray([memberships.get(s[0],{}).get('id')==group for s in stocks])[hist_rows]
                subset=market_rows[selected]
                R[selected],E[selected],D[selected]=nearest_by_stock(queries60[selected],subset,
                    embed_rows,hist_rows[allowed],hist_ends[allowed],k=SAMPLE_POLICY['maximum_matches'],candle_floor=minimum_similarity)
        # The raw contour threshold is mandatory even when the candle fit is very strong.
        similarity=similarity_score(D,reference)
        twentieth=np.full(len(market),np.nan)
        if R.shape[1]>=20:
            twentieth=np.where(R[:,19]>=0,similarity.min(1),np.nan)
        found=(R>=0)&(similarity>=minimum_similarity)
        R[~found]=-1;E[~found]=-1
        # Only now, with the neighbours fixed, inspect the following sessions.
        symbols=[s[0] for s in stocks]
        limits=up_limits(symbols,calendar)
        scale,offsets=trade_basis(conn,manifest['dataset']['db_path'],symbols,calendar)
        payoff,outcomes=t1_payoff(panel[:,:,0],close,labelled,limits,offsets)
        moves=np.full(close.shape,np.nan)
        if len(hist_ends):moves[hist_rows,hist_ends]=close[hist_rows,hist_ends+horizon]/close[hist_rows,hist_ends]-1
        market_move=np.full(len(calendar),np.nan);observed=np.unique(hist_ends)
        if len(observed):market_move[observed]=np.nanmedian(moves[:,observed],axis=0)
        case_outcome=np.where(found,outcomes[np.maximum(R,0),np.maximum(E,0)],np.nan)
        case_return=np.where(found,payoff[np.maximum(R,0),np.maximum(E,0)],np.nan)
        day3_return=np.full_like(case_return,np.nan)
        has_cases=found.any(axis=1)
        risky=np.asarray([_st_or_delisting(names[symbol]) for symbol,_ in market])
        fit,candles,same,moves,wick,worst,trigger=[np.full(R.shape,np.nan) for _ in range(7)]
        first_days=np.zeros(R.shape,int)
        no_fill=np.zeros(R.shape,bool)
        mi,ki=np.nonzero(found)
        for begin in range(0,len(mi),4096):
            pos=(mi[begin:begin+4096],ki[begin:begin+4096])
            r,e=R[pos],E[pos]
            fit[pos],candles[pos],same[pos],moves[pos],wick[pos]=candle_fit(
                queries60[pos[0]],embed_rows(r,e),similarity[pos],minimum_similarity)
            shift=offsets[r,e+1]
            no_fill[pos]=t1_blocked(panel[r,e+1,0]-shift,close[r,e]-shift,limits[r,e+1])
            third=(close[r,e+3]-shift)/(panel[r,e+1,0]-shift)-1
            day3_return[pos]=np.where(no_fill[pos] | (np.abs(third)<1e-12),0.,third)
            window=(r[:,None], e[:,None]+np.arange(1,GOAL_DAYS+1))
            first_days[pos],worst[pos],trigger[pos]=net_goal_paths(panel[window][:,:,:4],scale[window],offsets[window],no_fill[pos])
        early2,early3=early_close_counts(case_return,day3_return)
        early=(early2+.5*early3)/SAMPLE_POLICY['minimum_matches']
        up_count,up_rate,gain,index,ranked,parts=goal_index(case_return,similarity,risky,fit,first_days,minimum_similarity,early=early)
        # The second group cannot change the day-2 pool or its percentiles.
        skip3=risky | (up_count<=10) | np.isfinite(index)
        up3,_,_,index3,extra,parts3=goal_index(day3_return,similarity,skip3,fit,first_days,minimum_similarity,early=early)
        index[extra]=index3[extra];parts[extra]=parts3[extra]
        strong=gain_floor_counts(case_return)
        strong3=gain_floor_counts(day3_return)
        schedule=holding_schedule(as_of)
        plans={};goals={}
        for m in np.flatnonzero(found.sum(1)==SAMPLE_POLICY['minimum_matches']):
            r,e=R[m],E[m]
            shift=offsets[r,e+1]
            buys=panel[r,e+1,0]-shift
            exits=close[r[:,None],e[:,None]+np.arange(2,6)]-shift[:,None]
            blocked=no_fill[m]
            plan=holding_period(buys,exits,blocked)
            if (plan is None or plan['periods'][0]['positive_count']!=up_count[m]
                    or plan['periods'][0]['gain_floor_count']!=strong[m]
                    or plan['periods'][1]['positive_count']!=up3[m]
                    or plan['periods'][1]['gain_floor_count']!=strong3[m]):
                raise ValueError('持股期与第 2、3 日匹配统计不一致')
            plans[m]=plan
            goals[m]=goal_summary(first_days[m],worst[m],blocked)
            goals[m].update(close6_day2=int(early2[m]),close6_day3_new=int(early3[m]))
        percentile=np.full(len(market),np.nan);market_rank=np.zeros(len(market),int)
        if len(ranked):
            market_rank[ranked]=np.arange(1,len(ranked)+1)
            percentile[ranked]=1.-(market_rank[ranked]-.5)/len(ranked)
        if forward_directory is not None and match_scope=='market' and minimum_similarity==DEFAULT_SIMILARITY:
            # Freeze today's whole-market ranking before any of its outcomes exist; never rewrite a day.
            frozen=Path(forward_directory)/f'{as_of}--{COMPOSITE_INDEX_DEFINITION}.json'
            if not frozen.exists():
                frozen.parent.mkdir(parents=True,exist_ok=True)
                ma_bull=[bool(b[-5:,3].mean()>b[-10:,3].mean()>b[-20:,3].mean()>b[:,3].mean()) for _,b in market]
                _write(frozen,dict(as_of=as_of,query_start_date=str(recent[0]),method=COMPOSITE_INDEX_DEFINITION,db_sha256=manifest['dataset'].get('db_sha256'),ranked=len(ranked),
                                   minimum_similarity=minimum_similarity, index_points=INDEX_POINTS,goal_policy=GOAL_POLICY,gain_floor=GAIN_FLOOR,
                                   other_symbols=[market[i][0] for i in np.flatnonzero(~risky & (market_rank==0))],
                                   rows=[dict(symbol=market[i][0],composite_index=float(index[i]),market_rank=int(market_rank[i]),
                                              match_mean_score=float(similarity[i].mean()),match_mean_fit=float(fit[i].mean()),
                                              holding_days=plans[i]['days'],goal=goals[i],index_points=dict(zip(INDEX_POINTS,parts[i].tolist())),
                                              up=int(up_count[i]),gain_floor_count=int(strong[i]),n=int(found[i].sum()),analog_up_rate=float(up_rate[i]),mean_gain_pct=float(gain[i]),
                                              top=1.-float(percentile[i]),ma_bullish=ma_bull[i]) for i in ranked]))
        rank_day=np.zeros(len(market),int)
        rank_day[ranked]=2
        if len(extra):
            rank_day[extra]=3
            market_rank[extra]=np.arange(1,len(extra)+1)
            percentile[extra]=1.-(market_rank[extra]-.5)/len(extra)
        for query in queries:
            m=market_index[query['symbol']]
            rows_,ends_,dist_=R[m],E[m],D[m]
            cases=[]
            for r,e,d in zip(rows_,ends_,dist_):
                if r<0:continue
                r,e=int(r),int(e);future=close[r,e+1:e+horizon+1];entry=float(close[r,e]);final=float(future[-1])
                cases.append((query['symbol'],stocks[r][0],e-59,e,e+horizon,float(d),str(calendar[e-59]),str(calendar[e]),str(calendar[e+1]),str(calendar[e+horizon]),
                              entry,final,float(future.mean()),int(np.count_nonzero(future>entry)) if final>entry else 0,float(market_move[e])))
            spool.executemany('INSERT INTO cases VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',cases)
            progress['qualifying_raw_cases']+=len(cases)
        spool.commit()
        results=[];progress['phase']='deduplicate_and_summarize'
        (directory/'targets').mkdir(exist_ok=True)
        for query in queries:
            rows=spool.execute('SELECT symbol,start_index,end_index,followup_index,distance,start_date,end_date,future_start_date,future_end_date,entry,final,last5_mean,positive_days,market_return FROM cases WHERE query_symbol=? ORDER BY rowid',(query['symbol'],)).fetchall()
            m=market_index[query['symbol']]
            reason=('st_or_delisting_name' if risky[m] else 'no_analogs' if not has_cases[m]
                    else 'insufficient_analogs' if found[m].sum()<SAMPLE_POLICY['minimum_matches']
                    else 'not_majority' if up_count[m]*2<=SAMPLE_POLICY['minimum_matches']
                    else 'insufficient_gain' if not market_rank[m] else None)
            top=None if reason else 1.-float(percentile[m])
            r,e=R[m,found[m]],E[m,found[m]]
            returns=case_return[m,found[m]]
            blocked=no_fill[m,found[m]]
            day1_up=(close[r,e+1]>panel[r,e+1,0]) & ~blocked
            matches=[]
            for k,(symbol,start,end,future,distance,begin,finish,future_begin,future_end,entry,final,last5_mean,positive_days,market_return) in enumerate(rows):
                membership=memberships.get(symbol,{});row=row_of[symbol];first=float(close[row,start])
                if row!=R[m,k] or end!=E[m,k] or end+GOAL_DAYS>=today-59:
                    raise ValueError('K 线案例与统计窗口不一致')
                day=int(first_days[m,k])
                price=float(trigger[m,k]) if day else None
                goal=dict(first_day=day or None,first_date=str(calendar[end+day]) if day else None,
                          through=str(calendar[end+GOAL_DAYS]),trigger_price=price,
                          chart_price=price*float(scale[row,end+day])+float(offsets[row,end+day]) if day else None,
                          worst_pct=None if blocked[k] else float(worst[m,k]))
                buy=float(panel[row,end+1,0]);sell=float(close[row,end+2])
                pay=float(payoff[row,end]);excess=float(outcomes[row,end])
                offset=float(offsets[row,end+1])
                trade=dict(buy_date=future_begin,buy_open=buy,sell_date=str(calendar[end+2]),sell_close=sell,
                           day3_date=str(calendar[end+3]),day3_close=float(close[row,end+3]),day3_return_pct=float(day3_return[m,k])*100,
                           basis_offset=offset,basis_scale=float(scale[row,end+1]),
                           blocked=bool(blocked[k]),return_pct=pay*100,
                           market_return_pct=(pay-excess)*100,excess_return_pct=excess*100)
                matches.append(dict(symbol=symbol,name=names[symbol],score=float(similarity_score(distance,reference)),distance=distance,match_start=0,match_end=59,
                                    industry=membership.get('name',''),subindustry=membership.get('name',''),industry_id=membership.get('id'),
                                    match_start_date=begin,match_end_date=finish,end_of_followup_date=future_end,followup_horizon=horizon,
                                    range_change_pct=(entry/first-1)*100,followup_return_pct=(final/entry-1)*100,
                                    fit=float(fit[m,k]),candle_score=float(candles[m,k]),same_body=int(same[m,k]),
                                    same_move=int(moves[m,k]),wick_overlap_pct=float(wick[m,k]),goal=goal,
                                    t1=trade,five_day_market_median_pct=market_return*100,five_day_positive_days=positive_days))
            target={k:v for k,v in query.items() if k!='prices'}
            stock=market_rows[m]
            target['recent_prices']=_recent_prices(query['prices'],scale[stock,-60:],offsets[stock,-60:])
            target.update(_summarise_cases(matches),status='complete' if matches else 'no_samples',
                          ranking_eligible=not reason,ranking_reasons=[reason] if reason else [],
                          minimum_similarity=minimum_similarity,
                          twentieth_similarity=float(twentieth[m]) if np.isfinite(twentieth[m]) else None,
                          index_points=None if reason else dict(zip(INDEX_POINTS,parts[m].tolist())),
                          holding=plans.get(m),goal=goals.get(m),
                          match_mean_fit=float(fit[m,found[m]].mean()) if matches else None,
                          mean_candle_score=float(candles[m,found[m]].mean()) if matches else None,
                          mean_same_body=float(same[m,found[m]].mean()) if matches else None,
                          composite_index=None if reason else float(index[m]),
                          composite_index_status='st_or_delisting_excluded' if risky[m] else reason or 'shape_early_close6',
                          ranking_day=None if reason else int(rank_day[m]),
                          model_score=None if reason else float(index[m]),
                          analog_mean_gain_pct=float(gain[m]) if up_count[m] else None,
                          analog_mean_loss_pct=float(returns[returns<0].mean())*100 if (returns<0).any() else None,
                          gain_floor_count=int(strong[m]),
                          analog_count=len(returns),analog_up_count=int(up_count[m]),analog_blocked_count=int(blocked.sum()),
                          analog_day1_up_rate=float(day1_up.mean()) if len(returns) else None,
                          analog_outperform_rate=float((case_outcome[m,found[m]]>0).mean()) if len(returns) else None,
                          analog_up_rate=float(up_rate[m]) if len(returns) else None,
                          analog_mean_return_pct=float(returns.mean())*100 if len(returns) else None,
                          analog_excess_return_pct=float(case_outcome[m,found[m]].mean())*100 if len(returns) else None,
                          analog_big_rate=float((returns>=.05).mean()) if len(returns) else None,
                          analog_loss5_rate=float((returns<=-.05).mean()) if len(returns) else None,
                          market_rank=None if reason else int(market_rank[m]),market_size=len(extra) if rank_day[m]==3 else len(ranked),market_top_fraction=top,
                          confidence=None,forecast_probability=None,
                          displayed_matches_count=len(matches),
                          interval_note='第 2 日上涨占比未扣费，净赚 6% 按买卖各 0.10% 估算，均只描述历史。')
            target.update(detail_available=True,detail_url=f"/api/screening/jobs/{directory.name}/targets/{query['symbol']}")
            if target['analog_count']!=target['sample_count'] or target['analog_up_count']!=target['positive_count']:
                raise ValueError('匹配案例和排序依据不一致')
            _write(directory/'targets'/(query['symbol']+'.json'),dict(target,matches=matches))
            results.append({key:value for key,value in target.items() if key not in {'query_bars','matches'}})
            progress['completed_queries']+=1
            report()
        results.sort(key=_result_rank)
        progress['phase']='completed'
        return dict(status='completed',results=results,progress=progress,audit=audit,
                    query_sessions=recent.astype(str).tolist(),holding_schedule=schedule,goal_schedule=holding_schedule(as_of,GOAL_DAYS),
                    result_rank_policy=RESULT_RANK_POLICY,composite_index_definition=COMPOSITE_INDEX_DEFINITION,
                    ranking_model=dict(method=model['method'],analog_matches=int(model['match']['k'])),
                    history_search_period=dict(first_date=history_first,last_date=history_last),complete=True,selection_summary=selection,
                    technology_coverage_complete=selection['technology_coverage_complete'],
                    technology_pending_verification=technology_pending,
                    warnings=warnings+[('财务风险筛选只针对当前目标；历史案例不是财务安全担保。' if exclude_financial_risk else '本次未启用财务风险过滤。'),'当前目录可能存在幸存者偏差；样本频率不是收益预测。',
                              f'每例轮廓相似度至少 {minimum_similarity:g}%，须满 20 只不同股票且第 2 日过半上涨。第 2 日上涨案例中至少三分之二涨到 {GAIN_FLOOR["minimum_pct"]:g}% 的优先，第 3 日才满足两项要求的单列。'])
    finally:
        spool.close();conn.close()


class ScreeningJobs:
    def __init__(self, directory, input_path, expected_as_of):
        self.directory=Path(directory);self.input_path=Path(input_path);self.expected_as_of=expected_as_of;self.directory.mkdir(parents=True,exist_ok=True)
        self.lock=threading.RLock();self.work=queue.Queue();self.cached=None;self.cache_paths=()
        for path in self.directory.glob('*/job.json'):
            try:
                job=json.loads(path.read_text())
                if job['status'] in {'queued','running'}:
                    job.update(status='interrupted',error='服务已重启；未完成扫描不发布频率。',updated_at=_now(),results=[])
                    _write(path,job)
            except (OSError,ValueError,KeyError):pass
        threading.Thread(target=self._worker,daemon=True,name='screening-exact-worker').start()

    def _inspect(self):
        with self.lock:
            expected=self.expected_as_of() if callable(self.expected_as_of) else self.expected_as_of
            def stamp(path):
                try:
                    stat=Path(path).stat();return (str(path),stat.st_mtime_ns,stat.st_size,stat.st_ino)
                except OSError:return (str(path),None)
            signature=(expected,stamp(self.input_path),tuple(stamp(p) for p in self.cache_paths))
            if self.cached and self.cached[0]==signature:return self.cached[1]
            initial_manifest_stamp=signature[1]
            result=inspect_inputs(self.input_path,expected)
            paths={result[0]['dataset']['db_path']}
            def collect(value):
                if isinstance(value,dict):
                    if isinstance(value.get('path'),str) and 'sha256' in value:paths.add(value['path'])
                    for item in value.values():collect(item)
                elif isinstance(value,list):
                    for item in value:collect(item)
            collect(result[0]);self.cache_paths=tuple(sorted(paths))
            signature=(expected,stamp(self.input_path),tuple(stamp(p) for p in self.cache_paths))
            if signature[1] != initial_manifest_stamp:
                raise ValueError('verified_input_manifest_changed_during_validation')
            self.cached=(signature,result)
            return result

    def status(self):
        try:
            manifest,dataset,risk,finance=self._inspect()
            names={r['symbol']:r.get('name',r['symbol']) for r in manifest['dataset']['catalogue']}
            exclusions=[dict(symbol=symbol,name=names.get(symbol,symbol),
                            status='rejected' if state=='excluded' else 'unknown',reasons=_public_reasons(reason))
                        for symbol,(state,reason) in risk.items() if state!='clear']
            financial=manifest.get('financial_records');checked={}
            if not isinstance(financial,dict):financial={}
            industry_data=inspect_industries(manifest);memberships=industry_data['mapping']
            technology=Counter(_industry_technology(industry_data,row['symbol'],financial.get(row['symbol']),row['exchange'],manifest['as_of'],checked)
                               for row in manifest['dataset']['catalogue'])
            technology_coverage=dict(catalogue_stocks=len(names),verified_eligible=technology['verified_eligible'],
                                     verified_nontech=technology['verified_nontech'],unknown=technology['unknown'])
            return dict(available=True,blocked_reasons=[],dataset=dataset,financial_coverage=finance,financial_exclusions=exclusions,
                        technology_coverage=technology_coverage,
                        industries=industry_data['industries'],industry_coverage=industry_data['coverage'],
                        source_metadata=dict(industry_source=industry_data.get('source'),system=industry_data.get('system'),coverage=industry_data['coverage'],
                                             source_complete=industry_data.get('source_complete',False),collection_stop=industry_data.get('collection_stop')),
                        exclude_financial_risk=False,
                        latest_job_id=self._latest(dataset),sample_policy=SAMPLE_POLICY,financial_policy=POLICY)
        except (ValueError,TypeError,KeyError,OSError,sqlite3.Error,OverflowError) as exc:
            return dict(available=False,blocked_reasons=[dict(code='verified_inputs_unavailable',message=str(exc))],
                        dataset=None,financial_coverage=None,financial_exclusions=[],technology_coverage=None,industries=[],industry_coverage=None,
                        source_metadata=dict(industry_source=INDUSTRY_SOURCE,system=INDUSTRY_SYSTEM,coverage=None),
                        exclude_financial_risk=False,latest_job_id=self._latest(),sample_policy=SAMPLE_POLICY,financial_policy=POLICY)

    def _latest(self,dataset=None):
        try:
            job_id=json.loads((self.directory/'latest.json').read_text())['id']
            job=self.read(job_id)
            if dataset and (job.get('as_of')!=dataset['as_of'] or
                            (job.get('dataset') or {}).get('generation_id')!=dataset['generation_id']):
                return None
            return None if job.get('requires_rerun') else job_id
        except (OSError,ValueError,KeyError):return None

    def read(self, job_id):
        if not isinstance(job_id,str) or not re.fullmatch('[0-9a-f]{32}',job_id):raise ValueError('invalid job id')
        path=self.directory/job_id/'job.json'
        if not path.is_file():raise KeyError('screening job not found')
        with self.lock:
            job=json.loads(path.read_text())
            # Archived jobs can contain a separate evaluation. Never serve it in the current screener.
            job.pop('forward_record',None)
            if isinstance(job.get('ranking_model'),dict):
                job['ranking_model'].pop('replay_comparison',None)
            minimum=job.get('minimum_similarity')
            if (minimum not in SIMILARITY_LEVELS or job.get('sample_policy') != dict(SAMPLE_POLICY,minimum_score=minimum)
                    or job.get('composite_index_definition') != COMPOSITE_INDEX_DEFINITION):
                job.update(requires_rerun=True,results=[],
                           rerun_reason='统计与匹配口径已更新，请重新选股。')
            return job

    def read_target(self, job_id, symbol):
        job=self.read(job_id)
        if not isinstance(symbol,str) or not re.fullmatch('[0-9]{6}',symbol):raise ValueError('invalid target symbol')
        if job['status'] not in {'running','completed'} or not any(target['symbol']==symbol for target in job['results']):
            raise KeyError('completed target detail not available')
        path=self.directory/job_id/'targets'/(symbol+'.json')
        if not path.is_file():raise KeyError('target detail not available')
        with self.lock:
            target=json.loads(path.read_text())
            if any('bars' not in match for match in target.get('matches',[])):
                target['matches']=_materialize_matches(self.directory/job_id,job['as_of'],target['matches'])
                _write(path,target)
            return target

    def create(self, payload):
        submitted_at=_now()
        booleans={'technology_only','exclude_financial_risk','require_bullish_ma'}
        fields=booleans|{'candidate_industry','candidate_industries','match_scope','minimum_similarity'}
        if not isinstance(payload,dict) or set(payload)-fields or any(type(payload.get(key,False)) is not bool for key in booleans):
            raise ValueError('invalid screening options')
        industry=payload.get('candidate_industry','');scope=payload.get('match_scope','market')
        if not isinstance(industry,str) or scope != 'market':
            raise ValueError('历史对比范围只支持全市场')
        minimum=payload.get('minimum_similarity',DEFAULT_SIMILARITY)
        if not _number(minimum) or minimum not in SIMILARITY_LEVELS:
            raise ValueError('请选择有效的最低相似度')
        industries=payload.get('candidate_industries')
        if 'candidate_industries' in payload and (not isinstance(industries,list)
                or any(not isinstance(value,str) or not value.strip() for value in industries)
                or industry and industries):
            raise ValueError('candidate_industries must be a list of industry IDs; do not combine nonempty old and new fields')
        industries=sorted(set(industries if industries else [industry] if industry else []))
        availability=self.status()
        if set(industries)-{row['id'] for row in availability.get('industries',[])}:
            raise ValueError('候选行业尚无可核实的成员名单，请刷新行业目录。')
        tech=False if industries else payload.get('technology_only',False)
        bullish=False if industries else payload.get('require_bullish_ma',False)
        financial=False
        options=dict(technology_only=tech,require_bullish_ma=bullish,candidate_industries=industries,minimum_similarity=minimum,
                     candidate_industry=industries[0] if len(industries)==1 else '',match_scope=scope,exclude_financial_risk=financial)
        with self.lock:
            latest=self._latest()
            if latest:
                active=self.read(latest)
                if active['status'] in {'queued','running'}:
                    if all(active.get(key)==value for key,value in options.items()):return active
                    raise ValueError('another screening job is running')
            job_id=uuid.uuid4().hex;directory=self.directory/job_id;directory.mkdir()
            job=dict(id=job_id,status='queued' if availability['available'] else 'blocked',**options,
                     created_at=submitted_at,updated_at=_now(),as_of=(availability['dataset'] or {}).get('as_of'),
                     dataset=availability['dataset'],financial_coverage=availability['financial_coverage'],
                     source_metadata=availability['source_metadata'],
                     financial_policy=POLICY,sample_policy=dict(SAMPLE_POLICY,minimum_score=minimum),result_rank_policy=RESULT_RANK_POLICY,composite_index_definition=COMPOSITE_INDEX_DEFINITION,blocked_reasons=availability['blocked_reasons'],financial_exclusions=availability['financial_exclusions'],
                     progress=dict(phase='queued',total_queries=0,completed_queries=0,processed_history_stocks=0,total_history_stocks=0,history_comparable_stocks=0,scored_windows=0),
                     complete=False,results=[],rejected=[],history_search_period=dict(first_date=None,last_date=None))
            _write(directory/'job.json',job);_write(self.directory/'latest.json',dict(id=job_id))
            if job['status']=='queued':
                manifest,_,_,_=self._inspect();_write(directory/'inputs.json',manifest)
                if INDUSTRY_INPUTS.is_file() and not manifest.get('fixture_scope'):
                    (directory/'industry-inputs.json').write_bytes(INDUSTRY_INPUTS.read_bytes())
                self.work.put(job_id)
            return job

    def _update(self, job_id, changes):
        with self.lock:
            job=self.read(job_id);job.update(copy.deepcopy(changes),updated_at=_now());_write(self.directory/job_id/'job.json',job)

    def _worker(self):
        while True:
            job_id=self.work.get();directory=self.directory/job_id
            try:
                self._update(job_id,dict(status='running'))
                expected=self.expected_as_of() if callable(self.expected_as_of) else self.expected_as_of
                manifest,dataset,risk,finance=inspect_inputs(directory/'inputs.json',expected)
                job=self.read(job_id)
                last_publish=0.;last_phase=None
                def publish(changes):
                    nonlocal last_publish,last_phase
                    phase=changes.get('progress',{}).get('phase')
                    if phase==last_phase and 'selection_summary' not in changes and time.monotonic()-last_publish<1:
                        return
                    last_publish=time.monotonic();last_phase=phase
                    ensure_current()
                    self._update(job_id,changes)
                def ensure_current():
                    current=self.expected_as_of() if callable(self.expected_as_of) else self.expected_as_of
                    if current!=manifest['as_of']:raise ValueError('last_verified_market_day_changed_during_scan')
                result=run_exact(manifest,dataset,risk,job['technology_only'],directory,publish,job.get('exclude_financial_risk',False),
                                 minimum_similarity=job['minimum_similarity'],
                                 require_bullish_ma=job['require_bullish_ma'],candidate_industry=job['candidate_industry'],match_scope=job['match_scope'],
                                 candidate_industries=job['candidate_industries'],
                                 industry_path=directory/'industry-inputs.json')
                ensure_current()
                self._update(job_id,{**result,'finished_at':_now()})
            except Exception as exc:
                self._update(job_id,dict(status='failed',complete=False,results=[],error=str(exc),finished_at=_now()))
            finally:self.work.task_done()
