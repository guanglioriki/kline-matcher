"""Public financial evidence collector: default plan, explicit execution, immutable raw attempts.

No market DB access. No accounts. No inferred technology eligibility or price adjustment.
"""
import argparse
import calendar
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from datetime import date, datetime
from zoneinfo import ZoneInfo

POLICY = 'conservative_revenue_profit_assets_audit_nonst_v1'
REPORT_AGE_LIMIT_DAYS = 240
EXCHANGES = {'SSE': 'SH', 'SZSE': 'SZ', 'BSE': 'BJ', 'SH': 'SH', 'SZ': 'SZ', 'BJ': 'BJ'}
FIELDS = {
    'ST': ('100000000022040', {'是否为ST股票'}),
    'star_ST': ('100000000022041', {'是否为*ST股票'}),
    'audit': ('100000000000005', {'审计意见类别'}),
    'disclosure': ('100000000007105', {'定期报告实际披露日期'}),
    'deducted_net_profit': ('100000000003520', {'扣除非经常性损益后归属于母公司股东的净利润'}),
    'net_profit': (None, {'净利润', '净利润(元)'}),
    'net_assets': (None, {'所有者权益合计', '股东权益合计', '股东权益合计(含少数股东权益)', '净资产（含少数股东权益）'}),
    'revenue_yoy_pct': (None, {'营业收入同比增长率', '营业收入同比增长', '营业收入同比增长率(%)'}),
    'industry_sw1': (None, {'申万一级行业', '申万一级行业名称', '所属申万一级行业'}),
    'industry_sw2': (None, {'申万二级行业', '申万二级行业名称', '所属申万二级行业'}),
    'industry_sw3': (None, {'申万三级行业', '申万三级行业名称', '所属申万三级行业'}),
}
MISSING = (None, '', '-', '--', '暂无', '不适用')
_MX_LAST_COMPLETION = None


def wait_for_mx_interval():
    """Five extra seconds after prior completion; cached/Hithink calls skip it."""
    if _MX_LAST_COMPLETION is None:
        return
    remaining = 5.0 - (time.monotonic() - _MX_LAST_COMPLETION)
    while remaining > 0:
        time.sleep(remaining)
        remaining = 5.0 - (time.monotonic() - _MX_LAST_COMPLETION)


class CollectionStopped(RuntimeError):
    def __init__(self, checkpoint):
        self.checkpoint = checkpoint
        super().__init__('provider_' + checkpoint['reason'])


def terminal_failure(document, http_status=None):
    """Only error-envelope codes; never inspect financial values or arbitrary text."""
    levels = [document] if isinstance(document, dict) else []
    if levels:
        mid = document.get('data')
        if isinstance(mid, dict):
            levels.append(mid)
            if isinstance(mid.get('data'), dict):
                levels.append(mid['data'])
        levels += [level['error'] for level in list(levels) if isinstance(level.get('error'), dict)]
    statuses = [http_status] + [level.get(key) for level in levels
        for key in ('http_status', 'httpStatus', 'status_code', 'statusCode', 'status')]
    actual_status = next((int(value) for value in statuses if type(value) in (int, str)
                          and str(value) in ('401', '403', '429')), None)
    if actual_status:
        reported = next((level[key] for level in levels for key in ('code', 'responseCode')
                         if type(level.get(key)) in (int, str) and level[key] not in (0, '0', '')), None)
        return dict(reason='rate_limit' if actual_status == 429 else 'authentication',
                    limit_kind='http_429' if actual_status == 429 else 'http_authentication',
                    error_code=reported, http_status=actual_status)
    for level in levels:
        code = level.get('code', level.get('responseCode', level.get('status')))
        text = str(code) if type(code) in (int, str) else ''
        matched = re.fullmatch(r'(?:FUYAO_|HTTP_)?(112|113|401|403|429)', text)
        if matched:
            value = int(matched[1])
            reason = 'rate_limit' if value in (112,429) else 'quota' if value == 113 else 'authentication'
            kind = 'provider_frequency_112' if value == 112 else 'provider_quota_113' if value == 113 else 'provider_429' if value == 429 else 'provider_authentication'
            return dict(reason=reason, limit_kind=kind,
                        error_code=code, http_status=http_status)
        if (level.get('category') in ('authentication', 'authorization', 'auth')
                or re.fullmatch(r'AUTH_[A-Z_]+', text)):
            return dict(reason='authentication', limit_kind='explicit_authentication', error_code=code, http_status=http_status)
    return None


def stop_if_terminal(cache, path, spec, *, execute):
    if not execute:
        return
    document = json.loads(Path(path).read_text())
    sidecar = Path(path).with_suffix('.transport.json')
    transport = json.loads(sidecar.read_text()) if sidecar.exists() else {}
    failure = terminal_failure(document, transport.get('http_status'))
    if failure:
        checkpoint = dict(schema='public_financial_collection_stop_v1', status='stopped',
            provider=spec['provider'], as_of=spec['as_of'], **failure,
            reset_scope='not_applicable' if failure['reason']=='authentication' else 'unknown',
            reset_at=None, automatic_retry=False,
            response_path=str(Path(path).resolve()), response_sha256=digest(path),
            request_path=str(Path(path).parent/'request.json'),
            financial_checkpoint_path=str(Path(cache).resolve()/'financial-cache.json'),
            message='频控、配额或认证错误，采集已停止；不自动重试，已有原包与已完成缓存保留。')
        write(Path(cache)/'collection-stop.json', checkpoint)
        raise CollectionStopped(checkpoint)


def cached_terminal_attempts(cache, as_of):
    """Latest literal terminal attempts, retaining every immutable request key."""
    for request in sorted((Path(cache)/'raw').glob('*/request.json')):
        try:
            spec=json.loads(request.read_text())
            if spec.get('as_of') != as_of:
                continue
            attempts=sorted(path for path in request.parent.glob('response-*.json')
                            if re.fullmatch(r'response-\d+\.json',path.name))
            if not attempts:
                continue
            path=attempts[-1];transport=path.with_suffix('.transport.json')
            status=json.loads(transport.read_text()).get('http_status') if transport.exists() else None
            failure=terminal_failure(json.loads(path.read_text()),status)
            if failure:
                yield path,spec,failure
        except (ValueError,TypeError,OSError):
            continue


def _recovery_response(cache, path, expected_sha, provider, as_of):
    """Only this cache's immutable, request-identity-bound literal attempts."""
    if (not isinstance(path,(str,Path)) or not isinstance(expected_sha,str)
            or not re.fullmatch(r'[0-9a-f]{64}',expected_sha)):
        raise ValueError('frequency_recovery_response_not_bound')
    raw=(Path(cache).resolve()/'raw')
    path=Path(path).resolve()
    if (path.parent.parent != raw or not re.fullmatch(r'[0-9a-f]{64}',path.parent.name)
            or not re.fullmatch(r'response-\d+\.json',path.name) or digest(path)!=expected_sha):
        raise ValueError('frequency_recovery_response_not_bound')
    request=path.parent/'request.json';spec=json.loads(request.read_text())
    if not isinstance(spec,dict):
        raise ValueError('frequency_recovery_request_not_object')
    key=hashlib.sha256(json.dumps(spec,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    if key!=path.parent.name or spec.get('provider')!=provider or spec.get('as_of')!=as_of:
        raise ValueError('frequency_recovery_request_not_bound')
    return path,request


def _successful_frequency_probe(cache, as_of):
    probe_path=Path(cache)/'terminal-probe.json'
    probe=json.loads(probe_path.read_text())
    if not isinstance(probe,dict):
        raise ValueError('frequency_recovery_probe_not_object')
    if probe.get('status')!='single_probe_response_saved' or probe.get('automatic_bulk_resume') is not False:
        raise ValueError('frequency_recovery_needs_explicit_single_probe')
    path,request=_recovery_response(cache,probe['response_path'],probe['response_sha256'],'mx_data',as_of)
    transport=path.with_suffix('.transport.json')
    status=json.loads(transport.read_text()).get('http_status') if transport.exists() else None
    if terminal_failure(json.loads(path.read_text()),status):
        raise ValueError('frequency_recovery_probe_is_terminal')
    tables=mx_tables(path)
    # A generic success wrapper or empty structured table is not proof that
    # the provider actually answered a public-data request.
    if not any(isinstance(table.get('rawTable'),dict)
               and isinstance(table['rawTable'].get('headName'),list) and table['rawTable']['headName']
               and any(key!='headName' and isinstance(values,list)
                       and len(values)==len(table['rawTable']['headName'])
                       and any(type(value) in (str,int,float,bool) and value not in MISSING
                               and (type(value) is not float or math.isfinite(value)) for value in values)
                       for key,values in table['rawTable'].items()) for table in tables):
        raise ValueError('frequency_recovery_probe_has_no_actual_table_data')
    snapshot=probe.get('preceding_frequency_attempts')
    if ('preceding_frequency_attempts' in probe and
            (not isinstance(snapshot,list) or any(not isinstance(r,dict)
                or not isinstance(r.get('response_path'),str)
                or not isinstance(r.get('response_sha256'),str)
                or not re.fullmatch(r'[0-9a-f]{64}',r['response_sha256']) for r in snapshot))):
        raise ValueError('frequency_recovery_probe_snapshot_invalid')
    observed=probe.get('observed_at_ns',path.stat().st_mtime_ns)
    if type(observed) is not int or observed<=0 or not path.stat().st_mtime_ns<=observed<=time.time_ns():
        raise ValueError('frequency_recovery_probe_time_unverified')
    return probe_path,probe,path,request,observed


def resume_frequency_after_probe(cache, as_of):
    """Explicit later industry run only; never called by the probe invocation."""
    probe_path,probe,path,request,observed=_successful_frequency_probe(cache,as_of)
    snapshot=probe.get('preceding_frequency_attempts')
    prior={(r['response_path'],r['response_sha256']) for r in snapshot} if isinstance(snapshot,list) else None
    acknowledged=[]
    for old,spec,failure in cached_terminal_attempts(cache,as_of):
        if spec.get('provider')!='mx_data' or failure.get('limit_kind')!='provider_frequency_112':
            continue
        sha=digest(old)
        if (old.stat().st_mtime_ns>=path.stat().st_mtime_ns or old.stat().st_mtime_ns>=observed
                or prior is not None and (str(old.resolve()),sha) not in prior):
            raise ValueError('frequency_recovery_probe_does_not_follow_all_old_112')
        acknowledged.append(dict(response_path=str(old.resolve()),response_sha256=sha,
            response_mtime_ns=old.stat().st_mtime_ns,request_sha256=digest(old.parent/'request.json')))
    receipt=dict(schema='public_frequency_recovery_v1',provider='mx_data',as_of=as_of,
        mode='explicit_later_industry_all_ma_run',observed_at_ns=time.time_ns(),
        probe_path=str(probe_path.resolve()),probe_sha256=digest(probe_path),
        probe_response_path=str(path.resolve()),probe_response_sha256=digest(path),
        probe_request_sha256=digest(request),probe_observed_at_ns=observed,
        acknowledged_112=acknowledged,automatic_bulk_resume=False)
    write(Path(cache)/'frequency-recovery.json',receipt)
    return receipt


def acknowledged_frequency_attempts(cache, as_of):
    """A bad receipt cannot suppress any stop; new paths/hashes stay fatal."""
    try:
        receipt=json.loads((Path(cache)/'frequency-recovery.json').read_text())
        if (not isinstance(receipt,dict) or receipt.get('schema')!='public_frequency_recovery_v1' or receipt.get('provider')!='mx_data'
                or receipt.get('as_of')!=as_of or receipt.get('mode')!='explicit_later_industry_all_ma_run'
                or receipt.get('automatic_bulk_resume') is not False):
            return set()
        probe_path,probe,path,request,observed=_successful_frequency_probe(cache,as_of)
        if (str(probe_path.resolve())!=receipt['probe_path'] or digest(probe_path)!=receipt['probe_sha256']
                or str(path)!=receipt['probe_response_path'] or digest(path)!=receipt['probe_response_sha256']
                or digest(request)!=receipt['probe_request_sha256'] or observed!=receipt['probe_observed_at_ns']):
            return set()
        if (not isinstance(receipt.get('acknowledged_112'),list)
                or any(not isinstance(record,dict) for record in receipt['acknowledged_112'])):
            return set()
        snapshot=probe.get('preceding_frequency_attempts')
        prior={(r['response_path'],r['response_sha256']) for r in snapshot} if isinstance(snapshot,list) else None
        result=set()
        for record in receipt['acknowledged_112']:
            old,old_request=_recovery_response(cache,record['response_path'],record['response_sha256'],'mx_data',as_of)
            transport=old.with_suffix('.transport.json')
            status=json.loads(transport.read_text()).get('http_status') if transport.exists() else None
            failure=terminal_failure(json.loads(old.read_text()),status)
            if (not failure or failure.get('limit_kind')!='provider_frequency_112'
                    or digest(old_request)!=record['request_sha256']
                    or type(record['response_mtime_ns']) is not int
                    or record['response_mtime_ns']!=old.stat().st_mtime_ns or record['response_mtime_ns']>=observed
                    or record['response_mtime_ns']>=path.stat().st_mtime_ns
                    or prior is not None and (str(old),record['response_sha256']) not in prior):
                return set()
            result.add((str(old),record['response_sha256']))
        return result
    except (ValueError,TypeError,KeyError,OSError):
        return set()


def cached_terminal(cache, as_of, *, allow_frequency_recovery=False):
    """Do not start unrelated requests while a nonacknowledged stop is cached."""
    acknowledged=acknowledged_frequency_attempts(cache,as_of) if allow_frequency_recovery else set()
    for path,spec,failure in cached_terminal_attempts(cache,as_of):
        if (spec.get('provider')=='mx_data' and failure.get('limit_kind')=='provider_frequency_112'
                and (str(path.resolve()),digest(path)) in acknowledged):
            continue
        return path,spec
    return None


def redact_error_envelope(document):
    secrets = [value for key,value in os.environ.items() if value
               and re.search(r'API_?KEY|TOKEN|SECRET|PASSWORD|EASTMONEY_UT',key,re.IGNORECASE)]
    sensitive = {'apikey','xapikey','authorization','token','accesstoken','refreshtoken','password','secret','cookie','setcookie','ut'}
    def clean(value):
        if isinstance(value,dict):
            return {key:'[REDACTED_SECRET]' if re.sub(r'[-_]','',key.lower()) in sensitive else clean(item) for key,item in value.items()}
        if isinstance(value,list):
            return [clean(item) for item in value]
        if isinstance(value,str):
            for secret in secrets:
                value=value.replace(secret,'[REDACTED_SECRET]')
        return value
    return clean(document)


def capture_cli_error(result, destination):
    """Installed CLI catch renders JSON to stderr even with --output set."""
    for stream in ('stderr','stdout'):
        text=getattr(result,stream,'')
        if not text:
            continue
        try:
            document=json.loads(text)
        except (ValueError,TypeError):
            continue
        if isinstance(document,dict) and document.get('ok') is False and isinstance(document.get('error'),dict):
            original_hash=digest(destination) if destination.exists() else None
            cleaned=redact_error_envelope(document)
            write(destination,cleaned)
            write(destination.with_suffix('.transport.json'),dict(
                cli_exit_code=result.returncode,error_envelope_stream=stream,http_status=None,
                redaction_applied=cleaned!=document,error_body_sha256=hashlib.sha256(text.encode()).hexdigest(),
                previous_output_sha256=original_hash))
            return True
    return False


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def numeric(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError('missing_or_non_numeric')
    if isinstance(value, str) and not re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?', value):
        raise ValueError('numeric_unit_or_placeholder')
    number = float(value)
    if not math.isfinite(number):
        raise ValueError('nonfinite_numeric')
    return number


def ms_date(value):
    if type(value) is not int:
        raise ValueError('invalid_report_timestamp')
    return datetime.fromtimestamp(value / 1000, ZoneInfo('Asia/Shanghai')).date().isoformat()


def period_end(row):
    year, period = row.get('fiscal_year'), row.get('fiscal_period')
    if type(year) is not int or period not in ('Q1', 'Q2', 'Q3', 'Q4'):
        raise ValueError('invalid_report_identity')
    month = int(period[-1]) * 3
    expected = date(year, month, calendar.monthrange(year, month)[1]).isoformat()
    if ms_date(row.get('period_end_ms')) != expected:
        raise ValueError('period_timestamp_disagrees')
    return expected


def label(end):
    d = date.fromisoformat(end)
    return f'{d.year}' + {3: '一季报', 6: '中报', 9: '三季报', 12: '年报'}[d.month]


def evidence(path, source):
    return {'source': source, 'path': str(Path(path).resolve()), 'sha256': digest(path)}


def fact(value, path, source, raw_path, metric, *, period=None, unit=None, definition=None):
    return dict(value=value, provider=source, metric_name=metric, report_period=period,
                unit=unit, definition=definition, raw_path=raw_path, evidence=evidence(path, source))


def hithink_rows(path, code, command, as_of):
    doc = json.loads(Path(path).read_text())
    if not isinstance(doc, dict):
        raise ValueError('hithink_response_not_object')
    meta = doc.get('meta', {})
    if (not isinstance(meta, dict) or doc.get('ok') is not True or doc.get('command') != command or meta.get('source') != 'remote'
            or meta.get('truncated') is not False):
        raise ValueError('hithink_response_failed_or_truncated')
    rows = doc.get('data', {}).get('item') if isinstance(doc.get('data'), dict) else None
    if not isinstance(rows, list) or not rows or type(meta.get('count')) is not int or meta['count'] != len(rows):
        raise ValueError('hithink_row_count_mismatch')
    for row in rows:
        if (not isinstance(row, dict) or row.get('thscode') != code or row.get('ticker') != code[:6]
                or row.get('period') != 'quarterly' or row.get('currency') != 'CNY'):
            raise ValueError('hithink_symbol_or_basis_mismatch')
        end, published = period_end(row), ms_date(row.get('report_date_ms'))
        if not end <= published <= as_of:
            raise ValueError('future_or_inconsistent_actual_report_date')
    return doc, rows


def latest_disclosed_annual(directory, code, as_of):
    """Only the latest actually disclosed annual in this bound literal directory."""
    if (not isinstance(code, str) or not re.fullmatch(r'\d{6}\.(?:SH|SZ|BJ)', code)
            or not isinstance(directory, dict) or directory.get('thscode') != code
            or directory.get('as_of') != as_of):
        raise ValueError('latest_annual_directory_not_bound')
    proof = directory.get('evidence', {})
    if not Path(proof['path']).is_absolute() or digest(proof['path']) != proof['sha256']:
        raise ValueError('latest_annual_directory_evidence_changed')
    periods, dates = directory.get('report_periods'), directory.get('report_dates')
    if not isinstance(periods, list) or not isinstance(dates, list) or not periods or len(periods) != len(dates):
        raise ValueError('latest_annual_directory_unavailable')
    annual = []
    for period, published in zip(periods, dates):
        end, actual = date.fromisoformat(period), date.fromisoformat(published)
        if end.month == 12 and end.day == 31:
            if actual < end:
                raise ValueError('annual_disclosure_precedes_report_period')
            if actual <= date.fromisoformat(as_of):
                annual.append(end)
    if not annual:
        raise ValueError('latest_annual_directory_unavailable')
    return max(annual).isoformat()


def latest_income(path, code, as_of, minimum_report):
    doc, rows = hithink_rows(path, code, 'financials.income', as_of)
    ends = [period_end(row) for row in rows]
    latest = max(ends)
    if ends.count(latest) != 1 or latest < minimum_report:
        raise ValueError('ambiguous_or_stale_latest_report')
    i = ends.index(latest)
    row = rows[i]
    result = {'thscode': code, 'report_period': latest, 'report_label': label(latest),
              'provider_report_date': ms_date(row['report_date_ms']),
              'directory': dict(provider='hithink', thscode=code, scope='current_quarterly_limit8_actual_report_directory',
                  as_of=as_of, latest_report_period=latest, minimum_required_report=minimum_report,
                  report_periods=ends, report_dates=[ms_date(x['report_date_ms']) for x in rows],
                  legal_completeness_claim=False, request_id=doc['meta'].get('request_id'),
                  schema_version=doc['meta'].get('schema_version'), evidence=evidence(path, 'hithink_income_literal')),
              'net_profit': fact(numeric(row.get('net_profit')), path, 'hithink_income_literal',
                  f'data.item[{i}].net_profit', 'net_profit', period=latest, unit='provider_raw_CNY',
                  definition='consolidated_net_profit_not_deducted_or_parent_only'),
              'revenue_yoy_pct': None}
    result['audit_report_period'] = latest_disclosed_annual(result['directory'], code, as_of)
    previous = [j for j, end in enumerate(ends) if end == f'{int(latest[:4])-1}{latest[4:]}']
    if len(previous) == 1:
        j = previous[0]
        current, prior = numeric(row.get('operating_income')), numeric(rows[j].get('operating_income'))
        if current >= 0 and prior > 0:
            growth = fact((current / prior - 1) * 100, path, 'hithink_income_literal',
                f'data.item[{i}].operating_income;data.item[{j}].operating_income',
                'operating_income_same_quarter_yoy_computed', period=latest, unit='%',
                definition='same_provider_same_CNY_field_same_quarterly_period_year_on_year')
            growth.update(formula='100*(current/prior-1)', current=current, prior=prior,
                          previous_report_period=ends[j])
            result['revenue_yoy_pct'] = growth
    return result


def balance_fact(path, code, end, as_of):
    _, rows = hithink_rows(path, code, 'financials.balance-sheet', as_of)
    matches = [i for i, row in enumerate(rows) if period_end(row) == end]
    if len(matches) != 1:
        raise ValueError('missing_or_ambiguous_same_period_balance')
    i = matches[0]
    return fact(numeric(rows[i].get('holder_equity_total')), path, 'hithink_balance_literal',
        f'data.item[{i}].holder_equity_total', 'holder_equity_total', period=end, unit='provider_raw_CNY',
        definition='total_holder_equity_including_minority_interests_not_parent_equity')


def indicator_fact(path, code, end):
    doc = json.loads(Path(path).read_text())
    if not isinstance(doc, dict):
        raise ValueError('indicator_response_not_object')
    meta, data = doc.get('meta', {}), doc.get('data', {})
    report = f'{end[:4]}-{int(end[5:7])//3}'
    if (not isinstance(meta, dict) or not isinstance(data, dict) or doc.get('ok') is not True or doc.get('command') != 'financials.indicators'
            or meta.get('source') != 'remote' or meta.get('truncated') is not False
            or data.get('thscode') != code or data.get('report') != report):
        raise ValueError('indicator_symbol_report_or_response_mismatch')
    hits = []
    for i, group in enumerate(data.get('abilities', [])):
        for j, item in enumerate(group.get('indicators', [])):
            if item.get('index_id') == 'calculate_operating_income_yoy_growth_ratio':
                hits.append((i, j, item))
    if len(hits) != 1:
        raise ValueError('missing_or_ambiguous_revenue_indicator')
    i, j, item = hits[0]
    # Root's actual response declares no %/ratio unit. Keep the raw sign evidence,
    # but never relabel it as a percentage or silently scale it.
    return fact(numeric(item.get('value')), path, 'hithink_indicators_literal',
        f'data.abilities[{i}].indicators[{j}].value', item['index_id'],
        period=end, unit='provider_unit_unstated')


def mx_tables(path):
    doc = json.loads(Path(path).read_text())
    if not isinstance(doc, dict):
        raise ValueError('mx_response_not_object')
    mid = doc.get('data')
    if doc.get('success') is not True or not isinstance(mid, dict):
        raise ValueError('mx_outer_failure')
    if not all(type(level.get(k)) is int and level[k] == 0 for level in (doc, mid) for k in ('status', 'code')):
        raise ValueError('mx_nested_status_failure')
    data = mid.get('data', {})
    if not isinstance(data, dict):
        raise ValueError('mx_business_data_not_object')
    if data.get('responseCode') is not None:
        raise ValueError('mx_unverified_business_response_code')
    if data.get('protocolType') != 'SEARCH_DATA' or data.get('tableTruncated') is not False:
        raise ValueError('mx_wrong_protocol_or_truncated')
    tables = data.get('searchDataResultDTO', {}).get('dataTableDTOList')
    if not isinstance(tables, list) or any(not isinstance(table, dict) for table in tables):
        raise ValueError('mx_no_structured_tables')
    return tables


def mx_cell(table, raw, info, code, target, wanted):
    """Three observed MX orientations; exact entity/report metadata, never index guesses."""
    key, labels = info['returnCode'], raw.get('headName', [])
    tags = [tag for tag in table.get('entityTagDTOList', [])
            if tag.get('secuCode', '') + tag.get('marketChar', '') == code]
    names = {code}
    if len(tags) == 1 and isinstance(tags[0].get('fullName'), str):
        names.add(f"{tags[0]['fullName']}({code})")
    orientation = table.get('dataPositionEnum')
    column, at, report_label = key, [], None
    if orientation == 'EntityLeftTimeTop':
        if code not in table.get('entityCodes', []) or len(tags) != 1:
            return None
        if {field.get('returnCode') for field in table.get('fieldSet', [])} != {key}:
            return None
        columns = [name for name in names if name in raw]
        if len(columns) != 1:
            return None
        column = columns[0]
        at = [i for i, value in enumerate(labels) if value in wanted]
    elif orientation == 'MetricLeftEntityTop':
        if (code not in table.get('entityCodes', []) or len(tags) != 1 or key not in raw
                or info.get('startDate') != target + ' 00:00:00'
                or info.get('endDate') != target + ' 00:00:00'
                or info.get('fuzzy') is not False or table.get('entityName') not in wanted):
            return None
        at = [i for i, value in enumerate(labels) if value in names]
        report_label = table['entityName']
    elif table.get('code') == code and key in raw:
        at = [i for i, value in enumerate(labels) if value in wanted]
    if not at:
        return None
    if len(at) != 1 or not isinstance(raw.get(column), list) or len(raw[column]) != len(labels):
        raise ValueError('mx_ambiguous_report_or_entity_alignment')
    i = at[0]
    return column, i, report_label or labels[i]


def mx_fact(path, tables, code, field, target, as_of):
    metric_id, names = FIELDS[field]
    matches = []
    for ti, table in enumerate(tables):
        raw, metadata = table.get('rawTable', {}), table.get('fieldSet', [])
        if not isinstance(metadata, list):
            continue
        if field in ('industry_sw1', 'industry_sw2', 'industry_sw3') and table.get('code') == code:
            f9 = [info for info in metadata if isinstance(info, dict) and info.get('returnCode') == 'RPT_STOCKF9_INDUSTRY'
                  and info.get('returnName') == '股票F9_所属行业(新)']
            if f9:
                request_path = Path(path).parent/'request.json'
                try:
                    request = json.loads(request_path.read_text())
                except (OSError, ValueError) as exc:
                    raise ValueError('mx_f9_industry_request_unavailable') from exc
                tags = table.get('entityTagDTOList', [])
                name_map = table.get('nameMap', {})
                summary = table.get('summaryTips', {})
                if not isinstance(name_map, dict) or not isinstance(raw, dict):
                    raise ValueError('mx_f9_industry_invalid_table')
                rows = [key for key, name in name_map.items() if name == '申万行业分类(2021)']
                if not rows:
                    continue
                if (len(f9) != 1 or len(rows) != 1 or target != as_of
                        or not isinstance(request, dict) or request.get('provider') != 'mx_data' or request.get('as_of') != as_of
                        or not isinstance(request.get('query'), str) or code not in request['query']
                        or table.get('dataTableType') != 'F10_TABLE' or table.get('dataTypeEnum') != 'F9'
                        or table.get('frontendEntityCode') != code or table.get('frontendTitle') != '当前所属行业'
                        or not isinstance(tags, list) or len(tags) != 1 or not isinstance(tags[0], dict)
                        or tags[0].get('secuCode', '') + tags[0].get('marketChar', '') != code
                        or raw.get('headName') != ['所属行业名称', '进入日期']
                        or any(f9[0].get(key) != target+' 00:00:00' for key in ('startDate', 'endDate'))
                        or f9[0].get('fuzzy') is not True
                        or f9[0].get('returnSourceCode') != 'INDUSTRY_TYPE,INDUSTRY_NAME,ENTRY_DATE,OUT_DATE'
                        or table.get('indicatorLimited') is not False or table.get('excelTimeTruncate') is not False
                        or not isinstance(summary, dict) or summary.get('periodicalReport')):
                    raise ValueError('mx_f9_industry_identity_or_snapshot_mismatch')
                values = raw.get(rows[0])
                if (not isinstance(values, list) or len(values) != 2 or not all(isinstance(v, str) for v in values)
                        or date.fromisoformat(values[1]).isoformat() != values[1] or values[1] > as_of):
                    raise ValueError('mx_f9_industry_invalid_entry_date')
                levels = values[0].split('-')
                if len(levels) != 3 or any(not value.strip() or value != value.strip() for value in levels):
                    raise ValueError('mx_f9_industry_invalid_hierarchy')
                level = int(field[-1])-1
                item = fact(levels[level], path, 'eastmoney_mx_literal',
                    f'data.data.searchDataResultDTO.dataTableDTOList[{ti}].rawTable[{json.dumps(rows[0])}][0]',
                    '股票F9_所属行业(新)', period=target)
                item.update(metric_id='RPT_STOCKF9_INDUSTRY', classification_system='申万行业分类(2021)',
                    classification_snapshot_as_of=as_of, classification_entry_date=values[1],
                    classification_path=values[0], classification_level=level+1,
                    entry_date_raw_path=f'data.data.searchDataResultDTO.dataTableDTOList[{ti}].rawTable[{json.dumps(rows[0])}][1]',
                    request_evidence=evidence(request_path, 'eastmoney_mx_request'))
                matches.append(item)
                continue
        for info in metadata:
            key = info.get('returnCode')
            if info.get('returnName') not in names or (metric_id and key != metric_id):
                continue
            if table.get('nameMap', {}).get(key) != info['returnName']:
                raise ValueError('mx_metric_identity_mismatch')
            wanted = {target}
            if field not in ('ST', 'star_ST', 'industry_sw1', 'industry_sw2', 'industry_sw3') and re.fullmatch(r'\d{4}-\d{2}-\d{2}', target) and target.endswith(('-03-31', '-06-30', '-09-30', '-12-31')):
                wanted.add(label(target))
            cell = mx_cell(table, raw, info, code, target, wanted)
            if cell is None:
                continue
            if (table.get('indicatorLimited') is not False or table.get('excelTimeTruncate') is not False
                    or table.get('summaryTips', {}).get('periodicalReport')):
                raise ValueError('mx_limited_or_substituted_report')
            column, i, report_label = cell
            value = raw[column][i]
            if value in MISSING:
                continue
            unit = info.get('unitName')
            if field in ('ST', 'star_ST'):
                if value not in ('是', '否'):
                    raise ValueError('mx_unknown_ST_value')
                value = value == '是'
            elif field == 'disclosure':
                if date.fromisoformat(value).isoformat() != value or not target <= value <= as_of:
                    raise ValueError('mx_future_actual_disclosure')
            elif field in ('net_profit', 'deducted_net_profit', 'net_assets'):
                if unit != '元':
                    continue
                value = numeric(value)
            elif field == 'revenue_yoy_pct':
                if unit not in ('%', '％', '百分比'):
                    continue
                value = numeric(value)
            elif not isinstance(value, str):
                raise ValueError('mx_unknown_audit_value')
            item = fact(value, path, 'eastmoney_mx_literal',
                f'data.data.searchDataResultDTO.dataTableDTOList[{ti}].rawTable[{json.dumps(column, ensure_ascii=False)}][{i}]',
                info['returnName'], period=target, unit=unit,
                definition='total_holder_equity_including_minority_interests' if field == 'net_assets' else None)
            item.update(metric_id=key, provider_metric_code=info.get('returnSourceCode'),
                        request_id=json.loads(Path(path).read_text())['data'].get('requestId'),
                        report_label=report_label)
            matches.append(item)
    if not matches:
        return None
    if len({json.dumps(x['value'], ensure_ascii=False) for x in matches}) != 1:
        raise ValueError('mx_conflicting_duplicate_fact')
    if len({x['classification_entry_date'] for x in matches if 'classification_entry_date' in x}) > 1:
        raise ValueError('mx_conflicting_industry_entry_date')
    return matches[0]


def query_for(batch, latest, as_of, audit_year):
    # Legacy audit_year remains accepted; actual per-stock directories are authoritative.
    annuals = {row['thscode']: latest_disclosed_annual(latest[row['thscode']]['directory'], row['thscode'], as_of) for row in batch}
    years = {annual[:4] for annual in annuals.values()}
    audit_label = next(iter(years)) + '年报' if len(years) == 1 else '各股上述最新已披露年报'
    lines = []
    for row in batch:
        code = row['thscode']
        end = latest[code]['report_period']
        line = f'{code}，当期报告必须为{label(end)}（报告期{end}）'
        if len(years) != 1:
            line += f'，审计必须为{label(annuals[code])}（报告期{annuals[code]}）'
        lines.append(line)
    return ('逐股查询公开财务事实，不执行筛选、不省略亏损或ST股票。' + '；'.join(lines) +
        f'。每股返回当期营业收入同比增长率（%）、净利润（元）、扣除非经常性损益后归属于母公司股东的净利润（元）、'
        f'所有者权益合计（含少数股东权益，元）、该报告的定期报告实际披露日期；另返回{as_of}当天是否为ST股票、'
        f'是否为*ST股票，以及{audit_label}的审计意见类别和该年报定期报告实际披露日期。'
        '另返回主营所属行业、申万一级及细分二级/三级行业名称、明确分类来源和分类日期；不是概念板块。'
        '同时返回主营业务原文与来源，禁止以证监会C39/I63等粗分类或概念标签代替主营行业。'
        '逐字段保留股票代码、实际报告期/日期、原始数值、单位和来源。缺失留空，不以前一期/前一同期替代，不返回预计披露日期。')


def query_missing(row, record, as_of, audit_year):
    """One explicit stock; only currently missing required facts, with exact periods."""
    end = record['report_period']
    annual = latest_disclosed_annual(record['latest_directory'], row['thscode'], as_of)
    audit_year = annual[:4]
    descriptions = {
        'ST': f'{as_of}当天是否为ST股票', 'star_ST': f'{as_of}当天是否为*ST股票',
        'audit': f'{audit_year}年报（报告期{audit_year}-12-31）的审计意见类别',
        'audit_disclosure': f'{audit_year}年报（报告期{audit_year}-12-31）的定期报告实际披露日期',
        'disclosure': f'{label(end)}（报告期{end}）的定期报告实际披露日期',
        'deducted_net_profit': f'{label(end)}（报告期{end}）扣除非经常性损益后归属于母公司股东的净利润（元）',
        'net_assets': f'{label(end)}（报告期{end}）所有者权益合计（含少数股东权益，元）',
        'revenue_yoy_pct': f'{label(end)}（报告期{end}）营业收入同比增长率（%）',
        'net_profit': f'{label(end)}（报告期{end}）净利润（元）'}
    fields = [descriptions[key] for key in record['missing_facts']]
    return (f"只查询股票{row['thscode']}，逐项返回以下缺失的公开事实：" + '；'.join(fields) +
            '。审计按明确报告期，不按公告日反推年度。保留每项股票代码、报告期或日期、原始值、单位及来源。'
            '不执行筛选、不省略风险股票；没有数据留空，不用预计披露或前一期/前一同期替代。')


def request_file(cache, spec, *, execute, retry_failed=False, allow_frequency_recovery=False):
    """Request identity includes as-of and full public params; no credentials enter spec."""
    global _MX_LAST_COMPLETION
    key = hashlib.sha256(json.dumps(spec, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    folder = Path(cache) / 'raw' / key
    folder.mkdir(parents=True, exist_ok=True)
    write(folder / 'request.json', spec)
    attempts = sorted(path for path in folder.glob('response-*.json')
                      if re.fullmatch(r'response-\d+\.json',path.name))
    if attempts:
        failed = True
        try:
            previous = json.loads(attempts[-1].read_text())
            if spec['provider'] == 'hithink':
                failed = previous.get('ok') is not True
            else:
                mx_tables(attempts[-1])
                failed = False
        except (ValueError, TypeError, KeyError):
            pass
        acknowledged=(allow_frequency_recovery and (str(attempts[-1].resolve()),digest(attempts[-1]))
                      in acknowledged_frequency_attempts(cache,spec['as_of']))
        if (not retry_failed or not failed) and not acknowledged:
            stop_if_terminal(cache, attempts[-1], spec, execute=execute)
            return attempts[-1]
    if not execute:
        return attempts[-1] if attempts else None
    destination = folder / f'response-{len(attempts)+1:03d}.json'
    if spec['provider'] == 'hithink':
        group=spec.get('command_group','financials')
        if group not in ('financials','index'):raise ValueError('unsupported_hithink_command_group')
        args = ['hithink-finance', group, *spec['arguments'], '--format', 'json', '--output', str(destination)]
        env = dict(os.environ, HITHINK_FINANCE_NO_UPDATE_CHECK='1')
        try:
            result = subprocess.run(args, env=env, capture_output=True, text=True, timeout=90)
            if result.returncode != 0:
                capture_cli_error(result,destination)
            if not destination.exists():
                write(destination, {'collection_error': 'hithink_no_literal_output', 'exit_code': result.returncode})
        except (OSError, subprocess.TimeoutExpired) as exc:
            if not destination.exists():
                write(destination, {'collection_error': type(exc).__name__})
    else:
        installed = os.environ.get('MX_DATA_PATH')
        if not installed:
            raise ValueError('MX_DATA_PATH must point to a trusted mx_data.py')
        started_mx = False
        try:
            module_spec = importlib.util.spec_from_file_location('installed_mx_data', installed)
            module = importlib.util.module_from_spec(module_spec)
            module_spec.loader.exec_module(module)
            wait_for_mx_interval()
            started_mx = True
            write(destination, module.MXData().query(spec['query']))
        except Exception as exc:
            response = getattr(exc, 'response', None)
            status = getattr(response, 'status_code', None) if response is not None else None
            payload = None
            if response is not None:
                try:
                    payload = response.json()
                except (ValueError, TypeError):
                    pass
            write(destination, redact_error_envelope(payload) if isinstance(payload, dict) else
                  {'collection_error': type(exc).__name__, 'http_status': status})
            if status is not None:
                write(destination.with_suffix('.transport.json'), {'http_status': status,
                    'error_type': type(exc).__name__})
        finally:
            if started_mx:
                _MX_LAST_COMPLETION = time.monotonic()
    stop_if_terminal(cache, destination, spec, execute=execute)
    return destination


def hithink_spec(code, endpoint, as_of, report=None):
    args = [endpoint, '--thscode', code]
    args += ['--report', f'{report[:4]}-{int(report[5:7])//3}'] if endpoint == 'indicators' else ['--period', 'quarterly', '--limit', '8']
    return dict(provider='hithink', as_of=as_of, arguments=args)


def technology_from_facts(facts, as_of):
    first = facts.get('industry_sw1')
    if not first:
        return None
    category = {'电子': 'electronics', '计算机': 'computer', '通信': 'communications'}.get(first['value'])
    result = dict(verified_as_of=as_of, eligible=category is not None,
        categories=[category] if category else [], classification_source='申万一级行业',
        classification_date=as_of, actual_classification=first['value'],
        evidence=[first['evidence']], facts=facts,
        basis='actual_primary_industry_classification_not_concept_or_C39_I63_proxy')
    if first.get('metric_id') == 'RPT_STOCKF9_INDUSTRY':
        result.update(classification_date=first['classification_entry_date'],
                      classification_snapshot_as_of=first['classification_snapshot_as_of'])
    return result


def needs_technology(row, as_of=None):
    if row.get('period_status') != 'actual_same_period' or row.get('technology_main_business') is not None:
        return False
    as_of = as_of or row.get('verified_as_of')
    if as_of is None:
        return False
    if as_of is not None:
        if (row.get('policy') != POLICY or row.get('verified_as_of') != as_of or row.get('st_as_of') != as_of
                or row.get('latest_directory_as_of') != as_of
                or row.get('latest_directory_report_period') != row.get('report_period')):
            return False
        try:
            annual = latest_disclosed_annual(row.get('latest_directory'), row['thscode'], as_of)
            if row.get('audit_report_period') != annual:
                return False
            if (date.fromisoformat(as_of) - date.fromisoformat(row['report_period'])).days > REPORT_AGE_LIMIT_DAYS:
                return False
            if not date(2026,6,30) <= date.fromisoformat(row['report_period']) <= date.fromisoformat(row['published_on']) <= date.fromisoformat(as_of):
                return False
            if not date.fromisoformat(annual) <= date.fromisoformat(row['audit_published_on']) <= date.fromisoformat(as_of):
                return False
            for key in ('evidence','latest_directory_evidence'):
                if not isinstance(row.get(key),list) or not row[key]:
                    return False
                for proof in row[key]:
                    if not Path(proof['path']).is_absolute() or digest(proof['path']) != proof['sha256']:
                        return False
        except (ValueError,TypeError,KeyError,OSError):
            return False
    values = [row.get(key) for key in ('revenue_yoy_pct','net_profit','deducted_net_profit','holder_equity_total')]
    return (all(type(value) in (int,float) and math.isfinite(value) for value in values)
            and all(value >= 0 for value in values[:3]) and values[3] > 0
            and row.get('is_st') is False and row.get('is_star_st') is False
            and row.get('annual_audit_opinion') == 'standard_unqualified')


def industry_query(rows, as_of):
    clauses = [f"股票{row['thscode']}：截至{as_of}主营所属的申万一级行业名称、申万二级及三级细分行业名称，明确申万分类来源及各字段实际分类日期"
               for row in rows]
    return ('仅查询公开主营行业事实：' + '；'.join(clauses) +
            '。逐股返回原始分类值、股票代码、实际分类日期和分类来源；不是概念板块，不能用C39/I63粗分类代替。'
            '缺失留空，不根据公司名称、股价走势或概念推测行业。')


def current_industry(row, code, as_of):
    """A dated per-stock industry fact can be complete without financial facts."""
    if not isinstance(row, dict) or row.get('symbol') != code[:6] or row.get('thscode') != code:
        return False
    tech=row.get('technology_main_business')
    if not isinstance(tech,dict) or type(tech.get('eligible')) is not bool:return False
    if tech.get('classification_source') == 'hithink_ths_industry_membership':
        try:
            capture=tech['capture']
            actual=hithink_ths_industry_fact(capture['catalogue_response_path'],capture['members_response_path'],
                capture['industry_index'],code,as_of)
            if actual is None:return False
            if actual==tech:return True
            def stored_path(value):
                path=Path(value)
                if not path.is_absolute():raise ValueError('industry_evidence_path_not_absolute')
                return str(path.resolve(strict=True))
            # A volume move may change the spelling of paths in an older verified fact.
            canonical_capture=dict(capture,catalogue_response_path=stored_path(capture['catalogue_response_path']),
                members_response_path=stored_path(capture['members_response_path']))
            proofs=[dict(proof,path=stored_path(proof['path'])) for proof in tech['evidence']]
            return actual==dict(tech,capture=canonical_capture,evidence=proofs)
        except (ValueError,TypeError,KeyError,OSError,OverflowError):return False
    if tech.get('classification_source') == 'eastmoney_primary_industry_f127':
        try:
            proofs=tech.get('evidence')
            if not isinstance(proofs,list) or len(proofs)!=1:return False
            proof=proofs[0]
            if (not Path(proof['path']).is_absolute()
                    or digest(proof['path'])!=proof['sha256']):return False
            actual=eastmoney_industry_fact(json.loads(Path(proof['path']).read_text()),code,as_of,proof)
            return actual == tech
        except (ValueError,TypeError,KeyError,OSError):return False
    first=tech.get('facts',{}).get('industry_sw1') if isinstance(tech.get('facts'),dict) else None
    if (not isinstance(first,dict) or first.get('thscode')!=code or first.get('as_of')!=as_of
            or first.get('report_period')!=as_of or not isinstance(first.get('value'),str) or not first['value'].strip()
            or tech.get('verified_as_of')!=as_of
            or tech.get('classification_source')!='申万一级行业'):
        return False
    if first.get('metric_id')=='RPT_STOCKF9_INDUSTRY':
        try:
            entry=first['classification_entry_date']
            if (date.fromisoformat(entry).isoformat()!=entry or entry>as_of
                    or first.get('classification_snapshot_as_of')!=as_of
                    or tech.get('classification_snapshot_as_of')!=as_of):
                return False
        except (ValueError,TypeError,KeyError,OSError):return False
    elif tech.get('classification_date')!=as_of:return False
    expected=technology_from_facts({'industry_sw1':first},as_of)
    if any(tech.get(key)!=expected[key] for key in ('eligible','categories','actual_classification','classification_date')):
        return False
    try:
        proof=first['evidence']
        if (proof not in tech.get('evidence',[]) or not Path(proof['path']).is_absolute()
                or digest(proof['path'])!=proof['sha256']):return False
        if first.get('metric_id')=='RPT_STOCKF9_INDUSTRY':
            literal=mx_fact(proof['path'],mx_tables(proof['path']),code,'industry_sw1',as_of,as_of)
            if literal is None or any(first.get(key)!=literal.get(key) for key in
                    ('value','raw_path','metric_id','report_period','classification_system','classification_path',
                     'classification_level','classification_entry_date','classification_snapshot_as_of',
                     'entry_date_raw_path','request_evidence')):return False
        return True
    except (ValueError,TypeError,KeyError,OSError):return False


def eastmoney_industry_fact(document, code, as_of, proof):
    """Literal provider industry, not concept membership or inferred revenue.

    Capture time is explicit: it is not a historical classification effective
    date. The last-close date identifies the screening price snapshot only.
    """
    if not isinstance(code,str) or not re.fullmatch(r'\d{6}\.(SH|SZ|BJ)',code):
        raise ValueError('industry_capture_invalid_stock_code')
    categories={'半导体':'semiconductor','电子元件':'electronics','元件':'electronics',
                '光学光电子':'electronics','消费电子':'electronics','其他电子':'electronics',
                '电子化学品':'electronics','军工电子':'electronics','军工电子Ⅱ':'electronics',
                '计算机设备':'computer','IT服务':'computer','IT服务Ⅱ':'computer','软件开发':'software',
                '通信设备':'communications','通信服务':'communications'}
    observed=datetime.fromisoformat(document['observed_at'])
    now=datetime.now(ZoneInfo('Asia/Shanghai'))
    if (observed.tzinfo is None or observed>now or observed.date()>now.date()
            or not date.fromisoformat(as_of)<=observed.date()
            or document.get('screening_as_of')!=as_of or document.get('thscode')!=code
            or document.get('provider')!='eastmoney_primary_industry_f127'
            or document.get('http_status')!=200):
        raise ValueError('industry_capture_identity_or_time_mismatch')
    suffix=code.split('.')[1]
    market='1' if suffix=='SH' else '0' if suffix in ('SZ','BJ') else None
    request=document.get('request',{})
    if (not isinstance(request,dict) or market is None or request.get('endpoint')!='https://push2.eastmoney.com/api/qt/stock/get'
            or request.get('secid')!=market+'.'+code[:6] or request.get('fields')!='f57,f58,f127'):
        raise ValueError('industry_capture_request_mismatch')
    response=document.get('response')
    if not isinstance(response,dict):raise ValueError('industry_capture_invalid_response')
    data=response.get('data')
    if (type(response.get('rc')) is not int or response['rc']!=0 or not isinstance(data,dict) or data.get('f57')!=code[:6]
            or not isinstance(data.get('f58'),str) or not data['f58'].strip()
            or not isinstance(data.get('f127'),str) or data['f127'].strip() in ('','-','--')):
        raise ValueError('industry_capture_missing_or_wrong_stock')
    industry=data['f127'].strip();category=categories.get(industry)
    # Only literal labels reviewed in the provider snapshot are negative.
    # New labels stay unknown instead of silently excluding a new tech subtype.
    nontech=set(('一般零售|专业服务|专业连锁Ⅱ|专用设备|个护用品|中药Ⅱ|互联网电商|休闲食品|'
        '光伏设备|其他家电Ⅱ|其他电源设备Ⅱ|养殖业|农产品加工|农化制品|冶钢原料|出版|包装印刷|'
        '化学制品|化学制药|化学原料|医疗器械|医疗服务|医药商业|厨卫电器|地面兵装Ⅱ|基础建设|'
        '塑料|多元金融|家居用品|家电零部件Ⅱ|小家电|小金属|工程咨询服务Ⅱ|工程机械|广告营销|'
        '影视院线|房地产开发|摩托车及其他|数字媒体|文娱用品|旅游及景区|普钢|服装家纺|林业Ⅱ|'
        '橡胶|水泥|汽车服务|汽车零部件|油服工程|油气开采Ⅱ|渔业|游戏Ⅱ|炼化及贸易|焦炭Ⅱ|'
        '煤炭开采|照明设备Ⅱ|燃气Ⅱ|物流|特钢Ⅱ|环保设备Ⅱ|环境治理|生物制品|电力|电机Ⅱ|'
        '电池|电网设备|电视广播Ⅱ|白酒Ⅱ|种植业|纺织制造|自动化设备|航海装备Ⅱ|航空机场|'
        '航空装备Ⅱ|航运港口|装修建材|装修装饰Ⅱ|证券Ⅱ|调味发酵品Ⅱ|贸易Ⅱ|轨交设备Ⅱ|'
        '通用设备|造纸|铁路公路|银行Ⅱ|非白酒|风电设备|食品加工|饮料乳品|饲料').split('|'))
    if category is None and industry not in nontech:
        raise ValueError('industry_label_not_yet_classified')
    return dict(verified_as_of=observed.astimezone(ZoneInfo('Asia/Shanghai')).date().isoformat(),eligible=category is not None,
        categories=[category] if category else [],classification_source='eastmoney_primary_industry_f127',
        classification_system='Eastmoney provider industry taxonomy',source_field='data.f127',
        classification_date=None,classification_observed_at=document['observed_at'],
        actual_classification=industry,screening_price_as_of=as_of,
        evidence=[proof],basis='literal_provider_primary_industry_not_concept;capture_time_not_effective_date')


THS_TECH_INDUSTRIES = {
    '881121.TI': ('半导体','semiconductor'), '881122.TI': ('光学光电子','electronics'),
    '881123.TI': ('其他电子','electronics'), '881124.TI': ('消费电子','electronics'),
    '881172.TI': ('电子化学品','electronics'), '881270.TI': ('元件','electronics'),
    '881276.TI': ('军工电子','electronics'), '881130.TI': ('计算机设备','computer'),
    '881271.TI': ('IT服务','computer'), '881272.TI': ('软件开发','software'),
    '881129.TI': ('通信设备','communications'), '881162.TI': ('通信服务','communications'),
}


def hithink_industry_spec(as_of, industry_index=None):
    return dict(provider='hithink',as_of=as_of,command_group='index',arguments=
        ['constituents','--thscode',industry_index] if industry_index else ['catalog','--tag','industry'])


def _hithink_industry_literal(path, spec):
    """The response omits its index code: retain the exact request as evidence."""
    path=Path(path).resolve();request=path.parent/'request.json'
    if json.loads(request.read_text()) != spec:
        raise ValueError('ths_industry_request_mismatch')
    doc=json.loads(path.read_text())
    if not isinstance(doc,dict):raise ValueError('ths_industry_invalid_envelope')
    meta,data=doc.get('meta'),doc.get('data')
    rows=data.get('item') if isinstance(data,dict) else None
    if (doc.get('ok') is not True or doc.get('command')!='index.'+spec['arguments'][0]
            or not isinstance(meta,dict) or meta.get('source')!='remote' or meta.get('truncated') is not False
            or not isinstance(rows,list) or not rows or type(meta.get('count')) is not int or meta['count']!=len(rows)
            or type(data.get('timestamp')) is not int):
        raise ValueError('ths_industry_incomplete_or_failed_literal')
    try:observed=datetime.fromtimestamp(data['timestamp']/1000,ZoneInfo('Asia/Shanghai'))
    except (ValueError,OverflowError,OSError):raise ValueError('ths_industry_invalid_timestamp') from None
    if not date.fromisoformat(spec['as_of'])<=observed.date() or observed>datetime.now(ZoneInfo('Asia/Shanghai')):
        raise ValueError('ths_industry_invalid_observation_time')
    seen=set()
    for row in rows:
        code=row.get('thscode') if isinstance(row,dict) else None
        pattern=r'\d{6}\.TI' if spec['arguments'][0]=='catalog' else r'\d{6}\.(SH|SZ|BJ)'
        if (not isinstance(code,str) or not re.fullmatch(pattern,code) or code in seen
                or not isinstance(row.get('name'),str) or not row['name'].strip()
                or (spec['arguments'][0]=='constituents' and row.get('ticker')!=code[:6])):
            raise ValueError('ths_industry_invalid_or_duplicate_identity')
        seen.add(code)
    return rows,observed,[evidence(request,'hithink_ths_industry_request'),evidence(path,'hithink_ths_industry_literal')]


def hithink_ths_industry_fact(catalogue_path, members_path, industry_index, code, as_of):
    """Positive THS industry membership only; absence never becomes non-tech."""
    if not isinstance(code,str) or not re.fullmatch(r'\d{6}\.(SH|SZ|BJ)',code):
        raise ValueError('ths_industry_invalid_stock_code')
    if industry_index not in THS_TECH_INDUSTRIES:raise ValueError('ths_industry_not_reviewed_technology_group')
    catalogue,cat_time,cat_proofs=_hithink_industry_literal(catalogue_path,hithink_industry_spec(as_of))
    label,category=THS_TECH_INDUSTRIES[industry_index]
    if not any(row['thscode']==industry_index and row['name']==label for row in catalogue):
        raise ValueError('ths_industry_code_name_mismatch')
    members,observed,member_proofs=_hithink_industry_literal(members_path,hithink_industry_spec(as_of,industry_index))
    if cat_time>observed:raise ValueError('ths_industry_catalogue_observed_after_members')
    if not any(row['thscode']==code for row in members):return None
    return dict(eligible=True,categories=[category],classification_source='hithink_ths_industry_membership',
        classification_system='同花顺行业分类',source_field='index.catalog[tag=industry]+index.constituents.item[].thscode',
        verified_as_of=observed.date().isoformat(),classification_date=None,
        classification_observed_at=observed.isoformat(),classification_catalogue_observed_at=cat_time.isoformat(),
        screening_price_as_of=as_of,actual_classification=label,industry_index=industry_index,
        evidence=cat_proofs+member_proofs,
        capture=dict(catalogue_response_path=str(Path(catalogue_path).resolve()),
            members_response_path=str(Path(members_path).resolve()),industry_index=industry_index),
        basis='literal_THS_industry_membership_not_concept_or_SW_or_main_business_text;observation_not_historical_effective_date')


def collect_ths_industry(cache, universe_path, as_of, *, execute=False, reparse_only=False, limit_industries=None):
    """Explicit separate source, existing immutable request/checkpoint transport."""
    cache=Path(cache).resolve();rows=universe(universe_path);validate_ma_universe(universe_path,rows,as_of)
    if limit_industries is not None and (type(limit_industries) is not int or limit_industries<1):
        raise ValueError('ths_limit_industries_must_be_positive_integer')
    groups=list(THS_TECH_INDUSTRIES)[:limit_industries]
    if not execute and not reparse_only:
        return dict(mode='plan',provider='hithink_ths_industry_membership',as_of=as_of,
            candidate_count=len(rows),industry_indices=groups,network_requests=0,
            request_upper_bound=1+len(groups),absence_policy='unknown_not_nontechnology')
    cache.mkdir(parents=True,exist_ok=True)
    with (cache/'collector.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        output_path=cache/'financial-cache.json'
        output=json.loads(output_path.read_text()) if output_path.exists() else dict(
            kind='verified_screening_inputs_v1',as_of=as_of,financial_records={})
        if (not isinstance(output,dict) or output.get('as_of')!=as_of
                or output.get('universe_sha256',digest(universe_path))!=digest(universe_path)
                or not isinstance(output.get('financial_records'),dict)):
            raise ValueError('ths_industry_requires_exact_current_ma_universe')
        if execute:
            for path,spec,failure in cached_terminal_attempts(cache,as_of):
                if spec.get('provider')=='hithink':stop_if_terminal(cache,path,spec,execute=True)
        catalogue=request_file(cache,hithink_industry_spec(as_of),execute=execute)
        if catalogue is None:raise ValueError('ths_industry_catalogue_not_cached')
        actual_catalogue,_,_=_hithink_industry_literal(catalogue,hithink_industry_spec(as_of))
        actual_names={row['thscode']:row['name'] for row in actual_catalogue}
        if any(actual_names.get(group)!=THS_TECH_INDUSTRIES[group][0] for group in groups):
            raise ValueError('ths_requested_group_not_in_actual_industry_catalogue')
        output.update(universe_sha256=digest(universe_path),candidate_count=len(rows),
            industry_selection_basis='actual_ths_industry_membership_for_all_actual_ma_rows')
        # Keep earlier sources independently; the selected THS source cannot
        # silently inherit f127/SW facts or call a missing member non-tech.
        for row in rows:
            record=output['financial_records'].setdefault(row['symbol'],dict(
                symbol=row['symbol'],thscode=row['thscode'],verified_as_of=as_of,policy=POLICY,period_status='incomplete'))
            if not isinstance(record,dict) or record.get('symbol')!=row['symbol'] or record.get('thscode')!=row['thscode']:
                raise ValueError('ths_existing_record_identity_mismatch')
            previous=record.get('technology_main_business')
            if isinstance(previous,dict) and isinstance(previous.get('classification_source'),str):
                record.setdefault('industry_source_facts',{})[previous['classification_source']]=previous
            record['technology_main_business']=None
            record['ths_industry_memberships']=[]
        completed=[];missing=[];errors=[]
        for group in groups:
            members=request_file(cache,hithink_industry_spec(as_of,group),execute=execute)
            if members is None:missing.append(group);continue
            try:_hithink_industry_literal(members,hithink_industry_spec(as_of,group))
            except (ValueError,TypeError,KeyError,OSError,OverflowError) as exc:
                missing.append(group);errors.append(dict(industry_index=group,reason=type(exc).__name__));continue
            for row in rows:
                actual=hithink_ths_industry_fact(catalogue,members,group,row['thscode'],as_of)
                if actual is not None:
                    record=output['financial_records'][row['symbol']]
                    record['ths_industry_memberships'].append(actual)
                    record['technology_main_business']=actual if len(record['ths_industry_memberships'])==1 else None
            completed.append(group)
            write(output_path,output)
        verified=sum(isinstance(output['financial_records'][row['symbol']].get('technology_main_business'),dict) for row in rows)
        report=dict(provider='hithink_ths_industry_membership',as_of=as_of,candidate_count=len(rows),
            available_industry_indices=completed,missing_industry_indices=missing,
            errors=errors,
            reviewed_industry_count=len(THS_TECH_INDUSTRIES),queried_industry_count=len(groups),
            verified_eligible=verified,verified_nontech=0,unknown=len(rows)-verified,
            coverage_complete=False,absence_policy='unknown_not_nontechnology',
            classification_date_policy='provider_timestamp_is_observation_not_historical_effective_date')
        output['industry_collection']=report;write(output_path,output)
        write(cache/'ths-industry-collection.json',report)
        return report


def collect_fallback_industry(cache, universe_path, as_of, *, budget_seconds=45):
    """Independent bounded provider; a failed stock never vetoes other facts."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading
    import requests
    cache=Path(cache).resolve();cache.mkdir(parents=True,exist_ok=True)
    all_rows=universe(universe_path);validate_ma_universe(universe_path,all_rows,as_of)
    output_path=cache/'financial-cache.json'
    with (cache/'collector.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        output=json.loads(output_path.read_text()) if output_path.exists() else dict(
            kind='verified_screening_inputs_v1',as_of=as_of,financial_records={})
        if output.get('as_of')!=as_of or output.get('universe_sha256',digest(universe_path))!=digest(universe_path):
            raise ValueError('fallback_industry_requires_exact_current_ma_universe')
        output.update(universe_sha256=digest(universe_path),candidate_count=len(all_rows))
        reparsed=0
        for row in all_rows:
            record=output['financial_records'].get(row['symbol'],{})
            tech=record.get('technology_main_business') if isinstance(record,dict) else None
            if not isinstance(tech,dict) or tech.get('classification_source')!='eastmoney_primary_industry_f127':continue
            try:
                proofs=tech.get('evidence')
                if not isinstance(proofs,list) or len(proofs)!=1:continue
                proof=proofs[0]
                if (not Path(proof['path']).is_absolute()
                        or digest(proof['path'])!=proof['sha256']):continue
                literal=eastmoney_industry_fact(json.loads(Path(proof['path']).read_text()),row['thscode'],as_of,proof)
                reparsed+=int(literal!=tech);record['technology_main_business']=literal
            except (ValueError,TypeError,KeyError,OSError):continue
        pending=industry_candidates(all_rows,output['financial_records'],as_of,all_ma=True)
        started=time.monotonic();deadline=started+min(max(float(budget_seconds),1),45)
        capture=cache/'primary-industry'/str(time.time_ns());capture.mkdir(parents=True)
        stop=threading.Event();local=threading.local()
        def fetch(row):
            if stop.is_set() or time.monotonic()>=deadline:return row,None,'provider_stopped_or_deadline'
            code=row['thscode'];market='1' if code.endswith('.SH') else '0'
            spec=dict(endpoint='https://push2.eastmoney.com/api/qt/stock/get',
                      secid=market+'.'+row['symbol'],fields='f57,f58,f127')
            if not hasattr(local,'session'):
                local.session=requests.Session();local.session.headers['User-Agent']='Mozilla/5.0'
            try:
                response=local.session.get(spec['endpoint'],params={'secid':spec['secid'],
                    'fields':spec['fields'],'ut':os.environ.get('EASTMONEY_UT')},timeout=(3,4))
                if response.status_code in (403,429):stop.set()
                document=dict(provider='eastmoney_primary_industry_f127',thscode=code,
                    screening_as_of=as_of,observed_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                    request=spec,http_status=response.status_code,http_date=response.headers.get('Date'))
                try:document['response']=response.json()
                except ValueError:document['response']=None
                path=capture/(code+'.json');write(path,document)
                proof=evidence(path,'eastmoney_primary_industry_f127')
                return row,eastmoney_industry_fact(document,code,as_of,proof),None
            except Exception as exc:return row,None,type(exc).__name__
        errors=[];saved=0
        # ponytail: eight public-data workers, no retries; switch to a bulk
        # industry source if a larger daily MA set exceeds the 45-second budget.
        with ThreadPoolExecutor(max_workers=8) as pool:
            for future in as_completed([pool.submit(fetch,row) for row in pending]):
                row,tech,error=future.result()
                if tech is None:
                    errors.append(dict(symbol=row['symbol'],reason=error));continue
                record=output['financial_records'].setdefault(row['symbol'],dict(
                    symbol=row['symbol'],thscode=row['thscode'],verified_as_of=as_of,
                    policy=POLICY,period_status='incomplete'))
                record['technology_main_business']=tech;saved+=1
        report=dict(provider='eastmoney_primary_industry_f127',as_of=as_of,
            requested=len(pending),saved=saved,reparsed=reparsed,failed=len(errors),errors=errors,
            elapsed_seconds=round(time.monotonic()-started,3),capture_directory=str(capture),
            classification_date_policy='observed_at_is_capture_only_not_historical_effective_date')
        output['industry_fallback']=report;write(output_path,output)
        write(capture/'report.json',report)
        return report


def industry_candidates(all_rows, records, as_of, all_ma=False):
    if not all_ma:
        return [row for row in all_rows if needs_technology(records.get(row['symbol'],{}),as_of)]
    pending=[]
    for row in all_rows:
        record=records.get(row['symbol'],{})
        if (not isinstance(record,dict) or (record and (record.get('symbol')!=row['symbol']
                or record.get('thscode')!=row['thscode']))):
            raise ValueError('Industry cache stock identity does not match MA universe')
        if not current_industry(record,row['thscode'],as_of):pending.append(row)
    return pending


def validate_ma_universe(path, rows, as_of):
    """All-MA mode is bound to the actual dated 60-bar snapshot, not a code list."""
    document=json.loads(Path(path).read_text())
    if not isinstance(document,dict) or document.get('as_of')!=as_of:
        raise ValueError('Industry-all-MA needs the exact as-of MA snapshot')
    for row in rows:
        days,prices=row.get('dates'),row.get('ohlc')
        if (not isinstance(days,list) or len(days)!=60 or not isinstance(prices,list) or len(prices)!=60
                or any(not isinstance(day,str) or date.fromisoformat(day).isoformat()!=day for day in days)
                or days[-1]!=as_of or any(a>=b for a,b in zip(days,days[1:]))):
            raise ValueError('Industry-all-MA needs 60 actual dated bars ending at as-of')
        for values in prices:
            if (not isinstance(values,list) or len(values)!=4
                    or any(type(value) not in (int,float) or not math.isfinite(value) or value<=0 for value in values)
                    or values[1]<max(values[0],values[3]) or values[2]>min(values[0],values[3])):
                raise ValueError('Industry-all-MA has invalid actual OHLC')
        # Preserve the producer's MA decision; a second summation order can
        # reverse one-ULP equality boundaries and is not an industry operation.
        means=row.get('MA5_10_20_60')
        if (not isinstance(means,list) or len(means)!=4
                or any(type(value) not in (int,float) or not math.isfinite(value) or value<=0 for value in means)
                or not all(a>b for a,b in zip(means,means[1:]))):
            raise ValueError('Industry-all-MA needs the producer MA-alignment declaration')


def collect_industry(cache, output, output_path, all_rows, args):
    """Independent post-financial mode; never calls income/balance/profit APIs."""
    all_ma=getattr(args,'industry_all_ma',False)
    pending=industry_candidates(all_rows,output.get('financial_records',{}),args.as_of,all_ma)
    batches=[pending[i:i+2] for i in range(0,len(pending),2)]
    selected=batches[:args.limit_batches] if args.limit_batches else batches
    for bi,batch in enumerate(selected):
        spec=dict(provider='mx_data',as_of=args.as_of,query=industry_query(batch,args.as_of))
        path=request_file(cache,spec,execute=args.execute,retry_failed=args.retry_failed,
            **({'allow_frequency_recovery':True} if getattr(args,'resume_after_probe',False) and all_ma else {}))
        for row in batch:
            if all_ma:
                if not output['financial_records'].get(row['symbol']):
                    output['financial_records'][row['symbol']]=dict(symbol=row['symbol'],thscode=row['thscode'],
                        verified_as_of=args.as_of,policy=POLICY,period_status='incomplete')
            record=output['financial_records'][row['symbol']]
            if not path:
                record['pending_industry_request']=spec
                continue
            try:
                tables=mx_tables(path)
                actual={}
                for field in ('industry_sw1','industry_sw2','industry_sw3'):
                    item=mx_fact(path,tables,row['thscode'],field,args.as_of,args.as_of)
                    if item:
                        item.update(thscode=row['thscode'],as_of=args.as_of)
                        actual[field]=item
                record['technology_main_business']=technology_from_facts(actual,args.as_of)
                record.setdefault('industry_evidence',{}).setdefault('actual_provider_facts',{}).update(actual)
            except (ValueError,TypeError,KeyError) as exc:
                record.setdefault('industry_collection_errors',[]).append(str(exc))
            record['industry_collection_evidence']=[evidence(path,'eastmoney_mx_literal')]
        write(output_path,output)
        print(json.dumps(dict(phase='missing_industry_only',batch=bi+1,selected_batches=len(selected),
            **({'eligible_ma_rows':len(pending)} if all_ma else {'eligible_financial_rows':len(pending)}),
            saved=str(output_path))),flush=True)


def assemble(row, current, mx_path, tables, balance_path, indicator_path, as_of, audit_year, mx_sources=()):
    code = row['thscode']
    end = current['report_period']
    annual = latest_disclosed_annual(current['directory'], code, as_of)
    facts, errors = {'net_profit': current['net_profit'], 'revenue_yoy_pct': current['revenue_yoy_pct']}, []
    sources = ([(mx_path, tables)] if mx_path else []) + list(mx_sources)
    def lookup(field, target):
        found = [item for path, source_tables in sources
                 if (item := mx_fact(path, source_tables, code, field, target, as_of)) is not None]
        if len({json.dumps(item['value'], ensure_ascii=False) for item in found}) > 1:
            raise ValueError('mx_conflicting_independent_responses')
        return found[0] if found else None
    industry_facts = {}
    for field in ('industry_sw1', 'industry_sw2', 'industry_sw3'):
        try:
            item = lookup(field, as_of)
            if item:
                industry_facts[field] = item
        except (ValueError, TypeError, KeyError, OverflowError):
            pass  # Industry evidence is independent; it cannot invalidate financial facts.
    for key, target in [('ST', as_of), ('star_ST', as_of), ('audit', annual), ('audit_disclosure', annual),
                        ('disclosure', end), ('deducted_net_profit', end), ('net_assets', end), ('revenue_yoy_pct', end)]:
        try:
            found = lookup('disclosure' if key == 'audit_disclosure' else key, target)
            if found is not None:
                facts[key] = found
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            errors.append(f'{key}:{exc}')
    if facts.get('net_assets') is None and balance_path:
        try:
            facts['net_assets'] = balance_fact(balance_path, code, end, as_of)
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            errors.append(f'balance:{exc}')
    if facts.get('revenue_yoy_pct') is None and indicator_path:
        try:
            facts['revenue_yoy_unscaled'] = indicator_fact(indicator_path, code, end)
            errors.append('revenue_yoy_unit_not_declared')
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            errors.append(f'indicator:{exc}')
    required = ('revenue_yoy_pct', 'net_profit', 'deducted_net_profit', 'net_assets', 'ST', 'star_ST', 'audit', 'audit_disclosure', 'disclosure')
    missing = [key for key in required if facts.get(key) is None]
    proofs = {item['evidence']['path']: item['evidence'] for item in facts.values() if item}
    directory_proof = current['directory']['evidence']
    proofs[directory_proof['path']] = directory_proof
    for raw_path, provider in [(mx_path, 'eastmoney_mx_literal'), (balance_path, 'hithink_balance_literal'),
                               (indicator_path, 'hithink_indicators_literal'),
                               *[(path, 'eastmoney_mx_literal') for path, _ in mx_sources]]:
        if raw_path:
            proof = evidence(raw_path, provider)
            proofs[proof['path']] = proof
    for item in [*facts.values(), *industry_facts.values()]:
        if item:
            item.update(thscode=code, as_of=as_of)
    complete = not missing and not errors
    value = lambda key: facts.get(key, {}).get('value') if facts.get(key) else None
    technology = technology_from_facts(industry_facts, as_of)
    return {'symbol': row.get('symbol', code[:6]), 'thscode': code, 'policy': POLICY, 'verified_as_of': as_of,
            'period_status': 'actual_same_period' if complete else 'incomplete',
            'latest_disclosures_checked': True, 'latest_directory': current['directory'],
            'latest_directory_report_period': end, 'latest_directory_as_of': as_of,
            'latest_directory_evidence': [directory_proof],
            'published_on': value('disclosure'), 'report_period': end,
            'revenue_yoy_pct': value('revenue_yoy_pct'), 'net_profit': value('net_profit'),
            'deducted_net_profit': value('deducted_net_profit'), 'net_assets': value('net_assets'),
            'holder_equity_total': value('net_assets'),
            'net_assets_definition': facts.get('net_assets', {}).get('definition') if facts.get('net_assets') else None,
            'annual_audit_opinion': 'standard_unqualified' if value('audit') == '标准无保留意见' else value('audit'),
            'audit_report_period': annual, 'audit_published_on': value('audit_disclosure'),
            'is_st': value('ST'), 'is_star_st': value('star_ST'),
            'st_as_of': as_of if value('ST') is not None and value('star_ST') is not None else None,
            'facts': facts, 'evidence': list(proofs.values()), 'missing_facts': missing, 'parse_errors': errors,
            'technology_main_business': technology,
            'industry_evidence': {'catalogue_industry': row.get('industry'),
                'catalogue_subindustry': row.get('subindustry'), 'catalogue_proxy': row.get('tech_industry_proxy'),
                'actual_provider_facts': industry_facts,
                'verified_as_of': None, 'eligible': None, 'categories': [],
                'note': 'C39/I63 and other catalogue labels are proxies; no main-business eligibility is inferred'}}


def universe(path):
    doc = json.loads(Path(path).read_text())
    rows = doc.get('candidates') if isinstance(doc, dict) else doc
    if not isinstance(rows, list):
        raise ValueError('Expected explicit candidate list')
    output = []
    for original in rows:
        row = dict(original)
        symbol, exchange = str(row.get('symbol', '')), EXCHANGES.get(row.get('exchange'))
        if not re.fullmatch(r'\d{6}', symbol) or exchange is None:
            raise ValueError('Candidate needs six-digit symbol and explicit supported exchange')
        row['thscode'] = symbol + '.' + exchange
        output.append(row)
    if len({x['thscode'] for x in output}) != len(output):
        raise ValueError('Duplicate explicit candidate')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--universe', required=True)
    parser.add_argument('--cache-dir', required=True)
    parser.add_argument('--as-of', default='2026-10-19')
    parser.add_argument('--minimum-report', default='2026-06-30')
    parser.add_argument('--audit-year', type=int, default=2025, help='Deprecated compatibility argument; actual per-stock disclosed annual directories determine audit periods')
    parser.add_argument('--limit-batches', type=int)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--reparse-only', action='store_true', help='Use cached public literals; never call APIs')
    parser.add_argument('--include-industry', action='store_true',
                        help='One independent dated Shenwan query per batch for financially clear rows only')
    parser.add_argument('--industry-all-ma', action='store_true',
                        help='With --include-industry, query all dated MA rows independently of financial eligibility')
    parser.add_argument('--industry-source',choices=('mx','hithink-ths'),default='mx',
                        help='Explicit independent THS industry taxonomy; never concept or SW relabelling')
    parser.add_argument('--limit-industries',type=int,help='Bound the number of literal THS industry constituent requests')
    parser.add_argument('--retry-failed', action='store_true', help='Explicitly create new immutable raw attempts')
    parser.add_argument('--resume-after-probe', action='store_true',
                        help='Explicit later industry-all-MA run after a verified successful single MX probe')
    args = parser.parse_args()
    if args.execute and args.reparse_only:
        parser.error('--execute and --reparse-only are mutually exclusive')
    if args.industry_all_ma and not args.include_industry:
        parser.error('--industry-all-ma requires --include-industry')
    if args.resume_after_probe and (not args.execute or not args.industry_all_ma or args.retry_failed):
        parser.error('--resume-after-probe requires a later --execute --include-industry --industry-all-ma run without --retry-failed')
    date.fromisoformat(args.as_of); date.fromisoformat(args.minimum_report)
    if args.minimum_report > args.as_of:
        parser.error('Required report periods must not be in the future')
    if args.limit_batches is not None and args.limit_batches < 1:
        parser.error('--limit-batches must be positive')
    if args.limit_industries is not None and args.industry_source!='hithink-ths':
        parser.error('--limit-industries requires --industry-source hithink-ths')
    if args.industry_source=='hithink-ths':
        if not args.include_industry or not args.industry_all_ma or args.retry_failed or args.resume_after_probe or args.limit_batches is not None:
            parser.error('THS source requires --include-industry --industry-all-ma; MX retry/recovery flags are not applicable')
        result=collect_ths_industry(args.cache_dir,args.universe,args.as_of,execute=args.execute,
            reparse_only=args.reparse_only,limit_industries=args.limit_industries)
        print(json.dumps(result,ensure_ascii=False));return
    all_rows = universe(args.universe)
    if args.industry_all_ma:validate_ma_universe(args.universe,all_rows,args.as_of)
    batches = [all_rows[i:i+2] for i in range(0, len(all_rows), 2)]
    selected = batches[:args.limit_batches] if args.limit_batches else batches
    cache = Path(args.cache_dir).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    plan = {'schema': 'public_financial_collection_plan_v1', 'as_of': args.as_of,
            'universe_sha256': digest(args.universe), 'candidate_count': len(all_rows),
            'selected_batch_count': len(selected), 'batch_size': 2, 'default_network': False,
            'minimum_report': args.minimum_report, 'audit_year_argument': args.audit_year,
            'audit_basis': 'actual_provider_directory_per_stock',
            'per_batch': [{'thscodes': [row['thscode'] for row in batch],
                'income_directory': [hithink_spec(row['thscode'], 'income', args.as_of) for row in batch],
                'then': 'one MXData factual query; same-period balance/indicators if missing; one independent missing-only MX supplement per stock',
                'request_upper_bound': 1+4*len(batch)} for batch in selected],
            'price_adjustment_certified': False, 'technology_main_business_certified': False}
    if args.include_industry:
        existing_path=cache/'financial-cache.json'
        if not existing_path.is_file() and not args.industry_all_ma:
            raise ValueError('Existing financial-cache.json required for industry-only supplementation')
        existing=json.loads(existing_path.read_text()) if existing_path.is_file() else {'financial_records':{}}
        if args.industry_all_ma and existing_path.is_file() and (existing.get('as_of')!=args.as_of or existing.get('universe_sha256')!=digest(args.universe)):
            raise ValueError('Industry-all-MA cache must match exact as-of and MA universe SHA')
        eligible=industry_candidates(all_rows,existing.get('financial_records',{}),args.as_of,args.industry_all_ma)
        industry_batches=[eligible[i:i+2] for i in range(0,len(eligible),2)]
        if args.limit_batches:
            industry_batches=industry_batches[:args.limit_batches]
        plan.update(mode='missing_industry_only',industry_selection_basis='all_actual_ma_rows' if args.industry_all_ma else 'financially_clear_rows',
            **({'eligible_ma_rows':len(eligible)} if args.industry_all_ma else {'eligible_financial_rows':len(eligible)}),
            selected_batch_count=len(industry_batches),
            per_batch=[dict(thscodes=[row['thscode'] for row in batch],
                query=industry_query(batch,args.as_of),request_upper_bound=1) for batch in industry_batches])
    write(cache / 'plan.json', plan)
    if not args.execute and not args.reparse_only:
        print(json.dumps({'mode': 'plan', 'candidate_count': len(all_rows), 'batches': plan['selected_batch_count'], 'saved': str(cache/'plan.json'), 'network_requests': 0}))
        return
    lock = (cache / 'collector.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        output_path = cache / 'financial-cache.json'
        output = json.loads(output_path.read_text()) if output_path.exists() else {'kind': 'verified_screening_inputs_v1', 'as_of': args.as_of, 'financial_records': {}}
        if output.get('as_of') != args.as_of:
            raise ValueError('Refuse to mix cache as-of dates')
        if output.get('universe_sha256', digest(args.universe)) != digest(args.universe):
            raise ValueError('Refuse to mix different candidate universes')
        if args.industry_all_ma and output_path.exists() and output.get('universe_sha256')!=digest(args.universe):
            raise ValueError('Industry-all-MA cache must match exact MA universe SHA')
        if output.get('minimum_report', args.minimum_report) != args.minimum_report:
            raise ValueError('Refuse to mix different reporting policies')
        if args.resume_after_probe:
            resume_frequency_after_probe(cache,args.as_of)
        stopped=cached_terminal(cache,args.as_of,allow_frequency_recovery=args.resume_after_probe) if args.execute else None
        if stopped:
            path,spec=stopped
            if not args.retry_failed or args.industry_all_ma:
                stop_if_terminal(cache,path,spec,execute=True)
            # Explicit retry of a terminal stop is a single probe, never bulk resume.
            path=request_file(cache,spec,execute=True,retry_failed=True)
            probe=dict(status='single_probe_response_saved',automatic_bulk_resume=False,
                response_path=str(path.resolve()),response_sha256=digest(path),
                observed_at_ns=time.time_ns(),
                preceding_frequency_attempts=[dict(response_path=str(p.resolve()),response_sha256=digest(p))
                    for p,s,f in cached_terminal_attempts(cache,args.as_of)
                    if s.get('provider')==spec['provider'] and f.get('limit_kind')=='provider_frequency_112'],
                message='单次探测已保存；未自动恢复批量采集。')
            write(cache/'terminal-probe.json',probe)
            print(json.dumps(probe,ensure_ascii=False),flush=True)
            return
        if args.include_industry:
            if args.industry_all_ma:
                output.update(universe_sha256=digest(args.universe),candidate_count=len(all_rows),industry_selection_basis='all_actual_ma_rows')
            collect_industry(cache,output,output_path,all_rows,args)
            return
        for bi, batch in enumerate(selected):
            latest, paths = {}, {}
            for row in batch:
                code = row['thscode']
                path = request_file(cache, hithink_spec(code, 'income', args.as_of), execute=args.execute, retry_failed=args.retry_failed)
                paths[code] = path
                try:
                    if path is None:
                        raise ValueError('income_literal_not_cached')
                    latest[code] = latest_income(path, code, args.as_of, args.minimum_report)
                except (ValueError, TypeError, KeyError, OverflowError) as exc:
                    output['financial_records'][row['symbol']] = {'symbol': row['symbol'], 'thscode': code, 'policy': POLICY, 'verified_as_of': args.as_of,
                        'period_status': 'incomplete', 'latest_disclosures_checked': False,
                        'parse_errors': [str(exc)], 'evidence': [evidence(path, 'hithink_income_literal')] if path else []}
            active = [row for row in batch if row['thscode'] in latest]
            mx_path, tables, mx_error = None, [], None
            if active:
                spec = {'provider': 'mx_data', 'as_of': args.as_of, 'query': query_for(active, latest, args.as_of, args.audit_year)}
                mx_path = request_file(cache, spec, execute=args.execute, retry_failed=args.retry_failed)
                try:
                    tables = mx_tables(mx_path)
                except (ValueError, TypeError, KeyError) as exc:
                    mx_error = str(exc)
            for row in active:
                current = latest[row['thscode']]
                # Parse once before fetching public same-period fallbacks.
                record = assemble(row, current, mx_path, tables, None, None, args.as_of, args.audit_year)
                bp = ip = None
                if record.get('net_assets') is None:
                    bp = request_file(cache, hithink_spec(row['thscode'], 'balance-sheet', args.as_of), execute=args.execute, retry_failed=args.retry_failed)
                if record.get('revenue_yoy_pct') is None:
                    ip = request_file(cache, hithink_spec(row['thscode'], 'indicators', args.as_of, current['report_period']), execute=args.execute, retry_failed=args.retry_failed)
                record = assemble(row, current, mx_path, tables, bp, ip, args.as_of, args.audit_year)
                if record['missing_facts']:
                    supplement_spec = dict(provider='mx_data', as_of=args.as_of,
                        query=query_missing(row, record, args.as_of, args.audit_year))
                    supplement_path = request_file(cache, supplement_spec, execute=args.execute, retry_failed=args.retry_failed)
                    if supplement_path:
                        try:
                            record = assemble(row, current, mx_path, tables, bp, ip, args.as_of, args.audit_year,
                                mx_sources=[(supplement_path, mx_tables(supplement_path))])
                        except (ValueError, TypeError, KeyError) as exc:
                            record['parse_errors'].append('supplement:' + str(exc))
                    else:
                        record['pending_supplement'] = supplement_spec
                if mx_error:
                    record.setdefault('collection_errors', []).append(mx_error)
                output['financial_records'][row['symbol']] = record
            actual_years = sorted({int(record['audit_report_period'][:4]) for record in output['financial_records'].values()
                if isinstance(record.get('audit_report_period'), str)})
            output.update(collection_schema='provider_financial_fact_cache_v1', universe_sha256=digest(args.universe),
                candidate_count=len(all_rows), cached_records=len(output['financial_records']),
                minimum_report=args.minimum_report, audit_year=actual_years[0] if len(actual_years) == 1 else None,
                audit_years=actual_years, audit_basis='actual_provider_directory_per_stock',
                report_age_limit_days=REPORT_AGE_LIMIT_DAYS,
                dataset=None, price_adjustment_certified=False, technology_main_business_certified=False)
            write(output_path, output)
            print(json.dumps({'batch': bi+1, 'selected_batches': len(selected), 'cached_records': len(output['financial_records']),
                'complete_fact_rows': sum(row.get('period_status') == 'actual_same_period' for row in output['financial_records'].values()),
                'saved': str(output_path)}, ensure_ascii=False), flush=True)
    finally:
        lock.close()


if __name__ == '__main__':
    try:
        main()
    except CollectionStopped as exc:
        print(json.dumps(exc.checkpoint, ensure_ascii=False), flush=True)
        raise SystemExit(3)
