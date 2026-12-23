"""Bounded stdlib Tencent public snapshot for explicit known codes; no DB/catalog writes."""
import concurrent.futures as futures
import datetime as dt
import hashlib
import math
import re
import time
import urllib.request
from zoneinfo import ZoneInfo

TZ = ZoneInfo('Asia/Shanghai')
VENUES = {'1': ('sh', 'SSE', 'SH'), '51': ('sz', 'SZSE', 'SZ'), '62': ('bj', 'BSE', 'BJ')}
CLOCK = 'sh000001'  # Index market clock only; never a stock identity.

def _request(keys, deadline):
    if time.monotonic() >= deadline: raise TimeoutError('batch deadline before request')
    url = 'https://qt.gtimg.cn/q=' + ','.join(keys)
    request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0', 'Referer': 'https://finance.qq.com/'})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=max(.1, min(10, deadline - time.monotonic()))) as response:
        raw = response.read()
    text = raw.decode('gb18030')
    return text, {'url': url, 'sha256': hashlib.sha256(raw).hexdigest(), 'encoding': 'gb18030', 'raw_response': text}

def _bindings(text):
    result = {}
    for key, body in re.findall(r'v_([a-z]{2}\d{6})="([^"]*)"\s*;', text):
        if key in result and result[key] != body:
            raise ValueError('conflicting quote binding: ' + key)
        result[key] = body
    return result

def _quote(key, body):
    p = body.split('~')
    if len(p) <= 34 or p[0] not in VENUES or VENUES[p[0]][0] != key[:2] or p[2] != key[2:] or not p[1].strip():
        raise ValueError('unverified market type/code/name')
    stamp = dt.datetime.strptime(p[30], '%Y%m%d%H%M%S').replace(tzinfo=TZ)
    values = [float(p[i]) for i in (5, 33, 34, 3)]  # open / high / low / last.
    op, hi, lo, cl = values
    if not all(math.isfinite(v) and v > 0 for v in values) or hi < max(op, cl) or lo > min(op, cl) or hi < lo:
        raise ValueError('invalid daily OHLC')
    activity = float(p[6])
    if not math.isfinite(activity) or activity <= 0:
        raise ValueError('no observed trading activity')
    _, exchange, suffix = VENUES[p[0]]
    item = dict(ticker=p[2], thscode=p[2] + '.' + suffix, name=p[1].strip(), exchange=exchange,
                open_price=op, high_price=hi, low_price=lo, last_price=cl, volume=None,
                actual_quote_time=stamp.isoformat(), provider_code=key)
    return item, stamp

def public_snapshot(codes, timeout=60):
    """Use actual market-clock date and only closed same-day literal stock quotes.

    Full request identities must be six-digit.CODE or provider-prefixed codes.
    Returned volume is NULL: Tencent's raw unit is not independently verified.
    Missing/failed/filtered codes remain explicit; this is no catalog discovery.
    """
    started = time.monotonic(); deadline = started + max(.1, min(float(timeout), 60.))
    requested, invalid = {}, []
    for raw in codes:
        value = str(raw).strip(); match = re.fullmatch(r'(\d{6})\.(SH|SZ|BJ)', value.upper())
        key = match[2].lower() + match[1] if match else value.lower()
        if not re.fullmatch(r'(sh|sz|bj)\d{6}', key) or key == CLOCK:
            invalid.append(dict(code=value, reason='invalid explicit stock venue or reserved index clock')); continue
        requested[key] = value
    items, errors, filtered, raw_responses = [], [], [], []
    try:
        text, evidence = _request([CLOCK], deadline); raw_responses.append(evidence)
        clock_item, clock_time = _quote(CLOCK, _bindings(text)[CLOCK])
        now = dt.datetime.now(TZ); close = clock_time.replace(hour=15, minute=0, second=0, microsecond=0)
        if clock_time.weekday() >= 5 or clock_time < close or now < close or clock_time > now:
            raise ValueError('market clock does not prove a completed trading day')
    except Exception as exc:
        return {'ok': False, 'data': {'item': [], 'total': 0, 'trading_date': None},
                'meta': {'provider': 'Tencent public literal quote', 'truncated': True, 'identities': [],
                         'errors': ['market_clock: ' + str(exc)], 'missing_codes': sorted(requested),
                         'invalid_codes': invalid, 'raw_responses': raw_responses, 'scope': 'requested_codes_only'}}
    keys = sorted(requested); chunks = [keys[i:i+100] for i in range(0, len(keys), 100)]
    pool = futures.ThreadPoolExecutor(max_workers=min(10, max(1, len(chunks))))
    jobs = {pool.submit(_request, chunk, deadline): chunk for chunk in chunks}; pending = set(jobs)
    try:
        for job in futures.as_completed(jobs, timeout=max(.001, deadline - time.monotonic())):
            pending.discard(job)
            try:
                text, evidence = job.result(); raw_responses.append(evidence); returned = _bindings(text)
                for key in jobs[job]:
                    if key not in returned or not returned[key]:
                        filtered.append(dict(code=key, reason='no literal quote returned')); continue
                    try:
                        item, quote_time = _quote(key, returned[key])
                        if quote_time.date() != clock_time.date() or quote_time < close or quote_time > dt.datetime.now(TZ):
                            raise ValueError('stale/not-closed/future quote relative to actual market clock')
                        items.append(item)
                    except (ValueError, IndexError, TypeError) as exc:
                        filtered.append(dict(code=key, reason=str(exc)))
            except Exception as exc:
                errors.append({'codes': jobs[job], 'reason': str(exc)})
    except futures.TimeoutError:
        errors.append({'codes': sorted(key for job in pending for key in jobs[job]), 'reason': 'batch deadline'})
    finally:
        for job in pending: job.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
    items.sort(key=lambda r: r['provider_code']); received = {item['provider_code'] for item in items}
    identities = [dict(symbol=r['ticker'], name=r['name'], exchange=r['exchange'], industry=None,
                       subindustry=None, provider_code=r['provider_code']) for r in items]
    return {'ok': bool(items), 'data': {'item': items, 'total': len(items),
            'trading_date': clock_time.date().isoformat(), 'timestamp': int(clock_time.timestamp()*1000)},
            'meta': {'provider': 'Tencent public literal quote', 'scope': 'requested_codes_only',
                     'truncated': bool(errors), 'coverage_partial': bool(errors or filtered or invalid), 'requested_codes': len(keys),
                     'received_valid_closed_quotes': len(items), 'missing_codes': sorted(set(keys) - received),
                     'invalid_codes': invalid, 'filtered': filtered, 'errors': errors, 'identities': identities,
                     'market_clock': {'provider_code': CLOCK, 'kind': 'index_only_not_stock_identity',
                                      'actual_quote_time': clock_time.isoformat(), 'trading_date': clock_time.date().isoformat()},
                     'volume': 'NULL; provider raw unit not independently verified',
                     'elapsed_seconds': time.monotonic()-started, 'raw_responses': raw_responses}}
