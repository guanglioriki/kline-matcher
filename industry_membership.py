"""Verified THS industry membership; independent of prices and MA qualification."""
import argparse
from collections import Counter, defaultdict
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from financial_collector import (THS_TECH_INDUSTRIES, EXCHANGES, CollectionStopped,
    _hithink_industry_literal, hithink_industry_spec, cached_terminal_attempts,
    request_file, write)

ROOT = Path(__file__).resolve().parent
DEFAULT_PATH = ROOT/'data/screening/industry-memberships.json'
SOURCE = 'hithink_ths_industry_membership'
SYSTEM = '同花顺行业分类'
KIND = 'verified_ths_industry_memberships_v1'


def _universe(manifest):
    rows = manifest['dataset']['catalogue']
    result = {}
    for row in rows:
        symbol, exchange = row['symbol'], EXCHANGES[row['exchange']]
        if not re.fullmatch(r'\d{6}', symbol) or symbol in result:
            raise ValueError('industry_catalogue_identity_invalid')
        result[symbol] = symbol+'.'+exchange
    canonical = sorted((symbol, code) for symbol, code in result.items())
    digest = hashlib.sha256(json.dumps(canonical, separators=(',', ':')).encode()).hexdigest()
    return result, digest


def _empty(count=0, reason='industry_manifest_not_available'):
    return dict(status='unavailable', mapping={}, industries=[], errors=[dict(reason=reason)],
        coverage=dict(catalogue_stocks=count,mapped_stocks=0,unknown_stocks=count,
                      available_industries=0,expected_industries=0,missing_industries=[],
                      missing_industry_count=0,verified_technology_stocks=0,verified_nontech_stocks=0))


def _read_literal(record, spec):
    rows, observed, proofs = _hithink_industry_literal(record['response_path'], spec)
    if record.get('evidence') != proofs or record.get('observed_at') != observed.isoformat():
        raise ValueError('industry_literal_evidence_changed')
    return rows, observed


def inspect_ths_industries(manifest, path=None):
    """Read hashes and literal requests on every call; never borrow fixture authority."""
    if manifest.get('fixture_scope') == 'OFFLINE_TEST_ONLY':
        return _empty(reason='offline_fixture_uses_no_production_industry')
    try:
        universe, digest = _universe(manifest)
    except (ValueError, TypeError, KeyError):
        return _empty(reason='industry_catalogue_identity_invalid')
    try:
        document = json.loads(Path(path or DEFAULT_PATH).read_text())
        as_of = document['as_of']
        if (document.get('kind') != KIND
                or date.fromisoformat(as_of) > date.fromisoformat(manifest['as_of'])):
            raise ValueError('industry_manifest_not_bound_to_catalogue')
        catalogue, cat_time = _read_literal(document['catalogue'], hithink_industry_spec(as_of))
        labels = {row['thscode']:row['name'] for row in catalogue if re.fullmatch(r'881\d{3}\.TI',row['thscode'])}
        if not labels:
            raise ValueError('industry_catalogue_has_no_881_groups')
    except (ValueError, TypeError, KeyError, OSError, OverflowError) as exc:
        return _empty(len(universe), str(exc) if isinstance(exc,ValueError) else type(exc).__name__)
    records=document.get('groups')
    if not isinstance(records,list):return _empty(len(universe),'industry_groups_invalid')
    duplicates=Counter(row.get('index') for row in records if isinstance(row,dict) and isinstance(row.get('index'),str))
    memberships = defaultdict(list); groups = {}; errors = []
    for group in records:
        index = group.get('index') if isinstance(group,dict) else None
        try:
            if index not in labels or duplicates[index]!=1 or group.get('name') != labels[index]:
                raise ValueError('industry_code_name_mismatch_or_duplicate')
            rows, observed = _read_literal(group, hithink_industry_spec(as_of,index))
            if cat_time > observed:
                raise ValueError('industry_catalogue_observed_after_members')
            category = THS_TECH_INDUSTRIES.get(index, (None,None))[1]
            if category is not None and THS_TECH_INDUSTRIES[index][0] != labels[index]:
                raise ValueError('industry_technology_code_name_mismatch')
            fact = dict(id='ths:'+index,name=labels[index],industry=labels[index],industry_index=index,
                        classification_date=None,source=SOURCE,
                        classification_system=SYSTEM,observed_at=observed.isoformat(),
                        screening_price_as_of=as_of,categories=[category] if category else [])
            groups[index] = fact
            for row in rows:
                symbol = row['ticker']
                if universe.get(symbol) == row['thscode']:
                    memberships[symbol].append(fact)
        except (ValueError, TypeError, KeyError, OSError, OverflowError) as exc:
            errors.append(dict(index=index,reason=str(exc) if isinstance(exc,ValueError) else type(exc).__name__))
    mapping = {symbol:values[0] for symbol,values in memberships.items() if len(values)==1}
    ambiguous = sorted(symbol for symbol,values in memberships.items() if len(values)!=1)
    if ambiguous:
        errors.append(dict(reason='ambiguous_industry_membership',symbols=ambiguous))
    industries = [dict(fact,count=sum(value['id']==fact['id'] for value in mapping.values())) for fact in groups.values()]
    industries.sort(key=lambda row:row['id'])
    missing = sorted(set(labels)-groups.keys())
    technology = sum(bool(row['categories']) for row in mapping.values())
    return dict(status='complete' if not missing and len(mapping)==len(universe) and not errors else 'partial',
        mapping=mapping,industries=industries,errors=errors,
        coverage=dict(catalogue_stocks=len(universe),mapped_stocks=len(mapping),
                      unknown_stocks=len(universe)-len(mapping),available_industries=len(groups),
                      expected_industries=len(labels),missing_industries=['ths:'+value for value in missing],
                      missing_industry_count=len(missing),verified_technology_stocks=technology,
                      verified_nontech_stocks=len(mapping)-technology),
        collection_stop=document.get('collection_stop'),as_of=as_of,
        catalogue_snapshot_changed=document.get('catalogue_identity_sha256')!=digest,
        historical_classification_certified=False)


def inspect_industries(manifest, path=None):
    """Production uses Eastmoney; explicit THS archives remain auditable."""
    if manifest.get('fixture_scope')=='OFFLINE_TEST_ONLY':
        return _empty(reason='offline_fixture_uses_no_production_industry')
    if path is not None and Path(path).resolve()!=DEFAULT_PATH.resolve() and Path(path).name!='industry-inputs.json':
        try:
            if json.loads(Path(path).read_text()).get('kind')==KIND:
                return inspect_ths_industries(manifest,path)
        except (ValueError,TypeError,AttributeError,OSError):pass
    from eastmoney_industry import inspect_industries as inspect_eastmoney
    return inspect_eastmoney(manifest,path)


def _cached(cache, spec):
    key = hashlib.sha256(json.dumps(spec,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    paths = sorted(p for p in (Path(cache)/'raw'/key).glob('response-*.json')
                   if re.fullmatch(r'response-\d+\.json',p.name))
    return paths[-1] if paths else None


def _auth_configured():
    # Stored-profile status does not describe an environment-provided credential.
    # Presence only permits the request; only its real response proves access.
    if os.environ.get('HITHINK_FINANCE_API_KEY'):return True
    result = subprocess.run(['hithink-finance','auth','status','--format','json','--no-color'],
        capture_output=True,text=True,timeout=20,env={**os.environ,'HITHINK_FINANCE_NO_UPDATE_CHECK':'1'})
    document = json.loads(result.stdout)
    return result.returncode==0 and document.get('ok') is True and document.get('data',{}).get('configured') is True


def build_industries(manifest, *, cache=None, output=None, execute=False):
    """Publish real cached coverage; optional bounded collection stops on provider errors."""
    _, digest = _universe(manifest);as_of=manifest['as_of']
    cache = Path(cache or ROOT/'data/screening-financials'/(as_of.replace('-','')+'-current'))
    can_fetch = execute;stop = None
    if execute:
        failures = [(path,spec,failure) for path,spec,failure in cached_terminal_attempts(cache,as_of)
                    if spec.get('provider')=='hithink']
        if failures:
            stop=failures[0][2];can_fetch=False
        elif not _auth_configured():
            stop=dict(reason='authentication_unconfigured',automatic_retry=False);can_fetch=False
    def capture(spec):
        nonlocal can_fetch,stop
        path = _cached(cache,spec)
        if path is None and can_fetch:
            try:path=request_file(cache,spec,execute=True)
            except CollectionStopped as exc:
                stop={key:exc.checkpoint.get(key) for key in ('reason','limit_kind','error_code','automatic_retry')}
                can_fetch=False;return None
        if path is None:return None
        rows, observed, proofs = _hithink_industry_literal(path,spec)
        return rows,dict(response_path=str(path.resolve()),observed_at=observed.isoformat(),evidence=proofs)
    actual = capture(hithink_industry_spec(as_of))
    if actual is None:raise ValueError('official_industry_catalogue_unavailable')
    catalogue, cat_record = actual;groups=[];errors=[]
    for row in catalogue:
        if not re.fullmatch(r'881\d{3}\.TI',row['thscode']):continue
        try:
            actual=capture(hithink_industry_spec(as_of,row['thscode']))
            if actual is not None:groups.append(dict(actual[1],index=row['thscode'],name=row['name']))
        except (ValueError,TypeError,KeyError,OSError,OverflowError) as exc:
            errors.append(dict(index=row['thscode'],reason=type(exc).__name__))
    document = dict(kind=KIND,as_of=as_of,catalogue_identity_sha256=digest,
                    catalogue=cat_record,groups=groups,collection_stop=stop,collection_errors=errors)
    destination=Path(output or DEFAULT_PATH);destination.parent.mkdir(parents=True,exist_ok=True);write(destination,document)
    result=inspect_industries(manifest,destination)
    return dict(status=result['status'],coverage=result['coverage'],collection_stop=stop,
                errors=errors+result['errors'],output=str(destination.resolve()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Publish verified THS industry membership; cached-only unless --execute')
    parser.add_argument('--manifest',type=Path,default=ROOT/'data/screening/verified-inputs.json')
    parser.add_argument('--output',type=Path,default=DEFAULT_PATH)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    print(json.dumps(build_industries(json.loads(args.manifest.read_text()),output=args.output,execute=args.execute),ensure_ascii=False))
