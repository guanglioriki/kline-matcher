#!/usr/bin/env python3
"""Daily orchestration only; plan is read-only, execute delegates all calculations."""
import argparse
import copy
from contextlib import closing
from datetime import date, datetime, time, timedelta
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import uuid
from zoneinfo import ZoneInfo
sys.dont_write_bytecode = True


class Stopped(RuntimeError): pass


def market_date(path):
    with closing(sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro',uri=True)) as conn:
        value=conn.execute("SELECT value FROM meta WHERE key='as_of'").fetchone()[0]
    date.fromisoformat(value)
    return value


def _select_ths_source(path, asof, collector, prep):
    """A failed collection cannot re-publish another provider as selected THS."""
    try:document=prep.read_json(path)
    except (OSError,ValueError):return dict(status='no_readable_cache',kept=0,cleared=0)
    records=document.get('financial_records') if isinstance(document,dict) else None
    if not isinstance(document,dict) or document.get('as_of')!=asof or not isinstance(records,dict):
        return dict(status='cache_not_current',kept=0,cleared=0)
    kept=cleared=0;validate=getattr(collector,'current_industry',None)
    for row in records.values():
        if not isinstance(row,dict) or row.get('technology_main_business') is None:continue
        fact=row['technology_main_business'];valid=False
        if isinstance(fact,dict) and fact.get('classification_source')=='hithink_ths_industry_membership' and callable(validate):
            try:
                snapshot=fact.get('screening_price_as_of') or fact.get('verified_as_of') or asof
                valid=(isinstance(snapshot,str) and date.fromisoformat(snapshot)<=date.fromisoformat(asof)
                       and validate(row,row.get('thscode'),snapshot) is True)
            except (ValueError,TypeError,KeyError,IndexError,AttributeError,OSError,OverflowError):pass
        if valid:kept+=1;continue
        source=fact.get('classification_source','unrecognized') if isinstance(fact,dict) else 'unrecognized'
        archive=row.setdefault('industry_source_facts',{})
        if isinstance(source,str) and isinstance(archive,dict) and (source not in archive or archive[source]==fact):
            archive[source]=fact
        else:
            row.setdefault('unselected_industry_facts',[]).append(fact)
        row['technology_main_business']=None;cleared+=1
    if cleared:prep.atomic_json(path,document)
    return dict(status='selected_ths_only',kept=kept,cleared=cleared)


def _cleanup_references(manifest, prep):
    manifest=Path(manifest).resolve();referenced=set()
    def protect(value):
        if isinstance(value,dict):
            for item in value.values():protect(item)
        elif isinstance(value,list):
            for item in value:protect(item)
        elif isinstance(value,str):referenced.update(Path(value).parts)
    try:
        document=prep.read_json(manifest)
        if not isinstance(document,dict):return None
        protect(document)
        for path in (manifest.parent/'jobs').glob('*/job.json'):
            job=prep.read_json(path)
            if not isinstance(job,dict):return None
            if job.get('status') in {'queued','running'}:
                protect(job)
                inputs=path.parent/'inputs.json'
                if not inputs.is_file():return None
                document=prep.read_json(inputs)
                if not isinstance(document,dict):return None
                protect(document)
    except (OSError,ValueError,TypeError):return None
    return referenced


def _cleanup_old_generations(source_root, keep, protected):
    if protected is None:return []
    trash=shutil.which('trash')
    if not trash:return []
    root=Path(source_root).resolve();keep=Path(keep).resolve();removed=[]
    if keep.parent!=root:return []
    try:current=datetime.strptime(keep.name[:8],'%Y%m%d').date()
    except ValueError:return []
    for path in root.glob('????????-hithink'):
        if path.is_symlink() or not path.is_dir() or path.name in protected:continue
        try:old=datetime.strptime(path.name[:8],'%Y%m%d').date()
        except ValueError:continue
        if old<current and path.resolve()!=keep:
            subprocess.run([trash,str(path)],check=True)
            if path.exists():raise ValueError('old_generation_still_exists_after_trash')
            removed.append(str(path))
    return removed


def _cleanup_old_raw_backups(market_db, asof, protected):
    if protected is None:return []
    trash=shutil.which('trash')
    if not trash:return []
    market_db=Path(market_db).resolve();current=date.fromisoformat(asof);removed=[]
    for path in market_db.parent.glob('market.before-*-????????.sqlite'):
        match=re.fullmatch(r'market\.before-.+-(\d{8})\.sqlite',path.name)
        if not match or path.is_symlink() or not path.is_file():continue
        try:old=datetime.strptime(match[1],'%Y%m%d').date()
        except ValueError:continue
        if old>=current or path.resolve()==market_db or path.name in protected:continue
        subprocess.run([trash,str(path)],check=True)
        if path.exists():raise ValueError('old_raw_backup_still_exists_after_trash')
        removed.append(str(path))
    return removed


def _cleanup_stale_job_snapshots(jobs_root, asof, prep):
    trash=shutil.which('trash')
    if not trash:return []
    removed=[];current=date.fromisoformat(asof)
    for job_path in Path(jobs_root).glob('*/job.json'):
        try:job=prep.read_json(job_path);job_asof=date.fromisoformat(job['as_of'])
        except (OSError,ValueError,KeyError,TypeError):continue
        if job_asof>=current or job.get('status') in {'queued','running'}:continue
        targets=job_path.parent/'targets'
        if not targets.is_dir():continue
        subprocess.run([trash,str(targets)],check=True)
        for result in job.get('results',[]):
            if isinstance(result,dict):
                result['detail_available']=False
                result.pop('detail_url',None)
        prep.atomic_json(job_path,job)
        removed.append(str(targets))
    return removed


def _carry_forward_ths_source(previous, path, asof, ma_path, collector, prep):
    """Carry the last verified THS snapshot when today's provider is unavailable."""
    try:old=previous if isinstance(previous,dict) else {}
    except (TypeError,ValueError):old={}
    old_records=old.get('financial_records') if isinstance(old,dict) else None
    if not isinstance(old_records,dict):return dict(status='no_previous_manifest',carried=0)
    try:current=prep.read_json(path) if Path(path).exists() else {}
    except (OSError,ValueError):current={}
    if not isinstance(current,dict):current={}
    records=current.get('financial_records') if isinstance(current.get('financial_records'),dict) else {}
    carried=0
    for symbol,source in old_records.items():
        if not isinstance(source,dict):continue
        fact=source.get('technology_main_business')
        snapshot=fact.get('screening_price_as_of') if isinstance(fact,dict) else None
        if (not isinstance(fact,dict) or fact.get('classification_source')!='hithink_ths_industry_membership'
                or not isinstance(snapshot,str)):
            continue
        try:valid=date.fromisoformat(snapshot)<=date.fromisoformat(asof) and collector.current_industry(source,source.get('thscode'),snapshot) is True
        except (ValueError,TypeError,KeyError,IndexError,AttributeError,OSError,OverflowError):valid=False
        if not valid:continue
        records[symbol]=dict(symbol=source.get('symbol',symbol),thscode=source.get('thscode'),
                             technology_main_business=copy.deepcopy(fact),
                             industry_source_facts=copy.deepcopy(source.get('industry_source_facts',{})))
        carried+=1
    current.update(kind='verified_screening_inputs_v1',as_of=asof,
                   universe_sha256=prep.sha(ma_path),financial_records=records)
    prep.atomic_json(path,current)
    return dict(status='carried_forward_latest_verified_ths',carried=carried,source_as_of=old.get('as_of'))


def run(a):
    root=Path(a.project_root).resolve(); manifest=Path(a.manifest).resolve()
    industry_source=getattr(a,'industry_source','hithink-ths')
    if industry_source not in ('hithink-ths','eastmoney-f127'):raise ValueError('unsupported_industry_source')
    current=market_date(a.market_db)
    if not a.execute:
        return dict(status='plan',as_of=current,network_requests=0,industry_source=industry_source,steps=['update_daily','copy_isolated_source_if_new_day','official_sync_and_literal_capture','prepare_ma','optional_financial_collector',
            *(['ths_industry_all_ma'] if industry_source=='hithink-ths' else ['independent_industry_all_ma','public_primary_industry_fallback']),'verify_and_publish_price_dataset'])
    sys.path.insert(0,str(root))
    import importlib.util
    def module(path,name):
        spec=importlib.util.spec_from_file_location(name,path); value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
    prep=module(a.prepare,'daily_prepare'); collector=module(a.collector,'daily_collector'); verifier=module(a.verifier,'daily_verifier')
    audit=Path(a.source_root).resolve()/'.daily-runs'/uuid.uuid4().hex; audit.mkdir(parents=True);a.audit_path=str(audit)
    stopped=[]
    def call(tag,cmd,network=False,response=None):
        if network and stopped: raise Stopped(stopped[-1])
        target=Path(response) if response else audit/(tag+'.stdout.json')
        if response and Path(str(target)+'.failed.json').exists(): stopped.append('cached_'+tag);raise Stopped(stopped[-1])
        if response and target.exists():
            doc=prep.read_json(target)
            if doc.get('ok') is not True or doc.get('meta',{}).get('truncated') is True or collector.terminal_failure(doc): stopped.append('cached_'+tag);raise Stopped(stopped[-1])
            return
        prep.atomic_json(audit/(tag+'.request.json'),dict(argv=cmd,network=network,response_path=str(target)))
        out,err=target if response and '--output' not in cmd else audit/(tag+'.stdout.json'),audit/(tag+'.stderr.log')
        with out.open('wb') as stdout,err.open('wb') as stderr:
            process=subprocess.Popen(cmd,stdout=stdout,stderr=stderr,cwd=root,start_new_session=True,env={**os.environ,'HITHINK_FINANCE_NO_UPDATE_CHECK':'1'})
            try: code=process.wait(timeout=a.timeout)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGTERM)
                try: process.wait(timeout=5)
                except subprocess.TimeoutExpired: os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=5)
                code=124
        docs=[]
        for path in (target,out,err):
            if path.exists():
                try: docs.append(prep.read_json(path));continue
                except ValueError: pass
            for line in path.read_text(errors='replace').splitlines() if path.exists() else []:
                try: docs.append(json.loads(line))
                except ValueError: pass
        failed=code or any(collector.terminal_failure(doc) for doc in docs if isinstance(doc,dict))
        if failed:
            if network or tag=='auth': stopped.append(tag)
            if response: prep.atomic_json(str(target)+'.failed.json',dict(status='failed_no_auto_retry',stdout_path=str(out),stderr_path=str(err)))
            raise Stopped(tag)
    try: call('update',[a.python,str(root/'update_daily.py'),'--db',a.market_db,'--timeout','60','--report',str(audit/'update-raw.json')],True)
    except Stopped: pass
    asof=market_date(a.market_db); old=prep.read_json(manifest) if manifest.exists() else {}
    same=old.get('as_of')==asof
    generation=Path(old['dataset']['db_path']).parent if same else Path(a.source_root).resolve()/(asof.replace('-','')+'-hithink')
    source=generation/'market.duckdb'; symbols=generation/'symbols-current.json'; history=generation/'remote-history'
    cache=Path(a.finance_root).resolve()/(asof.replace('-','')+'-current'); staged=audit/'prepared-inputs.json'
    common=[a.python,a.collector,'--universe',str(generation/'ma-candidates.json'),'--cache-dir',str(cache),'--as-of',asof,'--minimum-report',a.minimum_report]
    pa=argparse.Namespace(source=str(source),symbols=str(symbols),as_of=asof,output_dir=str(generation),finance_cache=str(cache/'financial-cache.json'),manifest=str(staged),dataset_evidence=str(manifest),sync_evidence=None,remote_history_dir=None,project_root=str(root),exporter=a.exporter,verifier=a.verifier,execute=True,stage='ma')
    ma_result=None;industry_fallback=None
    try:
        if not same:
            if stopped: raise Stopped('market_update_failed')
            previous=Path(a.previous_source).resolve() if a.previous_source else Path(old['dataset']['db_path']).parent/'market.duckdb'
            verifier.inspect_inputs(manifest,old['as_of'])
            generation.mkdir(parents=True,exist_ok=True)
            if not source.exists():
                if Path(str(previous)+'.wal').exists(): raise ValueError('previous_source_has_wal')
                shutil.copy2(previous,source)
                if prep.sha(previous)!=prep.sha(source): raise ValueError('source_copy_hash_mismatch')
            call('auth',[a.hithink,'auth','status','--format','json','--no-color'])
            call('sync',[a.hithink,'--db',str(source),'data','sync','--format','json','--no-color'],True,generation/'sync.stdout.json')
            call('symbols',[a.hithink,'symbol','list','--exchange','SH,SZ,BJ','--asset-type','a-share','--limit','10000','--source','remote','--format','json','--no-color','--output',str(symbols)],True,symbols)
            import duckdb
            with duckdb.connect(str(source),read_only=True) as con: present={r[0] for r in con.execute('SELECT DISTINCT thscode FROM raw_kline_daily').fetchall()}
            codes=[r['thscode'] for r in prep.read_json(symbols)['data']['item'] if r['thscode'] not in present]
            codes=list(dict.fromkeys(['600036.SH','002913.SZ','688981.SH','301608.SZ','688110.SH','300176.SZ']+codes))
            start=datetime.combine(date.fromisoformat(asof),time(),ZoneInfo('Asia/Shanghai'))-timedelta(days=3651)
            end=datetime.combine(date.fromisoformat(asof)+timedelta(days=1),time(),ZoneInfo('Asia/Shanghai'))-timedelta(milliseconds=1)
            history.mkdir(exist_ok=True)
            for code in codes:
                path=history/(code+'.json')
                call('history-'+code,[a.hithink,'market','history','--thscode',code,'--start-ms',str(int(start.timestamp()*1000)),'--end-ms',str(int(end.timestamp()*1000)),'--adjust','forward','--source','remote','--format','json','--no-color','--output',str(path)],True,path)
        ma_result=prep.run(pa)
        if collector.cached_terminal(cache,asof): stopped.append('cached_financial_terminal')
        if not stopped and getattr(a,'collect_financials',False):
            call('financial',common+['--execute'],True)
    except Stopped: pass
    if getattr(a,'collect_financials',False) and (cache/'financial-cache.json').exists():
        try: call('reparse',common+['--reparse-only'])
        except Stopped: pass  # Optional facts cannot veto a verified price generation.
    if industry_source=='eastmoney-f127' and not stopped:
        try: call('industry',common+['--execute','--include-industry','--industry-all-ma'],True)
        except Stopped: pass
    # An MX stop applies to MX only. The independent public industry source
    # remains bounded and cannot veto a verified price generation.
    if ma_result is not None and industry_source=='hithink-ths':
        # MX/optional-finance stops do not change the selected provider. Actual
        # Hithink stops are checked again by the shared collector before calls.
        if all(tag in ('financial','reparse','cached_financial_terminal') for tag in stopped):
            prep.atomic_json(audit/'ths-industry.request.json',dict(provider='hithink',industry_source=industry_source,
                universe=str(generation/'ma-candidates.json'),universe_sha256=prep.sha(generation/'ma-candidates.json'),as_of=asof))
            try:
                industry_fallback=collector.collect_ths_industry(cache,generation/'ma-candidates.json',asof,execute=True)
            except Exception as exc:
                industry_fallback=dict(status='unavailable',provider='hithink_ths_industry_membership',error_type=type(exc).__name__)
                stopped.append('industry_ths')
        else:
            industry_fallback=dict(status='not_started',provider='hithink_ths_industry_membership',reason='prior_price_or_hithink_failure')
        prep.atomic_json(audit/'ths-industry-collection.json',industry_fallback)
    if ma_result is not None and industry_source=='eastmoney-f127' and hasattr(collector,'collect_fallback_industry'):
        try:
            industry_fallback=collector.collect_fallback_industry(cache,generation/'ma-candidates.json',asof)
        except Exception as exc:
            industry_fallback=dict(status='unavailable',error_type=type(exc).__name__)
        prep.atomic_json(audit/'primary-industry-fallback.json',industry_fallback)
    if industry_source=='hithink-ths':
        provider_attempt=industry_fallback
        if not industry_fallback or industry_fallback.get('status') in {'unavailable','not_started'}:
            carried=_carry_forward_ths_source(old,cache/'financial-cache.json',asof,
                generation/'ma-candidates.json',collector,prep)
            industry_fallback=dict(provider_attempt or {})
            industry_fallback['carry_forward']=carried
        selected=_select_ths_source(cache/'financial-cache.json',asof,collector,prep)
        prep.atomic_json(audit/'ths-industry-source-selection.json',selected)
    pa.stage='manifest'; prepared_result=prep.run(pa)
    _,dataset,risk,coverage=verifier.inspect_inputs(staged,asof)
    candidates=prep.read_json(generation/'ma-candidates.json')['candidates']
    clear=sum(risk[row['symbol']][0]=='clear' for row in candidates)
    if market_date(a.market_db)!=asof: raise ValueError('market_asof_changed_during_run')
    prep.atomic_json(manifest,prep.read_json(staged))
    published=verifier.inspect_inputs(manifest,asof)
    if prep.read_json(manifest)!=prep.read_json(staged): raise ValueError('published_manifest_changed')
    prep.atomic_json(audit/'verified-readback.json',dict(status='verified',as_of=asof,dataset=published[1],coverage=published[3]))
    protected=_cleanup_references(manifest,prep)
    removed_generations=_cleanup_old_generations(a.source_root,generation,protected)
    removed_job_snapshots=_cleanup_stale_job_snapshots(Path(a.manifest).resolve().parent/'jobs',asof,prep)
    removed_raw_backups=_cleanup_old_raw_backups(a.market_db,asof,protected)
    post_cleanup=verifier.inspect_inputs(manifest,asof)
    prep.atomic_json(audit/'cleanup-readback.json',dict(status='verified',as_of=asof,dataset=post_cleanup[1],reference_check='verified' if protected is not None else 'unavailable_old_generations_and_raw_backups_preserved',removed_generations=removed_generations,removed_job_snapshots=removed_job_snapshots,removed_raw_backups=removed_raw_backups))
    return dict(status='ready_partial' if stopped else 'ready',as_of=asof,financial_clear_ma_targets=clear,financial_coverage=coverage,dataset=dataset,audit=str(audit),network_stopped=stopped,industry_source=industry_source,industry_fallback=industry_fallback,financial_collection_requested=getattr(a,'collect_financials',False),financial_cache_status=prepared_result.get('financial_cache_status'),removed_old_generations=removed_generations,removed_old_job_snapshots=removed_job_snapshots,removed_old_raw_backups=removed_raw_backups)


def main():
    p=argparse.ArgumentParser(description=__doc__); here=Path(__file__).resolve().parent; root=Path.cwd()
    for name,default in [('project-root',root),('market-db',root/'data/market.sqlite'),('source-root',root/'data/screening-source'),('finance-root',root/'data/screening-financials'),('manifest',root/'data/screening/verified-inputs.json'),('prepare',here/'prepare_screening_inputs.py'),('collector',here/'financial_collector.py'),('exporter',here/'export_affine_qfq.py'),('verifier',here/'screening_jobs.py'),('python',sys.executable),('hithink','hithink-finance'),('minimum-report','2026-06-30')]: p.add_argument('--'+name,default=str(default))
    p.add_argument('--previous-source');p.add_argument('--timeout',type=int,default=7200)
    p.add_argument('--collect-financials',action='store_true',help='Optionally enrich financial evidence; never required to publish verified prices')
    p.add_argument('--industry-source',choices=('hithink-ths','eastmoney-f127'),default='hithink-ths',help='Project industry choice persists as THS default; f127 requires an explicit override, never an automatic fallback')
    mode=p.add_mutually_exclusive_group();mode.add_argument('--execute',action='store_true');mode.add_argument('--plan',action='store_true')
    a=p.parse_args()
    try:
        if a.execute:
            Path(a.source_root).mkdir(parents=True,exist_ok=True)
            with (Path(a.source_root)/'.daily-screening.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB); result=run(a)
        else: result=run(a)
    except Exception as exc: result=dict(status='blocked',reason=str(exc),error_type=type(exc).__name__,audit=getattr(a,'audit_path',None))
    print(json.dumps(result,ensure_ascii=False));return 2 if result['status']=='blocked' else 0


if __name__=='__main__': raise SystemExit(main())
