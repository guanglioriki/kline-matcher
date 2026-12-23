import argparse,copy,datetime,importlib.util,json,os,pathlib,sqlite3,sys,tempfile,unittest
from zoneinfo import ZoneInfo
from contextlib import closing
import duckdb
HERE=pathlib.Path(__file__).resolve().parent
ROOT=pathlib.Path(os.environ.get('KLINE_PROJECT_ROOT',pathlib.Path.cwd())).resolve()
sys.path.insert(0,str(ROOT))
PREP=os.environ.get('SCREENING_PREPARE',str(HERE/'prepare_screening_inputs.py'))
EXPORTER=os.environ.get('SCREENING_EXPORTER',str(HERE/'export_affine_qfq.py'))
VERIFIER=os.environ.get('SCREENING_VERIFIER',str(HERE/'screening_jobs.py'))
spec=importlib.util.spec_from_file_location('prepare',PREP);p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)

def check_local(runtime):
 base=runtime/'input';base.mkdir();out=runtime/'generation';out.mkdir();hist=base/'remote-history';hist.mkdir()
 asof='2026-10-19';utc=ZoneInfo('Asia/Shanghai');capture=datetime.datetime(2026,10,19,17,tzinfo=utc).timestamp()
 def save(path,data):
  path.write_text(json.dumps(data,ensure_ascii=False,indent=2));os.utime(path,(capture,capture))
 source=base/'market.duckdb';symbols=base/'symbols-current.json';sync=base/'sync.stdout.json'
 items=[dict(ticker=f'{i:06d}',thscode=f'{i:06d}.SZ',exchange='SZ',name='fixture'+str(i)) for i in (1,2,3)]
 save(symbols,dict(ok=True,meta=dict(source='remote',truncated=False,count=3),data=dict(item=items)))
 release='20261019/a_share_daily_k_1d_none_10y_20261019.parquet'
 sync_doc=dict(ok=True,command='data.sync',data=dict(decision='FULL',release_id=release,quality=dict(ok=True,issues=[])),meta=dict(truncated=False))
 save(sync,sync_doc)
 conn=duckdb.connect(str(source));conn.execute('CREATE TABLE raw_kline_daily(thscode VARCHAR,date DATE,open DOUBLE,high DOUBLE,low DOUBLE,close DOUBLE,volume DOUBLE)');conn.execute('CREATE TABLE raw_adjustment_events(thscode VARCHAR,ex_date DATE,dividend_per_share DOUBLE,per_share_bonus DOUBLE,rights_ratio DOUBLE,rights_price DOUBLE)');conn.execute('CREATE TABLE _meta(key VARCHAR,value VARCHAR)')
 conn.executemany('INSERT INTO _meta VALUES (?,?)',[('last_sync_mode','FULL'),('last_kline_release_id',release),('last_adjustment_release_id','20261019/actions')])
 days=[];d=datetime.date.fromisoformat(asof)
 while len(days)<80:
  if d.weekday()<5: days.append(d.isoformat())
  d-=datetime.timedelta(days=1)
 days.reverse()
 for code in ('000001.SZ','000002.SZ'):
  rows=[(code,day,10+i*.1,10.2+i*.1,9.9+i*.1,10.1+i*.1,1000.) for i,day in enumerate(days)]
  if code=='000002.SZ':
   for i in (0,35): rows[i]=(code,days[i],-1.,-.5,-2.,-1.5,1000.)
  conn.executemany('INSERT INTO raw_kline_daily VALUES (?,?,?,?,?,?,?)',rows)
 conn.executemany('INSERT INTO raw_adjustment_events VALUES (?,?,?,?,?,?)',[('000001.SZ',days[30],.1,0.,0.,0.),('000001.SZ',days[40],0.,.2,0.,0.),('000001.SZ',days[50],0.,0.,.1,3.)]);conn.close()
 exporter=p.load_module(EXPORTER,'exp');report=exporter.export(source,symbols,out/'affine-qfq.sqlite',asof)
 verifier=p.load_module(VERIFIER,'verify')
 ma=p.make_ma(out/'affine-qfq.sqlite',asof,report['output_sha256'],verifier.valid_history_windows);p.atomic_json(out/'ma-candidates.json',ma)
 cache=base/'financial-cache.json';save(cache,dict(kind='verified_screening_inputs_v1',as_of=asof,universe_sha256=p.sha(out/'ma-candidates.json'),financial_records={}))
 with closing(sqlite3.connect(out/'affine-qfq.sqlite')) as conn:
  values=conn.execute("SELECT date,open,high,low,close FROM bars WHERE symbol='000001' ORDER BY date").fetchall()
 rows=[dict(date_ms=int(datetime.datetime.combine(datetime.date.fromisoformat(day),datetime.time(),utc).timestamp()*1000),**{k+'_price':v for k,v in zip(('open','high','low','close'),value)}) for day,*value in values]
 def envelope(code,rows):return dict(ok=True,command='market.history',meta=dict(source='remote',truncated=False,count=len(rows)),data=dict(thscode=code,interval='1d',adjust='forward',item=rows))
 forward=hist/'000001.SZ.json';empty=hist/'000003.SZ.json';save(forward,envelope('000001.SZ',rows));save(empty,envelope('000003.SZ',[]))
 args=argparse.Namespace(source=str(source),symbols=str(symbols),as_of=asof,output_dir=str(out),finance_cache=str(cache),manifest=str(runtime/'published.json'),dataset_evidence=str(runtime/'absent.json'),sync_evidence=str(sync),remote_history_dir=str(hist),project_root=str(ROOT),exporter=EXPORTER,verifier=VERIFIER,execute=True,stage='all')
 checks={}
 r=p.run(args);assert r['manifest']=='published_atomically' and r['certification']=='current_literal_checks_passed';assert r['financial_coverage']['verified_clear']==0;assert r['dataset']['provider_no_history_stocks']==1
 checks['new_generation_automatic_literal_certification']=True
 inc_doc=dict(sync_doc,data=dict(sync_doc['data'],decision='INCREMENTAL'))
 save(sync,inc_doc)
 c=duckdb.connect(str(source));c.execute("UPDATE _meta SET value='INCREMENTAL' WHERE key='last_sync_mode'");c.close()
 # Source hash changed: create a separate generation, never relabel the old export.
 inc_out=runtime/'incremental-generation';inc_out.mkdir()
 inc_report=exporter.export(source,symbols,inc_out/'affine-qfq.sqlite',asof)
 inc_args=copy.copy(args);inc_args.sync_evidence=str(sync)
 ds=p.certify_local(inc_args,source,symbols,inc_out/'affine-qfq.sqlite',inc_out/'affine-qfq.report.json',inc_report)
 assert ds['status']=='root_provider_verified';checks['incremental_mode_matches_source_is_accepted']=True
 # A publication day may follow the last trading day; literal dates still bind prices.
 later_release=release.replace('20261019','20261020')
 save(sync,dict(inc_doc,data=dict(inc_doc['data'],release_id=later_release)))
 os.utime(sync,(capture+86400,capture+86400))
 c=duckdb.connect(str(source));c.execute("UPDATE _meta SET value=? WHERE key='last_kline_release_id'",[later_release]);c.execute("UPDATE _meta SET value='20261020/actions' WHERE key='last_adjustment_release_id'");c.close()
 assert p.certify_local(inc_args,source,symbols,inc_out/'affine-qfq.sqlite',inc_out/'affine-qfq.report.json',inc_report)['as_of']==asof
 checks['later_publication_keeps_actual_trading_date']=True
 os.utime(sync,(capture,capture))
 try:p.certify_local(inc_args,source,symbols,inc_out/'affine-qfq.sqlite',inc_out/'affine-qfq.report.json',inc_report)
 except ValueError:checks['future_publication_rejected']=True
 else:raise AssertionError('future publication accepted')
 c=duckdb.connect(str(source));c.execute("UPDATE _meta SET value=? WHERE key='last_kline_release_id'",[release]);c.execute("UPDATE _meta SET value='20261019/actions' WHERE key='last_adjustment_release_id'");c.close()
 save(sync,sync_doc)
 try:p.certify_local(inc_args,source,symbols,inc_out/'affine-qfq.sqlite',inc_out/'affine-qfq.report.json',inc_report)
 except ValueError:checks['wrong_sync_mode_rejected']=True
 else:raise AssertionError('wrong mode accepted')
 c=duckdb.connect(str(source));c.execute("UPDATE _meta SET value='FULL' WHERE key='last_sync_mode'");c.close()
 # The test altered/restored DuckDB bytes, so continue old tests with a fresh literal export.
 # Keep the original file/reports immutable: later assertions use the freshly bound generation.
 next_out=runtime/'restored-generation';next_out.mkdir()
 report=exporter.export(source,symbols,next_out/'affine-qfq.sqlite',asof)
 ma=p.make_ma(next_out/'affine-qfq.sqlite',asof,report['output_sha256'],verifier.valid_history_windows);p.atomic_json(next_out/'ma-candidates.json',ma)
 save(cache,dict(kind='verified_screening_inputs_v1',as_of=asof,universe_sha256=p.sha(next_out/'ma-candidates.json'),financial_records={}))
 out=next_out;args.output_dir=str(out);r=p.run(args)

 assert report['nonpositive_adjusted_rows']==2 and ma['counts']['fresh_eligible60']==1
 checks['signed_rows_retained_nonpositive_recent_window_excluded']=True
 old=p.sha(args.manifest)
 def reject(name,mutate,restore):
  old=p.sha(args.manifest)
  mutate()
  try:p.run(args)
  except (ValueError,OSError,KeyError):checks[name]=True
  else:raise AssertionError(name+' accepted')
  finally:restore()
  assert p.sha(args.manifest)==old
 reject('remote_price_change_blocks_keeps_manifest',lambda:save(forward,envelope('000001.SZ',[dict(r,open_price=r['open_price']+.01) for r in rows])),lambda:save(forward,envelope('000001.SZ',rows)))
 reject('missing_cash_bonus_rights_representative_blocks',lambda:save(forward,envelope('000001.SZ',rows[60:])),lambda:save(forward,envelope('000001.SZ',rows)))
 reject('stale_sample_end_blocks',lambda:save(forward,envelope('000001.SZ',rows[:-1])),lambda:save(forward,envelope('000001.SZ',rows)))
 reject('missing_empty_history_blocks',lambda:empty.rename(hist/'empty.hidden'),lambda:(hist/'empty.hidden').rename(empty))
 reject('stale_empty_capture_blocks',lambda:os.utime(empty,(capture-86400,capture-86400)),lambda:os.utime(empty,(capture,capture)))
 reject('failed_sync_blocks',lambda:save(sync,dict(sync_doc,ok=False)),lambda:save(sync,sync_doc))
 cache_doc=json.loads(cache.read_text())
 def optional(name,mutate,restore,status):
  mutate()
  try:
   value=p.run(args);published=json.loads(pathlib.Path(args.manifest).read_text())
   assert value['manifest']=='published_atomically' and value['financial_cache_status']==status
   assert published['financial_records']=={} and published['financial_collection']['status']==status
   assert value['financial_coverage']['verified_clear']==0 and value['financial_coverage']['unknown']==3
   checks[name]=True
  finally:restore()
  p.run(args)
 stale_rows={'000001':{'stale_record_must_not_survive':True}}
 optional('stale_finance_is_ignored_not_a_publish_gate',lambda:save(cache,dict(cache_doc,as_of='2026-10-16',financial_records=stale_rows)),lambda:save(cache,cache_doc),'stale')
 optional('foreign_ma_cache_is_ignored_not_relabelled_current',lambda:save(cache,dict(cache_doc,universe_sha256='0'*64,financial_records=stale_rows)),lambda:save(cache,cache_doc),'stale')
 optional('missing_finance_publishes_verified_prices',lambda:cache.rename(base/'finance.hidden'),lambda:(base/'finance.hidden').rename(cache),'missing')
 optional('invalid_finance_is_not_a_publish_gate',lambda:cache.write_text('invalid JSON'),lambda:save(cache,cache_doc),'invalid')
 cache.rename(base/'finance.hidden')
 try:reject('priceproof_still_blocks_when_finance_missing',lambda:save(forward,envelope('000001.SZ',[dict(r,open_price=r['open_price']+.01) for r in rows])),lambda:save(forward,envelope('000001.SZ',rows)))
 finally:(base/'finance.hidden').rename(cache)
 args.dataset_evidence=args.manifest;before={x:(x.stat().st_size,x.stat().st_mtime_ns) for x in [source,symbols,cache,out/'affine-qfq.sqlite',out/'ma-candidates.json',pathlib.Path(args.manifest)]};args.execute=False
 r=p.run(args);assert r['manifest']=='verified_would_publish';assert before=={x:(x.stat().st_size,x.stat().st_mtime_ns) for x in before};checks['plan_reuse_has_no_input_or_output_writes']=True
 relocated=out.rename(runtime/'moved-generation')
 out.symlink_to(relocated,target_is_directory=True)
 assert p.run(args)['manifest']=='verified_would_publish'
 # Prove execute can create a new local export, rather than needing a pre-certified DB.
 args.output_dir=str(runtime/'new-generation');args.manifest=str(runtime/'new-published.json');args.dataset_evidence=str(runtime/'absent.json');args.execute=True
 r=p.run(args);assert r['export']=='created' and r['ma']=='created' and r['manifest']=='published_atomically';checks['execute_exports_and_builds_ma_then_certifies_without_template']=True
 assert not pathlib.Path(str(source)+'-wal').exists();checks['source_read_only']=True
 saved_manifest=args.manifest;args.manifest=str(source)
 try: p.run(args)
 except ValueError: checks['input_manifest_collision_rejected']=True
 else: raise AssertionError('source overwrite')
 args.manifest=saved_manifest
 args.stage='ma';args.finance_cache=str(base/'missing-finance.json');args.execute=False
 rma=p.run(args);assert rma['manifest']=='not_requested';checks['ma_stage_independent_of_network_financial_cache']=True
 args.finance_cache=str(cache);args.stage='all'
 # A signed historical bar remains in export; only actual nonpositive 60-bar windows fail eligibility.
 with closing(sqlite3.connect(pathlib.Path(args.output_dir)/'affine-qfq.sqlite')) as c:
  assert c.execute('SELECT COUNT(*) FROM bars').fetchone()[0]==160
 checks['no_missing_or_synthetic_price_rows']=True
 return checks

class PrepareScreeningInputsTests(unittest.TestCase):
 def test_literal_generation_and_local_faults(self):
  with tempfile.TemporaryDirectory(prefix='prepare-screening-test-') as temp:
   checks=check_local(pathlib.Path(temp))
   self.assertEqual(len(checks),23)
   self.assertTrue(all(checks.values()))

if __name__=='__main__':unittest.main()
