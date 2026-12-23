import argparse,hashlib,importlib.util,json,pathlib,shutil,sqlite3,subprocess,tempfile,sys,os,unittest
from contextlib import closing
import duckdb
from unittest.mock import patch
H=pathlib.Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('daily',os.environ.get('SCREENING_DAILY',str(H/'daily_screening_update.py')));daily=importlib.util.module_from_spec(s);s.loader.exec_module(daily)
def fixture(quota=False,clear=True):
 b=pathlib.Path(tempfile.mkdtemp(prefix='daily-screening-test-'));root=b/'root';root.mkdir();src=b/'sources';src.mkdir();previous=src/'20261016-hithink';previous.mkdir();cache=b/'finance';cache.mkdir()
 c=duckdb.connect(str(previous/'market.duckdb'));c.execute('CREATE TABLE raw_kline_daily(thscode VARCHAR)');c.execute("INSERT INTO raw_kline_daily VALUES ('000001.SZ')");c.close()
 market=b/'market.sqlite';c=sqlite3.connect(market);c.execute('CREATE TABLE meta(key TEXT,value TEXT)');c.execute("INSERT INTO meta VALUES ('as_of','2026-10-16')");c.commit();c.close()
 manifest=b/'manifest.json';manifest.write_text(json.dumps(dict(as_of='2026-10-16',dataset=dict(db_path=str(previous/'affine.sqlite')))))
 (root/'control.json').write_text(json.dumps(dict(quota=quota,clear=clear)))
 (root/'update_daily.py').write_text("import sqlite3,argparse,json,os\nassert os.environ.get('HITHINK_FINANCE_NO_UPDATE_CHECK')=='1'\np=argparse.ArgumentParser();p.add_argument('--db');p.add_argument('--report');p.add_argument('--timeout');a=p.parse_args();c=sqlite3.connect(a.db);c.execute(\"UPDATE meta SET value='2026-10-19' WHERE key='as_of'\");c.commit();c.close();print(json.dumps({'ok':True}))\n")
 prep=root/'prepare.py';prep.write_text("""import json,hashlib
from pathlib import Path
def read_json(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic_json(p,d):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(d))
def run(a):
 ma=Path(a.output_dir)/'ma-candidates.json'
 if not ma.exists():atomic_json(ma,dict(candidates=[dict(symbol='000001')]))
 if a.stage=='manifest':
  if read_json(Path(a.project_root)/'control.json').get('bad_price_proof'):raise ValueError('bad_price_proof')
  facts=read_json(a.finance_cache).get('financial_records',{}) if Path(a.finance_cache).exists() else {}
  atomic_json(a.manifest,dict(as_of=a.as_of,dataset=dict(db_path=str(Path(a.output_dir)/'affine.sqlite')),financial_records=facts))
 return {'stub':'orchestration_only'}
""")
 verifier=root/'verifier.py';verifier.write_text("""import json
from pathlib import Path
def inspect_inputs(path,asof):
 m=json.loads(Path(path).read_text());clear=json.loads((Path(__file__).parent/'control.json').read_text())['clear'] and bool(m.get('financial_records',{}).get('000001',{}).get('financial_fact'))
 return m,m['dataset'],{'000001':('clear' if clear else 'unknown',None)},{'verified_clear':int(clear),'unknown':int(not clear)}
""")
 collector=root/'collector.py';collector.write_text("""import json,argparse
from pathlib import Path
def terminal_failure(d):return {'code':112} if d.get('code')=='FUYAO_112' else None
def cached_terminal(cache,asof):return 'quota' if (Path(cache)/'collection-stop.json').exists() else None
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--universe');p.add_argument('--cache-dir');p.add_argument('--as-of');p.add_argument('--minimum-report');p.add_argument('--execute',action='store_true');p.add_argument('--include-industry',action='store_true');p.add_argument('--reparse-only',action='store_true');p.add_argument('--industry-all-ma',action='store_true');a=p.parse_args()
 b=Path(a.cache_dir);b.mkdir(parents=True,exist_ok=True)
 phase_path=Path(__file__).parent/'phases.json';phases=json.loads(phase_path.read_text()) if phase_path.exists() else [];phases.append('industry' if a.include_industry else 'reparse' if a.reparse_only else 'financial');phase_path.write_text(json.dumps(phases))
 q=json.loads((Path(__file__).parent/'control.json').read_text())['quota']
 if q and a.execute:
  (b/'collection-stop.json').write_text('{}');print(json.dumps({'code':'FUYAO_112'}));raise SystemExit(1)
 data=json.loads((b/'financial-cache.json').read_text()) if (b/'financial-cache.json').exists() else {'financial_records':{}}
 if a.include_industry:data['financial_records'].setdefault('000001',{})['technology_main_business']={'eligible':True,'test_only':True}
 elif a.reparse_only:
  for row in data['financial_records'].values():row.pop('technology_main_business',None)
 elif a.execute:data['financial_records'].setdefault('000001',{})['financial_fact']=True
 (b/'financial-cache.json').write_text(json.dumps(data))
 print(json.dumps({'ok':True}))
""")
 cli=root/'fake-hithink';cli.write_text("#!"+sys.executable+"\n"+"""import json,sys
from pathlib import Path
a=sys.argv[1:];doc={'ok':True,'meta':{'truncated':False}}
if 'symbol' in a:doc['data']={'item':[{'thscode':'000001.SZ'},{'thscode':'000003.SZ'}]}
if '--output' in a:Path(a[a.index('--output')+1]).write_text(json.dumps(doc))
print(json.dumps(doc))
""");cli.chmod(0o700)
 a=argparse.Namespace(project_root=str(root),market_db=str(market),source_root=str(src),finance_root=str(cache),manifest=str(manifest),prepare=str(prep),collector=str(collector),verifier=str(verifier),exporter=str(root/'unused-exporter.py'),python=sys.executable,hithink=str(cli),minimum_report='2026-06-30',previous_source=None,timeout=10,execute=False,collect_financials=False,industry_source='eastmoney-f127')
 return b,a,previous
class DailyScreeningUpdateTests(unittest.TestCase):
 def setUp(self):
  self.trash_patch=patch.object(daily.shutil,'which',return_value=None);self.trash_patch.start();self.addCleanup(self.trash_patch.stop)

 def test_published_verification_precedes_cleanup(self):
  b,a,previous=fixture();self.addCleanup(shutil.rmtree,b);a.execute=True
  backup=b/'market.before-publish-20261014.sqlite';backup.write_bytes(b'old backup')
  with pathlib.Path(a.verifier).open('a') as f:
   f.write("\noriginal=inspect_inputs\ndef inspect_inputs(path,asof):\n if Path(path).name=='manifest.json' and asof=='2026-10-19':raise ValueError('published_readback_failed')\n return original(path,asof)\n")
  with patch.object(daily,'_cleanup_old_generations') as cleanup,patch.object(daily,'_cleanup_old_raw_backups') as raw_cleanup:
   with self.assertRaisesRegex(ValueError,'published_readback_failed'):daily.run(a)
   cleanup.assert_not_called();raw_cleanup.assert_not_called()
  self.assertTrue(previous.exists());self.assertEqual(backup.read_bytes(),b'old backup')

 def test_ths_default_new_ma_source_no_silent_f127_and_provider_failure(self):
  for quota,fail in ((False,False),(True,False),(False,True)):
   with self.subTest(mx_stop=quota,ths_fail=fail):
    b,a,prev=fixture(quota=quota);self.addCleanup(shutil.rmtree,b)
    del a.industry_source  # Existing 16:30 invocation has no source argument.
    plan=daily.run(a);self.assertEqual(plan['industry_source'],'hithink-ths')
    self.assertIn('ths_industry_all_ma',plan['steps']);self.assertNotIn('public_primary_industry_fallback',plan['steps'])
    with pathlib.Path(a.collector).open('a') as handle:
     handle.write('''\ndef collect_fallback_industry(*args,**kwargs):raise AssertionError('silent f127 fallback')
def collect_ths_industry(cache,universe,asof,*,execute=False):
 assert execute is True and asof=='2026-10-19'
 assert Path(universe).parent.name=='20261019-hithink' and Path(universe).name=='ma-candidates.json'
 assert json.loads(Path(universe).read_text())['candidates']==[{'symbol':'000001'}]
 phases=Path(__file__).parent/'phases.json';phases.write_text(json.dumps(['ths']))
 if json.loads((Path(__file__).parent/'control.json').read_text()).get('ths_fail'):raise RuntimeError('provider_authentication')
 output=Path(cache)/'financial-cache.json';output.parent.mkdir(parents=True,exist_ok=True)
 output.write_text(json.dumps({'as_of':asof,'financial_records':{'000001':{'symbol':'000001','thscode':'000001.SZ','technology_main_business':{'eligible':True,'classification_source':'hithink_ths_industry_membership','test_only':True}}}}))
 return {'provider':'hithink_ths_industry_membership','verified_eligible':1,'unknown':0}
def current_industry(row,code,asof):return row.get('thscode')==code and row.get('technology_main_business',{}).get('classification_source')=='hithink_ths_industry_membership'
''')
    control=pathlib.Path(a.project_root)/'control.json';doc=json.loads(control.read_text());doc['ths_fail']=fail;control.write_text(json.dumps(doc))
    if quota:
     cached=pathlib.Path(a.finance_root)/'20261019-current';cached.mkdir();(cached/'collection-stop.json').write_text('{}')
    a.execute=True;result=daily.run(a)
    self.assertEqual(result['industry_source'],'hithink-ths')
    self.assertFalse(result['financial_collection_requested'])
    self.assertEqual(json.loads((pathlib.Path(a.project_root)/'phases.json').read_text()),['ths'])
    commands=[json.loads(p.read_text())['argv'] for p in pathlib.Path(result['audit']).glob('*.request.json') if 'argv' in json.loads(p.read_text())]
    self.assertFalse(any('--include-industry' in cmd or '--execute' in cmd for cmd in commands))
    self.assertEqual(json.loads(pathlib.Path(a.manifest).read_text())['as_of'],'2026-10-19')
    if fail:
     self.assertEqual(result['status'],'ready_partial');self.assertEqual(result['network_stopped'],['industry_ths'])
     self.assertEqual(result['industry_fallback']['status'],'unavailable')
    else:
     self.assertEqual(result['industry_fallback']['verified_eligible'],1)
     published=json.loads(pathlib.Path(a.manifest).read_text())['financial_records']['000001']
     self.assertEqual(published['technology_main_business']['classification_source'],'hithink_ths_industry_membership')
     self.assertEqual(result['network_stopped'],['cached_financial_terminal'] if quota else [])
     self.assertEqual(result['status'],'ready_partial' if quota else 'ready')
  # A prior price/Hithink step failure cannot be used to try a second API path.
  b,a,prev=fixture();self.addCleanup(shutil.rmtree,b);del a.industry_source;a.execute=True
  (pathlib.Path(a.project_root)/'update_daily.py').write_text('raise SystemExit(1)\n')
  with pathlib.Path(a.collector).open('a') as handle:
   handle.write("\ndef collect_ths_industry(*args,**kwargs):raise AssertionError('prior update failure bypassed')\n")
  result=daily.run(a)
  self.assertEqual(result['network_stopped'],['update'])
  self.assertEqual(result['industry_fallback']['status'],'not_started')
  self.assertFalse((pathlib.Path(a.project_root)/'phases.json').exists())
  with patch.object(sys,'argv',['daily_screening_update.py','--plan']),patch.object(daily,'run',return_value={'status':'plan'}) as planned,patch('builtins.print'):
   self.assertEqual(daily.main(),0)
  self.assertEqual(planned.call_args.args[0].industry_source,'hithink-ths')
  self.assertFalse(planned.call_args.args[0].collect_financials)

 def test_ths_failure_never_publishes_same_day_foreign_canonical(self):
  for mode in ('raises','missing_method','prior_stop'):
   for source in ('eastmoney_primary_industry_f127','申万一级行业'):
    with self.subTest(mode=mode,source=source):
     b,a,prev=fixture();self.addCleanup(shutil.rmtree,b);del a.industry_source;a.execute=True
     new=prev.parent/'20261019-hithink';prev.rename(new)
     with closing(sqlite3.connect(a.market_db)) as con, con:con.execute("UPDATE meta SET value='2026-10-19' WHERE key='as_of'")
     pathlib.Path(a.manifest).write_text(json.dumps(dict(as_of='2026-10-19',dataset=dict(db_path=str(new/'affine.sqlite')))))
     cache=pathlib.Path(a.finance_root)/'20261019-current';cache.mkdir()
     foreign=dict(classification_source=source,eligible=True,categories=['software'],synthetic_control=True)
     finance=dict(symbol='000001',thscode='000001.SZ',net_profit=123,holder_equity_total=456,
         financial_fact=True,industry_source_facts={'already_archived':{'must_remain':'exact'}},technology_main_business=foreign)
     (cache/'financial-cache.json').write_text(json.dumps(dict(as_of='2026-10-19',financial_records={'000001':finance})))
     if mode!='missing_method':
      with pathlib.Path(a.collector).open('a') as handle:
       handle.write("\ndef collect_ths_industry(*args,**kwargs):raise RuntimeError('synthetic early collector failure')\n")
     if mode=='prior_stop':(pathlib.Path(a.project_root)/'update_daily.py').write_text('raise SystemExit(1)\n')
     result=daily.run(a);published=json.loads(pathlib.Path(a.manifest).read_text())['financial_records']['000001']
     self.assertIsNone(published['technology_main_business'])
     self.assertEqual((published['net_profit'],published['holder_equity_total']),(123,456))
     self.assertEqual(published['industry_source_facts']['already_archived'],{'must_remain':'exact'})
     self.assertEqual(published['industry_source_facts'][source],foreign)
     self.assertEqual(result['status'],'ready_partial')
  # The source string alone cannot authorize a malformed or stale THS fact.
  with tempfile.TemporaryDirectory(prefix='ths-source-gate-') as folder:
   path=pathlib.Path(folder)/'cache.json'
   fact={'classification_source':'hithink_ths_industry_membership','eligible':True}
   path.write_text(json.dumps({'as_of':'2026-10-19','financial_records':{'000001':{'technology_main_business':fact,'net_profit':123}}}))
   prep=argparse.Namespace(read_json=lambda p:json.loads(pathlib.Path(p).read_text()),atomic_json=lambda p,d:pathlib.Path(p).write_text(json.dumps(d)))
   result=daily._select_ths_source(path,'2026-10-19',argparse.Namespace(current_industry=lambda *args:False),prep)
   self.assertEqual((result['kept'],result['cleared']),(0,1))
   row=json.loads(path.read_text())['financial_records']['000001']
   self.assertIsNone(row['technology_main_business']);self.assertEqual(row['net_profit'],123)
   path.write_text('null')
   self.assertEqual(daily._select_ths_source(path,'2026-10-19',argparse.Namespace(),prep)['status'],'cache_not_current')

 def test_independent_industry_fallback_survives_mx_stop(self):
  b,a,prev=fixture(quota=True);self.addCleanup(shutil.rmtree,b)
  with pathlib.Path(a.collector).open('a') as handle:
   handle.write('''\ndef collect_fallback_industry(cache,universe,asof):
 path=Path(cache)/'financial-cache.json'
 data=json.loads(path.read_text()) if path.exists() else {'financial_records':{}}
 data['financial_records'].setdefault('000001',{})['technology_main_business']={'eligible':True,'test_only':True}
 path.write_text(json.dumps(data))
 return {'saved':1,'source':'independent_test_provider'}
''')
  a.execute=True;a.collect_financials=True
  result=daily.run(a)
  self.assertEqual(result['network_stopped'],['financial'])
  self.assertEqual(result['industry_fallback']['saved'],1)
  self.assertTrue(json.loads(pathlib.Path(a.manifest).read_text())['financial_records']['000001']['technology_main_business']['eligible'])
  self.assertTrue((pathlib.Path(result['audit'])/'primary-industry-fallback.json').is_file())

 def test_stale_job_snapshots_pruned_only_after_verified_publish(self):
  b,a,prev=fixture();self.addCleanup(shutil.rmtree,b)
  jobs=pathlib.Path(a.manifest).parent/'jobs';trash=b/'trash';trash.mkdir()
  def add_job(job_id,asof,status):
   directory=jobs/job_id;targets=directory/'targets';targets.mkdir(parents=True)
   (targets/'000001.json').write_text('{}')
   (directory/'job.json').write_text(json.dumps(dict(as_of=asof,status=status,results=[dict(symbol='000001',detail_available=True,detail_url='old')])) )
   return directory,targets
  old,old_targets=add_job('1'*32,'2026-10-16','completed')
  same,same_targets=add_job('2'*32,'2026-10-19','completed')
  active,active_targets=add_job('3'*32,'2026-10-16','running')
  a.execute=True
  def move_to_test_trash(command,check):shutil.move(command[1],trash/pathlib.Path(command[1]).name)
  with patch.object(daily.shutil,'which',return_value='trash'),patch.object(daily.subprocess,'run',side_effect=move_to_test_trash):
   result=daily.run(a)
  self.assertEqual(result['removed_old_job_snapshots'],[str(old_targets.resolve())])
  self.assertFalse(old_targets.exists());self.assertTrue((trash/'targets').is_dir())
  self.assertTrue(same_targets.is_dir());self.assertTrue(active_targets.is_dir())
  old_job=json.loads((old/'job.json').read_text())
  self.assertFalse(old_job['results'][0]['detail_available']);self.assertNotIn('detail_url',old_job['results'][0])

  b,a,prev=fixture();self.addCleanup(shutil.rmtree,b)
  jobs=pathlib.Path(a.manifest).parent/'jobs'
  _,targets=add_job('4'*32,'2026-10-16','completed')
  control=pathlib.Path(a.project_root)/'control.json';control.write_text(json.dumps({'quota':False,'clear':False,'bad_price_proof':True}))
  a.execute=True
  with self.assertRaisesRegex(ValueError,'bad_price_proof'):daily.run(a)
  self.assertTrue(targets.is_dir())

 def test_raw_backup_and_generation_cleanup_retention_boundaries(self):
  b,a,previous=fixture();self.addCleanup(shutil.rmtree,b);a.execute=True
  market=pathlib.Path(a.market_db);a.market_db=str(b/'market.before-current-db-20261009.sqlite');market.rename(a.market_db)
  names=('market.before-old-20261014.sqlite','market.before-same-20261019.sqlite',
         'market.before-future-20261020.sqlite','market.before-invalid-20260230.sqlite',
         'market.before-manifest-20261012.sqlite','market.before-queued-20261010.sqlite',
         'market.before-running-20261011.sqlite','market.before-undated.sqlite')
  backups=[b/name for name in names]
  for path in backups:path.write_text(path.name)
  link=b/'market.before-linked-20261013.sqlite';link.symlink_to(backups[0])
  directory=b/'market.before-directory-20261014.sqlite';directory.mkdir()
  active_generation=previous.parent/'20261015-hithink';active_generation.mkdir()
  for number,status,backup in ((1,'queued',backups[5]),(2,'running',backups[6])):
   job=b/'jobs'/str(number);job.mkdir(parents=True)
   (job/'job.json').write_text(json.dumps(dict(status=status,as_of='2026-10-16',source_backup=str(backup) if status=='queued' else None)))
   (job/'inputs.json').write_text(json.dumps(dict(source_backup=str(backup),dataset=dict(db_path=str(active_generation/'market.duckdb'))) if status=='running' else {}))
  with pathlib.Path(a.prepare).open('a') as handle:
   handle.write(f"\noriginal_run=run\ndef run(a):\n result=original_run(a)\n if a.stage=='manifest':\n  doc=read_json(a.manifest);doc['backup_reference']={str(backups[4])!r};atomic_json(a.manifest,doc)\n return result\n")
  source=pathlib.Path(a.source_root)
  future=source/'20261020-hithink';future.mkdir()
  invalid=source/'20260230-hithink';invalid.mkdir()
  generation_link=source/'20261013-hithink';generation_link.symlink_to(future,target_is_directory=True)
  a.source_root=os.path.relpath(source)  # Relative root must not trash the absolute current keep path.
  trash=b/'trash';trash.mkdir();moved=[]
  def move(command,check):
   moved.append(command[1]);shutil.move(command[1],trash/str(len(moved)))
  with patch.object(daily.shutil,'which',return_value='trash'),patch.object(daily.subprocess,'run',side_effect=move):
   result=daily.run(a)
  self.assertEqual(result['removed_old_raw_backups'],[str(backups[0].resolve())])
  self.assertFalse(backups[0].exists());self.assertFalse(previous.exists())
  self.assertTrue(all(path.is_file() for path in backups[1:]));self.assertTrue(link.is_symlink());self.assertTrue(directory.is_dir())
  self.assertTrue((source/'20261019-hithink').is_dir());self.assertTrue(future.is_dir());self.assertTrue(invalid.is_dir());self.assertTrue(generation_link.is_symlink())
  self.assertTrue(active_generation.is_dir())
  self.assertTrue(pathlib.Path(a.market_db).is_file())
  readback=json.loads((pathlib.Path(result['audit'])/'cleanup-readback.json').read_text())
  self.assertEqual(readback['removed_raw_backups'],result['removed_old_raw_backups'])

  for job_json,inputs_json in (('{',None),(json.dumps(dict(status='running')),None),(json.dumps(dict(status='running')),'null')):
   b,a,previous=fixture();self.addCleanup(shutil.rmtree,b);a.execute=True
   backup=b/'market.before-unresolved-20261014.sqlite';backup.write_text('keep until references are readable')
   job=b/'jobs'/'bad';job.mkdir(parents=True);(job/'job.json').write_text(job_json)
   if inputs_json is not None:(job/'inputs.json').write_text(inputs_json)
   with patch.object(daily.shutil,'which',return_value='trash'),patch.object(daily.subprocess,'run') as trash_move:
    result=daily.run(a);trash_move.assert_not_called()
   self.assertTrue(previous.is_dir());self.assertTrue(backup.is_file())
   self.assertEqual(result['removed_old_generations'],[]);self.assertEqual(result['removed_old_raw_backups'],[])
   self.assertEqual(json.loads((pathlib.Path(result['audit'])/'cleanup-readback.json').read_text())['reference_check'],'unavailable_old_generations_and_raw_backups_preserved')

 def test_offline_orchestration_contract(self):
  results={}
  b,a,prev=fixture();self.addCleanup(shutil.rmtree,b);before=sorted(str(x) for x in b.rglob('*'));old=daily.subprocess.Popen
  def no_child(*args,**kwargs):raise AssertionError('plan started subprocess')
  self.addCleanup(setattr,daily.subprocess,'Popen',old);daily.subprocess.Popen=no_child;r=daily.run(a);daily.subprocess.Popen=old
  assert r['network_requests']==0 and r['as_of']=='2026-10-16' and before==sorted(str(x) for x in b.rglob('*'));results['plan_uses_verified_meta_no_subprocess_or_writes']=True
  a.execute=True;oldhash=hashlib.sha256((prev/'market.duckdb').read_bytes()).hexdigest();r=daily.run(a);assert r['status']=='ready';assert hashlib.sha256((prev/'market.duckdb').read_bytes()).hexdigest()==oldhash;results['new_day_copies_previous_without_modifying_it']=True
  commands=[json.loads(p.read_text())['argv'] for p in pathlib.Path(r['audit']).glob('*.request.json')]
  assert any('sync' in c and c[c.index('--db')+1].endswith('20261019-hithink/market.duckdb') for c in commands)
  assert sum('history' in c for c in commands)==7 and all('--retry-failed' not in c for c in commands);results['official_new_source_capture_six_references_and_zero_history']=True
  assert not any('--execute' in c and '--include-industry' not in c for c in commands);results['default_does_not_collect_financials']=True
  assert any('--include-industry' in c and '--industry-all-ma' in c for c in commands);results['default_industry_uses_independent_all_ma_entry']=True
  self.assertEqual(json.loads((pathlib.Path(a.project_root)/'phases.json').read_text()),['industry']);self.assertTrue(json.loads(pathlib.Path(a.manifest).read_text())['financial_records']['000001']['technology_main_business']['eligible']);results['default_industry_proof_is_not_clobbered_by_financial_reparse']=True
  b,a,prev=fixture(quota=True);self.addCleanup(shutil.rmtree,b);a.execute=True;a.collect_financials=True;r=daily.run(a);assert r['status']=='ready_partial' and r['network_stopped']==['financial'];commands=[json.loads(p.read_text())['argv'] for p in pathlib.Path(r['audit']).glob('*.request.json')];assert not any('--include-industry' in c for c in commands);results['quota_stops_industry_but_publishes_verified_partial']=True
  r2=daily.run(a);cmds=[json.loads(p.read_text()) for p in pathlib.Path(r2['audit']).glob('*.request.json')];assert r2['status']=='ready_partial' and not any(c['network'] for c in cmds if '--db' not in c['argv']);results['same_day_cached_quota_skips_financial_industry_but_allows_market_update']=True
  b,a,prev=fixture();self.addCleanup(shutil.rmtree,b);oldcache=pathlib.Path(a.finance_root)/'20261016-current';oldcache.mkdir();(oldcache/'collection-stop.json').write_text('{}');a.execute=True;r=daily.run(a);assert r['as_of']=='2026-10-19' and r['status']=='ready' and not r['network_stopped'];results['old_day_quota_cannot_freeze_next_market_date_or_new_finance']=True
  b,a,prev=fixture(clear=False);self.addCleanup(shutil.rmtree,b);prior=pathlib.Path(a.manifest).read_bytes();a.execute=True;r=daily.run(a);assert r['status']=='ready' and r['financial_clear_ma_targets']==0 and pathlib.Path(a.manifest).read_bytes()!=prior;results['zero_clear_publishes_verified_prices_for_unfiltered_screening']=True
  b,a,prev=fixture();self.addCleanup(shutil.rmtree,b);control=pathlib.Path(a.project_root)/'control.json';control.write_text(json.dumps({'quota':False,'clear':False,'bad_price_proof':True}));prior=pathlib.Path(a.manifest).read_bytes();a.execute=True
  with self.assertRaisesRegex(ValueError,'bad_price_proof'):daily.run(a)
  self.assertEqual(pathlib.Path(a.manifest).read_bytes(),prior);results['price_proof_failure_still_keeps_old_manifest']=True
  b,a,prev=fixture(quota=True,clear=False);self.addCleanup(shutil.rmtree,b);a.execute=True;r=daily.run(a)
  self.assertEqual(r['status'],'ready_partial');self.assertEqual(r['network_stopped'],['industry']);self.assertEqual(r['financial_clear_ma_targets'],0)
  self.assertFalse((pathlib.Path(a.finance_root)/'20261019-current/financial-cache.json').exists());self.assertEqual(json.loads(pathlib.Path(a.manifest).read_text())['as_of'],'2026-10-19');results['industry_limit_with_no_financial_cache_still_publishes_price_generation']=True
  b,a,prev=fixture();self.addCleanup(shutil.rmtree,b);a.execute=True;a.collect_financials=True;r=daily.run(a)
  self.assertEqual(json.loads((pathlib.Path(a.project_root)/'phases.json').read_text()),['financial','reparse','industry']);self.assertTrue(json.loads(pathlib.Path(a.manifest).read_text())['financial_records']['000001']['technology_main_business']['eligible']);results['optional_financial_reparse_precedes_independent_industry_proof']=True
  b,a,prev=fixture(clear=False);self.addCleanup(shutil.rmtree,b);current_cache=pathlib.Path(a.finance_root)/'20261019-current';current_cache.mkdir();(current_cache/'collection-stop.json').write_text('{}');a.execute=True;r=daily.run(a)
  self.assertEqual(r['status'],'ready_partial');self.assertEqual(r['as_of'],'2026-10-19');self.assertEqual(r['network_stopped'],['cached_financial_terminal']);self.assertEqual(json.loads(pathlib.Path(a.manifest).read_text())['as_of'],'2026-10-19')
  commands=[json.loads(path.read_text())['argv'] for path in pathlib.Path(r['audit']).glob('*.request.json')]
  self.assertTrue(any('sync' in cmd for cmd in commands));self.assertTrue((pathlib.Path(a.source_root)/'20261019-hithink/ma-candidates.json').exists());self.assertFalse(any('--execute' in cmd or '--include-industry' in cmd for cmd in commands));results['current_financial_terminal_cannot_block_new_market_generation']=True
  self.assertEqual(len(results),14)

if __name__=='__main__':unittest.main()
