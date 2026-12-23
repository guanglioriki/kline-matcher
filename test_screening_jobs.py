"""Portable async/API controls; fixed real mini data optional via environment.

Generated financial/QFQ manifests are explicitly offline trust-injection fixtures,
not evidence authenticating those real stocks' finances or adjustment basis.
"""
import copy
from contextlib import closing
from datetime import date,timedelta
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np
import screening_jobs as sj
import screen_rank as sr
import server

REAL_MINI=Path(os.environ.get('KLINE_TEST_DB',''))


def save_fixture(name,value):
    destination=os.environ.get('SCREENING_FIXTURE_OUTPUT')
    if destination:
        path=Path(destination);path.mkdir(parents=True,exist_ok=True)
        (path/name).write_text(json.dumps(value,ensure_ascii=False,indent=2))


def rows(count,offset=0):
    data=[]
    for i in range(count):
        # Daily synthetic unit-test observations, not a real exchange calendar.
        close=20+.05*i+.02*math.sin(i*.7)+offset
        data.append(((date(2025,1,1)+timedelta(days=i)).isoformat(),close-.02,close+.1,close-.1,close,1000.))
    return data


def fixture(directory, *, real=False, count=3, strong=False):
    directory=Path(directory);db=directory/'fixture.sqlite'
    if real:
        source=sqlite3.connect('file:'+str(REAL_MINI)+'?mode=ro',uri=True);out=sqlite3.connect(db)
        try:source.backup(out);out.commit()
        finally:source.close();out.close()
    else:
        with sqlite3.connect(db) as conn:
            conn.execute('CREATE TABLE stocks(symbol TEXT PRIMARY KEY,name TEXT,industry TEXT,subindustry TEXT,exchange TEXT)')
            conn.execute('CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL,PRIMARY KEY(symbol,date))')
            conn.execute('CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT)')
            for shift in range(count):
                symbol=f'{shift+1:06d}'
                conn.execute('INSERT INTO stocks VALUES (?,?,?,?,?)',(symbol,'测试'+symbol,'C39','C39','SZSE'))
                conn.executemany('INSERT INTO bars VALUES (?,?,?,?,?,?,?)',[(symbol,*r) for r in rows(248,shift)])
            if strong:
                conn.execute('UPDATE bars SET open=close-1.75, low=close-1.80')
        conn.close()
    with sqlite3.connect(db) as conn:
        catalogue=[dict(symbol=r[0],name=r[1],exchange=r[2]) for r in conn.execute('SELECT symbol,name,exchange FROM stocks ORDER BY symbol')]
        coverage=[dict(symbol=r[0],exchange=r[1],row_count=r[2],first_date=r[3],last_date=r[4]) for r in conn.execute('SELECT s.symbol,s.exchange,COUNT(b.date),MIN(b.date),MAX(b.date) FROM stocks s JOIN bars b ON b.symbol=s.symbol GROUP BY s.symbol ORDER BY s.symbol')]
        as_of=max(r['last_date'] for r in coverage)
    conn.close()
    proof=directory/'offline-test-provider-literal.json';proof.write_text(json.dumps({'scope':'OFFLINE_TEST_ONLY_NOT_REAL_QFQ_OR_FINANCIAL_EVIDENCE','as_of':as_of}))
    evidence=[dict(path=str(proof),sha256=hashlib.sha256(proof.read_bytes()).hexdigest(),source='offline injected authority fixture')]
    record=dict(policy=sj.POLICY,verified_as_of=as_of,period_status='actual_same_period',report_period='2026-06-30',published_on='2026-08-20',
                latest_directory_report_period='2026-06-30',latest_directory_as_of=as_of,latest_directory_evidence=evidence,
                revenue_yoy_pct=2.,net_profit=100.,deducted_net_profit=80.,holder_equity_total=1000.,
                annual_audit_opinion='standard_unqualified',audit_report_period='2025-12-31',audit_published_on='2026-04-15',
                is_st=False,is_star_st=False,st_as_of=as_of,evidence=evidence)
    # Synthetic test dates are deliberately advanced to 2026 so same-period
    # and actual-disclosure gates are exercised instead of bypassed.
    if not real:
        with sqlite3.connect(db) as conn:
            records=conn.execute('SELECT * FROM bars').fetchall();conn.execute('DELETE FROM bars')
            records=[(r[0],str(date.fromisoformat(r[1])+timedelta(days=365)),*r[2:]) for r in records]
            conn.executemany('INSERT INTO bars VALUES (?,?,?,?,?,?,?)',records)
        conn.close()
        for c in coverage:
            c['first_date']=str(date.fromisoformat(c['first_date'])+timedelta(days=365));c['last_date']=str(date.fromisoformat(c['last_date'])+timedelta(days=365))
        as_of=max(c['last_date'] for c in coverage)
        for k in ('verified_as_of','latest_directory_as_of','st_as_of'):record[k]=as_of
    manifest=dict(kind='verified_screening_inputs_v1',as_of=as_of,fixture_scope='OFFLINE_TEST_ONLY',
        dataset=dict(price_basis='qfq',status='root_provider_verified',provider='offline-injected-test',generation_id='offline-test',as_of=as_of,
            directory_as_of=as_of,catalogue_evidence=evidence,adjustment_source='offline fixture only',factor_source='offline fixture only',
            db_path=str(db),db_sha256=hashlib.sha256(db.read_bytes()).hexdigest(),evidence=evidence,
            catalogue=catalogue,coverage=coverage,catalogue_stocks=len(catalogue),covered_stocks=len(catalogue),coverage_complete=True),
        financial_records={r['symbol']:{**copy.deepcopy(record),'symbol':r['symbol'],'thscode':r['symbol']+'.'+{'SSE':'SH','SZSE':'SZ','BSE':'BJ'}[r['exchange']]} for r in catalogue})
    for symbol,record in manifest['financial_records'].items():
        record['latest_directory']=dict(thscode=record['thscode'],as_of=as_of,
            latest_report_period=record['report_period'],report_periods=['2026-06-30','2026-03-31','2025-12-31'],
            report_dates=['2026-08-20','2026-04-15','2026-04-15'])
    path=directory/'verified-inputs.json';path.write_text(json.dumps(manifest))
    return path,manifest,db


def wait(manager,job_id):
    until=time.monotonic()+10
    while time.monotonic()<until:
        job=manager.read(job_id)
        if job['status'] not in {'queued','running'}:return job
        time.sleep(.01)
    raise AssertionError('finite fixture job did not finish')


def request(manager,method,path,payload=None):
    handler=object.__new__(server.Handler);handler.path=path
    data=json.dumps(payload).encode() if payload is not None else b''
    handler.headers={'Content-Length':str(len(data))};handler.rfile=io.BytesIO(data)
    capture=[];handler.send_json=lambda value,status=200:capture.append((status,value))
    with mock.patch.object(server,'_SCREENING_JOBS',manager):
        getattr(handler,'do_'+method)()
    return capture[0]


class ScreeningJobTests(unittest.TestCase):
    def test_one_click_uses_current_matches_only(self):
        with tempfile.TemporaryDirectory() as temp:
            path,manifest,_=fixture(temp,count=21)
            root=Path(temp);manager=sj.ScreeningJobs(root/'jobs',path,manifest['as_of'])
            first=wait(manager,manager.create({})['id'])
            self.assertEqual(first['status'],'completed')
            self.assertEqual(len(first['results']),21)
            # A long run of tiny positive moves should not qualify even at 100% frequency.
            self.assertTrue(all(r['positive_count']==20 and r['gain_floor_count']==0 and
                                r['ranking_reasons']==['insufficient_gain'] and r['composite_index'] is None
                                for r in first['results']))
            self.assertFalse((root/'forward').exists())
            summary=root/'forward'/'summary.json';summary.parent.mkdir()
            old=json.dumps(dict(method=sj.COMPOSITE_INDEX_DEFINITION,as_of='2001-01-01',evaluated_days=999))
            summary.write_text(old)
            again=wait(manager,manager.create({})['id'])
            self.assertNotEqual(first['id'],again['id'])
            self.assertEqual(again['query_sessions'][-1],manifest['as_of'])
            self.assertEqual(len(again['query_sessions']),60)
            self.assertEqual([(r['symbol'],r['composite_index']) for r in first['results']],
                             [(r['symbol'],r['composite_index']) for r in again['results']])
            self.assertNotIn('forward_record',manager.status())
            self.assertNotIn('forward_record',again)
            self.assertEqual(summary.read_text(),old)
            self.assertEqual(list(summary.parent.iterdir()),[summary])

    def test_holding_schedule_skips_closures_and_leaves_unknown_dates_empty(self):
        self.assertEqual(sj.holding_schedule('2026-12-18'),dict(
            sessions=[f'2026-12-{day}' for day in range(21,26)],estimated=False))
        self.assertEqual(sj.holding_schedule('2026-09-30')['sessions'][:3],['2026-10-08','2026-10-09','2026-10-12'])
        self.assertEqual(sj.holding_schedule('2026-12-31')['sessions'][0],'2027-01-04')
        self.assertTrue(sj.holding_schedule('2026-12-31')['estimated'])
        self.assertEqual(sj.holding_schedule('2028-03-02')['sessions'],[])

    def test_cutoff_is_mandatory_and_custom_runs_do_not_replace_default_tracking(self):
        with tempfile.TemporaryDirectory() as temp:
            path,manifest,db=fixture(temp,count=21)
            root=Path(temp);m=sj.ScreeningJobs(root/'jobs',path,manifest['as_of'])
            for invalid in (0,True,'98',None,94.9,101,[],{}):
                code,_=request(m,'POST','/api/screening/jobs',dict(minimum_similarity=invalid))
                self.assertEqual(code,422)
            job=wait(m,m.create(dict(minimum_similarity=97.5))['id'])
            self.assertEqual(job['status'],'completed',job.get('error'))
            self.assertEqual(job['sample_policy']['minimum_score'],97.5)
            self.assertEqual(m._latest(),job['id'])
            self.assertFalse((root/'forward').exists())
            self.assertNotIn('forward_record',job)
            self.assertFalse(any('核对失败' in s for s in job['warnings']))
            self.assertTrue(all(t['match_min_score']>=97.5 for t in job['results']))
            self.assertEqual(job['sample_policy']['index_points'],dict(similarity=60,hit=5,speed=5,rise=5,gain=10,early=15))
            self.assertEqual(job['sample_policy']['goal']['sessions'],20)

    def test_newer_market_blocks_an_old_sixty_day_window(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            folder=root/'data/screening'
            folder.mkdir(parents=True)
            _,manifest,_=fixture(root)
            path=folder/'verified-inputs.json'
            path.write_text(json.dumps(manifest))
            with mock.patch.object(server,'ROOT',root),mock.patch.object(server,'screening_market_as_of',return_value='2026-12-31'):
                manager=sj.ScreeningJobs(root/'jobs',path,server.screening_expected_as_of)
                self.assertFalse(manager.status()['available'])
                self.assertEqual(manager.create({})['status'],'blocked')

    def test_effective_rise_rejects_temporary_highs_and_excludes_day6(self):
        with tempfile.TemporaryDirectory() as temp:
            path,manifest,db=fixture(temp);root=Path(temp)
            with closing(sqlite3.connect(db)) as conn, conn:
                dates=[r[0] for r in conn.execute('SELECT date FROM bars WHERE symbol=? ORDER BY date',('000002',))]
                for symbol in ('000002','000003'):
                    conn.execute('UPDATE bars SET open=100,high=101,low=99,close=100 WHERE symbol=? AND date=?',(symbol,dates[59]))
                    for day in dates[60:65]:
                        conn.execute('UPDATE bars SET open=98,high=99,low=94,close=95 WHERE symbol=? AND date=?',(symbol,day))
                    # Day6's huge close must not rescue the all-losing case.
                    conn.execute('UPDATE bars SET open=500,high=1000,low=1,close=500 WHERE symbol=? AND date=?',(symbol,dates[65]))
                conn.execute('UPDATE bars SET high=110 WHERE symbol=? AND date=?',('000003',dates[64]))
            manifest['dataset']['db_sha256']=hashlib.sha256(db.read_bytes()).hexdigest();path.write_text(json.dumps(manifest))
            inputs,dataset,risk,_=sj.inspect_inputs(path,manifest['as_of'])
            directory=root/'scan';directory.mkdir();sj._write(directory/'inputs.json',inputs)
            def forced(queries,query_rows,*args,k=20,**kwargs):
                # Pin both other stocks' window ending on dates[59]; the outcome rule is under test.
                rows=np.array([[r for r in range(3) if r!=q] for q in query_rows])
                return rows,np.full(rows.shape,59),np.full(rows.shape,.03)
            with mock.patch.object(sj,'nearest_by_stock',forced):
                output=sj.run_exact(inputs,dataset,risk,False,directory,lambda update:None,require_bullish_ma=False)
            target=next(r for r in output['results'] if r['symbol']=='000001')
            self.assertEqual((target['sample_count'],target['positive_count'],target['frequency']),(2,0,0.))
            self.assertFalse(target['ranking_eligible'])
            self.assertEqual(target['ranking_reasons'],['insufficient_analogs'])
            self.assertIsNone(target['market_rank'])
            # Analog outcome is the T+1 short trade: buy at the next open (98), sell at the second close (95).
            self.assertAlmostEqual(target['analog_mean_return_pct'],(95/98-1)*100);self.assertEqual(target['analog_big_rate'],0.)
            compact=json.loads((directory/'targets'/'000001.json').read_text())['matches']
            self.assertTrue(all('bars' not in m for m in compact))
            matches=sj._materialize_matches(directory,inputs['as_of'],compact)
            for match in matches:
                self.assertEqual(match['match_start_date'],dates[0])
                trade=match['t1']
                self.assertEqual((trade['buy_date'],trade['sell_date']),(dates[60],dates[61]))
                self.assertEqual((trade['buy_open'],trade['sell_close'],trade['blocked']),(98.,95.,False))
                self.assertAlmostEqual(trade['return_pct'],(95/98-1)*100,places=5)
                self.assertAlmostEqual(trade['return_pct']-trade['market_return_pct'],trade['excess_return_pct'])
                self.assertAlmostEqual(trade['excess_return_pct'],target['analog_excess_return_pct'])
                self.assertAlmostEqual(match['followup_return_pct'],-5.);self.assertFalse(match['outcome']['qualified'])
                self.assertLessEqual(match['followup_extremes']['max_gain']['absolute_index'],64)
                self.assertEqual(match['followup_extremes']['observed_end_date'],dates[64])
                self.assertEqual(match['followup_horizon'],5)
                self.assertGreater(len(match['bars']),65)
            self.assertAlmostEqual(matches[0]['followup_max_gain_pct'],-1.)
            self.assertAlmostEqual(matches[1]['followup_max_gain_pct'],10.)

    def test_no_analog_is_unranked_and_never_frozen_as_a_pick(self):
        with tempfile.TemporaryDirectory() as temp:
            path,manifest,db=fixture(temp)
            # 100 sessions allow a query, but not an independent 60 + 5 bar history.
            with closing(sqlite3.connect('file:'+str(db)+'?mode=ro',uri=True)) as conn:
                as_of=conn.execute("SELECT date FROM bars WHERE symbol='000001' ORDER BY date LIMIT 1 OFFSET 99").fetchone()[0]
            _,dataset,risk,_=sj.inspect_inputs(path,manifest['as_of'])
            out=Path(temp)
            result=sj.run_exact(dict(manifest,as_of=as_of),dataset,risk,False,out,lambda update:None,forward_directory=out)
            self.assertEqual(len(result['results']),3)
            for row in result['results']:
                self.assertEqual((row['analog_count'],row['ranking_eligible'],row['model_score'],row['confidence']),(0,False,None,None))
            self.assertEqual(json.loads((out/f'{as_of}--{sj.COMPOSITE_INDEX_DEFINITION}.json').read_text())['rows'],[])

    def test_legacy_policy_requires_rerun_without_rewriting_saved_jobs(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);job_id='a'*32;directory=root/job_id;(directory/'targets').mkdir(parents=True)
            rows=[dict(symbol='000001',sample_count=25,positive_count=20,frequency=.8),
                  dict(symbol='000002',sample_count=0,positive_count=0,frequency=None)]
            rows[0].update(composite_index=123.,positive_mean_return_pct=6.15,composite_index_status='retained_matches')
            job=dict(id=job_id,status='completed',results=rows,
                     sample_policy={**sj.SAMPLE_POLICY,'outcome':'20th_actual_followup_close_strictly_above_match_final_close'},
                     composite_index_definition='sum(max(full_followup_20_close_return_pct,0))_over_retained_matches')
            sj._write(directory/'job.json',job)
            sj._write(root/'latest.json',dict(id=job_id))
            for row in rows:sj._write(directory/'targets'/(row['symbol']+'.json'),dict(row,matches=[dict(followup_return_pct=100)]))
            before={p:p.read_bytes()for p in directory.rglob('*.json')}
            manager=object.__new__(sj.ScreeningJobs);manager.directory=root;manager.lock=threading.RLock()
            returned=manager.read(job_id)
            self.assertTrue(returned['requires_rerun'])
            self.assertEqual(returned['results'],[])
            self.assertIsNone(manager._latest())
            for row in rows:
                with self.assertRaises(KeyError):manager.read_target(job_id,row['symbol'])
            self.assertEqual({p:p.read_bytes()for p in before},before)

    def assertSelectionSummary(self, job, **expected):
        summary=job['selection_summary']
        self.assertEqual({key:summary[key] for key in expected},expected)
        self.assertEqual(summary['technology_verified_eligible']+summary['technology_verified_nontech']+
                         summary['technology_unknown'],summary['ma_eligible'])
        for key in expected:
            self.assertIs(type(summary[key]),bool if key=='technology_coverage_complete' else int)
        self.assertIs(job['technology_coverage_complete'],summary['technology_coverage_complete'])
        self.assertEqual(len(job['technology_pending_verification']),summary['technology_unknown'])

    def test_status_reports_bound_technology_coverage_without_financial_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            path,manifest,db=fixture(temp);as_of=manifest['as_of'];root=Path(temp)
            # Actual collector-style incomplete records can all lack industry
            # evidence while the verified price dataset remains available.
            for row in manifest['financial_records'].values():
                row['period_status']='incomplete'
                row['technology_main_business']=None
            path.write_text(json.dumps(manifest))
            manager=sj.ScreeningJobs(root/'jobs',path,as_of)
            status=manager.status()
            self.assertTrue(status['available'])
            self.assertEqual(status['financial_coverage']['verified_clear'],0)
            self.assertEqual(status['technology_coverage'],dict(catalogue_stocks=3,
                verified_eligible=0,verified_nontech=0,unknown=3))
            for symbol,eligible in (('000001',True),('000002',False)):
                row=manifest['financial_records'][symbol]
                row['technology_main_business']=dict(verified_as_of=as_of,eligible=eligible,
                    categories=['electronics'] if eligible else [],evidence=copy.deepcopy(row['evidence']))
            path.write_text(json.dumps(manifest))
            status=manager.status()
            self.assertTrue(status['available'])
            self.assertEqual(status['technology_coverage'],dict(catalogue_stocks=3,
                verified_eligible=1,verified_nontech=1,unknown=1))
            original=copy.deepcopy(manifest['financial_records']['000001'])
            for invalid in ('wrong_date','wrong_stock','wrong_proof'):
                with self.subTest(invalid=invalid):
                    row=copy.deepcopy(original)
                    if invalid=='wrong_date':row['technology_main_business']['verified_as_of']='2020-01-01'
                    elif invalid=='wrong_stock':row['thscode']='000003.SZ'
                    else:row['technology_main_business']['evidence'][0]['sha256']='0'*64
                    manifest['financial_records']['000001']=row;path.write_text(json.dumps(manifest))
                    status=manager.status()
                    self.assertTrue(status['available'])
                    self.assertEqual(status['technology_coverage'],dict(catalogue_stocks=3,
                        verified_eligible=0,verified_nontech=1,unknown=2))

    def test_current_provider_industry_preserves_observation_date_and_raw_proof(self):
        from datetime import datetime,timezone
        import financial_collector as collector
        with tempfile.TemporaryDirectory() as temp:
            path,manifest,db=fixture(temp);root=Path(temp);as_of=manifest['as_of'];code='000001.SZ'
            observed=(datetime.now(timezone.utc)-timedelta(seconds=1)).isoformat()
            raw=root/'offline-industry.json'
            document=dict(provider='eastmoney_primary_industry_f127',thscode=code,screening_as_of=as_of,
                observed_at=observed,http_status=200,fixture_scope='OFFLINE_TEST_ONLY',
                request=dict(endpoint='https://push2.eastmoney.com/api/qt/stock/get',secid='0.000001',fields='f57,f58,f127'),
                response=dict(rc=0,data=dict(f57='000001',f58='测试000001',f127='半导体')))
            raw.write_text(json.dumps(document));proof=dict(path=str(raw),sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),source='offline provider contract fixture')
            row=manifest['financial_records']['000001'];row['technology_main_business']=collector.eastmoney_industry_fact(document,code,as_of,proof)
            self.assertNotEqual(row['technology_main_business']['verified_as_of'],as_of)
            self.assertEqual(sj._technology(row,'000001','SZSE',as_of,{}),'verified_eligible')
            for field,value in [('screening_price_as_of','2000-01-01'),('verified_as_of',as_of),('classification_date',as_of),('categories',['software']),('evidence',[])]:
                bad=copy.deepcopy(row);bad['technology_main_business'][field]=value
                self.assertEqual(sj._technology(bad,'000001','SZSE',as_of,{}),'unknown',field)
            bad=copy.deepcopy(row);bad['thscode']='000002.SZ'
            self.assertEqual(sj._technology(bad,'000001','SZSE',as_of,{}),'unknown')
            changed=copy.deepcopy(document);changed['response']['data']['f127']='银行';raw.write_text(json.dumps(changed))
            self.assertEqual(sj._technology(row,'000001','SZSE',as_of,{}),'unknown')
            raw.write_text(json.dumps(document));path.write_text(json.dumps(manifest))
            manager=sj.ScreeningJobs(root/'jobs',path,as_of);job=wait(manager,manager.create({'technology_only':True})['id'])
            self.assertEqual(job['status'],'completed');self.assertTrue(job['complete'])
            self.assertEqual(job['progress']['processed_history_stocks'],3)
            self.assertEqual([r['symbol']for r in job['results']],['000001'])
            fact=job['results'][0]['industry_observation']
            self.assertEqual(fact['observed_at'],observed);self.assertIsNone(fact['classification_date'])
            self.assertEqual(fact['screening_price_as_of'],as_of)
            output=os.environ.get('SCREENING_FIXTURE_OUTPUT')
            if output:
                destination=Path(output)/'provider-industry-contract';destination.mkdir(exist_ok=True)
                (destination/'job.json').write_text(json.dumps({'job':job,'notice':'OFFLINE literal provider contract, not actual API evidence'},ensure_ascii=False))
                (destination/'target-000001.json').write_text(json.dumps({'target':manager.read_target(job['id'],'000001')},ensure_ascii=False))

    def test_selection_summary_distinguishes_no_ma_from_verified_nontechnology(self):
        with tempfile.TemporaryDirectory() as temp:
            path,manifest,db=fixture(temp);as_of=manifest['as_of'];root=Path(temp)
            # Real fixture bars, not a patched MA decision: every last60 close
            # declines. Missing optional facts cannot turn no-MA into a block.
            with sqlite3.connect(db) as conn:
                for symbol in ('000001','000002','000003'):
                    days=[r[0] for r in conn.execute('SELECT date FROM bars WHERE symbol=? ORDER BY date',(symbol,))]
                    for i,day in enumerate(days):
                        close=100-i*.1
                        conn.execute('UPDATE bars SET open=?,high=?,low=?,close=? WHERE symbol=? AND date=?',
                                     (close-.02,close+.1,close-.1,close,symbol,day))
            conn.close()
            manifest['dataset']['db_sha256']=hashlib.sha256(db.read_bytes()).hexdigest()
            manifest['financial_records']={};path.write_text(json.dumps(manifest))
            manager=sj.ScreeningJobs(root/'jobs',path,as_of)
            job=wait(manager,manager.create({'technology_only':True,'require_bullish_ma':True,'exclude_financial_risk':True})['id'])
            self.assertEqual(job['status'],'completed');self.assertTrue(job['complete'])
            self.assertEqual(job['results'],[]);self.assertEqual(job['empty_reason'],'no_ma_candidates')
            self.assertEqual(job['progress']['total_queries'],0)
            self.assertSelectionSummary(job,catalogue_count=3,ma_eligible=0,financial_excluded=0,
                technology_verified_eligible=0,technology_verified_nontech=0,technology_unknown=0,selected=0,
                technology_unverified_eligible_for_selection=0,technology_coverage_complete=True)

        with tempfile.TemporaryDirectory() as temp:
            path,manifest,db=fixture(temp);as_of=manifest['as_of'];root=Path(temp)
            for row in manifest['financial_records'].values():
                row['technology_main_business']=dict(verified_as_of=as_of,eligible=False,categories=[],evidence=row['evidence'])
            path.write_text(json.dumps(manifest))
            manager=sj.ScreeningJobs(root/'jobs',path,as_of)
            job=wait(manager,manager.create({'technology_only':True})['id'])
            self.assertEqual(job['status'],'completed');self.assertTrue(job['complete'])
            self.assertEqual(job['results'],[])
            self.assertEqual(job['empty_reason'],'no_verified_technology_candidates')
            self.assertSelectionSummary(job,catalogue_count=3,ma_eligible=3,financial_excluded=0,
                technology_verified_eligible=0,technology_verified_nontech=3,technology_unknown=0,selected=0,
                technology_unverified_eligible_for_selection=0,technology_coverage_complete=True)
            # A False label needs valid identity, classification and proof;
            # malformed evidence cannot silently finish as verified nontech.
            original=copy.deepcopy(manifest['financial_records']['000003'])
            for invalid in ('wrong_stock','contradictory_category','changed_proof'):
                with self.subTest(invalid=invalid):
                    row=copy.deepcopy(original)
                    if invalid=='wrong_stock':row['thscode']='000002.SZ'
                    elif invalid=='contradictory_category':row['technology_main_business']['categories']=['electronics']
                    else:row['technology_main_business']['evidence'][0]['sha256']='0'*64
                    manifest['financial_records']['000003']=row;path.write_text(json.dumps(manifest))
                    job=wait(manager,manager.create({'technology_only':True})['id'])
                    self.assertEqual(job['status'],'completed');self.assertTrue(job['complete'])
                    self.assertEqual(job['empty_reason'],'technology_pending_verification')
                    self.assertEqual(job['blocked_reasons'],[])
                    self.assertSelectionSummary(job,catalogue_count=3,ma_eligible=3,financial_excluded=0,
                        technology_verified_eligible=0,technology_verified_nontech=2,technology_unknown=1,selected=0,
                        technology_unverified_eligible_for_selection=1,technology_coverage_complete=False)

    def test_selection_summary_partial_technology_and_financial_exclusion_priority(self):
        with tempfile.TemporaryDirectory() as temp:
            path,manifest,db=fixture(temp);as_of=manifest['as_of'];root=Path(temp)
            for symbol,eligible in (('000001',True),('000002',False)):
                row=manifest['financial_records'][symbol]
                row['technology_main_business']=dict(verified_as_of=as_of,eligible=eligible,
                    categories=['electronics'] if eligible else [],evidence=row['evidence'])
            manifest['financial_records'].pop('000003');path.write_text(json.dumps(manifest))
            manager=sj.ScreeningJobs(root/'jobs',path,as_of)
            job=wait(manager,manager.create({'technology_only':True})['id'])
            self.assertEqual(job['status'],'completed');self.assertTrue(job['complete'])
            self.assertEqual([x['symbol'] for x in job['results']],['000001'])
            self.assertEqual(job['progress']['processed_history_stocks'],3)
            self.assertSelectionSummary(job,catalogue_count=3,ma_eligible=3,financial_excluded=0,
                technology_verified_eligible=1,technology_verified_nontech=1,technology_unknown=1,selected=1,
                technology_unverified_eligible_for_selection=1,technology_coverage_complete=False)
            # The unknown technology row is also financially unknown. With
            # finance enabled it cannot make the remaining valid query block.
            job=wait(manager,manager.create({'technology_only':True,'exclude_financial_risk':True})['id'])
            self.assertEqual(job['status'],'completed');self.assertTrue(job['complete'])
            self.assertEqual([x['symbol'] for x in job['results']],['000001'])
            self.assertSelectionSummary(job,catalogue_count=3,ma_eligible=3,financial_excluded=0,
                technology_verified_eligible=1,technology_verified_nontech=1,technology_unknown=1,selected=1,
                technology_unverified_eligible_for_selection=1,technology_coverage_complete=False)
            # After the verified technology target is explicitly excluded for
            # loss, the only financially eligible row is verified nontech.
            manifest['financial_records']['000001']['net_profit']=-1;path.write_text(json.dumps(manifest))
            job=wait(manager,manager.create({'technology_only':True,'exclude_financial_risk':True})['id'])
            self.assertEqual(job['status'],'completed');self.assertTrue(job['complete'])
            self.assertEqual([x['symbol'] for x in job['results']],['000001'])
            self.assertFalse(any(x.get('code')=='technology_evidence_missing' for x in job.get('blocked_reasons',[])))
            self.assertSelectionSummary(job,catalogue_count=3,ma_eligible=3,financial_excluded=0,
                technology_verified_eligible=1,technology_verified_nontech=1,technology_unknown=1,selected=1,
                technology_unverified_eligible_for_selection=1,technology_coverage_complete=False)

    def test_financial_filter_is_optional_off_by_default_and_technology_is_independent(self):
        with tempfile.TemporaryDirectory() as temp:
            path,manifest,db=fixture(temp);as_of=manifest['as_of'];root=Path(temp)
            with sqlite3.connect(db) as conn:conn.execute("UPDATE stocks SET name='*ST测试' WHERE symbol='000001'")
            conn.close()
            manifest['dataset']['catalogue'][0]['name']='*ST测试'
            manifest['dataset']['db_sha256']=hashlib.sha256(db.read_bytes()).hexdigest()
            manifest['financial_records']['000002']['net_profit']=-1
            manifest['financial_records'].pop('000003')
            path.write_text(json.dumps(manifest))
            manager=sj.ScreeningJobs(root/'jobs',path,as_of)
            state=manager.status();self.assertTrue(state['available']);self.assertEqual(state['financial_coverage']['verified_clear'],0)
            code,response=request(manager,'POST','/api/screening/jobs',{})
            self.assertEqual(code,202);job=wait(manager,response['job']['id'])
            self.assertFalse(job['exclude_financial_risk']);self.assertEqual(job['status'],'completed')
            self.assertEqual({r['symbol'] for r in job['results']},{'000001','000002','000003'})
            self.assertFalse(any(r.get('financial_status') for r in job['rejected']))
            save_fixture('completed-finance-off-job.json',{'job':job,'notice':'synthetic optional-filter API contract, not market evidence'})
            for target in job['results']:save_fixture('target-'+target['symbol']+'.json',{'target':manager.read_target(job['id'],target['symbol'])})
            filtered=wait(manager,manager.create({'exclude_financial_risk':True})['id'])
            self.assertFalse(filtered['exclude_financial_risk']);self.assertEqual(filtered['status'],'completed')
            self.assertTrue(filtered['complete']);self.assertEqual({r['symbol'] for r in filtered['results']},{'000001','000002','000003'})
            self.assertEqual(filtered['progress']['total_queries'],3)
            save_fixture('blocked-finance-on-job.json',{'job':filtered})
            row=manifest['financial_records']['000002']
            row['technology_main_business']=dict(verified_as_of=as_of,eligible=True,categories=['electronics'],evidence=row['evidence'])
            path.write_text(json.dumps(manifest))
            tech=wait(manager,manager.create({'technology_only':True})['id'])
            self.assertEqual([r['symbol'] for r in tech['results']],['000002'])
            row['thscode']='000003.SZ';path.write_text(json.dumps(manifest))
            tech=wait(manager,manager.create({'technology_only':True})['id'])
            self.assertEqual(tech['status'],'completed');self.assertTrue(tech['complete'])
            self.assertEqual(tech['empty_reason'],'technology_pending_verification')
            for value in (None,[],{}):
                manifest['financial_records']=value;path.write_text(json.dumps(manifest))
                unfiltered=wait(manager,manager.create({})['id'])
                self.assertEqual(unfiltered['progress']['total_queries'],3)
            for value in (1,None,'false'):
                self.assertEqual(request(manager,'POST','/api/screening/jobs',{'exclude_financial_risk':value})[0],422)
            with mock.patch.object(manager.work,'put'):
                active=manager.create({})
                self.assertEqual(manager.create({'exclude_financial_risk':False})['id'],active['id'])
                self.assertEqual(manager.create({'exclude_financial_risk':True})['id'],active['id'],'removed finance flag is ignored')

    def test_missing_technology_completes_and_retry_refreshes_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            path,manifest,db=fixture(temp);root=Path(temp)
            manager=sj.ScreeningJobs(root/'jobs',path,manifest['as_of'])
            payload=dict(technology_only=True,exclude_financial_risk=False)
            first=wait(manager,manager.create(payload)['id'])
            self.assertEqual(first['status'],'completed');self.assertTrue(first['complete'])
            self.assertEqual(first['empty_reason'],'technology_pending_verification')
            self.assertFalse(first['technology_coverage_complete']);self.assertEqual(first['results'],[])
            self.assertEqual(first['progress']['processed_history_stocks'],0)
            self.assertEqual(first['progress']['scored_windows'],0)
            self.assertEqual({r['symbol'] for r in first['technology_pending_verification']},{'000001','000002','000003'})
            saved=(root/'jobs'/first['id']/'job.json').read_bytes()
            code,response=request(manager,'POST','/api/screening/jobs',payload)
            self.assertEqual(code,202)
            retry=wait(manager,response['job']['id'])
            self.assertNotEqual(retry['id'],first['id']);self.assertEqual(retry['status'],'completed')
            self.assertEqual(retry['empty_reason'],'technology_pending_verification')
            self.assertEqual((root/'jobs'/first['id']/'job.json').read_bytes(),saved)
            # Legacy blocked jobs must not permanently reject the same conditions.
            legacy=copy.deepcopy(retry);legacy.update(status='blocked',complete=False,
                blocked_reasons=[dict(code='technology_evidence_missing',message='legacy missing industry')])
            sj._write(root/'jobs'/legacy['id']/'job.json',legacy)
            code,response=request(manager,'POST','/api/screening/jobs',payload)
            self.assertEqual(code,202);self.assertEqual(wait(manager,response['job']['id'])['status'],'completed')
            # Fresh industry facts are re-read, and the known tech subset still
            # runs the original full-market scan; unknown rows are not nontech.
            row=manifest['financial_records']['000001']
            row['technology_main_business']=dict(verified_as_of=manifest['as_of'],eligible=True,
                categories=['electronics'],evidence=row['evidence'])
            path.write_text(json.dumps(manifest))
            refreshed=wait(manager,manager.create(payload)['id'])
            self.assertEqual(refreshed['status'],'completed')
            self.assertEqual([r['symbol'] for r in refreshed['results']],['000001'])
            self.assertEqual(refreshed['progress']['processed_history_stocks'],3)
            self.assertEqual(refreshed['progress']['total_queries'],1)
            self.assertFalse(refreshed['technology_coverage_complete'])
            self.assertEqual(len(refreshed['technology_pending_verification']),2)
            manifest['financial_records']={};path.write_text(json.dumps(manifest))
            all_industry=wait(manager,manager.create({})['id'])
            self.assertEqual(all_industry['status'],'completed')
            self.assertEqual(all_industry['progress']['total_queries'],3)

    def test_persistent_job_api_blocked_payload_and_restart(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);manager=sj.ScreeningJobs(root/'jobs',root/'absent.json','2026-10-16')
            code,status=request(manager,'GET','/api/screening/status')
            self.assertEqual(code,200);self.assertFalse(status['available']);save_fixture('status-blocked.json',status)
            code,response=request(manager,'POST','/api/screening/jobs',{'technology_only':False})
            self.assertEqual(code,200);job=response['job'];self.assertEqual(job['status'],'blocked');self.assertEqual(job['results'],[]);save_fixture('blocked-missing-job.json',{'job':job})
            self.assertTrue((root/'jobs'/job['id']/'job.json').exists())
            self.assertEqual(request(manager,'GET','/api/screening/jobs/'+job['id'])[1]['job'],job)
            for bad in ({'technology_only':1},{'financial_risk':False},{'db_path':'x'}, {'technology_only':None}):
                self.assertEqual(request(manager,'POST','/api/screening/jobs',bad)[0],422)
            self.assertEqual(request(manager,'GET','/api/screening/jobs/'+'0'*32)[0],404)
            unfinished=copy.deepcopy(job);unfinished.update(status='running',id='1'*32,results=[{'frequency':1.}])
            path=root/'jobs'/('1'*32)
            path.mkdir();(path/'job.json').write_text(json.dumps(unfinished))
            restarted=sj.ScreeningJobs(root/'jobs',root/'absent.json','2026-10-16')
            restored=restarted.read('1'*32);self.assertEqual(restored['status'],'interrupted');self.assertEqual(restored['results'],[])

    def test_financial_qfq_actual_coverage_and_asof_are_not_client_flags(self):
        with tempfile.TemporaryDirectory() as temp:
            path,manifest,db=fixture(temp);as_of=manifest['as_of']
            actual=sj.inspect_inputs(path,as_of);self.assertEqual(actual[3]['verified_clear'],3)
            # Provider raw SH/SZ/BJ values are preserved, not rewritten into
            # old SSE/SZSE/BSE aliases. Bind each record to its exact suffix.
            provider=copy.deepcopy(manifest)
            with sqlite3.connect(db) as conn:
                for symbol,exchange in zip(('000001','000002','000003'),('SH','SZ','BJ')):
                    conn.execute('UPDATE stocks SET exchange=? WHERE symbol=?',(exchange,symbol))
                    next(r for r in provider['dataset']['catalogue'] if r['symbol']==symbol)['exchange']=exchange
                    next(r for r in provider['dataset']['coverage'] if r['symbol']==symbol)['exchange']=exchange
                    provider['financial_records'][symbol]['thscode']=symbol+'.'+exchange
                    provider['financial_records'][symbol]['latest_directory']['thscode']=symbol+'.'+exchange
            conn.close();provider['dataset']['db_sha256']=hashlib.sha256(db.read_bytes()).hexdigest();path.write_text(json.dumps(provider))
            self.assertEqual(sj.inspect_inputs(path,as_of)[3]['verified_clear'],3)
            unsupported=copy.deepcopy(provider)
            with sqlite3.connect(db) as conn:conn.execute("UPDATE stocks SET exchange='UNKNOWN' WHERE symbol='000001'")
            conn.close()
            unsupported['dataset']['catalogue'][0]['exchange']='UNKNOWN';unsupported['dataset']['coverage'][0]['exchange']='UNKNOWN'
            unsupported['dataset']['db_sha256']=hashlib.sha256(db.read_bytes()).hexdigest();path.write_text(json.dumps(unsupported))
            with self.assertRaisesRegex(ValueError,'unsupported_provider_exchange'):sj.inspect_inputs(path,as_of)
            with sqlite3.connect(db) as conn:conn.execute("UPDATE stocks SET exchange='SZSE'")
            conn.close();manifest['dataset']['db_sha256']=hashlib.sha256(db.read_bytes()).hexdigest();path.write_text(json.dumps(manifest))

            with self.assertRaisesRegex(ValueError,'最新行情为 2026-10-16'):sj.inspect_inputs(path,'2026-10-16')
            for key,value in [('row_count',1),('exchange','SSE')]:
                bad=copy.deepcopy(manifest);bad['dataset']['coverage'][0][key]=value;path.write_text(json.dumps(bad))
                with self.assertRaisesRegex(ValueError,'coverage_mismatch'):sj.inspect_inputs(path,as_of)
            bad=copy.deepcopy(manifest);bad['dataset']['covered_stocks']=1;path.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError,'coverage_incomplete'):sj.inspect_inputs(path,as_of)
            original=manifest['financial_records']['000001'];checked={}
            # An independently bound negative fact may reject an otherwise
            # incomplete record. Wrong symbol/period/hash stays unknown.
            partial=copy.deepcopy(original)
            partial.update(period_status='incomplete',published_on=None,revenue_yoy_pct=-4.394,net_profit=None)
            partial['latest_directory']=dict(thscode='000001.SZ',as_of=as_of,latest_report_period=partial['report_period'],
                report_periods=[partial['report_period']],report_dates=['2026-08-20'])
            partial['facts']={'revenue_yoy_pct':dict(value=-4.394,thscode='000001.SZ',as_of=as_of,
                report_period=partial['report_period'],evidence=partial['evidence'][0])}
            state,reason=sj._risk(partial,as_of,{},'000001.SZ')
            self.assertEqual((state,reason),('excluded','revenue_yoy_negative'))
            for key,value in [('thscode','000002.SZ'),('report_period','2025-06-30'),('as_of','2025-10-01')]:
                bad=copy.deepcopy(partial);bad['facts']['revenue_yoy_pct'][key]=value
                self.assertEqual(sj._risk(bad,as_of,{},'000001.SZ')[0],'unknown')
            bad=copy.deepcopy(partial);bad['facts']['revenue_yoy_pct']['evidence']['sha256']='0'*64
            self.assertEqual(sj._risk(bad,as_of,{},'000001.SZ')[0],'unknown')
            bad=copy.deepcopy(partial);bad['thscode']='000002.SZ'
            self.assertEqual(sj._risk(bad,as_of,{},'000001.SZ')[0],'unknown')
            st=copy.deepcopy(partial);st['facts']={};st['is_st']=True
            st['facts']['ST']=dict(value=True,thscode='000001.SZ',as_of=as_of,report_period=as_of,evidence=st['evidence'][0])
            self.assertEqual(sj._risk(st,as_of,{},'000001.SZ'),('excluded','current_st_or_star_st'))
            audit=copy.deepcopy(partial);audit['facts']={};audit['annual_audit_opinion']='保留意见'
            audit['latest_directory']['report_periods'].append('2025-12-31');audit['latest_directory']['report_dates'].append('2026-04-15')
            audit['facts']['audit']=dict(value='保留意见',thscode='000001.SZ',as_of=as_of,report_period='2025-12-31',evidence=audit['evidence'][0])
            audit['facts']['audit_disclosure']=dict(value=audit['audit_published_on'],thscode='000001.SZ',as_of=as_of,report_period='2025-12-31',evidence=audit['evidence'][0])
            self.assertEqual(sj._risk(audit,as_of,{},'000001.SZ'),('excluded','nonstandard_annual_audit'))

            for key,value in [('annual_audit_opinion',None),('audit_report_period','2020-12-31'),('report_period','2020-06-30'),('published_on','2027-01-01'),('holder_equity_total',None)]:
                row=copy.deepcopy(original);row[key]=value
                self.assertEqual(sj._risk(row,as_of,{})[0],'unknown')
            for key,value in [('revenue_yoy_pct',-1),('net_profit',-1),('deducted_net_profit',-1),('holder_equity_total',0),('is_star_st',True),('annual_audit_opinion','qualified')]:
                row=copy.deepcopy(original);row[key]=value
                self.assertEqual(sj._risk(row,as_of,{})[0],'excluded')
            # One unknown target does not block the other actually clear rows.
            manifest['financial_records'].pop('000002');path.write_text(json.dumps(manifest))
            manager=sj.ScreeningJobs(Path(temp)/'jobs',path,as_of)
            self.assertTrue(manager.status()['available']);self.assertEqual(manager.status()['financial_coverage']['unknown'],1)
            self.assertEqual(manager.status()['financial_exclusions'][0]['status'],'unknown')
            expected=[as_of];manager=sj.ScreeningJobs(Path(temp)/'freshness-jobs',path,lambda:expected[0])
            self.assertTrue(manager.status()['available']);expected[0]='2026-10-16';self.assertFalse(manager.status()['available'])
            # A changed literal invalidates status even when manifest stat is
            # unchanged; normal polling uses dependency stats, not GB rehashes.
            manager=sj.ScreeningJobs(Path(temp)/'dependency-jobs',path,as_of)
            self.assertTrue(manager.status()['available'])
            proof=Path(manifest['dataset']['evidence'][0]['path']);literal=proof.read_bytes()
            proof.write_bytes(literal+b' ')
            self.assertFalse(manager.status()['available'])
            proof.write_bytes(literal)
            self.assertTrue(manager.status()['available'])
            # All provider directory entries remain accounted: explicit zero
            # history needs actual zero DB rows and a bound source literal.
            with sqlite3.connect(db) as conn:
                conn.execute('INSERT INTO stocks VALUES (?,?,?,?,?)',('000004','无历史测试','C39','C39','SZSE'))
            conn.close()
            manifest['dataset']['db_sha256']=hashlib.sha256(db.read_bytes()).hexdigest()
            manifest['dataset']['catalogue'].append(dict(symbol='000004',name='无历史测试',exchange='SZSE'))
            nohistory=dict(symbol='000004',exchange='SZSE',row_count=0,first_date=None,last_date=None,status='provider_no_history',evidence=manifest['dataset']['evidence'])
            manifest['dataset']['coverage'].append(nohistory)
            manifest['dataset'].update(catalogue_stocks=4,covered_stocks=3,accounted_stocks=4,provider_no_history_stocks=1)
            path.write_text(json.dumps(manifest))
            actual=sj.inspect_inputs(path,as_of)
            self.assertEqual(actual[1]['catalogue_stocks'],4)
            self.assertEqual(actual[1]['stocks_with_history'],3)
            self.assertEqual(actual[1]['provider_no_history_stocks'],1)
            manager=sj.ScreeningJobs(Path(temp)/'nohistory-jobs',path,as_of)
            save_fixture('status-nohistory.json',manager.status())
            bad=copy.deepcopy(manifest);bad['dataset']['coverage'][-1].pop('evidence');path.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError,'evidence'):sj.inspect_inputs(path,as_of)


    def test_price_note_counts_only_the_unadjusted_trailing_run(self):
        closes=np.array([1.20,.99,1.,.95,.90,.82])
        quotes=np.repeat(closes[:,None],4,axis=1)
        quotes[3,1]=.98
        scale=np.full(len(quotes),.5); offsets=np.full(len(quotes),-.25)
        self.assertEqual(sj._recent_prices(quotes*.5-.25,scale,offsets),
                         {'close':.82,'below_one':3,'one_price_down':2})

    def test_day_three_only_supplements_a_day_two_majority(self):
        with tempfile.TemporaryDirectory() as temp:
            _,manifest,db=fixture(temp,count=21)
            with closing(sqlite3.connect(db)) as conn,conn:
                days=[r[0] for r in conn.execute('SELECT DISTINCT date FROM bars ORDER BY date')]
                for shift,price in [(1,'20'),(2,"CASE WHEN symbol<='000011' THEN 20.2 ELSE 19.8 END"),(3,'21.2')]:
                    conn.execute(f'UPDATE bars SET open={price},high={price},low={price},close={price} WHERE date=?',(days[90+shift],))
            # Fix only the neighbors so every test query sees the same 20 other stocks on day 90.
            def fixed(queries,source,*args,**kwargs):
                idx=np.array([[r for r in source if r!=s] for s in source])
                return idx,np.full_like(idx,90),np.zeros_like(idx,dtype=float)
            risk={r['symbol']:('clear',None) for r in manifest['dataset']['catalogue']}
            with mock.patch.object(sj,'nearest_by_stock',fixed):
                job=sj.run_exact(manifest,{},risk,False,Path(temp),lambda _:None)
            self.assertEqual(sum(t['ranking_eligible'] for t in job['results']),10)
            for t in job['results']:
                self.assertEqual(t['goal']['close6_day3_new'],20)
                self.assertEqual(t['goal']['close6_day2'],0)
                if t['positive_count']==11:
                    self.assertEqual(t['ranking_day'],3)
                    self.assertEqual(t['market_size'],10)
                    self.assertEqual(t['index_points']['early'],7.5)
                else:
                    self.assertEqual(t['positive_count'],10)
                    self.assertIsNone(t['ranking_day'])
                    self.assertEqual(t['ranking_reasons'],['not_majority'])

    def test_latest_sixty_sessions_never_slide_back_for_stale_or_gapped_targets(self):
        with tempfile.TemporaryDirectory() as temp:
            path,manifest,db=fixture(temp,count=23,strong=True)
            with closing(sqlite3.connect(db)) as conn,conn:
                days=[r[0] for r in conn.execute('SELECT DISTINCT date FROM bars ORDER BY date')]
                conn.execute('DELETE FROM bars WHERE symbol=? AND date=?',('000002',days[-1]))
                conn.execute('DELETE FROM bars WHERE symbol=? AND date=?',('000003',days[-40]))
            out=Path(temp)
            risk={r['symbol']:('clear',None) for r in manifest['dataset']['catalogue']}
            updates={}
            job=sj.run_exact(manifest,{},risk,False,out,updates.update,forward_directory=out)
            self.assertEqual(job['query_sessions'],days[-60:])
            self.assertEqual({r['symbol'] for r in updates['rejected']},{'000002','000003'})
            self.assertEqual(len(job['results']),21)
            for t in job['results']:
                detail=json.loads((out/'targets'/(t['symbol']+'.json')).read_text())
                self.assertEqual([r['date'] for r in detail['query_bars']],days[-60:])
                matches=detail['matches']
                self.assertEqual(len(set(m['symbol'] for m in matches)),20)
                self.assertNotIn(t['symbol'],[m['symbol'] for m in matches])
                self.assertTrue(all(m['end_of_followup_date']<days[-60] for m in matches))
                self.assertTrue(all(m['goal']['through']<days[-60] for m in matches))
                self.assertTrue(all(m['same_body']==60 and m['same_move']==59 for m in matches))
                self.assertEqual(t['goal']['hit_count'],sum(m['goal']['first_day'] is not None for m in matches))
                self.assertEqual(t['goal']['cumulative'][0],0)
                self.assertEqual(t['ranking_day'],2)
                e2=sum(m['t1']['return_pct']>=6-1e-10 for m in matches)
                e3=sum(m['t1']['return_pct']<6-1e-10<=m['t1']['day3_return_pct'] for m in matches)
                self.assertEqual((e2,e3),(t['goal']['close6_day2'],t['goal']['close6_day3_new']))
                self.assertAlmostEqual(t['index_points']['early'],15*(2*e2+e3)/40)
                self.assertAlmostEqual(t['index_points']['hit'],t['goal']['hit_count']/4)
                self.assertEqual(t['gain_floor_count'],sum(m['t1']['return_pct']>=3-1.e-10 for m in matches))
                self.assertGreaterEqual(3*t['gain_floor_count'],2*t['positive_count'])
                self.assertAlmostEqual(t['index_points']['speed'],sum(t['goal']['cumulative'])/76)
                self.assertTrue(t['ranking_eligible'])
                rises=[m['t1']['return_pct'] for m in matches if m['t1']['return_pct']>0]
                self.assertEqual(t['analog_up_count'],len(rises))
                self.assertAlmostEqual(t['analog_mean_gain_pct'],sum(rises)/len(rises))
                self.assertAlmostEqual(t['composite_index'],sum(t['index_points'].values()))
                self.assertTrue(all(m['score']>=98 for m in matches))
                self.assertEqual(t['holding']['periods'][0]['positive_count'],len(rises))
                self.assertEqual([v['days'] for v in t['holding']['periods']],[2,3,4,5])

    def test_full_exact_scan_sample_counts_cutoff_and_display_are_real(self):
        with tempfile.TemporaryDirectory() as temp:
            path,manifest,db=fixture(temp);as_of=manifest['as_of'];root=Path(temp)
            manager=sj.ScreeningJobs(root/'jobs',path,as_of)
            code,response=request(manager,'POST','/api/screening/jobs',{'technology_only':False});self.assertEqual(code,202)
            job=wait(manager,response['job']['id']);self.assertEqual(job['status'],'completed',job.get('error'))
            self.assertTrue(job['complete']);self.assertEqual(job['progress']['processed_history_stocks'],3)
            self.assertEqual(job['progress']['total_history_stocks'],3);self.assertEqual(job['progress']['history_comparable_stocks'],3)
            self.assertEqual(job['progress']['completed_queries'],3)
            self.assertGreater(job['progress']['scored_windows'],0)
            # All valid windows are batch-scored; the spool stores at most20
            # exact stock winners per query before the adjacent-gap selection.
            self.assertTrue((root/'jobs'/job['id']/'cases.sqlite').exists())
            self.assertFalse((root/'forward').exists(),'one-click screening must not run a performance review')
            self.assertNotIn('forward_record',manager.status())
            self.assertNotIn('forward_record',job)
            self.assertNotIn('replay_comparison',job['ranking_model'])
            self.assertEqual(manager._latest(job['dataset']),job['id'])
            self.assertIsNone(manager._latest(dict(job['dataset'],generation_id='new-generation')))
            self.assertIsNone(manager._latest(dict(job['dataset'],as_of='2026-12-14')))
            self.assertEqual(job['result_rank_policy'],sj.RESULT_RANK_POLICY)
            self.assertEqual(job['results'],sorted(job['results'],key=sj._result_rank))
            for target in job['results']:
                self.assertGreater(target['sample_count'],0)
                self.assertEqual(target['positive_count'],target['sample_count'])
                self.assertEqual(target['frequency'],1.)
                self.assertLess(target['wilson_95_interval'][0],1.)
                self.assertIsNone(target['forecast_probability'])
                self.assertNotIn('matches',target);self.assertNotIn('query_bars',target)
                code,details=request(manager,'GET',target['detail_url']);self.assertEqual(code,200)
                detail=details['target'];self.assertEqual(detail['symbol'],target['symbol'])
                for key in ('composite_index','composite_index_status','confidence','market_rank','model_score'):
                    self.assertEqual(detail[key],target[key])
                self.assertEqual(target['sample_count'],2);self.assertEqual(target['composite_index_status'],'insufficient_analogs')
                self.assertEqual((target['analog_count'],target['analog_up_rate'],target['analog_day1_up_rate'],target['analog_blocked_count']),(2,1.,1.,0))
                self.assertIsNone(target['model_score'])
                self.assertEqual(target['analog_up_count'],sum(r['t1']['return_pct']>0 for r in detail['matches']))
                self.assertAlmostEqual(target['analog_excess_return_pct'],sum(m['t1']['excess_return_pct'] for m in detail['matches'])/2)
                self.assertIsNone(target['composite_index']);self.assertFalse(target['ranking_eligible'])
                self.assertEqual(target['ranking_reasons'],['insufficient_analogs'])
                self.assertEqual(target['market_size'],0);self.assertIsNone(target['confidence'])
                self.assertEqual(len(detail['query_bars']),60)
                positive_days=sum(sum(b['close']>m['bars'][59]['close']for b in m['bars'][60:65])
                                  for m in detail['matches']if m['bars'][64]['close']>m['bars'][59]['close'])
                self.assertEqual(target['five_day_positive_days_total'],positive_days)
                save_fixture('target-'+target['symbol']+'.json',details)
                for match in detail['matches']:
                    self.assertNotEqual(match['symbol'],target['symbol'])
                    self.assertLess(match['end_of_followup_date'],target['query_start_date'])
                    self.assertGreaterEqual(len(match['bars']),65);self.assertEqual(match['match_end'],59);self.assertEqual(match['followup_extremes']['status'],'ok')
                    self.assertEqual(match['bars'][59]['date'],match['match_end_date'])
                    self.assertGreaterEqual(match['bars'][-1]['date'],match['end_of_followup_date'])
                    peak=max(b['high'] for b in match['bars'][60:65])
                    self.assertAlmostEqual(match['followup_max_gain_pct'],(peak/match['bars'][59]['close']-1)*100)
                    self.assertEqual(match['followup_horizon'],5)
                    self.assertEqual(match['followup_extremes']['observed_future_bars'],5)
                    self.assertEqual(match['followup_extremes']['observed_end_date'],match['end_of_followup_date'])
                    self.assertGreaterEqual(match['score'],0);self.assertLessEqual(match['score'],100)
            save_fixture('completed-synthetic-job.json',{'job':job})
            # Actual collector shape: technology_main_business is explicitly
            # null before evidence exists; malformed non-objects are unknown,
            # never AttributeError or a failed task. All risk facts stay clear.
            for value in (None, [], 'unverified'):
                for record in manifest['financial_records'].values():
                    record['technology_main_business']=value
                path.write_text(json.dumps(manifest))
                tech=sj.ScreeningJobs(root/('tech-'+str(type(value).__name__)),path,as_of)
                blocked=wait(tech,tech.create({'technology_only':True})['id'])
                self.assertEqual(blocked['status'],'completed',blocked.get('error'))
                self.assertTrue(blocked['complete']);self.assertFalse(blocked['technology_coverage_complete'])
                self.assertEqual(blocked['empty_reason'],'technology_pending_verification')
                self.assertEqual(blocked['results'],[])
                self.assertEqual(blocked['progress']['total_queries'],0)
                self.assertTrue(all(row['reason']=='technology_main_business_not_verified' for row in blocked['rejected']))

            # A single unknown main-business row cannot abort other verified
            # technology targets: remaining target still scans every stock.
            for record in manifest['financial_records'].values():record['technology_main_business']=None
            record=manifest['financial_records']['000002']
            record['technology_main_business']=dict(verified_as_of=as_of,eligible=True,categories=['electronics'],evidence=record['evidence'])
            path.write_text(json.dumps(manifest))
            mixed=sj.ScreeningJobs(root/'tech-mixed',path,as_of)
            completed=wait(mixed,mixed.create({'technology_only':True})['id'])
            self.assertEqual(completed['status'],'completed',completed.get('error'))
            self.assertEqual(completed['progress']['total_queries'],1)
            self.assertEqual(completed['progress']['processed_history_stocks'],3)
            self.assertEqual([row['symbol'] for row in completed['results']],['000002'])

    @unittest.skipUnless(REAL_MINI.is_file(),'optional eight-stock database not provided')
    def test_actual_eight_stock_fixture_and_unknown_risk_is_excluded(self):
        with tempfile.TemporaryDirectory() as temp:
            path,manifest,db=fixture(temp,real=True);as_of=manifest['as_of'];root=Path(temp)
            manager=sj.ScreeningJobs(root/'jobs',path,as_of)
            job=wait(manager,manager.create({'technology_only':False,'require_bullish_ma':True})['id'])
            self.assertEqual(job['status'],'completed',job.get('error'))
            self.assertEqual(job['progress']['processed_history_stocks'],8)
            self.assertEqual(job['progress']['history_comparable_stocks'],7)
            self.assertEqual(len(job['results']),1)
            target=job['results'][0]
            # Exhaust all windows in the aligned fixture using an independent centered OHLC correlation.
            with closing(sqlite3.connect('file:'+str(db)+'?mode=ro',uri=True)) as conn:
                stocks=[r[0] for r in conn.execute('SELECT symbol FROM stocks ORDER BY symbol')]
                bars=[conn.execute('SELECT date,open,high,low,close,volume FROM bars WHERE symbol=? ORDER BY date',(s,)).fetchall() for s in stocks]
            dates=[r[0] for r in bars[0]]
            self.assertTrue(all([r[0] for r in series]==dates for series in bars))
            panel=np.array([[r[1:] for r in series] for series in bars],dtype=float)
            def descriptors(end):
                windows=panel[:,end-59:end+1]
                ok=(windows>0).all((1,2))  # five stocks have missing volume near the end
                result=np.full((len(stocks),240),np.nan)
                prices=windows[ok,:,:4].reshape(-1,240)
                prices=prices-prices.mean(1,keepdims=True)
                result[ok]=prices/np.linalg.norm(prices,axis=1,keepdims=True)
                return result
            reference=descriptors(len(dates)-1)[stocks.index(target['symbol'])]
            distances=np.array([((descriptors(end)-reference)**2).sum(1)
                                for end in range(59,dates.index(target['query_start_date'])-20)])
            winners=[]
            for index,symbol in enumerate(stocks):
                if symbol==target['symbol']:continue
                best=int(np.nanargmin(distances[:,index]))
                winners.append((float(distances[best,index]),symbol,best,bars[index]))
            winners.sort(key=lambda row:(row[0],row[1],row[2]))
            self.assertEqual(len(winners),7)
            retained=[w for w in winners[:20] if 100*(1-w[0]/2)>=98]
            expected=[(symbol,actual[start][0],actual[start+59][0]) for distance,symbol,start,actual in retained]
            self.assertEqual(target['sample_count'],len(expected))
            self.assertEqual(expected,[],'none of the seven closest real stocks clears the 98% floor')
            self.assertIsNone(target['holding'])
            fixture_output={'job':job,'offline_fixture_notice':'Eight real price series; QFQ and financial authority intentionally test-injected, not provider certification.'}
            save_fixture('completed-real-mini-job.json',fixture_output)
            detail=manager.read_target(job['id'],target['symbol'])
            self.assertEqual(len(detail['query_bars']),60)
            self.assertEqual([(m['symbol'],m['match_start_date'],m['match_end_date']) for m in detail['matches']],expected)
            for match,(distance,*_) in zip(detail['matches'],retained):self.assertAlmostEqual(match['distance'],distance,places=5)
            positive=sum(actual[start+64][4]>actual[start+59][4] for _,_,start,actual in retained)
            self.assertEqual(target['five_day_positive_count'],positive)
            self.assertEqual(target['positive_count'],sum(m['t1']['return_pct']>0 for m in detail['matches']))
            self.assertFalse(target['ranking_eligible']);self.assertEqual(target['ranking_reasons'],['no_analogs'])
            self.assertEqual(target['composite_index'] is not None,target['ranking_eligible'])
            save_fixture('real-mini-target.json',{'target':detail})
            # Technology requires actual main-business evidence, never C39 tags.
            tech=sj.ScreeningJobs(root/'tech-jobs',path,as_of)
            blocked=wait(tech,tech.create({'technology_only':True})['id'])
            self.assertEqual(blocked['status'],'completed');self.assertTrue(blocked['complete'])
            self.assertFalse(blocked['results']);self.assertFalse(blocked['technology_coverage_complete'])
            self.assertEqual(blocked['empty_reason'],'technology_pending_verification')
            save_fixture('completed-tech-pending-job.json',{'job':blocked})

if __name__=='__main__':unittest.main(verbosity=2)
