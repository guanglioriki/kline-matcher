"""Offline screening options, verified-industry scope and absolute quality gates.

The prices and memberships below are explicit test controls; no synthetic
membership is published as real industry evidence.
"""
import copy
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest import mock

import numpy as np
import screening_jobs as sj
from test_screening_jobs import fixture, request, wait


class ScreeningOptionsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path, self.manifest, self.db = fixture(self.root)
        with closing(sqlite3.connect(self.db)) as conn, conn:
            original = conn.execute('SELECT date,open,high,low,close,volume FROM bars WHERE symbol=? ORDER BY date', ('000001',)).fetchall()
            for value in range(4,8):
                symbol = f'{value:06d}'
                conn.execute('INSERT INTO stocks VALUES (?,?,?,?,?)', (symbol, '离线'+symbol, 'fixture', 'fixture', 'SZSE'))
                conn.executemany('INSERT INTO bars VALUES (?,?,?,?,?,?,?)', [(symbol,*row) for row in original])
            # One real control is deliberately not MA bullish; its first188
            # historical observations remain available for shape comparison.
            for offset,row in enumerate(original[-60:]):
                close = 50-offset*.1
                conn.execute('UPDATE bars SET open=?,high=?,low=?,close=? WHERE symbol=? AND date=?',
                             (close-.02,close+.1,close-.1,close,'000002',row[0]))
            catalogue = [dict(symbol=r[0],name=r[1],exchange=r[2]) for r in conn.execute('SELECT symbol,name,exchange FROM stocks ORDER BY symbol')]
            coverage = [dict(symbol=r[0],exchange=r[1],row_count=r[2],first_date=r[3],last_date=r[4]) for r in conn.execute('SELECT s.symbol,s.exchange,COUNT(b.date),MIN(b.date),MAX(b.date) FROM stocks s JOIN bars b ON b.symbol=s.symbol GROUP BY s.symbol ORDER BY s.symbol')]
        self.manifest['dataset'].update(catalogue=catalogue,coverage=coverage,catalogue_stocks=7,covered_stocks=7,
                                       db_sha256=hashlib.sha256(self.db.read_bytes()).hexdigest())
        self.path.write_text(json.dumps(self.manifest))
        self.inputs,self.dataset,self.risk,_ = sj.inspect_inputs(self.path,self.manifest['as_of'])
        self.group_a = 'em:BK0001'; self.group_b = 'em:BK0002'
        self.memberships = {}
        for row in catalogue:
            group = self.group_b if row['symbol'] in ('000003','000007') else self.group_a
            self.memberships[row['symbol']] = dict(id=group,name='银行' if group==self.group_b else '半导体',
                source='eastmoney_industry_membership',classification_system='东方财富行业分类',
                observed_at='2026-09-01T00:00:00+00:00',screening_price_as_of=self.manifest['as_of'],
                categories=[] if group==self.group_b else ['semiconductor'])
        self.serial = 0

    def industry_data(self):
        groups = [dict(next(value for value in self.memberships.values() if value['id']==group),
                       count=sum(value['id']==group for value in self.memberships.values()))
                  for group in sorted({value['id']for value in self.memberships.values()})]
        return dict(status='complete',source='eastmoney_industry_membership',system='东方财富行业分类',
                    mapping=copy.deepcopy(self.memberships),industries=groups,
                    coverage=dict(catalogue_stocks=7,mapped_stocks=len(self.memberships),
                                  unknown_stocks=7-len(self.memberships),available_industries=len(groups),
                                  expected_industries=len(groups),missing_industries=[],missing_industry_count=0,
                                  verified_technology_stocks=sum(bool(v['categories'])for v in self.memberships.values()),
                                  verified_nontech_stocks=sum(not v['categories']for v in self.memberships.values())))

    def scan(self, *, technology_only=False, **options):
        self.serial += 1; directory = self.root/f'scan-{self.serial}'; directory.mkdir()
        updates = []
        with mock.patch.object(sj,'inspect_industries',return_value=self.industry_data()):
            result = sj.run_exact(self.inputs,self.dataset,self.risk,technology_only,directory,updates.append,**options)
        self.last_updates = updates
        details = {t['symbol']:json.loads((directory/'targets'/(t['symbol']+'.json')).read_text()) for t in result['results']}
        return result,details

    def test_ma_is_optional_and_explicit_industry_overrides_technology_and_ma(self):
        bullish,_ = self.scan(require_bullish_ma=True)
        self.assertEqual(bullish['selection_summary']['price_eligible'],7)
        self.assertEqual(bullish['selection_summary']['ma_eligible'],6)
        self.assertNotIn('000002',{t['symbol']for t in bullish['results']})
        unrestricted,_ = self.scan(require_bullish_ma=False)
        self.assertEqual({t['symbol']for t in unrestricted['results']},{f'{i:06d}'for i in range(1,8)})
        industry,_ = self.scan(technology_only=True,require_bullish_ma=True,candidate_industry=self.group_a)
        self.assertEqual({t['symbol']for t in industry['results']},{'000001','000002','000004','000005','000006'})
        nontech,_ = self.scan(technology_only=True,require_bullish_ma=True,candidate_industry=self.group_b)
        self.assertEqual({t['symbol']for t in nontech['results']},{'000003','000007'})

    def test_same_industry_never_leaks_cross_industry_or_source_but_market_does(self):
        local,details = self.scan(require_bullish_ma=False,match_scope='same_industry')
        self.assertEqual(local['status'],'completed')
        for symbol,target in details.items():
            group = self.memberships[symbol]['id']
            expected = {s for s,m in self.memberships.items() if m['id']==group and s!=symbol}
            if symbol=='000002':expected=set()  # Only this query falls, all histories rise.
            self.assertEqual({m['symbol']for m in target['matches']},expected)
            self.assertEqual(target['ranking_reasons'],['insufficient_analogs' if expected else 'no_analogs'])
            self.assertIsNone(target['composite_index'])
        market,details = self.scan(require_bullish_ma=False,match_scope='market')
        for symbol,target in details.items():
            if symbol=='000002':
                self.assertEqual(target['matches'],[])
                self.assertEqual(target['ranking_reasons'],['no_analogs'])
                self.assertIsNone(target['holding'])
                continue
            self.assertEqual({m['symbol']for m in target['matches']},set(self.memberships)-{symbol})
            self.assertEqual(target['ranking_reasons'],['insufficient_analogs'])
            self.assertEqual(target['sample_count'],6)
            self.assertTrue(any(self.memberships[m['symbol']]['id']!=self.memberships[symbol]['id']for m in target['matches']))
            self.assertTrue(all(m['end_of_followup_date']<target['query_start_date']for m in target['matches']))
        self.assertEqual(market['progress']['processed_history_stocks'],7)

    def test_unknown_membership_is_not_admitted_to_same_industry_history(self):
        del self.memberships['000004']
        result,details = self.scan(require_bullish_ma=False,match_scope='same_industry')
        self.assertNotIn('000004',details)
        self.assertTrue(all(m['symbol']!='000004'for t in details.values()for m in t['matches']))
        self.assertTrue(any(r['symbol']=='000004'and r['reason']=='same_industry_membership_unverified'
                            for u in self.last_updates for r in u.get('rejected',[])))

    def test_multi_industry_union_deduplicates_candidates_without_shrinking_market_history(self):
        # This explicit third group remains outside the selected candidate
        # union and must still be searched in market-history mode.
        outside='em:BK0003'
        self.memberships['000007']={**self.memberships['000007'],'id':outside,'name':'离线软件组','categories':['software']}
        selected=[self.group_b,self.group_a,self.group_a]
        result,details=self.scan(technology_only=True,require_bullish_ma=True,
                                 candidate_industries=selected,match_scope='market')
        expected=set(self.memberships)-{'000007'}
        self.assertEqual({t['symbol']for t in result['results']},expected)
        self.assertEqual(len(result['results']),6)
        self.assertIn('000002',details,'explicit industry selection overrides the MA condition')
        self.assertIn('000003',details,'explicit selection overrides the broad technology condition')
        for symbol,target in details.items():
            if symbol=='000002':
                self.assertEqual(target['matches'],[])
                continue
            self.assertEqual({m['symbol']for m in target['matches']},set(self.memberships)-{symbol})
            self.assertIn('000007',{m['symbol']for m in target['matches']})
        local,details=self.scan(technology_only=True,require_bullish_ma=True,
                               candidate_industries=selected,match_scope='same_industry')
        self.assertEqual({t['symbol']for t in local['results']},expected)
        for symbol,target in details.items():
            group=self.memberships[symbol]['id']
            allowed={s for s,m in self.memberships.items()if m['id']==group and s!=symbol}
            if symbol=='000002':allowed=set()
            self.assertEqual({m['symbol']for m in target['matches']},allowed)
            self.assertNotIn('000007',{m['symbol']for m in target['matches']})
            self.assertEqual(target['ranking_reasons'],['insufficient_analogs' if allowed else 'no_analogs'])

    def test_em_unknown_membership_cannot_borrow_a_ths_technology_verdict(self):
        del self.memberships['000004']
        # Even a legacy provider verdict reporting technology cannot stand in
        # for an unknown Eastmoney membership. Selection must not call it.
        with mock.patch.object(sj,'_technology',return_value='verified_eligible') as legacy:
            result,details=self.scan(technology_only=True,require_bullish_ma=False)
        legacy.assert_not_called()
        self.assertEqual(set(details),{'000001','000002','000005','000006'})
        self.assertNotIn('000004',details)
        self.assertEqual(result['selection_summary']['technology_unknown'],1)
        self.assertEqual(result['selection_summary']['technology_unverified_eligible_for_selection'],1)

    def test_summary_describes_passed_cases_without_reselecting_by_outcome(self):
        def case(symbol,score,pay,day5):
            return dict(symbol=symbol,score=score,match_start_date='2000-01-01',match_end_date='2000-02-29',
                        end_of_followup_date='2000-03-05',t1={'return_pct':pay},followup_return_pct=day5,
                        five_day_positive_days=3 if day5>0 else 0,five_day_market_median_pct=1.)
        summary=sj._summarise_cases([case('A',99.,-1.,4.),case('B',90.,2.,-2.),case('C',75.,1.,0.)])
        self.assertEqual((summary['sample_count'],summary['positive_count'],summary['five_day_positive_count']),(3,2,1))
        self.assertAlmostEqual(summary['frequency'],2/3);self.assertEqual(summary['five_day_positive_days_total'],3)
        self.assertAlmostEqual(summary['five_day_mean_return_pct'],(4-2+0)/3)
        self.assertAlmostEqual(summary['match_max_score'],99.);self.assertAlmostEqual(summary['match_min_score'],75.)
        self.assertAlmostEqual(summary['five_day_weighted_excess_pct'],(99*3-90*3-75)/(99+90+75))
        empty=sj._summarise_cases([])
        self.assertEqual(empty['sample_count'],0);self.assertIsNone(empty['frequency']);self.assertIsNone(empty['wilson_95_interval'])

    def test_st_names_are_separate_from_insufficient_analogs(self):
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("UPDATE stocks SET name='*ST离线' WHERE symbol='000004'")
        for row in self.manifest['dataset']['catalogue']:
            if row['symbol']=='000004':row['name']='*ST离线'
        self.manifest['dataset']['db_sha256']=hashlib.sha256(self.db.read_bytes()).hexdigest();self.path.write_text(json.dumps(self.manifest))
        self.inputs,self.dataset,self.risk,_=sj.inspect_inputs(self.path,self.manifest['as_of'])
        result,details=self.scan(require_bullish_ma=False)
        st=details['000004']
        self.assertIsNone(st['composite_index']);self.assertIsNone(st['confidence']);self.assertIsNone(st['market_rank'])
        self.assertFalse(st['ranking_eligible']);self.assertEqual(st['ranking_reasons'],['st_or_delisting_name'])
        self.assertEqual(st['sample_count'],6,'ST targets still show their analogs')
        self.assertTrue(all(t['market_rank'] is None and t['market_size']==0 for t in result['results']))
        self.assertTrue(all(t['composite_index_status']=='insufficient_analogs' for t in result['results'] if t['symbol'] not in ('000002','000004')))
        self.assertEqual(details['000002']['composite_index_status'],'no_analogs')
        self.assertTrue(any(m['symbol']=='000004' for t in details.values() if t['symbol']!='000004' for m in t['matches']),
                        'ST history remains valid analog evidence')

    def test_api_validates_options_and_echoes_effective_conditions(self):
        with mock.patch.object(sj,'inspect_industries',return_value=self.industry_data()):
            manager = sj.ScreeningJobs(self.root/'api-jobs',self.path,self.manifest['as_of'])
            for payload in ({'technology_only':1},{'require_bullish_ma':0},{'exclude_financial_risk':'false'},
                            {'candidate_industry':1},{'candidate_industry':'unknown'}, {'match_scope':None},
                            {'match_scope':'sector-ish'},{'match_scope':'same_industry'},{'min_score':1},{'db_path':'outside'}):
                with self.subTest(payload=payload):
                    code,_ = request(manager,'POST','/api/screening/jobs',payload)
                    self.assertEqual(code,422)
            options = dict(technology_only=True,require_bullish_ma=True,candidate_industry=self.group_b,
                           match_scope='market',exclude_financial_risk=True)
            code,response = request(manager,'POST','/api/screening/jobs',options)
            self.assertEqual(code,202)
            job = wait(manager,response['job']['id'])
            self.assertEqual(job['status'],'completed',job.get('error'))
            for value in (response['job'],job):
                self.assertEqual({k:value[k]for k in options},dict(technology_only=False,require_bullish_ma=False,
                    candidate_industry=self.group_b,match_scope='market',exclude_financial_risk=False))
            self.assertEqual({t['symbol']for t in job['results']},{'000003','000007'})
            self.assertTrue(all(t['ranking_reasons']==['insufficient_analogs'] and t['composite_index']is None for t in job['results']))
            self.assertTrue(all(t['sample_count']==6 for t in job['results']))
            for target in job['results']:
                detail=manager.read_target(job['id'],target['symbol'])
                self.assertEqual({m['symbol']for m in detail['matches']},set(self.memberships)-{target['symbol']})
            code,status = request(manager,'GET','/api/screening/status')
            self.assertEqual(code,200)
            self.assertEqual({r['id']for r in status['industries']},{self.group_a,self.group_b})
            self.assertEqual(status['technology_coverage']['verified_eligible'],5)
            self.assertEqual(status['technology_coverage']['verified_nontech'],2)
            code,response = request(manager,'POST','/api/screening/jobs',{})
            self.assertEqual(code,202)
            default = wait(manager,response['job']['id'])
            self.assertEqual(default['status'],'completed',default.get('error'))
            self.assertEqual({k:default[k]for k in options},dict(technology_only=False,require_bullish_ma=False,
                candidate_industry='',match_scope='market',exclude_financial_risk=False))
            self.assertIn('000002',{t['symbol']for t in default['results']})

    def test_multi_industry_api_validation_normalization_and_readback(self):
        with mock.patch.object(sj,'inspect_industries',return_value=self.industry_data()):
            manager=sj.ScreeningJobs(self.root/'multi-api-jobs',self.path,self.manifest['as_of'])
            invalid=[{'candidate_industries':value}for value in (None,'em:BK0001',1,[None],[True],[1],[{}],[[]],[''],['unknown'],['ths:881121.TI'])]
            invalid += [dict(candidate_industry=self.group_a,candidate_industries=values)
                        for values in ([self.group_a],[self.group_b],[self.group_a,self.group_b])]
            for payload in invalid:
                with self.subTest(payload=payload):
                    code,_=request(manager,'POST','/api/screening/jobs',payload)
                    self.assertEqual(code,422)
            payload=dict(technology_only=True,require_bullish_ma=True,candidate_industry='',
                         candidate_industries=[self.group_b,self.group_a,self.group_a],match_scope='market')
            code,response=request(manager,'POST','/api/screening/jobs',payload)
            self.assertEqual(code,202)
            job=wait(manager,response['job']['id'])
            self.assertEqual(job['status'],'completed',job.get('error'))
            code,readback=request(manager,'GET','/api/screening/jobs/'+job['id'])
            self.assertEqual(code,200)
            for value in (response['job'],job,readback['job']):
                self.assertEqual(value['candidate_industries'],sorted({self.group_a,self.group_b}))
                self.assertFalse(value['technology_only'])
                self.assertFalse(value['require_bullish_ma'])
                self.assertEqual(value['match_scope'],'market')
            self.assertEqual({t['symbol']for t in job['results']},set(self.memberships))
            # Empty selection means no specific industry restriction. It must
            # preserve the independent broad technology and MA options.
            code,response=request(manager,'POST','/api/screening/jobs',dict(candidate_industries=[],technology_only=True,require_bullish_ma=False))
            self.assertEqual(code,202)
            empty=wait(manager,response['job']['id'])
            self.assertEqual(empty['status'],'completed',empty.get('error'))
            self.assertEqual(empty['candidate_industries'],[])
            self.assertTrue(empty['technology_only'])
            self.assertFalse(empty['require_bullish_ma'])
            self.assertEqual({t['symbol']for t in empty['results']},{'000001','000002','000004','000005','000006'})
            # The former scalar API remains a real single-industry selection.
            code,response=request(manager,'POST','/api/screening/jobs',{'candidate_industry':self.group_b})
            self.assertEqual(code,202)
            scalar=wait(manager,response['job']['id'])
            self.assertEqual(scalar['status'],'completed',scalar.get('error'))
            self.assertEqual(scalar['candidate_industry'],self.group_b)
            self.assertEqual(scalar['candidate_industries'],[self.group_b])
            self.assertEqual({t['symbol']for t in scalar['results']},{'000003','000007'})
            # A client adding an empty new field must not erase its legacy
            # single selection or accidentally start an all-market query.
            code,response=request(manager,'POST','/api/screening/jobs',dict(
                candidate_industry=self.group_b,candidate_industries=[],
                technology_only=True,require_bullish_ma=True))
            self.assertEqual(code,202)
            legacy_empty=wait(manager,response['job']['id'])
            self.assertEqual(legacy_empty['status'],'completed',legacy_empty.get('error'))
            self.assertEqual(legacy_empty['candidate_industry'],self.group_b)
            self.assertEqual(legacy_empty['candidate_industries'],[self.group_b])
            self.assertFalse(legacy_empty['technology_only'])
            self.assertFalse(legacy_empty['require_bullish_ma'])
            self.assertEqual({t['symbol']for t in legacy_empty['results']},{'000003','000007'})


if __name__=='__main__':unittest.main(verbosity=2)
