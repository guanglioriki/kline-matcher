"""Portable synthetic THS-to-screening integration; no remote/shared database."""
import copy
from datetime import date,datetime,time,timedelta
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

import financial_collector as C
import screening_jobs as SJ
import test_screening_jobs as existing


def literal(cache,spec,rows,observed):
    folder=cache/('catalogue'if spec['arguments'][0]=='catalog'else'members');folder.mkdir(parents=True,exist_ok=True)
    C.write(folder/'request.json',spec)
    C.write(folder/'response.json',dict(ok=True,command='index.'+spec['arguments'][0],
        data=dict(timestamp=int(observed.timestamp()*1000),item=rows),meta=dict(source='remote',truncated=False,count=len(rows))))
    return folder/'response.json'


def fact(root,asof,code='000001.SZ'):
    # The observation date differs from the price as-of by construction.
    observed=datetime.combine(date.fromisoformat(asof)+timedelta(days=1),time(12),ZoneInfo('Asia/Shanghai'))
    cp=literal(root,C.hithink_industry_spec(asof),[dict(thscode=k,name=v[0])for k,v in C.THS_TECH_INDUSTRIES.items()],observed)
    mp=literal(root,C.hithink_industry_spec(asof,'881121.TI'),[dict(thscode=code,ticker=code[:6],name='synthetic public stock')],observed)
    return C.hithink_ths_industry_fact(cp,mp,'881121.TI',code,asof),cp,mp


class THSScreeningTests(unittest.TestCase):
    def test_price_date_identity_and_reparsed_industry_proof(self):
        # Fixed past date, no clock/network dependency and no financial row required.
        asof='2026-09-05'
        with tempfile.TemporaryDirectory() as directory:
            f,cp,mp=fact(Path(directory),asof)
            row=dict(symbol='000001',thscode='000001.SZ',period_status='incomplete',technology_main_business=f)
            self.assertNotEqual(f['verified_as_of'],asof)
            self.assertEqual(SJ._technology(row,'000001','SZSE',asof,{}),'verified_eligible')
            self.assertIsNone(f['classification_date'])
            for mutate in (
                lambda d:d.update(symbol='000002'),lambda d:d.update(thscode='000001.SH'),
                lambda d:d['technology_main_business'].update(screening_price_as_of='2026-09-06'),
                lambda d:d['technology_main_business'].update(classification_date=asof),
                lambda d:d['technology_main_business'].update(verified_as_of=asof),
                lambda d:d['technology_main_business'].update(categories=['software']),
                lambda d:d['technology_main_business'].update(industry_index='881272.TI'),
                lambda d:d['technology_main_business'].update(actual_classification='半导体概念'),
                lambda d:d['technology_main_business'].update(evidence=[]),
                lambda d:d['technology_main_business'].update(classification_observed_at=asof+'T12:00:00+08:00'),
                lambda d:d['technology_main_business'].update(eligible=False),
            ):
                bad=copy.deepcopy(row);mutate(bad)
                self.assertEqual(SJ._technology(bad,'000001','SZSE',asof,{}),'unknown')
            self.assertEqual(SJ._technology(row,'000001','SSE',asof,{}),'unknown')
            request=json.loads((mp.parent/'request.json').read_text());request['arguments']=['constituents','--thscode','881272.TI'];C.write(mp.parent/'request.json',request)
            self.assertEqual(SJ._technology(row,'000001','SZSE',asof,{}),'unknown')

    def test_technology_selection_preserves_finance_optional_unknown_and_index(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path,manifest,_=existing.fixture(root);asof=manifest['as_of']
            f,_,_=fact(root/'source',asof)
            for row in manifest['financial_records'].values():row['technology_main_business']=None
            manifest['financial_records']['000001']['technology_main_business']=f
            manifest['financial_records']['000001']['net_profit']=-99
            original=copy.deepcopy(manifest)
            risk={s:('excluded','synthetic_financial_risk')for s in manifest['financial_records']}
            updates=[]
            out=root/'off';out.mkdir()
            with patch.object(C.subprocess,'run',side_effect=AssertionError('remote forbidden')):
                result=SJ.run_exact(manifest,{},risk,True,out,updates.append,exclude_financial_risk=False)
            self.assertEqual(manifest,original)
            self.assertEqual(result['status'],'completed');self.assertTrue(result['complete'])
            summary=result['selection_summary'];self.assertEqual((summary['ma_eligible'],summary['technology_verified_eligible'],summary['technology_verified_nontech'],summary['technology_unknown'],summary['financial_excluded'],summary['selected']),(3,1,0,2,0,1))
            self.assertEqual([r['symbol']for r in result['technology_pending_verification']],['000002','000003'])
            self.assertEqual(len(result['results']),1);target=result['results'][0]
            self.assertEqual(target['symbol'],'000001')
            self.assertEqual(target['industry_observation'],dict(source='hithink_ths_industry_membership',industry='半导体',
                observed_at=f['classification_observed_at'],screening_price_as_of=asof,classification_date=None,
                classification_system='同花顺行业分类',industry_index='881121.TI'))
            self.assertIn('composite_index',target);self.assertIn('composite_index_status',target)
            self.assertEqual(result['result_rank_policy'],SJ.RESULT_RANK_POLICY)
            self.assertEqual(result['progress']['processed_history_stocks'],3)
            self.assertEqual(result['progress']['total_history_stocks'],3)
            on=root/'on';on.mkdir()
            filtered=SJ.run_exact(manifest,{},risk,True,on,lambda _:None,exclude_financial_risk=True)
            self.assertEqual(filtered['status'],'completed');self.assertTrue(filtered['complete']);self.assertEqual(filtered['results'],[])
            self.assertEqual(filtered['selection_summary']['financial_excluded'],3)
            missing=copy.deepcopy(manifest);missing['financial_records']['000001']['technology_main_business']=None
            unknown=root/'unknown';unknown.mkdir()
            pending=SJ.run_exact(missing,{},risk,True,unknown,lambda _:None,exclude_financial_risk=False)
            self.assertEqual(pending['status'],'completed');self.assertTrue(pending['complete']);self.assertEqual(pending['empty_reason'],'technology_pending_verification')
            self.assertEqual(pending['selection_summary']['technology_unknown'],3);self.assertEqual(pending['selection_summary']['technology_verified_nontech'],0)


if __name__=='__main__':unittest.main()
