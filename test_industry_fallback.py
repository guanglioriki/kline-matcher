"""Public industry facts keep identity, dates and missing values honest."""
import copy
from datetime import datetime,timedelta
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo
import financial_collector as collector


class IndustryFallbackTests(unittest.TestCase):
    def test_literal_identity_dates_cache_and_individual_failure(self):
        now=datetime.now(ZoneInfo('Asia/Shanghai'));asof=(now-timedelta(days=1)).date().isoformat()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            raw=dict(provider='eastmoney_primary_industry_f127',thscode='688981.SH',screening_as_of=asof,
                observed_at=now.isoformat(),http_status=200,request=dict(
                    endpoint='https://push2.eastmoney.com/api/qt/stock/get',secid='1.688981',fields='f57,f58,f127'),
                response=dict(rc=0,data=dict(f57='688981',f58='test stock',f127='半导体')))
            path=root/'raw.json';collector.write(path,raw);proof=collector.evidence(path,'eastmoney_primary_industry_f127')
            tech=collector.eastmoney_industry_fact(raw,'688981.SH',asof,proof)
            row=dict(symbol='688981',thscode='688981.SH',technology_main_business=tech)
            self.assertTrue(collector.current_industry(row,'688981.SH',asof))
            self.assertEqual(tech['verified_as_of'],now.date().isoformat())
            self.assertEqual(tech['screening_price_as_of'],asof)
            self.assertIsNone(tech['classification_date'])
            for alter in (
                lambda d:d['response']['data'].update(f57='000001'),
                lambda d:d['response']['data'].update(f127='--'),
                lambda d:d['response']['data'].update(f127='新半导体分类待核实'),
                lambda d:d['response'].update(rc=False),
                lambda d:d.update(screening_as_of='1999-01-01'),
                lambda d:d.update(observed_at=(now+timedelta(days=1)).isoformat()),
                lambda d:d.update(request=None),
            ):
                bad=copy.deepcopy(raw);alter(bad)
                with self.assertRaises((ValueError,TypeError)):
                    collector.eastmoney_industry_fact(bad,'688981.SH',asof,proof)
            tampered=copy.deepcopy(row);tampered['technology_main_business']['eligible']=False
            self.assertFalse(collector.current_industry(tampered,'688981.SH',asof))
            empty=copy.deepcopy(row);empty['technology_main_business']['evidence']=[]
            self.assertFalse(collector.current_industry(empty,'688981.SH',asof))

            # Synthetic MA rows for the offline transport test.
            test_asof=asof
            days=[(now.date()-timedelta(days=60-i)).isoformat() for i in range(60)]
            prices=[[10+i,12+i,9+i,11+i] for i in range(60)]
            means=[sum(r[3] for r in prices[-n:])/n for n in (5,10,20,60)]
            selected=[dict(symbol=code,exchange=exchange,dates=days,ohlc=prices,MA5_10_20_60=means)
                      for code,exchange in [('688981','SH'),('002913','SZ')]]
            universe=root/'ma.json';collector.write(universe,dict(as_of=test_asof,candidates=selected))
            first=selected[0]['symbol'];calls=[]
            class Response:
                status_code=200;headers={}
                def __init__(self,symbol):self.symbol=symbol
                def json(self):return dict(rc=0,data=dict(f57=self.symbol,f58='test stock',f127='半导体' if self.symbol==first else '--'))
            class Session:
                def __init__(self):self.headers={}
                def get(self,url,params,timeout):
                    symbol=params['secid'].split('.')[1];calls.append(symbol);return Response(symbol)
            with patch('requests.Session',Session):
                report=collector.collect_fallback_industry(root/'cache',universe,test_asof)
            self.assertEqual((report['saved'],report['failed']),(1,1))
            saved=json.loads((root/'cache/financial-cache.json').read_text())['financial_records'][first]
            self.assertTrue(collector.current_industry(saved,saved['thscode'],test_asof))
            with patch('requests.Session',Session):
                again=collector.collect_fallback_industry(root/'cache',universe,test_asof)
            self.assertEqual(again['requested'],1)  # Valid cached industry never re-requested.
            self.assertEqual(calls.count(first),1)


if __name__=='__main__':unittest.main()
